"""PyTorch port of the official TecoGAN inference graph (thunil/TecoGAN, TF1, Apache-2.0).

Weights: official `model.zip` (ge.in.tum.de), variables dumped to `tecogan_vars.npz` with the TF env.
The port mirrors `main.py --mode inference`, `lib/frvsr.py` and `lib/ops.py` exactly:
  * LR input in [0, 1]; 5-frame reversed warm-up (frames 5..1) prepended, outputs discarded;
  * FNet on (prev LR, cur LR): VALID 2x2 max-pools, TF1 legacy bilinear x2 (no half-pixel centres),
    tanh * 24, SYMMETRIC pad back to full LR size, `upscale_four(flow * 4)`;
  * `dense_image_warp(prev_output, flow)`: out(y, x) = img(y - f0, x - f1), bilinear, edge clamped;
  * generator input = concat(LR, space_to_depth(warped, 4)) (TF NHWC channel order), 16 res blocks,
    two SAME stride-2 transposed convs (= torch padding 0 + crop), output + `bicubic_four(LR)`;
  * saved frames: clip(x * 255).astype(uint8) (truncation), as `ops.save_img`.
`degrade_tg4` reproduces the official LR generation (cv.GaussianBlur sigma 1.5 on float, [::4, ::4]).
"""
from __future__ import annotations
import numpy as np


def degrade_tg4(hr: np.ndarray) -> np.ndarray:
    """Official TecoGAN downsampling; returns float32 LR in [0, 1] and its uint8 PNG version."""
    import cv2
    im = hr.astype(np.float32)
    blur = cv2.GaussianBlur(im, (0, 0), sigmaX=1.5)
    return blur[::4, ::4]


def _t():
    import torch
    import torch.nn.functional as F
    return torch, F


class TecoGAN:
    def __init__(self, npz_path, device="cuda", num_resblock=16):
        torch, F = _t()
        z = np.load(npz_path)
        g = lambda k: torch.from_numpy(z[k.replace("/", "|")]).float().to(device)
        conv = lambda s: (g(s + "/weights").permute(3, 2, 0, 1).contiguous(), g(s + "/biases"))
        tconv = lambda s: (g(s + "/weights").permute(3, 2, 0, 1).contiguous(), g(s + "/biases"))
        G = "generator/generator_unit/"
        self.g_in = conv(G + "input_stage/conv/Conv")
        self.g_res = [(conv(G + f"resblock_{i}/conv_1/Conv"), conv(G + f"resblock_{i}/conv_2/Conv"))
                      for i in range(1, num_resblock + 1)]
        self.g_t1 = tconv(G + "conv_tran2highres/conv_tran1/Conv2d_transpose")
        self.g_t2 = tconv(G + "conv_tran2highres/conv_tran2/Conv2d_transpose")
        self.g_out = conv(G + "output_stage/conv/Conv")
        Fn = "fnet/autoencode_unit/"
        self.f_blocks = [(conv(Fn + f"{b}/conv_1/Conv"), conv(Fn + f"{b}/conv_2/Conv"))
                         for b in ["encoder_1", "encoder_2", "encoder_3", "decoder_1", "decoder_2", "decoder_3"]]
        self.f_o1 = conv(Fn + "output_stage/conv1/Conv")
        self.f_o2 = conv(Fn + "output_stage/conv2/Conv")
        self.device = device

    # ---------------------------------------------------------------- primitives (NCHW)
    @staticmethod
    def conv(x, wb):
        _, F = _t()
        return F.conv2d(x, wb[0], wb[1], padding=1)

    @staticmethod
    def tconv_same_s2(x, wb):
        _, F = _t()
        h, w = x.shape[-2:]
        return F.conv_transpose2d(x, wb[0], wb[1], stride=2)[..., :2 * h, :2 * w]

    @staticmethod
    def resize_bilinear_legacy_x2(x):
        torch, _ = _t()
        h, w = x.shape[-2:]

        def idx(n_in, n_out):
            src = torch.arange(n_out, device=x.device, dtype=torch.float32) * (n_in / n_out)
            i0 = src.floor().long().clamp(max=n_in - 1)
            i1 = (i0 + 1).clamp(max=n_in - 1)
            return i0, i1, (src - i0.float())

        y0, y1, wy = idx(h, 2 * h)
        x0, x1, wx = idx(w, 2 * w)
        top = x[..., y0, :] * (1 - wy)[:, None] + x[..., y1, :] * wy[:, None]
        return top[..., x0] * (1 - wx) + top[..., x1] * wx

    @staticmethod
    def upscale_four(x):
        torch, _ = _t()
        p = torch.cat([x, x[..., -1:, :]], -2)
        p = torch.cat([p, p[..., -1:]], -1)
        tl, tr, bl, br = x, p[..., :-1, 1:], p[..., 1:, :-1], p[..., 1:, 1:]
        n, c, h, w = x.shape
        out = x.new_empty(n, c, h, 4, w, 4)
        for hi in range(4):
            for wj in range(4):
                a, b = 0.25 * hi, 0.25 * wj
                out[:, :, :, hi, :, wj] = tl * (1 - a) * (1 - b) + tr * (1 - a) * b + bl * a * (1 - b) + br * a * b
        return out.reshape(n, c, 4 * h, 4 * w)

    @staticmethod
    def bicubic_four(x):
        torch, _ = _t()
        n, c, h, w = x.shape
        p = torch.cat([x[..., :1, :], x, x[..., -1:, :], x[..., -1:, :]], -2)
        p = torch.cat([p[..., :1], p, p[..., -1:], p[..., -1:]], -1)
        r = 0.75
        mat = np.float32([[0, 1, 0, 0], [-r, 0, r, 0], [2 * r, r - 3, 3 - 2 * r, -r], [-r, 2 - r, r - 2, r]])
        wts = [np.float32([1.0, t, t * t, t * t * t]).dot(mat) for t in [0.0, 0.25, 0.5, 0.75]]
        rows = [p[..., bi:bi + h, :] for bi in range(4)]
        ys = torch.stack([sum(float(wv[k]) * rows[k] for k in range(4)) for wv in wts], 3)  # n,c,h,4,w+3
        ys = ys.reshape(n, c, 4 * h, w + 3)
        cols = [ys[..., bj:bj + w] for bj in range(4)]
        xs = torch.stack([sum(float(wv[k]) * cols[k] for k in range(4)) for wv in wts], -1)  # n,c,4h,w,4
        return xs.reshape(n, c, 4 * h, 4 * w)

    @staticmethod
    def dense_image_warp(img, flow):
        """TF contrib dense_image_warp; flow NCHW with channel 0 = dy, 1 = dx (subtracted)."""
        torch, _ = _t()
        n, c, h, w = img.shape
        gy, gx = torch.meshgrid(torch.arange(h, device=img.device, dtype=torch.float32),
                                torch.arange(w, device=img.device, dtype=torch.float32), indexing="ij")
        qy, qx = gy[None] - flow[:, 0], gx[None] - flow[:, 1]

        def axis(q, size):
            f = q.floor().clamp(0, size - 2)
            a = (q - f).clamp(0, 1)
            return f.long(), a

        y0, ay = axis(qy, h)
        x0, ax = axis(qx, w)
        flat = img.reshape(n, c, h * w)

        def gather(yy, xx):
            idx = (yy * w + xx).reshape(n, 1, h * w).expand(n, c, h * w)
            return flat.gather(2, idx).reshape(n, c, h, w)

        tl, tr = gather(y0, x0), gather(y0, x0 + 1)
        bl, br = gather(y0 + 1, x0), gather(y0 + 1, x0 + 1)
        ax, ay = ax[:, None], ay[:, None]
        top = tl + ax * (tr - tl)
        bot = bl + ax * (br - bl)
        return top + ay * (bot - top)

    @staticmethod
    def space_to_depth4(x):
        n, c, h, w = x.shape
        return x.reshape(n, c, h // 4, 4, w // 4, 4).permute(0, 3, 5, 1, 2, 4).reshape(n, 16 * c, h // 4, w // 4)

    # ---------------------------------------------------------------- networks
    def fnet(self, x):
        _, F = _t()
        lrelu = lambda t: F.leaky_relu(t, 0.2)
        for k, (c1, c2) in enumerate(self.f_blocks):
            x = lrelu(self.conv(lrelu(self.conv(x, c1)), c2))
            x = F.max_pool2d(x, 2) if k < 3 else self.resize_bilinear_legacy_x2(x)
        x = lrelu(self.conv(x, self.f_o1))
        return __import__("torch").tanh(self.conv(x, self.f_o2)) * 24.0

    def generator(self, x):
        _, F = _t()
        lr = x[:, :3]
        net = F.relu(self.conv(x, self.g_in))
        for c1, c2 in self.g_res:
            net = net + self.conv(F.relu(self.conv(net, c1)), c2)
        net = F.relu(self.tconv_same_s2(net, self.g_t1))
        net = F.relu(self.tconv_same_s2(net, self.g_t2))
        return self.conv(net, self.g_out) + self.bicubic_four(lr)  # = deprocess(preprocess(.))

    def run(self, lr_float_frames: list[np.ndarray]) -> list[np.ndarray]:
        """lr frames: HxWx3 float32 RGB in [0,1]. Returns uint8 RGB HR frames (official truncation)."""
        torch, F = _t()
        seq = lr_float_frames[5:0:-1] + list(lr_float_frames)
        h, w = seq[0].shape[:2]
        oh, ow = h - h // 8 * 8, w - w // 8 * 8
        pre_in = torch.zeros(1, 3, h, w, device=self.device)
        pre_gen = torch.zeros(1, 3, 4 * h, 4 * w, device=self.device)
        pre_warp = torch.zeros_like(pre_gen)
        outs = []
        with torch.no_grad():
            for i, f in enumerate(seq):
                cur = torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)[None].float().to(self.device)
                if i != 0:  # before_ops: warp previous output with FNet(prev LR, cur LR)
                    fl = self.fnet(torch.cat([pre_in, cur], 1))
                    if oh:
                        fl = torch.cat([fl, fl.flip(-2)[..., :oh, :]], -2)
                    if ow:
                        fl = torch.cat([fl, fl.flip(-1)[..., :ow]], -1)
                    pre_warp = self.dense_image_warp(pre_gen, self.upscale_four(fl * 4.0))
                out = self.generator(torch.cat([cur, self.space_to_depth4(pre_warp)], 1))
                pre_in, pre_gen = cur, out
                if i >= 5:
                    o = out[0].permute(1, 2, 0).cpu().numpy()
                    outs.append(np.clip(o * 255.0, 0, 255).astype(np.uint8))
        return outs
