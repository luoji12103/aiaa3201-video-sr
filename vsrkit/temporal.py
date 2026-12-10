"""Temporal metrics (protocol section 5): tLPIPS, tOF, warping error, static flicker excess, slices."""
from __future__ import annotations
import numpy as np

from .metrics import lpips_model, rgb2y, to_tensor, _device


def tecogan_crop(img: np.ndarray) -> np.ndarray:
    """TecoGAN metrics.py crop_8x8: centred crop to multiples of 32 with >= 16 px total margin."""
    oh, ow = img.shape[:2]
    h, w = (oh // 32) * 32, (ow // 32) * 32
    while h > oh - 16:
        h -= 32
    while w > ow - 16:
        w -= 32
    y, x = (oh - h) // 2, (ow - w) // 2
    return img[y:y + h, x:x + w]


def consecutive_lpips(frames, device=None) -> list[float]:
    """LPIPS(f_t, f_{t-1}) for t = 1..T-1 on TecoGAN-cropped frames."""
    import torch
    m = lpips_model(device=device)
    out, prev = [], None
    with torch.no_grad():
        for f in frames:
            cur = to_tensor(tecogan_crop(f), device)
            if prev is not None:
                out.append(float(m(cur, prev).item()))
            prev = cur
    return out


def tlpips(out_frames, gt_frames, device=None) -> tuple[float, list[float]]:
    lo, lg = consecutive_lpips(out_frames, device), consecutive_lpips(gt_frames, device)
    per = [abs(a - b) for a, b in zip(lo, lg)]
    return float(np.mean(per)), per


def farneback(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    import cv2
    ga, gb = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), cv2.cvtColor(b, cv2.COLOR_RGB2GRAY)
    return cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def tof(out_frames, gt_frames) -> tuple[float, list[float]]:
    per = []
    for t in range(1, len(out_frames)):
        fo = tecogan_crop(farneback(out_frames[t - 1], out_frames[t]))
        fg = tecogan_crop(farneback(gt_frames[t - 1], gt_frames[t]))
        per.append(float(np.sqrt(((fg - fo) ** 2).sum(-1)).mean()))
    return float(np.mean(per)), per


# ---------------------------------------------------------------- RAFT flow and warping

_RAFT = {}


def raft_model(device=None):
    dev = str(_device(device))
    if dev not in _RAFT:
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        _RAFT[dev] = raft_large(weights=Raft_Large_Weights.C_T_V2, progress=False).to(dev).eval()
    return _RAFT[dev]


def raft_flow(a: np.ndarray, b: np.ndarray, device=None) -> np.ndarray:
    """Flow from frame a to frame b (HxWx2, x then y), RAFT-large C_T_V2, 12 iterations."""
    import torch
    import torch.nn.functional as F
    h, w = a.shape[:2]
    ph, pw = max((-h) % 8, 128 - h), max((-w) % 8, 128 - w)  # RAFT needs >= 128 px and /8
    ta, tb = to_tensor(a, device), to_tensor(b, device)
    if ph or pw:
        ta = F.pad(ta, (0, pw, 0, ph), mode="replicate"); tb = F.pad(tb, (0, pw, 0, ph), mode="replicate")
    with torch.no_grad():
        flow = raft_model(device)(ta, tb, num_flow_updates=12)[-1]
    return flow[0, :, :h, :w].permute(1, 2, 0).float().cpu().numpy()


def warp(img: np.ndarray, flow: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Backward warp: out(x) = img(x + flow(x)), bilinear. Returns (warped, inside-frame mask)."""
    import cv2
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx + flow[..., 0], gy + flow[..., 1]
    src = img.astype(np.float32)
    out = cv2.remap(src, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    inside = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    return out, inside


def fb_mask(f_fw: np.ndarray, f_bw: np.ndarray) -> np.ndarray:
    """Forward-backward consistency (Sundaram 2010) with in-frame check. f_fw: t->t-1, f_bw: t-1->t."""
    bw_w, inside = warp(f_bw, f_fw)
    lhs = ((f_fw + bw_w) ** 2).sum(-1)
    rhs = 0.01 * ((f_fw ** 2).sum(-1) + (bw_w ** 2).sum(-1)) + 0.5
    return (lhs < rhs) & inside


def reference_flows(ref_frames, device=None) -> list[dict]:
    """For t = 1..T-1: flow t->t-1, consistency mask and flow magnitude on the reference sequence."""
    res = []
    for t in range(1, len(ref_frames)):
        f_fw = raft_flow(ref_frames[t], ref_frames[t - 1], device)
        f_bw = raft_flow(ref_frames[t - 1], ref_frames[t], device)
        res.append({"flow": f_fw.astype(np.float16), "mask": fb_mask(f_fw, f_bw),
                    "mag": np.sqrt((f_fw ** 2).sum(-1)).astype(np.float16)})
    return res


def warping_error(frames, flows, region: list[np.ndarray] | None = None) -> tuple[float, list[float]]:
    """E_t = sum M ||O_t - W(O_{t-1})||^2 / (3 sum M), RGB in [0,1]."""
    per = []
    for t in range(1, len(frames)):
        fl = flows[t - 1]
        wprev, _ = warp(frames[t - 1].astype(np.float32) / 255.0, fl["flow"].astype(np.float32))
        m = fl["mask"] if region is None else fl["mask"] & region[t]
        d = ((frames[t].astype(np.float32) / 255.0 - wprev) ** 2).sum(-1)
        n = m.sum()
        per.append(float((d * m).sum() / (3 * n)) if n else float("nan"))
    return float(np.nanmean(per)), per


def static_flicker_excess(frames, ref_frames, flows, region: list[np.ndarray] | None = None,
                          mag_thr: float = 0.5, dy_thr: float = 2.0) -> tuple[float, list[float], float]:
    """SFE: mean over static pixels of max(0, |dY_out| - |dY_ref|). Returns (mean, per-frame, static fraction)."""
    per, frac = [], []
    yo_prev, yr_prev = rgb2y(frames[0]), rgb2y(ref_frames[0])
    for t in range(1, len(frames)):
        yo, yr = rgb2y(frames[t]), rgb2y(ref_frames[t])
        dyr = np.abs(yr - yr_prev)
        s = (flows[t - 1]["mag"].astype(np.float32) < mag_thr) & (dyr < dy_thr)
        if region is not None:
            s &= region[t]
        n = s.sum(); frac.append(n / s.size)
        exc = np.maximum(0.0, np.abs(yo - yo_prev) - dyr)
        per.append(float(exc[s].mean()) if n else float("nan"))
        yo_prev, yr_prev = yo, yr
    return float(np.nanmean(per)), per, float(np.mean(frac))


def xt_slice(frames, row: int) -> np.ndarray:
    """Stack row `row` of every frame: T x W x 3 uint8 (y-t slices: pass transposed frames)."""
    return np.stack([f[row] for f in frames], 0)


def signed_tlpips(out_frames, gt_frames, device=None):
    """Mean LPIPS(SR_t,SR_prev)-LPIPS(GT_t,GT_prev), within one clip.

    Negative is insufficient temporal change; positive is excess change.
    The unsigned tLPIPS is mean absolute of the same pairwise differences.
    """
    if len(out_frames)!=len(gt_frames) or len(out_frames)<2:
        raise ValueError("aligned sequence of at least two frames required")
    delta=np.asarray(consecutive_lpips(out_frames,device))-np.asarray(consecutive_lpips(gt_frames,device))
    return {"tlpips":float(np.abs(delta).mean()),
            "signed_d_sr_minus_d_gt":float(delta.mean()),"n_pairs":len(delta)}
