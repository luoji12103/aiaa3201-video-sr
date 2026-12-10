"""Pretrained CNN VSR/SISR models (OpenMMLab releases) with upstream test-time conventions.

Inputs/outputs are uint8 RGB frames; models see float RGB in [0, 1] (TDAN: x - 0.5), outputs are
clamped to [0, 1] and rounded as mmagic `tensor2img`. Sliding-window boundary padding follows the
upstream test pipelines (EDVR: reflection_circle; TDAN: reflection).
"""
from __future__ import annotations
import numpy as np

from .io import STORE


REGISTRY = {
    "edsr": dict(arch="edsr", kind="image", ckpt="edsr_x4c64b16_1x16_300k_div2k_20200608-3c2af8a3.pth",
                 kw=dict(in_channels=3, out_channels=3, mid_channels=64, num_blocks=16, upscale_factor=4,
                         res_scale=1, rgb_mean=[0.4488, 0.4371, 0.4040], rgb_std=[1.0, 1.0, 1.0]),
                 train="DIV2K BI x4", course_part=1),
    "edvr-m": dict(arch="edvr", kind="window", n=5, padding="reflection_circle",
                   ckpt="edvrm_x4_8x4_600k_reds_20210625-e29b71b5.pth",
                   kw=dict(in_channels=3, out_channels=3, mid_channels=64, num_frames=5, deform_groups=8,
                           num_blocks_extraction=5, num_blocks_reconstruction=10, center_frame_idx=2, with_tsa=True),
                   train="REDS BI x4 (REDS4 held out)", course_part=2),
    "edvr-l": dict(arch="edvr", kind="window", n=5, padding="reflection_circle",
                   ckpt="edvrl_c128b40_8x8_lr2e-4_600k_reds4_20220104-4509865f.pth",
                   kw=dict(in_channels=3, out_channels=3, mid_channels=128, num_frames=5, deform_groups=8,
                           num_blocks_extraction=5, num_blocks_reconstruction=40, center_frame_idx=2, with_tsa=True),
                   train="REDS BI x4 (REDS4 held out)", course_part=2),
    "basicvsrpp-reds": dict(arch="basicvsrpp", kind="recurrent",
                            ckpt="basicvsr_plusplus_c64n7_8x1_600k_reds4_20210217-db622b2f.pth",
                            kw=dict(mid_channels=64, num_blocks=7, is_low_res_input=True, spynet_pretrained=None,
                                    cpu_cache_length=50), train="REDS BI x4 (REDS4 held out)", course_part="ref"),
    "basicvsrpp-vimeo-bi": dict(arch="basicvsrpp", kind="recurrent",
                                ckpt="basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bi_20210305-4ef437e2.pth",
                                kw=dict(mid_channels=64, num_blocks=7, is_low_res_input=True, spynet_pretrained=None,
                                        cpu_cache_length=50), train="Vimeo-90K BI x4", course_part="ref"),
    "basicvsrpp-vimeo-bd": dict(arch="basicvsrpp", kind="recurrent",
                                ckpt="basicvsr_plusplus_c64n7_8x1_300k_vimeo90k_bd_20210305-ab315ab1.pth",
                                kw=dict(mid_channels=64, num_blocks=7, is_low_res_input=True, spynet_pretrained=None,
                                        cpu_cache_length=50), train="Vimeo-90K BD x4", course_part="ref"),
    "basicvsr-reds": dict(arch="basicvsr", kind="recurrent", ckpt="basicvsr_reds4_20120409-0e599677.pth",
                          kw=dict(mid_channels=64, num_blocks=30, spynet_pretrained=None),
                          train="REDS BI x4 (REDS4 held out)", course_part="ref"),
    "tdan-bi": dict(arch="tdan", kind="window", n=5, padding="reflection", norm_shift=0.5,
                    ckpt="tdan_vimeo90k_bix4_20210528-739979d9.pth", kw=dict(), train="Vimeo-90K BI x4",
                    course_part="reading-list"),
    "tdan-bd": dict(arch="tdan", kind="window", n=5, padding="reflection", norm_shift=0.5,
                    ckpt="tdan_vimeo90k_bdx4_20210528-c53ab844.pth", kw=dict(), train="Vimeo-90K BD x4",
                    course_part="reading-list"),
}

# Official GAN checkpoint test setting: threshold5, as mmagic published config comment.
REGISTRY["realbasicvsr"] = dict(
    arch="realbasicvsr", kind="recurrent",
    ckpt="realbasicvsr_c64b20_1x30x8_lr5e-5_150k_reds_20211104-52f77c2c.pth",
    kw=dict(mid_channels=64, num_propagation_blocks=20, num_cleaning_blocks=20,
            dynamic_refine_thres=5, spynet_pretrained=None,
            is_fix_cleaning=False, is_sequential_cleaning=True),
    train="REDS real-world degradation, official RealBasicVSR GAN checkpoint; test cleaning threshold5",
    course_part="ref",
    source="open-mmlab/mmagic v1.2.0 configs/real_basicvsr/realbasicvsr_c64b20-1x30x8_8xb1-lr5e-5-150k_reds.py")


def frame_indices(t: int, T: int, n: int, padding: str) -> list[int]:
    """mmagic GenerateFrameIndiceswithPadding."""
    last, r, out = T - 1, n // 2, []
    for i in range(t - r, t + r + 1):
        if i < 0:
            j = {"replicate": 0, "reflection": -i, "reflection_circle": t + r - i}.get(padding, n + i)
        elif i > last:
            j = {"replicate": last, "reflection": 2 * last - i,
                 "reflection_circle": (t - r) - (i - last)}.get(padding, i - n)
        else:
            j = i
        out.append(j)
    return out


def build(name: str, device="cuda"):
    import torch
    cfg = REGISTRY[name]
    a = cfg["arch"]
    if a == "edsr":
        from .third_party.mmagic_vendor.edsr_net import EDSRNet as C
    elif a == "edvr":
        from .third_party.mmagic_vendor.edvr_net import EDVRNet as C
    elif a == "basicvsrpp":
        from .third_party.mmagic_vendor.basicvsr_plusplus_net import BasicVSRPlusPlusNet as C
    elif a == "realbasicvsr":
        from .third_party.mmagic_vendor.real_basicvsr_net import RealBasicVSRNet as C
    elif a == "basicvsr":
        from .third_party.mmagic_vendor.basicvsr_net import BasicVSRNet as C
    elif a == "tdan":
        from .third_party.mmagic_vendor.tdan_net import TDANNet as C
    else:
        raise KeyError(a)
    model = C(**cfg["kw"])
    ck = torch.load(STORE / "weights" / cfg["ckpt"], map_location="cpu", weights_only=False)
    prefix = "generator_ema." if name == "realbasicvsr" else "generator."
    sd = {k[len(prefix):]: v for k, v in ck["state_dict"].items() if k.startswith(prefix)}
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


def _to_t(frames, device):
    import torch
    x = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float().div(255.0)
    return x.to(device)


def _to_u8(t):
    import torch
    return [(f.clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).cpu().numpy() for f in t]


def run(name: str, lr_frames: list[np.ndarray], device="cuda", model=None) -> list[np.ndarray]:
    import torch
    cfg = REGISTRY[name]
    model = model or build(name, device)
    shift = cfg.get("norm_shift", 0.0)
    T = len(lr_frames)
    out = []
    with torch.no_grad():
        if cfg["kind"] == "image":
            for f in lr_frames:
                out += _to_u8(model(_to_t([f], device)))
        elif cfg["kind"] == "window":
            for t in range(T):
                idx = frame_indices(t, T, cfg["n"], cfg["padding"])
                x = _to_t([lr_frames[i] for i in idx], device)[None] - shift
                y = model(x)
                if isinstance(y, tuple):
                    y = y[0]
                out += _to_u8(y + shift)
        elif cfg["kind"] == "recurrent":
            y = model(_to_t(lr_frames, device)[None])
            out = _to_u8(y[0])
        else:
            raise KeyError(cfg["kind"])
    return out
