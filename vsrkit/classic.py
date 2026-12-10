"""Course Part 1 hand-crafted baselines: Bicubic, Lanczos, temporal multi-frame averaging, unsharp mask.

Multi-frame averaging follows correction C3 of REQUIREMENTS_RECONCILIATION.md: for each frame, a
weighted average over *temporal* neighbours of the bicubic-upscaled sequence, without motion
compensation (MFA) or with RAFT motion compensation (MFA-MC, an added ablation). At sequence ends
the weights of the available frames are renormalised. Parameters are fixed here, before results.
"""
from __future__ import annotations
import numpy as np

from .resize import imresize, lanczos

MFA_WEIGHTS = {3: np.array([1, 2, 1], np.float64) / 4, 5: np.array([1, 4, 6, 4, 1], np.float64) / 16}
USM_SIGMA, USM_AMOUNT = 1.0, 0.5


def bicubic_seq(lr_frames, scale=4):
    return [imresize(f, scale) for f in lr_frames]


def lanczos_seq(lr_frames, scale=4):
    return [lanczos(f, scale) for f in lr_frames]


def unsharp(img: np.ndarray, sigma: float = USM_SIGMA, amount: float = USM_AMOUNT) -> np.ndarray:
    import cv2
    x = img.astype(np.float64)
    blur = cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    return np.clip(np.floor(x + amount * (x - blur) + 0.5), 0, 255).astype(np.uint8)


def mfa_seq(up_frames, window: int = 3):
    """Temporal weighted average of upscaled frames (no alignment)."""
    w = MFA_WEIGHTS[window]; r = window // 2; T = len(up_frames)
    out = []
    for t in range(T):
        acc = np.zeros(up_frames[0].shape, np.float64); ws = 0.0
        for k in range(-r, r + 1):
            if 0 <= t + k < T:
                acc += w[k + r] * up_frames[t + k]; ws += w[k + r]
        out.append(np.clip(np.floor(acc / ws + 0.5), 0, 255).astype(np.uint8))
    return out


def mfa_mc_seq(up_frames, window: int = 3, device=None):
    """Motion-compensated MFA: neighbours warped to frame t by RAFT flow on the upscaled frames;
    pixels failing forward-backward consistency fall back to the centre frame."""
    from .temporal import raft_flow, warp, fb_mask
    w = MFA_WEIGHTS[window]; r = window // 2; T = len(up_frames)
    out = []
    for t in range(T):
        cur = up_frames[t].astype(np.float64)
        acc = w[r] * cur; ws = np.full(cur.shape[:2], w[r])
        for k in range(-r, r + 1):
            if k == 0 or not 0 <= t + k < T:
                continue
            f_fw = raft_flow(up_frames[t], up_frames[t + k], device)
            f_bw = raft_flow(up_frames[t + k], up_frames[t], device)
            m = fb_mask(f_fw, f_bw).astype(np.float64) * w[k + r]
            nb, _ = warp(up_frames[t + k].astype(np.float32), f_fw)
            acc += m[..., None] * nb; ws += m
        out.append(np.clip(np.floor(acc / ws[..., None] + 0.5), 0, 255).astype(np.uint8))
    return out


METHODS = {
    "bicubic": lambda lr, scale=4, **k: bicubic_seq(lr, scale),
    "lanczos": lambda lr, scale=4, **k: lanczos_seq(lr, scale),
    "mfa3": lambda lr, scale=4, **k: mfa_seq(bicubic_seq(lr, scale), 3),
    "mfa5": lambda lr, scale=4, **k: mfa_seq(bicubic_seq(lr, scale), 5),
    "mfa3-usm": lambda lr, scale=4, **k: [unsharp(f) for f in mfa_seq(bicubic_seq(lr, scale), 3)],
    "bicubic-usm": lambda lr, scale=4, **k: [unsharp(f) for f in bicubic_seq(lr, scale)],
    "mfa3-mc": lambda lr, device=None, scale=4, **k: mfa_mc_seq(bicubic_seq(lr, scale), 3, device),
}
