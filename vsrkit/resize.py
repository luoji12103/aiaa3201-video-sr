"""MATLAB-compatible bicubic imresize, Lanczos, and synthetic degradations (protocol section 2).

`imresize` reproduces MATLAB `imresize(..., 'bicubic')` (a = -0.5 kernel, antialiasing on
downscale, symmetric boundary), the convention used to make REDS/Vid4 BIx4 LR frames.
"""
from __future__ import annotations
import numpy as np
from PIL import Image


def _cubic(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x); ax2 = ax * ax; ax3 = ax2 * ax
    return ((1.5 * ax3 - 2.5 * ax2 + 1) * (ax <= 1)
            + (-0.5 * ax3 + 2.5 * ax2 - 4 * ax + 2) * ((ax > 1) & (ax <= 2)))


def _contrib(in_len: int, out_len: int, scale: float, antialias: bool = True):
    kw = 4.0
    aa = antialias and scale < 1
    if aa:
        kw = kw / scale
    x = np.arange(1, out_len + 1, dtype=np.float64)
    u = x / scale + 0.5 * (1 - 1 / scale)
    left = np.floor(u - kw / 2)
    p = int(np.ceil(kw)) + 2
    ind = left[:, None] + np.arange(p, dtype=np.float64)[None, :]
    dist = u[:, None] - ind
    w = scale * _cubic(dist * scale) if aa else _cubic(dist)
    w = w / w.sum(axis=1, keepdims=True)
    keep = np.any(w != 0, axis=0)
    w, ind = w[:, keep], ind[:, keep].astype(np.int64) - 1  # 0-based
    ind = np.where(ind < 0, -ind - 1, ind)                     # symmetric padding
    ind = np.where(ind >= in_len, 2 * in_len - ind - 1, ind)
    return w, ind


def _resize_axis(img: np.ndarray, axis: int, out_len: int, scale: float, antialias: bool):
    w, ind = _contrib(img.shape[axis], out_len, scale, antialias)
    x = np.moveaxis(img, axis, 0)
    out = np.einsum("op,op...->o...", w, x[ind])
    return np.moveaxis(out, 0, axis)


def imresize(img: np.ndarray, scale: float | None = None, out_hw: tuple[int, int] | None = None,
             antialias: bool = True) -> np.ndarray:
    """MATLAB-style bicubic resize of HxW[xC] array. uint8 in -> uint8 out (round half up)."""
    is_u8 = img.dtype == np.uint8
    x = img.astype(np.float64)
    h, w = img.shape[:2]
    if out_hw is None:
        out_hw = (int(np.ceil(h * scale)), int(np.ceil(w * scale)))
    sh, sw = (out_hw[0] / h, out_hw[1] / w) if scale is None else (scale, scale)
    # MATLAB resizes the dimension with the smaller scale first.
    order = [0, 1] if sh <= sw else [1, 0]
    for ax in order:
        x = _resize_axis(x, ax, out_hw[ax], (sh, sw)[ax], antialias)
    if is_u8:
        return np.clip(np.floor(x + 0.5), 0, 255).astype(np.uint8)
    return x


def lanczos(img: np.ndarray, scale: int) -> np.ndarray:
    """PIL Lanczos-3 upscale of uint8 RGB."""
    h, w = img.shape[:2]
    return np.asarray(Image.fromarray(img).resize((w * scale, h * scale), Image.LANCZOS), dtype=np.uint8)


def gaussian_kernel(size: int = 13, sigma: float = 1.6) -> np.ndarray:
    r = np.arange(size, dtype=np.float64) - (size - 1) / 2
    g = np.exp(-(r ** 2) / (2 * sigma ** 2))
    k = np.outer(g, g)
    return k / k.sum()


def degrade_bd(img: np.ndarray, scale: int = 4, sigma: float = 1.6, size: int = 13) -> np.ndarray:
    """BD: Gaussian blur (reflect border) then take every `scale`-th pixel from (0,0)."""
    import cv2
    k = gaussian_kernel(size, sigma)
    blurred = cv2.filter2D(img.astype(np.float64), -1, k, borderType=cv2.BORDER_REFLECT)
    lr = blurred[::scale, ::scale]
    return np.clip(np.floor(lr + 0.5), 0, 255).astype(np.uint8)


def degrade_bi(img: np.ndarray, scale: int = 4) -> np.ndarray:
    return imresize(img, 1.0 / scale)
