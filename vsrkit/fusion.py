"""Addendum C pixel/detail fusion. Pixel H0 endpoints are exact.

Detail alpha=1 is F+HP(G-F), generally not G: preserving F low frequencies is
the purpose of that distinct main method. Functions operate on RGB [0,255].
"""
from __future__ import annotations
import numpy as np
from .uncertainty import gaussian, y01
from .temporal import warp


def _alpha(alpha, shape):
    a = np.asarray(alpha, dtype=np.float64)
    if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
        raise ValueError("alpha must be finite and in [0,1]")
    if a.ndim == 2:
        a = a[..., None]
    return np.broadcast_to(a, shape)


def pixel_mix(fidelity, generated, alpha):
    """H0 / pixel ablation; preserve exact F/G values at both endpoint pixels."""
    f, g = np.asarray(fidelity), np.asarray(generated)
    if f.shape != g.shape:
        raise ValueError("branch shapes differ")
    a = _alpha(alpha, f.shape)
    mixed = f.astype(np.float64) + a * (g.astype(np.float64) - f)
    return np.where(a == 0, f, np.where(a == 1, g, mixed))


def highpass(image, sigma=2.0):
    x = np.asarray(image, dtype=np.float64)
    return x - gaussian(x, sigma)


def detail_mix(fidelity, generated, alpha):
    f, g = np.asarray(fidelity), np.asarray(generated)
    if f.shape != g.shape:
        raise ValueError("branch shapes differ")
    a = _alpha(alpha, f.shape)
    mixed = f.astype(np.float64) + a * highpass(g.astype(np.float64) - f, 2.0)
    return np.where(a == 0, f, mixed)


def structure_coherence(fidelity):
    """Structure tensor: Sobel gradients, Gaussian sigma=1.5 HR, coherence [0,1]."""
    import cv2
    y = y01(fidelity)
    gx = cv2.Sobel(y, cv2.CV_64F, 1, 0, ksize=3, scale=1/8,
                   borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(y, cv2.CV_64F, 0, 1, ksize=3, scale=1/8,
                   borderType=cv2.BORDER_REFLECT_101)
    xx, yy, xy = (gaussian(v, 1.5) for v in (gx*gx, gy*gy, gx*gy))
    trace = xx + yy
    result = np.zeros_like(trace)
    np.divide(np.sqrt(np.maximum((xx-yy)**2 + 4*xy**2, 0)), trace + 1e-12,
              out=result, where=trace > 0)
    return np.clip(result, 0, 1)


def uncertainty_alpha(uncertainty, tau):
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be frozen, finite and positive")
    u = np.asarray(uncertainty, dtype=np.float64)
    if not np.isfinite(u).all() or np.any(u < 0):
        raise ValueError("uncertainty must be finite and nonnegative")
    return 1.0 - np.clip(u / tau, 0, 1)


def combined_uncertainty(maps, taus):
    """Normalize each named U with its calibration-frozen tau, then take max."""
    if set(maps) != set(taus) or not maps:
        raise ValueError("provide matching nonempty map/tau dictionaries")
    return np.maximum.reduce([1.0 - uncertainty_alpha(maps[k], taus[k]) for k in maps])


def fusion_alpha(uncertainty, tau, fidelity, *, coherence=True,
                 previous_alpha=None, backward_flow=None, valid_mask=None):
    """U gate -> optional structure gate -> spatial sigma2 -> temporal .5/.5.

    At invalid warp locations use the current gate; first frame has spatial only.
    Occluded U_tmp pixels (valid_mask=False) conservatively receive alpha=0.
    """
    alpha = uncertainty_alpha(uncertainty, tau)
    if valid_mask is not None:
        alpha = np.where(valid_mask, alpha, 0.0)
    if coherence:
        alpha *= 1.0 - structure_coherence(fidelity)
    alpha = np.clip(gaussian(alpha, 2.0), 0, 1)
    if valid_mask is not None:
        # Spatial convolution must not reactivate invalid U_tmp locations.
        alpha = np.where(valid_mask, alpha, 0.0)
    if previous_alpha is not None:
        if backward_flow is None:
            raise ValueError("temporal smoothing requires F-derived backward flow")
        previous, inside = warp(previous_alpha, backward_flow)
        valid = inside if valid_mask is None else inside & valid_mask
        alpha = np.where(valid, 0.5*alpha + 0.5*previous, alpha)
    return np.clip(alpha, 0, 1)


def to_uint8(image):
    return np.clip(np.floor(np.asarray(image) + 0.5), 0, 255).astype(np.uint8)
