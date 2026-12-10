"""Addendum C uncertainty and descriptive calibration; GT is only an error target.

Images use RGB [0,255], Y uses BT.601 limited range /255. Standard deviation is
population std (correction=0). No function estimating uncertainty accepts GT.
"""
from __future__ import annotations
import numpy as np

from .metrics import rgb2y
from .temporal import warp, fb_mask, raft_flow

MAP_SIGMA = 2.0
REMOVAL_FRACTIONS = np.linspace(0.0, 0.99, 101)


def y01(image):
    return rgb2y(np.asarray(image)) / 255.0


def gaussian(image, sigma=MAP_SIGMA):
    import cv2
    return cv2.GaussianBlur(np.asarray(image, dtype=np.float64), (0, 0),
                            sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


class RunningMoments:
    """Welford accumulator; memory independent of ensemble/sequence length."""
    def __init__(self):
        self.n = 0
        self.mean = None
        self.m2 = None

    def update(self, value):
        x = np.asarray(value, dtype=np.float64)
        if self.n == 0:
            self.mean = x.copy()
            self.m2 = np.zeros_like(x)
        else:
            if x.shape != self.mean.shape:
                raise ValueError("ensemble shapes differ")
            delta = x - self.mean
            self.mean += delta / (self.n + 1)
            self.m2 += delta * (x - self.mean)
        self.n += 1

    def std(self):
        if not self.n:
            raise ValueError("empty ensemble")
        return np.sqrt(np.maximum(self.m2 / self.n, 0.0))


def ensemble_std(images, smooth=True):
    stats = RunningMoments()
    for image in images:
        stats.update(y01(image))
    std = stats.std()
    return gaussian(std) if smooth else std


def fidelity_flow(current_f, previous_f, device=None):
    """Backward flow current->previous, with existing RAFT C_T_V2 FB mask."""
    backward = raft_flow(current_f, previous_f, device)
    forward = raft_flow(previous_f, current_f, device)
    return backward, fb_mask(backward, forward)


def masked_gaussian(value, mask, sigma=MAP_SIGMA):
    """Normalized convolution prevents invalid/occluded pixels bleeding into valid ones."""
    valid = np.asarray(mask, dtype=bool)
    numerator = gaussian(np.where(valid, value, 0.0), sigma)
    denominator = gaussian(valid.astype(np.float64), sigma)
    result = np.zeros_like(numerator)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def temporal_uncertainty(current_g, previous_g, current_f, previous_f, device=None):
    flow, mask = fidelity_flow(current_f, previous_f, device)
    previous, inside = warp(y01(previous_g), flow)
    mask &= inside
    u = masked_gaussian(np.abs(y01(current_g) - previous), mask)
    return u, mask, flow


def spatial_error(generated, gt):
    """Calibration-only target, never called by uncertainty estimation."""
    return gaussian(np.abs(y01(generated) - y01(gt)))


def temporal_error(current_g, previous_g, current_gt, previous_gt, flow, mask):
    """Calibration-only target; flow/mask must come from GT, never from generated outputs."""
    wg, inside_g = warp(y01(previous_g), flow)
    wt, inside_gt = warp(y01(previous_gt), flow)
    valid = mask & inside_g & inside_gt
    residual = (y01(current_g) - wg) - (y01(current_gt) - wt)
    return masked_gaussian(np.abs(residual), valid), valid


def sparsification_curve(uncertainty, error, mask=None, fractions=REMOVAL_FRACTIONS):
    """Deterministic stable sorting; random curve is its exact expected error.

    101 fractions uniformly spanning [0,.99]; remove floor(f*N) highest values, integrate via
    trapezoids over those fractions (no extrapolated endpoint at 1).
    Ties use input row-major order; oracle sorts the actual error descending.
    """
    from scipy.stats import spearmanr
    u, e = np.asarray(uncertainty).ravel(), np.asarray(error).ravel()
    if u.shape != e.shape:
        raise ValueError("uncertainty and error must have matching shapes")
    valid = np.ones(e.shape, bool) if mask is None else np.asarray(mask, bool).ravel()
    if valid.shape != e.shape:
        raise ValueError("mask shape differs")
    if not np.isfinite(u[valid]).all() or not np.isfinite(e[valid]).all():
        raise ValueError("non-finite values in valid calibration pixels")
    u, e = u[valid], e[valid]
    if not e.size:
        raise ValueError("no valid calibration pixels")
    fractions = np.asarray(fractions, dtype=np.float64)
    if fractions.ndim != 1 or np.any(fractions < 0) or np.any(fractions >= 1) or np.any(np.diff(fractions) <= 0):
        raise ValueError("fractions must increase in [0,1)")
    removed = np.floor(fractions * e.size).astype(np.int64)
    def curve(order):
        ordered = e[order]
        tail = np.cumsum(ordered[::-1], dtype=np.float64)[::-1]
        return tail[removed] / (e.size - removed)
    predicted = curve(np.argsort(-u, kind="stable"))
    oracle = curve(np.argsort(-e, kind="stable"))
    random = np.full(fractions.shape, e.mean(dtype=np.float64))
    aurc_u = float(np.trapz(predicted, fractions))
    aurc_random = float(np.trapz(random, fractions))
    aurc_oracle = float(np.trapz(oracle, fractions))
    denominator = aurc_random - aurc_oracle
    constant_error = np.ptp(e) == 0
    nsg = (aurc_random - aurc_u) / denominator if denominator > 0 and not constant_error else None
    rho = None if np.ptp(u) == 0 or constant_error else float(spearmanr(u, e).statistic)
    return {"n_pixels": int(e.size), "removal_fractions": fractions.tolist(),
            "curve_uncertainty": predicted.tolist(), "curve_random": random.tolist(),
            "curve_oracle": oracle.tolist(), "aurc_uncertainty": aurc_u,
            "aurc_random": aurc_random, "aurc_oracle": aurc_oracle,
            "nsg": nsg, "spearman_descriptive": rho,
            "std_correction": 0, "sorting": "descending stable; row-major tie order"}
