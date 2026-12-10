"""Spatial metrics (protocol section 4): PSNR-Y/RGB, SSIM-Y, LPIPS, FID/KID."""
from __future__ import annotations
import numpy as np

CROP = 4


def rgb2y(img: np.ndarray) -> np.ndarray:
    """BT.601 limited-range Y in [16, 235] (float64) from uint8/float RGB in [0, 255]."""
    x = img.astype(np.float64)
    return (x[..., 0] * 65.481 + x[..., 1] * 128.553 + x[..., 2] * 24.966) / 255.0 + 16.0


def crop(img: np.ndarray, c: int = CROP) -> np.ndarray:
    return img[c:-c, c:-c] if c > 0 else img


def psnr(a: np.ndarray, b: np.ndarray, y: bool = True, c: int = CROP) -> float:
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    a, b = crop(a, c), crop(b, c)
    if y:
        a, b = rgb2y(a), rgb2y(b)
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def _ssim_2d(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = cv2.getGaussianKernel(11, 1.5)
    win = k @ k.T
    f = lambda x: cv2.filter2D(x, -1, win)[5:-5, 5:-5]  # valid region
    mu1, mu2 = f(a), f(b)
    s11, s22, s12 = f(a * a) - mu1 ** 2, f(b * b) - mu2 ** 2, f(a * b) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return float(m.mean())


def ssim(a: np.ndarray, b: np.ndarray, y: bool = True, c: int = CROP) -> float:
    a, b = crop(a, c), crop(b, c)
    if y:
        return _ssim_2d(rgb2y(a), rgb2y(b))
    return float(np.mean([_ssim_2d(a[..., i].astype(np.float64), b[..., i].astype(np.float64)) for i in range(3)]))


# ---------------------------------------------------------------- torch-based metrics (lazy)

_LPIPS = {}


def _device(device=None):
    import torch
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def to_tensor(img: np.ndarray, device=None):
    """uint8 HxWx3 -> 1x3xHxW float in [-1, 1]."""
    import torch
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)[None].float() / 127.5 - 1.0
    return t.to(_device(device))


def lpips_model(spatial: bool = False, device=None):
    key = (spatial, str(_device(device)))
    if key not in _LPIPS:
        import lpips
        m = lpips.LPIPS(net="alex", version="0.1", spatial=spatial, verbose=False).to(_device(device)).eval()
        _LPIPS[key] = m
    return _LPIPS[key]


def lpips_dist(a: np.ndarray, b: np.ndarray, c: int = CROP, device=None) -> float:
    import torch
    with torch.no_grad():
        return float(lpips_model(device=device)(to_tensor(crop(a, c), device), to_tensor(crop(b, c), device)).item())


def lpips_map(a: np.ndarray, b: np.ndarray, device=None) -> np.ndarray:
    """Spatial LPIPS map (HxW) without crop, for region-wise analysis."""
    import torch
    with torch.no_grad():
        m = lpips_model(spatial=True, device=device)(to_tensor(a, device), to_tensor(b, device))
    return m[0, 0].float().cpu().numpy()


# ---------------------------------------------------------------- FID / KID

_INC = {}


def inception_features(frames, batch: int = 32, device=None) -> np.ndarray:
    """pytorch-fid InceptionV3 pool3 features (N x 2048) for uint8 RGB frames (iterable)."""
    import torch
    from pytorch_fid.inception import InceptionV3
    dev = _device(device)
    if str(dev) not in _INC:
        _INC[str(dev)] = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    model = _INC[str(dev)]
    feats, buf = [], []

    def flush():
        x = torch.from_numpy(np.stack(buf)).permute(0, 3, 1, 2).float().div(255.0).to(dev)
        with torch.no_grad():
            feats.append(model(x)[0].squeeze(-1).squeeze(-1).cpu().numpy().astype(np.float64))
        buf.clear()

    for f in frames:
        if buf and f.shape != buf[0].shape:  # sequences may differ in size (e.g. Vid4 walk)
            flush()
        buf.append(f)
        if len(buf) == batch:
            flush()
    if buf:
        flush()
    return np.concatenate(feats, 0)


def fid_from_features(f1: np.ndarray, f2: np.ndarray) -> float:
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(f1.mean(0), np.cov(f1, rowvar=False),
                                            f2.mean(0), np.cov(f2, rowvar=False)))


def kid_from_features(f1: np.ndarray, f2: np.ndarray, n_subsets: int = 100, subset: int = 1000,
                      seed: int = 0) -> tuple[float, float]:
    """Unbiased polynomial-kernel MMD^2 (KID), mean and std over random subsets."""
    rng = np.random.default_rng(seed)
    m = min(subset, len(f1), len(f2))
    d = f1.shape[1]
    vals = []
    for _ in range(n_subsets):
        x = f1[rng.choice(len(f1), m, replace=False)]
        y = f2[rng.choice(len(f2), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3; kyy = (y @ y.T / d + 1) ** 3; kxy = (x @ y.T / d + 1) ** 3
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                    - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))



def grid_values(image):
    """Full-frame HH phase ratio on equal-sized, valid supports (k=1,2,3)."""
    y=rgb2y(image); result=[]
    for k in (1,2,3):
        d=2**(k-1); block=2**k
        h=(y.shape[0]-d)//block*block; w=(y.shape[1]-d)//block*block
        if min(h,w)<=0: raise ValueError("frame too small for HH support")
        energies=[]
        for off in (0,d):
            v=y[off:off+h,off:off+w]
            for _ in range(k):
                a,b,c,e=v[::2,::2],v[::2,1::2],v[1::2,::2],v[1::2,1::2]
                hh=(a-b-c+e)/2; v=(a+b+c+e)/2
            energies.append(float(np.abs(hh).mean()))
        if not energies[1]>0: raise ValueError("undefined HH phase ratio")
        result.append(energies[0]/energies[1])
    return np.asarray(result)


def grid_k(frames, references):
    """Ratio of mean SR phase ratio to mean GT phase ratio, for each k."""
    sr=np.asarray([grid_values(x) for x in frames]).mean(0)
    gt=np.asarray([grid_values(x) for x in references]).mean(0)
    q={}
    for j in range(3):
        q[f"grid_{j+1}"]=float(sr[j]/gt[j])
        q[f"grid_raw_{j+1}"]=float(sr[j]); q[f"gt_grid_raw_{j+1}"]=float(gt[j])
    return q


_DISTS={}
def dists_dist(a,b,c=CROP,device=None):
    """DISTS on crop-4 RGB in [0,1], matching the course scoring code."""
    import torch
    from DISTS_pytorch import DISTS
    dev=str(_device(device))
    if dev not in _DISTS: _DISTS[dev]=DISTS().to(dev).eval()
    with torch.inference_mode():
        return float(_DISTS[dev]((to_tensor(crop(a,c),dev)+1)/2,
                                (to_tensor(crop(b,c),dev)+1)/2).item())
