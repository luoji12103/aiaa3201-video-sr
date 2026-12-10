"""Frame-sequence I/O, dataset registry and manifests (protocol section 3)."""
from __future__ import annotations
import hashlib, json, os
from pathlib import Path

import numpy as np
from PIL import Image

PHASE_ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("VCT_STORE", PHASE_ROOT / "store"))
IMG_EXT = {".png"}

# Dataset registry. Paths are relative to STORE/data. `deg` is the protocol degradation ID.
DATASETS = {
    "REDS4-BI4": {"gt": "REDS4/train_sharp/{seq}", "lr": "REDS4/train_sharp_bicubic/X4/{seq}",
                  "seqs": ["000", "011", "015", "020"], "deg": "BI4", "class": "FR", "scale": 4},
    "Vid4-BI4": {"gt": "Vid4/GT/{seq}", "lr": "Vid4/BIx4/{seq}",
                 "seqs": ["calendar", "city", "foliage", "walk"], "deg": "BI4", "class": "FR", "scale": 4},
    "Vid4-TG4": {"gt": "Vid4/GT/{seq}", "lr": "derived/Vid4-TG4/{seq}",
                 "seqs": ["calendar", "city", "foliage", "walk"], "deg": "TG4", "class": "FR", "scale": 4},
    "REDS4-TG4": {"gt": "REDS4/train_sharp/{seq}", "lr": "derived/REDS4-TG4/{seq}",
                  "seqs": ["000", "011", "015", "020"], "deg": "TG4", "class": "FR", "scale": 4},
    "REDS4-DOFbg-BI4": {"gt": "derived/REDS4-DOFbg/GT/{seq}", "lr": "derived/REDS4-DOFbg/BI4/{seq}",
                        "seqs": ["000", "011", "015", "020"], "deg": "BI4", "class": "FR", "scale": 4,
                        "mask_D": "derived/REDS4-DOFbg/mask_D.png", "mask_nonD": "derived/REDS4-DOFbg/mask_nonD.png"},
    "REDS4-DOFfull-BI4": {"gt": "derived/REDS4-DOFfull/GT/{seq}", "lr": "derived/REDS4-DOFfull/BI4/{seq}",
                          "seqs": ["000", "011", "015", "020"], "deg": "BI4", "class": "FR", "scale": 4},
    **{f"SHIFT-s{k}": {"gt": f"derived/SHIFT/s{k}/GT/{{seq}}", "lr": f"derived/SHIFT/s{k}/BI4/{{seq}}",
                       "seqs": ["000", "011", "015", "020"], "deg": "BI4", "class": "FR", "scale": 4, "shift_lr_px": k}
       for k in (1, 2, 4)},
    "Vid4-BD4": {"gt": "Vid4/GT/{seq}", "lr": "Vid4/BDx4/{seq}",
                 "seqs": ["calendar", "city", "foliage", "walk"], "deg": "BD4", "class": "FR", "scale": 4},
}

# PLAN-20261015-01 frozen splits: val IDs are distinct from REDS train IDs.
DATASETS.update({
 "REDS4-RD4": {"gt":"REDS4/train_sharp/{seq}","lr":"derived/REDS4-RD4/{seq}",
              "seqs":["000","011","015","020"],"deg":"RD4","class":"FR","scale":4},
 "REDS-val-BI4": {"gt":"REDS-val-BI4/val_sharp/{seq}","lr":"REDS-val-BI4/val_sharp_bicubic/X4/{seq}",
                 "seqs":["000","010","020","029"],"deg":"BI4","class":"FR","scale":4},
 "REDS-calibration-BI4": {"gt":"REDS-val-BI4/val_sharp/{seq}","lr":"REDS-val-BI4/val_sharp_bicubic/X4/{seq}",
                         "seqs":["003","008","017","026"],"deg":"BI4","class":"FR","scale":4},
 "REDS-calibration-RD4": {"gt":"REDS-val-BI4/val_sharp/{seq}","lr":"derived/REDS-calibration-RD4/{seq}",
                         "seqs":["003","008","017","026"],"deg":"RD4","class":"FR","scale":4},
})
# Approved D1 fixed30-frame inputs, distinct blurred GT cache per factor.
for _radius in (2,4,6,8,12):
 for _mode in ("full","bg"):
  _name=f"REDS4-D1-r{_radius}-{_mode}"
  DATASETS[_name]={"gt":f"derived/{_name}/GT/{{seq}}","lr":f"derived/{_name}/BI4/{{seq}}",
                  "seqs":["000","011","015","020"],"deg":"BI4","class":"FR","scale":4,
                  "mask_D":f"derived/{_name}/mask_D.png","mask_nonD":f"derived/{_name}/mask_nonD.png"}
# Optional public Vimeo selection; identifiers are relative paths under its root.
_vimeo_selection=STORE/"data/Vimeo-test-BI4/selection.json"
if _vimeo_selection.exists():
    seqs=json.loads(_vimeo_selection.read_text())["sequences"]
    DATASETS["Vimeo-test-BI4"]={"gt":"Vimeo-test-BI4/GT/{seq}",
        "lr":"Vimeo-test-BI4/BI4/{seq}","seqs":seqs,"deg":"BI4","class":"FR","scale":4}


def cache_key(dataset: str) -> str:
    """Cache namespace for GT-derived caches (flows, Inception features); legacy keys kept for REDS4/Vid4."""
    # Public val test and registered calibration use disjoint image sets.
    # Keep their set-level Inception caches separate; BI4/RD4 share calibration GT.
    if dataset == "REDS-val-BI4":
        return "REDS-val-test"
    if dataset in ("REDS-calibration-BI4", "REDS-calibration-RD4"):
        return "REDS-val-calibration"
    parts = DATASETS[dataset]["gt"].split("/")
    return parts[0] if parts[0] != "derived" else "derived_" + "_".join(parts[1:-2] if parts[1] == "SHIFT" else parts[1:2])


def list_frames(d: str | Path) -> list[Path]:
    d = Path(d)
    fs = sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)
    if not fs:
        raise FileNotFoundError(f"no frames in {d}")
    return fs


def read_frame(p: str | Path) -> np.ndarray:
    """Read an image as HxWx3 uint8 RGB."""
    with Image.open(p) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def write_frame(p: str | Path, img: np.ndarray) -> None:
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    if img.dtype != np.uint8:
        raise TypeError("write_frame expects uint8")
    tmp = p.with_name(p.name + ".part.png")
    Image.fromarray(img).save(tmp, compress_level=1)
    tmp.replace(p)


def read_seq(d: str | Path) -> tuple[list[str], list[np.ndarray]]:
    fs = list_frames(d)
    return [f.name for f in fs], [read_frame(f) for f in fs]


def seq_dirs(dataset: str, seq: str) -> tuple[Path | None, Path]:
    cfg = DATASETS[dataset]
    gt = None if cfg["gt"] is None else STORE / "data" / cfg["gt"].format(seq=seq)
    return gt, STORE / "data" / cfg["lr"].format(seq=seq)


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def seq_manifest(d: str | Path) -> dict:
    fs = list_frames(d)
    first = read_frame(fs[0])
    return {"dir": str(d), "n_frames": len(fs), "shape": list(first.shape),
            "frames": [{"name": f.name, "sha256": sha256_file(f)} for f in fs]}


def dump_json(p: str | Path, obj) -> None:
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False, default=float))
    tmp.replace(p)
