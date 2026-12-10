#!/usr/bin/env python3
"""Create derived LR sets from GT with a registered degradation (TG4 = official TecoGAN downsampling)."""
from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsrkit.io import DATASETS, STORE, dump_json, list_frames, read_frame, seq_manifest, write_frame
from vsrkit.tecogan import degrade_tg4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=[k for k, v in DATASETS.items() if v["lr"].startswith("derived/")])
    a = ap.parse_args()
    cfg = DATASETS[a.dataset]
    assert cfg["deg"] == "TG4"
    for seq in cfg["seqs"]:
        gt_dir = STORE / "data" / cfg["gt"].format(seq=seq)
        out_dir = STORE / "data" / cfg["lr"].format(seq=seq)
        for f in list_frames(gt_dir):
            lr = degrade_tg4(read_frame(f))
            write_frame(out_dir / f.name, np.clip(np.floor(lr + 0.5), 0, 255).astype(np.uint8))
        dump_json(out_dir / "derived.json", {"from": str(gt_dir), "degradation": "TG4: cv2.GaussianBlur(float32, (0,0), 1.5) then [::4, ::4], round half up to uint8",
                                             "manifest": seq_manifest(out_dir)})
        print(a.dataset, seq, "done", flush=True)


if __name__ == "__main__":
    main()
