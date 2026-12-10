#!/usr/bin/env python3
"""Run the TecoGAN port (vsrkit.tecogan) on a registered dataset; frames + run.json to store/runs/tecogan."""
from __future__ import annotations
import argparse, os, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsrkit import PROTOCOL_VERSION
from vsrkit.io import DATASETS, STORE, dump_json, read_seq, seq_dirs, write_frame
from vsrkit.tecogan import TecoGAN

VARS = STORE / "weights/tecogan_official/tecogan_vars.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--n", type=int, default=0, help="limit frames (validation)")
    ap.add_argument("--out-name", default="tecogan")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    model = TecoGAN(VARS, a.device)
    root = STORE / "runs" / a.out_name / a.dataset
    for seq in a.seqs or DATASETS[a.dataset]["seqs"]:
        _, lr_dir = seq_dirs(a.dataset, seq)
        names, lr = read_seq(lr_dir)
        if a.n:
            names, lr = names[:a.n], lr[:a.n]
        t0 = time.time()
        out = model.run([f.astype(np.float32) / 255.0 for f in lr])
        dt = time.time() - t0
        for n, f in zip(names, out):
            write_frame(root / seq / n, f)
        dump_json(root / seq / "run.json", {"model": "tecogan (official TF weights, PyTorch port)", "dataset": a.dataset,
                  "seq": seq, "n_frames": len(out), "lr_dir": str(lr_dir), "protocol": PROTOCOL_VERSION,
                  "weights": str(VARS), "source": "vsrkit/tecogan.py",
                  "recorded_provenance": "store/weights/SOURCES.txt and historical manifests (not recomputed)",
                  "tf32": False, "wall_s_total": dt, "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
                  "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"tecogan {a.dataset} {seq}: {len(out)} frames {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
