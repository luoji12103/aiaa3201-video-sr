#!/usr/bin/env python3
"""Run a Part 1 classic method on a registered dataset; writes PNG frames + run.json to store/runs."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit import PROTOCOL_VERSION
from vsrkit.io import DATASETS, STORE, dump_json, read_seq, seq_dirs, write_frame
from vsrkit.classic import METHODS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=0, help="explicit frame limit for verification")
    ap.add_argument("--output-root", type=Path, help="separate verification output root")
    a = ap.parse_args()
    cfg = DATASETS[a.dataset]
    root = (a.output_root or STORE / "runs" / a.method / a.dataset)
    src = Path(__file__).resolve().parents[1] / "vsrkit"
    for seq in a.seqs or cfg["seqs"]:
        _, lr_dir = seq_dirs(a.dataset, seq)
        names, lr = read_seq(lr_dir)
        if a.n: names, lr = names[:a.n], lr[:a.n]
        t0 = time.time()
        out = METHODS[a.method](lr, device=a.device, scale=cfg["scale"])
        dt = time.time() - t0
        for n, f in zip(names, out):
            write_frame(root / seq / n, f)
        dump_json(root / seq / "run.json", {
            "method": a.method, "dataset": a.dataset, "seq": seq, "n_frames": len(out), "upscale": cfg["scale"],
            "lr_dir": str(lr_dir), "protocol": PROTOCOL_VERSION, "wall_s_total_cpu": dt,
            "source_files": [str(p.relative_to(PHASE)) for p in sorted(src.glob("*.py"))],
            "source_protocol": "docs/ADDENDUM_C_20261015.md; no routine new hashes",
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"{a.method} {a.dataset} {seq}: {len(out)} frames in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
