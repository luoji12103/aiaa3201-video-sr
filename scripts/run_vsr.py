#!/usr/bin/env python3
"""Run a pretrained CNN model (vsrkit.vsr_models.REGISTRY) on a registered dataset (external checkpoints)."""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsrkit import PROTOCOL_VERSION
from vsrkit.io import DATASETS, STORE, dump_json, read_seq, seq_dirs, write_frame
from vsrkit.vsr_models import REGISTRY, build, run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--model", required=True, choices=sorted(REGISTRY))
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    cfg = DATASETS[a.dataset]
    if cfg["scale"] != 4:
        raise ValueError("Registered CNN checkpoints are native x4 only; no implicit x2 rescale")
    root = STORE / "runs" / a.model / a.dataset
    model = build(a.model, a.device)
    for seq in a.seqs or cfg["seqs"]:
        _, lr_dir = seq_dirs(a.dataset, seq)
        names, lr = read_seq(lr_dir)
        if str(a.device).startswith("cuda"): torch.cuda.synchronize()
        t0 = time.time()
        out = run(a.model, lr, a.device, model)
        if str(a.device).startswith("cuda"): torch.cuda.synchronize()
        dt = time.time() - t0
        for n, f in zip(names, out):
            write_frame(root / seq / n, f)
        dump_json(root / seq / "run.json", {
            "model": a.model, "registry": REGISTRY[a.model], "dataset": a.dataset, "seq": seq,
            "n_frames": len(out), "lr_dir": str(lr_dir), "protocol": PROTOCOL_VERSION,
            "device": a.device, "cuda_visible": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
            "wall_s_total_incl_h2d": dt, "torch": torch.__version__,
            "checkpoint": str(STORE / "weights" / REGISTRY[a.model]["ckpt"]),
            "recorded_provenance": "store/weights/SOURCES.txt and existing SHA256SUMS (not recomputed)",
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"{a.model} {a.dataset} {seq}: {len(out)} frames {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
