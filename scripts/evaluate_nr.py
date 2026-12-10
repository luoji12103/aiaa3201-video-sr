#!/usr/bin/env python3
"""No-reference (NR class) evaluation for real videos without HR, e.g. the self-filmed wild video.

Protocol v1 §1/§5/§6: never PSNR/SSIM/LPIPS/tLPIPS. Reports
  * WE with RAFT flow computed on B (bicubic-upscaled input), occlusion-masked, plus WE of B itself;
  * SFE against B (static = small flow on B and small |dY_B|);
  * cLPIPS (consecutive-frame LPIPS of the output; descriptive only, confounded by motion);
  * unpaired FID/KID against the REDS4 GT frame set (label: content mismatch).
Usage: evaluate_nr.py --lr-dir DIR --run-dir DIR --name NAME [--fid-ref REDS4-BI4]
Results: results/NR/<NAME>.json
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit import PROTOCOL_VERSION, metrics as M, temporal as T
from vsrkit.io import STORE, DATASETS, cache_key, dump_json, read_seq
from vsrkit.resize import imresize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fid-ref", default="REDS4-BI4")
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    ln, lr = read_seq(a.lr_dir)
    on, out = read_seq(a.run_dir)
    if ln != on:
        raise SystemExit("frame names differ between LR and run")
    b = [imresize(f, a.scale) for f in lr]
    if out[0].shape != b[0].shape:
        raise SystemExit(f"output {out[0].shape} != {a.scale}x input {b[0].shape}")
    fl = T.reference_flows(b, a.device)
    we, we_pf = T.warping_error(out, fl)
    we_b, _ = T.warping_error(b, fl)
    sfe, sfe_pf, sfrac = T.static_flicker_excess(out, b, fl)
    clp = T.consecutive_lpips(out, a.device)
    res = {"name": a.name, "class": "NR", "protocol": PROTOCOL_VERSION, "lr_dir": a.lr_dir, "run_dir": a.run_dir,
           "n_frames": len(out), "we": we, "we_bicubic_ref": we_b, "sfe_vs_bicubic": sfe, "static_fraction": sfrac,
           "clpips_mean_descriptive": float(np.mean(clp)),
           "per_frame": {"we": we_pf, "sfe": sfe_pf, "clpips": clp}}
    ref = STORE / "cache" / "inception" / f"{cache_key(a.fid_ref)}.npy"
    if ref.exists():
        fo = M.inception_features(out, device=a.device); fr = np.load(ref)
        res["fid_unpaired_vs_" + a.fid_ref] = M.fid_from_features(fo, fr)
        res["kid_unpaired_vs_" + a.fid_ref] = M.kid_from_features(fo, fr)
        res["fid_note"] = "unpaired, content mismatch; descriptive only"
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump_json(PHASE / "results" / "NR" / f"{a.name}.json", res)
    print({k: v for k, v in res.items() if k not in ("per_frame",)})


if __name__ == "__main__":
    main()
