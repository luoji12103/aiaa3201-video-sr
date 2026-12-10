#!/usr/bin/env python3
"""Evaluate a method's output frames on a registered FR dataset (protocol sections 4-5).

Writes results/<dataset>/<method>.json (small; synced) with per-frame, per-sequence and dataset
aggregates. Reference flows (RAFT on GT) and GT Inception features are cached in store/cache.
"""
from __future__ import annotations
import argparse, fcntl, sys, tempfile, time
from pathlib import Path

import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit import PROTOCOL_VERSION
from vsrkit.io import DATASETS, STORE, cache_key, dump_json, read_frame, read_seq, seq_dirs
from vsrkit import metrics as M, temporal as T


def cached_flows(dataset, seq, gt, device):
    p = STORE / "cache" / "flows" / cache_key(dataset) / f"{seq}.npz"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_name(p.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if p.exists():
            with np.load(p) as z:
                flow, mask, mag = z["flow"], z["mask"], z["mag"]
            return [{"flow": flow[i], "mask": mask[i], "mag": mag[i]} for i in range(len(mask))]
        fl = T.reference_flows(gt, device)
        with tempfile.NamedTemporaryFile(mode="wb", dir=p.parent, prefix=p.name + ".",
                                         suffix=".tmp", delete=False) as tmp:
            np.savez(tmp, flow=np.stack([f["flow"] for f in fl]), mask=np.stack([f["mask"] for f in fl]),
                     mag=np.stack([f["mag"] for f in fl]))
        Path(tmp.name).replace(p)
        return fl


def cached_gt_features(dataset, gts, device):
    p = STORE / "cache" / "inception" / f"{cache_key(dataset)}.npy"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.with_name(p.name + ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if p.exists():
            return np.load(p)
        f = M.inception_features([fr for seq in gts for fr in seq], device=device)
        with tempfile.NamedTemporaryFile(mode="wb", dir=p.parent, prefix=p.name + ".",
                                         suffix=".tmp", delete=False) as tmp:
            np.save(tmp, f)
        Path(tmp.name).replace(p)
        return f


def bootstrap_ci(vals, n=10000, seed=0):
    v = np.asarray(vals, np.float64)
    if len(v) < 4:
        return None
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--method", required=True)
    ap.add_argument("--run-dir", help="default store/runs/<method>/<dataset>")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-fid", action="store_true")
    a = ap.parse_args()
    cfg = DATASETS[a.dataset]
    assert cfg["class"] == "FR", "NR evaluation uses evaluate_nr.py"
    run = Path(a.run_dir) if a.run_dir else STORE / "runs" / a.method / a.dataset
    res = {"method": a.method, "dataset": a.dataset, "protocol": PROTOCOL_VERSION, "run_dir": str(run),
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sequences": {}}
    all_out, all_gt = [], []
    for seq in cfg["seqs"]:
        gt_dir, _ = seq_dirs(a.dataset, seq)
        gn, gt = read_seq(gt_dir)
        on, out = read_seq(run / seq)
        if gn != on:
            raise SystemExit(f"frame names differ for {seq}: {len(gn)} GT vs {len(on)} out")
        if out[0].shape != gt[0].shape:
            raise SystemExit(f"shape mismatch {seq}: {out[0].shape} vs GT {gt[0].shape}")
        pf = {"psnr_y": [M.psnr(o, g) for o, g in zip(out, gt)],
              "psnr_rgb": [M.psnr(o, g, y=False) for o, g in zip(out, gt)],
              "ssim_y": [M.ssim(o, g) for o, g in zip(out, gt)],
              "lpips": [M.lpips_dist(o, g, device=a.device) for o, g in zip(out, gt)],
              # literature convention (mmagic REDS4/Vid4 tables: no border crop); sanity check only
              "lit_psnr_y_c0": [M.psnr(o, g, c=0) for o, g in zip(out, gt)],
              "lit_ssim_y_c0": [M.ssim(o, g, c=0) for o, g in zip(out, gt)],
              "lit_psnr_rgb_c0": [M.psnr(o, g, y=False, c=0) for o, g in zip(out, gt)]}
        tl, tl_pf = T.tlpips(out, gt, a.device)
        to, to_pf = T.tof(out, gt)
        fl = cached_flows(a.dataset, seq, gt, a.device)
        we, we_pf = T.warping_error(out, fl)
        we_gt, _ = T.warping_error(gt, fl)
        sfe, sfe_pf, sfrac = T.static_flicker_excess(out, gt, fl)
        regional = {}
        if "mask_D" in cfg:  # known region masks (protocol addendum A), never derived from outputs
            for rn in ("D", "nonD"):
                m = read_frame(STORE / "data" / cfg[f"mask_{rn}"])[..., 0] > 127
                reg = [m] * len(out)
                regional[f"we_{rn}"], _ = T.warping_error(out, fl, reg)
                regional[f"we_gt_{rn}"], _ = T.warping_error(gt, fl, reg)
                regional[f"sfe_{rn}"], _, regional[f"static_fraction_{rn}"] = T.static_flicker_excess(out, gt, fl, reg)
        s = {k: float(np.mean(v)) for k, v in pf.items()}
        s.update(regional)
        s.update({"tlpips": tl, "tlpips_x100": 100 * tl, "tof": to, "tof_x10": 10 * to, "we": we,
                  "we_gt_floor": we_gt, "sfe": sfe, "static_fraction": sfrac, "n_frames": len(out),
                  "per_frame": {**pf, "tlpips": tl_pf, "tof": to_pf, "we": we_pf, "sfe": sfe_pf}})
        res["sequences"][seq] = s
        print(f"{a.method} {a.dataset} {seq}: PSNR-Y {s['psnr_y']:.3f} SSIM {s['ssim_y']:.4f} "
              f"LPIPS {s['lpips']:.4f} tLP100 {100 * tl:.3f} tOF10 {10 * to:.3f} WE {we:.5f} SFE {sfe:.3f}", flush=True)
        if not a.no_fid:
            all_out.append(out); all_gt.append(gt)
    keys = ["psnr_y", "psnr_rgb", "ssim_y", "lpips", "lit_psnr_y_c0", "lit_ssim_y_c0", "lit_psnr_rgb_c0", "tlpips_x100", "tof_x10", "we", "we_gt_floor", "sfe"]
    seqs = res["sequences"]
    keys += [k for k in next(iter(seqs.values())) if k.startswith(("we_D", "we_nonD", "we_gt_D", "we_gt_nonD", "sfe_D", "sfe_nonD"))]
    agg = {}
    for k in keys:
        vals = [seqs[s][k] for s in seqs]
        worse_high = not (k.startswith("psnr") or k.startswith("ssim") or k.startswith("lit_"))
        worst = max(seqs, key=lambda s: seqs[s][k]) if worse_high else min(seqs, key=lambda s: seqs[s][k])
        agg[k] = {"mean": float(np.mean(vals)), "worst_seq": worst, "worst": seqs[worst][k], "ci95": bootstrap_ci(vals)}
    if not a.no_fid:
        fo = M.inception_features([f for s in all_out for f in s], device=a.device)
        fg = cached_gt_features(a.dataset, all_gt, a.device)
        kid_m, kid_s = M.kid_from_features(fo, fg)
        agg["fid"] = {"value": M.fid_from_features(fo, fg), "n_frames": len(fo)}
        agg["kid"] = {"mean": kid_m, "std": kid_s}
    res["aggregate"] = agg
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump_json(PHASE / "results" / a.dataset / f"{a.method}.json", res)
    print("AGG", {k: (round(v["mean"], 5) if "mean" in v else round(v["value"], 3)) for k, v in agg.items()}, flush=True)


if __name__ == "__main__":
    main()
