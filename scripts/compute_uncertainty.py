#!/usr/bin/env python3
"""Generate/reuse uncertainty maps and optionally calibrate spatial/temporal/both.

GT is used only for explicit calibration targets. Temporal calibration reuses
the original accepted GT flow cache; only new U_tmp generation invokes F-RAFT.
Shift/pert maps are read directly from ensemble NPZs. Seed NPY caches are reused.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit.io import DATASETS, STORE, cache_key, dump_json, list_frames, read_frame
from vsrkit.uncertainty import (ensemble_std, temporal_uncertainty, spatial_error,
                               temporal_error, sparsification_curve)


def seed_uncertainty(method_dirs, name):
    return ensemble_std(read_frame(Path(directory)/name) for directory in method_dirs)


def frame_names_match(source, expected):
    if [fp.name for fp in list_frames(source)] != expected:
        raise ValueError(f"source frames differ from registered LR: {source}")


def accepted_gt_flows(dataset, seq, n_frames):
    path = STORE/"cache/flows"/cache_key(dataset)/f"{seq}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"original GT flow cache absent: {path}; no GT-RAFT fallback")
    with np.load(path) as z:
        flow, mask = z["flow"], z["mask"]
    if len(flow) != n_frames-1 or len(mask) != n_frames-1:
        raise ValueError(f"GT flow cache length differs: {path}")
    return flow, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--kind", choices=["seed", "shift", "pert", "tmp"], required=True)
    ap.add_argument("--generated-method", default="vosr2-fixed-s0")
    ap.add_argument("--fidelity-method", default="basicvsrpp-reds")
    ap.add_argument("--seed-methods", nargs=3,
                    default=["vosr2-fixed-s0", "vosr2-fixed-s1", "vosr2-fixed-s2"])
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--device", default="cuda", help="only used by new U_tmp F-flow generation")
    ap.add_argument("--calibrate-target", choices=["spatial", "temporal", "both"])
    ap.add_argument("--out-root", type=Path)
    a = ap.parse_args()
    cfg = DATASETS[a.dataset]
    targets = ["spatial", "temporal"] if a.calibrate_target == "both" else [a.calibrate_target] if a.calibrate_target else []
    if targets and cfg["class"] != "FR":
        raise ValueError("FR calibration requires registered GT")
    root = a.out_root or STORE/"cache/uncertainty"/a.dataset/a.generated_method/a.kind
    results = {target: {"dataset": a.dataset, "uncertainty": f"U_{a.kind}",
               "target": target, "sequences": {}, "std_correction": 0,
               "y": "BT601 limited range /255", "gaussian_sigma_hr": 2} for target in targets}
    for seq in a.seqs or cfg["seqs"]:
        destination = root/seq
        names = [fp.name for fp in list_frames(STORE/"data"/cfg["lr"].format(seq=seq))]
        generated = STORE/"runs"/a.generated_method/a.dataset/seq
        fidelity = STORE/"runs"/a.fidelity_method/a.dataset/seq
        seed_dirs = [STORE/"runs"/method/a.dataset/seq for method in a.seed_methods]
        seed_cache = STORE/"cache/uncertainty"/a.dataset/seq/"U_seed"
        ensemble = STORE/"runs"/f"vosr2-{a.kind}-ensemble-s0"/a.dataset/seq
        reuse_tmp = False
        if destination.exists():
            document = json.loads((destination/"run.json").read_text())
            if document.get("status") != "complete":
                raise ValueError(f"partial uncertainty evidence retained, cannot overwrite: {destination}")
            if a.kind == "tmp":
                if (document["generated_method"], document["fidelity_method"]) != (a.generated_method, a.fidelity_method):
                    raise ValueError("cached U_tmp branch provenance differs")
                if document.get("flow_direction", "current_to_previous") != "current_to_previous":
                    raise ValueError("cached U_tmp flow direction differs")
                reuse_tmp = True
        for target in targets:
            if (destination/f"calibration-{target}.json").exists():
                raise FileExistsError(f"accepted curve already exists; do not rerun: {destination}/calibration-{target}.json")
        reuse_seed = a.kind == "seed" and seed_cache.exists()
        if reuse_seed and sorted(p.stem for p in seed_cache.glob("*.npy")) != sorted(Path(n).stem for n in names):
            raise ValueError(f"partial/different seed map cache: {seed_cache}")
        if a.kind == "seed" and not reuse_seed:
            for directory in seed_dirs:
                frame_names_match(directory, names)
            seed_cache.mkdir(parents=True)
        if a.kind in ("shift", "pert"):
            frame_names_match(ensemble, names)
            if json.loads((ensemble/"run.json").read_text()).get("status") != "complete":
                raise ValueError("ensemble source incomplete")
        if a.kind == "tmp" and not reuse_tmp:
            frame_names_match(generated, names)
            frame_names_match(fidelity, names)
        if targets:
            frame_names_match(generated, names)
            gt_dir = STORE/"data"/cfg["gt"].format(seq=seq)
            frame_names_match(gt_dir, names)
        else:
            gt_dir = None
        gt_flows = accepted_gt_flows(a.dataset, seq, len(names)) if "temporal" in targets else None
        destination.mkdir(parents=True, exist_ok=True)
        metadata = {"dataset": a.dataset, "seq": seq, "kind": a.kind,
                    "n_frames": len(names), "generated_method": a.generated_method,
                    "fidelity_method": a.fidelity_method, "seed_methods": a.seed_methods if a.kind == "seed" else None,
                    "status": "complete" if reuse_tmp else "incomplete", "uncertainty_gt_used": False,
                    "map_storage": str(seed_cache if a.kind == "seed" else ensemble if a.kind in ("shift", "pert") else destination),
                    "std_correction": 0, "y": "BT601 limited range /255", "gaussian_sigma_hr": 2,
                    "gt_flow": "original accepted cache only; no recomputation",
                    "flow_direction": "current_to_previous" if a.kind == "tmp" else None,
                    "flow_estimator": "torchvision RAFT-large C_T_V2; F-derived FB mask" if a.kind == "tmp" else None}
        if not (destination/"run.json").exists():
            dump_json(destination/"run.json", metadata)
        previous_g = previous_f = previous_gt = None
        arrays = {target: {"u": [], "e": []} for target in targets}
        for index, name in enumerate(names):
            stem = Path(name).stem
            current_g = read_frame(generated/name) if targets or (a.kind == "tmp" and not reuse_tmp) else None
            if a.kind == "seed":
                if reuse_seed:
                    u = np.load(seed_cache/f"{stem}.npy").astype(np.float64)
                else:
                    u = seed_uncertainty(seed_dirs, name)
                    np.save(seed_cache/f"{stem}.npy", u.astype(np.float32))
                mask = np.ones(u.shape, bool)
            elif a.kind in ("shift", "pert"):
                with np.load(ensemble/f"{stem}.npz") as z:
                    u = z["std_y"].astype(np.float64)
                mask = np.ones(u.shape, bool)
            elif reuse_tmp:
                with np.load(destination/f"{stem}.npz") as z:
                    u, mask = z["uncertainty"].astype(np.float64), z["mask"].astype(bool)
            else:
                current_f = read_frame(fidelity/name)
                if previous_f is None:
                    u = np.zeros(current_f.shape[:2], np.float64)
                    mask = np.zeros(u.shape, bool)
                    flow = np.zeros((*u.shape, 2), np.float32)
                else:
                    u, mask, flow = temporal_uncertainty(current_g, previous_g, current_f, previous_f, a.device)
                np.savez_compressed(destination/f"{stem}.npz", uncertainty=u.astype(np.float32),
                                    mask=mask, flow=flow.astype(np.float32))
                previous_f = current_f
            if targets:
                current_gt = read_frame(gt_dir/name)
                if current_gt.shape != current_g.shape or u.shape != current_gt.shape[:2]:
                    raise ValueError(f"calibration shape differs: {seq}/{name}")
                for target in targets:
                    if target == "spatial":
                        error, valid = spatial_error(current_g, current_gt), mask
                    elif previous_gt is None:
                        continue
                    else:
                        flow, gt_mask = gt_flows[0][index-1].astype(np.float32), gt_flows[1][index-1]
                        error, valid = temporal_error(current_g, previous_g, current_gt, previous_gt, flow, gt_mask)
                        valid &= mask
                    arrays[target]["u"].append(u[valid].astype(np.float32))
                    arrays[target]["e"].append(error[valid].astype(np.float32))
                previous_gt = current_gt
            previous_g = current_g
        for target in targets:
            values = arrays[target]
            result = sparsification_curve(np.concatenate(values["u"]), np.concatenate(values["e"]))
            results[target]["sequences"][seq] = result
            dump_json(destination/f"calibration-{target}.json", result)
        if not reuse_tmp:
            metadata["status"] = "complete"
            dump_json(destination/"run.json", metadata)
        print(a.dataset, seq, a.kind, "maps/targets complete", flush=True)
    for target in targets:
        dump_json(root/f"calibration-{target}.json", results[target])


if __name__ == "__main__":
    main()
