#!/usr/bin/env python3
"""Apply frozen WP3 fusion to held-out sequences. This script never reads GT.

Calibration choice JSON must be frozen before outputs. H0 endpoints link existing
branch frames; H1/H2/H3 always use historical G and the selected H* map taus.
"""
from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path
import sys
import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit.io import DATASETS, STORE, dump_json, list_frames, read_frame, write_frame
from vsrkit.fusion import combined_uncertainty, detail_mix, fusion_alpha, pixel_mix, to_uint8

QUANTILES = [0.50, 0.75, 0.90, 0.95]
MAP_NAMES = ("shift", "pert", "tmp")
H0 = {"H0-a0": 0.0, "H0-a025": 0.25, "H0-a050": 0.50,
      "H0-a075": 0.75, "H0-a1": 1.0}
METHODS = [*H0, "H1", "H2", "H3", "Hstar", "Hstar-minus-t",
           "Hstar-minus-px", "Hstar-minus-C"]
METHOD_IDS = {method: f"fusion-{method}" for method in METHODS}
SINGLE_MAP = {"H1": "shift", "H2": "tmp", "H3": "pert"}


class SequenceSources:
    def __init__(self, dataset, seq, *, fidelity_method="basicvsrpp-reds",
                 generated_method="vosr2-fixed-s0", need_maps=True, need_gbar=True, map_names=MAP_NAMES):
        self.dataset, self.seq = dataset, seq
        self.fidelity_method, self.generated_method = fidelity_method, generated_method
        self.f = STORE/"runs"/fidelity_method/dataset/seq
        self.g = STORE/"runs"/generated_method/dataset/seq
        self.gbar = STORE/"runs/vosr2-shift-ensemble-s0"/dataset/seq
        self.pert = STORE/"runs/vosr2-pert-ensemble-s0"/dataset/seq
        self.tmp = STORE/"cache/uncertainty"/dataset/generated_method/"tmp"/seq
        cfg = DATASETS[dataset]
        if seq not in cfg["seqs"]:
            raise ValueError(f"sequence not registered: {dataset}/{seq}")
        self.names = [p.name for p in list_frames(STORE/"data"/cfg["lr"].format(seq=seq))]
        for source in (self.f, self.g):
            if [p.name for p in list_frames(source)] != self.names:
                raise ValueError(f"source frame names/count differ: {source}")
        self.need_maps, self.need_gbar = need_maps, need_gbar
        self.map_names = tuple(map_names) if need_maps else ()
        required = []
        if need_gbar or "shift" in self.map_names:
            required.append(self.gbar)
        if "pert" in self.map_names:
            required.append(self.pert)
        if "tmp" in self.map_names:
            required.append(self.tmp)
        for source in required:
            document = json.loads((source/"run.json").read_text())
            if document.get("status") != "complete":
                raise ValueError(f"required uncertainty/ensemble source incomplete: {source}")
            if source == self.tmp and (document.get("generated_method"), document.get("fidelity_method")) != (generated_method, fidelity_method):
                raise ValueError("U_tmp cache branch provenance differs from requested F/G")
            if source == self.tmp and document.get("flow_direction", "current_to_previous") != "current_to_previous":
                raise ValueError("U_tmp cache flow direction differs")
            actual = sorted(p.stem for p in source.glob("*.npz"))
            if actual != sorted(Path(name).stem for name in self.names):
                raise ValueError(f"required map frames differ: {source}")

    def frame(self, name):
        f, g = read_frame(self.f/name), read_frame(self.g/name)
        if f.shape != g.shape:
            raise ValueError(f"branch shapes differ: {self.dataset}/{self.seq}/{name}")
        frame = {"name": name, "f": f, "g": g}
        stem = Path(name).stem
        if "shift" in self.map_names or self.need_gbar:
            with np.load(self.gbar/f"{stem}.npz") as z:
                if self.need_gbar:
                    frame["gbar"] = z["mean_rgb"].astype(np.float64)
                if "shift" in self.map_names:
                    shift = z["std_y"].astype(np.float64)
        if self.need_maps:
            maps = {}
            if "shift" in self.map_names:
                maps["shift"] = shift
            if "pert" in self.map_names:
                with np.load(self.pert/f"{stem}.npz") as z:
                    maps["pert"] = z["std_y"].astype(np.float64)
            if "tmp" in self.map_names:
                with np.load(self.tmp/f"{stem}.npz") as z:
                    maps["tmp"] = z["uncertainty"].astype(np.float64)
                    frame["mask"] = z["mask"].astype(bool)
                    frame["flow"] = z["flow"].astype(np.float32)
                if frame["mask"].shape != f.shape[:2] or frame["flow"].shape != (*f.shape[:2], 2):
                    raise ValueError(f"F-flow/mask shapes differ: {name}")
            frame["maps"] = maps
            if any(value.shape != f.shape[:2] for value in maps.values()):
                raise ValueError(f"uncertainty shapes differ: {name}")
        if self.need_gbar and frame["gbar"].shape != f.shape:
            raise ValueError(f"Gbar shape differs: {name}")
        return frame


def frozen_alpha(frame, taus, previous_alpha=None, *, coherence=True, temporal=True, single=None):
    if single is None:
        uncertainty = combined_uncertainty(frame["maps"], taus)
        tau = 1.0
        mask = frame["mask"]
    else:
        uncertainty, tau = frame["maps"][single], taus[single]
        mask = frame["mask"] if single == "tmp" else None
    return fusion_alpha(uncertainty, tau, frame["f"], coherence=coherence,
                        previous_alpha=previous_alpha if temporal else None,
                        backward_flow=frame["flow"] if temporal and previous_alpha is not None else None,
                        valid_mask=mask)


def synthesize(frame, method, selected, previous_alpha=None):
    if method in H0:
        return to_uint8(pixel_mix(frame["f"], frame["g"], H0[method])), None
    single = SINGLE_MAP.get(method)
    if single is not None:
        alpha = frozen_alpha(frame, selected["taus"], coherence=False, temporal=False, single=single)
        return to_uint8(detail_mix(frame["f"], frame["g"], alpha)), alpha
    alpha = frozen_alpha(frame, selected["taus"], previous_alpha,
                         coherence=method != "Hstar-minus-C", temporal=method != "Hstar-minus-t")
    generated = frame["g"] if selected["generated_branch"] == "G" else frame["gbar"]
    operation = pixel_mix if method == "Hstar-minus-px" else detail_mix
    return to_uint8(operation(frame["f"], generated, alpha)), alpha


def load_choice(path, dataset, seqs, fold=None):
    document = json.loads(Path(path).read_text())
    if document.get("state") != "frozen" or document.get("selected") is None:
        raise ValueError("calibration has no frozen feasible choice; cannot run test fusion")
    if fold is not None and document["fold"] != fold:
        raise ValueError("requested fold does not match frozen choice")
    selected = document["selected"]
    if selected["quantile"] not in QUANTILES or set(selected["taus"]) != set(MAP_NAMES):
        raise ValueError("choice differs from the fixed quantile/map grid")
    if selected["generated_branch"] not in ("G", "Gbar"):
        raise ValueError("unregistered generator branch")
    if any(not np.isfinite(tau) or tau <= 0 for tau in selected["taus"].values()):
        raise ValueError("invalid frozen map tau")
    scores = [selected.get(key) for key in ("mean_lpips", "mean_we", "mean_we_gt_floor", "we_over_gt")]
    if any(value is None or not np.isfinite(value) for value in scores) or scores[2] <= 0 or scores[3] > 1.2:
        raise ValueError("frozen choice lacks a finite feasible calibration score")
    if selected["taus"] != document["taus_by_quantile"].get(str(selected["quantile"])):
        raise ValueError("selected taus differ from the recorded quantile")
    allowed = {item["dataset"]: item["seqs"] for item in document["application_sets"]}
    if dataset not in allowed or not set(seqs) <= set(allowed[dataset]):
        raise ValueError("test sequences overlap calibration or are outside the registered application split")
    if dataset in ("REDS4-BI4", "REDS4-RD4"):
        train_sequences = {seq for item in document["calibration_sets"]
                           if item["dataset"] in ("REDS4-BI4", "REDS4-RD4") for seq in item["seqs"]}
        if set(seqs) & train_sequences:
            raise ValueError("REDS test clips overlap calibration content across BI4/RD4 tracks")
    train_gt = {str((STORE/"data"/DATASETS[item["dataset"]]["gt"].format(seq=seq)).resolve())
                for item in document["calibration_sets"] for seq in item["seqs"]}
    test_gt = {str((STORE/"data"/DATASETS[dataset]["gt"].format(seq=seq)).resolve()) for seq in seqs}
    if train_gt & test_gt:
        raise ValueError("test GT content overlaps registered calibration source across tracks")
    return document


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--seqs", nargs="+")
    ap.add_argument("--calibration-config", type=Path)
    ap.add_argument("--fold")
    ap.add_argument("--methods", "--method", nargs="+", choices=METHODS, default=METHODS)
    ap.add_argument("--fidelity-method", default="basicvsrpp-reds")
    ap.add_argument("--generated-method", default="vosr2-fixed-s0")
    ap.add_argument("--output-root", type=Path, default=STORE/"runs")
    ap.add_argument("--samples", nargs="*", default=[], metavar="SEQ/FILENAME")
    a = ap.parse_args()
    needs_choice = any(method not in H0 for method in a.methods)
    choice = None
    if needs_choice:
        if a.calibration_config is None:
            raise ValueError("provide --calibration-config for uncertainty fusion")
        preliminary = json.loads(a.calibration_config.read_text())
        allowed = {item["dataset"]: item["seqs"] for item in preliminary["application_sets"]}
        seqs = a.seqs or allowed.get(a.dataset, [])
        if not seqs:
            raise ValueError("no held-out sequences in this configuration")
        choice = load_choice(a.calibration_config, a.dataset, seqs, a.fold)
        if (choice["fidelity_method"], choice["generated_method"]) != (a.fidelity_method, a.generated_method):
            raise ValueError("branch model names differ from calibration")
    else:
        seqs = a.seqs or DATASETS[a.dataset]["seqs"]
    selected = choice["selected"] if choice else None
    need_gbar = needs_choice and selected["generated_branch"] == "Gbar" and any(
        method.startswith("Hstar") for method in a.methods)
    samples = set(a.samples)
    map_names = MAP_NAMES if any(method.startswith("Hstar") for method in a.methods) else tuple(
        dict.fromkeys(SINGLE_MAP[method] for method in a.methods if method in SINGLE_MAP))
    for seq in seqs:
        sources = SequenceSources(a.dataset, seq, fidelity_method=a.fidelity_method,
                                  generated_method=a.generated_method,
                                  need_maps=needs_choice, need_gbar=need_gbar, map_names=map_names)
        outputs = {method: a.output_root/METHOD_IDS[method]/a.dataset/seq for method in a.methods}
        for destination in outputs.values():
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite fusion: {destination}")
        documents = {}
        for method, destination in outputs.items():
            destination.mkdir(parents=True)
            documents[method] = {"status": "incomplete", "method": METHOD_IDS[method],
                "dataset": a.dataset, "seq": seq, "n_frames": len(sources.names),
                "fidelity_method": a.fidelity_method, "generated_method": a.generated_method,
                "alpha_constant": H0.get(method), "calibration_choice": str(a.calibration_config) if choice else None,
                "calibration_fold": choice["fold"] if choice else None,
                "calibration_frozen_at_utc": choice["frozen_at_utc"] if choice else None,
                "selected": selected, "single_map_generator": "G" if method in SINGLE_MAP else None,
                "generated_branch_used": "G" if method in H0 or method in SINGLE_MAP else selected["generated_branch"],
                "mixing": "pixel" if method in H0 or method == "Hstar-minus-px" else "detail",
                "coherence_enabled": method.startswith("Hstar") and method != "Hstar-minus-C",
                "temporal_alpha_enabled": method.startswith("Hstar") and method != "Hstar-minus-t",
                "uncertainty_maps": [SINGLE_MAP[method]] if method in SINGLE_MAP else list(MAP_NAMES) if method.startswith("Hstar") else [],
                "hp_sigma_hr": 2, "spatial_alpha_sigma_hr": 2,
                "uncertainty_gt_used": False, "test_gt_used": False,
                "quantization": "clip[0,255], round half up; H0 endpoints link existing PNGs"}
            dump_json(destination/"run.json", documents[method])
        previous = {method: None for method in a.methods}
        for name in sources.names:
            frame = sources.frame(name)
            for method, destination in outputs.items():
                if method in ("H0-a0", "H0-a1"):
                    source = (sources.f if method == "H0-a0" else sources.g)/name
                    (destination/name).symlink_to(os.path.relpath(source, destination))
                    continue
                output, alpha = synthesize(frame, method, selected, previous[method])
                write_frame(destination/name, output)
                previous[method] = alpha
                if alpha is not None and f"{seq}/{name}" in samples:
                    sample = destination/"samples"/f"{Path(name).stem}.npz"
                    sample.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(sample, alpha=alpha.astype(np.float32))
            print(a.dataset, seq, name, "fusion complete", flush=True)
        for method, destination in outputs.items():
            documents[method].update(status="complete", finished_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            dump_json(destination/"run.json", documents[method])


if __name__ == "__main__":
    main()
