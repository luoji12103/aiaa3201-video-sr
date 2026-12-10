#!/usr/bin/env python3
"""REDS4-RD4: official mmagic blur -> MATLAB BI4 -> Gaussian noise -> x264.

No fallback degradation. Requires unmodified mmagic blur_kernels.py, NumPy,
SciPy, OpenCV and ffmpeg/libx264. Run through scripts/run_bg.sh for full data.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit.io import DATASETS, STORE, dump_json, list_frames, read_frame
from vsrkit.resize import imresize


def official_kernels(root):
    if root:
        source = Path(root).resolve() / "mmagic/datasets/transforms/blur_kernels.py"
        if not source.is_file():
            raise FileNotFoundError(f"official mmagic blur kernels not found: {source}")
        spec = importlib.util.spec_from_file_location("official_mmagic_blur_kernels", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, str(source)
    # Import the official module only: import failure must remain visible.
    from mmagic.datasets.transforms import blur_kernels
    return blur_kernels, str(Path(blur_kernels.__file__).resolve())


def sequence_seed(seq, dataset):
    if seq.isdecimal():
        return int(seq)
    if dataset == "Vid4-BI4":
        return {"calendar": 0, "city": 1, "foliage": 2, "walk": 3}[seq]
    raise ValueError("non-numeric sequence requires an explicitly frozen seed mapping")


def parameters(seed):
    rng = np.random.default_rng(seed)
    family = str(rng.choice(["gaussian", "generalized_gaussian"]))
    return {"seed": seed, "rng": "numpy.default_rng(PCG64)",
            "kernel_family": family, "kernel_size": 21,
            "sigma_hr": float(rng.uniform(0.2, 3.0)), "isotropic": True,
            "beta": float(rng.uniform(0.5, 4.0)) if family == "generalized_gaussian" else None,
            "noise_sigma_8bit": float(rng.uniform(1.0, 15.0)),
            "crf": int(rng.integers(20, 33)),
            "fps": 25, "preset": "medium", "pix_fmt": "yuv420p",
            "scale": 4, "border": "cv2.BORDER_REFLECT_101",
            "resize": "vsrkit.resize.imresize float64 MATLAB bicubic, AA, scale .25",
            "noise": "RGB independent Gaussian; SeedSequence([seqseed, frameindex, 1]); clip [0,1]",
            "quantize": "clip then floor(255*x + .5) before RGB24 x264 input",
            "blur_family_probability": [0.5, 0.5], "sigma_range_hr": [0.2, 3.0],
            "beta_range": [0.5, 4.0], "noise_sigma_range_8bit": [1.0, 15.0],
            "crf_range_inclusive": [20, 32]}


def make_sequence(gt_dir, destination, seed, kernels, kernel_source):
    import cv2
    frames = list_frames(gt_dir)
    first = read_frame(frames[0])
    h, w = first.shape[:2]
    if h % 4 or w % 4 or (h // 4) % 2 or (w // 4) % 2:
        raise ValueError("BI4 dimensions must be integral and x264 yuv420p dimensions even; no implicit crop")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite RD sequence: {destination}")
    p = parameters(seed)
    if p["kernel_family"] == "gaussian":
        kernel = kernels.bivariate_gaussian(p["kernel_size"], p["sigma_hr"], is_isotropic=True)
    else:
        kernel = kernels.bivariate_generalized_gaussian(
            p["kernel_size"], p["sigma_hr"], beta=p["beta"], is_isotropic=True)
    destination.mkdir(parents=True)
    video = destination / "degraded.mp4"
    encode = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo",
              "-pix_fmt", "rgb24", "-s", f"{w//4}x{h//4}", "-r", str(p["fps"]),
              "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", p["preset"],
              "-crf", str(p["crf"]), "-pix_fmt", p["pix_fmt"], str(video)]
    ffversion = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    manifest = {"source": str(gt_dir), "parameters": p, "official_kernel_source": kernel_source,
                "official_kernel_function": "bivariate_" + p["kernel_family"],
                "kernel": kernel.tolist(), "ffmpeg": ffversion,
                "encode_command": encode, "frames": [
                    {"name": f.name, "index": i, "noise_seed_sequence": [seed, i, 1]}
                    for i, f in enumerate(frames)], "status": "incomplete"}
    dump_json(destination / "derived.json", manifest)
    encoder = subprocess.Popen(encode, stdin=subprocess.PIPE)
    try:
        for i, fp in enumerate(frames):
            image = read_frame(fp)
            if image.shape != first.shape:
                raise ValueError(f"frame shape differs: {fp}")
            blurred = cv2.filter2D(image.astype(np.float64) / 255.0, -1, kernel,
                                   borderType=cv2.BORDER_REFLECT_101)
            lr = imresize(blurred, 0.25)
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, 1]))
            noise = rng.normal(0, p["noise_sigma_8bit"] / 255.0, lr.shape)
            degraded = np.clip(np.floor(np.clip(lr + noise, 0, 1)*255.0 + 0.5), 0, 255).astype(np.uint8)
            encoder.stdin.write(degraded.tobytes())
    finally:
        encoder.stdin.close()
        exit_code = encoder.wait()
    if exit_code:
        raise subprocess.CalledProcessError(exit_code, encode)
    decode = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-i", str(video),
              "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    manifest["decode_command"] = decode
    decoder = subprocess.Popen(decode, stdout=subprocess.PIPE)
    from PIL import Image
    frame_bytes = (h//4) * (w//4) * 3
    try:
        for fp in frames:
            payload = bytearray()
            while len(payload) < frame_bytes:
                block = decoder.stdout.read(frame_bytes-len(payload))
                if not block:
                    raise RuntimeError(f"truncated x264 decode at {fp.name}")
                payload.extend(block)
            image = np.frombuffer(payload, np.uint8).reshape(h//4, w//4, 3)
            Image.fromarray(image).save(destination / fp.name, compress_level=1)
        if decoder.stdout.read(1):
            raise RuntimeError("x264 decoder returned more frames than GT")
    finally:
        decoder.stdout.close()
        decode_exit = decoder.wait()
    if decode_exit:
        raise subprocess.CalledProcessError(decode_exit, decode)
    manifest.update(status="complete", n_frames=len(frames), shape_lr=[h//4, w//4, 3])
    dump_json(destination / "derived.json", manifest)
    print(destination, len(frames), "complete", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=["REDS4-BI4", "Vid4-BI4", "REDS-calibration-BI4"], default="REDS4-BI4")
    ap.add_argument("--seqs", nargs="+", help="registered sequences only; useful for resuming complete-sequence work")
    ap.add_argument("--mmagic-root", type=Path, default=STORE / "vendor/mmagic")
    a = ap.parse_args()
    kernels, source = official_kernels(a.mmagic_root)
    cfg = DATASETS[a.dataset]
    name = a.dataset.replace("-BI4", "-RD4")
    sequences = a.seqs or cfg["seqs"]
    if not set(sequences) <= set(cfg["seqs"]):
        raise ValueError("unregistered RD4 sequence")
    for seq in sequences:
        gt = STORE / "data" / cfg["gt"].format(seq=seq)
        out = STORE / "data/derived" / name / seq
        make_sequence(gt, out, sequence_seed(seq, a.dataset), kernels, source)


if __name__ == "__main__":
    main()
