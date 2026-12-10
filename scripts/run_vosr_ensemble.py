#!/usr/bin/env python3
"""Official FP32 VOSR shift/perturb ensembles; one frame/member at a time.

All registered sequences/frames by default. Only mean RGB, population Y std and
explicitly requested frame samples are retained; no complete ensemble tree.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE))
from vsrkit.io import DATASETS, STORE, dump_json, list_frames, read_frame, write_frame
from vsrkit.uncertainty import RunningMoments, gaussian, y01
from vsrkit.fusion import to_uint8

SHIFTS = [(0, 0), (2, 0), (0, 2), (2, 2)]


class OfficialVOSR:
    """The same load/inference/postprocess functions as existing run_vosr.py."""
    def __init__(self, scale, seed=0, tile_size=512, tile_overlap=64,
                 vae_tile_size=None, vae_tile_overlap=None, disable_tf32=False):
        import torch
        if disable_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.seed = seed
        from PIL import Image
        from torchvision import transforms
        from safetensors.torch import load_file
        vendor = STORE / "vendor/VOSR"
        os.chdir(vendor)
        sys.path.insert(0, str(vendor))
        import inference_vosr_onestep as V
        from models.lightningdit import LightningDiT
        from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
        parser = argparse.ArgumentParser()
        for args, kw in [
            (("--checkpoint", "-c"), dict(type=str, required=True)),
            (("--input_image", "-i"), dict(type=str, required=True)),
            (("--output_dir", "-o"), dict(type=str, required=True)),
            (("--upscale", "-u"), dict(type=int, default=scale)),
            (("--process_size",), dict(type=int, default=512)),
            (("--align_method",), dict(type=str, default="wavelet")),
            (("--tile_size",), dict(type=int, default=512)),
            (("--tile_overlap",), dict(type=int, default=64)),
            (("--vae_tile_size",), dict(type=int, default=None)),
            (("--vae_tile_overlap",), dict(type=int, default=None)),
            (("--posterior_mode",), dict(action=argparse.BooleanOptionalAction, default=True)),
            (("--infer_steps",), dict(type=int, default=1)),
            (("--seed",), dict(type=int, default=0)),
            (("--force_rerun",), dict(action="store_true")),
            (("--config",), dict(type=str, default=""))]:
            parser.add_argument(*args, **kw)
        previous_argv = sys.argv
        try:
            sys.argv = ["inference_vosr_onestep.py", "-c", "preset/ckpts/VOSR2",
                        "-i", "unused", "-o", "unused", "--seed", str(seed),
                        "--tile_size", str(tile_size), "--tile_overlap", str(tile_overlap)]
            for name, value in (("vae_tile_size", vae_tile_size), ("vae_tile_overlap", vae_tile_overlap)):
                if value is not None:
                    sys.argv.extend(["--" + name, str(value)])
            args = V.load_config_with_cli("preset/ckpts/VOSR2", parser)
        finally:
            sys.argv = previous_argv
        args.auxiliary_time_cond = bool(args.auxiliary_time_cond)
        self.vae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path).to("cuda").eval()
        self.venc = V.load_dinov2(args, "cuda")
        self.model = LightningDiT(
            input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=32,
            out_channels=16, hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads,
            mlp_ratio=args.mlp_ratio, z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio,
            auxiliary_time_cond=args.auxiliary_time_cond, use_qknorm=args.use_qknorm,
            use_swiglu=args.use_swiglu, use_rope=args.use_rope, use_rmsnorm=args.use_rmsnorm,
            wo_shift=args.wo_shift, num_fused_layers=len(args.layer_dinov2b_list))
        missing, unexpected = self.model.load_state_dict(
            load_file("preset/ckpts/VOSR2/checkpoints/ema_model.safetensors"), strict=False)
        self.model.to("cuda").eval()
        self.model.forward = self.model.forward_flexible
        self.load_keys = {"missing": list(missing), "unexpected": list(unexpected)}
        self.V, self.args, self.scale = V, args, scale
        self.to_tensor, self.to_pil = transforms.ToTensor(), transforms.ToPILImage()

    def __call__(self, raw):
        import torch
        from PIL import Image
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        inp = Image.fromarray(raw).resize((raw.shape[1]*self.scale, raw.shape[0]*self.scale),
                                         Image.BICUBIC)
        lq = self.to_tensor(inp).unsqueeze(0).to("cuda")*2.0 - 1.0
        with torch.no_grad():
            sr = self.V.tiled_latent_inference(
                self.model, self.vae, self.venc, lq, self.args, device="cuda", light_decoder=None)
        image = self.to_pil(sr[0].cpu()*0.5 + 0.5)
        return np.asarray(self.V.wavelet_color_fix(image, inp), dtype=np.uint8).copy()


def shifted_input(raw, dx, dy):
    """Move content right/down using reflected padding; preserve every input pixel."""
    return np.pad(raw, ((2+dy, 2-dy), (2+dx, 2-dx), (0, 0)), mode="reflect")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--kind", choices=["shift", "pert"], required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tile_size", type=int, default=512)
    ap.add_argument("--tile_overlap", type=int, default=64)
    ap.add_argument("--vae_tile_size", type=int, default=None)
    ap.add_argument("--vae_tile_overlap", type=int, default=None)
    ap.add_argument("--disable_tf32", action="store_true", help="historical REF2 FP32 policy")
    ap.add_argument("--samples", nargs="*", default=[], metavar="SEQ/FILENAME",
                    help="pre-registered frames whose four members are retained")
    a = ap.parse_args()
    cfg = DATASETS[a.dataset]
    root = STORE / "runs" / f"vosr2-{a.kind}-ensemble-s{a.seed}" / a.dataset
    samples = set(a.samples)
    # Refuse existing sequence outputs before loading GPU weights.
    sequences = a.seqs or cfg["seqs"]
    for seq in sequences:
        if (root / seq).exists():
            raise FileExistsError(f"refusing to overwrite ensemble: {root/seq}")
    predictor = OfficialVOSR(cfg["scale"], seed=a.seed, tile_size=a.tile_size,
                             tile_overlap=a.tile_overlap, vae_tile_size=a.vae_tile_size,
                             vae_tile_overlap=a.vae_tile_overlap, disable_tf32=a.disable_tf32)
    import torch
    for seq in sequences:
        frames = list_frames(STORE / "data" / cfg["lr"].format(seq=seq))
        destination = root / seq
        destination.mkdir(parents=True)
        metadata = {"dataset": a.dataset, "seq": seq, "kind": a.kind, "status": "incomplete",
                    "scale": cfg["scale"], "n_frames": len(frames),
                    "model": "official VOSR2 one-step FP32", "generator_seed": a.seed,
                    "noise_mode": "fixed", "tile_size": predictor.args.tile_size,
                    "tile_overlap": predictor.args.tile_overlap,
                    "vae_tile_size": predictor.args.vae_tile_size,
                    "vae_tile_overlap": predictor.args.vae_tile_overlap,
                    "tf32_disabled_requested": a.disable_tf32,
                    "align": "wavelet", "posterior_mode": True, "std_correction": 0,
                    "y": "BT601 limited range /255", "uncertainty_gaussian_sigma_hr": 2,
                    "load_keys": predictor.load_keys, "registered_samples": sorted(samples),
                    "shifts_dxdy_lr": SHIFTS if a.kind == "shift" else None,
                    "padding": "constant H+4,W+4 LR; reflection top=2+dy,bottom=2-dy,left=2+dx,right=2-dx; inverse crop original extent",
                    "perturbation_sigma_8bit": 1 if a.kind == "pert" else None,
                    "perturbation_seeds": list(range(4)) if a.kind == "pert" else None,
                    "perturbation_seed_derivation": "SeedSequence([member_seed,frame_index]); independent frames",
                    "perturbation_quantize": "clip255 and round half up before official PIL upscale"}
        dump_json(destination / "run.json", metadata)
        call_seconds_total = 0.0
        actual_calls = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for frame_index, fp in enumerate(frames):
            raw = read_frame(fp)
            h, w = raw.shape[:2]
            rgb, ys = RunningMoments(), RunningMoments()
            for k, (dx, dy) in enumerate(SHIFTS):
                if a.kind == "shift":
                    shifted = shifted_input(raw, dx, dy)
                    torch.cuda.synchronize()
                    call_started = time.perf_counter()
                    output = predictor(shifted)
                    torch.cuda.synchronize()
                    call_seconds_total += time.perf_counter() - call_started
                    actual_calls += 1
                    s = cfg["scale"]
                    output = output[(2+dy)*s:(2+dy+h)*s, (2+dx)*s:(2+dx+w)*s]
                else:
                    rng = np.random.default_rng(np.random.SeedSequence([k, frame_index]))
                    noisy = to_uint8(raw.astype(np.float64) + rng.normal(0, 1, raw.shape))
                    torch.cuda.synchronize()
                    call_started = time.perf_counter()
                    output = predictor(noisy)
                    torch.cuda.synchronize()
                    call_seconds_total += time.perf_counter() - call_started
                    actual_calls += 1
                if output.shape != (h*cfg["scale"], w*cfg["scale"], 3):
                    raise ValueError(f"registered output shape differs: {fp}")
                rgb.update(output)
                ys.update(y01(output))
                if f"{seq}/{fp.name}" in samples:
                    write_frame(destination / "samples" / fp.stem / f"member{k}.png", output)
            write_frame(destination / fp.name, to_uint8(rgb.mean))
            np.savez_compressed(destination / f"{fp.stem}.npz",
                                mean_rgb=rgb.mean.astype(np.float32),
                                std_y=gaussian(ys.std()).astype(np.float32))
            print(a.kind, seq, fp.name, "complete", flush=True)
        metadata["production_resources"] = {
            "actual_generator_calls": actual_calls,
            "synchronized_call_elapsed_s_total": call_seconds_total,
            "clock": "time.perf_counter; CUDA synchronized before/after each predictor call",
            "scope": "predictor callable: per-call fixed torch seed setting + PIL conversion/bicubic pre-upscale + tensor conversion/H2D + official model + D2H/ToPIL + wavelet + returned RGB copy; excludes PNG read/write, shift padding/perturbation generation, inverse crop, ensemble accumulation/Gaussian std/NPZ compression and model loading; includes first production member, no added warmup; callable wall elapsed, not CUDA kernel time or queue walltime",
            "member_input_extent": "shift members use (H+4,W+4) LR and scale*(H+4,W+4) output before inverse crop; pert members use native (H,W) LR and scale*(H,W) output; do not extrapolate unpadded G timing across member kinds",
            "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "peak_scope": "reset once immediately before sequence loop, after model loading; includes resident model and existing allocator state, all sequence-loop CUDA allocations; process-local PyTorch allocator, not device-wide memory; no added warmup",
        }
        metadata["status"] = "complete"
        dump_json(destination / "run.json", metadata)


if __name__ == "__main__":
    main()
