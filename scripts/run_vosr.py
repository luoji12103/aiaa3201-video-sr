#!/usr/bin/env python3
"""Frame-wise VOSR (official one-step inference path, cswry/VOSR @516f292) on a registered dataset.

Run in the VOSR upstream environment. Model loading and per-frame processing reuse the
official functions of `inference_vosr_onestep.py` unchanged (bicubic pre-upscale, Qwen VAE posterior
mode, DINOv2-L features, latent-tiled DiT with Gaussian blending, clamp, ToPILImage, colour fix).
The only addition is explicit control of the initial latent noise, the sole stochastic input:

  fixed     torch.manual_seed(seed) before every frame -> identical noise tensor for all frames
            (a reproducible fixed-noise option for this wrapper)
  perframe  torch.manual_seed(seed * 100003 + t) before frame t -> independent noise per frame
  official  seed once, frames processed sequentially (exactly what the official CLI does on a folder)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
VOSR_DIR = PHASE / "store/vendor/VOSR"
sys.path.insert(0, str(PHASE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--noise", choices=["fixed", "perframe", "official"], default="fixed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--upscale", type=int, default=4)
    ap.add_argument("--tile_size", type=int, default=512)
    ap.add_argument("--tile_overlap", type=int, default=64)
    ap.add_argument("--vae_tile_size", type=int, default=None)
    ap.add_argument("--vae_tile_overlap", type=int, default=None)
    ap.add_argument("--disable_tf32", action="store_true", help="historical REF2 FP32 policy")
    ap.add_argument("--align_method", choices=["wavelet", "adain", "nofix"], default="wavelet")
    ap.add_argument("--n", type=int, default=0, help="limit frames per sequence")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    from vsrkit.io import DATASETS, STORE, dump_json, list_frames, sha256_file
    global VOSR_DIR
    VOSR_DIR = (STORE / "vendor/VOSR").resolve()
    os.chdir(VOSR_DIR)  # official code resolves preset/ckpts relative to cwd
    sys.path.insert(0, str(VOSR_DIR))
    sys.argv = ["inference_vosr_onestep.py", "-c", "preset/ckpts/VOSR2", "-i", "unused", "-o", "unused",
                "-u", str(a.upscale), "--tile_size", str(a.tile_size), "--tile_overlap", str(a.tile_overlap),
                "--align_method", a.align_method, "--seed", str(a.seed)]
    for name in ("vae_tile_size", "vae_tile_overlap"):
        if getattr(a, name) is not None:
            sys.argv.extend(["--" + name, str(getattr(a, name))])
    import torch
    if a.disable_tf32:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    from PIL import Image
    from torchvision import transforms
    from safetensors.torch import load_file
    import inference_vosr_onestep as V
    from models.lightningdit import LightningDiT
    from models.qwenimage_vae2d import AutoencoderKLQwenImage2D

    parser = argparse.ArgumentParser()
    # replicate the official parser exactly
    for args_, kw in [(("--checkpoint", "-c"), dict(type=str, required=True)), (("--input_image", "-i"), dict(type=str, required=True)),
                      (("--output_dir", "-o"), dict(type=str, required=True)), (("--upscale", "-u"), dict(type=int, default=1)),
                      (("--process_size",), dict(type=int, default=512)),
                      (("--align_method",), dict(type=str, choices=["wavelet", "adain", "nofix"], default="wavelet")),
                      (("--tile_size",), dict(type=int, default=0)), (("--tile_overlap",), dict(type=int, default=32)),
                      (("--vae_tile_size",), dict(type=int, default=None)), (("--vae_tile_overlap",), dict(type=int, default=None)),
                      (("--posterior_mode",), dict(action=argparse.BooleanOptionalAction, default=True)),
                      (("--infer_steps",), dict(type=int, default=1)), (("--seed",), dict(type=int, default=42)),
                      (("--force_rerun",), dict(action="store_true")), (("--config",), dict(type=str, default=""))]:
        parser.add_argument(*args_, **kw)
    args = V.load_config_with_cli("preset/ckpts/VOSR2", parser)
    args.auxiliary_time_cond = bool(args.auxiliary_time_cond)
    device = "cuda"

    vae = AutoencoderKLQwenImage2D.from_pretrained(args.ae_path).to(device).eval()
    venc = V.load_dinov2(args, device)
    model = LightningDiT(input_size=args.resolution // 8, patch_size=args.patch_size, in_channels=32, out_channels=16,
                         hidden_size=args.dim, depth=args.depth, num_heads=args.num_heads, mlp_ratio=args.mlp_ratio,
                         z_dims=args.enc_dim, encdim_ratio=args.encdim_ratio, auxiliary_time_cond=args.auxiliary_time_cond,
                         use_qknorm=args.use_qknorm, use_swiglu=args.use_swiglu, use_rope=args.use_rope,
                         use_rmsnorm=args.use_rmsnorm, wo_shift=args.wo_shift, num_fused_layers=len(args.layer_dinov2b_list))
    wpath = "preset/ckpts/VOSR2/checkpoints/ema_model.safetensors"
    missing, unexpected = model.load_state_dict(load_file(wpath), strict=False)
    model.to(device).eval()
    model.forward = model.forward_flexible
    to_tensor = transforms.ToTensor()

    cfg = DATASETS[a.dataset]
    method = f"vosr2-{a.noise}-s{a.seed}" + (f"-{a.tag}" if a.tag else "")
    root = STORE / "runs" / method / a.dataset
    if a.noise == "official":
        torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    for seq in a.seqs or cfg["seqs"]:
        lr_dir = STORE / "data" / cfg["lr"].format(seq=seq)
        frames = list_frames(lr_dir)[: a.n or None]
        (root / seq).mkdir(parents=True, exist_ok=True)
        times = []
        call_seconds_total = 0.0
        actual_calls = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for t, fp in enumerate(frames):
            if a.noise == "fixed":
                torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
            elif a.noise == "perframe":
                s = a.seed * 100003 + t
                torch.manual_seed(s); torch.cuda.manual_seed_all(s)
            raw = Image.open(fp).convert("RGB")
            torch.cuda.synchronize()
            call_started = time.perf_counter()
            w, h = raw.size
            inp = raw.resize((w * a.upscale, h * a.upscale), Image.BICUBIC)
            lq = to_tensor(inp).unsqueeze(0).to(device) * 2.0 - 1.0
            if a.tile_size < 0:  # largest square tile = short side (untiled path asserts square inputs)
                args.tile_size = min(inp.size)
            torch.cuda.synchronize(); t0 = time.time()
            if args.tile_size > 0:
                sr = V.tiled_latent_inference(model, vae, venc, lq, args, device=device, light_decoder=None)
            else:
                with torch.no_grad():
                    lat, lm, ls = V.encode_dispatch(vae, lq, args, device)
                    zf = V.get_venc_features(venc, lq, args)
                    z = torch.randn_like(lat)
                    u = model(torch.cat([lat, z], 1), torch.ones(1, device=device), torch.zeros(1, device=device), zf)
                    sr = V.decode_dispatch(vae, z - u, args, lm, ls, None)
            torch.cuda.synchronize(); times.append(time.time() - t0)
            img = transforms.ToPILImage()(sr[0].cpu() * 0.5 + 0.5)
            if a.align_method == "adain":
                img = V.adain_color_fix(img, inp)
            elif a.align_method == "wavelet":
                img = V.wavelet_color_fix(img, inp)
            torch.cuda.synchronize()
            call_seconds_total += time.perf_counter() - call_started
            actual_calls += 1
            img.save(root / seq / fp.name)
        dump_json(root / seq / "run.json", {
            "model": "VOSR 2.0 one-step (CSWRY/VOSR VOSR2)", "code_commit": "516f292b99cf23c76fdc33351e86dc4f97711fe8",
            "dataset": a.dataset, "seq": seq, "n_frames": len(frames), "noise": a.noise, "seed": a.seed,
            "upscale": a.upscale, "tile_size": a.tile_size, "tile_overlap": a.tile_overlap, "align": a.align_method,
            "vae_tiling": ({"tile_size": args.vae_tile_size, "tile_overlap": args.vae_tile_overlap}
                           if args.vae_tile_size is not None else None),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "posterior_mode": True, "precision": "fp32 (official default)",
            "weights_sha256": "bdcaa81e4c675b6074de643e27daafe73eb8125d4d0264d1bf30a004e9644b71",
            "load_missing": len(missing), "load_unexpected": len(unexpected),
            "model_s_median": sorted(times)[len(times) // 2], "gpu": torch.cuda.get_device_name(),
            "production_resources": {
                "actual_generator_calls": actual_calls,
                "synchronized_call_elapsed_s_total": call_seconds_total,
                "clock": "time.perf_counter; CUDA synchronized before/after each timed call",
                "scope": "PIL bicubic pre-upscale + tensor conversion/H2D + official model + D2H/ToPIL + colour fix; excludes PNG read/decode/write, model loading and outer-loop seed setting; includes first production frame, no added warmup; callable wall elapsed, not CUDA kernel time or queue walltime",
                "legacy_model_s_median_scope": "unchanged time.time interval around synchronized official model only; excludes pre-upscale/H2D/D2H/colour fix/I/O/loading",
                "cuda_peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "cuda_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "peak_scope": "reset once immediately before sequence loop, after model loading; includes resident model and existing allocator state, all sequence-loop CUDA allocations; process-local PyTorch allocator, not device-wide memory; no added warmup",
            },
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__,
            "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"{method} {a.dataset} {seq}: {len(frames)} frames, median {sorted(times)[len(times)//2]:.2f}s/frame, "
              f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)


if __name__ == "__main__":
    main()
