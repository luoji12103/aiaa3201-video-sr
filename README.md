# Video super-resolution: from interpolation to two-branch fusion

Course project for AIAA 3201 (Project 1, video super-resolution), HKUST (Guangzhou), Fall 2026.
Authors: Tailiang LIU and Yingshi BAI.

The report asks one question for Part 3 (Direction C): when a fidelity video SR branch $F$ is fused with a one-step generative branch $G$, does the fusion know where $G$ is right? Our answer is no. A small learned fusion gives a better perception–distortion trade-off, but neither it nor the uncertainty-guided fusion $H^*$ locates the regions where $G$ is more accurate.

This repository has the method code for Parts 1–3, the frozen fusion checkpoints, and the result tables behind every number in the report, including its appendix. It does not contain datasets, third-party checkpoints or full model outputs; the only video is the short side-by-side preview described under Processed videos.

## Final Part 3 pipeline

1. $F$: IART (official REDS weights), run with 384-pixel tiles and a 64-pixel halo on 4K input. BasicVSR++ is the $F$ that Direction C prescribes and is kept as a reference.
2. $G$: VOSR, applied frame by frame with a fixed seed. Our numbers come from a TensorRT build of the released VOSR weights. That build is not released, and it is not bit-identical to the PyTorch path in `scripts/run_vosr.py`.
3. Learned fusion: a 231,474-parameter U-Net in the Haar domain predicts per-band weights $w_b$. The output is $H_s = F + s\,\mathcal{H}^{-1}(w_b \odot \mathcal{H}_b(G - F))$. The arm `a2` smooths the weights with a Gaussian ($\sigma = 1.5$) to avoid the dot lattice of `a1`. The checkpoint is `weights/iart_a2.pt` (30,000 steps), SHA256 `d235bc0e24b64dd8a46a95a9b3b431b04efbd93e38d4e1423eb97826c627744c`.
4. Operating points:
   - P1 uses $s = 0.349609375$, the scale at which the fusion matches IART − 0.15 dB PSNR on REDS validation clips with our $G$ build.
   - P2b uses $s = 1$.

   Neither value was tuned on REDS4 or Vimeo-mini.

Main numbers (×4 BI degradation, Y channel with a 4-pixel crop; full tables in `results/`):

| Dataset | Method | PSNR-Y | SSIM-Y | LPIPS-Alex | LPIPS-VGG | DISTS | tLPIPS×10³ |
|---|---|---|---|---|---|---|---|
| REDS4 | IART | 34.30 | 0.925 | 0.118 | 0.162 | 0.063 | 8.53 |
| REDS4 | P1 (s=0.3496) | 34.17 | 0.922 | 0.108 | 0.148 | 0.052 | 8.47 |
| REDS4 | P2b (s=1) | 33.31 | 0.902 | 0.073 | 0.147 | 0.039 | 5.06 |
| REDS4 | G (VOSR) | 27.89 | 0.776 | 0.127 | 0.232 | 0.070 | 8.58 |
| Vimeo-mini | IART | 34.69 | 0.925 | 0.119 | 0.180 | 0.129 | 5.21 |
| Vimeo-mini | P1 (s=0.3496) | 34.60 | 0.923 | 0.106 | 0.163 | 0.113 | 4.80 |
| Vimeo-mini | P2b (s=1) | 33.84 | 0.909 | 0.082 | 0.167 | 0.102 | 3.82 |
| Vimeo-mini | G (VOSR) | 29.68 | 0.837 | 0.109 | 0.194 | 0.113 | 15.59 |

On both sets, P1 lowers DISTS and LPIPS-VGG at a small PSNR cost. P2b lowers all three perceptual measures for about 1 dB. The lower tLPIPS of P2b should not be read as better motion: it adds $G$'s frame-to-frame variation to an output that changes too little (see the report).

## Install

Python 3.11–3.13 with [uv](https://docs.astral.sh/uv/):

```bash
uv venv
uv pip install -e .            # CPU methods: Bicubic, Lanczos, MFA, USM
uv pip install -e '.[models]'  # PyTorch models and the learned fuser
uv pip install -e '.[metrics]' # LPIPS, FID, DISTS
./run.sh --help
```

## Data and weights

Set `VCT_STORE` to a directory with the frame layout registered in `vsrkit/io.py`. For example, REDS4 expects `data/REDS4/train_sharp_bicubic/X4/000` and ground truth under `data/REDS4/train_sharp/000`.

Obtain the datasets from their providers under their terms: REDS, the course Vimeo-90K subset, Vid4, MVSR4x, UDM10 and SPMCS.

Third-party checkpoints (EDSR, EDVR, BasicVSR++, TecoGAN, IART, VOSR) come from their upstream releases; see `THIRD_PARTY.md`.

## Commands

```bash
# Part 1: Bicubic, Lanczos, EDSR, three-frame averaging (MFA) and unsharp masking
./run.sh classic --dataset REDS4-BI4 --method bicubic --seqs 000
./run.sh classic --dataset REDS4-BI4 --method mfa3 --seqs 000
./run.sh classic --dataset REDS4-BI4 --method mfa3-usm --seqs 000
./run.sh cnn --dataset REDS4-BI4 --model edsr --seqs 000 --device cuda

# Part 2: EDVR and TecoGAN
./run.sh cnn --dataset REDS4-BI4 --model edvr-l --seqs 000 --device cuda
./run.sh tecogan --help

# Part 3: G, the global blend H0 and the uncertainty-guided fusion H*
./run.sh vosr --help
./run.sh fusion --help
python scripts/compute_uncertainty.py --help

# Part 3: learned fusion at P1 and P2b, given F (IART) and G frames
python scripts/train_fusion.py infer --f-dir F_FRAMES --g-dir G_FRAMES \
  --output-dir P1_FRAMES --weights weights/iart_a2.pt --scale 0.349609375 --device cpu
python scripts/train_fusion.py infer --f-dir F_FRAMES --g-dir G_FRAMES \
  --output-dir P2B_FRAMES --weights weights/iart_a2.pt --scale 1.0 --device cpu
# 4K frames: add --tiled (384-pixel cores, 64-pixel halo)

# IART on 4K input
python scripts/iart_tile_infer.py --input-dir LR_4K --output-dir IART_4K \
  --iart-source /path/to/IART --basicsr-source /path/to/BasicSR \
  --checkpoint /path/to/iart_checkpoint.pth --spynet /path/to/spynet.pth \
  --tile-hw 384 384 --overlap 64 --device cuda

# Metrics: PSNR/SSIM-Y, LPIPS (Alex, VGG), DISTS, FID, tLPIPS and its signed form
./run.sh score --sr SR_DIR --gt GT_DIR --output scores.csv --metrics psnr ssim lpips dists temporal grid fid
```

The other weights are kept for the report's comparisons:
- `weights/iart_a1.pt` is the unsmoothed arm a1 (45,000 steps), which prints a regular dot lattice (the report's failure case).
- `weights/f_a2.pt` is arm a2 trained with BasicVSR++ as $F$ (45,000 steps).

## Results

`results/INDEX.md` lists each table and where it appears in the report. Some baselines were run on a second GPU machine with the same scoring code; where both machines ran a method, REDS4 PSNR agrees within 0.0003 dB. Re-running IART, $G$, P1 and P2b for the released videos reproduced their REDS4 and Vimeo-mini PSNR within 0.006 dB (`results/rerun_check.csv`). File-path and provenance columns were removed from the copies here.

## Reproducibility limits

- P1 and P2b depend on $G$'s exact frames. With the PyTorch VOSR path, expect close but not identical numbers. The P1 scale was matched to our $G$ build, so a different $G$ needs its own match on REDS validation clips; do not copy 0.3496.
- The fusion family was evaluated on REDS4 seven times during development, so REDS4 is not an untouched test set. Vimeo-mini and the real-degradation sets were not used to choose weights or scales.
- Published baselines (DGAF-VSR, STAR, SeedVR2, FlashVSR+, Stream-DiffVSR, RealViformer, RelayVSR) were run from their official releases, except SeedVR2-7B on REDS4 and all SeedVR2 runs on real data, which used a community implementation (see `THIRD_PARTY.md`). No code from them is included.

## Verification of this tree

See `CHECKS.md` for the checks actually run on this tree before release.

## Processed videos

[`media/wild0792_sbs_bicubic_iart_p2b_g.mp4`](media/wild0792_sbs_bicubic_iart_p2b_g.mp4) shows our wild low-light clip (report Sec. 4.6) side by side: Bicubic top left, IART top right, P2b bottom left and $G$ bottom right. Each quarter is the same 960×540 crop of the ×4 output (3840×2160), shown at native resolution, 12 s at 29.97 fps. The video is H.264 (CRF 20), so fine detail and noise are slightly smoothed by compression; the metrics in the report were computed on the lossless PNG outputs.

The clip was filmed by us in a public street; people passing by and shop signs appear in it.

The full set of processed videos for the mandatory datasets (REDS4, Vimeo-mini and the wild clip) is part of our course submission, not of this repository. Our three phone clips (report Table 6) are not released; only their metrics are in `results/phone_clips_nr.csv`.

## Use of AI assistants

Code, experiment runs and the report were produced with the help of AI assistants (Anthropic Claude and OpenAI Codex). The report's "Use of AI tools" section describes how.

## License

MIT for our code and fusion checkpoints (`LICENSE`). Vendored third-party files keep their own licenses (`THIRD_PARTY.md`, `licenses/`).
