#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON:-python3}
case "${1:-help}" in
  help|-h|--help) cat <<'USAGE'
Usage: ./run.sh <classic|cnn|tecogan|vosr|fusion|evaluate|score> [arguments]
  classic  Bicubic, Lanczos, MFA, or USM (CPU)
  cnn      EDSR, EDVR, or BasicVSR++ (external checkpoint)
  tecogan  TecoGAN inference (external checkpoint)
  vosr     VOSR inference (external runtime and weights)
  fusion   F/G/H0/H* fusion (frozen calibration)
  evaluate registered FR metrics
  score    compact PSNR/SSIM/LPIPS/tLPIPS/DISTS/signed/grid_k/FID CSV scorer
USAGE
    exit 0;;
  classic) entry=run_classic.py;; cnn) entry=run_vsr.py;; tecogan) entry=run_tecogan.py;;
  vosr) entry=run_vosr.py;; fusion) entry=run_fusion.py;; evaluate) entry=evaluate.py;; score) entry=score_frames.py;;
  *) echo "Unknown entry: $1 (use --help)" >&2; exit 2;;
esac
shift
cd "$root"
exec "$python_bin" "scripts/$entry" "$@"
