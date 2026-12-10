#!/usr/bin/env python3
"""CPU friendly Part 3 HP1 fusion: F + alpha * HP(G-F)."""
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vsrkit.fusion import to_uint8
import cv2
from vsrkit.io import read_seq, write_frame

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--f-dir", required=True, type=Path)
    p.add_argument("--g-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--alpha", type=float, default=.15)
    a = p.parse_args()
    names, f = read_seq(a.f_dir); names2, g = read_seq(a.g_dir)
    if names != names2: raise SystemExit("F and G frame names differ")
    if not 0 <= a.alpha <= 1: raise SystemExit("alpha must be in [0,1]")
    for n, x, y in zip(names, f, g): write_frame(a.output_dir/n, to_uint8(x.astype(np.float32)+a.alpha*((y.astype(np.float32)-x)-cv2.GaussianBlur(y.astype(np.float32)-x,(0,0),1,borderType=cv2.BORDER_REFLECT_101))))
    print(f"wrote {len(names)} frames to {a.output_dir}")
if __name__ == "__main__": main()
