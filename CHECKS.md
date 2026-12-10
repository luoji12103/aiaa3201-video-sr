# Checks run on this tree before release

Run on 2026-12-10 on an Apple M4 CPU with Python 3.12, torch 2.13.0 and numpy 2.5.5:

- `bash -n run.sh` and `./run.sh --help`: pass.
- `python3 -m compileall scripts vsrkit`: pass.
- Learned fuser, CPU, three synthetic 320×256 F/G frame pairs, `weights/iart_a2.pt`:
  - `--scale 0` returns F exactly on all three frames.
  - `--scale 0.349609375` (P1) changes F by a mean of 1.04 grey levels, and `--scale 1` (P2b) by 3.06, consistent with the linear scale.
- SHA256 of `weights/iart_a2.pt` equals that of the checkpoint the frozen evaluation code loads for the reused a2 fuser (traced in the evaluation scripts; the separately retrained a2, rejected by the frozen selection rule, is a different file and is not included).
- `results/` tables were copied from the evaluation outputs by a script that removes file-path and provenance columns and fails on any leftover machine path, host name or user name.

Not run on this tree: datasets, third-party checkpoints, GPU inference, training, or a full recomputation of the report tables. The numbers in `results/` come from the original evaluation runs.
