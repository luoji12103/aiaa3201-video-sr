# External weights

The compact learned Part 3 checkpoints are each 935,881 bytes:

- `iart_a1.pt` — IART base, arm `a1`, SHA256 `6af9f6784ab106a7cf7a51b081d91f8b2a41d11d2c420024941bb386cc27a275`.
- `iart_a2.pt` — IART base, arm `a2`, SHA256 `d235bc0e24b64dd8a46a95a9b3b431b04efbd93e38d4e1423eb97826c627744c`.
- `f_a2.pt` — BasicVSR++ F base, arm `a2`, SHA256 `6d2a6be7dc98c04e107a12b9712a5407c9776e6b066688426b3486bbd37291df`.

The matching JSON sidecars record arm, base, steps, seed and training loss weights. Load a checkpoint with `scripts/train_fusion.py infer`; the sidecar prevents loading an arm into the wrong architecture.

All other CNN, TecoGAN, VOSR and IART checkpoints are external. Obtain each from its upstream release, accept its license, and keep it outside this repository.
