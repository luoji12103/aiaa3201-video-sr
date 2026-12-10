# Third-party code and weights

- **MMagic/OpenMMLab model definitions:** adapted inference files in `vsrkit/third_party/mmagic_vendor/` retain the upstream Apache-2.0 text in `LICENSE` and their source headers. The complete MMagic framework and its checkpoints are not bundled.
- **TecoGAN:** `vsrkit/tecogan.py` follows the official `thunil/TecoGAN` inference graph. The upstream project identifies the relevant code as Apache-2.0. No converted checkpoint is included.
- **IART:** the optional tile backend follows [Kai Xu's IART](https://github.com/kai422/IART), commit `d2f73917845111e90e6147dfc8b03ba5060cb721`, MIT. The license text is retained in `licenses/IART-MIT.txt`; IART source and its large checkpoint stay external.
- **BasicSR / VSR support:** the IART dependency chain uses BasicSR under Apache-2.0; the text is retained in `licenses/BasicSR-Apache-2.0.txt`.
- **PyTorch, torchvision, LPIPS, pytorch-fid and DISTS:** install from their upstream package releases under their own licenses. Their weights remain external.
- **Datasets and course documents:** not redistributed here; follow the REDS, Vid4 and course terms when obtaining them.

- **VOSR:** `scripts/run_vosr.py` calls the official one-step inference path of `cswry/VOSR` (commit `516f292`), Apache-2.0; the license text is in `licenses/VOSR-Apache-2.0.txt`. VOSR source and weights stay external. The TensorRT build used for the report's numbers is not included.
- **Methods used only as evaluated baselines:** DGAF-VSR, STAR, SeedVR2, FlashVSR+, Stream-DiffVSR, RealViformer and RelayVSR, plus RAFT (optical flow for the warping error), MUSIQ and DOVER. Each ran from its official release under its own license, except SeedVR2-7B on REDS4 and SeedVR2-3B on the real-degradation sets, which used a community implementation (as the report's tables note). No code or weights from them are included.

The retained `licenses/` texts are the notices for the external releases that the code here adapts or calls.
