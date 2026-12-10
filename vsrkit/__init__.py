"""vsrkit: evaluation and baseline utilities for the VSR course / temporal diagnosis phase.

Definitions follow docs/EVAL_PROTOCOL.md (v1). Heavy dependencies (torch, lpips, pytorch_fid,
torchvision RAFT) are imported lazily so that the numpy parts can be tested without a GPU.
"""
PROTOCOL_VERSION = "1.3"
