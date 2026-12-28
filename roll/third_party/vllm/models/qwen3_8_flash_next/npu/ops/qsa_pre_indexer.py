# SPDX-License-Identifier: Apache-2.0
"""Fused QSA pre-indexer — not used on Ascend NPU.

The CUDA variant fuses Gemma RMSNorm, NeoX/MRoPE and the raw-key compression
into one Triton kernel with `tl.split`/`tl.permute` register shuffles. The NPU
backend runs the same three steps unfused instead: `QSAIndexer` disables
`use_fused_pre_indexer` (see `../indexer_qsa.py`), applies `apply_qsa_rope`
with plain torch, and calls `qsa_compress_groups_with_ratio` from `ops/qsa.py`.

This module only exists so imports and feature checks stay identical.
"""

from __future__ import annotations


def qsa_pre_indexer(*args, **kwargs):
    raise NotImplementedError(
        "The fused QSA pre-indexer is CUDA-only; the NPU backend runs the "
        "unfused norm/rope/compress path instead."
    )


__all__ = ["qsa_pre_indexer"]
