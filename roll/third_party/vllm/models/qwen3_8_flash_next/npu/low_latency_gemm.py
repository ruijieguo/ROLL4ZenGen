# SPDX-License-Identifier: Apache-2.0
"""Decode GEMM specialisation — not available on Ascend NPU.

The NVIDIA variant selects a `cute-dsl` skinny GEMM for a fixed set of
`(N, K)` decode shapes. That kernel is CUDA-only, so this backend keeps the
same entry point and leaves every projection on vLLM's standard linear
implementation.
"""

from __future__ import annotations

import torch
from torch import nn


def enable_qwen38next_low_latency_gemm(module: nn.Module, dtype: torch.dtype) -> None:
    """No-op: standard linear dispatch is used on NPU."""
    return None


__all__ = ["enable_qwen38next_low_latency_gemm"]
