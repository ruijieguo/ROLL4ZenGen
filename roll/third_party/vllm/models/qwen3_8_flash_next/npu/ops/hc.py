# SPDX-License-Identifier: Apache-2.0
"""HyperConnection glue ops for Ascend NPU — plain torch, no Triton.

The CUDA variant (`../nvidia/ops/hc.py`) fuses these five ops into Triton kernels
and registers them as custom ops. Those kernels use CUDA-only intrinsics
(`tl.extra.cuda.gdc_wait`) and do not compile on the Ascend Triton dialect, so
this backend keeps the exact same public API and semantics and computes them
with elementwise torch math in fp32, rounding back to the input dtype where the
CUDA kernels round.

Semantics mirror the CUDA kernels one for one:

* grouped Gemma RMSNorm: per-group `x*rrms*(1+w)`, groups of `DIM//G`
* `hc_silu`: divide by HC **before** the SiLU
* `hc_gate_mix`: `mean_hc(sigmoid(gate_s) * x_s)`, HC-major stream layout
* `hc_combine`: `residual + block * (2*sigmoid(inj/HC))`, rounded to residual dtype
* `hc_combine_norm`: the same combine, rounded, then the grouped norm
"""

from __future__ import annotations

import torch


def _check_unit_inner_stride(x: torch.Tensor) -> None:
    if x.stride(-1) != 1:
        raise ValueError("hyperconnection ops require unit inner stride")


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    _check_unit_inner_stride(x)
    dim = x.shape[-1]
    if dim % num_groups:
        raise ValueError(f"{dim} is not divisible by num_groups={num_groups}")
    group_dim = dim // num_groups
    if weight.numel() not in (group_dim, dim):
        raise ValueError(
            f"norm weight has {weight.numel()} elements; expected {group_dim} or {dim}"
        )
    grouped = x.float().unflatten(-1, (num_groups, group_dim))
    rrms = torch.rsqrt(grouped.square().mean(dim=-1, keepdim=True) + eps)
    normalized = grouped * rrms
    affine = weight.float()
    if affine.numel() == group_dim:
        normalized = normalized + normalized * affine
    else:
        normalized = normalized + normalized * affine.unflatten(-1, (num_groups, group_dim))
    return normalized.flatten(-2).to(x.dtype)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    _check_unit_inner_stride(x)
    scaled = x.float() / hc_count
    return (scaled * torch.sigmoid(scaled)).to(x.dtype)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    _check_unit_inner_stride(x)
    _check_unit_inner_stride(gate)
    if x.shape != gate.shape:
        raise ValueError("hc_gate_mix expects matching value and gate shapes")
    dim = x.shape[-1]
    if dim % hc_count:
        raise ValueError(f"{dim} is not divisible by hc_count={hc_count}")
    inner = dim // hc_count
    values = x.float().unflatten(-1, (hc_count, inner))
    gates = gate.float().unflatten(-1, (hc_count, inner))
    mixed = (torch.sigmoid(gates) * values).mean(dim=-2)
    return mixed.to(x.dtype)


def _combine(residual: torch.Tensor, block_output: torch.Tensor | None,
             injection_logits: torch.Tensor | None, hc_count: int) -> torch.Tensor:
    dim = residual.shape[-1]
    if dim % hc_count:
        raise ValueError(f"{dim} is not divisible by hc_count={hc_count}")
    inner = dim // hc_count
    if block_output is None:
        # Nothing to fold in yet (first block of the stack, or a block with no
        # PLE contribution): the stream state is already the combined residual.
        return residual
    if block_output.shape != (residual.shape[0], inner):
        raise ValueError("hc_combine expects block output shaped [N, HC_DIM]")
    if injection_logits is None:
        raise ValueError("hc_combine needs injection logits to fold a block output")
    if injection_logits.shape != (residual.shape[0], hc_count):
        raise ValueError("hc_combine expects injection logits shaped [N, HC]")
    scale = 2.0 * torch.sigmoid(injection_logits.float() / hc_count)
    streams = residual.float().unflatten(-1, (hc_count, inner))
    combined = streams + block_output.float().unsqueeze(-2) * scale.unsqueeze(-1)
    return combined.flatten(-2).to(residual.dtype)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    _check_unit_inner_stride(residual)
    return _combine(residual, block_output, injection_logits, hc_count)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_unit_inner_stride(residual)
    combined = _combine(residual, block_output, injection_logits, hc_count)
    # The CUDA path rounds the materialized combine to the stream dtype before
    # normalising, which is exactly this separate call on the rounded tensor.
    normalized = grouped_gemma_rmsnorm(combined, norm_weight, eps, hc_count)
    return combined, normalized


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
]
