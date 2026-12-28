"""Fuse checkpoint-layout HF weights into the names vLLM loads online.

The disk export keeps the checkpoint layout (`in_proj_qkv` + `in_proj_z`, ...);
vLLM instead wants the fused modules (`in_proj_qkvz`, `qkv_proj`, ...).  The
engine fuses them itself while streaming, but a pair straddling two broadcast
buckets would leave it with half a merge.  Doing the concatenation here makes
each fused tensor atomic in the stream and halves the tensor count.

Kept in lockstep with
`roll/third_party/vllm/models/qwen3_8_flash_next/npu/model.py`:
`_PACKED_SPLIT_TARGETS` and `_HC_STACKED_SOURCES`.
"""

from __future__ import annotations

import torch

# (source suffixes, target suffix, cat dim, row padding)
_RULES = (
    (
        (".linear_attn.in_proj_qkv.weight", ".linear_attn.in_proj_z.weight"),
        ".linear_attn.in_proj_qkvz.weight",
        0,
        0,
    ),
    (
        (".linear_attn.in_proj_b.weight", ".linear_attn.in_proj_a.weight"),
        ".linear_attn.in_proj_ba.weight",
        0,
        0,
    ),
    (
        (".self_attn.q_proj.weight", ".self_attn.k_proj.weight", ".self_attn.v_proj.weight"),
        ".self_attn.qkv_proj.weight",
        0,
        0,
    ),
    (
        (".mlp.shared_expert.gate_proj.weight", ".mlp.shared_expert.up_proj.weight"),
        ".mlp.shared_expert.gate_up_proj.weight",
        0,
        0,
    ),
    (
        (
            "hyper_connection.input_mix_weight_down.weight",
            "hyper_connection.block_inject_weight.weight",
        ),
        "hyper_connection.input_mix_weight_down_block_inject.weight",
        0,
        16,
    ),
)


class VllmWeightFuser:
    """Streaming HF-name -> fused-name rewrite with cross-bucket buffering.

    Input and output are the `(name, tensor)` pair lists the weight updater
    passes to `broadcast_parameter`.
    """

    def __init__(self) -> None:
        self._pending: dict[str, list[torch.Tensor | None]] = {}

    def feed(self, named_weights: list[tuple[str, torch.Tensor]]) -> list[tuple[str, torch.Tensor]]:
        out: list[tuple[str, torch.Tensor]] = []
        for name, tensor in named_weights:
            rule = next((r for r in _RULES if any(name.endswith(s) for s in r[0])), None)
            if rule is None:
                out.append((name, tensor))
                continue
            sources, target, dim, pad = rule
            matched = next(src for src in sources if name.endswith(src))
            fused = name[: -len(matched)] + target
            parts = self._pending.setdefault(fused, [None] * len(sources))
            parts[sources.index(matched)] = tensor
            if all(part is not None for part in parts):
                del self._pending[fused]
                out.append((fused, _concat(parts, dim, pad)))  # type: ignore[arg-type]
        return out

    def flush(self) -> list[tuple[str, torch.Tensor]]:
        if not self._pending:
            return []
        missing = {name: [i for i, p in enumerate(parts) if p is None]
                   for name, parts in self._pending.items()}
        raise ValueError(f"vLLM weight fusion is missing shards: {missing}")


def _concat(parts: list[torch.Tensor], dim: int, pad: int) -> torch.Tensor:
    if pad:
        rows = sum(part.shape[dim] for part in parts)
        remainder = rows % pad
        if remainder:
            filler = parts[0].new_zeros((pad - remainder, *parts[0].shape[1:]))
            parts = [*parts, filler.to(parts[0].dtype)]
    return torch.cat(parts, dim=dim)
