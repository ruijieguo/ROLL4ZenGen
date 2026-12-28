# SPDX-License-Identifier: Apache-2.0
"""QSA paged ops for Ascend NPU — plain torch, no Triton.

The CUDA variant (`../nvidia/ops/qsa.py`) implements these with five Triton
kernels plus two vLLM C++ top-k ops, and refuses to run off CUDA. On NPU the
same math is expressed with gather / matmul / softmax, keeping the public
signatures and the validation rules of the CUDA wrappers so callers are
unchanged.

Differences that are intentional and documented at the call sites:

* top-k is `torch.topk` over the visible logits. The CUDA path uses
  `persistent_topk`, which breaks ties by device order; the selected *set* is
  the same, the ordering of equal scores may differ.
* the split-k reduction is folded into a single pass. It is the same
  mathematically; only the fp32 accumulation order changes.
"""

from __future__ import annotations

import logging
import math
import os

import torch

logger = logging.getLogger(__name__)

__all__ = [
    "expand_qsa_block_indices_cuda",
    "qsa_compress_groups_with_ratio",
    "qsa_mqa_paged",
    "qsa_select_paged_tokens",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
]


def _validate_mqa(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError("QSA query must be [rows, heads, head_dim]")


def _ops_debug_sync(label: str) -> None:
    """Surface an async device failure at the stage that produced it."""
    if os.environ.get("QWEN38_NPU_SYNC") == "1":
        torch.npu.synchronize()
        logger.info("qsa ops stage %s ok", label)


def _normalize_paged_cache(cache: torch.Tensor) -> torch.Tensor:
    """Present a page cache as [pages, page_size, 1, width].

    vllm-ascend's reshape drops the head axis for some state specs, so the
    kernels below re-insert it rather than reject the layout.
    """
    if cache.ndim == 4:
        return cache
    if cache.ndim == 3:
        return cache.unsqueeze(2)
    if cache.ndim == 2:
        return cache.unsqueeze(2).unsqueeze(2)
    raise ValueError("QSA paged cache must have 2 to 4 dimensions")


def _paged_flat_view(cache: torch.Tensor):
    """Return a row-flat view over a page-strided [pages, page_size, ...] cache.

    Ascend's unified KV allocation can expose a non-contiguous view whose page
    stride (``stride(0)``) is larger than one logical page, while the trailing
    ``cache.shape[2:]`` rows stay contiguous.  ``reshape(-1, ...)`` on such a
    view copies instead of aliasing the backing store, so build a row view of
    the storage and address rows as ``page * page_stride + offset * row_stride``.
    """
    inner = tuple(int(s) for s in cache.shape[2:])
    inner_elems = 1
    for s in inner:
        inner_elems *= s
    if inner_elems <= 0 or cache.stride(1) % inner_elems or cache.stride(0) % inner_elems:
        raise ValueError("QSA paged cache inner rows must be contiguous")
    inner_strides = []
    acc = 1
    for s in reversed(inner):
        inner_strides.append(acc)
        acc *= s
    inner_strides = tuple(reversed(inner_strides))
    elem = cache.element_size()
    storage_elems = cache.untyped_storage().nbytes() // elem
    storage_offset = cache.storage_offset()
    avail_rows = (storage_elems - storage_offset) // inner_elems
    flat = torch.as_strided(
        cache,
        (avail_rows, *inner),
        (inner_elems, *inner_strides),
        storage_offset,
    )
    return flat, cache.stride(0) // inner_elems, cache.stride(1) // inner_elems


def _gather_paged(cache: torch.Tensor, physical: torch.Tensor, offset: torch.Tensor,
                  valid: torch.Tensor) -> torch.Tensor:
    """Gather cache[physical, offset] → [rows, width, num_kv_heads, head_dim]."""

    # Page-strided views (Ascend unified KV caches) are not contiguous, so a
    # flat reshape would copy the cache and read stale data.  Address the
    # backing storage through the derived row stride instead.
    flat, page_stride, row_stride = _paged_flat_view(cache)
    row = physical.clamp(0, cache.shape[0] - 1) * page_stride + (
        offset.clamp(0, cache.shape[1] - 1) * row_stride
    )
    row = row.clamp(0, flat.shape[0] - 1)
    gathered = flat[row]
    return gathered * valid[..., None, None].to(gathered.dtype)


def _page_lookup(k_cache: torch.Tensor, page_table: torch.Tensor,
                 token_to_req: torch.Tensor, logical_token: torch.Tensor,
                 valid_token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve logical token ids to (physical page, page offset, still-valid)."""

    page_size = k_cache.shape[1]
    width = page_table.shape[1]
    request = token_to_req.clamp_min(0)
    safe_token = logical_token.clamp_min(0)
    logical_page = (safe_token // page_size).clamp_max(width - 1)
    offset = safe_token % page_size
    request_valid = (token_to_req >= 0) & (token_to_req < page_table.shape[0])
    # `logical_page` is [rows, columns]; the per-token request ids must be
    # broadcast along that axis rather than aligned with the column count.
    physical = page_table[request.clamp_max(page_table.shape[0] - 1)[:, None],
                          logical_page]
    valid = (valid_token & request_valid[:, None] & (logical_token >= 0)
             & (logical_token // page_size < width)
             & (physical >= 0) & (physical < k_cache.shape[0]))
    return physical, offset, valid


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    num_columns: int | None = None,
    score_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute QSA scores directly from a paged compressed-key cache."""

    _validate_mqa(q)
    k_cache = _normalize_paged_cache(k_cache)
    if k_cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, head_dim]")
    if k_cache.shape[3] != q.shape[2]:
        raise ValueError("QSA query and cache dimensions must match")
    if page_table.ndim != 2:
        raise ValueError("QSA page table must be two-dimensional")
    if token_to_req.shape != (q.shape[0],):
        raise ValueError("QSA request mapping must match query rows")
    if query_positions.shape != (q.shape[0],):
        raise ValueError("QSA query positions must match query rows")
    if sequence_lengths.shape != (page_table.shape[0],):
        raise ValueError("QSA sequence lengths must match page-table requests")
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    divisor = math.sqrt(q.shape[2]) if score_scale is None else score_scale
    if divisor <= 0:
        raise ValueError("QSA score scale must be positive")

    rows = q.shape[0]
    capacity = page_table.shape[1] * k_cache.shape[1]
    columns = capacity if num_columns is None else num_columns
    if columns < 0:
        raise ValueError("QSA score width must be non-negative")

    request = token_to_req.clamp(0, max(0, sequence_lengths.numel() - 1))
    visible = torch.minimum((query_positions + 1) // compress_ratio,
                            sequence_lengths[request] // compress_ratio)
    visible_blocks = visible.to(torch.int32)
    if not rows or not columns:
        return (torch.empty((rows, columns), dtype=torch.float32, device=q.device),
                visible_blocks)

    column_ids = torch.arange(columns, device=q.device, dtype=torch.int64)
    live = column_ids[None, :] < visible[:, None]
    physical, offset, valid = _page_lookup(k_cache, page_table, token_to_req,
                                           column_ids.expand(rows, -1), live)
    keys = _gather_paged(k_cache, physical, offset, valid)[..., 0, :]   # [rows, columns, dim]
    # relu(k·q) summed over heads, then scaled — matches the CUDA kernel.
    dots = torch.einsum("rcd,rhd->rch", keys.float(), q.float()).clamp_min(0.0)
    score = dots.sum(-1) / divisor
    logits = torch.where(valid, score, torch.full_like(score, float("-inf")))
    return logits, visible_blocks


def expand_qsa_block_indices_cuda(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_to_req: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand compressed blocks and compact the causal tail of the open group."""

    if token_topk % compress_ratio:
        raise ValueError("QSA token top-k must be divisible by compression ratio")
    # Width of the selected-block table: the scorer may cap it below
    # `token_topk // compress_ratio` when fewer compressed columns exist.
    block_topk = int(block_indices.shape[1])
    output_width = token_topk + compress_ratio - 1
    if block_indices.shape[0] != query_positions.numel():
        raise ValueError("QSA compressed top-k has an invalid shape")
    if token_to_req.shape != query_positions.shape:
        raise ValueError("QSA request mapping must match query positions")
    if sequence_lengths.ndim != 1 or not sequence_lengths.shape[0]:
        raise ValueError("QSA request sequence lengths must be nonempty")
    if out is None:
        out = torch.empty((block_indices.shape[0], output_width),
                          dtype=torch.int32, device=block_indices.device)
    elif out.shape != (block_indices.shape[0], output_width):
        raise ValueError("QSA expansion output has an invalid shape")
    if not block_indices.shape[0]:
        return out
    if block_topk <= 0:
        # No compressed block fits the budget: only the open-group tail is
        # attendable, and it still must be emitted. Keep every op at the full
        # output width — zero-width tensors trip the vector core.
        position = query_positions.to(torch.int64)
        request = token_to_req.clamp(0, max(0, sequence_lengths.numel() - 1))
        seq_lengths = sequence_lengths[request].to(torch.int64)
        tail_start = ((position + 1) // compress_ratio) * compress_ratio
        cols = torch.arange(
            output_width, device=out.device, dtype=torch.int64
        )[None, :]
        token = tail_start[:, None] + cols
        valid = (cols < compress_ratio - 1) & (token < seq_lengths[:, None])
        out.copy_(torch.where(valid, token, torch.full_like(token, -1)).to(out.dtype))
        return out

    rows = block_indices.shape[0]
    request = token_to_req.clamp(0, max(0, sequence_lengths.numel() - 1))
    position = query_positions.to(torch.int64)
    seq_lengths = sequence_lengths[request].to(torch.int64)
    if os.environ.get("QWEN38_NPU_SYNC") == "1" and not getattr(
        expand_qsa_block_indices_cuda, "_logged", False
    ):
        expand_qsa_block_indices_cuda._logged = True
        logger.info(
            "qsa expand: rows=%d block_topk=%d output_width=%d rows_len=%d "
            "pos_max=%d seq_max=%d",
            rows, block_topk, output_width, sequence_lengths.numel(),
            int(position.max()), int(seq_lengths.max()),
        )
    complete_blocks = torch.minimum(
        torch.minimum((position + 1) // compress_ratio, seq_lengths // compress_ratio),
        torch.full_like(position, block_topk),
    )
    expanded_count = complete_blocks * compress_ratio
    tail_start = ((position + 1) // compress_ratio) * compress_ratio
    tail_count = (position + 1) - tail_start

    column_ids = torch.arange(output_width, device=block_indices.device, dtype=torch.int64)
    columns = column_ids[None, :].expand(rows, -1)
    is_expanded = columns < expanded_count[:, None]
    rank = (columns // compress_ratio).clamp_max(block_topk - 1)
    block = torch.gather(block_indices.to(torch.int64), 1, rank)
    _ops_debug_sync("expand-gather")
    expanded = block * compress_ratio + (columns % compress_ratio)
    tail_offset = columns - expanded_count[:, None]
    is_tail = ((columns >= expanded_count[:, None])
               & (tail_offset < tail_count[:, None])
               & (tail_offset < compress_ratio - 1))
    token = torch.where(is_expanded, expanded, tail_start[:, None] + tail_offset)
    valid = (is_expanded | is_tail) & (token >= 0) & (token < seq_lengths[:, None])
    _ops_debug_sync("expand-mask")
    return out.copy_(torch.where(valid, token, torch.full_like(token, -1)).to(out.dtype))


def qsa_select_paged_tokens(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Score, select, and expand QSA indices.

    `torch.topk` replaces the CUDA `persistent_topk`: the selected set is the
    same top-k of the visible columns, the ordering of equal scores may differ.
    """

    rows = q.shape[0]
    output_width = token_topk + compress_ratio - 1
    if out is None:
        out = torch.empty((rows, output_width), dtype=torch.int32, device=q.device)
    if out.shape != (rows, output_width):
        raise ValueError("QSA selection output has an invalid shape")
    if not rows:
        return out

    block_topk = token_topk // compress_ratio
    logits, _visible = qsa_mqa_paged(
        q, k_cache, page_table, token_to_req, query_positions, sequence_lengths,
        compress_ratio,
    )
    _ops_debug_sync("select-score")
    block_topk = min(block_topk, logits.shape[1])
    if block_topk <= 0:
        blocks = torch.zeros((rows, 0), dtype=torch.int32, device=q.device)
    else:
        _values, index = torch.topk(logits, block_topk, dim=-1, largest=True)
        blocks = index.to(torch.int32)
        # Columns beyond `visible` are -inf; they must not be selected.
        visible = _visible.to(torch.int64)
        rank = torch.arange(block_topk, device=q.device)[None, :]
        usable = rank < visible[:, None]
        blocks = torch.where(usable, blocks, torch.full_like(blocks, -1))
    _ops_debug_sync("select-topk")
    expand_qsa_block_indices_cuda(blocks, query_positions, sequence_lengths,
                                  token_to_req, compress_ratio, token_topk, out)
    _ops_debug_sync("select-expand")
    return out


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16 K/V caches."""

    k_cache = _normalize_paged_cache(k_cache)
    v_cache = _normalize_paged_cache(v_cache)
    if q.ndim != 3 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if logical_indices.ndim != 2 or logical_indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if logical_indices.shape[1] <= 0:
        raise ValueError("QSA sparse attention requires a positive selection width")
    if q.shape[2] != k_cache.shape[3] or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    if out is None:
        out = torch.empty_like(q)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    if not q.shape[0]:
        return out

    rows = q.shape[0]
    topk = logical_indices.shape[1]
    num_kv = k_cache.shape[2]
    head_dim = q.shape[2]
    group = q.shape[1] // num_kv
    scale = head_dim ** -0.5

    physical, offset, valid = _page_lookup(k_cache, block_table, token_to_req,
                                           logical_indices,
                                           torch.ones_like(logical_indices, dtype=torch.bool))
    _ops_debug_sync("sparse-lookup")
    keys = _gather_paged(k_cache, physical, offset, valid)      # [rows, topk, kv, dim]
    values = _gather_paged(v_cache, physical, offset, valid)
    _ops_debug_sync("sparse-gather")

    query = q.float().reshape(rows, num_kv, group, head_dim)     # [rows, kv, group, dim]
    # Lay both caches out as [rows, kv, topk, dim] so the reductions are plain
    # batched matmuls; the permuted einsum forms trip the vector core.
    keys_kv = keys.float().permute(0, 2, 1, 3).contiguous()
    scores = torch.matmul(query, keys_kv.transpose(-1, -2)) * scale
    _ops_debug_sync("sparse-score")
    scores = torch.where(valid[:, None, None, :], scores,
                         torch.full_like(scores, float("-inf")))
    reference = scores.amax(dim=-1, keepdim=True)
    finite = torch.isfinite(reference)
    shifted = torch.where(finite, scores - reference, torch.zeros_like(scores))
    probabilities = torch.softmax(shifted, dim=-1)
    probabilities = torch.where(finite, probabilities, torch.zeros_like(probabilities))
    _ops_debug_sync("sparse-softmax")
    values_kv = values.float().permute(0, 2, 1, 3).contiguous()
    weighted = torch.matmul(probabilities, values_kv)
    _ops_debug_sync("sparse-weighted")
    return out.copy_(weighted.reshape(rows, num_kv * group, head_dim).to(out.dtype))


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""

    # vllm-ascend reshapes state caches as [pages, page_size, head, width]; the
    # head dimension may be dropped depending on the spec, so accept 2-4 dims.
    if cache.ndim not in (2, 3, 4):
        raise ValueError("QSA cache must have 2 to 4 dimensions")
    if cache.ndim == 4 and cache.shape[2] != 1:
        raise ValueError("QSA cache must carry one head")
    width = int(cache.shape[-1])
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.ndim != 2 or rows.shape[1] != width:
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    cache_view = cache.unsqueeze(1) if cache.ndim == 2 else cache
    page_size = cache_view.shape[1]
    pages = cache_view.shape[0]
    flat, page_stride, row_stride = _paged_flat_view(cache_view)
    slots = slot_mapping.to(torch.int64)
    page = torch.div(slots.clamp_min(0), page_size, rounding_mode="floor")
    offset = slots.clamp_min(0).remainder(page_size)
    valid = (slots >= 0) & (page < pages)
    index = page * page_stride + offset * row_stride
    safe_index = torch.where(valid, index, torch.zeros_like(index))
    if cache_view.ndim == 4:
        src = rows[:, None, :].to(cache.dtype)
    else:
        src = rows.to(cache.dtype)
    mask = valid.reshape(valid.shape[0], *([1] * len(flat.shape[1:])))
    safe = torch.where(mask, src, flat[0].expand_as(src))
    flat.index_copy_(0, safe_index.clamp(0, flat.shape[0] - 1), safe)


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""

    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        compressor_state_cache = _normalize_paged_cache(compressor_state_cache)
        if compressor_state_cache.shape[2] != 1:
            raise ValueError("QSA compressor-state cache has an invalid shape")
    if (compressor_state_cache.shape[1] < compress_ratio
            or compressor_state_cache.shape[3] != raw_keys.shape[2]
            or compressor_state_cache.dtype != raw_keys.dtype):
        raise ValueError("QSA compressor-state cache does not match the compression layout")
    if compressor_state_block_table.ndim != 2 or compressor_state_block_table.shape[1] < 1:
        raise ValueError("QSA compressor-state block table must contain one block per request")
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    if compressor_state_block_table.shape[0] < query_start_loc.shape[0] - 1:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None:
        rope_cache = _normalize_paged_cache(rope_cache)
        if (rope_cache.shape[:3] != compressor_state_cache.shape[:3]
                or rope_cache.shape[3] != 3
                or rope_cache.dtype != torch.int64):
            raise ValueError("QSA packed position view has an invalid shape or dtype")

    head_dim = raw_keys.shape[2]
    pooled = torch.zeros((rows, 1, head_dim), dtype=raw_keys.dtype, device=raw_keys.device)
    first_positions = torch.zeros((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions

    device = raw_keys.device
    row_ids = torch.arange(rows, device=device)
    request = token_to_req.clamp_min(0)
    end_position = logical_positions.to(torch.int64)
    row_start = query_start_loc[request].to(torch.int64)
    row_end = query_start_loc[request + 1].to(torch.int64)
    chunk_start = end_position - (row_ids - row_start)
    state_block = compressor_state_block_table[request, 0].to(torch.int64)
    state_size = compressor_state_cache.shape[1]
    request_valid = (token_to_req >= 0) & (token_to_req < query_start_loc.shape[0] - 1)
    state_valid = (state_block >= 0) & (state_block < compressor_state_cache.shape[0])
    valid_row = (request_valid & (row_ids >= row_start) & (row_ids < row_end)
                 & (end_position >= compress_ratio - 1) & (compressed_slots >= 0))

    ring_flat, ring_page_stride, ring_row_stride = _paged_flat_view(compressor_state_cache)
    safe_block = state_block.clamp(0, compressor_state_cache.shape[0] - 1)
    accumulator = torch.zeros((rows, head_dim), dtype=torch.float32, device=device)
    for group_offset in range(compress_ratio):
        position = end_position - (compress_ratio - 1 - group_offset)
        use_raw = position >= chunk_start
        raw_row = row_start + position - chunk_start
        raw_inside = (raw_row >= row_start) & (raw_row < row_end) & (raw_row < rows)
        raw_values = raw_keys[:, 0, :].float()[raw_row.clamp(0, rows - 1)]
        raw_values = torch.where((use_raw & raw_inside)[:, None], raw_values,
                                 torch.zeros_like(raw_values))
        ring_offset = position.remainder(state_size).clamp(0, state_size - 1)
        ring_index = (safe_block * ring_page_stride + ring_offset * ring_row_stride).clamp(
            0, ring_flat.shape[0] - 1
        )
        ring_values = ring_flat[ring_index][:, 0, :].float()
        contribute = valid_row & (state_valid | use_raw)
        take_ring = (~use_raw) & state_valid
        ring_values = torch.where(take_ring[:, None], ring_values, torch.zeros_like(ring_values))
        accumulator = accumulator + torch.where(contribute[:, None],
                                                raw_values + ring_values,
                                                torch.zeros_like(accumulator))
    pooled[:, 0, :] = (accumulator / compress_ratio).to(pooled.dtype)

    first_position = end_position - compress_ratio + 1
    if rope_cache is None:
        first_positions[:, :] = torch.where(valid_row[:, None], first_position[:, None],
                                            torch.zeros_like(first_positions))
    else:
        rope_flat, rope_page_stride, rope_row_stride = _paged_flat_view(rope_cache)
        first_from_raw = first_position >= chunk_start
        raw_first_row = (row_start + first_position - chunk_start).clamp(0, rows - 1)
        raw_position_values = raw_positions[:, 0, :].to(torch.int64)[raw_first_row]
        rope_offset = first_position.remainder(state_size).clamp(0, state_size - 1)
        rope_index = (safe_block * rope_page_stride + rope_offset * rope_row_stride).clamp(
            0, rope_flat.shape[0] - 1
        )
        rope_position_values = rope_flat[rope_index][:, 0, :]
        position_values = torch.where(first_from_raw[:, None], raw_position_values,
                                      rope_position_values)
        position_values = torch.where(valid_row[:, None], position_values,
                                      torch.zeros_like(position_values))
        first_positions[:, :] = position_values
    return pooled, first_positions
