"""Adapter initialization from an existing LoRA checkpoint.

This module holds the pure, process-local pieces of the ``init`` start mode:
digests, adapter-state comparison, the layout manifest, and the load receipt.
It deliberately knows nothing about Megatron, vLLM, or the training pipeline.
The callers that own those subsystems (model providers, strategies, pipelines)
import the functions below so that every rank and the Rise control plane agree
on the same on-disk contracts.

Recipes that must stay identical wherever a digest is recomputed:

* ``_compute_tensor_digest`` is sha256 over a canonical-JSON header
  ``{"dtype": <dtype>, "shape": [<dim>, ...]}``, a NUL byte, then the raw bytes
  of the tensor after detach, CPU move, and ``contiguous()``. The dtype is part
  of the header because the same bytes under ``int8`` and ``uint8`` are not the
  same value. Bytes are read through a ``uint8`` view so ``bfloat16`` works
  without going through numpy's dtype table.
* ``_compute_state_digest`` is sha256 over ``<key>\\t<digest>`` lines for keys in
  sorted order joined by ``"\\n"``, with no trailing newline.
* ``_canonical_json_digest`` is sha256 over ``json.dumps`` with sorted keys,
  compact separators, UTF-8 output, and NaN rejected.

The receipt (``init_receipt.json``) is a single JSON object with the fixed keys
``schema``, ``adapter_path``, ``layout_manifest_sha256``, ``rank_records``,
``optimizer_masters`` and ``vllm_admission``; absent items are written as
``null``. ``rank_records`` is a list of ``{rank, keys_loaded, state_digest}``
sorted by rank; ``optimizer_masters`` is a list of ``{key, digest}`` sorted by
key; ``vllm_admission`` is ``{adapter_name, tensor_count}`` or ``null``. Receipts
are written through a temporary file and renamed, so a reader never sees a
half-written document.
"""

import hashlib
import json
import os
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import torch


INIT_EXIT = 65
"""Process exit code for a failed adapter initialization.

The value is fixed by the P3 design: 65 is ``EX_DATAERR``. 1 and 2 are generic
failure and argparse errors, 3 and 4 are taken by the Rise pre-checks and the
real-update check, so the drivers (``scripts/qwen38/run_sft_validation.py`` and
Rise's GRPO launcher) exit with this code when ``AdapterInitError`` escapes.
"""

RECEIPT_SCHEMA = "roll_adapter_init_receipt.v1"
"""Value of the ``schema`` key in ``init_receipt.json``."""

LAYOUT_SCHEMA = "roll_adapter_layout.v1"
"""Value of the ``schema`` key in ``adapter_layout.json``."""

PathLike = Union[str, "os.PathLike"]

_RECEIPT_KEYS = (
    "schema",
    "adapter_path",
    "layout_manifest_sha256",
    "rank_records",
    "optimizer_masters",
    "vllm_admission",
)
_READ_CHUNK_SIZE = 1 << 20


class AdapterInitError(RuntimeError):
    """Raised when initializing a trainable adapter from a checkpoint fails."""


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------


def _compute_tensor_digest(tensor: torch.Tensor) -> str:
    """Hash dtype, shape, and raw byte content of one detached CPU tensor."""
    if not isinstance(tensor, torch.Tensor):
        raise AdapterInitError(f"expected a tensor, got {type(tensor).__name__}")
    value = tensor.detach().cpu().contiguous()
    header = json.dumps(
        {"dtype": str(value.dtype), "shape": list(value.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(b"\x00")
    if value.numel():
        # A one-dimensional uint8 view covers every dtype, including bf16, and
        # hands hashlib a buffer instead of a second copy of the payload.
        digest.update(value.reshape(-1).view(torch.uint8).numpy().data)
    return digest.hexdigest()


def _compute_state_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Hash an adapter state dict as sorted ``<key>\\t<digest>`` lines."""
    lines = []
    for key in sorted(state_dict.keys()):
        value = state_dict[key]
        if not isinstance(value, torch.Tensor):
            raise AdapterInitError(f"state entry {key!r} is not a tensor")
        lines.append(f"{key}\t{_compute_tensor_digest(value)}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _compute_file_sha256(path: PathLike) -> str:
    """Hash a file in chunks."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_READ_CHUNK_SIZE), b""):
                digest.update(chunk)
    except OSError as exc:
        raise AdapterInitError(f"cannot read {path}: {exc.strerror or type(exc).__name__}") from None
    return digest.hexdigest()


def _canonical_json_digest(value: Any) -> str:
    """Hash a JSON-serializable value with sorted keys and compact separators."""
    try:
        text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AdapterInitError(f"value is not canonical JSON: {exc}") from None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Adapter state comparison
# ---------------------------------------------------------------------------


def compare_adapter_states(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
) -> Tuple[List[str], List[str], List[str]]:
    """Compare an adapter state dict against what a shard provides.

    Returns ``(missing, unexpected, shape_mismatched)``: keys only in
    ``expected``, keys only in ``actual``, and keys whose shape or tensor-ness
    disagrees. All three lists are sorted. This is the structural check that
    runs before loading, with the same rule as
    ``megatron_strategy.py:2018-2033``; value equality is not checked here. After
    loading, compare ``_compute_state_digest`` of the loaded state against the
    expected digest.
    """
    expected_keys = set(expected.keys())
    actual_keys = set(actual.keys())
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    shape_mismatched = [
        key
        for key in sorted(expected_keys & actual_keys)
        if isinstance(expected[key], torch.Tensor)
        and (not isinstance(actual[key], torch.Tensor) or expected[key].shape != actual[key].shape)
    ]
    return missing, unexpected, shape_mismatched


# ---------------------------------------------------------------------------
# Load receipt
# ---------------------------------------------------------------------------


def _check_text(field: str, value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise AdapterInitError(f"{field} must be a non-empty string")
    return value


def _optional_text(field: str, value: Any) -> Optional[str]:
    return None if value is None else _check_text(field, value)


def _check_count(field: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AdapterInitError(f"{field} must be a non-negative int")
    return value


def _check_keys(field: str, record: Any, allowed: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(record, Mapping):
        raise AdapterInitError(f"{field} must be a mapping")
    unexpected = sorted(set(record.keys()) - set(allowed))
    if unexpected:
        raise AdapterInitError(f"{field} has unexpected keys: {unexpected}")
    missing = [key for key in allowed if key not in record]
    if missing:
        raise AdapterInitError(f"{field} is missing keys: {missing}")
    return record


def _normalize_rank_records(records: Optional[Sequence[Mapping[str, Any]]]) -> Optional[List[Dict[str, Any]]]:
    if records is None:
        return None
    normalized = []
    seen = set()
    for index, raw in enumerate(records):
        record = _check_keys(f"rank_records[{index}]", raw, ("rank", "keys_loaded", "state_digest"))
        rank = _check_count(f"rank_records[{index}].rank", record["rank"])
        if rank in seen:
            raise AdapterInitError(f"rank_records repeats rank {rank}")
        seen.add(rank)
        normalized.append(
            {
                "rank": rank,
                "keys_loaded": _check_count(f"rank_records[{index}].keys_loaded", record["keys_loaded"]),
                "state_digest": _check_text(f"rank_records[{index}].state_digest", record["state_digest"]),
            }
        )
    return sorted(normalized, key=lambda item: item["rank"])


def _normalize_optimizer_masters(records: Optional[Sequence[Mapping[str, Any]]]) -> Optional[List[Dict[str, str]]]:
    if records is None:
        return None
    normalized = []
    seen = set()
    for index, raw in enumerate(records):
        record = _check_keys(f"optimizer_masters[{index}]", raw, ("key", "digest"))
        key = _check_text(f"optimizer_masters[{index}].key", record["key"])
        if key in seen:
            raise AdapterInitError(f"optimizer_masters repeats key {key!r}")
        seen.add(key)
        normalized.append({"key": key, "digest": _check_text(f"optimizer_masters[{index}].digest", record["digest"])})
    return sorted(normalized, key=lambda item: item["key"])


def _normalize_vllm_admission(admission: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    if admission is None:
        return None
    record = _check_keys("vllm_admission", admission, ("adapter_name", "tensor_count"))
    return {
        "adapter_name": _check_text("vllm_admission.adapter_name", record["adapter_name"]),
        "tensor_count": _check_count("vllm_admission.tensor_count", record["tensor_count"]),
    }


def _normalize_receipt(
    adapter_path: Optional[PathLike],
    layout_manifest_sha256: Optional[str],
    rank_records: Optional[Sequence[Mapping[str, Any]]],
    optimizer_masters: Optional[Sequence[Mapping[str, Any]]],
    vllm_admission: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    resolved_path = None
    if adapter_path is not None:
        resolved_path = os.fspath(adapter_path)
        if isinstance(resolved_path, bytes):
            raise AdapterInitError("adapter_path must be a str path, not bytes")
    return {
        "schema": RECEIPT_SCHEMA,
        "adapter_path": resolved_path,
        "layout_manifest_sha256": _optional_text("layout_manifest_sha256", layout_manifest_sha256),
        "rank_records": _normalize_rank_records(rank_records),
        "optimizer_masters": _normalize_optimizer_masters(optimizer_masters),
        "vllm_admission": _normalize_vllm_admission(vllm_admission),
    }


def write_init_receipt(
    path: PathLike,
    *,
    adapter_path: Optional[PathLike],
    layout_manifest_sha256: Optional[str],
    rank_records: Optional[Sequence[Mapping[str, Any]]],
    optimizer_masters: Optional[Sequence[Mapping[str, Any]]],
    vllm_admission: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Write ``init_receipt.json`` atomically and return what was written.

    ``layout_manifest_sha256`` is ``layout_digest`` of the manifest this run
    loaded against, not the hash of the manifest file's bytes, so key order and
    indentation do not matter. Any item the caller does not have is passed as
    ``None`` and recorded as ``null``; SFT runs pass ``vllm_admission=None``.
    """
    payload = _normalize_receipt(
        adapter_path, layout_manifest_sha256, rank_records, optimizer_masters, vllm_admission
    )
    target = os.fspath(path)
    if isinstance(target, bytes):
        raise AdapterInitError("receipt path must be a str path, not bytes")
    directory = os.path.dirname(os.path.abspath(target))
    try:
        os.makedirs(directory, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".init_receipt-", suffix=".tmp", dir=directory)
    except OSError as exc:
        raise AdapterInitError(f"cannot write init receipt {target}: {exc.strerror or type(exc).__name__}") from None
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except OSError as exc:
        raise AdapterInitError(f"cannot write init receipt {target}: {exc.strerror or type(exc).__name__}") from None
    finally:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
    return payload


def read_init_receipt(path: PathLike) -> Dict[str, Any]:
    """Read and validate a receipt written by :func:`write_init_receipt`.

    An unreadable or unparsable file raises ``AdapterInitError`` naming only the
    path; a readable file with the wrong schema or a malformed record also names
    what is wrong, since that is a writer bug rather than a missing file.
    """
    target = os.fspath(path)
    try:
        with open(target, "r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError):
        raise AdapterInitError(f"cannot read init receipt: {target}") from None
    if not isinstance(payload, Mapping):
        raise AdapterInitError(f"init receipt {target} is not a JSON object")
    unexpected = sorted(set(payload.keys()) - set(_RECEIPT_KEYS))
    if unexpected:
        raise AdapterInitError(f"init receipt {target} has unexpected keys: {unexpected}")
    missing = [key for key in _RECEIPT_KEYS if key not in payload]
    if missing:
        raise AdapterInitError(f"init receipt {target} is missing keys: {missing}")
    if payload["schema"] != RECEIPT_SCHEMA:
        raise AdapterInitError(
            f"init receipt {target} has schema {payload['schema']!r}, expected {RECEIPT_SCHEMA!r}"
        )
    return _normalize_receipt(
        payload["adapter_path"],
        payload["layout_manifest_sha256"],
        payload["rank_records"],
        payload["optimizer_masters"],
        payload["vllm_admission"],
    )
