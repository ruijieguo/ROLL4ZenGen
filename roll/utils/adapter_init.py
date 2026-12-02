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
import torch.distributed as dist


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
# Adapter state loading
# ---------------------------------------------------------------------------


# The per-adapter containers of a PEFT LoRA layer (``LoraLayer.adapter_layer_names``
# plus DoRA's magnitude vector). Only a segment with one of these names, followed
# by the adapter name, marks a LoRA key.
_LORA_CONTAINERS = frozenset(("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B", "lora_magnitude_vector"))


def _saved_adapter_key(model_key: str, adapter_name: str) -> Optional[str]:
    """The key ``get_peft_model_state_dict`` saves ``model_key`` under, or ``None``.

    Works on dot-separated segments, never on substrings: a LoRA key drops the
    adapter-name segment that follows one of ``_LORA_CONTAINERS``
    (``x.lora_A.<adapter>.weight`` -> ``x.lora_A.weight``, the same for
    ``weight0``/``weight1`` of grouped layers, ``_extra_state``, and the
    ``lora_embedding_*`` parameter dicts, where the adapter name is the last
    segment), and a ``modules_to_save`` key drops both ``modules_to_save`` and
    the adapter segment. Any other key is not part of the adapter.

    Known not to match what PEFT 0.12.0 saves, so ``load_adapter_state`` raises
    on them instead of loading: a module path with a segment equal to the
    adapter name besides the container's (PEFT's save side removes every
    ``.<adapter>``), DoRA (ROLL's Megatron LoRA layer refuses ``use_dora``),
    ``bias != "none"``, and embedding layers saved whole with
    ``save_embedding_layers``.
    """
    segments = model_key.split(".")
    for index in range(len(segments) - 1):
        if segments[index + 1] != adapter_name:
            continue
        if segments[index] in _LORA_CONTAINERS:
            return ".".join(segments[: index + 1] + segments[index + 2 :])
        if segments[index] == "modules_to_save":
            return ".".join(segments[:index] + segments[index + 2 :])
    return None


def load_adapter_state(
    peft_model: "torch.nn.Module", shard: Mapping[str, Any], adapter_name: str, limit: int = 5
) -> None:
    """Copy a saved adapter shard into ``peft_model`` under ``adapter_name``; every key loads or this raises.

    ``shard`` is in the shape ``get_peft_model_state_dict`` saves: keys are
    relative to ``peft_model.base_model.model`` and carry no adapter name. This
    replaces PEFT's ``set_peft_model_state_dict``, whose ``str.replace`` (PEFT
    0.12.0) also rewrites a ``weight`` inside a module name such as
    ``input_mix_weight_down`` and then drops that value in a non-strict load.

    Checked before any value is copied, each raising ``AdapterInitError`` that
    names the first ``limit`` keys:

    * the model has at least one key of ``adapter_name``;
    * the mapping from the model's keys (``_saved_adapter_key``) is one to one;
    * the shard provides exactly the adapter keys of the model, no more, no less;
    * every value whose model entry is a tensor is a tensor of the same shape
      (the rule of ``compare_adapter_states``). The dtype may differ:
      ``load_state_dict`` copies into the existing parameter, so a ``bfloat16``
      shard widens into a ``float32`` adapter.

    Keys outside the adapter (base weights) are not touched. Two conditions can
    only be seen after ``load_state_dict`` returns, when some values may
    already be copied: a mapped key the model reports as unexpected, and a
    mapped key it reports as missing (a load pre-hook that drops it). Given the
    checks above neither should occur; both raise.

    The model's keys come from ``state_dict(keep_vars=True)``, while the save
    side and the read-back in ``load_adapter_into_model`` use
    ``state_dict_for_save_checkpoint()``. No model in ROLL or mcore_adapter
    overrides the latter today, so the two key sets are the same; a model that
    starts overriding it needs this function changed with it.
    """
    model_keys = _check_adapter_shard(peft_model, shard, adapter_name, limit)
    target = peft_model.base_model.model
    mapped = {model_keys[key]: value for key, value in shard.items()}
    # The same final call PEFT makes. ``strict=False`` only because the base
    # weights are not in ``mapped``.
    result = target.load_state_dict(mapped, strict=False)
    not_loaded = sorted(set(result.missing_keys) & mapped.keys()) + sorted(result.unexpected_keys)
    if not_loaded:
        raise AdapterInitError(f"adapter keys were not loaded into the model: {not_loaded[:limit]}")


def _check_adapter_shard(
    peft_model: "torch.nn.Module", shard: Mapping[str, Any], adapter_name: str, limit: int
) -> Dict[str, str]:
    """The checks ``load_adapter_state`` runs before copying; returns saved key -> model key.

    Reads the model only, so a caller with several shards can check all of
    them before any is copied.
    """
    destinations = peft_model.base_model.model.state_dict(keep_vars=True)
    model_keys: Dict[str, str] = {}
    collisions = []
    for model_key in destinations:
        saved_key = _saved_adapter_key(model_key, adapter_name)
        if saved_key is None:
            continue
        if saved_key in model_keys:
            collisions.append(saved_key)
        model_keys[saved_key] = model_key
    if not model_keys:
        raise AdapterInitError(f"no adapter keys for '{adapter_name}' on the model")
    if collisions:
        raise AdapterInitError(
            f"adapter keys of the model are ambiguous once the adapter name is removed: {sorted(set(collisions))[:limit]}"
        )

    expected = {saved_key: destinations[model_key] for saved_key, model_key in model_keys.items()}
    missing, unexpected, shape_mismatched = compare_adapter_states(expected, shard)
    if missing or unexpected or shape_mismatched:
        raise AdapterInitError(
            f"adapter shard does not fit the model's adapter '{adapter_name}': missing={missing[:limit]}, "
            f"unexpected={unexpected[:limit]}, shape_or_type_mismatch={shape_mismatched[:limit]}"
        )
    return model_keys


def restore_adapter_states(
    peft_model: "torch.nn.Module", adapter_states: Mapping[str, Mapping[str, Any]], limit: int = 5
) -> None:
    """Load every adapter of ``peft_model`` from a training checkpoint (resume); all load or this raises.

    ``adapter_states`` maps each adapter name to what ``load_checkpoint`` reads
    from ``<checkpoint>/<adapter_name>``: ``{"model": shard}`` as
    ``save_checkpoint`` writes it, or the bare shard. Each shard goes through
    ``load_adapter_state`` instead of PEFT's ``set_peft_model_state_dict``,
    which ``VirtualModels.load_state_dict`` calls and which loses the values of
    targets with ``weight`` in their module name.

    Checked for every adapter before any value is copied, each raising
    ``AdapterInitError``: the adapter names in ``adapter_states`` are exactly
    those in ``peft_model.peft_config``, and every shard passes the pre-copy
    checks of ``load_adapter_state`` (key mapping, key set, types and shapes).
    The shards are then loaded one adapter at a time. A failure after that can
    only be a post-load condition of ``load_adapter_state``, and adapters
    loaded before it keep their new values.
    """
    shards = check_adapter_states(peft_model, adapter_states, limit)
    for adapter_name, shard in shards.items():
        load_adapter_state(peft_model, shard, adapter_name, limit)


def check_adapter_states(
    peft_model: "torch.nn.Module", adapter_states: Mapping[str, Mapping[str, Any]], limit: int = 5
) -> Dict[str, Mapping[str, Any]]:
    """The checks ``restore_adapter_states`` runs before copying; returns each adapter's shard.

    Reads the model only. ``load_checkpoint`` calls it while validating the
    checkpoint, before the optimizer and scheduler are loaded, so a shard that
    cannot be restored is rejected while every training state is unchanged.
    """
    expected_names = list(peft_model.peft_config)
    missing = sorted(set(expected_names) - set(adapter_states))
    unexpected = sorted(set(adapter_states) - set(expected_names))
    if missing or unexpected:
        raise AdapterInitError(
            f"adapter checkpoint names do not match the model's adapters: "
            f"missing={missing[:limit]}, unexpected={unexpected[:limit]}"
        )
    shards = {}
    for adapter_name in expected_names:
        state = adapter_states[adapter_name]
        shards[adapter_name] = state["model"] if "model" in state else state
        _check_adapter_shard(peft_model, shards[adapter_name], adapter_name, limit)
    return shards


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


# ---------------------------------------------------------------------------
# Layout manifest
# ---------------------------------------------------------------------------

_LAYOUT_TOP_KEYS = ("schema", "build", "base", "tokenizer", "parallel", "peft")
_LAYOUT_WEIGHTS_DIGEST_PATH = "base.weights_digest"


def _check_positive_int(field: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise AdapterInitError(f"{field} must be a positive int")
    return value


def _check_int_range(field: str, value: Any) -> List[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        raise AdapterInitError(f"{field} must be a [start, end] pair")
    start, end = value
    if not all(isinstance(item, int) and not isinstance(item, bool) for item in (start, end)):
        raise AdapterInitError(f"{field} must hold ints")
    if start > end:
        raise AdapterInitError(f"{field} has start {start} after end {end}")
    return [start, end]


def _check_str_map(field: str, value: Any) -> Dict[str, str]:
    if not isinstance(value, Mapping):
        raise AdapterInitError(f"{field} must be a mapping")
    normalized = {}
    for name, digest in value.items():
        if not isinstance(name, str) or not name:
            raise AdapterInitError(f"{field} has a non-string name")
        normalized[name] = _check_text(f"{field}[{name}]", digest)
    return dict(sorted(normalized.items()))


def _check_names(field: str, value: Any) -> List[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise AdapterInitError(f"{field} must be a sequence of module names")
    names = [_check_text(field, name) for name in value]
    if len(set(names)) != len(names):
        raise AdapterInitError(f"{field} repeats a module name")
    return sorted(names)


def build_adapter_layout(
    *,
    roll_commit: str,
    mcore_adapter_version: str,
    base_config_sha256: str,
    base_weights_digest: Optional[str],
    tokenizer_files: Mapping[str, str],
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    pipeline_layer_ranges: Sequence[Sequence[int]],
    context_parallel_size: int,
    expert_parallel_size: int,
    expert_tensor_parallel_size: int,
    experts_per_rank: int,
    rank_expert_ranges: Mapping[Any, Sequence[int]],
    lora_rank: int,
    lora_alpha: int,
    lora_dropout: float,
    target_modules: Sequence[str],
    hyperconnection_targets: Sequence[str],
) -> Dict[str, Any]:
    """Assemble the ``adapter_layout.json`` payload from resolved build values.

    Every input comes from the caller's resolved build: this function does not
    look anything up in Megatron, the filesystem, or git. ``base_config_sha256``
    is the hash of the base model's ``config.json``; ``base_weights_digest`` is
    the digest of the base weight shards and may be ``None`` when the caller was
    not given one (it is then recorded as ``null`` and skipped by
    :func:`compare_layouts`). ``tokenizer_files`` maps tokenizer file names to
    their sha256. ``pipeline_layer_ranges`` is one ``[first, last]`` inclusive
    layer pair per pipeline stage, in stage order. ``rank_expert_ranges`` maps a
    rank to its inclusive ``[first, last]`` expert range; keys are normalized to
    strings because JSON object keys are strings. ``target_modules`` is the
    effective target module list; its digest is stored next to the sorted list
    so a mismatch can name the module that differs.
    """
    pp = _check_positive_int("pipeline_parallel_size", pipeline_parallel_size)
    ranges = []
    if isinstance(pipeline_layer_ranges, (str, bytes)) or not isinstance(pipeline_layer_ranges, Sequence):
        raise AdapterInitError("pipeline_layer_ranges must be a sequence of [start, end] pairs")
    for index, pair in enumerate(pipeline_layer_ranges):
        ranges.append(_check_int_range(f"pipeline_layer_ranges[{index}]", pair))
    if len(ranges) != pp:
        raise AdapterInitError(
            f"pipeline_layer_ranges has {len(ranges)} stages, pipeline_parallel_size is {pp}"
        )
    expert_ranges: Dict[str, List[int]] = {}
    if not isinstance(rank_expert_ranges, Mapping):
        raise AdapterInitError("rank_expert_ranges must be a mapping")
    for rank, pair in rank_expert_ranges.items():
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0:
            raise AdapterInitError(f"rank_expert_ranges has a bad rank key {rank!r}")
        key = str(rank)
        if key in expert_ranges:
            raise AdapterInitError(f"rank_expert_ranges repeats rank {rank}")
        expert_ranges[key] = _check_int_range(f"rank_expert_ranges[{rank}]", pair)
    expert_ranges = dict(sorted(expert_ranges.items(), key=lambda item: int(item[0])))
    dropout = float(lora_dropout)
    if not 0.0 <= dropout < 1.0:
        raise AdapterInitError(f"lora_dropout must be in [0, 1), got {lora_dropout!r}")
    modules = _check_names("target_modules", target_modules)
    hyper = _check_names("hyperconnection_targets", hyperconnection_targets)
    experts = experts_per_rank
    if not isinstance(experts, int) or isinstance(experts, bool) or experts < 0:
        raise AdapterInitError("experts_per_rank must be a non-negative int")
    return {
        "schema": LAYOUT_SCHEMA,
        "build": {
            "roll_commit": _check_text("roll_commit", roll_commit),
            "mcore_adapter_version": _check_text("mcore_adapter_version", mcore_adapter_version),
        },
        "base": {
            "config_sha256": _check_text("base_config_sha256", base_config_sha256),
            "weights_digest": _optional_text("base_weights_digest", base_weights_digest),
        },
        "tokenizer": {"files": _check_str_map("tokenizer_files", tokenizer_files)},
        "parallel": {
            "tp": _check_positive_int("tensor_parallel_size", tensor_parallel_size),
            "pp": pp,
            "pipeline_layer_ranges": ranges,
            "cp": _check_positive_int("context_parallel_size", context_parallel_size),
            "ep": _check_positive_int("expert_parallel_size", expert_parallel_size),
            "expert_tp": _check_positive_int("expert_tensor_parallel_size", expert_tensor_parallel_size),
            "experts_per_rank": experts,
            "rank_expert_ranges": expert_ranges,
        },
        "peft": {
            "lora_rank": _check_positive_int("lora_rank", lora_rank),
            "lora_alpha": _check_positive_int("lora_alpha", lora_alpha),
            "dropout": dropout,
            "target_modules": modules,
            "target_modules_digest": _canonical_json_digest(modules),
            "hyperconnection_targets": hyper,
        },
    }


def layout_digest(layout: Mapping[str, Any]) -> str:
    """Canonical digest of a layout, recorded in the receipt.

    Key order and formatting do not matter; this is the value written to
    ``init_receipt.json`` as ``layout_manifest_sha256``.
    """
    return _canonical_json_digest(layout)


def write_layout(path: PathLike, layout: Mapping[str, Any]) -> str:
    """Write ``adapter_layout.json`` atomically and return :func:`layout_digest`."""
    payload = dict(layout)
    target = os.fspath(path)
    if isinstance(target, bytes):
        raise AdapterInitError("layout path must be a str path, not bytes")
    missing = [key for key in _LAYOUT_TOP_KEYS if key not in payload]
    if missing:
        raise AdapterInitError(f"layout is missing keys: {missing}")
    if payload["schema"] != LAYOUT_SCHEMA:
        raise AdapterInitError(f"layout has schema {payload['schema']!r}, expected {LAYOUT_SCHEMA!r}")
    directory = os.path.dirname(os.path.abspath(target))
    try:
        os.makedirs(directory, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".adapter_layout-", suffix=".tmp", dir=directory)
    except OSError as exc:
        raise AdapterInitError(f"cannot write layout {target}: {exc.strerror or type(exc).__name__}") from None
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except OSError as exc:
        raise AdapterInitError(f"cannot write layout {target}: {exc.strerror or type(exc).__name__}") from None
    finally:
        if os.path.exists(temporary):
            try:
                os.unlink(temporary)
            except OSError:
                pass
    return layout_digest(payload)


def read_layout(path: PathLike) -> Dict[str, Any]:
    """Read ``adapter_layout.json``; like :func:`read_init_receipt`, name only the path on IO errors."""
    target = os.fspath(path)
    try:
        with open(target, "r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except (OSError, ValueError):
        raise AdapterInitError(f"cannot read adapter layout: {target}") from None
    if not isinstance(payload, Mapping):
        raise AdapterInitError(f"adapter layout {target} is not a JSON object")
    missing = [key for key in _LAYOUT_TOP_KEYS if key not in payload]
    if missing:
        raise AdapterInitError(f"adapter layout {target} is missing keys: {missing}")
    if payload["schema"] != LAYOUT_SCHEMA:
        raise AdapterInitError(
            f"adapter layout {target} has schema {payload['schema']!r}, expected {LAYOUT_SCHEMA!r}"
        )
    return dict(payload)


def _join_path(prefix: str, key: Any) -> str:
    if isinstance(key, int) and not isinstance(key, bool):
        return f"{prefix}[{key}]"
    # JSON object keys are strings, so the rank-keyed expert map holds "0", "1".
    # Render those as indexes too, so a rank path reads like a list path.
    if isinstance(key, str) and key.isdigit() and prefix:
        return f"{prefix}[{key}]"
    return f"{prefix}.{key}" if prefix else str(key)


def _walk_layout(expected: Any, actual: Any, path: str, differences: List[str]) -> None:
    if (path == _LAYOUT_WEIGHTS_DIGEST_PATH or path.endswith("." + _LAYOUT_WEIGHTS_DIGEST_PATH)) and (
        expected is None or actual is None
    ):
        # The base weight digest is optional: a caller that was not given one
        # records null, and comparing null against a real digest is noise.
        return
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        for key in sorted(set(expected) | set(actual), key=str):
            child = _join_path(path, key)
            if key not in expected or key not in actual:
                differences.append(child)
            else:
                _walk_layout(expected[key], actual[key], child, differences)
        return
    if isinstance(expected, list) and isinstance(actual, list):
        for index in range(max(len(expected), len(actual))):
            child = _join_path(path, index)
            if index >= len(expected) or index >= len(actual):
                differences.append(child)
            else:
                _walk_layout(expected[index], actual[index], child, differences)
        return
    if type(expected) is not type(actual) and not (
        isinstance(expected, (int, float)) and isinstance(actual, (int, float))
        and not isinstance(expected, bool) and not isinstance(actual, bool)
    ):
        differences.append(path)
        return
    if expected != actual:
        differences.append(path)


def compare_layouts(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> List[str]:
    """Return the field paths where two layouts disagree.

    Paths use dots for object keys and brackets for list indexes, e.g.
    ``parallel.rank_expert_ranges[3]`` or ``peft.lora_rank``. A key present on
    one side only is reported at its own path. ``base.weights_digest`` is
    skipped whenever either side has ``null`` there, per the design ruling that
    the base digest is supplied by the caller and may be absent. The result is
    sorted so callers can print it deterministically; an empty list means the
    layouts match.

    That skip is for the save side only. The load side calls
    :func:`require_base_digest` after this function to reject a null digest.
    """
    differences: List[str] = []
    _walk_layout(dict(expected), dict(actual), "", differences)
    return sorted(differences)


def _layout_base_weights_digest(layout: Mapping[str, Any], side: str) -> str:
    if not isinstance(layout, Mapping):
        raise AdapterInitError(f"the layout from {side} must be a mapping")
    base = layout.get("base")
    digest = base.get("weights_digest") if isinstance(base, Mapping) else None
    if digest is None:
        raise AdapterInitError(
            f"{_LAYOUT_WEIGHTS_DIGEST_PATH} is required in init mode, but {side} does not record it"
        )
    if not isinstance(digest, str) or not digest:
        raise AdapterInitError(f"{_LAYOUT_WEIGHTS_DIGEST_PATH} from {side} must be a non-empty string")
    return digest


def require_base_digest(expected_layout: Mapping[str, Any], actual_layout: Mapping[str, Any]) -> None:
    """Require both layouts to record ``base.weights_digest`` and agree on it.

    :func:`compare_layouts` skips the base weight digest whenever either side
    is null. That is right when saving: a caller not given a digest records
    null. On the load path the same skip would let an adapter trained on
    unknown base weights initialize against any base that agrees on the other
    fields, so ``init`` mode calls this right after :func:`compare_layouts`.

    ``expected_layout`` is the layout read from the package; ``actual_layout``
    is the one built for this run. A null on either side, or two different
    digests, raises ``AdapterInitError`` naming ``base.weights_digest``.
    """
    expected = _layout_base_weights_digest(expected_layout, "the package")
    actual = _layout_base_weights_digest(actual_layout, "the base this run uses")
    if expected != actual:
        raise AdapterInitError(
            f"{_LAYOUT_WEIGHTS_DIGEST_PATH} differs from the base this run uses: "
            f"package has {expected}, this run has {actual}"
        )


# ---------------------------------------------------------------------------
# Collective agreement
# ---------------------------------------------------------------------------


def require_process_group() -> None:
    """Raise ``AdapterInitError`` unless a distributed process group is up."""
    if not (dist.is_available() and dist.is_initialized()):
        raise AdapterInitError("agree_on_errors called without a process group")


def _describe_error(error: Any) -> str:
    if isinstance(error, str):
        return error
    return f"{type(error).__name__}: {error}"


def agree_on_errors(
    local_error: Optional[Any],
    local_payload: Optional[Any] = None,
) -> Tuple[List[str], List[Any]]:
    """All-gather every rank's error and payload, and return both.

    ``local_error`` is ``None`` on a rank that succeeded, or an exception or
    message string on a rank that failed. ``local_payload`` is any picklable
    success value (digests, the local layout, a count). The return is
    ``(errors, payloads)``: ``errors`` holds one ``"rank <r>: <text>"`` line per
    failing rank, in rank order, and is empty only when every rank succeeded;
    ``payloads`` is the per-rank payload in rank order, so index ``r`` belongs to
    rank ``r`` and ``payloads`` has ``world_size`` entries whether or not any
    rank failed.

    Callers decide what to do with the result, which keeps the failure policy in
    one place per call site: adapter loading runs every rank, then raises
    ``AdapterInitError`` when ``errors`` is non-empty, so one bad rank stops all
    of them. The call itself never raises for a rank's failure; it only raises
    ``AdapterInitError`` when no process group is initialized, because silently
    returning the local value would let a single rank proceed alone.

    Both all-gathers run unconditionally on every rank, before anyone inspects
    the result, so a rank that failed with an exception still reaches the
    collective and no rank blocks at the next one.

    The exception to that liveness is a rank that dies before either
    all-gather: an OOM kill or an external kill means it never enters the
    collective, and the surviving ranks block there until the process group's
    timeout fires. The wait is bounded only by that timeout, so a run that hangs
    here for the full timeout has most likely lost a rank. The timeout value is
    set at launch, not here.
    """
    require_process_group()
    gathered_errors: List[Any] = [None] * dist.get_world_size()
    gathered_payloads: List[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered_errors, None if local_error is None else _describe_error(local_error))
    dist.all_gather_object(gathered_payloads, local_payload)
    errors = [f"rank {rank}: {error}" for rank, error in enumerate(gathered_errors) if error]
    return errors, gathered_payloads
