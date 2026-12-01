import inspect
import os
import subprocess
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, TaskType, get_peft_model, get_peft_model_state_dict
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizer,
    TrainingArguments,
)
from transformers.dynamic_module_utils import get_cached_module_file
from transformers.modeling_utils import is_fsdp_enabled

from roll.configs import ModelArguments
from roll.platforms import current_platform
from roll.utils.adapter_init import (
    AdapterInitError,
    _compute_file_sha256,
    _compute_state_digest,
    agree_on_errors,
    build_adapter_layout,
    compare_adapter_states,
    compare_layouts,
    layout_digest,
    load_adapter_state,
    read_layout,
    write_init_receipt,
)
from roll.utils.checkpoint_manager import download_model, file_lock_context
from roll.utils.logging import get_logger
from roll.utils.packages import is_transformers_version_greater_than


try:
    from mcore_adapter import TrainingArguments as mca_TrainingArguments
    from mcore_adapter.adapters import (
        apply_megatron_lora,
        find_all_embedding_modules,
        find_all_linear_modules,
        find_all_router_modules,
        set_linear_is_expert,
    )
    from mcore_adapter.models import AutoModel
except Exception:
    mca_TrainingArguments = None


try:
    from megatron.core import mpu
except Exception:
    mpu = None


logger = get_logger()

# Thread-local storage for FSDP2 initialization context
_fsdp2_init_context = threading.local()


def set_fsdp2_init_context(context):
    _fsdp2_init_context.context = context


def clear_fsdp2_init_context():
    if hasattr(_fsdp2_init_context, "context"):
        delattr(_fsdp2_init_context, "context")


def is_fsdp2_enabled():
    if hasattr(_fsdp2_init_context, "context"):
        return True
    return False


def is_fsdp_or_fsdp2_enabled():
    return is_fsdp_enabled() or is_fsdp2_enabled()


def prepare_automap_files(model_path: str):
    python_files = []
    for file_name in os.listdir(model_path):
        if file_name.endswith(".py") and os.path.isfile(os.path.join(model_path, file_name)):
            python_files.append(file_name)
    with file_lock_context(model_path):
        for file_name in python_files:
            try:
                get_cached_module_file(model_path, file_name)
            except Exception:
                # if it's a needed file, will raise an exception when calling from_pretrained
                pass


def default_tokenizer_provider(model_args: "ModelArguments", model_name_or_path: str = None):
    if model_name_or_path is None:
        model_name_or_path = model_args.model_name_or_path
    model_name_or_path = download_model(model_name_or_path)
    tokenizer_path = model_name_or_path
    if model_args.model_type == "diffusion_model":
        # diffusion model's huggingface file structure is different
        # tokenizer locates at {model_path}/tokenizer
        tokenizer_path = os.path.join(tokenizer_path, "tokenizer")
    prepare_automap_files(model_name_or_path)
    tokenizer_kwargs = dict(
        use_fast=True,
        split_special_tokens=False,
        trust_remote_code=True,
        padding_side="left",
    )
    return AutoTokenizer.from_pretrained(tokenizer_path, **tokenizer_kwargs)


def default_processor_provider(model_args: "ModelArguments", model_name_or_path: str = None):
    if model_args.model_type == "diffusion_model":
        return None
    if model_name_or_path is None:
        model_name_or_path = model_args.model_name_or_path
    model_name_or_path = download_model(model_args.model_name_or_path)
    prepare_automap_files(model_name_or_path)
    try:
        processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
    except Exception as e:
        logger.info(f"processor not found: {e}")
        processor = None
    if processor is not None:
        has_modality = any(
            getattr(processor, attr, None) is not None
            for attr in ("image_processor", "audio_processor", "video_processor", "media_processor")
        )
        if not has_modality:
            processor = None
    return processor


def load_valuehead_params(model_path):
    """
    modified from llamafactory
    """
    err_text = ""

    try:
        from safetensors import safe_open

        vhead_file = os.path.join(model_path, "value_head.safetensors")
        with safe_open(vhead_file, framework="pt", device="cpu") as f:
            return {key: f.get_tensor(key) for key in f.keys()}
    except Exception as err:
        err_text = str(err)

    try:
        vhead_file = os.path.join(model_path, "value_head.bin")
        return torch.load(vhead_file, map_location="cpu")
    except Exception as err:
        err_text = str(err)

    logger.info("Provided path ({}) does not contain value head weights: {}.".format(model_path, err_text))
    logger.info("Ignore the above message if you are not resuming the training of a value head model.")
    return None


def freeze_model(model, model_args: "ModelArguments"):
    if model_args.freeze_module_prefix is None:
        return

    prefixes = model_args.freeze_module_prefix
    logger.info(f"Freeze model with prefix: {prefixes}")
    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in prefixes):
            param.requires_grad_(False)


def freeze_model_contains(model, model_args: "ModelArguments"):
    """Freeze parameters whose name contains any of the specified substrings."""
    if model_args.freeze_module_contains is None:
        return

    patterns = model_args.freeze_module_contains
    frozen_count = 0
    total_count = 0
    for name, param in model.named_parameters():
        total_count += 1
        if any(pattern in name for pattern in patterns):
            param.requires_grad_(False)
            frozen_count += 1
    logger.info(f"Freeze model with contains patterns: {patterns}, frozen {frozen_count}/{total_count} parameters")


def freeze_except_mtp(model):
    """Freeze all parameters except MTP parameters (names starting with 'mtp.').

    Used by the 'mtp_only' MTP training mode: the main model stays frozen and
    only the MTP layers receive gradients. Returns (trainable_count, frozen_count);
    with virtual pipeline parallel, MTP params only live on the last model chunk,
    so callers should aggregate counts across chunks before validating.
    """
    trainable_count = 0
    frozen_count = 0
    for name, param in model.named_parameters():
        if name.startswith("mtp."):
            param.requires_grad_(True)
            trainable_count += 1
        else:
            param.requires_grad_(False)
            frozen_count += 1
    return trainable_count, frozen_count


# Inspired by: https://github.com/hiyouga/LLaMA-Factory/blob/main/src/llamafactory/model/adapter.py
def setup_lora_training(
    config, model, model_args: "ModelArguments", is_trainable: Optional[bool] = False, is_mca: Optional[bool] = False
):
    model.enable_input_require_grads()
    if is_trainable:

        def get_target_modules(model: "torch.nn.Module", model_args: "ModelArguments"):
            target_modules = model_args.lora_target
            if "all-linear" in model_args.lora_target:
                target_modules.remove("all-linear")
                target_modules += find_all_linear_modules(model)
            if "all-embedding" in model_args.lora_target:
                target_modules.remove("all-embedding")
                target_modules += find_all_embedding_modules(model)
            if "all-router" in model_args.lora_target:
                target_modules.remove("all-router")
                target_modules += find_all_router_modules(model)
            return target_modules

        target_modules = get_target_modules(model, model_args)
        lora_config = {
            "r": model_args.lora_rank,
            "target_modules": target_modules,
            "lora_alpha": model_args.lora_alpha,
            "lora_dropout": model_args.lora_dropout,
            "modules_to_save": model_args.additional_target,
        }
        if not is_mca:
            lora_config.update({"task_type": TaskType.CAUSAL_LM})
        model = get_peft_model(
            model, LoraConfig(**lora_config), autocast_adapter_dtype=model_args.autocast_adapter_dtype
        )
    return model


# ---------------------------------------------------------------------------
# Adapter initialization from an existing LoRA checkpoint (the ``init`` mode)
#
# ``setup_lora_training`` only ever builds a randomly initialized adapter. The
# ``init`` start mode (P3) instead copies the LoRA tensors of a previous run
# into that fresh adapter, then lets Megatron build the optimizer from the
# loaded parameters. Everything in this section is process-local: the receipts
# and layout manifests themselves live in ``roll.utils.adapter_init``.
# ---------------------------------------------------------------------------

_TOKENIZER_FILE_NAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
)

_HYPERCONNECTION_TARGETS = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")

# Name of the attribute set on the model object after a successful load. The
# strategy (megatron_strategy) reads it once the optimizer exists to check the
# fp32 master copies and to complete the receipt with ``optimizer_masters``.
ADAPTER_INIT_STATE_ATTR = "_adapter_init_state"


def _load_checkpoint_state(checkpoint_dir: str) -> Mapping[str, Any]:
    """Read this rank's shard of an adapter checkpoint.

    Factored out so the load orchestration can be exercised on CPU, where
    megatron's checkpoint reader is not installed.
    """
    from mcore_adapter.checkpointing import load_state_dict_from_checkpoint

    return load_state_dict_from_checkpoint(checkpoint_dir)


_ROLL_COMMIT_SOURCES = "the ROLL_COMMIT environment variable or git rev-parse HEAD in the ROLL checkout"
_MCORE_ADAPTER_VERSION_SOURCES = (
    "the mcore-adapter/mcore_adapter distribution metadata or mcore_adapter/pyproject.toml"
)


def _resolve_roll_commit(strict: bool = False) -> str:
    """Identify the ROLL checkout this process runs from.

    ``ROLL_COMMIT`` wins when the deployment tells us; otherwise ask git. Both
    the save side (strategy) and this load side call this same function, so the
    two layouts agree even when the value falls back to ``"unknown"``. That
    fallback is fine when saving: an old checkpoint without the field is
    refused as an init source for other reasons. It is not fine when checking
    an init load, where ``"unknown"`` on both sides would make
    ``build.roll_commit`` agree trivially; there ``strict=True`` turns the
    fallback into an error naming the sources that have to supply it.
    """
    value = os.environ.get("ROLL_COMMIT")
    if value and value.strip():
        return value.strip()
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        completed = subprocess.run(
            ["git", "-C", repo_root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return _unresolved_build_identity(_ROLL_COMMIT_SOURCES, strict)
    if completed.returncode == 0 and completed.stdout.strip():
        return completed.stdout.strip()
    return _unresolved_build_identity(_ROLL_COMMIT_SOURCES, strict)


def _resolve_mcore_adapter_version(strict: bool = False) -> str:
    """Version string of the mcore_adapter build in use, or ``"unknown"``.

    Same split as :func:`_resolve_roll_commit`: the save side records
    ``"unknown"`` when nothing resolves, the init load side (``strict=True``)
    refuses, because an identity both sides cannot resolve compares equal.
    """
    from importlib import metadata

    for distribution in ("mcore-adapter", "mcore_adapter"):
        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            continue
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    pyproject = os.path.join(repo_root, "mcore_adapter", "pyproject.toml")
    try:
        with open(pyproject, "r", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("version"):
                    return line.split("=", 1)[1].strip().strip('"').strip("'")
    except OSError:
        pass
    return _unresolved_build_identity(_MCORE_ADAPTER_VERSION_SOURCES, strict)


def _unresolved_build_identity(sources: str, strict: bool) -> str:
    """Value for a build identity that could not be resolved.

    ``"unknown"`` when saving; an error when the value is needed to check an
    init load, so an unresolvable identity cannot pass the layout comparison by
    agreeing on ``"unknown"`` on both sides. ``sources`` names where the value
    comes from, never a value, so the message is the same on every run.
    """
    if not strict:
        return "unknown"
    raise AdapterInitError(
        f"cannot describe this build's adapter layout: no build identity resolved from {sources}; "
        f"provide it before initializing from an adapter"
    )


def _hash_present_files(directory: str, names: Sequence[str]) -> Dict[str, str]:
    """Map each named file that exists under ``directory`` to its sha256."""
    digests = {}
    for name in names:
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            digests[name] = _compute_file_sha256(path)
    return digests


def _even_layer_ranges(num_layers: int, pipeline_parallel_size: int) -> List[List[int]]:
    """Split ``num_layers`` transformer layers into one inclusive range per stage.

    Megatron requires an even split when no explicit pipeline layout is given,
    and every stage sees its own index range. Ranges are over the global layer
    index, so every rank computes the same list.
    """
    if pipeline_parallel_size < 1:
        raise AdapterInitError(f"pipeline_parallel_size must be positive, got {pipeline_parallel_size}")
    if num_layers % pipeline_parallel_size != 0:
        raise AdapterInitError(
            f"num_layers {num_layers} is not divisible by pipeline_parallel_size {pipeline_parallel_size}"
        )
    per_stage = num_layers // pipeline_parallel_size
    return [[stage * per_stage, (stage + 1) * per_stage - 1] for stage in range(pipeline_parallel_size)]


def _pipeline_layer_ranges(config, pipeline_parallel_size: int) -> List[List[int]]:
    """Inclusive transformer-layer range for each pipeline stage.

    An explicit ``pipeline_model_parallel_layout`` assigns decoder layers to
    stages itself, so the ranges are read back from it; without one, Megatron
    requires an even split.
    """
    layout = getattr(config, "pipeline_model_parallel_layout", None)
    if layout is None:
        return _even_layer_ranges(config.num_layers, pipeline_parallel_size)

    # ``PipelineParallelLayerLayout`` keeps one list of LayerType per stage and
    # vpp rank; only the decoder layers carry a layer index, and stages are in
    # pipeline order, so a running count gives each stage its global range.
    rows = getattr(layout, "layout", None) or []
    if len(rows) != pipeline_parallel_size:
        raise AdapterInitError(
            f"pipeline layout has {len(rows)} stages, pipeline_parallel_size is {pipeline_parallel_size}"
        )
    from megatron.core.transformer.enums import LayerType

    ranges = []
    next_layer = 0
    for stage_rows in rows:
        count = sum(
            1
            for row in stage_rows
            for layer_type in row
            if layer_type == LayerType.decoder
        )
        if count == 0:
            raise AdapterInitError(f"pipeline stage holds no decoder layers: {stage_rows}")
        ranges.append([next_layer, next_layer + count - 1])
        next_layer += count
    return ranges


def _expert_rank_ranges(expert_parallel_size: int, experts_per_rank: int) -> Dict[Any, List[int]]:
    """Inclusive expert index range held by every expert-parallel rank."""
    if experts_per_rank <= 0 or expert_parallel_size <= 0:
        return {}
    return {
        rank: [rank * experts_per_rank, (rank + 1) * experts_per_rank - 1]
        for rank in range(expert_parallel_size)
    }


def _effective_target_modules(model: "torch.nn.Module") -> List[str]:
    """Names of the modules that actually carry a LoRA adapter.

    ``model_args.lora_target`` may be a regex (the Qwen4 configs pass one), so
    the effective list has to come from the built model rather than the
    argument. Numeric path components are dropped and only the trailing two
    segments are kept, which makes the list identical on every rank regardless
    of pipeline stage placement.
    """
    names = set()
    for name, module in model.named_modules():
        adapters = getattr(module, "lora_A", None)
        if not adapters:
            continue
        parts = [part for part in name.split(".") if part and not part.isdigit()]
        names.add(".".join(parts[-2:]) if len(parts) >= 2 else name)
    return sorted(names)


def actual_adapter_layout(
    config,
    model: "torch.nn.Module",
    model_args: "ModelArguments",
    strict_build_identity: bool = False,
) -> Dict[str, Any]:
    """Describe this process's resolved build as an ``adapter_layout.json`` payload.

    Every value comes from what the build actually resolved to: the parallel
    sizes from the initialized Megatron process group, the target modules from
    the adapters present on ``model``, the LoRA hyperparameters and the base
    weight digest from ``model_args``, and the identities from the files on
    disk. ``base_weights_digest`` is never computed here, because hashing the
    full base takes minutes on every rank.

    ``strict_build_identity`` separates the two callers. The strategy saves
    with it off, so an unresolvable ROLL commit or mcore_adapter version is
    recorded as ``"unknown"``. The init load passes it on, so the same
    unresolvable values raise instead of comparing equal on both sides.

    Targets are read from ``models[0]``: the P3 templates
    (``sft_lora.yaml``, ``rlvr_lora.yaml``) are PP1, so that entry is the
    whole model; a PP>1 build would need every pipeline chunk aggregated.

    The strategy side (checkpoint save) calls this same function so that the
    manifest it writes and the manifest a later run compares against are
    produced by one implementation.
    """
    if mpu is None:
        raise AdapterInitError("megatron parallel_state is unavailable; cannot describe the adapter layout")

    base_model_dir = model_args.model_name_or_path
    if not base_model_dir or not os.path.isdir(base_model_dir):
        raise AdapterInitError(f"base model directory for the layout is unavailable: {base_model_dir!r}")
    hf_config = os.path.join(base_model_dir, "config.json")
    if not os.path.isfile(hf_config):
        raise AdapterInitError(f"base model config.json is missing: {hf_config}")

    tensor_parallel_size = mpu.get_tensor_model_parallel_world_size()
    pipeline_parallel_size = mpu.get_pipeline_model_parallel_world_size()
    context_parallel_size = mpu.get_context_parallel_world_size()
    expert_parallel_size = mpu.get_expert_model_parallel_world_size()
    expert_tensor_parallel_size = mpu.get_expert_tensor_parallel_world_size()

    num_experts = getattr(config, "num_moe_experts", None) or 0
    experts_per_rank = num_experts // expert_parallel_size if expert_parallel_size else 0

    peft_model = model
    models = getattr(model, "models", None)
    if isinstance(models, list) and models:
        peft_model = models[0]

    target_modules = _effective_target_modules(peft_model)
    hyperconnection_targets = [name for name in target_modules if name.rsplit(".", 1)[-1] in _HYPERCONNECTION_TARGETS]

    return build_adapter_layout(
        roll_commit=_resolve_roll_commit(strict=strict_build_identity),
        mcore_adapter_version=_resolve_mcore_adapter_version(strict=strict_build_identity),
        base_config_sha256=_compute_file_sha256(hf_config),
        base_weights_digest=model_args.base_weights_digest,
        tokenizer_files=_hash_present_files(base_model_dir, _TOKENIZER_FILE_NAMES),
        tensor_parallel_size=tensor_parallel_size,
        pipeline_parallel_size=pipeline_parallel_size,
        pipeline_layer_ranges=_pipeline_layer_ranges(config, pipeline_parallel_size),
        context_parallel_size=context_parallel_size,
        expert_parallel_size=expert_parallel_size,
        expert_tensor_parallel_size=expert_tensor_parallel_size,
        experts_per_rank=experts_per_rank,
        rank_expert_ranges=_expert_rank_ranges(expert_parallel_size, experts_per_rank),
        lora_rank=model_args.lora_rank,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=target_modules,
        hyperconnection_targets=hyperconnection_targets,
    )


def resolve_adapter_init_paths(adapter_path: str) -> Tuple[str, str, str]:
    """Locate the manifest, the shard directory, and the package of an init adapter.

    Accepted shapes, most specific first:

    * ``adapter_path`` is an init package: ``<path>/default`` holds the shards
      and ``<path>/adapter_layout.json`` the manifest;
    * ``adapter_path`` is a bare adapter directory with the manifest beside it;
    * ``adapter_path`` itself is the shard directory named ``default`` inside a
      package, i.e. the ``--init-adapter <package>/default`` spelling.

    Returns ``(layout_path, shard_dir, package_dir)``, where ``package_dir`` is
    what the receipt records as ``adapter_path``. A checkpoint with no manifest
    is an old checkpoint written before manifests existed, and it cannot be an
    initialization source: raise naming the path instead of guessing.
    """
    path = os.path.abspath(os.fspath(adapter_path))
    default_dir = os.path.join(path, "default")
    package_layout = os.path.join(path, "adapter_layout.json")
    if os.path.isdir(default_dir) and os.path.isfile(package_layout):
        return package_layout, default_dir, path
    if os.path.isfile(package_layout):
        return package_layout, path, path
    parent = os.path.dirname(path)
    parent_layout = os.path.join(parent, "adapter_layout.json")
    if os.path.basename(path) == "default" and os.path.isfile(parent_layout):
        return parent_layout, path, parent
    raise AdapterInitError(
        f"adapter layout manifest is missing for {path}; checkpoints written before layout manifests "
        f"existed cannot initialize training"
    )


def _single_adapter_name(peft_model: "torch.nn.Module") -> str:
    """The one adapter name a freshly built model carries."""
    names = list(getattr(peft_model, "peft_config", {}) or {})
    if len(names) != 1:
        raise AdapterInitError(f"expected exactly one adapter on the model, found {names}")
    return names[0]


def describe_adapter_init_failures(errors: Sequence[str], limit: int = 3) -> str:
    """One message for the ranks that failed, naming at most ``limit`` of them.

    ``errors`` is the sorted ``"rank <r>: <text>"`` list from
    ``agree_on_errors``. Every rank that failed is counted; only the first few
    are quoted, so a cluster-wide failure stays readable.
    """
    count = len(errors)
    quoted = "; ".join(errors[:limit])
    if count > limit:
        return f"adapter initialization failed on {count} ranks: {quoted}; ..."
    return f"adapter initialization failed: {quoted}"


def _adapter_state(peft_model: "torch.nn.Module", adapter_name: str) -> Dict[str, torch.Tensor]:
    return get_peft_model_state_dict(peft_model, peft_model.state_dict_for_save_checkpoint(), adapter_name)


def _verify_loaded_state(
    expected: Mapping[str, torch.Tensor], loaded: Mapping[str, torch.Tensor], limit: int = 5
) -> None:
    """Raise unless every expected key reads back with the same value.

    The loaded state lives on the model's device while the expectation comes
    from the checkpoint on CPU, so each pair is compared on CPU one tensor at a
    time. Floating-point pairs are compared after widening to ``float32``:
    ``autocast_adapter_dtype`` may hold the adapter in a wider dtype than the
    checkpoint, which is a lossless widening, while an actual value change still
    differs.
    """
    mismatched = []
    for key in sorted(expected):
        value = loaded.get(key)
        if not isinstance(value, torch.Tensor):
            mismatched.append(key)
        else:
            reference = expected[key].detach().to("cpu")
            value = value.detach().to("cpu")
            if reference.is_floating_point() and value.is_floating_point():
                same = torch.equal(reference.float(), value.float())
            else:
                same = torch.equal(reference, value)
            if not same:
                mismatched.append(key)
        if len(mismatched) >= limit:
            break
    if mismatched:
        raise AdapterInitError(f"adapter values did not survive loading: {mismatched}")


def load_adapter_into_model(model, model_args: "ModelArguments", config) -> Dict[str, Any]:
    """Load the adapter named by ``model_args.adapter_name_or_path`` into ``model``.

    ``model`` is the ``VirtualModels`` wrapper returned by the Megatron branch of
    the actor provider, whose single entry is the freshly built ``PeftModel``.
    Runs on every rank: each rank validates its own shard against the package
    manifest and the expected adapter keys, loads it, and reads it back. The
    per-rank outcome then goes through ``agree_on_errors`` so one bad rank fails
    all of them instead of letting the others enter DDP alone.

    Returns the state recorded on the model as ``_adapter_init_state``.
    """
    import torch.distributed as dist

    adapter_path = model_args.adapter_name_or_path
    rank_record = None
    local_error = None
    package_path = None
    manifest_digest = None
    try:
        layout_path, shard_dir, package_path = resolve_adapter_init_paths(adapter_path)
        expected_layout = read_layout(layout_path)
        manifest_digest = layout_digest(expected_layout)
        actual_layout = actual_adapter_layout(config, model, model_args, strict_build_identity=True)
        differences = compare_layouts(expected_layout, actual_layout)
        if differences:
            raise AdapterInitError(
                f"adapter layout of {adapter_path} does not match this build: {', '.join(differences[:8])}"
            )

        checkpoint_state = _load_checkpoint_state(shard_dir)
        if not isinstance(checkpoint_state, Mapping) or "model" not in checkpoint_state:
            raise AdapterInitError(f"adapter checkpoint {shard_dir} has no 'model' entry")
        shard = checkpoint_state["model"]

        peft_model = model.models[0] if getattr(model, "models", None) else model
        adapter_name = _single_adapter_name(peft_model)
        expected_state = _adapter_state(peft_model, adapter_name)
        missing, unexpected, shape_mismatched = compare_adapter_states(expected_state, shard)
        if missing or unexpected or shape_mismatched:
            raise AdapterInitError(
                f"adapter checkpoint {shard_dir} does not fit this build: missing={missing[:5]}, "
                f"unexpected={unexpected[:5]}, shape_mismatch={shape_mismatched[:5]}"
            )

        load_adapter_state(peft_model, shard, adapter_name)

        # Read back through the same extractor the save side uses, and require
        # every key to hold exactly what the shard provided.
        loaded_state = _adapter_state(peft_model, adapter_name)
        _verify_loaded_state(shard, loaded_state)

        rank_record = {
            "rank": dist.get_rank(),
            "keys_loaded": len(shard),
            "state_digest": _compute_state_digest(shard),
        }
    except Exception as exc:  # noqa: BLE001 - every failure is reported through the collective
        local_error = exc

    errors, payloads = agree_on_errors(local_error, rank_record)
    if errors:
        raise AdapterInitError(describe_adapter_init_failures(errors))

    receipt_path = model_args.init_receipt_path
    if receipt_path and dist.get_rank() == 0:
        # R3 completes this receipt after the optimizer exists (fp32 master
        # copies) and R5 records the vLLM admission on the first generation.
        write_init_receipt(
            receipt_path,
            adapter_path=package_path,
            layout_manifest_sha256=manifest_digest,
            rank_records=payloads,
            optimizer_masters=None,
            vllm_admission=None,
        )

    state = {
        "adapter_path": package_path,
        "receipt_path": receipt_path,
        "layout_manifest_sha256": manifest_digest,
        "rank_records": payloads,
    }
    setattr(model, ADAPTER_INIT_STATE_ATTR, state)
    logger.info(f"loaded adapter {adapter_path} from an existing checkpoint ({len(payloads)} ranks agreed)")
    return state


def load_model(
    model_args: "ModelArguments",
    is_trainable: Optional[bool] = False,
    add_valuehead: Optional[bool] = False,
):
    r"""
    modified from llamafactory
    """
    model_name_or_path = download_model(model_args.model_name_or_path)
    prepare_automap_files(model_args.model_name_or_path)
    init_kwargs = {
        "trust_remote_code": True,
        **model_args.model_config_kwargs,
    }
    config = AutoConfig.from_pretrained(model_name_or_path, **init_kwargs)
    if model_args.attn_implementation is not None and model_args.attn_implementation != "auto":
        setattr(config, "_attn_implementation", model_args.attn_implementation)

    # ---------------------------------------------------------------------
    # PumpkinComment:
    # Ref: https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py
    # Many VLMs have a separate vision attention stack. When Ulysses/CP is enabled, we patch
    # HF flash-attention paths for text attention. However, vision attention often:
    # - does not carry the same kwargs (e.g. missing position_ids), or
    # - calls into different flash-attn wrappers,
    # which can cause mismatched collectives / deadlocks across ranks.
    ulysses_size = int(model_args.ulysses_size or 1)
    if getattr(config, "vision_config", None) is not None:
        vc = config.vision_config
        setattr(vc, "_attn_implementation", "sdpa")
        setattr(vc, "attn_implementation", "sdpa")

    if not is_trainable:
        setattr(config, "use_cache", True)
    else:
        setattr(config, "use_cache", False)
    if model_args.moe_aux_loss_coef is not None:
        setattr(config, "router_aux_loss_coef", model_args.moe_aux_loss_coef)
        setattr(config, "output_router_logits", is_trainable)
    init_kwargs["low_cpu_mem_usage"] = not is_fsdp2_enabled()

    if not is_fsdp_or_fsdp2_enabled():
        if init_kwargs["low_cpu_mem_usage"]:  # device map requires low_cpu_mem_usage=True
            if "device_map" not in init_kwargs and model_args.device_map:
                init_kwargs["device_map"] = model_args.device_map

    init_kwargs["config"] = config
    init_kwargs["pretrained_model_name_or_path"] = model_name_or_path
    from transformers import AutoModelForImageTextToText

    it2t_model_cls = AutoModelForImageTextToText
    if type(config) in it2t_model_cls._model_mapping.keys():  # assume built-in models
        model_class = it2t_model_cls  # image and video
    else:
        model_class = AutoModelForCausalLM  # text

    fsdp2_init_context = getattr(_fsdp2_init_context, "context", None)

    if fsdp2_init_context is not None:
        with fsdp2_init_context():
            model = model_class.from_pretrained(**init_kwargs)
    else:
        model = model_class.from_pretrained(**init_kwargs)

    if not model_args.disable_gradient_checkpointing:
        # PumpkinComment:
        # - use_reentrant=False is generally preferred, but some MoE models can produce
        #   a different set of autograd-saved tensors between forward and recomputation,
        #   which triggers torch.utils.checkpoint.CheckpointError.
        if model_args.gradient_checkpointing_use_reentrant is None:
            use_reentrant = True if _is_moe_config(config) else False
        else:
            use_reentrant = bool(model_args.gradient_checkpointing_use_reentrant)

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})

    if model_args.lora_target is None:
        freeze_model(model, model_args)
        freeze_model_contains(model, model_args)
    else:
        model = setup_lora_training(config, model, model_args, is_trainable)

    if add_valuehead:
        from trl import AutoModelForCausalLMWithValueHead

        model = AutoModelForCausalLMWithValueHead.from_pretrained(model, **model_args.model_config_kwargs)

        vhead_params = load_valuehead_params(model_name_or_path)
        if vhead_params is not None:
            model.load_state_dict(vhead_params, strict=False)
            logger.info("Loaded valuehead from checkpoint: {}".format(model_name_or_path))

    if not is_trainable:
        model.requires_grad_(False)

        model.eval()
    else:
        model.train()

    # Debug case, we may not use the default_actor model provider
    patch_model(model, config, use_mcore=False)

    if ulysses_size > 1 and getattr(config, "vision_config", None) is not None:
        model_type = getattr(config, "model_type", None) or ""
        if model_type in ("qwen2_5_vl", "qwen3_vl"):
            from roll.utils.context_parallel.vlm_cp_patch import patch_vlm_decoder_for_cp

            decoder = find_vlm_text_decoder(model)
            if decoder is None:
                logger.warning(f"CP(VLM) enabled but failed to locate text decoder for model_type={model_type}")
            else:
                patch_vlm_decoder_for_cp(decoder, name=f"{model_type}.text_decoder")
        else:
            logger.warning(f"CP(VLM) enabled but model_type={model_type} not fully tested")

    if is_fsdp2_enabled() and getattr(config, "vision_config", None) is not None:
        # PumpkinComment:
        # Otherwise we will have precision issue
        vision_tower_blocks = get_vl_model_vision_tower_blocks(model)
        if vision_tower_blocks is not None:
            for block in vision_tower_blocks:
                block._fsdp2_cast_forward_inputs = False

    return model


def patch_model(model, config, use_mcore):
    import types

    model_type = config.model_type

    # Avoid double-patching when multiple providers call patch_model()
    if getattr(model, "_roll_forward_patched", False):
        return

    forward_patch = None
    # patch to force vit forward with mock image to avoid hang
    if not use_mcore:
        if model_type in ("qwen2_vl", "qwen2_5_vl", "qwen3_vl"):
            if is_peft_model := (getattr(model, "peft_config", None) is not None):
                ori_forward = type(model.get_base_model()).forward
            else:
                ori_forward = type(model).forward

            def _handle_missing_visual(self, inputs_embeds: "torch.FloatTensor"):
                if getattr(self.config, "model_type", None) == "qwen3_vl":
                    # Qwen3-VL vision forward returns (image_embeds, deepstack_embeds_list)
                    patch_dim = (
                        self.config.vision_config.in_channels
                        * self.config.vision_config.temporal_patch_size
                        * self.config.vision_config.patch_size
                        * self.config.vision_config.patch_size
                    )
                    mock_pixel_values = torch.zeros(
                        16,
                        patch_dim,
                        device=inputs_embeds.device,
                        dtype=inputs_embeds.dtype,
                    )
                    mock_grid_thw = torch.LongTensor([[1, 4, 4]]).to(inputs_embeds.device)
                    vision_out = self.visual(mock_pixel_values, grid_thw=mock_grid_thw)
                    image_embeddings = vision_out[0] if isinstance(vision_out, tuple) else vision_out
                    deepstack_list = vision_out[1] if isinstance(vision_out, tuple) and len(vision_out) > 1 else []
                    inputs_embeds = inputs_embeds + image_embeddings.mean() * 0
                    for emb in deepstack_list or []:
                        inputs_embeds = inputs_embeds + emb.mean() * 0
                    return inputs_embeds

                mock_pixel_values = torch.zeros(
                    4,
                    self.config.vision_config.in_channels
                    * self.config.vision_config.temporal_patch_size
                    * self.config.vision_config.patch_size
                    * self.config.vision_config.patch_size,
                    device=inputs_embeds.device,
                    dtype=inputs_embeds.dtype,
                )
                mock_grid_thw = torch.LongTensor([[1, 2, 2]]).to(inputs_embeds.device)
                image_embeddings = self.visual(mock_pixel_values, grid_thw=mock_grid_thw)
                inputs_embeds = inputs_embeds + image_embeddings.mean() * 0
                return inputs_embeds

            def forward_patch(
                self,
                input_ids: torch.LongTensor = None,
                attention_mask: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.LongTensor] = None,
                past_key_values: Optional[List[torch.FloatTensor]] = None,
                inputs_embeds: Optional[torch.FloatTensor] = None,
                labels: Optional[torch.LongTensor] = None,
                use_cache: Optional[bool] = None,
                output_attentions: Optional[bool] = None,
                output_hidden_states: Optional[bool] = None,
                return_dict: Optional[bool] = None,
                pixel_values: Optional[torch.Tensor] = None,
                pixel_values_videos: Optional[torch.FloatTensor] = None,
                image_grid_thw: Optional[torch.LongTensor] = None,
                video_grid_thw: Optional[torch.LongTensor] = None,
                rope_deltas: Optional[torch.LongTensor] = None,
                cache_position: Optional[torch.LongTensor] = None,
                **kwargs,
            ):
                assert inputs_embeds is None
                if kwargs.pop("force_vit_image", False) and pixel_values is None:
                    # force vit forward with mock image to avoid hang
                    inputs_embeds = self.get_input_embeddings()(input_ids)
                    inputs_embeds = _handle_missing_visual(self, inputs_embeds)
                if kwargs.pop("force_vit_video", False) and pixel_values_videos is None:
                    if inputs_embeds is None:
                        inputs_embeds = self.get_input_embeddings()(input_ids)
                    # force vit forward with mock image to avoid hang
                    inputs_embeds = _handle_missing_visual(self, inputs_embeds)
                return ori_forward(
                    self,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    labels=labels,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos,
                    image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw,
                    rope_deltas=rope_deltas,
                    cache_position=cache_position,
                    **kwargs,
                )

        if forward_patch is not None:
            if is_peft_model:
                model.get_base_model().forward = types.MethodType(forward_patch, model.get_base_model())
            else:
                model.forward = types.MethodType(forward_patch, model)
            setattr(model, "_roll_forward_patched", True)


def setup_diffusion_lora_training(model, model_args: "ModelArguments", is_trainable: bool):
    """Inject LoRA adapters into the diffusion model (in-place, without wrapping as PeftModel).

    Uses the official diffusers add_adapter → inject_adapter_in_model path;
    task_type is not set, keeping the model's forward signature unchanged.

    Adapters named in ``model_args.extra_frozen_lora_adapters`` are additionally
    injected with the same LoRA hyperparameters but kept frozen
    (requires_grad=False), e.g. an EMA shadow adapter.
    """
    if not is_trainable or model_args.lora_target is None:
        return model

    lora_config = LoraConfig(
        r=model_args.lora_rank,
        lora_alpha=model_args.lora_alpha,
        lora_dropout=model_args.lora_dropout,
        target_modules=model_args.lora_target,
    )

    model.add_adapter(lora_config, adapter_name="default")

    extra_frozen_adapters = model_args.extra_frozen_lora_adapters or []
    for adapter_name in extra_frozen_adapters:
        model.add_adapter(lora_config, adapter_name=adapter_name)
        for name, param in model.named_parameters():
            if adapter_name in name:
                param.requires_grad_(False)

    logger.info(
        "Diffusion LoRA injected: adapters=%s rank=%s alpha=%s target=%s",
        ["default"] + list(extra_frozen_adapters),
        model_args.lora_rank,
        model_args.lora_alpha,
        model_args.lora_target,
    )
    return model


def default_diffusion_model_provider(
    tokenizer: Optional["PreTrainedTokenizer"],
    model_args: "ModelArguments",
    training_args: Optional["TrainingArguments"] = None,
    is_trainable: Optional[bool] = False,
    diffusion_model_variant: str = "qwen_image",
) -> nn.Module:
    """Load a provider-built diffusion model for diffusion-specific strategies."""
    model_name_or_path = download_model(model_args.model_name_or_path)
    transformer_path = os.path.join(model_name_or_path, "transformer")
    if not os.path.isdir(transformer_path):
        raise FileNotFoundError(f"Diffusion model transformer directory not found: {transformer_path}")

    import diffusers

    from roll.pipeline.diffusion.models.registry import get_diffusion_model_adapter

    adapter_cls = get_diffusion_model_adapter(diffusion_model_variant)
    transformer_cls = getattr(diffusers, adapter_cls.transformer_cls_name)
    fsdp2_init_context = getattr(_fsdp2_init_context, "context", None)
    init_kwargs = dict(
        pretrained_model_name_or_path=model_name_or_path,
        subfolder="transformer",
        torch_dtype=model_args.compute_dtype,
        low_cpu_mem_usage=not is_fsdp2_enabled(),
        local_files_only=os.path.exists(model_name_or_path),
    )
    if fsdp2_init_context is not None:
        with fsdp2_init_context():
            model = transformer_cls.from_pretrained(**init_kwargs)
    else:
        model = transformer_cls.from_pretrained(**init_kwargs)
    if model_args.attn_implementation not in (None, "auto"):
        setattr(model.config, "_attn_implementation", model_args.attn_implementation)
    model.parallelize_weights_path = os.path.join(model_name_or_path, "transformer")

    if not model_args.disable_gradient_checkpointing:
        use_reentrant = (
            False
            if model_args.gradient_checkpointing_use_reentrant is None
            else bool(model_args.gradient_checkpointing_use_reentrant)
        )
        gradient_checkpointing_enable = model.enable_gradient_checkpointing
        if "gradient_checkpointing_kwargs" in inspect.signature(gradient_checkpointing_enable).parameters:
            gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
        else:
            gradient_checkpointing_enable()

    if is_trainable:
        model.train()
    else:
        model.eval()
        model.requires_grad_(False)

    model = setup_diffusion_lora_training(model, model_args, is_trainable)
    return model


def _require_lora_targets_for_adapter_init(model_args: "ModelArguments", is_trainable) -> None:
    """Refuse an adapter-initialized start that has no LoRA branch to load into.

    The Megatron actor provider loads an existing adapter only inside its LoRA
    branch. A config that names an adapter but leaves ``lora_target`` unset
    would take the ``freeze_model`` path instead and train the base model from
    scratch, so this is a contradiction that must fail loudly.
    """
    if model_args.adapter_name_or_path is None or not is_trainable:
        return
    if model_args.lora_target is not None:
        return
    raise AdapterInitError(
        "initializing from an existing adapter needs LoRA targets: model_args.adapter_name_or_path is set "
        "but model_args.lora_target is not; set lora_target in the config (configuration.lora_target), "
        "or drop adapter_name_or_path"
    )


def default_actor_model_provider(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    training_args: "TrainingArguments" = None,
    is_trainable: Optional[bool] = False,
):
    model_args.model_name_or_path = download_model(model_args.model_name_or_path)
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    old_model_name_or_path = model_args.model_name_or_path
    prepare_automap_files(model_args.model_name_or_path)
    if (
        mca_TrainingArguments is not None
        and training_args is not None
        and isinstance(training_args, mca_TrainingArguments)
    ):
        # megatron
        if model_args.moe_aux_loss_coef is not None and training_args.moe_aux_loss_coeff is None:
            training_args.moe_aux_loss_coeff = model_args.moe_aux_loss_coef
        model = AutoModel.from_pretrained(model_args.model_name_or_path, training_args)
        if is_trainable:
            model.train()
        else:
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
        _require_lora_targets_for_adapter_init(model_args, is_trainable)
        if model_args.lora_target is None:
            freeze_model(model, model_args)
            freeze_model_contains(model, model_args)
        else:
            apply_megatron_lora()
            set_linear_is_expert(model[0])
            model.models[0] = setup_lora_training(model[0].config, model[0], model_args, is_trainable, is_mca=True)
            if model_args.adapter_name_or_path is not None:
                if is_trainable:
                    load_adapter_into_model(model, model_args, model[0].config)
                else:
                    logger.info(
                        f"ignoring adapter_name_or_path {model_args.adapter_name_or_path} on a non-trainable model"
                    )
        patch_model(model, config, use_mcore=True)
    else:
        # hf
        if model_args.adapter_name_or_path is not None and is_trainable:
            # ROLL has no HF path that loads an existing adapter into a newly
            # built one; silently training from random LoRA weights would be a
            # wrong start point, so refuse instead.
            raise AdapterInitError(
                f"HF model providers do not support initializing from an existing adapter "
                f"(adapter_name_or_path={model_args.adapter_name_or_path!r}); drop the adapter or use the "
                f"megatron train strategy"
            )
        model = load_model(model_args, is_trainable, False)
        # model.config may not have pad_token_id
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id
        patch_model(model, config, use_mcore=False)

    model_args.model_name_or_path = old_model_name_or_path
    return model


def default_reward_model_provider(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    training_args: "TrainingArguments" = None,
    is_trainable: Optional[bool] = False,
):
    """
    model.forward 遵循TokenClassifierOutput 协议
    class TokenClassifierOutput(ModelOutput):
        logits: torch.FloatTensor   # 必须要有
        loss: Optional[torch.FloatTensor] = None
        hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
        attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    """
    old_model_name_or_path = model_args.model_name_or_path
    model_args.model_name_or_path = download_model(model_args.model_name_or_path)
    prepare_automap_files(model_args.model_name_or_path)

    if (
        mca_TrainingArguments is not None
        and training_args is not None
        and isinstance(training_args, mca_TrainingArguments)
    ):
        # megatron
        raise NotImplementedError("megatron reward model not implemented")
    else:
        init_kwargs = {
            "trust_remote_code": True,
        }
        init_kwargs["low_cpu_mem_usage"] = True
        if is_trainable:
            init_kwargs["device_map"] = {"": current_platform.current_device()}
        elif model_args.device_map:
            init_kwargs["device_map"] = model_args.device_map
        logger.info(f"init_kwargs: {init_kwargs}")
        if model_args.model_type in ["auto_sequence_classification"]:
            logger.info(f"use AutoModelForSequenceClassification model {model_args.model_type}")
            config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
            config.num_labels = model_args.num_labels
            if model_args.attn_implementation is not None and model_args.attn_implementation != "auto":
                setattr(
                    config,
                    "_attn_implementation",
                    model_args.attn_implementation,
                )
            model = AutoModelForSequenceClassification.from_pretrained(
                model_args.model_name_or_path, config=config, **init_kwargs
            )
        elif model_args.model_type in ["auto_token_classification"]:
            logger.info(f"use AutoModelForTokenClassification model {model_args.model_type}")
            config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
            config.num_labels = model_args.num_labels
            if model_args.attn_implementation is not None and model_args.attn_implementation != "auto":
                setattr(
                    config,
                    "_attn_implementation",
                    model_args.attn_implementation,
                )
            model = AutoModelForTokenClassification.from_pretrained(
                model_args.model_name_or_path, config=config, **init_kwargs
            )
        elif model_args.model_type in ["trl"]:
            from trl import AutoModelForCausalLMWithValueHead

            from roll.models.trl_patches import (
                no_set_device_hook_post_init,
                token_classifier_forward,
                value_head_load_state_dict,
            )

            AutoModelForCausalLMWithValueHead.post_init = no_set_device_hook_post_init
            model = load_model(model_args, is_trainable, True)
            setattr(model, "forward", token_classifier_forward.__get__(model))
            setattr(
                model,
                "load_state_dict",
                value_head_load_state_dict.__get__(model),
            )
            logger.info("patch AutoModelForCausalLMWithValueHead load_state_dict and forward")
        else:
            raise NotImplementedError
        # model.config may not have pad_token_id
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id

    model_args.model_name_or_path = old_model_name_or_path

    return model


def default_value_model_provider(
    tokenizer: "PreTrainedTokenizer",
    model_args: "ModelArguments",
    training_args: "TrainingArguments" = None,
    is_trainable: Optional[bool] = False,
):
    """
    TokenClassifierOutput
    """
    old_model_name_or_path = model_args.model_name_or_path
    model_args.model_name_or_path = download_model(model_args.model_name_or_path)
    prepare_automap_files(model_args.model_name_or_path)
    config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)

    if (
        mca_TrainingArguments is not None
        and training_args is not None
        and isinstance(training_args, mca_TrainingArguments)
    ):
        # megatron
        if model_args.moe_aux_loss_coef is not None and training_args.moe_aux_loss_coeff is None:
            training_args.moe_aux_loss_coeff = model_args.moe_aux_loss_coef
        if training_args.additional_configs is None:
            training_args.additional_configs = {"use_value_head": True}
        else:
            training_args.additional_configs["use_value_head"] = True
        model = AutoModel.from_pretrained(model_args.model_name_or_path, training_args)
        if is_trainable:
            model.train()
        else:
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
        if model_args.lora_target is None:
            freeze_model(model, model_args)
            freeze_model_contains(model, model_args)
        else:
            apply_megatron_lora()
            set_linear_is_expert(model[0])
            model.models[0] = setup_lora_training(model[0].config, model[0], model_args, is_trainable, is_mca=True)
        patch_model(model, config, use_mcore=True)
    else:
        init_kwargs = {
            "trust_remote_code": True,
        }
        init_kwargs["low_cpu_mem_usage"] = True
        if is_trainable:
            init_kwargs["device_map"] = {"": current_platform.current_device()}
        elif model_args.device_map:
            init_kwargs["device_map"] = model_args.device_map
        logger.info(f"init_kwargs: {init_kwargs}")
        if model_args.model_type in ["auto_token_classification"]:
            logger.info(f"use AutoModelForTokenClassification model {model_args.model_type}")
            config = AutoConfig.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
            config.num_labels = model_args.num_labels
            if model_args.attn_implementation is not None and model_args.attn_implementation != "auto":
                setattr(
                    config,
                    "_attn_implementation",
                    model_args.attn_implementation,
                )
            model = AutoModelForTokenClassification.from_pretrained(
                model_args.model_name_or_path, config=config, **init_kwargs
            )
            freeze_model(model, model_args)
            freeze_model_contains(model, model_args)
        elif model_args.model_type in ["trl"]:
            from trl import AutoModelForCausalLMWithValueHead

            from roll.models.trl_patches import (
                no_set_device_hook_post_init,
                token_classifier_forward,
                value_head_load_state_dict,
            )

            AutoModelForCausalLMWithValueHead.post_init = no_set_device_hook_post_init
            model = load_model(model_args, is_trainable, True)
            freeze_model(model, model_args)
            freeze_model_contains(model, model_args)
            setattr(model, "forward", token_classifier_forward.__get__(model))
            setattr(
                model,
                "load_state_dict",
                value_head_load_state_dict.__get__(model),
            )
        else:
            raise NotImplementedError
        # model.config may not have pad_token_id
        if getattr(model.config, "pad_token_id", None) is None:
            model.config.pad_token_id = tokenizer.pad_token_id

    model_args.model_name_or_path = old_model_name_or_path

    return model


def get_extra_data_provider(model_name_or_path: str, processor=None):
    model_name_or_path = download_model(model_name_or_path)
    try:
        config = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        model_type = config.model_type
    except ValueError as e:
        # mca ckpt use mca_config.json as config file
        import json

        from mcore_adapter.constants import MCA_CONFIG_NAME

        config_file = os.path.join(model_name_or_path, MCA_CONFIG_NAME)
        model_type = None
        if os.path.isfile(config_file):
            with open(config_file, "r", encoding="utf-8") as reader:
                text = reader.read()
            config_values = json.loads(text)
            model_type = config_values.get("hf_model_type")
        else:
            raise e

    # NOTE:
    if isinstance(model_type, str) and (("qwen2" in model_type) or (model_type in ("qwen3_vl", "qwen3_vl_moe"))):
        import types

        from transformers import BatchFeature  # help define a object to accesss attr

        def _call_get_rope_index(fn, input_ids: torch.LongTensor, **candidate_kwargs):
            sig = inspect.signature(fn)
            params = sig.parameters
            accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts_kwargs:
                return fn(input_ids, **candidate_kwargs)

            filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
            return fn(input_ids, **filtered)

        spatial_merge_size = getattr(getattr(config, "vision_config", None), "spatial_merge_size", None)
        if spatial_merge_size is None and processor is not None:
            spatial_merge_size = getattr(getattr(processor, "image_processor", None), "merge_size", None)
        if spatial_merge_size is None:
            raise ValueError(
                f"spatial_merge_size is required for model_type={model_type} get_rope_index, "
                "but it was not found in config.vision_config nor processor.image_processor."
            )
        vc = {"spatial_merge_size": spatial_merge_size}
        tokens_per_second = getattr(getattr(config, "vision_config", None), "tokens_per_second", None)
        if model_type == "qwen2_5_vl" and tokens_per_second is not None:
            vc["tokens_per_second"] = tokens_per_second

        image_token_id = getattr(config, "image_token_id", None)
        video_token_id = getattr(config, "video_token_id", None)
        vision_start_token_id = getattr(config, "vision_start_token_id", None)
        if processor is not None and hasattr(processor, "tokenizer"):
            image_token_id = image_token_id or processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
            video_token_id = video_token_id or processor.tokenizer.convert_tokens_to_ids("<|video_pad|>")
            vision_start_token_id = vision_start_token_id or processor.tokenizer.convert_tokens_to_ids(
                "<|vision_start|>"
            )

        dummy_self = BatchFeature(
            {
                "config": BatchFeature(
                    {
                        "vision_config": BatchFeature(vc),
                        "image_token_id": image_token_id,
                        "video_token_id": video_token_id,
                        "vision_start_token_id": vision_start_token_id,
                    }
                )
            }
        )

        is_tf_ge_4_52 = is_transformers_version_greater_than("4.52.0")
        if model_type == "qwen2_5_vl":
            if is_tf_ge_4_52:
                from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel

                get_rope_index = types.MethodType(Qwen2_5_VLModel.get_rope_index, dummy_self)
            else:
                from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

                get_rope_index = types.MethodType(Qwen2_5_VLForConditionalGeneration.get_rope_index, dummy_self)
        elif model_type in ("qwen3_vl", "qwen3_vl_moe"):
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

            get_rope_index = types.MethodType(Qwen3VLModel.get_rope_index, dummy_self)
        else:
            if is_tf_ge_4_52:
                from transformers.models.qwen2_vl import Qwen2VLModel

                get_rope_index = types.MethodType(Qwen2VLModel.get_rope_index, dummy_self)
            else:
                from transformers.models.qwen2_vl import Qwen2VLForConditionalGeneration

                get_rope_index = types.MethodType(Qwen2VLForConditionalGeneration.get_rope_index, dummy_self)

        def extra_data_provider(
            input_ids: torch.LongTensor,
            image_grid_thw: Optional[torch.LongTensor] = None,
            video_grid_thw: Optional[torch.LongTensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            second_per_grid_ts: Optional[torch.Tensor] = None,
        ):
            # Keep kwargs to be resilient to HF signature changes between versions/models.
            out = _call_get_rope_index(
                get_rope_index,
                input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                attention_mask=attention_mask,
            )
            rope_index = out[0]
            # PumpkinComment:
            # HF Qwen-VL "mrope" position_ids are expected to be 4-channel in newer transformers:
            #   [text_pos_ids, mrope_t, mrope_h, mrope_w]
            # while some HF get_rope_index implementations return only the 3D vision part (3, bsz, seqlen).
            #
            # I normalize here so downstream strategies don't need model-specific hacks.
            # Note: transformers < 4.54 only accepts vision position ids in some Qwen-VL variants.
            if is_transformers_version_greater_than("4.53.3") and rope_index.dim() == 3 and rope_index.size(0) == 3:
                bsz, seqlen = input_ids.shape
                if attention_mask is not None:
                    text_pos_full = attention_mask.long().cumsum(-1) - 1
                    text_pos_full = torch.clamp(text_pos_full, min=0).to(
                        dtype=rope_index.dtype, device=rope_index.device
                    )
                    text_pos_full = text_pos_full.unsqueeze(0)  # (1, bsz, seqlen)
                else:
                    text_pos_full = (
                        torch.arange(seqlen, dtype=rope_index.dtype, device=rope_index.device)
                        .view(1, 1, -1)
                        .expand(1, bsz, -1)
                    )
                rope_index = torch.cat([text_pos_full, rope_index], dim=0)  # (4, bsz, seqlen)

            # (C, bsz, seqlen) -> (bsz, C, seqlen) to put it into DataProto,
            # transpose it back to (C, bsz, seqlen) before forward for model.
            rope_index = rope_index.transpose(0, 1)
            return {"position_ids": rope_index}

        return extra_data_provider

    def default_extra_data_provider(
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        bsz, seqlen = input_ids.shape
        position_ids = torch.arange(seqlen, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand(bsz, -1)
        if attention_mask is not None:
            position_ids = position_ids.masked_fill(attention_mask == 0, 0)
        return {"position_ids": position_ids}

    return default_extra_data_provider


def find_vlm_text_decoder(model: nn.Module) -> Optional[nn.Module]:
    """
    Best-effort extractor for the text decoder stack of common VLM wrappers.
    """
    # Unwrap PEFT if present.
    base = getattr(model, "get_base_model", None)
    if callable(base):
        model = base()

    # Common attribute patterns across HF VLMs.
    for path in (
        ("language_model",),
        ("model", "language_model"),
        ("model", "text_model"),
        ("text_model",),
        ("model",),
    ):
        cur: Any = model
        ok = True
        for p in path:
            if not hasattr(cur, p):
                ok = False
                break
            cur = getattr(cur, p)
        if ok and isinstance(cur, nn.Module):
            # Heuristic: the decoder usually has an embedding or layers attr.
            return cur
    return None


def get_vl_model_vision_tower_blocks(vl_model_instance):
    """
    Util to extract Vision Tower from a VL model instance

    Reference: https://github.com/volcengine/verl/blob/main/verl/workers/fsdp_workers.py#L128-L138
    """
    if hasattr(vl_model_instance, "model") and hasattr(vl_model_instance.model, "visual"):
        # transformers >= 4.52.0
        return vl_model_instance.model.visual.blocks
    elif hasattr(vl_model_instance, "visual"):
        # transformers < 4.52.0
        return vl_model_instance.visual.blocks
    return None


def _is_moe_config(cfg) -> bool:
    if cfg is None:
        return False
    # Heuristic: cover common HF config fields for MoE models.
    moe_keys = (
        "num_experts",
        "n_experts",
        "moe_num_experts",
        "num_local_experts",
        "num_experts_per_tok",
        "router_aux_loss_coef",
        "output_router_logits",
        "moe_layer_freq",
    )
    # Use text config to check moe for multi-modal models like Qwen3.5
    if hasattr(cfg, "text_config"):
        cfg = cfg.text_config
    return any(getattr(cfg, k, None) not in (None, 0, False) for k in moe_keys)
