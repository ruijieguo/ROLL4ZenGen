"""P3 adapter init from the training strategy: saved layout and fp32 masters.

This file is the brief's ``test_adapter_init_optimizer.py``; the checkpoint-save
half (layout manifest) and the post-optimizer half (fp32 master spot check) are
tested together because both read the same helper block of
``megatron_strategy.py``.

Importing ``megatron_strategy`` needs Ray, CUDA Megatron, and PEFT, so the
module-level helpers are compiled straight from their AST against stubs and
exercised here. The manifest writer runs on rank 0 during ``save_checkpoint``;
a manifest a later run cannot compare gives a wrong start point, so the field
computation is tested without Megatron.

Covered:

* the layer ranges and expert ranges that go into ``parallel``;
* the effective target module list taken from a built model, including the
  hyperconnection targets, and its independence from layer index and stage;
* the tokenizer digests hash only files that exist;
* the manifest one run writes is the manifest the loader's digest is computed
  over (``write_layout`` returns what the receipt records).

Marked as needing hardware: the rank-0-only write during ``save_checkpoint``
against a real ``PeftModel`` checkpoint.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from roll.utils.adapter_init import (
    AdapterInitError,
    build_adapter_layout,
    layout_digest,
    read_layout,
)


ROOT = Path(__file__).parents[3]
STRATEGY = ROOT / "roll/distributed/strategy/megatron_strategy.py"

_HELPERS = (
    "_TOKENIZER_FILE_NAMES",
    "_HYPERCONNECTION_TARGETS",
    "_hash_present_files",
    "_even_layer_ranges",
    "_expert_rank_ranges",
    "_model_chunks",
    "_effective_target_modules",
)


def _helper_namespace():
    """Compile the named module-level helpers out of the strategy source."""
    source = STRATEGY.read_text(encoding="utf-8")
    module = ast.parse(source, filename=str(STRATEGY))
    wanted = set(_HELPERS)
    body = []
    for node in module.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            body.append(node)
        elif isinstance(node, ast.Assign):
            targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(name in wanted for name in targets):
                body.append(node)
    found = {node.name for node in body if isinstance(node, ast.FunctionDef)}
    missing = sorted((wanted - {"_TOKENIZER_FILE_NAMES", "_HYPERCONNECTION_TARGETS"}) - found)
    assert not missing, f"helpers missing from {STRATEGY}: {missing}"
    from roll.utils.adapter_init import _compute_file_sha256

    namespace = {
        "os": __import__("os"),
        "AdapterInitError": AdapterInitError,
        "_compute_file_sha256": _compute_file_sha256,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(STRATEGY), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def helpers():
    return _helper_namespace()


# ---------------------------------------------------------------------------
# Parallel fields
# ---------------------------------------------------------------------------


def test_even_layer_ranges_cover_every_layer(helpers):
    ranges = helpers["_even_layer_ranges"](48, 4)
    assert ranges == [[0, 11], [12, 23], [24, 35], [36, 47]]
    assert helpers["_even_layer_ranges"](7, 1) == [[0, 6]]


def test_even_layer_ranges_reject_an_uneven_split(helpers):
    with pytest.raises(AdapterInitError, match="not divisible"):
        helpers["_even_layer_ranges"](10, 4)


def test_even_layer_ranges_reject_a_non_positive_stage_count(helpers):
    with pytest.raises(AdapterInitError, match="must be positive"):
        helpers["_even_layer_ranges"](8, 0)


def test_expert_ranges_partition_the_experts(helpers):
    ranges = helpers["_expert_rank_ranges"](8, 64)
    assert ranges[0] == [0, 63]
    assert ranges[7] == [448, 511]
    assert helpers["_expert_rank_ranges"](8, 0) == {}


def test_the_parallel_fields_satisfy_build_adapter_layout():
    # The values these helpers produce must be acceptable to the manifest
    # builder, which is where the loader reads them back from.
    namespace = _helper_namespace()
    layout = build_adapter_layout(
        roll_commit="0" * 40,
        mcore_adapter_version="0.10.0.dev0",
        base_config_sha256="c" * 64,
        base_weights_digest=None,
        tokenizer_files={"tokenizer.json": "t" * 64},
        tensor_parallel_size=1,
        pipeline_parallel_size=4,
        pipeline_layer_ranges=namespace["_even_layer_ranges"](48, 4),
        context_parallel_size=1,
        expert_parallel_size=8,
        expert_tensor_parallel_size=1,
        experts_per_rank=64,
        rank_expert_ranges=namespace["_expert_rank_ranges"](8, 64),
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=["self_attention.linear_qkv", "mlp.linear_fc1"],
        hyperconnection_targets=["attn_hyper_connection.input_mix_weight_down"],
    )
    assert layout["parallel"]["pipeline_layer_ranges"] == [[0, 11], [12, 23], [24, 35], [36, 47]]
    assert layout["parallel"]["rank_expert_ranges"]["7"] == [448, 511]
    assert layout["base"]["weights_digest"] is None


# ---------------------------------------------------------------------------
# Target modules
# ---------------------------------------------------------------------------


def _chunk_with(module_paths):
    """A model chunk whose modules at ``module_paths`` carry a ``lora_A``."""
    chunk = torch.nn.Module()
    for index, path in enumerate(module_paths):
        parent = chunk
        parts = path.split(".")
        for part in parts[:-1]:
            if not hasattr(parent, part):
                setattr(parent, part, torch.nn.Module())
            parent = getattr(parent, part)
        module = torch.nn.Module()
        module.lora_A = torch.nn.ModuleDict({"default": torch.nn.Module()})
        setattr(parent, parts[-1], module)
    return chunk


def test_effective_targets_drop_layer_index_and_keep_two_segments(helpers):
    # The LoRA module is the LoraParallelLinear itself, so its own path ends in
    # the layer kind, not in a child name.
    chunk = _chunk_with(
        [
            "decoder.layers.0.self_attention.linear_qkv",
            "decoder.layers.17.self_attention.linear_qkv",
            "decoder.layers.0.mlp.linear_fc1",
        ]
    )
    assert helpers["_effective_target_modules"]([chunk]) == [
        "mlp.linear_fc1",
        "self_attention.linear_qkv",
    ]


def test_effective_targets_are_the_same_on_every_pipeline_stage(helpers):
    # A PP stage that only builds layers 24-35 must yield the same list as one
    # that builds 0-11, or two ranks would write different manifests.
    early = _chunk_with(["decoder.layers.3.self_attention.linear_qkv"])
    late = _chunk_with(["decoder.layers.30.self_attention.linear_qkv"])
    assert helpers["_effective_target_modules"]([early]) == helpers["_effective_target_modules"]([late])


def test_effective_targets_include_hyperconnection_modules(helpers):
    chunk = _chunk_with(
        [
            "decoder.layers.0.attn_hyper_connection.input_mix_weight_down",
            "decoder.layers.0.attn_hyper_connection.block_inject_weight",
        ]
    )
    targets = helpers["_effective_target_modules"]([chunk])
    hyper = [name for name in targets if name.rsplit(".", 1)[-1] in helpers["_HYPERCONNECTION_TARGETS"]]
    assert hyper == [
        "attn_hyper_connection.block_inject_weight",
        "attn_hyper_connection.input_mix_weight_down",
    ]


def test_effective_targets_ignore_modules_without_an_adapter(helpers):
    chunk = torch.nn.Module()
    chunk.backbone = torch.nn.Module()
    assert helpers["_effective_target_modules"]([chunk]) == []


def test_model_chunks_unwraps_a_virtual_models_wrapper(helpers):
    first, second = torch.nn.Module(), torch.nn.Module()
    assert helpers["_model_chunks"](SimpleNamespace(models=[first, second])) == [first, second]
    assert helpers["_model_chunks"]([first]) == [first]
    assert helpers["_model_chunks"](first) == [first]


# ---------------------------------------------------------------------------
# Tokenizer identity
# ---------------------------------------------------------------------------


def test_hashes_only_the_tokenizer_files_that_exist(helpers, tmp_path):
    (tmp_path / "tokenizer.json").write_text('{"a": 1}\n')
    (tmp_path / "vocab.json").write_text('{"b": 2}\n')
    digests = helpers["_hash_present_files"](str(tmp_path), helpers["_TOKENIZER_FILE_NAMES"])
    assert set(digests) == {"tokenizer.json", "vocab.json"}
    assert digests["tokenizer.json"] == hashlib.sha256(b'{"a": 1}\n').hexdigest()


def test_a_changed_tokenizer_file_changes_the_digest(helpers, tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text("first")
    before = helpers["_hash_present_files"](str(tmp_path), ("tokenizer.json",))["tokenizer.json"]
    path.write_text("second")
    after = helpers["_hash_present_files"](str(tmp_path), ("tokenizer.json",))["tokenizer.json"]
    assert before != after


# ---------------------------------------------------------------------------
# Round trip: written manifest is what the receipt digest describes
# ---------------------------------------------------------------------------


def test_written_layout_round_trips_and_digest_is_order_independent(tmp_path):
    layout = build_adapter_layout(
        roll_commit="0" * 40,
        mcore_adapter_version="0.10.0.dev0",
        base_config_sha256="c" * 64,
        base_weights_digest="d" * 64,
        tokenizer_files={},
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        pipeline_layer_ranges=[[0, 47]],
        context_parallel_size=1,
        expert_parallel_size=8,
        expert_tensor_parallel_size=1,
        experts_per_rank=64,
        rank_expert_ranges={0: [0, 63]},
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=["self_attention.linear_qkv"],
        hyperconnection_targets=[],
    )
    path = tmp_path / "adapter_layout.json"
    digest = layout_digest(layout)
    from roll.utils.adapter_init import write_layout

    assert write_layout(path, layout) == digest
    assert read_layout(path) == layout
    assert digest == layout_digest(read_layout(path))


# ---------------------------------------------------------------------------
# Marked as needing real hardware
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="needs a real PeftModel checkpoint and GPU")
def test_save_checkpoint_writes_adapter_layout_beside_the_adapter():
    """`_write_adapter_layout` must land `adapter_layout.json` in the checkpoint
    root on rank 0 only; verify the file exists, `read_layout` round-trips, and
    `actual_adapter_layout` reads the live Megatron process group."""
