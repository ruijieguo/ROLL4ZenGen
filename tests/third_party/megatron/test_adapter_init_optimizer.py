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

The post-optimizer half covers, against fake optimizer objects:

* first/middle/last key selection, with fewer keys and the empty case;
* master extraction from each optimizer layout this repo uses (native fp32
  groups, bf16 groups with fp32 masters, and the CPU-offload Hybrid's
  shard-keyed ``param_to_fp32_param``), including chained optimizers;
* an optimizer exposing none of them raises ``AdapterInitError`` naming master
  parameters instead of skipping the check;
* a master holding stale random values fails the check;
* rewriting a receipt keeps every other field and adds ``optimizer_masters``.

Marked as needing hardware: the rank-0-only layout write during
``save_checkpoint`` against a real ``PeftModel`` checkpoint, and the master
check against a live distributed optimizer.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from roll.utils.adapter_init import (
    RECEIPT_SCHEMA,
    AdapterInitError,
    build_adapter_layout,
    layout_digest,
    read_init_receipt,
    read_layout,
    write_init_receipt,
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
    "_optimizer_master_pairs",
    "_select_spot_check_keys",
    "_masters_match_values",
    "_adapter_master_records",
    "_complete_init_receipt",
    "_adapter_parameter_tensors",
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
    constants = {"_TOKENIZER_FILE_NAMES", "_HYPERCONNECTION_TARGETS"}
    missing = sorted((wanted - constants) - found)
    assert not missing, f"helpers missing from {STRATEGY}: {missing}"
    from roll.utils.adapter_init import _compute_file_sha256, _compute_tensor_digest

    namespace = {
        "os": __import__("os"),
        "torch": torch,
        "AdapterInitError": AdapterInitError,
        "_compute_file_sha256": _compute_file_sha256,
        "_compute_tensor_digest": _compute_tensor_digest,
        "read_init_receipt": read_init_receipt,
        "write_init_receipt": write_init_receipt,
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
# fp32 master copies: key selection
# ---------------------------------------------------------------------------


def test_selects_first_middle_and_last_in_sorted_order(helpers):
    keys = ["m.z", "m.a", "m.c", "m.b", "m.e"]
    assert helpers["_select_spot_check_keys"](keys) == ["m.a", "m.c", "m.z"]


def test_selection_deduplicates_for_short_lists(helpers):
    select = helpers["_select_spot_check_keys"]
    assert select(["only"]) == ["only"]
    assert select(["b", "a"]) == ["a", "b"]
    assert select(["c", "a", "b"]) == ["a", "b", "c"]


def test_selection_rejects_an_empty_model(helpers):
    with pytest.raises(AdapterInitError, match="no adapter parameters"):
        helpers["_select_spot_check_keys"]([])


# ---------------------------------------------------------------------------
# fp32 master copies: extraction
# ---------------------------------------------------------------------------


def _hybrid_bf16(parameters, masters):
    """CPU-offload Hybrid over bf16 params: shards alias params one to one."""
    shards = [parameter.detach().view(-1) for parameter in parameters]
    return SimpleNamespace(
        model_float16_groups=[list(parameters)],
        shard_float16_groups=[shards],
        shard_fp32_from_float16_groups=[[None] * len(parameters)],
        optimizer=SimpleNamespace(param_to_fp32_param=dict(zip(shards, masters))),
    )


def test_extracts_native_fp32_masters(helpers):
    # LoRA adapters are native fp32: the shard view IS the master.
    master = torch.ones(3)
    adapter = torch.nn.Parameter(master.clone())
    optimizer = SimpleNamespace(
        model_fp32_groups=[[adapter]], shard_fp32_groups=[[master]],
        model_float16_groups=[], shard_fp32_from_float16_groups=[],
    )
    assert helpers["_optimizer_master_pairs"](optimizer) == {id(adapter): master}


def test_extracts_bf16_masters_directly(helpers):
    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    master = torch.ones(2, dtype=torch.float32)
    optimizer = SimpleNamespace(
        model_float16_groups=[[weight]], shard_fp32_from_float16_groups=[[master]]
    )
    assert helpers["_optimizer_master_pairs"](optimizer) == {id(weight): master}


def test_extracts_hybrid_masters_through_their_shard(helpers):
    first, second = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)), torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    pairs = helpers["_optimizer_master_pairs"](
        _hybrid_bf16([first, second], [torch.ones(2), torch.full((2,), 2.0)])
    )
    assert pairs[id(first)].tolist() == [1.0, 1.0]
    assert pairs[id(second)].tolist() == [2.0, 2.0]


def test_skips_slots_without_a_master(helpers):
    fp8 = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = SimpleNamespace(
        model_float16_groups=[[fp8, weight]], shard_fp32_from_float16_groups=[[None, torch.ones(2)]]
    )
    assert helpers["_optimizer_master_pairs"](optimizer) == {id(weight): helpers["_optimizer_master_pairs"](optimizer)[id(weight)]}


def test_walks_chained_optimizers(helpers):
    dense = torch.nn.Parameter(torch.zeros(2))
    expert = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    chained = SimpleNamespace(
        chained_optimizers=[
            SimpleNamespace(model_fp32_groups=[[dense]], shard_fp32_groups=[[dense.detach()]]),
            _hybrid_bf16([expert], [torch.full((2,), 5.0)]),
        ]
    )
    assert set(helpers["_optimizer_master_pairs"](chained)) == {id(dense), id(expert)}


def test_raises_when_no_master_layout_is_present(helpers):
    with pytest.raises(AdapterInitError, match="optimizer master parameters not found"):
        helpers["_optimizer_master_pairs"](SimpleNamespace(param_groups=[{"params": []}]))


def test_raises_on_a_mismatched_bf16_shard_count(helpers):
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = SimpleNamespace(
        model_float16_groups=[[parameter]],
        shard_fp32_from_float16_groups=[[torch.zeros(2), torch.zeros(2)]],
    )
    with pytest.raises(AdapterInitError, match="bf16 shard count mismatch"):
        helpers["_optimizer_master_pairs"](optimizer)


# ---------------------------------------------------------------------------
# fp32 master copies: records and failures
# ---------------------------------------------------------------------------


def test_records_cover_three_keys_and_use_master_digests(helpers):
    parameters = {
        f"decoder.layers.{index}.self_attention.linear_qkv.lora_A.weight":
            torch.nn.Parameter(torch.full((2, 3), 0.5 * (index + 1), dtype=torch.bfloat16))
        for index in range(3)
    }
    values = list(parameters.values())
    records = helpers["_adapter_master_records"](
        parameters, _hybrid_bf16(values, [value.detach().clone().float() for value in values])
    )
    assert [record["key"] for record in records] == sorted(parameters)
    first_master = values[0].detach().float()
    assert records[0]["digest"] == _tensor_digest_helper(first_master)


def test_fails_when_a_master_holds_stale_random_values(helpers):
    # The failure this check exists for: an optimizer built before the adapter
    # load keeps its random init instead of the loaded tensors.
    parameter = torch.nn.Parameter(torch.full((2, 3), 0.5, dtype=torch.bfloat16))
    stale = torch.full((2, 3), -1.0)
    with pytest.raises(AdapterInitError, match="does not hold the loaded values"):
        helpers["_adapter_master_records"]({"only.key": parameter}, _hybrid_bf16([parameter], [stale]))


def test_fails_when_a_selected_key_has_no_master(helpers):
    checked = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    unchecked = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    with pytest.raises(AdapterInitError, match="fp32 master copy not found"):
        helpers["_adapter_master_records"](
            {"a.first": unchecked, "b.last": checked}, _hybrid_bf16([checked], [checked.detach().clone().float()])
        )


def test_bf16_master_comparison_is_exact_after_widening(helpers):
    parameter = torch.nn.Parameter(torch.tensor([0.1015625, -2.5], dtype=torch.bfloat16))
    # A value that survives the bf16 widening is exact; anything that does not
    # round-trip to the parameter's values must fail rather than pass at a
    # tolerance.
    widened = parameter.detach().float()
    assert helpers["_masters_match_values"](widened, parameter)
    perturbed = widened.clone()
    perturbed[0] = torch.tensor(0.102).to(torch.float32)
    assert not helpers["_masters_match_values"](perturbed, parameter)
    assert not helpers["_masters_match_values"](widened[:1], parameter)


def test_adapter_parameter_tensors_picks_only_lora_entries(helpers):
    model = torch.nn.Module()
    model.lora_A = torch.nn.Module()
    model.lora_A.weight = torch.nn.Parameter(torch.zeros(2))
    model.backbone = torch.nn.Module()
    model.backbone.weight = torch.nn.Parameter(torch.zeros(2))
    assert set(helpers["_adapter_parameter_tensors"]([model])) == {"lora_A.weight"}


def _tensor_digest_helper(tensor):
    from roll.utils.adapter_init import _compute_tensor_digest

    return _compute_tensor_digest(tensor)


# ---------------------------------------------------------------------------
# Receipt rewrite
# ---------------------------------------------------------------------------


def _write_receipt(path):
    return write_init_receipt(
        path,
        adapter_path="/pkgs/abc",
        layout_manifest_sha256="0" * 64,
        rank_records=[{"rank": 0, "keys_loaded": 4, "state_digest": "1" * 64}],
        optimizer_masters=None,
        vllm_admission=None,
    )


def test_rewrite_adds_masters_and_keeps_every_other_field(helpers, tmp_path):
    path = tmp_path / "init_receipt.json"
    original = _write_receipt(path)
    records = [
        {"key": "a", "digest": "a" * 64},
        {"key": "m", "digest": "b" * 64},
        {"key": "z", "digest": "c" * 64},
    ]
    written = helpers["_complete_init_receipt"](str(path), records)
    assert [item["key"] for item in written["optimizer_masters"]] == ["a", "m", "z"]
    for field in ("schema", "adapter_path", "layout_manifest_sha256", "rank_records", "vllm_admission"):
        assert written[field] == original[field], field
    assert written["schema"] == RECEIPT_SCHEMA
    assert read_init_receipt(path) == written


def test_rewrite_preserves_a_vllm_admission_already_recorded(helpers, tmp_path):
    path = tmp_path / "init_receipt.json"
    write_init_receipt(
        path,
        adapter_path="/pkgs/abc",
        layout_manifest_sha256="0" * 64,
        rank_records=None,
        optimizer_masters=None,
        vllm_admission={"adapter_name": "default", "tensor_count": 7},
    )
    written = helpers["_complete_init_receipt"](str(path), [{"key": "a", "digest": "a" * 64}])
    assert written["vllm_admission"] == {"adapter_name": "default", "tensor_count": 7}
    assert written["rank_records"] is None


def test_rewrite_fails_cleanly_when_the_receipt_is_missing(helpers, tmp_path):
    with pytest.raises(AdapterInitError, match="cannot read init receipt"):
        helpers["_complete_init_receipt"](str(tmp_path / "absent.json"), [{"key": "a", "digest": "a" * 64}])


def test_rewrite_rejects_a_master_record_without_a_digest(helpers, tmp_path):
    path = tmp_path / "init_receipt.json"
    _write_receipt(path)
    with pytest.raises(AdapterInitError):
        helpers["_complete_init_receipt"](str(path), [{"key": "a"}])


# ---------------------------------------------------------------------------
# Marked as needing real hardware
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="needs a real Megatron optimizer and GPU; run on the training host")
def test_optimizer_master_check_on_a_live_distributed_optimizer():
    """The strategy runs this right after `get_megatron_optimizer` builds the
    masters from the loaded adapter; verify on hardware that the digests match
    the package, and that a deliberately re-initialized adapter fails."""


# ---------------------------------------------------------------------------
# Marked as needing real hardware
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="needs a real PeftModel checkpoint and GPU")
def test_save_checkpoint_writes_adapter_layout_beside_the_adapter():
    """`_write_adapter_layout` must land `adapter_layout.json` in the checkpoint
    root on rank 0 only; verify the file exists, `read_layout` round-trips, and
    `actual_adapter_layout` reads the live Megatron process group."""
