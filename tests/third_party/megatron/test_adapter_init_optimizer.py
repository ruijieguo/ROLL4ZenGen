"""P3 adapter init: the strategy-side fp32 master check after the optimizer exists.

Importing ``megatron_strategy`` needs Ray, CUDA Megatron, and PEFT, so the
module-level helpers are compiled straight from their AST against stubs and
exercised here. The manifest fields themselves live in
``model_providers.actual_adapter_layout`` and are tested in
``test_adapter_init_source.py``; this file only checks that the strategy calls
that one implementation.

Against fake optimizer objects, covered here:

* first/middle/last key selection, with fewer keys and the empty case;
* master extraction from each optimizer layout this repo uses (native fp32
  groups, bf16 groups with fp32 masters, and the CPU-offload Hybrid's
  shard-keyed ``param_to_fp32_param``), including chained optimizers, each
  master paired with the shard view it was cloned from;
* an optimizer exposing none of them raises ``AdapterInitError`` naming master
  parameters instead of skipping the check;
* distributed-optimizer sharding: a rank owns a 1-D slice of some parameters
  and nothing of others, so keys are picked only from adapter parameters with
  a master on this rank and each master is compared with its own slice of the
  live parameter, for the Hybrid, plain bf16, and native fp32 layouts;
* a rank with no adapter master at all fails instead of skipping;
* with Hybrid CPU offload, a native fp32 shard is checked through its CPU copy
  in ``gpu_params_map_cpu_copy``, and a stale CPU copy fails;
* shards inside one shared DDP param buffer: a shard of a parameter at a
  non-zero storage offset passes, one reaching into a neighbouring parameter
  fails, and each other way a shard can fail to be a view of the live
  parameter (non-contiguous parameter, non-1-D shard, stride, storage, dtype,
  non-tensor, empty) is rejected;
* a shard-view list that does not match the bf16 groups in group count or
  length raises a shard count mismatch, and a ``None`` shard placeholder in
  a distributed optimizer leaves its master unpaired;
* a master holding stale random values fails the check, and so does a shard
  that is not a view of the live parameter (its values could be stale too);
* rewriting a receipt keeps every other field and adds ``optimizer_masters``.

Marked as needing hardware: the master check against a live distributed
optimizer, and the rank-0-only layout write during ``save_checkpoint`` against
a real ``PeftModel`` checkpoint.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from roll.utils.adapter_init import (
    RECEIPT_SCHEMA,
    AdapterInitError,
    read_init_receipt,
    write_init_receipt,
)


ROOT = Path(__file__).parents[3]
STRATEGY = ROOT / "roll/distributed/strategy/megatron_strategy.py"

_HELPERS = (
    "_optimizer_master_pairs",
    "_select_spot_check_keys",
    "_masters_match_values",
    "_live_slice",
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
    missing = sorted(wanted - found)
    assert not missing, f"helpers missing from {STRATEGY}: {missing}"
    from roll.utils.adapter_init import _compute_tensor_digest

    namespace = {
        "torch": torch,
        "AdapterInitError": AdapterInitError,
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
    # LoRA adapters are native fp32: the shard view IS the master, so it is
    # both halves of the pair.
    master = torch.ones(3)
    adapter = torch.nn.Parameter(master.clone())
    optimizer = SimpleNamespace(
        model_fp32_groups=[[adapter]], shard_fp32_groups=[[master]],
        model_float16_groups=[], shard_fp32_from_float16_groups=[],
    )
    pairs = helpers["_optimizer_master_pairs"](optimizer)
    assert set(pairs) == {id(adapter)}
    assert pairs[id(adapter)][0] is master and pairs[id(adapter)][1] is master


def test_extracts_bf16_masters_directly(helpers):
    # A leaf with no shard_float16_groups has no shard view, so the master is
    # compared with the whole parameter. (Megatron's non-distributed optimizer
    # names its groups float16_groups etc. and does not reach this path.)
    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    master = torch.ones(2, dtype=torch.float32)
    optimizer = SimpleNamespace(
        model_float16_groups=[[weight]], shard_fp32_from_float16_groups=[[master]]
    )
    pairs = helpers["_optimizer_master_pairs"](optimizer)
    assert set(pairs) == {id(weight)}
    assert pairs[id(weight)][0] is master and pairs[id(weight)][1] is None


def test_extracts_hybrid_masters_through_their_shard(helpers):
    first, second = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16)), torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = _hybrid_bf16([first, second], [torch.ones(2), torch.full((2,), 2.0)])
    pairs = helpers["_optimizer_master_pairs"](optimizer)
    assert pairs[id(first)][0].tolist() == [1.0, 1.0]
    assert pairs[id(second)][0].tolist() == [2.0, 2.0]
    assert pairs[id(first)][1] is optimizer.shard_float16_groups[0][0]


def test_skips_slots_without_a_master(helpers):
    fp8 = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = SimpleNamespace(
        model_float16_groups=[[fp8, weight]], shard_fp32_from_float16_groups=[[None, torch.ones(2)]]
    )
    assert set(helpers["_optimizer_master_pairs"](optimizer)) == {id(weight)}


@pytest.mark.parametrize("where", ["group count", "count within a group"])
def test_raises_on_a_mismatched_bf16_shard_view_count(helpers, where):
    first = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    second = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    if where == "group count":
        model_groups = [[first], [second]]
        shard_groups = [[first.detach().view(-1)]]
        master_groups = [[torch.zeros(2)], [torch.zeros(2)]]
    else:
        model_groups = [[first, second]]
        shard_groups = [[first.detach().view(-1)]]
        master_groups = [[torch.zeros(2), torch.zeros(2)]]
    optimizer = SimpleNamespace(
        model_float16_groups=model_groups,
        shard_float16_groups=shard_groups,
        shard_fp32_from_float16_groups=master_groups,
    )
    with pytest.raises(AdapterInitError, match="bf16 shard count mismatch"):
        helpers["_optimizer_master_pairs"](optimizer)


def test_a_none_shard_placeholder_stays_unpaired(helpers):
    # distrib_optimizer.py:362-364: an fp8 parameter whose recipe is not
    # "delayed" gets shard_model_param = None but, without the precision-aware
    # optimizer, still a 1-D master. There is no view to compare it with, so
    # it is not paired, rather than compared with the whole parameter.
    fp8 = torch.nn.Parameter(torch.zeros(2, 3, dtype=torch.bfloat16))
    weight = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    optimizer = SimpleNamespace(
        model_float16_groups=[[fp8, weight]],
        shard_float16_groups=[[None, weight.detach().view(-1)]],
        shard_fp32_from_float16_groups=[[torch.zeros(6), torch.zeros(2)]],
    )
    assert set(helpers["_optimizer_master_pairs"](optimizer)) == {id(weight)}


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
    # Megatron's masters are 1-D: the fp32 clone of the flattened shard.
    records = helpers["_adapter_master_records"](
        parameters, _hybrid_bf16(values, [value.detach().view(-1).clone().float() for value in values])
    )
    assert [record["key"] for record in records] == sorted(parameters)
    first_master = values[0].detach().view(-1).float()
    assert records[0]["digest"] == _tensor_digest_helper(first_master)


def test_fails_when_a_master_holds_stale_random_values(helpers):
    # The failure this check exists for: an optimizer built before the adapter
    # load keeps its random init instead of the loaded tensors.
    parameter = torch.nn.Parameter(torch.full((2, 3), 0.5, dtype=torch.bfloat16))
    stale = torch.full((6,), -1.0)
    with pytest.raises(AdapterInitError, match="does not hold the loaded values"):
        helpers["_adapter_master_records"]({"only.key": parameter}, _hybrid_bf16([parameter], [stale]))


def test_a_key_without_a_master_on_this_rank_is_not_selected(helpers):
    # Under the distributed optimizer another rank owns ``a.first``; this rank
    # checks only what it holds.
    checked = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    unchecked = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    records = helpers["_adapter_master_records"](
        {"a.first": unchecked, "b.last": checked},
        _hybrid_bf16([checked], [checked.detach().view(-1).clone().float()]),
    )
    assert [record["key"] for record in records] == ["b.last"]


# ---------------------------------------------------------------------------
# fp32 master copies: distributed-optimizer shards
# ---------------------------------------------------------------------------
#
# Megatron's DistributedOptimizer (``_build_model_and_main_param_groups``)
# lists a parameter on a rank only if that rank's bucket shard intersects it,
# and then holds ``model_param.detach().view(-1)[start:end]`` as the shard and,
# for bf16, an fp32 clone of that slice as the master. The fakes below build
# exactly that: one owned slice of the first parameter, nothing of the second.

_OWNED = "decoder.layers.0.mlp.lora_A.weight"
_FOREIGN = "decoder.layers.1.mlp.lora_B.weight"
_SLICE = (2, 9)


def _sharded_adapters(dtype):
    generator = torch.Generator().manual_seed(7)
    return {
        _OWNED: torch.nn.Parameter(torch.randn(4, 3, generator=generator).to(dtype)),
        _FOREIGN: torch.nn.Parameter(torch.randn(3, 4, generator=generator).to(dtype)),
    }


def _owned_shard(parameters):
    start, end = _SLICE
    return parameters[_OWNED].detach().view(-1)[start:end]


def _hybrid_owning_a_slice(parameters, master=None):
    """Precision-aware Hybrid: no direct master, ``param_to_fp32_param`` keyed by the shard."""
    shard = _owned_shard(parameters)
    optimizer = SimpleNamespace(
        model_float16_groups=[[parameters[_OWNED]]],
        shard_float16_groups=[[shard]],
        shard_fp32_from_float16_groups=[[None]],
        optimizer=SimpleNamespace(
            param_to_fp32_param={shard: shard.clone().float() if master is None else master}
        ),
    )
    return optimizer, shard


def test_hybrid_shard_checks_only_the_owned_slice(helpers):
    parameters = _sharded_adapters(torch.bfloat16)
    optimizer, shard = _hybrid_owning_a_slice(parameters)
    records = helpers["_adapter_master_records"](parameters, optimizer)
    assert [record["key"] for record in records] == [_OWNED]
    master = optimizer.optimizer.param_to_fp32_param[shard]
    assert records[0]["digest"] == _tensor_digest_helper(master)


def test_hybrid_shard_with_stale_master_values_fails(helpers):
    parameters = _sharded_adapters(torch.bfloat16)
    start, end = _SLICE
    stale = torch.randn(end - start, generator=torch.Generator().manual_seed(99))
    optimizer, _ = _hybrid_owning_a_slice(parameters, master=stale)
    with pytest.raises(AdapterInitError, match="does not hold the loaded values"):
        helpers["_adapter_master_records"](parameters, optimizer)


def test_a_rank_without_any_adapter_master_fails(helpers):
    # This rank's bucket shards hold masters, just none for an adapter
    # parameter; skipping would leave the receipt without evidence.
    parameters = _sharded_adapters(torch.bfloat16)
    other = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    shard = other.detach().view(-1)[:2]
    optimizer = SimpleNamespace(
        model_float16_groups=[[other]], shard_float16_groups=[[shard]],
        shard_fp32_from_float16_groups=[[shard.clone().float()]],
    )
    with pytest.raises(AdapterInitError, match="no adapter parameter has an fp32 master on this rank"):
        helpers["_adapter_master_records"](parameters, optimizer)


def test_plain_bf16_shard_master_passes(helpers):
    parameters = _sharded_adapters(torch.bfloat16)
    shard = _owned_shard(parameters)
    master = shard.clone().float()
    optimizer = SimpleNamespace(
        model_float16_groups=[[parameters[_OWNED]]],
        shard_float16_groups=[[shard]],
        shard_fp32_from_float16_groups=[[master]],
    )
    records = helpers["_adapter_master_records"](parameters, optimizer)
    assert records == [{"key": _OWNED, "digest": _tensor_digest_helper(master)}]


def test_native_fp32_shard_view_is_the_master(helpers):
    parameters = _sharded_adapters(torch.float32)
    shard = _owned_shard(parameters)
    optimizer = SimpleNamespace(model_fp32_groups=[[parameters[_OWNED]]], shard_fp32_groups=[[shard]])
    records = helpers["_adapter_master_records"](parameters, optimizer)
    assert records == [{"key": _OWNED, "digest": _tensor_digest_helper(shard)}]


def _hybrid_offloading_fp32(parameters, cpu_copy):
    """Hybrid with offload: a native fp32 shard is stepped through its CPU copy.

    ``_get_sub_optimizer_param_groups`` (hybrid_optimizer.py:342-352) clones an
    offloaded shard to CPU and records it in ``gpu_params_map_cpu_copy``; fp32
    shards skip ``param_to_fp32_param``, and the step copies the CPU copy back
    over the GPU shard, so the CPU copy is the master.
    """
    shard = _owned_shard(parameters)
    optimizer = SimpleNamespace(
        model_fp32_groups=[[parameters[_OWNED]]],
        shard_fp32_groups=[[shard]],
        optimizer=SimpleNamespace(param_to_fp32_param={}, gpu_params_map_cpu_copy={shard: cpu_copy(shard)}),
    )
    return optimizer, shard


def test_hybrid_offloaded_fp32_shard_is_checked_through_its_cpu_copy(helpers):
    parameters = _sharded_adapters(torch.float32)
    optimizer, shard = _hybrid_offloading_fp32(parameters, lambda shard: shard.detach().clone())
    cpu_copy = optimizer.optimizer.gpu_params_map_cpu_copy[shard]
    pairs = helpers["_optimizer_master_pairs"](optimizer)
    assert pairs[id(parameters[_OWNED])][0] is cpu_copy
    assert pairs[id(parameters[_OWNED])][1] is shard
    records = helpers["_adapter_master_records"](parameters, optimizer)
    assert records == [{"key": _OWNED, "digest": _tensor_digest_helper(cpu_copy)}]


def test_hybrid_offloaded_fp32_shard_with_a_stale_cpu_copy_fails(helpers):
    # An optimizer built before the adapter load keeps the CPU copy at the
    # random init, while the GPU shard holds the loaded values.
    parameters = _sharded_adapters(torch.float32)
    optimizer, _ = _hybrid_offloading_fp32(
        parameters, lambda shard: torch.randn(shard.numel(), generator=torch.Generator().manual_seed(99))
    )
    with pytest.raises(AdapterInitError, match="does not hold the loaded values"):
        helpers["_adapter_master_records"](parameters, optimizer)


def test_a_shard_that_is_not_a_view_of_the_live_parameter_fails(helpers):
    # If the parameter's storage were swapped after the optimizer was built,
    # the shard and a stale master would agree with each other and the check
    # would pass on random values; the shard must lie inside the live tensor.
    parameters = _sharded_adapters(torch.bfloat16)
    start, end = _SLICE
    detached = parameters[_OWNED].detach().clone().view(-1)[start:end]
    optimizer = SimpleNamespace(
        model_float16_groups=[[parameters[_OWNED]]],
        shard_float16_groups=[[detached]],
        shard_fp32_from_float16_groups=[[detached.clone().float()]],
    )
    with pytest.raises(AdapterInitError, match="not a view of the live parameter"):
        helpers["_adapter_master_records"](parameters, optimizer)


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
# fp32 master copies: shards inside a shared DDP param buffer
# ---------------------------------------------------------------------------
#
# Megatron's DDP points every parameter's ``.data`` into one contiguous param
# buffer, so parameters share a storage and all but the first sit at a
# non-zero ``storage_offset()``. ``_live_slice`` must locate a shard relative
# to its own parameter and refuse one that runs into a neighbour.


def _buffer_adapters():
    """Three bf16 adapters laid out back to back in one buffer: 12, 12, 6 elements."""
    buffer = torch.randn(30, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    shapes = {"a.first": (4, 3), "b.second": (3, 4), "c.third": (2, 3)}
    parameters, start = {}, 0
    for name, shape in shapes.items():
        parameter = torch.nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
        size = shape[0] * shape[1]
        parameter.data = buffer[start : start + size].view(shape)
        parameters[name] = parameter
        start += size
    return buffer, parameters


def _bf16_optimizer_over(parameter, shard):
    return SimpleNamespace(
        model_float16_groups=[[parameter]],
        shard_float16_groups=[[shard]],
        shard_fp32_from_float16_groups=[[shard.clone().float()]],
    )


def test_a_shard_of_a_parameter_at_a_buffer_offset_passes(helpers):
    buffer, parameters = _buffer_adapters()
    second = parameters["b.second"]
    assert second.storage_offset() == 12
    shard = buffer[14:21]
    optimizer = _bf16_optimizer_over(second, shard)
    assert torch.equal(helpers["_live_slice"](shard, second), second.detach().view(-1)[2:9])
    records = helpers["_adapter_master_records"](parameters, optimizer)
    master = optimizer.shard_fp32_from_float16_groups[0][0]
    assert records == [{"key": "b.second", "digest": _tensor_digest_helper(master)}]


@pytest.mark.parametrize("span", [(20, 27), (10, 14)], ids=["into the next parameter", "from the previous parameter"])
def test_a_shard_reaching_into_a_neighbouring_parameter_fails(helpers, span):
    buffer, parameters = _buffer_adapters()
    shard = buffer[span[0] : span[1]]
    assert helpers["_live_slice"](shard, parameters["b.second"]) is None
    with pytest.raises(AdapterInitError, match="not a view of the live parameter"):
        helpers["_adapter_master_records"](parameters, _bf16_optimizer_over(parameters["b.second"], shard))


def _non_contiguous_case():
    buffer = torch.arange(12, dtype=torch.bfloat16)
    parameter = torch.nn.Parameter(torch.empty(3, 4, dtype=torch.bfloat16))
    parameter.data = buffer.view(4, 3).t()
    return buffer[0:4], parameter


def _contiguous_parameter():
    return torch.nn.Parameter(torch.arange(12, dtype=torch.bfloat16).view(3, 4))


@pytest.mark.parametrize(
    "case",
    [
        "parameter not contiguous",
        "shard not 1-D",
        "shard stride not 1",
        "shard in another storage",
        "shard dtype differs",
        "shard not a tensor",
        "shard empty",
    ],
)
def test_live_slice_rejects(helpers, case):
    if case == "parameter not contiguous":
        shard, parameter = _non_contiguous_case()
    else:
        parameter = _contiguous_parameter()
        flat = parameter.detach().view(-1)
        shard = {
            # One element, so the stride check alone would not catch it.
            "shard not 1-D": parameter.detach()[0:1, 0:1],
            "shard stride not 1": flat[0:6:2],
            "shard in another storage": flat.clone()[0:4],
            # Same storage and element size, so only the dtype check stops it.
            "shard dtype differs": flat[0:4].view(torch.int16),
            "shard not a tensor": [0.0, 1.0],
            # Megatron never builds one (distrib_optimizer.py:152), and an
            # empty master would match it vacuously.
            "shard empty": flat[3:3],
        }[case]
    assert helpers["_live_slice"](shard, parameter) is None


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
    masters from the loaded adapter; verify on hardware that every rank passes
    with the distributed optimizer, that rank 0's digests match the same
    slices of the package tensors, and that a deliberately re-initialized
    adapter fails."""


# ---------------------------------------------------------------------------
# Marked as needing real hardware
# ---------------------------------------------------------------------------


@pytest.mark.skip(reason="needs a real PeftModel checkpoint and GPU")
def test_save_checkpoint_writes_adapter_layout_beside_the_adapter():
    """`_write_adapter_layout` must land `adapter_layout.json` in the checkpoint
    root on rank 0 only; verify the file exists, `read_layout` round-trips, and
    `actual_adapter_layout` reads the live Megatron process group."""
