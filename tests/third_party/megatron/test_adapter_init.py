"""Tests for roll/utils/adapter_init.py.

The pure tests need only CPU torch. The collective tests spawn two Gloo ranks
with ``mp.spawn`` and a file:// rendezvous, matching
``test_strategy_checkpoint_collective_errors.py``.
"""
import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from roll.utils.adapter_init import (
    INIT_EXIT,
    AdapterInitError,
    _canonical_json_digest,
    _compute_file_sha256,
    _compute_state_digest,
    _compute_tensor_digest,
    agree_on_errors,
    build_adapter_layout,
    compare_adapter_states,
    compare_layouts,
    layout_digest,
    read_init_receipt,
    read_layout,
    require_base_digest,
    write_init_receipt,
    write_layout,
)


def _receipt(path, **overrides):
    kwargs = dict(
        adapter_path=path / "default",
        layout_manifest_sha256="a" * 64,
        rank_records=[{"rank": 0, "keys_loaded": 12, "state_digest": "b" * 64}],
        optimizer_masters=[{"key": "adapter.layers.0.weight", "digest": "c" * 64}],
        vllm_admission=None,
    )
    kwargs.update(overrides)
    return write_init_receipt(path / "init_receipt.json", **kwargs)


# --- digests ---------------------------------------------------------------


def test_tensor_digest_distinguishes_dtype_and_value():
    values = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert _compute_tensor_digest(values) == _compute_tensor_digest(values.clone())
    assert _compute_tensor_digest(values) != _compute_tensor_digest(values.bfloat16())
    assert _compute_tensor_digest(values) != _compute_tensor_digest(values + 1)


def test_tensor_digest_hashes_bf16_bytes_and_layout_order():
    # bf16 has no numpy dtype, so the uint8 view is what keeps this working.
    pattern = torch.tensor([[1.0, -2.0], [3.0, 0.5]], dtype=torch.bfloat16)
    assert _compute_tensor_digest(pattern) == _compute_tensor_digest(pattern.clone())
    # Shapes are part of the identity even when the byte counts agree.
    assert _compute_tensor_digest(torch.zeros(2, 2)) != _compute_tensor_digest(torch.zeros(4))
    # A transposed view digests as its contiguous values, not its strides.
    assert _compute_tensor_digest(pattern.t()) == _compute_tensor_digest(pattern.t().contiguous())


def test_tensor_digest_rejects_non_tensor():
    with pytest.raises(AdapterInitError):
        _compute_tensor_digest([1.0, 2.0])


def test_state_digest_is_key_order_independent():
    a = torch.arange(4, dtype=torch.float32)
    b = torch.arange(4, 6, dtype=torch.float32)
    assert _compute_state_digest({"x": a, "y": b}) == _compute_state_digest({"y": b.clone(), "x": a.clone()})
    assert _compute_state_digest({"x": a, "y": b}) != _compute_state_digest({"x": a, "y": a})
    # Keys are part of the identity, not just the values.
    assert _compute_state_digest({"x": a, "y": b}) != _compute_state_digest({"u": a, "v": b})


def test_file_sha256_matches_hashlib_and_names_missing_path(tmp_path):
    import hashlib

    payload = b"roll adapter shard" * 1000
    target = tmp_path / "rank-0.pt"
    target.write_bytes(payload)
    assert _compute_file_sha256(target) == hashlib.sha256(payload).hexdigest()
    with pytest.raises(AdapterInitError) as caught:
        _compute_file_sha256(tmp_path / "absent.pt")
    assert "absent.pt" in str(caught.value)


def test_canonical_json_digest_ignores_key_order():
    assert _canonical_json_digest({"a": 1, "b": [2, 3]}) == _canonical_json_digest({"b": [2, 3], "a": 1})
    assert _canonical_json_digest({"a": 1}) != _canonical_json_digest({"a": 2})
    with pytest.raises(AdapterInitError):
        _canonical_json_digest({"a": float("nan")})


# --- adapter state comparison ---------------------------------------------


def test_compare_adapter_states_reports_all_three_kinds():
    expected = {"a": torch.zeros(2, 2), "b": torch.zeros(3), "c": torch.zeros(1)}
    actual = {"a": torch.zeros(2, 2), "b": torch.zeros(4), "d": torch.zeros(1)}
    missing, unexpected, mismatched = compare_adapter_states(expected, actual)
    assert missing == ["c"]
    assert unexpected == ["d"]
    assert mismatched == ["b"]


def test_compare_adapter_states_treats_non_tensor_actual_as_shape_mismatch():
    # Same rule as megatron_strategy: a loaded value that is not a tensor, or
    # whose shape differs, is a mismatch; an expected non-tensor is not.
    missing, unexpected, mismatched = compare_adapter_states({"a": torch.zeros(1)}, {"a": 1})
    assert (missing, unexpected, mismatched) == ([], [], ["a"])


def test_compare_adapter_states_clean_when_equal():
    state = {"a": torch.zeros(2, 2), "b": torch.zeros(3)}
    assert compare_adapter_states(state, dict(state)) == ([], [], [])


# --- receipt ---------------------------------------------------------------


def test_init_exit_is_fixed():
    assert INIT_EXIT == 65


def test_receipt_round_trips(tmp_path):
    written = _receipt(tmp_path)
    assert written["schema"] == "roll_adapter_init_receipt.v1"
    assert read_init_receipt(tmp_path / "init_receipt.json") == written
    assert json.loads((tmp_path / "init_receipt.json").read_text()) == written


def test_receipt_records_missing_items_as_null(tmp_path):
    _receipt(tmp_path, layout_manifest_sha256=None, rank_records=None, vllm_admission=None)
    stored = json.loads((tmp_path / "init_receipt.json").read_text())
    assert set(stored) == {
        "schema",
        "adapter_path",
        "layout_manifest_sha256",
        "rank_records",
        "optimizer_masters",
        "vllm_admission",
    }
    assert stored["layout_manifest_sha256"] is None
    assert stored["rank_records"] is None
    assert stored["vllm_admission"] is None


def test_receipt_keeps_vllm_admission_and_orders_records(tmp_path):
    written = _receipt(
        tmp_path,
        rank_records=[
            {"rank": 1, "keys_loaded": 4, "state_digest": "1" * 64},
            {"rank": 0, "keys_loaded": 4, "state_digest": "0" * 64},
        ],
        optimizer_masters=[{"key": "z", "digest": "9" * 64}, {"key": "a", "digest": "8" * 64}],
        vllm_admission={"adapter_name": "default", "tensor_count": 336},
    )
    assert [record["rank"] for record in written["rank_records"]] == [0, 1]
    assert [record["key"] for record in written["optimizer_masters"]] == ["a", "z"]
    assert written["vllm_admission"] == {"adapter_name": "default", "tensor_count": 336}


def test_receipt_rejects_malformed_records(tmp_path):
    with pytest.raises(AdapterInitError):
        _receipt(tmp_path, rank_records=[{"rank": 0, "keys_loaded": 1}])
    with pytest.raises(AdapterInitError):
        _receipt(tmp_path, rank_records=[{"rank": 0, "keys_loaded": -1, "state_digest": "x"}])
    with pytest.raises(AdapterInitError):
        _receipt(tmp_path, vllm_admission={"adapter_name": "default"})


def test_read_receipt_errors_name_only_the_path(tmp_path):
    path = tmp_path / "init_receipt.json"
    with pytest.raises(AdapterInitError) as caught:
        read_init_receipt(path)
    assert str(caught.value).endswith(str(path))
    path.write_text("{not json")
    with pytest.raises(AdapterInitError) as caught:
        read_init_receipt(path)
    assert str(caught.value).endswith(str(path))


def test_read_receipt_rejects_other_schema(tmp_path):
    path = tmp_path / "init_receipt.json"
    _receipt(tmp_path)
    stored = json.loads(path.read_text())
    stored["schema"] = "something-else.v9"
    path.write_text(json.dumps(stored))
    with pytest.raises(AdapterInitError) as caught:
        read_init_receipt(path)
    assert "schema" in str(caught.value)


# --- layout ----------------------------------------------------------------


def _layout(**overrides):
    arguments = dict(
        roll_commit="0" * 40,
        mcore_adapter_version="0.1.0",
        base_config_sha256="1" * 64,
        base_weights_digest="2" * 64,
        tokenizer_files={"tokenizer.json": "3" * 64, "vocab.json": "4" * 64},
        tensor_parallel_size=1,
        pipeline_parallel_size=2,
        pipeline_layer_ranges=[[0, 11], [12, 23]],
        context_parallel_size=1,
        expert_parallel_size=8,
        expert_tensor_parallel_size=1,
        experts_per_rank=16,
        rank_expert_ranges={0: [0, 15], 1: [16, 31]},
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.05,
        target_modules=["self_attn.q_proj", "self_attn.v_proj"],
        hyperconnection_targets=["input_mix_weight_down", "input_mix_weight_up"],
    )
    arguments.update(overrides)
    return build_adapter_layout(**arguments)


def test_layout_records_every_designed_field():
    layout = _layout()
    assert layout["schema"] == "roll_adapter_layout.v1"
    assert layout["build"] == {"roll_commit": "0" * 40, "mcore_adapter_version": "0.1.0"}
    assert layout["base"]["config_sha256"] == "1" * 64
    assert layout["tokenizer"]["files"]["vocab.json"] == "4" * 64
    parallel = layout["parallel"]
    assert (parallel["tp"], parallel["pp"], parallel["cp"], parallel["ep"]) == (1, 2, 1, 8)
    assert parallel["pipeline_layer_ranges"] == [[0, 11], [12, 23]]
    assert parallel["rank_expert_ranges"] == {"0": [0, 15], "1": [16, 31]}
    peft = layout["peft"]
    assert (peft["lora_rank"], peft["lora_alpha"], peft["dropout"]) == (64, 128, 0.05)
    assert peft["target_modules_digest"] == _canonical_json_digest(["self_attn.q_proj", "self_attn.v_proj"])
    assert peft["hyperconnection_targets"] == ["input_mix_weight_down", "input_mix_weight_up"]


def test_layout_accepts_missing_base_weights_digest():
    layout = _layout(base_weights_digest=None)
    assert layout["base"]["weights_digest"] is None


def test_layout_rejects_inconsistent_stage_count():
    with pytest.raises(AdapterInitError) as caught:
        _layout(pipeline_layer_ranges=[[0, 11]])
    assert "pipeline_parallel_size" in str(caught.value)


def test_layout_digest_ignores_key_order_and_round_trips(tmp_path):
    first = _layout()
    second = json.loads(json.dumps(first, sort_keys=True))
    assert layout_digest(first) == layout_digest(second)
    assert write_layout(tmp_path / "adapter_layout.json", first) == layout_digest(first)
    assert read_layout(tmp_path / "adapter_layout.json") == first


def test_layout_read_names_path_when_absent(tmp_path):
    with pytest.raises(AdapterInitError) as caught:
        read_layout(tmp_path / "adapter_layout.json")
    assert str(caught.value).endswith("adapter_layout.json")


def test_compare_layouts_is_empty_for_equal_layouts():
    assert compare_layouts(_layout(), _layout()) == []


def test_compare_layouts_names_nested_paths():
    actual = _layout(
        lora_rank=32,
        pipeline_layer_ranges=[[0, 11], [12, 25]],
        tokenizer_files={"tokenizer.json": "3" * 64},
        rank_expert_ranges={0: [0, 15], 1: [16, 31], 2: [32, 47]},
    )
    assert compare_layouts(_layout(), actual) == [
        "parallel.pipeline_layer_ranges[1][1]",
        "parallel.rank_expert_ranges[2]",
        "peft.lora_rank",
        "tokenizer.files.vocab.json",
    ]


def test_compare_layouts_skips_base_weights_digest_when_either_is_null():
    missing = _layout(base_weights_digest=None)
    assert compare_layouts(_layout(), missing) == []
    assert compare_layouts(missing, _layout()) == []
    # With both present it is compared again.
    assert compare_layouts(_layout(), _layout(base_weights_digest="9" * 64)) == ["base.weights_digest"]


def test_compare_layouts_reports_type_changes_and_extra_keys():
    actual = _layout()
    actual["build"]["extra"] = "x"
    actual["peft"]["lora_rank"] = "64"
    assert compare_layouts(_layout(), actual) == ["build.extra", "peft.lora_rank"]


def test_require_base_digest_accepts_equal_digests():
    assert require_base_digest(_layout(), _layout()) is None


def test_require_base_digest_rejects_null_in_either_layout():
    # compare_layouts lets a null through; the load path must not.
    package_missing = _layout(base_weights_digest=None)
    run_missing = _layout(base_weights_digest=None)
    assert compare_layouts(_layout(), package_missing) == []
    with pytest.raises(AdapterInitError) as caught:
        require_base_digest(package_missing, _layout())
    assert "base.weights_digest" in str(caught.value)
    assert "the package does not record it" in str(caught.value)
    with pytest.raises(AdapterInitError) as caught:
        require_base_digest(_layout(), run_missing)
    assert "base.weights_digest" in str(caught.value)
    assert "does not record it" in str(caught.value)


def test_require_base_digest_rejects_different_digests():
    with pytest.raises(AdapterInitError) as caught:
        require_base_digest(_layout(), _layout(base_weights_digest="9" * 64))
    message = str(caught.value)
    assert "base.weights_digest" in message
    assert "differs from the base this run uses" in message


def test_require_base_digest_rejects_layouts_without_the_field():
    layout = _layout()
    del layout["base"]["weights_digest"]
    with pytest.raises(AdapterInitError) as caught:
        require_base_digest(layout, _layout())
    assert "base.weights_digest" in str(caught.value)



# --- collectives -----------------------------------------------------------


def test_agree_on_errors_requires_a_process_group():
    assert not dist.is_initialized()
    with pytest.raises(AdapterInitError) as caught:
        agree_on_errors(None, {"rank": 0})
    assert "called without a process group" in str(caught.value)


def _collective_worker(rank, directory, mode):
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / "rendezvous").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        if mode == "one_rank_fails":
            # Rank 1 reports a failure; rank 0 succeeds. Both must see rank 1's
            # error, and both payload slots must survive the gather.
            local_error = AdapterInitError("shard unreadable") if rank == 1 else None
            errors, payloads = agree_on_errors(local_error, {"rank": rank, "keys": 4})
            assert errors == ["rank 1: AdapterInitError: shard unreadable"], errors
            assert payloads == [{"rank": 0, "keys": 4}, {"rank": 1, "keys": 4}], payloads
            # A second call must still line up: the first one left no rank behind.
            errors, payloads = agree_on_errors(None, rank)
            assert errors == [] and payloads == [0, 1], (errors, payloads)
        else:
            # Each rank compares its own layout against a shared reference and
            # reports its field paths; the union is what the caller fails on.
            reference = _layout()
            local_layout = _layout(lora_rank=32) if rank == 1 else _layout()
            differences = compare_layouts(reference, local_layout)
            message = ", ".join(differences)
            errors, payloads = agree_on_errors(None if not differences else message, differences)
            assert errors == ["rank 1: peft.lora_rank"], errors
            with pytest.raises(AdapterInitError):
                if errors:
                    raise AdapterInitError("layout mismatch: " + "; ".join(errors))
            collected = sorted({path for paths in payloads for path in paths})
            assert collected == ["peft.lora_rank"], collected
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")
@pytest.mark.parametrize("mode", ["one_rank_fails", "layout_differences"])
def test_collective_agreement_spans_both_ranks(tmp_path, mode):
    mp.spawn(_collective_worker, args=(str(tmp_path), mode), nprocs=2, join=True)
