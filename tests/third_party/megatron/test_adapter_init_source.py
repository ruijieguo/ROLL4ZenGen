"""Tests for the provider-side adapter initialization in ``model_providers``.

The Megatron branch of ``model_providers`` cannot be imported here (no megatron
core, no transformer engine, no peft), so these tests pin the parts that do not
need a real build: path resolution, layout gathering against a stub ``mpu``, and
the failure message. The staged loader itself is written against the
``PeftModel`` interface; a two-rank Gloo test drives the same orchestration
steps (layout check, shard check, load, read-back, collective agreement) on a
fake model, which is what can run on CPU.
"""
import inspect
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


# The provider module imports peft, ray and megatron at module scope; those are
# not installed on every machine that runs the CPU tests. Skip rather than fail
# when the real environment is absent, and let the module define the stub-backed
# checks only when it imports.
try:
    from roll.models import model_providers
    from roll.utils.adapter_init import (
        AdapterInitError,
        build_adapter_layout,
        layout_digest,
        write_layout,
    )
except Exception as exc:  # pragma: no cover - environment dependent
    pytest.skip(f"model_providers is not importable here: {exc}", allow_module_level=True)


def _layout(**overrides):
    arguments = dict(
        roll_commit=model_providers._resolve_roll_commit(),
        mcore_adapter_version=model_providers._resolve_mcore_adapter_version(),
        base_config_sha256="1" * 64,
        base_weights_digest="2" * 64,
        tokenizer_files={"tokenizer.json": "3" * 64},
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        pipeline_layer_ranges=[[0, 23]],
        context_parallel_size=1,
        expert_parallel_size=8,
        expert_tensor_parallel_size=1,
        experts_per_rank=16,
        rank_expert_ranges={0: [0, 15], 1: [16, 31]},
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.0,
        target_modules=["layers.{}.self_attention.linear_qkv", "layers.{}.mlp.linear_fc1"],
        hyperconnection_targets=["input_mix_weight_down"],
    )
    arguments.update(overrides)
    return build_adapter_layout(**arguments)


# --- path resolution -------------------------------------------------------


def test_package_shape_uses_default_inside_the_package(tmp_path):
    package = tmp_path / "inits" / "abcd1234"
    (package / "default").mkdir(parents=True)
    write_layout(package / "adapter_layout.json", _layout())

    layout_path, shard_dir, package_dir = model_providers.resolve_adapter_init_paths(str(package))

    assert layout_path == str(package / "adapter_layout.json")
    assert shard_dir == str(package / "default")
    assert package_dir == str(package)


def test_default_dir_spelling_resolves_to_its_package(tmp_path):
    package = tmp_path / "inits" / "abcd1234"
    (package / "default").mkdir(parents=True)
    write_layout(package / "adapter_layout.json", _layout())

    layout_path, shard_dir, package_dir = model_providers.resolve_adapter_init_paths(str(package / "default"))

    assert shard_dir == str(package / "default")
    assert package_dir == str(package)
    assert layout_path == str(package / "adapter_layout.json")


def test_flat_adapter_directory_with_a_manifest_is_accepted(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    write_layout(adapter / "adapter_layout.json", _layout())

    layout_path, shard_dir, package_dir = model_providers.resolve_adapter_init_paths(str(adapter))

    assert (layout_path, shard_dir, package_dir) == (
        str(adapter / "adapter_layout.json"),
        str(adapter),
        str(adapter),
    )


def test_checkpoint_without_manifest_is_refused(tmp_path):
    package = tmp_path / "checkpoint-1" / "default"
    package.mkdir(parents=True)

    with pytest.raises(AdapterInitError) as caught:
        model_providers.resolve_adapter_init_paths(str(package))

    assert str(package) in str(caught.value)
    assert "manifest" in str(caught.value)


# --- layout gathering ------------------------------------------------------


def _stub_mpu(monkeypatch, **sizes):
    """Point the provider's ``megatron.core.mpu`` at fixed parallel sizes."""
    from megatron.core import mpu

    mapping = {
        "get_tensor_model_parallel_world_size": ("tensor_parallel_size", 1),
        "get_pipeline_model_parallel_world_size": ("pipeline_parallel_size", 1),
        "get_context_parallel_world_size": ("context_parallel_size", 1),
        "get_expert_model_parallel_world_size": ("expert_parallel_size", 8),
        "get_expert_tensor_parallel_world_size": ("expert_tensor_parallel_size", 1),
    }
    for function, (key, default) in mapping.items():
        monkeypatch.setattr(mpu, function, lambda value=sizes.get(key, default): value)


def _fake_peft_model(modules):
    """A model whose ``named_modules`` reveals LoRA-bearing modules."""
    root = torch.nn.Module()
    for module_name in modules:
        parent = root
        parts = module_name.split(".")
        for part in parts[:-1]:
            if not hasattr(parent, part):
                setattr(parent, part, torch.nn.Module())
            parent = getattr(parent, part)
        leaf = torch.nn.Module()
        leaf.lora_A = {"default": torch.nn.Linear(2, 2, bias=False)}
        setattr(parent, parts[-1], leaf)
    return root


def _base_model_dir(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type": "qwen4_exp"}\n')
    (base / "tokenizer.json").write_text("{}\n")
    return base


def test_actual_layout_reads_resolved_sizes_and_lora_fields(tmp_path, monkeypatch):
    _stub_mpu(monkeypatch, pipeline_parallel_size=2, expert_parallel_size=4)
    base = _base_model_dir(tmp_path)
    modules = [
        "decoder.layers.0.self_attention.linear_qkv",
        "decoder.layers.1.self_attention.linear_qkv",
        "decoder.layers.0.attn_hyper_connection.input_mix_weight_down",
    ]
    model = _fake_peft_model(modules)
    model_args = SimpleNamespace(
        model_name_or_path=str(base),
        base_weights_digest="a" * 64,
        lora_rank=64,
        lora_alpha=128,
        lora_dropout=0.0,
    )
    config = SimpleNamespace(num_layers=24, num_moe_experts=64)

    layout = model_providers.actual_adapter_layout(config, model, model_args)

    parallel = layout["parallel"]
    assert parallel["pp"] == 2
    assert parallel["pipeline_layer_ranges"] == [[0, 11], [12, 23]]
    assert parallel["ep"] == 4
    assert parallel["experts_per_rank"] == 16
    assert parallel["rank_expert_ranges"] == {"0": [0, 15], "1": [16, 31], "2": [32, 47], "3": [48, 63]}
    assert layout["base"]["weights_digest"] == "a" * 64
    assert layout["base"]["config_sha256"] != "1" * 64
    assert layout["tokenizer"]["files"] == {"tokenizer.json": model_providers._compute_file_sha256(
        base / "tokenizer.json")}
    assert layout["peft"]["target_modules"] == [
        "attn_hyper_connection.input_mix_weight_down",
        "self_attention.linear_qkv",
    ]
    assert layout["peft"]["hyperconnection_targets"] == ["attn_hyper_connection.input_mix_weight_down"]


def test_actual_layout_leaves_base_digest_null_when_not_supplied(tmp_path, monkeypatch):
    _stub_mpu(monkeypatch)
    base = _base_model_dir(tmp_path)
    model = _fake_peft_model(["decoder.layers.0.self_attention.linear_qkv"])
    model_args = SimpleNamespace(
        model_name_or_path=str(base), base_weights_digest=None, lora_rank=8, lora_alpha=16, lora_dropout=0.0
    )

    layout = model_providers.actual_adapter_layout(SimpleNamespace(num_layers=24, num_moe_experts=64), model, model_args)

    assert layout["base"]["weights_digest"] is None


# --- build identity: strict on the load side, lenient when saving ----------


def _layout_model_args(tmp_path):
    return SimpleNamespace(
        model_name_or_path=str(_base_model_dir(tmp_path)),
        base_weights_digest="a" * 64,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.0,
    )


def test_unresolved_commit_falls_back_to_unknown_when_saving(monkeypatch):
    def _no_commit(*_args, **_kwargs):
        raise OSError("no git here")

    monkeypatch.delenv("ROLL_COMMIT", raising=False)
    monkeypatch.setattr(model_providers.subprocess, "run", _no_commit)

    assert model_providers._resolve_roll_commit() == "unknown"


def test_unresolved_commit_raises_when_checking_an_init_load(monkeypatch):
    def _no_commit(*_args, **_kwargs):
        raise OSError("no git here")

    monkeypatch.delenv("ROLL_COMMIT", raising=False)
    monkeypatch.setattr(model_providers.subprocess, "run", _no_commit)

    with pytest.raises(AdapterInitError) as caught:
        model_providers._resolve_roll_commit(strict=True)

    message = str(caught.value)
    assert "ROLL_COMMIT" in message
    assert "git rev-parse" in message


def test_unresolved_version_falls_back_to_unknown_when_saving():
    assert model_providers._unresolved_build_identity("mcore_adapter/pyproject.toml", strict=False) == "unknown"


def test_unresolved_version_raises_when_checking_an_init_load(tmp_path, monkeypatch):
    _stub_mpu(monkeypatch)
    model = _fake_peft_model(["decoder.layers.0.self_attention.linear_qkv"])
    monkeypatch.setattr(
        model_providers,
        "_resolve_mcore_adapter_version",
        lambda strict=False: model_providers._unresolved_build_identity("mcore_adapter/pyproject.toml", strict),
    )

    with pytest.raises(AdapterInitError) as caught:
        model_providers.actual_adapter_layout(
            SimpleNamespace(num_layers=24, num_moe_experts=64),
            model,
            _layout_model_args(tmp_path),
            strict_build_identity=True,
        )

    assert "mcore_adapter/pyproject.toml" in str(caught.value)


def test_layout_strictness_is_opt_in(tmp_path, monkeypatch):
    _stub_mpu(monkeypatch)
    model = _fake_peft_model(["decoder.layers.0.self_attention.linear_qkv"])
    monkeypatch.setattr(
        model_providers,
        "_resolve_mcore_adapter_version",
        lambda strict=False: model_providers._unresolved_build_identity("mcore_adapter/pyproject.toml", strict),
    )

    layout = model_providers.actual_adapter_layout(
        SimpleNamespace(num_layers=24, num_moe_experts=64), model, _layout_model_args(tmp_path)
    )

    assert layout["build"]["mcore_adapter_version"] == "unknown"


# --- adapter init needs LoRA targets ---------------------------------------


def test_adapter_init_without_lora_targets_is_refused():
    model_args = SimpleNamespace(adapter_name_or_path="/some/inits/abcd", lora_target=None)

    with pytest.raises(AdapterInitError) as caught:
        model_providers._require_lora_targets_for_adapter_init(model_args, True)

    message = str(caught.value)
    assert "LoRA targets" in message
    assert "adapter_name_or_path" in message
    assert "configuration.lora_target" in message
    assert "/some/inits/abcd" not in message


def test_adapter_init_accepts_configured_lora_targets():
    model_args = SimpleNamespace(adapter_name_or_path="/some/inits/abcd", lora_target=["linear_qkv"])

    model_providers._require_lora_targets_for_adapter_init(model_args, True)


def test_adapter_init_gate_ignores_non_trainable_and_baseline_runs():
    no_targets = SimpleNamespace(adapter_name_or_path="/some/inits/abcd", lora_target=None)
    no_adapter = SimpleNamespace(adapter_name_or_path=None, lora_target=None)

    model_providers._require_lora_targets_for_adapter_init(no_targets, False)
    model_providers._require_lora_targets_for_adapter_init(no_adapter, True)


def test_load_path_asks_for_the_strict_build_identity():
    """The init load must not accept an unresolvable build identity."""
    source = inspect.getsource(model_providers.load_adapter_into_model)

    assert "strict_build_identity=True" in source
    assert "actual_adapter_layout(" in source


# --- failure message -------------------------------------------------------


def test_failure_message_keeps_the_first_three_ranks_and_counts_the_rest():
    errors = [f"rank {rank}: boom {rank}" for rank in range(5)]

    message = model_providers.describe_adapter_init_failures(errors)

    assert "rank 0: boom 0" in message
    assert "rank 1: boom 1" in message
    assert "rank 2: boom 2" in message
    assert "rank 3" not in message
    assert "5 ranks" in message


def test_failure_message_quotes_every_rank_when_few():
    message = model_providers.describe_adapter_init_failures(["rank 0: only"])
    assert message == "adapter initialization failed: rank 0: only"


# --- load orchestration on two Gloo ranks ----------------------------------
#
# ``load_adapter_into_model`` itself does not touch megatron beyond the layout
# gathering, which is patched here to return the manifest the test wrote. What
# this exercises is the part that matters for correctness: structural check of
# the shard, load through the model, read-back comparison, collective agreement,
# and the receipt written by rank 0.


class _FakePeft(torch.nn.Module):
    """Just enough of a ``PeftModel`` for the loader: one adapter, a value dict."""

    def __init__(self):
        super().__init__()
        self.peft_config = {"default": object()}
        self._value = torch.zeros(4)

    def load_state_dict(self, state_dict, strict=True):
        # ``torch.nn.Module.__setattr__`` would refuse to rebind the buffer this
        # way, so go through ``object`` to model the value the loader reads back.
        object.__setattr__(self, "_value", state_dict["default"]["model"]["k1"].clone())
        return [], []

    def adapter_state(self):
        return {"k1": self._value.clone()}


def _fake_virtual_model():
    peft = _FakePeft()
    return SimpleNamespace(models=[peft], load_state_dict=peft.load_state_dict)


def _run_two_rank_loader(rank, world_size, rendezvous, package, receipt, bad_rank, status_dir):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    try:
        expected_layout = model_providers.read_layout(os.path.join(package, "adapter_layout.json"))
        shard = {"k1": torch.arange(4, dtype=torch.float32)}
        if rank == bad_rank:
            shard["k1_unexpected"] = torch.zeros(1)

        model_providers._load_checkpoint_state = lambda _directory: {"model": shard}
        model_providers.actual_adapter_layout = lambda *_args, **_kwargs: expected_layout
        model_providers._adapter_state = lambda peft_model, _name: peft_model.adapter_state()
        model_providers.load_adapter_state = lambda peft_model, values, name: peft_model.load_state_dict(
            {name: {"model": values}}
        )

        model = _fake_virtual_model()
        model_args = SimpleNamespace(adapter_name_or_path=package, init_receipt_path=receipt)
        try:
            state = model_providers.load_adapter_into_model(model, model_args, None)
        except AdapterInitError as error:
            status = f"failed: {error}"
        else:
            status = f"ok: {sorted(state)}"
        Path(status_dir, f"rank-{rank}.txt").write_text(status)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _spawn_loaders(tmp_path, bad_rank):
    package = tmp_path / "inits" / "pkg"
    (package / "default").mkdir(parents=True)
    write_layout(package / "adapter_layout.json", _layout())
    receipt = tmp_path / "init_receipt.json"
    status_dir = tmp_path / "status"
    status_dir.mkdir()
    mp.spawn(
        _run_two_rank_loader,
        args=(2, str(tmp_path / "rdzv"), str(package), str(receipt), bad_rank, str(status_dir)),
        nprocs=2,
        join=True,
    )
    return receipt, status_dir


def test_two_ranks_agree_and_rank_zero_writes_the_receipt(tmp_path):
    receipt, status_dir = _spawn_loaders(tmp_path, bad_rank=None)

    from roll.utils.adapter_init import read_init_receipt

    for rank in (0, 1):
        assert Path(status_dir, f"rank-{rank}.txt").read_text().startswith("ok:")
    payload = read_init_receipt(receipt)
    assert payload["adapter_path"] == str(tmp_path / "inits" / "pkg")
    assert payload["layout_manifest_sha256"] == layout_digest(
        model_providers.read_layout(tmp_path / "inits" / "pkg" / "adapter_layout.json")
    )
    assert [record["rank"] for record in payload["rank_records"]] == [0, 1]
    assert {record["keys_loaded"] for record in payload["rank_records"]} == {1}
    assert payload["optimizer_masters"] is None
    assert payload["vllm_admission"] is None


def test_one_bad_rank_fails_both_and_writes_no_receipt(tmp_path):
    receipt, status_dir = _spawn_loaders(tmp_path, bad_rank=1)

    for rank in (0, 1):
        text = Path(status_dir, f"rank-{rank}.txt").read_text()
        assert text.startswith("failed:")
        assert "rank 1" in text
    assert not receipt.exists()

