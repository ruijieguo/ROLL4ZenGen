"""Loading a saved LoRA shard into a fresh adapter (the ``init`` start mode).

PEFT 0.12.0's ``set_peft_model_state_dict`` puts the adapter name into each key
with ``str.replace`` on the part after the LoRA container, which for LoRA is
``"weight"``. ``str.replace`` rewrites every occurrence, so a target whose own
name contains ``weight`` (the hyper-connection targets
``input_mix_weight_down``, ``input_mix_weight_up`` and ``block_inject_weight``)
ends up under a key the model does not have, and its value is dropped by the
non-strict load. These tests drive ``load_adapter_state``, the function
``load_adapter_into_model`` loads through, on a small CPU model with the same
module names; they need only torch and peft, except the last one, a single-rank
integration test that also needs ray and transformers and is skipped without them.

The tests assert what the new path must do, not that PEFT is broken, so they
run unchanged under any PEFT version. On PEFT 0.12.0 (the version ROLL pins)
``test_hyperconnection_lora_values_survive_loading`` fails when
``load_adapter_state`` is replaced by ``set_peft_model_state_dict``, which is
how it was confirmed red at b4dd132. A PEFT release without the ``str.replace``
would make that one test pass on the old code too.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from peft import LoraConfig, get_peft_model, get_peft_model_state_dict  # noqa: E402
from peft.utils import set_peft_model_state_dict  # noqa: E402
from torch import nn  # noqa: E402

from roll.utils.adapter_init import AdapterInitError, load_adapter_state  # noqa: E402


ADAPTER = "default"
HYPERCONNECTION = "decoder.hyper_connection_mixer.hc"
QKV = "decoder.layers.0.self_attention.linear_qkv"


class _ExtraStateLinear(nn.Linear):
    """An ``nn.Linear`` that carries ``_extra_state`` the way Transformer Engine layers do."""

    def __init__(self, source: nn.Linear, extra_bytes: int = 2):
        super().__init__(source.in_features, source.out_features, bias=source.bias is not None)
        self.load_state_dict(source.state_dict(), strict=False)
        # Real Transformer Engine layers save an empty uint8 tensor here
        # (``extra_bytes=0``); two bytes make it observable whether a value
        # reached ``set_extra_state``.
        self.extra = torch.zeros(extra_bytes, dtype=torch.uint8)

    def get_extra_state(self):
        return self.extra

    def set_extra_state(self, state):
        self.extra = state


class _Mixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_mix_weight_down = nn.Linear(8, 4, bias=False)
        self.input_mix_weight_up = nn.Linear(4, 8, bias=False)
        self.block_inject_weight = nn.Linear(8, 8, bias=False)


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_qkv = nn.Linear(8, 12, bias=False)
        self.linear_proj = nn.Linear(12, 8, bias=False)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention = _Attention()


class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.hyper_connection_mixer = nn.Module()
        self.hyper_connection_mixer.hc = _Mixer()
        self.layers = nn.ModuleList([_Layer()])


class _TinyGPT(nn.Module):
    """Module paths shaped like the Megatron model the provider builds."""

    def __init__(self):
        super().__init__()
        self.decoder = _Decoder()

    def state_dict_for_save_checkpoint(self):
        # Megatron's save-side state dict; ``PeftModel`` forwards the call here,
        # so the saved keys are relative to this module, as in ROLL.
        return self.state_dict()


def _build(targets, extra_state_on_qkv=False, extra_bytes=2, adapter_name=ADAPTER):
    torch.manual_seed(0)
    config = LoraConfig(r=2, lora_alpha=4, target_modules=list(targets))
    model = get_peft_model(_TinyGPT(), config, adapter_name=adapter_name)
    if extra_state_on_qkv:
        layer = model.base_model.model.decoder.layers[0].self_attention.linear_qkv
        for container in (layer.lora_A, layer.lora_B):
            container[adapter_name] = _ExtraStateLinear(container[adapter_name], extra_bytes)
    return model


def _saved_state(model, adapter_name=ADAPTER):
    """The shard shape the save side writes (``megatron_strategy.save_checkpoint``)."""
    return get_peft_model_state_dict(model, model.state_dict_for_save_checkpoint(), adapter_name)


def _trained_values(state):
    """Values a fresh adapter cannot hold by chance: one constant per key."""
    values = {}
    for index, (key, value) in enumerate(sorted(state.items())):
        fill = 0.125 * (index + 1) if value.is_floating_point() else index + 1
        values[key] = torch.full_like(value, fill)
    return values


def _assert_reads_back(model, expected, adapter_name=ADAPTER):
    loaded = _saved_state(model, adapter_name)
    assert sorted(loaded) == sorted(expected)
    changed = [key for key in sorted(expected) if not torch.equal(loaded[key], expected[key])]
    assert changed == []


ALL_TARGETS = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight", "linear_qkv", "linear_proj")


def test_hyperconnection_lora_values_survive_loading():
    """Values under ``weight``-named targets read back through ``load_adapter_state``.

    Never skipped: it checks the new path whatever the PEFT version. On PEFT
    0.12.0 it goes red when the old ``set_peft_model_state_dict`` is used.
    """
    model = _build(ALL_TARGETS, extra_state_on_qkv=True)
    shard = _trained_values(_saved_state(model))
    assert f"{HYPERCONNECTION}.input_mix_weight_down.lora_A.weight" in shard
    assert f"{QKV}.lora_A._extra_state" in shard

    load_adapter_state(model, shard, ADAPTER)

    _assert_reads_back(model, shard)


def test_targets_without_weight_in_the_name_load_as_peft_does():
    """Keys PEFT already mapped correctly, ``_extra_state`` included, land in the same place."""
    targets = ("linear_qkv", "linear_proj")
    by_peft = _build(targets, extra_state_on_qkv=True)
    by_roll = _build(targets, extra_state_on_qkv=True)
    shard = _trained_values(_saved_state(by_peft))

    set_peft_model_state_dict(by_peft.base_model.model, shard, ADAPTER)
    load_adapter_state(by_roll, shard, ADAPTER)

    peft_state = by_peft.state_dict()
    roll_state = by_roll.state_dict()
    assert sorted(roll_state) == sorted(peft_state)
    assert [key for key in sorted(peft_state) if not torch.equal(roll_state[key], peft_state[key])] == []
    qkv = by_roll.base_model.model.decoder.layers[0].self_attention.linear_qkv
    assert torch.equal(qkv.lora_A[ADAPTER].extra, shard[f"{QKV}.lora_A._extra_state"])
    _assert_reads_back(by_roll, shard)


def _snapshot(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _assert_unchanged(model, before):
    after = model.state_dict()
    assert sorted(after) == sorted(before)
    assert [key for key in sorted(before) if not torch.equal(after[key], before[key])] == []


def _refused(model, shard, adapter_name=ADAPTER):
    """Load, expect ``AdapterInitError``, and require that no value of the model moved."""
    before = _snapshot(model)
    with pytest.raises(AdapterInitError) as caught:
        load_adapter_state(model, shard, adapter_name)
    _assert_unchanged(model, before)
    return str(caught.value)


def test_a_key_the_model_does_not_have_is_refused_before_anything_is_copied():
    model = _build(ALL_TARGETS)
    shard = _trained_values(_saved_state(model))
    shard["decoder.layers.0.mlp.linear_fc1.lora_A.weight"] = torch.zeros(2, 8)

    assert "decoder.layers.0.mlp.linear_fc1.lora_A" in _refused(model, shard)


def test_a_key_missing_from_the_shard_is_refused_before_anything_is_copied():
    model = _build(ALL_TARGETS)
    shard = _trained_values(_saved_state(model))
    del shard[f"{HYPERCONNECTION}.block_inject_weight.lora_B.weight"]

    assert f"{HYPERCONNECTION}.block_inject_weight.lora_B" in _refused(model, shard)


def test_a_shape_mismatch_is_refused_before_anything_is_copied():
    model = _build(ALL_TARGETS)
    shard = _trained_values(_saved_state(model))
    key = f"{HYPERCONNECTION}.input_mix_weight_up.lora_A.weight"
    shard[key] = torch.ones(3, 4)

    message = _refused(model, shard)

    assert key in message
    assert "shape_or_type_mismatch" in message


def test_a_value_that_is_not_a_tensor_is_refused_before_anything_is_copied():
    model = _build(ALL_TARGETS)
    shard = _trained_values(_saved_state(model))
    key = f"{QKV}.lora_B.weight"
    shard[key] = shard[key].tolist()

    assert key in _refused(model, shard)


def test_a_model_without_the_named_adapter_is_refused():
    model = _build(ALL_TARGETS)

    assert "no adapter keys for 'other'" in _refused(model, {}, adapter_name="other")


def test_two_model_keys_that_map_to_one_saved_key_are_refused():
    """``x.lora_A.default.weight`` and ``x.modules_to_save.default.lora_A.weight`` both save as ``x.lora_A.weight``."""
    inner = nn.Module()
    inner.lora_A = nn.ModuleDict({ADAPTER: nn.Linear(2, 2, bias=False)})
    inner.modules_to_save = nn.ModuleDict({ADAPTER: nn.Module()})
    inner.modules_to_save[ADAPTER].lora_A = nn.Linear(2, 2, bias=False)
    target = nn.Module()
    target.x = inner
    model = nn.Module()
    model.base_model = nn.Module()
    model.base_model.model = target
    shard = {"x.lora_A.weight": torch.zeros(2, 2)}

    message = _refused(model, shard)

    assert "ambiguous" in message
    assert "x.lora_A.weight" in message


def test_a_mapped_key_the_model_drops_while_loading_is_reported():
    """A load pre-hook that swallows a value: the key comes back as missing after the load."""
    model = _build(ALL_TARGETS)
    shard = _trained_values(_saved_state(model))
    lora_a = model.base_model.model.decoder.hyper_connection_mixer.hc.input_mix_weight_down.lora_A[ADAPTER]

    def drop_weight(state_dict, prefix, *_args):
        state_dict.pop(prefix + "weight", None)

    lora_a._register_load_state_dict_pre_hook(drop_weight)

    with pytest.raises(AdapterInitError) as caught:
        load_adapter_state(model, shard, ADAPTER)

    assert f"{HYPERCONNECTION}.input_mix_weight_down.lora_A.{ADAPTER}.weight" in str(caught.value)


class _ExtraStateWithoutSetter(nn.Linear):
    """Saves ``_extra_state`` but cannot take it back, so torch reports the key as unexpected."""

    def get_extra_state(self):
        return torch.zeros(0, dtype=torch.uint8)


def test_a_mapped_key_the_model_does_not_consume_is_reported():
    model = _build(ALL_TARGETS)
    layer = model.base_model.model.decoder.layers[0].self_attention.linear_proj
    source = layer.lora_A[ADAPTER]
    replacement = _ExtraStateWithoutSetter(source.in_features, source.out_features, bias=False)
    replacement.load_state_dict(source.state_dict())
    layer.lora_A[ADAPTER] = replacement
    shard = _trained_values(_saved_state(model))

    with pytest.raises(AdapterInitError) as caught:
        load_adapter_state(model, shard, ADAPTER)

    assert "linear_proj.lora_A.default._extra_state" in str(caught.value)


def test_saved_key_names_match_the_peft_save_side_one_to_one():
    """Key names only: every key PEFT saves, ``_extra_state`` included, comes from exactly one model key.

    Values are not loaded here; the load tests above check them byte for byte.
    """
    from roll.utils.adapter_init import _saved_adapter_key

    model = _build(ALL_TARGETS, extra_state_on_qkv=True)
    saved = _saved_state(model)
    mapped = {}
    for model_key in model.base_model.model.state_dict():
        saved_key = _saved_adapter_key(model_key, ADAPTER)
        if saved_key is not None:
            assert saved_key not in mapped
            mapped[saved_key] = model_key

    assert sorted(mapped) == sorted(saved)
    assert mapped[f"{HYPERCONNECTION}.input_mix_weight_down.lora_A.weight"] == (
        f"{HYPERCONNECTION}.input_mix_weight_down.lora_A.{ADAPTER}.weight"
    )
    assert mapped[f"{QKV}.lora_B._extra_state"] == f"{QKV}.lora_B.{ADAPTER}._extra_state"
    assert _saved_adapter_key(f"{QKV}.base_layer.weight", ADAPTER) is None
    assert _saved_adapter_key("output_layer.modules_to_save.default.weight", ADAPTER) == "output_layer.weight"
    # ``lora_embedding_A/B`` are parameter dicts: the adapter name is the last segment.
    assert _saved_adapter_key("embedding.lora_embedding_A.default", ADAPTER) == "embedding.lora_embedding_A"


def test_only_peft_lora_containers_mark_an_adapter_key():
    from roll.utils.adapter_init import _saved_adapter_key

    assert _saved_adapter_key("decoder.lora_gate.default.weight", ADAPTER) is None
    assert _saved_adapter_key("decoder.lora_A_extra.default.weight", ADAPTER) is None
    for container in ("lora_A", "lora_B", "lora_magnitude_vector"):
        assert _saved_adapter_key(f"x.{container}.default.weight", ADAPTER) == f"x.{container}.weight"


class _WithHead(_TinyGPT):
    def __init__(self):
        super().__init__()
        self.output_layer = nn.Linear(8, 16, bias=True)


def test_modules_to_save_round_trips_against_a_real_peft_model():
    """``modules_to_save`` (ROLL's ``additional_target``) on a real ``PeftModel``, compared with PEFT's own keys."""
    from roll.utils.adapter_init import _saved_adapter_key

    def build():
        torch.manual_seed(0)
        config = LoraConfig(
            r=2, lora_alpha=4, target_modules=list(ALL_TARGETS), modules_to_save=["output_layer"]
        )
        return get_peft_model(_WithHead(), config)

    model = build()
    saved = _saved_state(model)
    assert {"output_layer.weight", "output_layer.bias"} <= saved.keys()
    mapped = {
        _saved_adapter_key(key, ADAPTER)
        for key in model.base_model.model.state_dict()
        if _saved_adapter_key(key, ADAPTER) is not None
    }
    assert sorted(mapped) == sorted(saved)

    shard = _trained_values(saved)
    load_adapter_state(model, shard, ADAPTER)

    _assert_reads_back(model, shard)
    head = model.base_model.model.output_layer
    assert torch.equal(head.modules_to_save[ADAPTER].weight, shard["output_layer.weight"])
    assert not torch.equal(head.original_module.weight, shard["output_layer.weight"])


class _GroupedLinear(nn.Module):
    """Parameters named like ``TEGroupedLinear``: ``weight0``, ``weight1``, ... (one per expert GEMM)."""

    def __init__(self, in_features, out_features, num_gemms=2):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        for index in range(num_gemms):
            self.register_parameter(f"weight{index}", nn.Parameter(torch.randn(out_features, in_features)))


def test_grouped_weight_keys_load_byte_for_byte():
    model = _build(ALL_TARGETS)
    layer = model.base_model.model.decoder.hyper_connection_mixer.hc.block_inject_weight
    for container in (layer.lora_A, layer.lora_B):
        source = container[ADAPTER]
        container[ADAPTER] = _GroupedLinear(source.in_features, source.out_features)
    shard = _trained_values(_saved_state(model))
    assert {
        f"{HYPERCONNECTION}.block_inject_weight.lora_A.weight0",
        f"{HYPERCONNECTION}.block_inject_weight.lora_B.weight1",
    } <= shard.keys()

    load_adapter_state(model, shard, ADAPTER)

    _assert_reads_back(model, shard)


def test_empty_uint8_extra_state_loads_like_transformer_engine_saves_it():
    model = _build(ALL_TARGETS, extra_state_on_qkv=True, extra_bytes=0)
    shard = _trained_values(_saved_state(model))
    key = f"{QKV}.lora_A._extra_state"
    assert shard[key].dtype == torch.uint8 and shard[key].numel() == 0
    shard[key] = torch.empty(0, dtype=torch.uint8)

    load_adapter_state(model, shard, ADAPTER)

    _assert_reads_back(model, shard)
    qkv = model.base_model.model.decoder.layers[0].self_attention.linear_qkv
    assert qkv.lora_A[ADAPTER].extra is shard[key]


def test_an_adapter_not_named_default_loads_byte_for_byte():
    name = "zengen_round1"
    model = _build(ALL_TARGETS, extra_state_on_qkv=True, adapter_name=name)
    shard = _trained_values(_saved_state(model, name))
    assert f"{HYPERCONNECTION}.input_mix_weight_down.lora_A.weight" in shard

    load_adapter_state(model, shard, name)

    _assert_reads_back(model, shard, name)
    assert "no adapter keys for 'default'" in _refused(model, shard, adapter_name="default")


def test_a_bfloat16_shard_widens_into_a_float32_adapter():
    """``autocast_adapter_dtype`` keeps the adapter in float32 while the shard may be bfloat16.

    Read-back follows ``_verify_loaded_state``: floating pairs compared after widening to float32.
    """
    model = _build(ALL_TARGETS)
    shard = {
        key: (value.to(torch.bfloat16) if value.is_floating_point() else value)
        for key, value in _trained_values(_saved_state(model)).items()
    }
    shard[f"{QKV}.lora_A.weight"] = torch.full_like(shard[f"{QKV}.lora_A.weight"], 1 / 3)

    load_adapter_state(model, shard, ADAPTER)

    loaded = _saved_state(model)
    assert {value.dtype for value in loaded.values()} == {torch.float32}
    assert [key for key in sorted(shard) if not torch.equal(loaded[key], shard[key].float())] == []


def test_load_adapter_into_model_loads_through_the_real_key_mapping(tmp_path, monkeypatch):
    """One gloo rank on CPU through ``load_adapter_into_model`` with the real ``load_adapter_state``.

    Only the two steps that need megatron are replaced, as in the two-rank test
    of ``test_adapter_init_source.py``: this build's layout (megatron's parallel
    state) and the shard reader (mcore_adapter's checkpoint loader, here a
    ``torch.load`` of the file in the resolved shard directory). Path
    resolution, layout comparison, the structural check, the load, the
    read-back, the collective and the receipt are the production code.
    """
    try:
        from roll.models import model_providers
    except ImportError as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"roll.models.model_providers imports ray and transformers at module scope: {exc}")
    import os
    from types import SimpleNamespace

    import torch.distributed as dist

    from roll.utils.adapter_init import _compute_state_digest, build_adapter_layout, read_init_receipt, write_layout

    model = _build(ALL_TARGETS, extra_state_on_qkv=True)
    shard = _trained_values(_saved_state(model))
    package = tmp_path / "inits" / "pkg"
    (package / "default").mkdir(parents=True)
    torch.save({"model": shard}, package / "default" / "shard.pt")
    layout = build_adapter_layout(
        roll_commit="0" * 40, mcore_adapter_version="0.0.0", base_config_sha256="1" * 64,
        base_weights_digest="2" * 64, tokenizer_files={"tokenizer.json": "3" * 64},
        tensor_parallel_size=1, pipeline_parallel_size=1, pipeline_layer_ranges=[[0, 0]],
        context_parallel_size=1, expert_parallel_size=1, expert_tensor_parallel_size=1, experts_per_rank=0,
        rank_expert_ranges={}, lora_rank=2, lora_alpha=4, lora_dropout=0.0,
        target_modules=["hc.input_mix_weight_down", "self_attention.linear_qkv"],
        hyperconnection_targets=["hc.input_mix_weight_down"],
    )
    write_layout(package / "adapter_layout.json", layout)
    monkeypatch.setattr(model_providers, "actual_adapter_layout", lambda *_args, **_kwargs: layout)
    monkeypatch.setattr(
        model_providers,
        "_load_checkpoint_state",
        lambda directory: torch.load(os.path.join(directory, "shard.pt"), weights_only=True),
    )
    receipt = tmp_path / "init_receipt.json"
    model_args = SimpleNamespace(adapter_name_or_path=str(package), init_receipt_path=str(receipt))

    if dist.is_initialized():
        pytest.skip("a default process group already exists; this test starts its own single-rank gloo group")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rdzv'}", rank=0, world_size=1)
    try:
        state = model_providers.load_adapter_into_model(SimpleNamespace(models=[model]), model_args, None)
    finally:
        dist.destroy_process_group()

    _assert_reads_back(model, shard)
    record = {"rank": 0, "keys_loaded": len(shard), "state_digest": _compute_state_digest(shard)}
    assert state["rank_records"] == [record]
    assert read_init_receipt(receipt)["rank_records"] == [record]
