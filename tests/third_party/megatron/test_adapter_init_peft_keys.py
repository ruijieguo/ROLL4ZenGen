"""Loading a saved LoRA shard into a fresh adapter (the ``init`` start mode).

PEFT 0.12.0's ``set_peft_model_state_dict`` puts the adapter name into each key
with ``str.replace`` on the part after the LoRA container, which for LoRA is
``"weight"``. ``str.replace`` rewrites every occurrence, so a target whose own
name contains ``weight`` (the hyper-connection targets
``input_mix_weight_down``, ``input_mix_weight_up`` and ``block_inject_weight``)
ends up under a key the model does not have, and its value is dropped by the
non-strict load. These tests drive ``load_adapter_state``, the function
``load_adapter_into_model`` loads through, on a small CPU model with the same
module names; they need only torch and peft.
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

    def __init__(self, source: nn.Linear):
        super().__init__(source.in_features, source.out_features, bias=source.bias is not None)
        self.load_state_dict(source.state_dict(), strict=False)
        # Real Transformer Engine layers save an empty uint8 tensor here; two
        # bytes make it observable whether the value reached ``set_extra_state``.
        self.extra = torch.zeros(2, dtype=torch.uint8)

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


def _build(targets, extra_state_on_qkv=False):
    torch.manual_seed(0)
    model = get_peft_model(_TinyGPT(), LoraConfig(r=2, lora_alpha=4, target_modules=list(targets)))
    if extra_state_on_qkv:
        layer = model.base_model.model.decoder.layers[0].self_attention.linear_qkv
        for container in (layer.lora_A, layer.lora_B):
            container[ADAPTER] = _ExtraStateLinear(container[ADAPTER])
    return model


def _saved_state(model):
    """The shard shape the save side writes (``megatron_strategy.save_checkpoint``)."""
    return get_peft_model_state_dict(model, model.state_dict_for_save_checkpoint(), ADAPTER)


def _trained_values(state):
    """Values a fresh adapter cannot hold by chance: one constant per key."""
    values = {}
    for index, (key, value) in enumerate(sorted(state.items())):
        fill = 0.125 * (index + 1) if value.is_floating_point() else index + 1
        values[key] = torch.full_like(value, fill)
    return values


def _assert_reads_back(model, expected):
    loaded = _saved_state(model)
    assert sorted(loaded) == sorted(expected)
    changed = [key for key in sorted(expected) if not torch.equal(loaded[key], expected[key])]
    assert changed == []


ALL_TARGETS = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight", "linear_qkv", "linear_proj")


def test_hyperconnection_lora_values_survive_loading():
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


def test_mapping_covers_exactly_the_keys_peft_saves():
    """Every saved key, ``_extra_state`` included, comes from one model key, and nothing else does."""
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
