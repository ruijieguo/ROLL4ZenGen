"""Restoring LoRA adapters from a training checkpoint (``--resume``).

``MegatronTrainStrategy.load_checkpoint`` reads one shard per adapter from
``<checkpoint>/<adapter_name>`` and used to hand them to
``VirtualModels.load_state_dict``, which calls PEFT's
``set_peft_model_state_dict``. PEFT 0.12.0 puts the adapter name into each key
with ``str.replace("weight", ...)``, so the values of the hyper-connection
targets ``input_mix_weight_down``, ``input_mix_weight_up`` and
``block_inject_weight`` land under keys the model does not have and are dropped
by the non-strict load. These tests drive ``restore_adapter_states``, the step
``load_checkpoint`` restores adapters through, on the small CPU model of
``test_adapter_init_peft_keys.py``; they need only torch and peft.

The step inside ``load_checkpoint`` itself (Megatron, CUDA) is covered by the
``lora`` case of ``test_strategy_checkpoint_resume.py``, which runs only on a
training host. Agreement across ranks is covered by
``test_strategy_checkpoint_collective_errors.py``.

On PEFT 0.12.0 (the version ROLL pins) the value tests fail when
``restore_adapter_states`` loads through ``set_peft_model_state_dict``.
"""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")

from peft import LoraConfig  # noqa: E402

from roll.utils.adapter_init import AdapterInitError, restore_adapter_states  # noqa: E402
from tests.third_party.megatron.test_adapter_init_peft_keys import (  # noqa: E402
    ADAPTER,
    ALL_TARGETS,
    HYPERCONNECTION,
    _assert_reads_back,
    _assert_unchanged,
    _build,
    _saved_state,
    _snapshot,
    _trained_values,
)


HYPERCONNECTION_TARGETS = ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight")
SECONDARY = "secondary"


def _assert_hyperconnection_values(model, shard, adapter_name=ADAPTER):
    """Each LoRA matrix of the three ``weight``-named targets holds the shard's value."""
    hc = model.base_model.model.decoder.hyper_connection_mixer.hc
    for target in HYPERCONNECTION_TARGETS:
        layer = getattr(hc, target)
        for container in ("lora_A", "lora_B"):
            key = f"{HYPERCONNECTION}.{target}.{container}.weight"
            assert torch.equal(getattr(layer, container)[adapter_name].weight, shard[key]), key


def test_resume_restores_hyperconnection_lora_values():
    """The ``{"model": shard}`` layout ``save_checkpoint`` writes reads back value for value."""
    model = _build(ALL_TARGETS, extra_state_on_qkv=True)
    shard = _trained_values(_saved_state(model))
    assert f"{HYPERCONNECTION}.block_inject_weight.lora_B.weight" in shard

    restore_adapter_states(model, {ADAPTER: {"model": shard}})

    _assert_hyperconnection_values(model, shard)
    _assert_reads_back(model, shard)


def _two_adapters():
    model = _build(ALL_TARGETS)
    model.add_adapter(SECONDARY, LoraConfig(r=2, lora_alpha=4, target_modules=list(ALL_TARGETS)))
    default = _trained_values(_saved_state(model))
    secondary = {key: value + 10 for key, value in _trained_values(_saved_state(model, SECONDARY)).items()}
    return model, default, secondary


def test_resume_restores_every_adapter_under_its_own_name():
    """Two adapters, one shard wrapped in ``model`` and one bare, as ``load_checkpoint`` accepts both."""
    model, default, secondary = _two_adapters()

    restore_adapter_states(model, {ADAPTER: {"model": default}, SECONDARY: secondary})

    _assert_hyperconnection_values(model, default)
    _assert_hyperconnection_values(model, secondary, SECONDARY)
    _assert_reads_back(model, default)
    _assert_reads_back(model, secondary, SECONDARY)


def _refused(model, adapter_states):
    before = _snapshot(model)
    with pytest.raises(AdapterInitError) as caught:
        restore_adapter_states(model, adapter_states)
    _assert_unchanged(model, before)
    return str(caught.value)


@pytest.mark.parametrize("damage", ["missing", "unexpected"])
def test_a_shard_with_a_missing_or_extra_key_is_refused_before_anything_is_copied(damage):
    model = _build(ALL_TARGETS)
    shard = _trained_values(_saved_state(model))
    key = f"{HYPERCONNECTION}.input_mix_weight_up.lora_A.weight"
    if damage == "missing":
        del shard[key]
    else:
        key = "decoder.layers.0.mlp.linear_fc1.lora_A.weight"
        shard[key] = torch.zeros(2, 8)

    assert key in _refused(model, {ADAPTER: {"model": shard}})


def test_a_damaged_second_adapter_is_refused_before_the_first_one_is_copied():
    """Every shard is checked before any is loaded: a bad ``secondary`` leaves ``default`` at its old values too."""
    model, default, secondary = _two_adapters()
    assert list(model.peft_config) == [ADAPTER, SECONDARY]
    current = _saved_state(model)
    assert any(not torch.equal(current[key], default[key]) for key in default)
    key = f"{HYPERCONNECTION}.block_inject_weight.lora_B.weight"
    del secondary[key]

    message = _refused(model, {ADAPTER: {"model": default}, SECONDARY: {"model": secondary}})

    assert SECONDARY in message and key in message


def test_adapter_names_that_differ_from_the_model_are_refused_before_anything_is_copied():
    model, default, secondary = _two_adapters()

    assert SECONDARY in _refused(model, {ADAPTER: {"model": default}})
    assert "other" in _refused(
        model, {ADAPTER: {"model": default}, SECONDARY: {"model": secondary}, "other": {"model": default}}
    )
