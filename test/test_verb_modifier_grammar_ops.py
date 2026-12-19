"""Live grammar operators for verb spectra and modifier eigenmodifiers."""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BIN = os.path.join(_ROOT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import pytest
import torch

from Language import (
    ModifierLayer,
    Grammar,
    GRAMMAR_LAYER_CLASSES,
    VerbLayer,
)

_D = 8


def _np_and_word(seed=0):
    g = torch.Generator().manual_seed(seed)
    np_ = torch.randn(2, 5, _D, generator=g).tanh() * 0.3 + 0.5
    word = torch.randn(2, 5, _D, generator=g).tanh() * 0.3 + 0.5
    return np_, word


def _strong_spectrum(layer, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer._verb_spec.weight.copy_(
            torch.randn(layer._verb_spec.weight.shape, generator=g) * 0.6)
        layer._verb_spec.bias.fill_(0.3)
    return layer


def _strong_modifier(layer, seed=2):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer._modifier_edit.weight.copy_(
            torch.randn(layer._modifier_edit.weight.shape, generator=g) * 0.8)
        layer._modifier_edit.bias.fill_(0.4)
    return layer


def _methods(fname):
    g = Grammar()
    g.load_from_grammar_file(fname)
    up = {r.method_name for r in g.rules_upward if r.method_name}
    down = {r.method_name for r in g.rules_downward if r.method_name}
    return up, down


def test_verb_and_modifier_registered():
    assert GRAMMAR_LAYER_CLASSES["verb"] is VerbLayer
    assert GRAMMAR_LAYER_CLASSES["modifier"] is ModifierLayer


def test_verb_layer_forces_spectrum_and_inverts_given_verb():
    layer = VerbLayer(nInput=_D, nOutput=_D)
    assert layer._verb_spectrum is True
    assert layer._verb_spec is not None
    np_, verb = _np_and_word()
    torch.testing.assert_close(layer.forward(np_, verb), np_, atol=1e-5, rtol=1e-5)

    layer = _strong_spectrum(VerbLayer(nInput=_D, nOutput=_D))
    vp = layer.forward(np_, verb)
    assert float((vp - np_).abs().max()) > 0.05
    recovered, returned_verb = layer.reverse(vp, verb_what=verb)
    torch.testing.assert_close(recovered, np_, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(returned_verb, verb)


def test_modifier_layer_forces_edit_and_is_zero_init_noop():
    layer = ModifierLayer(nInput=_D, nOutput=_D)
    assert layer._modifier_eig_edit is True
    assert layer._modifier_edit is not None
    vp, modifier = _np_and_word()
    torch.testing.assert_close(layer.forward(vp, modifier), vp, atol=1e-5, rtol=1e-5)

    layer = _strong_modifier(ModifierLayer(nInput=_D, nOutput=_D))
    edited = layer.forward(vp, modifier)
    assert float((edited - vp).abs().max()) > 0.1


def test_verb_reverse_without_operand_raises():
    # The old (left, left) pseudo-split was a placeholder; with no verb
    # operand to invert apply_verb, reverse must error rather than fabricate.
    layer = _strong_spectrum(VerbLayer(nInput=_D, nOutput=_D))
    np_, verb = _np_and_word()
    vp = layer.forward(np_, verb)
    with pytest.raises(RuntimeError):
        layer.reverse(vp)
    # The dispatcher passes basis=; that must not turn the refusal into a
    # silent (left, left) split -- it still raises.
    with pytest.raises(RuntimeError):
        layer.reverse(vp, basis=None)


def test_modifier_reverse_always_raises():
    # Modifier editing is lossy (invertible=False); reverse has no faithful
    # inverse and must error rather than return the old (parent, parent).
    layer = _strong_modifier(ModifierLayer(nInput=_D, nOutput=_D))
    vp, modifier = _np_and_word()
    edited = layer.forward(vp, modifier)
    with pytest.raises(NotImplementedError):
        layer.reverse(edited)
    with pytest.raises(NotImplementedError):
        layer.reverse(edited, basis=None)


def test_each_grammar_declares_its_verb_and_modifier():
    up, down = _methods("default.grammar")
    assert {"verb", "modifier"} <= up
    assert {"verb", "modifier"} <= down

    # complete.grammar has no verb or change: a modifier takes the pending
    # cue and its operand, and restricts a noun or an event's phase.
    up, down = _methods("complete.grammar")
    assert "modifier" in up and not {"verb", "change"} & up
    assert "modifier" in down and not {"verb", "change"} & down

    up, down = _methods("shamatha.grammar")
    assert "verb" not in up and "modifier" not in up
    assert "verb" not in down and "modifier" not in down


def test_default_grammar_replaces_lift_with_verb():
    up, down = _methods("default.grammar")
    assert "verb" in up and "verb" in down
    assert "change" not in up and "change" not in down


def test_complete_contains_absorbed_role_only_methods():
    complete_up, complete_down = _methods("complete.grammar")
    absorbed = {"surface", "swap", "lower_unary"}
    assert 'bind' in complete_up and 'bind' not in complete_down
    assert absorbed <= complete_up, absorbed - complete_up
    assert absorbed <= complete_down, absorbed - complete_down
    # preposition was retired from complete.grammar (28e060c45e).
    assert 'preposition' not in complete_up | complete_down
