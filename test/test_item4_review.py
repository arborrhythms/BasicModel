"""Regressions for Claude's repair-candidate review; no selected initialization."""
from Memory import Ideas
import copy
import json
from dataclasses import replace
import pytest
import torch
from Expectation import retention_surprise
from Layers import SymbolExpectation
from Memory import LTM0
from Meaning import ClosingImage, ConceptualMeaning, withheld_symbols
from meaning_fixtures import symbol_prediction, estimate_meaning


def test_native_activated_word_is_observed_by_handle_with_both_lanes(tmp_path,monkeypatch,eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model,_stage_fullgraph_tensor_peer
    from SymbolField import SymbolField
    model=_tiny_canonical_model(tmp_path,monkeypatch,input_width=16,word_buckets='8',stm_capacity=3,chooser_depth=1)
    model.eval()
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['cat', 'dog'])
    _stage_fullgraph_tensor_peer(model,['cat','dog'])
    head=model.symbolSpace.expectation
    from ModelAttention import stage_symbol_bank
    stage_symbol_bank(model,head)
    from PrependedSymbols import word_view
    ids=word_view(model.inputSpace, "object_rows")[:,0]
    atoms=model.inputSpace._ar_word_object_atoms[:,0]
    lanes=atoms.new_tensor([[.6,.2],[0.,.8]])
    values=model._concept_owner().interpret.forward(atoms,object_atoms=atoms,
        presence=atoms.new_tensor([.75,.5]),evidence=lanes)
    depth=torch.ones(2,dtype=torch.long)
    state=(values[:,None],depth,torch.zeros(2,1,dtype=torch.long),torch.zeros(2,1,dtype=torch.long),ids[:,None],atoms.new_ones(2,1))
    field=SymbolField(head,strength=.5,epsilon=1e-6,saturation='clip')
    empty=(torch.zeros_like(state[0]),torch.zeros_like(depth),*state[2:])
    field.anticipate(empty);field.arrive(state,torch.ones(2,dtype=torch.bool),lanes=lanes[:,None])
    selected=(ids[:,None]==head._bank_addresses[None]).long().argmax(-1)
    target=field.reports[-1]['observed']
    torch.testing.assert_close(target[torch.arange(2),selected],lanes)
    field.anticipate(state)
    read=field.read()
    # Use the real admitted lanes as a controlled perfect pre-arrival prior.
    read=replace(read,expected=read.observed.clone())
    gain=read.gains(state[0],identities=state[4])
    torch.testing.assert_close(gain,torch.full((2,1),.5))
    torch.testing.assert_close(state[0][:,0],values,atol=0,rtol=0)
    assert not torch.allclose(values,head._bank_keys[selected])
    # Without a native handle this altered value is not its nearest bank key.
    torch.testing.assert_close(read.gains(values[:,None]),torch.ones(2,1))
    model.End();model.symbolSpace.soft_reset()


def test_non_marks_do_not_change_default_activity_without_an_estimate():
    keys = torch.eye(4)
    roles = torch.cat((keys[:1], torch.zeros(2, 4)))
    ordinary = ConceptualMeaning(roles, torch.tensor([True, False, False]))
    withheld = replace(ordinary, bindings={'_withheld_symbols': ((1, tuple(keys[1].tolist())),)})
    for observation in (ordinary, withheld):
        store = Ideas(4, capacity=8, relation_capacity=8192, address_domain='stm-v1', working=True)
        row = store.append_meaning(observation)
        assert float(store.activity[row]) == pytest.approx(.5)
        torch.testing.assert_close(store.slots[row], roles[0])
