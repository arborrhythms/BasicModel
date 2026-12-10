"""Regressions for Claude's repair-candidate review; no selected initialization."""
from Memory import Ideas
import copy
import json
from dataclasses import replace
import pytest
import torch
from Expectation import sample_alternative, retention_surprise
from Layers import SymbolExpectation
from Memory import LTM0
from Meaning import ClosingImage, ConceptualMeaning, withheld_symbols
from meaning_fixtures import symbol_prediction, estimate_meaning


def test_inverse_cdf_never_selects_a_zero_probability_edge():
    probabilities=torch.tensor([[0.,.1,.2,0.],[0.,.6,.3,0.]])
    for draw, expected in ((0.,1),(.99999999,2)):
        value=torch.full((2,1),draw).clamp_max(torch.nextafter(torch.tensor(1.),torch.tensor(0.)))
        assert sample_alternative(probabilities,value).tolist()==[expected,expected]




def test_native_activated_word_is_observed_by_handle_with_both_lanes(tmp_path,monkeypatch,eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model,_stage_fullgraph_tensor_peer
    from SymbolField import SymbolField
    model=_tiny_canonical_model(tmp_path,monkeypatch,input_width=16,word_buckets='8',stm_capacity=3,chooser_depth=1)
    model.eval()
    # MTM nominates the words on their concept_mint_count-th reading
    # (sigma-pi §21, rule 20): the staging is read once in each reading.
    for _ in range(model._concept_owner().concept_mint_count):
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





@pytest.mark.parametrize('percept_gain',[0.,.75])
def test_native_s_gain_uses_raw_arrival_and_p_preserves_the_full_payload(tmp_path,monkeypatch,eager_reading,percept_gain):
    from test_compiled_word_chunk import _tiny_canonical_model,_stage_fullgraph_tensor_peer
    from SymbolField import SymbolField
    import ModelAttention
    model=_tiny_canonical_model(tmp_path,monkeypatch,input_width=16,word_buckets='8',stm_capacity=3,chooser_depth=1,
        training_overrides={'perceptExpectationGain':percept_gain,'symbolExpectationGain':.5})
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    model.eval();model._tensor_peer_while_eager=True
    model._chart_compose_per_word=lambda:None
    stage=ModelAttention.stage_percept_expectation
    def perfect_percept_prior(owner,active):
        stage(owner,active)
        # A P expectation feature cannot attenuate either conceptual pole.
        owner.percept_expectation.last_expected.fill_(1.)
    monkeypatch.setattr(ModelAttention,'stage_percept_expectation',perfect_percept_prior)
    payload=model._attention_sentence_payload
    current={};records=[]
    def record_payload(value, index, *, reading=None):
        raw = model._attention_poles if reading is None else torch.where(
            reading.descended[..., None], model._attention_native_poles.new_tensor([1., 0.]),
            model._attention_native_poles[:, :reading.descended.shape[1]])
        raw = raw.detach()
        w=index.clamp(0,raw.shape[1]-1)
        # The index is one per row since c036148ae0 (vectorized [B] dispatch).
        current['raw']=raw.gather(1,w.reshape(-1,1,1).expand(len(raw),1,2)).squeeze(1).clone()
        result = payload(value, index, reading=reading)
        current['content']=result[11].clone()
        return result
    monkeypatch.setattr(model,'_attention_sentence_payload',record_payload)
    read=SymbolField.read
    def record_read(owner,**kwargs):
        result=read(owner,**kwargs)
        raw=current.pop('raw',None)
        if raw is None or result is None:return result
        content=current.pop('content')
        ids=kwargs['incoming_ids'];live=kwargs['incoming_rows']
        known=ids[:,None]==result.identities[None]
        selected=known.long().argmax(-1)
        live=live & known.any(-1) & raw.ne(0).any(-1)
        torch.testing.assert_close(kwargs['incoming_lanes'][live],raw[live])
        torch.testing.assert_close(content[live],raw[live])
        # Hold the same perfect S prior over the raw observation at every P
        # setting; no source or head is trained by this mechanism probe.
        expected=result.expected.clone()
        expected[torch.arange(len(ids)),selected]=raw
        result=replace(result,expected=expected)
        gains=result.gains(result.keys.new_zeros(len(ids),1,result.keys.shape[-1]),identities=ids[:,None])[:,0]
        torch.testing.assert_close(gains[live],torch.full_like(gains[live],.5))
        records.extend(gains[live].tolist())
        return result
    monkeypatch.setattr(SymbolField,'read',record_read)
    try:
        # MTM nominates the words on their concept_mint_count-th reading
        # (sigma-pi §21, rule 20); the readings before it hold no word.
        for _ in range(model._concept_owner().concept_mint_count):
            with torch.no_grad():
                with model._sentence_run():
                    raw=_stage_fullgraph_tensor_peer(model,['cat','dog'])
                    result=model._forward_with_compiled_sentence_state(raw)
                model._publish_compiled_sentence_state(result);model._end_step()
        assert records
    finally:
        model.End();model.symbolSpace.soft_reset()
