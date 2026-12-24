"""Item 1.8 §57.6: universal word wholes and signed sparse source weights.

Certificate 7 is the two existing named stopping-gate tests, run unchanged.
"""
import math
import pytest
import torch
from Layers import ConceptStore, SparseLayer


def word_model(tmp_path=None):
    """``tmp_path`` given: the model keeps the taught percept inventory
    (``perceptsFromIgnoto`` false; on by default since 077c6932c0, where a
    new inventory starts from ignoto with no well-known atoms)."""
    from data import TheData
    from Models import BaseModel
    TheData.processLM({split:dict(text=['.'] if split=='train' else [],label=[])
                      for split in ('train','validation','test')})
    config='data/MM_corpus_lessons.xml'
    if tmp_path is not None:
        from pathlib import Path
        src=Path(config).read_text()
        assert src.count('<architecture>')==1
        config=tmp_path/'MM_corpus_lessons_taught.xml'
        config.write_text(src.replace('<architecture>',
            '<architecture>\n    <perceptsFromIgnoto>false</perceptsFromIgnoto>',1))
        config=str(config)
    model=BaseModel.from_config(config,data=TheData)[0]
    model._tensor_peer_while_eager=True
    model.eval()
    return model


@pytest.mark.usefixtures('property_wholes')
def test_01_wholes_hold_on_every_byte(tmp_path, eager_reading):
    model=word_model(tmp_path)
    try:
        ws=model.wholeSpace
        capital=ws.well_known_atoms['capital']
        assert capital not in ws.property_rows_for_bytes(b'This')
        assert capital in ws.property_rows_for_bytes(b'A')
        assert ws.property_rows_for_bytes(b'This')==ws.property_rows_for_bytes(b'this')
        assert ws.property_rows_for_bytes(b'')==()
        # A space is a unit read as any other: the whitespace row holds it.
        assert ws.property_rows_for_bytes(b' ')==(ws.well_known_atoms['whitespace'],)
        for form in (b'\0',b'A ',b'A\0'):
            assert ws.property_rows_for_bytes(form)==()
    finally:model.End();model.symbolSpace.soft_reset()


def test_02_admitted_word_and_basic_percept_are_positive_before_teaching(eager_reading):
    from nomination_fixtures import nominated_forms
    from Assessment import read_sentence
    from postmerge_word_lanes import native_provenance
    model=word_model()
    try:
        # The percept field's values as read, not divided by their reading's
        # sum (the default since ca71a1bfbf): a row's value at its own word.
        model._concept_owner().normalize_percepts=False
        nominated_forms(model,['This.'])
        captured=[]
        with native_provenance(captured.append):record=read_sentence(model,'This.')
        # No cut is learned at the mark: the row is one unit, one word.
        word=next(w for w in record['words'] if w['form']=='This.')
        # The word's concept reads its basic percept by its entry on the
        # percept's row: tanh(w s), w at the random start (nothing gives it
        # one), s the row's presence (order zero has no Not; rule 62).
        cs=model._concept_owner()
        concept=next(w for w in captured[-1]['words'] if w['form']=='This.')['concepts'][0]
        sigma=cs.order_zero
        # Every entry, on the percept's row one step back with the unit
        # delay (item 1.4) among them, is at the random start until it is
        # learned; the row that brought the concept is its slot's diagonal,
        # begun at one plus the random start.
        bp=concept['features'][0]['bp']
        entries=dict(sigma.entries(concept['row']))
        own=int(sigma.held[concept['row']])
        assert all(abs(w-1.)<.5 if i==own else abs(w)<1. for i,w in entries.items())
        if cs.percept_delay:
            assert cs.delayed_input(bp) in entries
        # Since item 1.5 (`53825210c5`) a form's parts code is graded, read
        # live from the table of forms, so the row's value at its own word
        # is high and below one; and since item 1.4 nothing is read against.
        value,against=concept['features'][0]['pair']
        assert .5<value<=1. and against==0.
        expected=entries[bp]*value
        # A concept of order zero is held at 0 to 1, nothing against.
        assert word['native_field']['concepts'][0]['evidence']==pytest.approx(
            [max(expected,0.),0.],abs=1e-6)
    finally:model.End();model.symbolSpace.soft_reset()


def signed_layer(value,*,anchor=False):
    # Row 2 reads, by one entry, a symbol that holds row 0's concept: its
    # weight ``value``, signed, written by hand; the anchor reads one that holds row 1's. Rows 0 and 1 are of order zero,
    # row 2 of order one: each order reads the order just below.
    from symbol_fixtures import store_columns,write_entry
    layer=ConceptStore.square(3,blocks=(2,1))
    # Below zero: the weight's size on the column's not-value.
    write_entry(layer,2,store_columns(layer,0)[0],abs(value),negated=value<0)
    if anchor:write_entry(layer,2,store_columns(layer,1)[0],1.)
    return layer


def by_column(layer,rows):
    """The things' two lanes by column, ``[nInput, 1, 2]``, from the lanes
    of each row's symbol (``rows``: row -> (for, against)) and the bias,
    (1, 0)."""
    from symbol_fixtures import store_columns
    u=torch.zeros(layer.nInput,1,2)
    u[layer.bias_column(),0,0]=1.
    for row,pair in rows.items():
        u[store_columns(layer,row)[0],0]=torch.tensor(pair)
    return u


def read(layer,rows,**kw):
    from Layers import NotLayer,sigma_read
    return sigma_read(layer,NotLayer.difference(by_column(layer,rows)),**kw)


@pytest.mark.parametrize('value,expected',[(1.,[1.,0.]),(-.5,[0.,.5]),(0.,[0.,0.])])
def test_06_higher_order_pair_values(value,expected):
    # One entry, its signed weight; the concept is one signed value on two
    # lanes.
    from Layers import signed_lanes
    layer=signed_layer(value)
    pair=signed_lanes(read(layer,{0:(1.,0.)}))[2,0]
    torch.testing.assert_close(pair,torch.tensor(expected))


@pytest.mark.parametrize('value',[.6,-.6,0.])
@pytest.mark.usefixtures('reduced_evidence')
def test_06_higher_order_pair_gradients(value):
    # The weight's gradient is the symbol's value (for less against)
    # at every weight, zero included: the read is linear within one.
    from symbol_fixtures import store_columns
    layer=signed_layer(value,anchor=True)
    y=read(layer,{0:(.25,.8),1:(0.,.1)},start=2,end=3)
    sigma,place=layer.entry_place(layer._index[(2,store_columns(layer,0)[0])])
    gradient,=torch.autograd.grad(y.sum(),(sigma.value,))
    s=.25-.8
    torch.testing.assert_close(gradient[place],torch.tensor(s))
    assert gradient[place]!=0


@pytest.mark.parametrize('value,expected',[
    (1.,[1.,0.]), (-.5,[0.,.5]), (0.,[0.,0.])])
def test_06_definition_closure_reads_the_same_signed_pair(value,expected):
    from types import SimpleNamespace
    from FieldProjection import close
    layer=signed_layer(value)
    owner=SimpleNamespace(_concept_allocator=SimpleNamespace(layer=lambda order:layer))
    evidence=torch.tensor([[1.,0.],[0.,0.]])
    result=close(owner,[0,2],evidence)
    torch.testing.assert_close(result[0],evidence[0],rtol=0,atol=0)
    torch.testing.assert_close(result[1],torch.tensor(expected))


@pytest.mark.parametrize('value',[.6,-.6,0.])
def test_06_reverse_attributes_only_the_signed_definition(value):
    # The Sigma's transpose carries the request through the entry's Not:
    # to the symbol's for lane at one, its against lane at -1, and nowhere
    # by an entry at zero.
    from Layers import sigma_transpose
    from symbol_fixtures import store_columns
    layer=signed_layer(value)
    column=store_columns(layer,0)[0]
    query=torch.tensor([[[0.,0.]],[[0.,0.]],[[.4,0.]]])
    expected=torch.zeros(layer.nInput,1,2)
    if value>0:expected[column,0,0]=.4
    if value<0:expected[column,0,1]=.4
    for field in (None,torch.ones(layer.nInput,1,2)):
        torch.testing.assert_close(sigma_transpose(layer,query,observed=field),expected,rtol=0,atol=0)


def test_06_cancelled_definition_does_not_create_a_dependency_cycle():
    from types import SimpleNamespace
    from FieldProjection import close
    from symbol_fixtures import store_columns,write_entry
    # Rows 0 to 2 of order one, with room above: each reading the other
    # raises the reader to order two (nothing reads within its order).
    layer=ConceptStore.square(6,blocks=(0,3,3))
    store_columns(layer,0,2)
    for target,source in ((0,2),(2,0)):
        write_entry(layer,target,store_columns(layer,source)[0],0.)
    owner=SimpleNamespace(_concept_allocator=SimpleNamespace(layer=lambda order:layer))
    evidence=torch.tensor([[.25,0.],[0.,.75]])
    torch.testing.assert_close(close(owner,[0,2],evidence),evidence,rtol=0,atol=0)


@pytest.mark.parametrize('negated,expected',[(False,[.8,.3]),(True,[.3,.8])])
def test_05_percept_attribution_reads_the_same_signed_feature(negated,expected):
    # Row 0's one entry on its basic percept, written by hand at one or at
    # minus one: a request on the concept is attributed to the percept's
    # for column by a weight above zero and to its against column by one
    # below zero, the poles exchanged.
    from test_cs_sparse_weights import _cs,_mint_row
    from basic_fixtures import feature
    cs=_cs()
    row=_mint_row(cs,0,9001)
    feature(cs,row,'ps',7,size=1.0,negated=negated)
    query=torch.zeros(sum(cs._order_caps()),1,1,2)
    query[row,0,0]=torch.tensor([.8,.3])
    columns,values,_=cs.cs_percept_attribution(query)
    result=values.new_zeros(2).scatter_add(0,columns%2,values[:,0,0,0])
    torch.testing.assert_close(result,torch.tensor(expected),rtol=0,atol=0)


def test_pairing_survives_binding_and_range_cache_growth():
    from Layers import NotLayer,sigma_read
    layer=signed_layer(.9)
    from symbol_fixtures import store_columns,write_entry
    view=layer.bind([2,0])
    # The view's input: the one thing read (row 0's symbol) and the bias.
    u=torch.tensor([[[1.,0.]],[[1.,0.]]])
    assert sigma_read(view,NotLayer.difference(u),start=0,end=1).item()==pytest.approx(.9)
    write_entry(layer,2,store_columns(layer,1)[0],.2)
    # Two things whose concepts are not seated are both missing.
    view=layer.bind([2])
    assert sigma_read(view,NotLayer.difference(torch.zeros(view.nInput,1,2))).item()==0.
