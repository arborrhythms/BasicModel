"""Focused reproduction: a generated concept spells through its stored members."""
from types import SimpleNamespace
import torch
import pytest
from test_compiled_word_chunk import _tiny_canonical_model
from order_fixtures import force_order
from nomination_fixtures import recurrent_interpretation


def test_empty_extension_has_no_native_percept_demand():
    from test_cs_sparse_weights import _cs
    from basic_fixtures import feature
    from symbol_fixtures import readable
    cs = _cs()
    # Order zero reads only the rows that hold a concept: row 0 holds one.
    readable(cs, 0)
    feature(cs, 0, 'ws', 0, size=1.0, parts=(65,))
    empty = torch.empty(0, 2, 3, 2)
    columns, support, spans = cs.cs_percept_attribution(
        empty, observed=empty, inventory_rows=torch.empty(0, dtype=torch.long))
    assert columns.tolist() == [0, 1]
    assert support.shape == (2, 2, 3, 1)
    assert not support.any() and spans is None


@pytest.fixture
def declared_object(tmp_path, monkeypatch):
    from FieldProjection import wholes
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1, concept_meaning_width=8)
    owner = model._concept_owner()
    word, *_ = recurrent_interpretation(owner, 
        model.perceptualSpace.percept_store.spell_out(b'petal'),
        model.wholeSpace.property_rows_for_bytes(b'petal'), key='petal')
    obj = owner.new_concept()
    force_order(owner, obj, 1)
    row = owner._csw_concept_row(1, obj)
    owner._concept_allocator.store_of(obj).add_constituent(obj, 'part', ('sym', word))
    chart = owner.similarity_codebook
    with torch.no_grad():
        point = chart.W.new_zeros(chart.W.shape[-1])
        point[chart.mereology.percept_event_width] = 1.
        chart.W[row] = point
        chart.trust.allocated[row] = True
        chart.trust.tracked = True
        chart.trust.lengths[row,0] = 1.
        chart.trust.content[row] = point
        chart.mereology.placement[row].zero_()
        chart.mereology.placement[row,0] = 1.
    field = wholes(owner, point[None,None], order=owner._concept_source_order(obj))
    assert field.concept_ids[field.evidence[:,0,0,0] == 1.].tolist() == [obj]
    chart.trust.lengths[owner._concept_row_of(word),0] = 1.
    owner.interpret.define(word, obj)
    try:
        yield model, word, obj, point
    finally:
        model.End()
        model.symbolSpace.soft_reset()


@pytest.mark.parametrize('read', ['meaning', 'word'])
def test_generated_known_object_uses_its_declared_word(declared_object, read):
    from OutputOccurrences import generated, realize
    model, word, obj, point = declared_object
    owner = model._concept_owner()
    chart = owner.similarity_codebook
    wrow = owner._concept_row_of(word)
    bank = SimpleNamespace(codes=chart.lookup_rows([wrow])[None], weights=torch.ones(1,1),
        rows=torch.tensor([[wrow]]), terminal_valid=torch.ones(1,1,dtype=torch.bool),
        percept_width=chart.mereology.percept_event_width, meaning_start=chart.mereology.percept_event_width)
    stop = len(model.languageSpace._generate_binary_ops) + len(model.languageSpace._generate_unary_ops)
    result = generated(model,point[None,None],torch.tensor([1]),torch.tensor([False]),bank,
        (torch.tensor([[stop]]),),references=((('sym',obj),),),depths=torch.tensor([1]))
    if read == 'word':
        decoded = realize(model,result).materialize()
        assert result.texts(decoded) == ('petal',)
    else:
        i = result.field.concept_ids.tolist().index(word)
        torch.testing.assert_close(result.field.evidence[i,0,0],torch.tensor([1.,0.]))


def test_forced_interpretation_reads_the_explicit_operators_extension(declared_object):
    from Extension import reading, ConceptSet, Context
    from Understanding import ConceptualField
    from Language import InterpretLayer
    model, word, obj, point = declared_object
    owner = model._concept_owner()
    owner.similarity_codebook.trust.lengths[owner._concept_row_of(word),0] = 1.
    owner.interpret.define(word, obj)
    assert owner.interpret.denotations(word) == (obj,)
    source = ConceptSet(torch.tensor([word]),torch.tensor([[.6,.2]]))
    field = ConceptualField(source.ids, source.values[:,None,None],
        torch.tensor([[[0,5]]]),torch.tensor([[[1,2]]]),None)
    program = SimpleNamespace(actions=torch.tensor([[0,-1,0]]),
        concept_ids=torch.tensor([obj]),interpret_forced=True,tree=None)
    implicit, = reading(model,program,field,0,torch.tensor([0]))
    explicit = InterpretLayer().compose_extend(source,context=Context(owner,name='interpret'))
    ids = torch.cat((explicit.ids,implicit.field.ids)).unique()
    torch.testing.assert_close(implicit.field.aligned(ids),explicit.aligned(ids))
    assert explicit.ids.tolist() == [word]
    torch.testing.assert_close(explicit.values,source.values)


def test_device_members_follow_live_truth_and_preserve_repeated_source_gradients(declared_object):
    from ConceptHierarchy import members
    from Extension import _stored_values
    model, word, obj, _ = declared_object
    owner = model._concept_owner()
    alloc = owner._concept_allocator
    child, parent = owner.new_concept(), owner.new_concept()
    edge = alloc.parts.add(child, parent, truth_minus=.75)
    ids = torch.tensor([parent, obj, parent, word, -1])
    points = torch.tensor([[.5, 0.], [.8, .4], [.5, .2], [0., 0.], [1., .3]], requires_grad=True)
    for positive in (False, True, False):
        alloc.parts.truth_plus[edge] = float(positive)
        assert members(owner, parent) == ((child,) if positive else ())
        sources, targets = [], []
        for index, cid in enumerate(ids.tolist()):
            if cid >= 0 and points[index].detach().any():
                for member in members(owner, cid) or (cid,):
                    sources.append(index)
                    targets.append(member)
        wanted, inverse = ids.new_tensor(targets).unique(return_inverse=True)
        reference = points.new_zeros(len(wanted), 2).scatter_reduce(
            0, inverse[:, None].expand(-1, 2), points[sources], 'amax', include_self=False)
        emitted, actual = _stored_values(owner, ids, points)
        torch.testing.assert_close(emitted, wanted, rtol=0, atol=0)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), points)[0],
                                   torch.autograd.grad(reference.sum(), points)[0], rtol=0, atol=0)


def test_batched_interpretation_preserves_leaf_ties_and_stream_choices(declared_object):
    from Extension import _interpreted_values
    model, word, obj, _ = declared_object
    cs = model._concept_owner()
    other = cs.new_concept()
    force_order(cs, other, 1)
    row = cs._csw_concept_row(1, other)
    cs.similarity_codebook.trust.lengths[row, 0] = 1.
    cs.interpret.define(word, other)
    assert cs.interpret.denotations(word) == tuple(sorted((obj, other)))
    obj_row = cs._concept_row_of(obj)
    expected = torch.zeros(2, cs.nVectors, 2)
    cs._expected_knowing = expected
    expected[0, obj_row, 0] = expected[1, row, 0] = .8
    ids = torch.tensor([word, obj, word, other])
    values = torch.tensor([[[0., .5], [.4, 0.]], [[0., .5], [.1, .3]],
                           [[0., .5], [.1, .3]], [[.2, 0.], [.1, .3]]], requires_grad=True)
    for stream, selected in ((0, obj), (1, other)):
        groups = [selected, obj, selected, other]
        names = sorted(set(groups))
        reference = torch.stack([values[[i for i, cid in enumerate(groups) if cid == name]].amax(0)
                                 for name in names])
        actual_names, actual = _interpreted_values(cs, ids, values, stream)
        assert actual_names.tolist() == names
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        grad, = torch.autograd.grad(actual.sum(), values)
        expected_grad, = torch.autograd.grad(reference.sum(), values)
        torch.testing.assert_close(grad, expected_grad, rtol=0, atol=0)


def test_terminal_metadata_crosses_once_for_mixed_rows(monkeypatch):
    from OutputOccurrences import _terminal_rows

    selected = torch.tensor([[4, 3, 2], [1, 2, 3]])
    emitted = torch.tensor([[True, True, False], [True, False, False]])
    active = emitted & torch.tensor([[True], [False]])
    scalar = selected == 1
    starts = torch.tensor([[7, 0, 0], [0, 0, 0]])
    naming = torch.tensor([False, True])
    reads = []
    tolist = torch.Tensor.tolist

    def record(tensor):
        reads.append(tensor.shape)
        return tolist(tensor)

    monkeypatch.setattr(torch.Tensor, 'tolist', record)
    rows = _terminal_rows(selected, active, scalar, emitted, (starts, starts > 0), naming)
    assert reads == [(2, 3, 7)]
    assert rows[0][0] == [4, 1, 0, 1, 7, 1, 0]
    assert rows[0][2] == [2, 0, 0, 0, 0, 0, 0]
    assert rows[1][0] == [1, 0, 1, 1, 0, 0, 1]


def test_batched_form_read_matches_each_live_leaf_and_code_gradient():
    from OutputOccurrences import _form_strength

    # Two words choose the same spelling. The reference and the padding
    # retain unit strength, independently of the chosen form.
    codes = torch.tensor([[[1., 1., 3.], [0., 0., 0.]],
                          [[1., 0., 2.], [0., 0., 0.]]], requires_grad=True)
    words = torch.tensor([[[2., 4., 3.], [-1., -2., 1.]],
                          [[0., 0., 0.], [3., 4., 1.]]], requires_grad=True)
    chosen = torch.tensor([[0, 0], [1, 0]])
    ordinary = torch.tensor([[True, True], [False, False]])
    actual = _form_strength(words, SimpleNamespace(codes=codes, meaning_start=2), chosen, ordinary)
    form = codes[0, 0, :2]
    expected = torch.ones_like(actual)
    for w in range(2):
        expected[0, w] = (words[0, w, :2] * form).sum() / form.square().sum()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    leaves = words, codes
    torch.testing.assert_close(torch.autograd.grad(actual.sum(), leaves),
                               torch.autograd.grad(expected.sum(), leaves), rtol=0, atol=0)
