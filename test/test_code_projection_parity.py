"""Grammar reads on live codes, with the former projection paths as oracles."""
from types import SimpleNamespace

import pytest
import torch

import Extension
import FieldProjection
import projection_oracle
from Extension import ConceptSet, Context
from Language import GRAMMAR_LAYER_CLASSES
from Memory import LTM0
from symbol_fixtures import readable, weigh
from test_cs_sparse_weights import _cs, _mint_row
from test_item135_consolidation import _seed_store_rows
from test_sleep_implicit_raising import _reload, _sleep
from test_structural_checkpoint import _model_with


def _operand(*ids):
    return ConceptSet(torch.tensor(ids), torch.tensor([[1., 0.]] * len(ids)))


def _oracle(owner, reference, rows, *, downward):
    """Fixtures use one native seat per concept. Preserve physical seat order."""
    ids = reference.ids.new_tensor([owner.concept_id_at_row(row) for row in rows])
    assert ids.unique().numel() == len(rows)
    field = reference.aligned(ids)[:, None, None]
    if downward:
        result = owner._reverse_presence(
            field, observed=torch.ones_like(field), inventory_rows=ids.new_tensor(rows))
    else:
        result = projection_oracle._reference_close(owner, rows, field, geometric=True)
    order = ids.argsort()
    return ConceptSet(ids[order], result[order, 0, 0])


def _read(owner, name, left, right):
    operator = GRAMMAR_LAYER_CLASSES[name]()
    context = Context(owner=owner)
    out = operator.compose_extend(left, right, context=context)
    return (out, *operator.generate_extend(out, left, right, context=context))


def _no_graph(*args, **kwargs):
    pytest.fail('grammar read used a graph projection')


def _check(monkeypatch, owner, name, left, right, *, inputs=()):
    with monkeypatch.context() as patch:
        patch.setattr(Extension, 'project_reference', _oracle)
        expected = _read(owner, name, left, right)
    with monkeypatch.context() as patch:
        patch.setattr(FieldProjection, 'close', _no_graph)
        patch.setattr(owner, '_reverse_presence', _no_graph)
        patch.setattr(owner, 'cs_reverse_presence', _no_graph)
        actual = _read(owner, name, left, right)
    for a, e in zip(actual, expected, strict=True):
        assert a.missing == e.missing
        assert torch.equal(a.ids, e.ids)
        torch.testing.assert_close(a.values, e.values, rtol=0, atol=0)
    if inputs:
        oracle = torch.autograd.grad(expected[0].values.sum(), inputs)
        measured = torch.autograd.grad(actual[0].values.sum(), inputs)
        for derivative, target in zip(measured, oracle, strict=True):
            assert target.abs().sum() > 0
            torch.testing.assert_close(derivative, target, rtol=0, atol=0)
    return actual


def test_signed_diamond_multi_operand_grammar_reads(monkeypatch):
    owner = _cs(nS=64, order=3)
    ids = [owner.new_concept() for _ in range(5)]
    a, b, x, y, z = [_mint_row(owner, order, cid)
                     for order, cid in zip((0, 0, 1, 1, 2), ids, strict=True)]
    readable(owner, a, b, x, y, z)
    for target, source, amount in ((x, a, .75), (x, b, -.5), (y, a, .25),
                                    (y, b, .625), (z, x, 1.), (z, y, -.75)):
        weigh(owner, owner.add_concept_edge(target, source), abs(amount), negated=amount < 0)
    lower = ConceptSet(torch.tensor(ids[:2]), torch.tensor([[.875, .25], [.125, .75]]))
    upper = ConceptSet(torch.tensor(ids[2:]), torch.tensor([[.25, 0.], [.125, .25], [1., .5]]))
    for name in ('part', 'overlap', 'connected', 'complement', 'internalIdentity'):
        _check(monkeypatch, owner, name, lower, upper)
    for name in ('whole', 'underlap', 'externalIdentity'):
        _check(monkeypatch, owner, name, upper, lower)
    # Distinct sources with one shared ancestor must have a common witness.
    common = _check(monkeypatch, owner, 'underlap', _operand(ids[0]), _operand(ids[1]))[0]
    assert common.aligned(torch.tensor([ids[3]]))[0, 0] > 0


@pytest.mark.parametrize('pair', [(.8, .2), (.2, .8)])
def test_read_after_compaction_sleep_and_fresh_checkpoint(monkeypatch, tmp_path, pair):
    owner, _, part, whole, _, _ = _seed_store_rows()
    memory = LTM0(owner.nDim, capacity=16)
    memory.append_idea(torch.ones(owner.nDim), trust=.5)
    memory.parts.add(part, whole, truth_plus=pair[0], truth_minus=pair[1])
    left, right = _operand(whole), _operand(part)
    assert not _check(monkeypatch, owner, 'whole', left, right)[0].values.any()
    # Compact out the unrelated idea. The remembered assertion survives.
    memory.compact_rows(())
    memory = _reload(memory, tmp_path / 'memory.pt')
    assert len(memory) == 0 and len(memory.parts) == 1
    assert _sleep(owner, memory)['admitted'] == 1
    learned = _check(monkeypatch, owner, 'whole', left, right)
    assert learned[0].values[0, int(pair[1] > pair[0])] > 0
    path = tmp_path / 'concepts.pt'
    _model_with(owner, SimpleNamespace()).save_weights(path)
    fresh = _cs(nS=64, order=3)
    assert _model_with(fresh, SimpleNamespace()).load_weights(path)
    restored = _check(monkeypatch, fresh, 'whole', left, right)
    for old, new in zip(learned, restored, strict=True):
        assert torch.equal(old.ids, new.ids)
        assert torch.equal(old.values, new.values)


@pytest.mark.parametrize('operation', ['part', 'whole'])
def test_credit_through_projection_and_update(monkeypatch, operation):
    owner, store, part, whole, source, target = _seed_store_rows()
    position = owner.add_concept_edge(target, source)
    _, sigma, _ = store.sigma_of(target)
    left, right = _operand(part), _operand(whole)
    if operation == 'whole':
        left, right = right, left
    right.values[0, 0] = .5
    right.values.requires_grad_()
    inputs = (right.values, sigma.value) if operation == 'whole' else (right.values,)
    answers = []
    for weight in (.75, .25):
        weigh(owner, position, weight)
        result = _check(monkeypatch, owner, operation, left, right, inputs=inputs)
        answers.append(result[0].values.detach().clone())
    if operation == 'whole':
        assert answers[0][0, 0] > answers[1][0, 0]


def test_immediate_boundary_excludes_a_third_constituent():
    from test_query_vp_boundaries import _context, _signature
    cs = _cs(nS=64, order=3)
    a, b, c, w = ids = [cs.new_concept() for _ in range(4)]
    rows = [_mint_row(cs, order, cid) for order, cid in zip((0, 0, 0, 1), ids)]
    readable(cs, *rows)
    for row in rows[:2]:
        weigh(cs, cs.add_concept_edge(rows[3], row), .75)
    op = _signature('boundary', 'argin1', 'argin2')
    def ask():
        return op.invoke(_context(cs), ('sym', a), ('sym', b))
    clean = ask()
    assert clean['support_true'] == .75 and clean['witnesses'] == (w,)
    weigh(cs, cs.add_concept_edge(rows[3], rows[2]), .5)
    contaminated = ask()
    assert contaminated['support_true'] == 0 and contaminated['support_false'] == .5


def test_placement_and_covered_product_profiles():
    from CodeProjection import upper
    cs = _cs(nS=64, order=2)
    a, b, w = ids = [cs.new_concept() for _ in range(3)]
    rows = [_mint_row(cs, order, cid) for order, cid in zip((0, 0, 1), ids)]
    readable(cs, *rows)
    weigh(cs, cs.add_concept_edge(rows[2], rows[0]), .75)
    for covered in (False, True):
        if covered:
            cs._concept_allocator.layer(0).symbol_table.admit(rows[0], b, .5)
        evidence = torch.tensor([[.5, .25], [.125, .5], [0., 0.]])
        torch.testing.assert_close(upper(cs, rows, evidence),
                                   projection_oracle._reference_close(cs, rows, evidence),
                                   rtol=0, atol=0)


def test_fractional_pi_is_finite_at_silent_inputs():
    from CodeProjection import upper
    cs = _cs(nS=64, order=2)
    ids = [cs.new_concept() for _ in range(3)]
    rows = [_mint_row(cs, order, cid) for order, cid in zip((0, 0, 1), ids)]
    readable(cs, *rows)
    weigh(cs, cs.add_concept_edge(rows[2], rows[0]), .75)
    store = cs._concept_allocator.layer(0)
    store.symbol_table.admit(rows[0], ids[1], .5)
    signals = torch.tensor([[.75, 0.], [0., 0.], [0., 0.]], requires_grad=True)
    out = upper(cs, rows, signals, geometric=True)
    assert not out[2].any()
    grad, = torch.autograd.grad(out.sum(), signals)
    assert torch.isfinite(grad).all()
    assert torch.equal(grad[:2], torch.ones_like(signals[:2]))
