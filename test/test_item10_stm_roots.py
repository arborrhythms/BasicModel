"""Item 1.0: ordered pass-through seats, sharing, suspension and sentence quota."""
import pytest
import torch

from CognitiveState import CognitiveState
from Memory import STMChunks as C, MediumTermMemory
from Models import sentence_memory_limit
from TemporaryPools import BindSymbolLinks
from test_item14_stm_tree import choice


def put(state, point, row):
    return C.deposit(state, point, torch.ones(len(point), dtype=torch.bool),
                     row=torch.full((len(point),), row), order=99)


def join(state, value, operator, order=1):
    selected = choice(1, torch.ones(len(value), dtype=torch.bool), candidate=value)
    selected.operator = torch.full((len(value),), operator)
    selected.order = torch.full((len(value),), order)
    return C.apply_choice(state, selected)


def test_suspended_verb_resumes_on_a_new_operand_in_both_orders(monkeypatch):
    from types import SimpleNamespace
    from Language import ChangeLayer
    from TreeRead import prediction_operands
    from util import TheXMLConfig
    monkeypatch.setitem(TheXMLConfig.data['architecture'], 'verbSpectrum', True)
    verb = ChangeLayer(8, 8)
    with torch.no_grad():
        verb._verb_spec.weight.copy_(torch.eye(8))
        verb._verb_spec.bias.fill_(.3)
    # The same object, a different object, and reversed agent/patient.
    alec, bea, cam, helps, carries, box = torch.eye(8)[:6] * .45
    subjects = torch.stack((alec, alec, bea))
    objects = torch.stack((bea, cam, alec)).requires_grad_()
    action = helps.expand_as(subjects)
    language = SimpleNamespace(parts_of_speech=SimpleNamespace(
        operations=('pending', 'modifier'), _operation_symbols=torch.tensor([8, 9])))
    gate = torch.ones(3, dtype=torch.bool)
    cog = CognitiveState.from_open(torch.zeros(3, 12, 2))
    state = C.empty(3, 4, 8, nodes=10, order_caps=(8, 4))
    state, _ = put(state, action, 3)
    state, _ = put(state, subjects, 0)
    state = join(state, verb.apply_verb(subjects, action), 8)
    assert not C.closed(state, pending=8, modifier=9).any()
    _, view = cog.with_tree(state)
    suspended = view.symbols(view.roots[:, 0])
    # Build the second phrase separately while the application waits.
    state, _ = put(state, carries.expand_as(objects), 4)
    state, _ = put(state, objects, 1)
    cue, ready, _, anchor, found = prediction_operands(language, state)
    assert found.all() and not ready.any()
    assert torch.equal(view.symbols(anchor), suspended)
    relative = verb.apply_verb(objects, carries.expand_as(objects))
    state = join(state, relative, 10)
    state, _ = put(state, box.expand_as(objects), 5)
    state = join(state, verb.apply_verb(relative, box.expand_as(objects)), 11)
    field, view = cog.with_tree(state)
    assert field.symbols[torch.arange(3), suspended, 0].eq(1).all()
    assert view.values.data_ptr() == state[C.BUFFER].data_ptr()
    argument = view.symbols(view.roots[:, 1])
    assert view.order(suspended).eq(1).all()
    state = view.resume(suspended, gate)
    assert torch.equal(view.symbols(C.at(state)), suspended)
    _, view = cog.with_tree(state)
    state = view.resume(argument, gate)
    # Only the two symbol addresses survive suspension. Use the actual
    # verbal transform on the new object, not the old activation again.
    _, view = cog.with_tree(state)
    cue, ready, current, anchor, found = prediction_operands(language, state)
    assert ready.all() and found.all()
    assert torch.equal(view.symbols(anchor), suspended)
    assert torch.equal(view.symbols(current), argument)
    phrase = view.read(view.symbols(anchor))
    operand = view.read(view.symbols(current))
    assert not torch.equal(phrase[0], phrase[2])
    state = join(state, verb.apply_verb(operand, phrase), 9)
    assert C.closed(state, pending=8, modifier=9).all()
    clause = C.clause(state)
    rows = torch.arange(3)
    root = clause['root']
    assert torch.equal(view.symbols(clause['children'][rows, root]), torch.stack((suspended, argument), 1))
    actual = clause['nodes'][rows, root]
    direct = verb.apply_verb(verb.apply_verb(verb.apply_verb(objects, carries.expand_as(objects)),
                                            box.expand_as(objects)), verb.apply_verb(subjects, action))
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    assert not torch.equal(actual[0], actual[1]) and not torch.equal(actual[0], actual[2])
    assert clause['orders'][rows, root].eq(1).all()
    assert C.orders(state)[:, :2].eq(0).all()
    assert state[C.RULE][:, :2].eq(-1).all()
    assert torch.autograd.grad(actual.sum(), objects)[0].abs().sum() > 0


def test_telescope_attachments_share_the_same_seats_until_last_release():
    man, scope, saw = torch.eye(8)[:3, None]
    gate = torch.tensor([True])
    state = C.empty(1, 4, 8, order_caps=(8, 4))
    state, noun = put(state, man, 0)
    state, tool = put(state, scope, 1)
    state = join(state, man + scope, 8)
    first = C.root(state)
    state = C.resume(state, noun, gate)
    state, seeing = put(state, saw, 2)
    state = join(state, man + saw, 9)
    state = C.resume(state, tool, gate)
    state = join(state, man + saw + scope, 10)
    roots = state[C.ROOTS]
    assert roots.tolist() == [[2, 5, -1, -1]]
    refs = BindSymbolLinks.tree_references(roots, state[C.CHILDREN])
    assert refs.tolist()[0][:6] == [2, 2, 1, 1, 1, 1]
    assert sorted(C.prefix(state)[0, :6].tolist()) == list(range(6))
    record = C.clause(state)
    assert record['held'].sum() == 3
    state = C.dequeue(state, gate)
    kept = C.clause(state)
    assert kept['held'].sum() == 5
    assert kept['children'][0, 5].tolist() == [4, int(tool)]
    assert kept['children'][0, 4].tolist() == [int(noun), int(seeing)]
    state, reused = put(state, -saw, 3)
    assert torch.equal(reused, first)
    torch.testing.assert_close(C.clause(state)['nodes'], kept['nodes'])
    torch.testing.assert_close(record['nodes'][0, first], man + scope)
    state = C.dequeue(state, gate)
    assert C.held(state).sum() == 1
    assert not C.held(C.dequeue(state, gate)).any()


def test_mtm_identity_seats_survive_independent_tree_release():
    mtm = MediumTermMemory(8, horizon=4, streams=2, concept_dim=8)
    links = mtm.bind_links
    cog = CognitiveState.from_open(torch.zeros(2, 12, 2))
    a, b = (dict(occ_id=i, intension=torch.eye(8)[i]) for i in (0, 1))
    symbol, slot = links.bind(0, a, b, base_symbols=12)
    state, _ = put(C.empty(2, 2, 8), torch.ones(2, 8), 0)
    field, view = cog.with_tree(state, links.tail_activations())
    assert view.base == 12 + links.bind_slots
    assert view.symbols(view.roots)[:, 0].eq(view.base).all()
    assert field.symbols[0, symbol, 0] > 0 and links.sigma_active.sum() == 1
    state = C.dequeue(state, torch.tensor([True, False]))
    after, _ = cog.with_tree(state, links.tail_activations())
    assert after.symbols[:, view.base, 0].tolist() == [0., 1.]
    torch.testing.assert_close(after.symbols[:, symbol], field.symbols[:, symbol])
    assert links.release_ref(0, slot) == 0 and links.sweep_deleted() == 1


def test_quota_defaults_and_validation():
    assert sentence_memory_limit() == sentence_memory_limit('1') == 1
    assert sentence_memory_limit(2) == 2
    for bad in (0, -1, 1.5, False, 'zero'):
        with pytest.raises(ValueError, match='memoriesPerSentence'):
            sentence_memory_limit(bad)

@pytest.mark.parametrize('limit', [1, 2])
def test_tree_operands_survive_release_sleep_reload_and_recall(tmp_path, limit):
    from Memory import LTM0
    from test_sleep_implicit_raising import _reload, _sleep
    from test_item135_consolidation import _seed_store_rows
    from test_item11_state_and_wff import _clause_of
    cs, *_ = _seed_store_rows(dim=36)  # wide enough for a place and a time
    store = LTM0(cs.nDim, capacity=16)
    basis = torch.eye(cs.nDim)
    state = C.empty(1, 3, cs.nDim, order_caps=(8, 8))
    clauses = []
    for i in range(limit):
        state, _ = put(state, basis[0:1], 0)
        state, _ = put(state, basis[1+i:2+i], i+1)
        state = join(state, basis[4+i:5+i], 8)
        clauses.append(_clause_of(state))
        state = C.dequeue(state, torch.tensor([True]))
        assert not C.held(state).any()
    roots = store.write_wff(clauses, limit=limit)['roots']
    assert len(roots) == limit
    _sleep(cs, store)
    fresh = _reload(store, tmp_path / 'wff.pt')
    for i, root in enumerate(roots):
        _, found = fresh.recall_intension(basis[4+i], top_k=1)
        assert int(found[0]) == root
        left, right = fresh.operands_of(root)
        torch.testing.assert_close(fresh.slots[left], basis[0])
        torch.testing.assert_close(fresh.slots[right], basis[1+i])


@pytest.mark.parametrize('limit', [None, 1, 2])
def test_sentence_quota_applies_to_different_roots_and_resets(tmp_path, monkeypatch, limit):
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_item11_state_and_wff import _script_tree_ops
    from test_item17_places import nominate
    from test_item18_expect import read
    from reading_fixtures import use_eager_reading
    from taught_cut import install, taught_cut
    use_eager_reading(monkeypatch)
    # The quota is measured on two intact operands in each sentence.
    options = dict(stmSentenceReset=True, omissionTarget=1)
    if limit is not None:
        options['memoriesPerSentence'] = limit
    cut = taught_cut()
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1,
        concept_rows=64, dimension=16, ltm_capacity=64,
        language_overrides={'rulesAvailable': 'look done enqueue remember dequeue'},
        architecture_overrides=options)
    try:
        install(model, cut)
        assert model.memories_per_sentence == (limit or 1)
        nominate(model, ('the', 'cat'))
        for text in ('the cat', 'cat the'):
            assert model.wholeSpace.unit_spans_of_bytes(text.encode()) == [(0, 3), (3, 4), (4, 7)]
            with monkeypatch.context() as patch:
                plan = ['remember', 'remember', 'dequeue', 'remember']
                seen, taken = _script_tree_ops(model, patch, plan)
                before = len(model.ltm)
                read(model, text, training=True)
                assert taken == ['enqueue', 'enqueue', *plan], (text, taken)
                counts = [r[0] for r in seen]
                first = counts.index(1)
                assert counts[0] == 0 and counts[first:first+3] == [1, 1, 1]
                assert counts[-1] == (limit or 1)
                assert seen[-1][3] > seen[first][3]
                head = seen[first][1]
                point = head[C.BUFFER][0, C.root(head)[0]]
                assert len(model.ltm) >= before + (limit or 1)
                assert any(torch.allclose(model.ltm.slots[i], model.ltm._fit(point))
                           for i in range(before, len(model.ltm)))
    finally:
        model.End()


def test_presentation_pool_cannot_wrap_over_a_binding_or_retained_symbol():
    links = BindSymbolLinks(1, bind_slots=2, width=8)
    a, b = (dict(occ_id=i, intension=torch.eye(8)[i]) for i in (0, 1))
    _, slot = links.bind(0, a, b)

    def carry():
        return links.initial_loop_carry(1, width=8, device='cpu', dtype=torch.float32)

    def present(pool, i):
        return links.allocate_in_carry(pool, torch.tensor([True]), intension=torch.eye(8)[i:i+1],
                                       order=torch.tensor([1]), evidence=torch.tensor([[1., 0.]]))

    pool = present(present(carry(), 2), 3)
    assert links.sync_from_carry(pool) == 1
    assert links.binding_slot_of(0, 1) == slot
    assert links.add_ref(0, 1) == 2
    assert links.sync_from_carry(present(carry(), 4)) == 0
    torch.testing.assert_close(links.concept_at(0, 1)['intension'], torch.eye(8)[2])
    assert links.release_ref(0, 1) == 1
    assert links.sync_from_carry(present(carry(), 5)) == 1
    torch.testing.assert_close(links.concept_at(0, 1)['intension'], torch.eye(8)[5])


def test_fullgraph_releasing_a_root_keeps_a_shared_child():
    state = C.empty(2, 3, 8)
    gate = torch.tensor([True, False])
    state, shared = put(state, torch.ones(2, 8), 0)
    state, _ = put(state, torch.eye(8)[:2], 1)
    state = join(state, torch.eye(8)[2:4], 8)
    state = C.resume(state, shared, gate)
    release = torch.compile(C.dequeue, backend='eager', fullgraph=True)
    after = release(state, torch.tensor([True, True]))
    assert after[C.ROOTS].tolist() == [[0, -1, -1], [-1, -1, -1]]
    assert C.held(after).sum(1).tolist() == [1, 0]


def test_batched_reference_release_retain_and_reclaim():
    from TemporaryPools import BindSymbolLinks
    links = BindSymbolLinks(2, bind_slots=2)
    links.sigma_active.fill_(True)
    links.sigma_refcount.fill_(1)
    links.sigma_occ.fill_(11)
    links.update_refs(torch.tensor([[-1, 1], [-1, -1]]))
    links.update_refs(torch.tensor([[1, 0], [0, 0]]))
    assert links.sweep_deleted() == 2
    assert links.sigma_refcount.tolist() == [[1, 2], [0, 0]]
    assert links.sigma_occ[1].eq(-1).all()
    assert links.sigma_occ[0].eq(11).all()


def test_attention_reads_live_graph_metadata_and_ordered_edges_without_slot_embedding(monkeypatch):
    from AttentionNetwork import AttentionNetwork
    from LookNetwork import SharedEncoding
    from HostReads import HostReads, accelerator_rules

    state = C.empty(2, 2, 5, nodes=9, order_caps=(6, 6))
    state, _ = put(state, torch.rand(2, 5), 2)
    state, _ = put(state, torch.rand(2, 5), 4)
    state = join(state, torch.rand(2, 5), 7)
    book = torch.nn.Module()
    book.W = torch.rand(12, 5)
    enc = SharedEncoding(12, stack=(2, 5), concept_dim=5, codebook=book)
    layer = torch.nn.Module()
    layer._menu_rows, layer.chooser, layer._rule_owner = torch.arange(4), None, None
    attention = AttentionNetwork(enc, layer, width=8)
    assert not tuple(enc.parameters())
    def forbidden(*args, **kwargs):
        raise AssertionError("the chooser must not re-pack the tree")
    monkeypatch.setattr(C, 'flat_view', forbidden)
    base = CognitiveState.from_open(torch.rand(2, 12, 2))
    cog, bank = base.with_tree(state)
    assert cog.tree is bank
    assert cog.tree.graph is state
    assert bank.evidence.data_ptr() == cog.bind_slice.data_ptr()
    silent = cog.write_bind_seats(torch.zeros_like(cog.bind_slice))
    assert not silent.tree.nodes.evidence.any()
    assert torch.equal(silent.tree.nodes.valid, C.held(state))
    assert cog.tree.nodes.evidence.any()
    nodes = cog.tree.nodes
    for view, column in ((nodes.intension, C.BUFFER), (nodes.concept, C.ROWS),
                         (nodes.activity, C.ACTIVATIONS), (nodes.op, C.OPERATOR),
                         (nodes.state, C.STATE), (nodes.where, C.WHERE), (nodes.when, C.WHEN),
                         (nodes.recency, C.RECENCY), (nodes.remembered, C.REMEMBERED),
                         (nodes.identity, C.IDENTITY), (nodes.children, C.CHILDREN)):
        assert view is state[column]
    assert cog.stored().tree is None
    assert cog.detached().tree.values.data_ptr() == bank.values.data_ptr()
    with accelerator_rules(), HostReads() as reads:
        first = attention(cog).encoded.stm
        moved = list(state)
        moved[C.CHILDREN] = state[C.CHILDREN].clone()
        moved[C.CHILDREN][0] = moved[C.CHILDREN][0].flip(-1)
        moved[C.BUFFER] = state[C.BUFFER].clone()
        moved[C.BUFFER][1, -1] = 999  # unreferenced seat
        other = attention(base.with_tree(tuple(moved))[0]).encoded.stm
    reads.assert_boundary()
    assert not torch.equal(other[0], first[0])
    assert torch.equal(other[1], first[1])
