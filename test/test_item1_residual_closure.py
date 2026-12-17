"""Native thought and boundary regression checks."""
from types import SimpleNamespace
import pytest
import torch


def execute(model, registry, name, *refs):
    from QueryWork import QueryWorkBudget
    with model._query_boundary_scope((0,)):
        request = registry.form(name, *refs)
        context = model._thought_grammar_context(request, row=0, work=QueryWorkBudget(256), continuation=None)
        return registry.execute(request, context).evidence


@pytest.mark.parametrize('op', ['part', 'is-a', 'has-a'])
def test_signed_containment(op):
    from test_item6_2_thinking import world
    model, registry, store, (a, b, _) = world()
    cs = model.conceptualSpace
    with torch.no_grad():
        for ref in (a, b):
            cs.similarity_codebook.W[cs.symbol_seat(ref[1])].fill_(.5)
    store.append_relation(a[1], b[1], truth_plus=.6, truth_minus=.4)
    out = execute(model, registry, op, *((b, a) if op == 'has-a' else (a, b)))
    assert (out['support_true'], out['support_false']) == pytest.approx((.6, .4))
    assert out['witnesses']


def test_exist_reads_the_named_extension(existence_grammar):
    from test_item6_2_thinking import world
    from Memory import LTM0
    model, registry, _, (a, _, _) = world(grammar_file=existence_grammar)
    width = model.conceptualSpace.outputShape[-1]
    store = LTM0(width, capacity=8, percept_width=width, episodic_concepts=4)
    store._concept_owner = lambda: model.conceptualSpace
    model.symbolSpace.ltm_store = store
    for trust in (.8, -.6):
        store.append_idea(torch.zeros(width), trust=trust)
    store.episodic_concepts[:2, 0] = a[1]
    store.episodic_values[:2, 0] = torch.tensor([.5, 1.])
    out = execute(model, registry, 'exist', a)
    assert (out['support_true'], out['support_false']) == pytest.approx((.4, .6))


def test_conceptual_luminosity_delegates_both_measures():
    from Spaces import ConceptualSpace
    truth = SimpleNamespace(luminosity=lambda: .4, consistency=lambda **kw: (.75, ['conflict']))
    model = SimpleNamespace(symbolSpace=SimpleNamespace(truth_layer=truth))
    space = SimpleNamespace(_model=model)
    assert ConceptualSpace.luminosity(space) == dict(luminosity=.4, consistency=.75, contradictions=['conflict'])


def test_functional_deposit_preserves_input_storage():
    from Memory import STMChunks as C
    state = C.empty(2, 3, 4)
    old = [t.clone() for t in state]
    out, _ = C.deposit(state, torch.ones(2, 4), torch.tensor([True, False]))
    for source, snapshot in zip(state, old, strict=True):
        assert torch.equal(source, snapshot)
    pointers = {t.untyped_storage().data_ptr() for t in state if t.numel()}
    assert all(t.untyped_storage().data_ptr() not in pointers for t in out if t.numel())


def test_attention_excludes_opening_but_keeps_occurrences():
    from CognitiveState import CognitiveState
    live = torch.randn(1, 5, 2)
    opened = torch.ones_like(live)
    state = CognitiveState(live, live, None, None, opened, base_symbols=3, percept_slots=2)
    visible = state.for_attention()
    assert not visible.opened[:, :3].any()
    assert visible.opened[:, 3:].all() and state.opened.all()
    assert visible.symbols is live and visible.primed is live


@pytest.mark.parametrize('opened', [True, False])
def test_intuit_uses_selected_premise(monkeypatch, opened):
    from test_thought_infer import setup
    from Understanding import ConceptualField
    from SentenceField import publish
    from IntuitionField import open_field
    from ConceptSpread import open_prediction
    model, registry, _, refs = setup()
    owner = model._concept_owner()
    object.__setattr__(model, 'conceptualSpaces', (owner,))
    ids = torch.tensor([ref[1] for ref in refs])
    span = torch.tensor([[[0, 1]]])
    field = ConceptualField(ids, torch.zeros(len(ids), 1, 1, 2), span, span, None)
    if opened:
        publish(model, open_field(model, field))
        open_prediction(model, torch.tensor([True]))
    weights = torch.ones(owner._order_caps()[0])
    weights[owner._concept_allocator.layer(0).concept_rows(ids)[1]] = -1
    monkeypatch.setattr(owner.intuit_map, 'forward', lambda x: x[:, 0] * weights)
    for ref, expected in zip(refs[:2], [(1., 0.), (0., 1.)]):
        from Meaning import ConceptualMeaning
        premise = ConceptualMeaning.from_description(registry._payload(ref), role_refs=(ref, None, None))
        out = execute(model, registry, 'intuit', premise)
        assert (out['support_true'], out['support_false']) == expected
        assert out['knowing_written'] is opened


def test_part_reads_taxonomy_when_no_direct_record():
    from test_grammatical_query_vps import _world
    _, registry, a, b, context = _world()
    out = registry.execute(registry.form('part', a, b), context).evidence
    assert out['evidence_kind'] == 'taxonomy'
    from Layers import Ops
    degree = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
    assert out['support_true'] == degree and out['support_false'] == 0
    assert out['witnesses']


@pytest.mark.parametrize('checkpoint_after', [False, True])
def test_training_boundary_sleeps_unless_final_save_owns_it(monkeypatch, tmp_path, checkpoint_after):
    from Models import BaseModel, ProjectPaths
    calls = []
    model = SimpleNamespace(name='training', parameters=lambda: (),
                            runTrial=lambda **kw: calls.append('trial') or [1.],
                            sleep=lambda: calls.append('sleep'))
    monkeypatch.setattr(ProjectPaths, 'output_path', lambda name: tmp_path / name)
    BaseModel.run(model, numTrials=2, checkpoint_after=checkpoint_after)
    assert calls == ['trial', 'trial'] + ([] if checkpoint_after else ['sleep'])


def test_serve_sleeps_before_compilation(monkeypatch):
    import serve
    import util
    from Models import BaseModel
    calls = []
    model = SimpleNamespace(eval=lambda: calls.append('eval'), sleep=lambda: calls.append('sleep'))
    monkeypatch.setattr(BaseModel, 'load_config', lambda path: {})
    monkeypatch.setattr(BaseModel, 'from_config', lambda path, data: (model, {}))
    monkeypatch.setattr(util, 'compile', lambda m: calls.append('compile') or m)
    assert serve._load_model()[0] is model
    assert calls == ['eval', 'sleep', 'compile']


def test_lookup_does_not_invalidate_geometry_saved_for_backward():
    from Spaces import Codebook
    # A derived read may change the value at the very seat a previous
    # projection retained. Publication belongs to the cache refresh boundary.
    weights = torch.eye(3)
    geometry = SimpleNamespace(derive=lambda idx, b: torch.ones(3))
    book = SimpleNamespace(W=weights, mereology=geometry)
    point = torch.ones(3, requires_grad=True)
    loss = (point @ weights.detach()).sum()
    assert Codebook.lookup_rows(book, 0).eq(1).all()
    loss.backward()
    torch.testing.assert_close(point.grad, torch.ones(3), rtol=0, atol=0)
    with torch.no_grad():
        Codebook.lookup_rows(book, 0)
    assert weights[0].eq(1).all()

def test_direct_part_is_bounded_but_is_part_reports_the_witness():
    from Layers import Ops
    from test_item6_2_thinking import world
    model, registry, store, (a, b, _) = world()
    cs = model.conceptualSpace
    with torch.no_grad():
        for i, ref in enumerate((a, b)):
            code = cs.similarity_codebook.W[cs.symbol_seat(ref[1])]
            code.zero_()
            code[i] = 1.
    store.append_relation(a[1], b[1], truth_plus=.75, truth_minus=.25)
    cap = float(Ops.part(registry._payload(a), registry._payload(b), scalar=True))
    assert cap < .75
    known = execute(model, registry, 'part', a, b)
    from ThoughtFaces import is_part
    from QueryWork import QueryWorkBudget
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(registry.form('part', a, b), row=0,
                                                 work=QueryWorkBudget(256), continuation=None)
        heard = is_part(context, dict(argin1=a, argin2=b))
    assert (known['support_true'], known['support_false']) == pytest.approx((cap, .25))
    assert (heard['support_true'], heard['support_false']) == pytest.approx((.75, .25))
    assert known['witnesses'] == heard['witnesses'] and heard['witnesses']
