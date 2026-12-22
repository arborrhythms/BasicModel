"""Producer certificates for the five findings of the whole-path review."""
import pytest
from types import SimpleNamespace as NS, MethodType

import torch


def test_output_retains_last_active_sentence_per_stream():
    from Output import AnswerConstruction
    from SentencePath import keep_output

    model = NS()
    def path(values, texts, actions):
        x = torch.tensor(values, dtype=torch.float32)[:, None, :]
        return NS(construction=AnswerConstruction(x, None, x, x, x, (), texts),
                  output_trace=(torch.tensor(actions),))
    first = path([[1., 2.], [3., 4.]], ('first', 'earlier'), [[1, 2], [3, 4]])
    second = path([[0., 0., 0.], [5., 6., 7.]], ('', 'last'), [[-1, -1, -1], [5, 6, 7]])
    keep_output(model, first, torch.tensor([True, True]))
    keep_output(model, second, torch.tensor([False, True]))
    assert model._kept_path_output.texts == ('first', 'last')
    for name in ('actual', 'concepts', 'percepts', 'surface'):
        torch.testing.assert_close(getattr(model._kept_path_output, name)[:, 0],
                                   torch.tensor([[1., 2., 0.], [5., 6., 7.]]))
    assert model._kept_path_output_actions.tolist() == [[1, 2, -1], [5, 6, 7]]


def test_only_the_admitted_reconstruction_trains_at_sentence_exit():
    from Layers import Error
    from SentencePath import objectives
    active = torch.ones(1, dtype=torch.bool)
    parameter = torch.nn.Parameter(torch.tensor(1.))
    errors = Error(row_mask=active)
    for name, category, owner in (
        ('reconstruction', 'reconstruction', 'reconstruction'),
        ('expectation', 'expectation', 'expectation'),
        ('compose.lesson', 'grammar', 'compose_lesson'),
        ('generate.lesson', 'grammar', 'generate_lesson'),
        ('attention', 'other', 'attention'),
        ('regularizer', 'reg', 'reconstruction')):
        errors.add(name, parameter[None], category=category, objective=owner)
    errors.add('answer', parameter[None], category='prediction', objective='output')
    costs = objectives(NS(registry=errors, parts=torch.tensor([[1., 1., 1.]])), active)
    for name in ('reconstruction', 'expectation', 'compose_lesson', 'generate_lesson',
                 'attention', 'penalty.reconstruction', 'penalty.expectation', 'penalty.attention',
                 'output', 'penalty.output'):
        torch.testing.assert_close(costs[name], parameter)


def test_reconstruction_gradient_follows_the_sentences_present_streams():
    from Layers import Error
    from SentencePath import objectives
    active = torch.tensor([True, True, False])
    value = torch.ones(3, requires_grad=True)
    errors = Error(row_mask=active)
    errors.add('reconstruction_order_zero', value, category='reconstruction')
    costs = objectives(NS(registry=errors, parts=torch.zeros(3, 3)), active)
    costs['reconstruction'].backward()
    torch.testing.assert_close(value.grad, torch.tensor([.5, .5, 0.]))


def test_free_percept_reconstruction_excludes_omitted_places(monkeypatch):
    import SentenceField
    from Layers import Error
    from Understanding import ConceptualField
    active = torch.ones(1, dtype=torch.bool)
    predicted = torch.tensor([[[2.], [0.]]], requires_grad=True)
    observed = torch.tensor([[[1.], [9.]]])
    field = ConceptualField(torch.tensor([0]), torch.ones(1, 1, 2, 2),
        torch.tensor([[[0., 1.], [1., 2.]]]), torch.ones(1, 2, 2), None)
    nothing = NS(amounts=torch.zeros(1, 2, 256))
    first = NS(_reconstruction_percepts=predicted, materialize=lambda: predicted.transpose(1, 2),
               _radix_activity=nothing)
    model = NS(_staged_concepts_in=observed.transpose(1, 2),
        _omission_targets={'raw': observed.transpose(1, 2), 'bytes': torch.tensor([[False, True]])},
        loss=NS(reconstruction_scale=1.), _input_reconstructions={},
        perceptualSpace=NS(percept_store=NS(get_id=lambda raw: raw[0] if raw[0] < 16 else None,
                                            inverse_table=[bytes([v]) for v in range(16)],
                                            _basis=NS(lookup_rows=lambda rows: torch.eye(16)[rows]))))
    def loss(value, target, *, registry, name, weight):
        registry.add(name + '.what', (value - target).square().sum((1, 2)), objective='reconstruction')
    model._reverse_event_loss = loss
    record = NS(open_field=field, word_values=observed, word_valid=torch.ones(1, 2, dtype=torch.bool),
                percept_expected=torch.zeros_like(observed), depths=torch.ones(1, 1), sentence=0)
    errors = Error(row_mask=active)
    SentenceField.charge(model, errors, 'reconstruction_order_zero', first, field, active, hidden=False)
    SentenceField.reconstruct(model, record, errors, active, second=first)
    value = errors._value(errors._terms['reconstruction.free_percept']).sum()
    torch.testing.assert_close(value, torch.tensor(1.))
    gradient, = torch.autograd.grad(value, predicted)
    torch.testing.assert_close(gradient, torch.tensor([[[2.], [0.]]]))


@pytest.mark.usefixtures('taught_models')
def test_partial_omission_admits_only_the_visible_form_parts(tmp_path, monkeypatch):
    from Omission import Draw
    from WordIdentity import base_atoms
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=32, training_overrides={'reconstructionPlacement': 'eager'},
        )
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    # Under the taught cut the space is a unit of its own: gamma is unit 2.
    g = 2
    def hide(valid, *, training):
        forms = torch.zeros_like(valid)
        forms[:, g, 0] = valid[:, g, 0]
        return Draw(torch.zeros(valid.shape[:2], dtype=torch.bool), forms,
                    torch.zeros(len(valid), dtype=torch.long))
    monkeypatch.setattr(model.omission, 'draw', hide)
    try:
        source = model.inputSpace.prepInput(['alpha gamma'])
        model.runBatch(train=True, optimizer=model.getOptimizer(lr=.003), batchSize=1,
                       batch_override=(source, torch.empty(1, 0)))
        identity = model.perceptualSpace.percept_store.identity
        parts = base_atoms(b'gamma')
        assert b'gamma' not in identity.words
        # Every delivered byte is seated before the sentence, a hidden one too.
        assert all(part in identity.atoms for part in parts)
        ids = model.inputSpace._ar_word_part_ids[0, g]
        assert int(ids[0]) == -1 and bool((ids[1:len(parts)] >= 0).all())
        assert bool(model.inputSpace._ar_embedded_N[0, g, :identity.width].any())
        # The hidden target is the word's visible reading: its cover by the existing byte parts.
        ps = model.perceptualSpace
        rows = ps.form_part_rows[torch.tensor(list(b'gamma'))][None, None]
        offsets = torch.arange(len(b'gamma'))[None, None]
        visible = ps.synthesize_word_parts(rows, torch.ones_like(rows, dtype=torch.bool), offsets)
        torch.testing.assert_close(model._omission_targets['word_values'][0, g, :ps.nWhat],
                                   visible[0, 0, :ps.nWhat], rtol=0, atol=0)
        assert model._omission_targets['word_bytes'][0][g] == b'gamma'
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_extension_attachment_keeps_reference_plans_on_the_scored_clause(tmp_path, monkeypatch):
    from test_item18_expect import lesson
    from ClauseRow import Clause, Composition
    from Meaning import ConceptualMeaning
    from Understanding import ConceptualField
    from SentenceUnderstanding import SentenceUnderstanding
    import Models
    model = lesson(tmp_path, monkeypatch)
    owner = model._concept_owner()
    point = owner.similarity_codebook.W.new_zeros(owner.nDim)
    point[0] = 1.
    # The ownership mechanism receives a declared completed binding. The
    # learned chooser is not required to create a reference site for this test.
    clause = Clause(ConceptualMeaning.from_description(point), point=point, order=1,
        composition=Composition(point, order=1), reference_request=dict(mode='bind',
            leaves=(0, 1, 2, 3), cue=point*0, predicate=point, content=point,
            role=0, compose_bind=0))
    original_boundary = Models._boundary_observation_view
    def boundary(*args, clauses, **kwargs):
        result = original_boundary(*args, clauses=clauses, **kwargs)
        clauses[0] = clause
        return result
    monkeypatch.setattr(Models, '_boundary_observation_view', boundary)
    monkeypatch.setattr(model, '_capture_reading_programs',
        lambda *, closing_depths, **kw: (None, {0: (None,)}, closing_depths.tolist()))
    root = point[None]
    depth = torch.ones(1, dtype=torch.long)
    lang = [None]*31
    lang[6], lang[10], lang[11] = root[:, None], root.repeat(1,3)[:, None], depth[:, None]
    # This fixture supplies its completed clause directly, with no arrivals
    # or chooser events. Supply the native carry's empty cost columns too.
    model.inputSpace._word_active_mask = torch.ones(1, 4, dtype=torch.bool)
    lang[15] = torch.full((1, 12), -1, dtype=torch.long)
    lang[27] = torch.full((1, 12), -1, dtype=torch.long)
    lang[28] = torch.full((1, 4, 3), -1, dtype=torch.long)
    lang[29] = torch.zeros(1, 12, dtype=torch.long)
    field = ConceptualField(torch.empty(0,dtype=torch.long), point.new_zeros(0,1,4,2),
        point.new_zeros(1,4,2), point.new_zeros(1,4,2), None)
    record = SentenceUnderstanding(root,root[:,None].expand(-1,3,-1),depth,root[:,None],
        depth[:,None],root[:,None].expand(-1,4,-1),torch.full((1,4),-1),
        torch.ones(1,4,dtype=torch.bool),None,torch.tensor(0),open_field=field)
    model._component_reading = True
    checked = []
    try:
        observation = model._sentence_observation((tuple(v[:1] for v in owner.stm.state),lang,None),0,
            torch.ones(1,dtype=torch.bool),record=record)
        for scored, plan in zip(observation['clauses'], observation['reference_plans']):
            nodes = set()
            def visit(node):
                if node is None or id(node) in nodes:
                    return
                nodes.add(id(node))
                for child in (*node.children, *node.companions):
                    visit(child)
            visit(scored)
            for item in plan['items']:
                if item.get('parent') is None and not item.get('lexical'):
                    assert id(item.get('source_node', item['node'])) in nodes
                    checked.append(item)
        assert checked
        assert observation['clauses'][0] is not clause
    finally:
        model.End(); model.symbolSpace.soft_reset()


def test_sentence_inverts_the_live_open_field_once_after_its_looks(tmp_path, monkeypatch, eager_reading):
    """The sentence's reconstruction is the pump's own prediction, rendered
    once from the live open field when its looks are done (23087a81f7), and
    scored after that; no inverse runs ahead of the looks."""
    import SentenceField
    import SentencePath
    from SentenceAttends import Attends
    from test_item17_echo import echo
    from test_item17_places import model_for, nominate

    model = model_for(tmp_path, monkeypatch)
    try:
        nominate(model, ('Felix', 'This', 'is', 'This is Felix.'))
        data = model.inputSpace.data
        monkeypatch.setattr(data, 'has_supervised_outputs', True)
        monkeypatch.setattr(data, 'text_answers', {'train': ['Felix'], 'validation': []})
        reconstruct, look, objectives = SentenceField.reconstruction, Attends.run, SentencePath.objectives
        opened, events, returned = [], [], []

        def inverted(owner, field, **kwargs):
            assert any(live is field for live in owner._sentence_open_fields.values())
            surface = reconstruct(owner, field, **kwargs)
            opened.append(field)
            returned.append(surface.materialize().detach().clone())
            events.append('inverse')
            return surface

        def observed(path, **kwargs):
            # Nothing is inverted ahead of the looks, nor within them.
            assert not opened
            events.append('look')
            read = look(path, **kwargs)
            assert not opened
            return read

        def measured(path, active, **kwargs):
            costs = objectives(path, active, **kwargs)
            # The reconstruction goes down from the open field's values after
            # priming (ConceptualField.primed); its evidence is gathered from them.
            # The read is off the tape (local learning, 4011121613), so the
            # dependence is shown by the inverse itself: the same field with
            # nothing primed gives a different surface.
            assert not costs['reconstruction'].requires_grad
            field = opened[0]
            emptied = reconstruct(model, field.with_changes(primed=torch.zeros_like(field.primed)))
            assert bool(field.primed.abs().sum() > 0)
            assert not torch.equal(emptied.materialize(), returned[0])
            torch.testing.assert_close(path.observation['input_reconstruction'].event, returned[0])
            events.append('cost')
            return costs

        monkeypatch.setattr(SentenceField, 'reconstruction', inverted)
        monkeypatch.setattr(Attends, 'run', observed)
        monkeypatch.setattr(SentencePath, 'objectives', measured)
        echo(model, 0, 'This is Felix.', train=True, optimizer=model.getOptimizer())
        assert events.count('inverse') == 1 and 'look' in events
        assert events[0] == 'look' and events[-2:] == ['inverse', 'cost']
    finally:
        model.End()
