"""A closing bind's uncovered description reaches R and chooser credit."""
from order_fixtures import force_order
from chunk_fixtures import context as chunk_context
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from ClauseRow import Clause
from Meaning import ConceptualMeaning
from ReferenceContext import SituationAddress, SituationFrame
from MemoryLink import preview_cost as cost
from test_medium_term_memory import keep, mention, snapshot, unchanged
from test_reference_arrivals import world, named, described
from test_reference_choices import noun


def description(atoms, words, point):
    node = noun(atoms, words)
    return replace(node, point=point, meaning=ConceptualMeaning.from_description(point),
        composition=replace(node.composition, point=point),
        reference_request=dict(node.reference_request, content=point))


def sentence_cost(resolver, plans, *, active=None, enabled=True):
    """Exercise the production registration with unrelated objectives zero."""
    from Models import BasicModel
    from Layers import Error
    root = resolver.policy.new_zeros(len(plans), 12)
    active = torch.ones(len(plans), dtype=torch.bool) if active is None else active
    from SentenceUnderstanding import SentenceUnderstanding
    from Understanding import ConceptualField
    empty = ConceptualField(torch.empty(0, dtype=torch.long), root.new_zeros(0,len(plans),1,2),
        torch.zeros(len(plans),1,2,dtype=torch.long), torch.zeros(len(plans),1,2,dtype=torch.long), None)
    record = SentenceUnderstanding(root,root[:,None].expand(-1,3,-1),active.long(),root[:,None],
        active[:,None].long(),root[:,None],torch.zeros(len(plans),1,dtype=torch.long),
        active[:,None],SimpleNamespace(meaning_start=None),torch.tensor(0),open_field=empty)
    observation = dict(reference_plans=plans, entries=(None,)*len(plans),
        clauses=(None,)*len(plans), meanings=(None,)*len(plans),
        arrival_count=active.long())
    model = SimpleNamespace(reconstruct_in_loop=True, _sentence_reconstruction=enabled,
        loss=SimpleNamespace(reconstruction_scale=7.),
        symbol_field_loss_weight=0., symbolSpace=SimpleNamespace(expectation=None),
        inputSpace=SimpleNamespace(_reconstruction_sentence_available=active[:, None]),
        _concept_owner=lambda: resolver.components.owner,
        _publish_sentence_scratch=lambda state: None,
        _trial_understanding=lambda *args: record,
        _tensor_pushed_ideas=root[:, None],
        _last_decoder_byte_identity=root[:,0],
        _input_reconstructions={0: None},
        _sentence_order_zero_field=None, _opening_errors=Error(row_mask=active),
        _sentence_target=None, _sentence_order_zero_reverse=None,
        _sentence_observation=lambda *args, record, incoming_trust: dict(observation, record=record),
        _reconstruct_trial=lambda *args, second, sentence=None, _core_fn=None: (root[:, None], root[:, 0], root[:, 0],
                                         active, root[:, 0]))
    lang = [None]*12
    lang[6], lang[10], lang[11] = root[:, None], root.repeat(1, 3)[:, None], active[:, None]
    # This reference-cost fixture zeros unrelated native reverse terms.
    from unittest.mock import patch
    with patch('SentenceField.reconstruct', model._reconstruct_trial):
        BasicModel._sentence_path_cost(model, (None, lang, None), 0, active)
    return model._sentence_cost_registry


def test_bind_departure_changes_r_keep_and_the_resolvers_score_function():
    from SentenceCredit import components, comparison, score_function
    resolver, store, a, words, _ = world()
    first, _ = keep(resolver, mention(a[0], reference=words['three']))
    frame = SituationFrame.from_row(store.row(first))
    node = description(a, words, a[0]+a[1])
    with torch.no_grad():
        resolver.policy.zero_()
    before = snapshot(resolver)
    greedy = resolver.preview(node, chunk_context(resolver, (frame,)))
    explore = resolver.preview(node, chunk_context(resolver, (frame,)), departure=0)
    assert greedy['items'][0]['own_object']
    selected = explore['items'][0]
    assert not selected['own_object'] and selected['selected'] in selected['candidates']
    assert explore['decisions'][0]['departed']
    registries = [sentence_cost(resolver, [plan]) for plan in (greedy, explore)]
    parts = torch.stack([components(registry, None, torch.zeros(1)) for registry in registries], 1)
    torch.testing.assert_close(parts, torch.tensor([[[0., 0., 0.], [.5, 0., 0.]]]))
    audit = comparison(parts, torch.tensor([True]))
    assert audit['keep_decision'] == ['greedy'] and audit['deciding'] == ['reconstruction']
    decision = explore['decisions'][0]
    probability = decision['probabilities'][decision['selected']].reshape(1, 1)
    loss, _ = score_function(probability, torch.ones(1, 1), torch.ones(1, 1, dtype=torch.bool), audit['costs'])
    loss.sum().backward()
    assert resolver.policy.grad is not None and resolver.policy.grad.abs().sum() > 0
    unchanged(resolver, before)


def test_same_close_alias_charges_the_bound_mention_and_not_the_mint():
    resolver, _, a, words, _ = world()
    first = mention(a[0], reference=words['three'])
    second = description(a, words, a[0]+a[1])
    clause = Clause(ConceptualMeaning.from_description(a[0]+a[1]), point=a[0]+a[1],
        children=(first, second), refs=(('clause', 0), -1, ('clause', 1)))
    before = snapshot(resolver)
    plan = resolver.preview(clause, chunk_context(resolver, ()))
    assert plan['items'][0]['mode'] == 'mint'
    assert plan['items'][1]['selected'] == ('new', 0) and not plan['items'][1]['own_object']
    assert 'value' not in plan['individuals'][('new', 0)]
    torch.testing.assert_close(cost(resolver, [plan], a[:1]), torch.tensor([1./5]))  # The state link contributes its two covered coordinates too.
    unchanged(resolver, before)


def test_named_token_keeps_its_content_before_and_after_the_close():
    from Spaces import _concept_alloc_of
    from ThoughtReferences import bindings, open_slots
    resolver, store, a, words, _ = world()
    owner, word = resolver.components.owner, words['x']
    # An objectless word keeps its native order-zero percept collection.
    with torch.no_grad():
        owner.similarity_codebook.W[owner._concept_row_of(word)].copy_(a[0])
    order = owner._concept_source_order(word)

    def site(leaf):
        node = named(a[0], word)
        return replace(node, point=a[0], order=order,
            meaning=ConceptualMeaning.from_description(a[0]),
            composition=replace(node.composition, point=a[0], order=order, leaves=(leaf,)),
            reference_request=dict(node.reference_request, mode='bind', interpret_leaf=True, leaves=(leaf,),
                                   content=a[0], cue=a[0]))

    first, second = site(0), site(1)
    clause = Clause(ConceptualMeaning.from_description(a[0]), point=a[0],
        children=(first, second), refs=(('clause', 0), -1, ('clause', 1)))
    before, pool = snapshot(resolver), dict(owner.mtm.entries)
    same = resolver.preview(clause, chunk_context(resolver, ()))
    assert first.composition.order == second.composition.order == order == 0
    assert same['items'][0]['own_object'] and same['items'][0]['anonymous']
    assert same['items'][1]['selected'] == ('new', 0)
    assert not same['items'][1]['own_object'] and not same['decisions'][1]['departed']
    record = same['individuals'][('new', 0)]
    assert record.get('kind') is None
    torch.testing.assert_close(record['value'], a[0], rtol=0, atol=0)
    assert same['items'][1]['features'][0, :2].gt(0).all()
    torch.testing.assert_close(sentence_cost(resolver, [same]).total(objective='reconstruction'),
                               torch.zeros(1), rtol=0, atol=0)
    kept = resolver.prepare(clause, same)
    unchanged(resolver, before)
    assert owner.mtm.entries == pool
    for child in kept.children:
        assert bindings(child.meaning)['_forward_references'] == ((0, word),)
        assert ('referent', 0) in open_slots(child.meaning)
    written = {}
    row = store.write_clause(kept,   written_rows=written)
    assert owner.mtm.entries == pool
    retained = snapshot(resolver)
    resolver.commit(same, row, written, document='r10', position=0, training=False)
    unchanged(resolver, retained)
    token = same['items'][0]['reference']
    assert same['items'][1]['reference'] == token
    assert owner.mtm.entries[token].kind is None
    assert owner.mtm.entries[token].count == 2
    torch.testing.assert_close(resolver.token_value(token), a[0], rtol=0, atol=0)

    before, pool = snapshot(resolver), dict(owner.mtm.entries)
    address = SituationAddress(store.occurrence_of(row),
        symbols=written.get(('symbols', id(kept)), ()),
        activations=written.get(('activations', id(kept)), ()))
    later = resolver.preview(site(0), chunk_context(resolver, (address.read(store),)))
    assert later['items'][0]['selected'] == token and not later['items'][0]['own_object']
    assert later['items'][0]['features'][0, :2].gt(0).all()
    torch.testing.assert_close(later['individuals'][token]['value'], record['value'], rtol=0, atol=0)
    torch.testing.assert_close(sentence_cost(resolver, [later]).total(objective='reconstruction'),
                               torch.zeros(1), rtol=0, atol=0)
    unchanged(resolver, before)
    assert owner.mtm.entries == pool


def test_registration_averages_coverage_and_includes_zero_cost_active_rows():
    resolver, store, a, words, _ = world()
    first, _ = keep(resolver, mention(a[0], reference=words['three']))
    plan = resolver.preview(description(a, words, a[0]+a[1]), chunk_context(resolver, (SituationFrame.from_row(store.row(first)),)))
    assert not plan['items'][0]['own_object']
    twice = dict(plan, items=plan['items']*2)
    empty = dict(plan, items=[])
    registry = sentence_cost(resolver, [twice, plan, empty, twice],
        active=torch.tensor([True, True, True, False]))
    torch.testing.assert_close(registry.total(objective='reconstruction'),
        torch.tensor([.5, .5, 0., 0.]))
    assert registry._terms['memory.link_coverage']['count'] == 1
    disabled = sentence_cost(resolver, [twice], enabled=False)
    assert 'reconstruction.reference' not in disabled._terms
    assert 'memory.link_coverage' in disabled._terms  # Every link, independently of the input reconstruction switch.


@pytest.mark.parametrize('ending', ('own', 'mint', 'gap', 'empty', 'arrival', 'covered'))
def test_every_link_uses_coverage_including_arrivals(ending):
    resolver, store, a, words, _ = world(pending_atom=0 if ending == 'empty' else None)
    first, _ = keep(resolver, mention(a[0], reference=words['three']))
    frame = SituationFrame.from_row(store.row(first))
    if ending == 'own':
        plan = resolver.preview(description(a, words, a[1]), chunk_context(resolver, ()))
    elif ending == 'mint':
        plan = resolver.preview(mention(a[1], reference=words['wrong']), chunk_context(resolver, (frame,)))
    elif ending == 'gap':
        plan = resolver.preview(mention(a[1], mode='elision'), chunk_context(resolver, (frame,)))
    elif ending == 'empty':
        # §50/§52: a correct named bind needs nonempty contained content;
        # its reconstruction remainder is empty because the candidate covers it.
        with torch.no_grad():
            resolver.policy.zero_()  # retain the fixture's dummy-to-bind departure
        plan = resolver.preview(described(a[0], words['x']), chunk_context(resolver, (frame,)), departure=0)
        assert not plan['items'][0]['own_object']
    else:
        plan = resolver.preview(description(a, words, a[0]), chunk_context(resolver, (frame,)))
        assert not plan['items'][0]['own_object']
        if ending == 'arrival':
            # Arrivals now use the same link coverage as closing sites.
            plan = dict(plan, arrivals=[dict(plan['items'][0], content=a[1])], items=[])
    before = snapshot(resolver)
    torch.testing.assert_close(cost(resolver, [plan], a[:1]), torch.tensor([1. if ending == 'arrival' else 0.]))
    unchanged(resolver, before)


def test_missing_candidate_coordinates_are_uncovered_description():
    resolver, _, a, words, _ = world()
    node = description(a, words, a[0]+a[-1])
    plan = dict(items=[dict(node=node, selected=('new', 0), mode='bind', content=node.point)],
                individuals={('new', 0): dict(content=a[0, :1])})
    torch.testing.assert_close(cost(resolver, [plan], a[:1]), torch.tensor([.5]))


def test_multileaf_bound_root_keeps_its_own_occurrence():
    from dataclasses import replace
    from ReferenceContext import SituationFrame
    resolver, store, atoms, words, _ = world()
    first, _ = keep(resolver, mention(atoms[0], reference=words['three']))
    antecedent = store.occurrence_of(first)
    node = mention(atoms[0], mode='bind', reference=words['three'])
    node = replace(node, reference_request=dict(node.reference_request, leaves=(0, 1, 2)))
    plan = resolver.preview(node, chunk_context(resolver, (SituationFrame.from_row(store.row(first)),)))
    kept = resolver.prepare(node, plan)
    assert plan['items'][0]['selected'] == antecedent
    # §52 item110: binding keeps the antecedent, but a multi-leaf phrase
    # reads its own occurrence rather than substituting its head's carrier.
    written = {}
    row = store.write_clause(kept,
                             written_rows=written)
    occurrence = written['root_mention']
    assert occurrence != antecedent
    resolver.commit(plan, row, written, document='carriers', position=1,
                    training=False)
    pool = resolver.components.owner.mtm
    assert pool.token_of(occurrence) == antecedent
    assert pool.entries[antecedent].occurrences == (antecedent, occurrence)
    state = pool.state()
    pool.restore(state)
    assert pool.entries[antecedent].occurrences == (antecedent, occurrence)
