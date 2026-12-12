"""Review §10: frozen interpretation cannot admit."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from nomination_fixtures import recurrent_word


def test_frozen_interpretation_reads_known_without_learning_or_reserving():
    from test_word_interpretation import _operator
    from Spaces import _concept_alloc_of
    from eval_nanochat_grammar import frozen_online_learning
    cs, interpret = _operator()
    word = recurrent_word(interpret, [7], [1], form='known')
    from reading_fixtures import supply_object
    obj = supply_object(cs, word)
    pending = recurrent_word(interpret, [8], [], form='pending')
    before = deepcopy(cs.definitions.description(word))
    identities = dict(_concept_alloc_of(cs).concepts)
    definitions = len(cs._concept_allocator.parts)
    reservations = deepcopy(interpret.objectless())
    model = SimpleNamespace(conceptualSpaces=[cs])
    with frozen_online_learning(model):
        assert recurrent_word(interpret, [9], [], form='novel') is None
        assert recurrent_word(interpret, [10], [2], form='known') == word
        assert interpret.forward(word, occurrence=(99, 0)) == obj
        assert recurrent_word(interpret, [11], [3], form='pending') == pending
        assert interpret.forward(pending) is None  # An admitted form with no object.
        assert interpret.define(pending, obj) is False  # Frozen: nothing is stated.
        assert interpret.no_object(pending)
        assert len(cs._concept_allocator.parts) == definitions
        assert dict(_concept_alloc_of(cs).concepts) == identities
        assert interpret.objectless() == reservations
        assert cs.definitions.description(word) == before
    assert not cs._online_learning_frozen


def test_margin_probe_records_only_training_gradient_and_actual_policy_motion():
    from decoder_margin_probe import DecoderMarginProbe
    from test_decoder_exploration import decoder
    model, policy = decoder()
    parent = torch.tensor([[1., 2.]])
    logits = model.languageSpace.generate_policy_logits(parent)
    loss = -logits.log_softmax(-1)[0, 0]
    events = []
    probe = DecoderMarginProbe(lambda kind, **data: events.append(dict(kind=kind, **data)))
    rng = torch.random.get_rng_state().clone()
    probe.capture(model, logits, parent, torch.ones_like(logits, dtype=torch.bool),
        round=0, explore=True, live=torch.tensor([True]), metadata=dict(epoch=0, batch=0))
    gradient, = torch.autograd.grad(loss, logits, retain_graph=True)
    assert probe.active is None and not probe.ready
    optimizer = torch.optim.SGD(policy.parameters(), lr=.01, momentum=.9)
    probe.begin_backward()
    loss.backward()
    probe.end_backward()
    probe.before_step()
    optimizer.step()
    probe.after_step()
    step = events[-1]
    assert step['kind'] == 'decoder_margin_step' and step['step'] == 0
    walk, = step['walks']
    assert walk['gradient_calls'] == 1
    torch.testing.assert_close(torch.tensor(walk['gradient']), gradient)
    torch.testing.assert_close(torch.tensor(walk['stop_minus_undo_gradient']),
                               gradient[:, 2:3]-gradient[:, 0:1])
    assert walk['fixed_parent_margin_change'][0][0] < 0
    assert torch.equal(rng, torch.random.get_rng_state())


@pytest.mark.usefixtures('taught_models')
def test_small_frozen_evaluator_keeps_definition_rows_and_reservations():
    from Spaces import _concept_alloc_of
    import eval_nanochat_grammar as gate
    model, data = gate.build_eval_model('data/MM_grammar_wording.xml', autoload=False)
    manifest = gate.load_manifest(gate.DEFAULT_MANIFEST)
    def inventory():
        return [dict(words=tuple(cs.definitions.word_ids), objects=tuple(cs.definitions.object_ids),
            named={word: cs.definitions.objects(word) for word in cs.definitions.word_ids},
            pending=deepcopy(cs.interpret.objectless()),
            placement=dict(_concept_alloc_of(cs).concepts), capacity=cs._concept_allocator.parts.capacity)
            for cs in model.conceptualSpaces]
    before = inventory()
    result = gate.score_manifest(model, data, manifest, limit=3)
    assert inventory() == before
    assert result['metrics']['items'] == 3 and result['metrics']['choices'] == 16
    # The evaluator reads with no sentence: no candidate is admitted, so no
    # item is scored and each says nothing (1.8 §68.89).
    assert result['metrics']['silent'] == 3 and result['metrics']['intact_top1'] is None
    for item in result['items']:
        assert item['silent'] and 'intact_scores' not in item
