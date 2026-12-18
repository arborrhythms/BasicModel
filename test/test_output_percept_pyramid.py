"""Read the normal writer's result, hold the wanted text fixed, and vary only the answer."""
from dataclasses import replace

import torch
import torch.nn.functional as F

from test_item17_echo import echo, echo_model
from test_item17_places import nominate
from test_item14_tree_operators import supplied

#: The echo model's operators with the motor output: ``act`` takes the
#: tree's oldest entry to the motor field and emits it.
SPOKEN = '* done enqueue act'


def _variant_answer(template, text):
    """Build an AnswerConstruction whose bytes spell ``text`` at the peak
    per-position strength of ``template.byte_amounts``."""
    raw = torch.tensor(list(text.encode('utf8')), dtype=torch.long, device=template.byte_amounts.device)
    grade = template.byte_amounts[0, :len(raw)].detach().amax(-1)
    if len(grade) < len(raw):
        fill = template.byte_amounts[0].detach().amax()
        grade = F.pad(grade, (0, len(raw) - len(grade)), value=float(fill))
    amounts = (F.one_hot(raw, 256).to(template.byte_amounts.dtype) * grade[:, None])[None]
    surface = raw[None, None]
    return replace(template, actual=surface, surface=surface, byte_amounts=amounts, texts=(text,))


def test_emitted_percepts_charge_content_place_and_silence(tmp_path, monkeypatch, eager_reading):
    from Understanding import MotorCortex
    model = echo_model(tmp_path, monkeypatch, rules=SPOKEN)
    # The answer reaches order zero's Sigma by its gradient. Under
    # ``training.inverseSigmaPi`` that Sigma is no optimizer's and learns
    # only from the receipts the field's own way back records, which the
    # answer's cost does not enter: the case reads it with that learning off.
    assert not hasattr(model, '_inverse_session')
    model.inverse_sigma_pi = False
    # The echo returns the words read: the loop forces no enqueue (572b84e38b)
    # and speaks only by an act (a6802ab33b; Alec, 2026-12-07: "if act() is
    # not voluntary chosen, no action happens"), so the test supplies the
    # reading in source order, each unit's enqueue, then act
    # (once the words are nominated).
    from reading_fixtures import SourceOrder
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    score = model._output_target_cost
    comparisons = []
    gradients = []
    walk_gradients = []
    sigma_gradients = []
    requests = []
    import Proprioception
    state = model.conceptualSpace.stm.proprioception
    last_round = Proprioception.last_round
    observe = state.observe

    def observe_extent(spans, index):
        observe(spans, index)
        for row in (index >= 0).nonzero().flatten():
            torch.testing.assert_close(state.last_where[row], spans[row, index[row]])

    def read_state(rounds, **kwargs):
        # Supplied readings bypass LookNetwork.look. Inspect the record
        # Attention receives, before it is cast to the cognitive field dtype.
        record = last_round(rounds, **kwargs)
        place = Proprioception.rows(rounds.history.logits.shape[-1])
        location = state.last_where.clone()
        endpoints = location.clone()
        endpoints[:, 1] -= 1
        expected = model.where_registry.band(endpoints).flatten(1)
        torch.testing.assert_close(record[:, place['where']], expected.to(record))
        torch.testing.assert_close(record[:, place['now']],
                                   model.present_code().expand(len(location), -1).to(record))
        requests.append(location)
        return record

    def scored(output, targets):
        result = score(output, targets)
        if output.texts == ('Felix.',):
            untouched_motor = MotorCortex(
                output.answer_field.concept_ids,
                torch.zeros_like(output.answer_field.evidence),
                torch.full_like(output.answer_field.where, -1),
                torch.full_like(output.answer_field.when, -1),
                None,
                motor_activity=output.answer_field.motor_activity[:0],
            )
            variants = (
                output,
                _variant_answer(output, 'Fylix.'),
                _variant_answer(output, '.Felix'),
                _variant_answer(output, ' Felix.'),
                _variant_answer(output, 'Felix'),
                _variant_answer(output, '      '),
                replace(output, answer_field=untouched_motor),
            )
            costs = [result[0]] + [score(variant, ['Felix.'])[0] for variant in variants[1:]]
            comparisons.append([float(cost.detach()) for cost in costs])
            if output.byte_amounts.requires_grad:
                (gradient,) = torch.autograd.grad(costs[0], output.byte_amounts, retain_graph=True)
                gradients.append(float(gradient.abs().sum()))
                # A selected reference can own a fixed spelling. Measure which
                # continuous paths the returned answer actually trains.
                sigma = model._concept_owner().install_order_zero()
                # Its four routes hold the weights when two channels are read (7a23c593db).
                weights = sigma.value if sigma.four_routes is None else sigma.four_routes
                (update,) = torch.autograd.grad(costs[0], weights, retain_graph=True, allow_unused=True)
                if update is not None:
                    sigma_gradients.append(float(update.abs().sum()))
                if output.concepts.requires_grad:
                    (walk,) = torch.autograd.grad(costs[0], output.concepts, retain_graph=True, allow_unused=True)
                    if walk is not None:
                        walk_gradients.append(float(walk.abs().sum()))
        return result

    try:
        nominate(model, ('Felix', '.', 'Felix.'))
        supplied(model, monkeypatch, ['act'])
        monkeypatch.setattr(model.inputSpace.data, 'has_supervised_outputs', True)
        monkeypatch.setattr(model.inputSpace.data, 'text_answers', {'train': ['Felix.'], 'validation': []})
        monkeypatch.setattr(model, '_output_target_cost', scored)
        monkeypatch.setattr(state, 'observe', observe_extent)
        monkeypatch.setattr(Proprioception, 'last_round', read_state)
        batch = echo(model, 0, 'Felix.', train=True, optimizer=model.getOptimizer())
        assert bytes(batch.outputPred.detach().flatten().tolist()).rstrip(b'\0') == b'Felix.'
        assert comparisons and all(correct < min(errors) for correct, *errors in comparisons)
        assert all(spaces < untouched for *_, spaces, untouched in comparisons)
        assert gradients and max(gradients) > 0
        assert sigma_gradients and max(sigma_gradients) > 0
        assert any(bool((extent[:, 0] >= 0).any()) for extent in requests)
        print('Felix. exact, substituted, reordered, shifted, missing mark, spaces, untouched:', comparisons[-1])
        print('Gradient L1 at emitted bytes, order-zero sigma and walk leaves:',
              max(gradients), max(sigma_gradients), max(walk_gradients, default=0.))
    finally:
        model.End()


def test_returned_words_pay_for_a_transposition_with_the_same_byte_counts(tmp_path, monkeypatch, eager_reading):
    from taught_cut import install, taught_cut
    from test_item17_echo import answer_text
    texts = ('This That', 'That This')
    model = install(echo_model(tmp_path, monkeypatch, rules=SPOKEN), taught_cut())
    # The loop forces no enqueue (572b84e38b) and speaks only by an act
    # (a6802ab33b; Alec, 2026-12-07: "if act() is not voluntary chosen, no
    # action happens"), so the test supplies the reading in source order,
    # the delimiter between the words a unit as they are, each unit's
    # enqueue, and an act after each word's (once the individual words are
    # nominated).
    from reading_fixtures import UnitOrder
    monkeypatch.setattr(model, '_attention_supplied_reading', UnitOrder(), raising=False)
    try:
        nominate(model, ('This', 'That'))
        data = model.inputSpace.data
        monkeypatch.setattr(data, 'has_supervised_outputs', True)
        monkeypatch.setattr(data, 'text_answers', {'train': texts})
        names = model.languageSpace.TREE_OPERATORS
        chooser = model._stm_reducer()
        orig_choose = chooser.choose_look
        from reading_fixtures import push_action, pushing
        for index, text in enumerate(texts):
            # Interleave act() right after each word is looked at and
            # enqueued: ``act`` writes what is active, one stroke on the
            # MotorCortex canvas. The delimiter between the words is pushed
            # as a leaf like either, and no act is supplied after it.
            with monkeypatch.context() as reading:
                painted_flag, pushed, acts = [0], [0], [0]

                def interleave_act(key, can_look, **options):
                    push = pushing(chooser, options, can_look)
                    action = torch.where(push, push_action(chooser, options), torch.where(can_look, 0, 1))
                    if not bool(push.any()) and painted_flag[0] > 0:
                        action = torch.full_like(action, push_action(chooser, options) + 1 + names.index('act'))
                        painted_flag[0] = 0
                        acts[0] += 1
                    elif bool(push.any()):
                        # The units alternate: word, delimiter, word.
                        pushed[0] += 1
                        painted_flag[0] = pushed[0] % 2
                    options['replay_action'] = action
                    return orig_choose(key, can_look, **options)

                reading.setattr(chooser, 'choose_look', interleave_act)
                batch = echo(model, index, text, train=False, optimizer=None)
            # The three units were pushed and two strokes painted, four
            # bytes a stroke side by side: the two words in the order read.
            said = lambda value: ''.join(value.split())
            assert pushed[0] == 3 and acts[0] == 2
            assert answer_text(batch.outputPred) == said(text)
            answer = model._last_answer_construction
            with torch.no_grad():
                exact = model._output_target_cost(answer, [text])
                transposed = model._output_target_cost(_variant_answer(answer, said(texts[1 - index])), [text])
            assert exact.item() < transposed.item()
            model.End()
    finally:
        model.End()
