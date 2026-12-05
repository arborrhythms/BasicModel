"""Item 1.4, step 4 (ii): the grammar's stage runs a named range of a word's
three rounds or of the closing's rounds (``word_rounds``, ``closing_rounds``
of ``stage_cs_lang``, ``bin/Models.py``), and a round with no word
(``deposit=False``).

A sentence is read through the loop. Beside each arrival and each close the
path makes of the stage, the call is made twice on the same state, neither
kept: whole, every round run; and in pieces, the arrival with no round and
then each round alone, or the closing with no round and then each closing
round alone. The pieces leave the state the whole call leaves.

Since step 4 (iii) the loop itself calls the stage in pieces (an arrival
with no round, one round for a rule a round of the loop took, the close with
no round), so the whole call is made here beside the pieces, not by the path.
"""
import copy

import pytest
import torch


def flat(value):
    from torch.utils._pytree import tree_flatten
    return [leaf for leaf in tree_flatten(value)[0] if torch.is_tensor(leaf)]


def same(left, right):
    left, right = flat(left), flat(right)
    assert len(left) == len(right)
    for a, b in zip(left, right):
        assert a.shape == b.shape and a.dtype == b.dtype
        if a.is_floating_point():
            torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        else:
            assert torch.equal(a, b)


def in_pieces(stage, model, applied, payload, index, live, lang, stm, options, *, per_row):
    """The call ``stage(payload, index, live, lang, stm, **options)`` made as
    its deposit and then each of its rounds alone. ``applied()`` is whether
    the last choice was applied in each row: a row whose round stopped takes
    no later round of the same call."""
    closing = options['at_close']
    rows = payload[7].reshape(-1)
    name = 'closing_rounds' if closing else 'word_rounds'
    if closing:
        room = 2 * model.conceptualSpace.stm.capacity
        count = min(room, model.syntacticOrder) if model.syntacticOrder > 0 else room
        gate = rows
    else:
        count = 3
        gate = payload[8].reshape(-1)
    calls = applied.count
    lang, stm, _ = stage(payload, index, live, lang, stm, **options, **{name: (0, 0)})
    # The deposit takes no round.
    assert applied.count == calls
    # A round with no word: the closing's NULL payload, its gate the rows
    # that take the round.
    for at in range(count):
        null = (*payload[:7], gate.reshape(payload[7].shape), torch.zeros_like(payload[8]), *payload[9:])
        first = torch.full_like(rows, at, dtype=torch.long) if per_row else at
        extra = {key: value for key, value in options.items() if key != 'word_occupation'}
        lang, stm, _ = stage(null, index, live, lang, stm, **extra, **{name: (first, 1)},
                             **({} if closing else dict(deposit=False)))
        gate = gate & applied()
    return lang, stm


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('per_row', (False, True), ids=('round by number', 'each row at its own round'))
def test_a_stage_call_in_pieces_leaves_what_the_whole_call_leaves(tmp_path, monkeypatch, per_row):
    from reading_fixtures import SourceOrder
    from test_item18_expect import lesson, read
    model = lesson(tmp_path, monkeypatch)
    model._attention_supplied_reading = SourceOrder()
    model.eval()
    language = model.languageSpace
    choose = language.choose_operation
    seen = dict(word=0, closing=0, rounds=0)

    def applied():
        return applied.last

    applied.count = 0

    def chosen(*args, **kwargs):
        result = choose(*args, **kwargs)
        if kwargs.get('legality'):
            return result
        choice = result[0] if isinstance(result, tuple) else result
        applied.last = choice.applied.clone()
        applied.count += 1
        return result

    monkeypatch.setattr(language, 'choose_operation', chosen)
    bricks = type(model)._run_sentence_word_bricks

    def wrapped(self, *args, **kwargs):
        args = list(args)
        stage = args[11]

        def beside(payload, index, live, lang, stm, **options):
            # A round the loop took for a rule is neither an arrival nor a
            # close; a call with no separate closing is not compared.
            if options.get('at_close') is None or options.get('only_rule') is not None or options.get('legal'):
                return stage(payload, index, live, lang, stm, **options)
            base = {key: value for key, value in options.items()
                    if key not in ('word_rounds', 'closing_rounds')}

            def shadow():
                # Each runs on copies of what a call changes outside its
                # tensors: the fork of explored paths and the round log.
                copied = dict(base)
                if copied.get('fork_context') is not None:
                    copied['fork_context'] = copy.deepcopy(copied['fork_context'])
                if copied.get('round_log') is not None:
                    copied['round_log'] = list(copied['round_log'])
                return copied
            apart = shadow()
            pieces = in_pieces(stage, self, applied, payload, index, live, lang, stm, apart, per_row=per_row)
            together = shadow()
            before = applied.count
            whole = stage(payload, index, live, lang, stm, **together)
            seen['rounds'] += applied.count - before
            seen['closing' if options['at_close'] else 'word'] += 1
            same(pieces[0], whole[0])
            same(pieces[1], whole[1])
            if apart.get('round_log') is not None:
                same(apart['round_log'], together['round_log'])
            return stage(payload, index, live, lang, stm, **options)

        args[11] = beside
        return bricks(self, *args, **kwargs)

    monkeypatch.setattr(type(model), '_run_sentence_word_bricks', wrapped)
    try:
        with torch.no_grad():
            read(model, 'cat dog')
        print('stage calls', seen)
        # Both words arrived and the sentence closed, and rounds were taken.
        assert seen['word'] >= 2 and seen['closing'] >= 1 and seen['rounds'] >= 2
    finally:
        model.End()
