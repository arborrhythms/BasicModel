"""Read the normal writer's result, hold the wanted text fixed, and vary only the answer."""
from dataclasses import replace

import torch
import torch.nn.functional as F

from test_item17_echo import echo, echo_model
from test_item17_places import nominate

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


def test_returned_words_pay_for_a_transposition_with_the_same_byte_counts(tmp_path, monkeypatch, eager_reading):
    from taught_cut import install, taught_cut
    from test_item17_echo import answer_text
    texts = ('This That', 'That This')
    model = install(echo_model(tmp_path, monkeypatch, rules=SPOKEN), taught_cut())
    # The loop forces no enqueue (572b84e38b) and speaks only by an act
    # (a6802ab33b; Alec, 2026-12-07: "if act() is not voluntary chosen, no
    # action happens"), so the test supplies the reading in source order,
    # the delimiter between the words a unit as they are, each unit's
    # enqueue, and an act after each (once the individual words are
    # nominated).
    from reading_fixtures import UnitOrder, say_the_present_unit
    monkeypatch.setattr(model, '_attention_supplied_reading', UnitOrder(), raising=False)
    try:
        nominate(model, ('This', 'That'))
        say_the_present_unit(model)
        data = model.inputSpace.data
        monkeypatch.setattr(data, 'has_supervised_outputs', True)
        monkeypatch.setattr(data, 'text_answers', {'train': texts})
        import GraphPump
        output = GraphPump.output
        chooser = model._stm_reducer()
        orig_choose = chooser.choose_look
        from reading_fixtures import push_action, pushing
        for index, text in enumerate(texts):
            # The Summit presses the motor beside the grammar, on every round
            # (0e27d5d34d), and a stroke says the unit the round before it
            # acquired. So the reading supplies the enqueue of each unit in
            # turn, the motor pressure is supplied whole, and each word is
            # said as the next arrives. The delimiter between the words is a
            # unit like either.
            with monkeypatch.context() as reading:
                pushed, said = [0], [0]

                def push_each_unit(key, can_look, **options):
                    push = pushing(chooser, options, can_look)
                    options['replay_action'] = torch.where(push, push_action(chooser, options), 1)
                    pushed[0] += int(push.any())
                    return orig_choose(key, can_look, **options)

                def pressing(canvas, junctions, capacity):
                    painted, feedback = output(canvas, junctions, capacity)
                    said[0] = int(painted[3].max())
                    return painted, feedback

                reading.setattr(chooser, 'choose_look', push_each_unit)
                reading.setattr(model.attention.network.motor, 'forward',
                                lambda hidden: hidden.new_ones(len(hidden)))
                reading.setattr(GraphPump, 'output', pressing)
                batch = echo(model, index, text, train=False, optimizer=None)
            # The three units were pushed and each was said: the words and
            # the space between them, in the order read.
            assert pushed[0] == 3 and said[0] == 3
            assert answer_text(batch.outputPred) == text
            answer = model._last_answer_construction
            with torch.no_grad():
                exact = model._output_target_cost(answer, [text])
                transposed = model._output_target_cost(_variant_answer(answer, texts[1 - index]), [text])
            assert exact.item() < transposed.item()
            model.End()
    finally:
        model.End()
