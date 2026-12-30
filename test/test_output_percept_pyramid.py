"""Read the normal writer's result, hold the wanted text fixed, and vary only the answer."""
from dataclasses import replace

import torch
import torch.nn.functional as F

from test_item17_echo import echo, echo_model
from test_item17_places import nominate

# The reading admits motor output alongside implicit intake.
SPOKEN = 'look done act'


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
    # Supply the reading in source order, including the delimiter.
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
        from test_item14_tree_operators import leaves, supplied, speaking
        for index, text in enumerate(texts):
            # Address each acquired point to the motor grid on its next round.
            with monkeypatch.context() as reading:
                trees = supplied(model, reading, [])
                said = [0]

                def pressing(canvas, junctions, capacity):
                    painted, feedback = output(canvas, junctions, capacity)
                    said[0] = int(painted[3].max())
                    return painted, feedback

                speaking(model, reading)
                reading.setattr(GraphPump, 'output', pressing)
                batch = echo(model, index, text, train=False, optimizer=None)
            # The three units were pushed and each was said: the words and
            # the space between them, in the order read.
            assert len(leaves(trees[-1])) == 3 and said[0] == 3
            assert answer_text(batch.outputPred) == text
            answer = model._last_answer_construction
            with torch.no_grad():
                exact = model._output_target_cost(answer, [text])
                transposed = model._output_target_cost(_variant_answer(answer, texts[1 - index]), [text])
            assert exact.item() < transposed.item()
            model.End()
    finally:
        model.End()
