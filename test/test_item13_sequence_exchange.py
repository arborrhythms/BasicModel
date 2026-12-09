"""Exchange the order-one result of a focussed B pump on entry to A."""
from types import SimpleNamespace
from SentenceLooks import LookBuffer, LookInputs, Looks
from SymbolField import opening_symbol_reading
import torch

from Assessment import preserved
from ModelAttention import stage_symbol_bank
from reading_fixtures import use_eager_reading
from test_item16_naming import naming_model, word_of
from test_item16_scene_field import known, present


def test_exchange_order_one_after_b_swaps_the_exit_from_a(tmp_path, monkeypatch):
    model = naming_model(tmp_path, monkeypatch, concept_rows=96)
    use_eager_reading(monkeypatch)
    owner = model._concept_owner()
    paths = ('pbac', 'qbad')

    def show(letter, train):
        present(model, [dict(text=letter, scene=None)], train=train)

    try:
        for letter in 'pqbacd':
            known(model, [dict(text=letter, scene=None)])
        for epoch in range(8):
            for path in paths if epoch % 2 == 0 else reversed(paths):
                owner.clear_delay()
                for letter in path:
                    show(letter, True)

        predictor = model.symbolSpace.expectation
        stage_symbol_bank(model, predictor)
        seats = predictor._bank_addresses.clone()
        start, end = owner.order_slice(1)
        first_order = slice(start, end)
        assert end > start and owner.percept_delay
        ids = predictor._bank_ids.tolist()
        exits = [ids.index(word_of(model, letter)) for letter in 'cd']
        looks = SimpleNamespace(_walk_state=SimpleNamespace(owner=owner))

        @torch.no_grad()
        def pump(field, letter):
            # A controlled focussed look holds the same nominated word on both paths.
            row = owner.basic_percepts.words[word_of(model, letter)]
            unit = torch.tensor([row])
            buffer = LookBuffer(unit, unit[:, None], torch.ones(1, 1), None)
            inputs = LookInputs(None, None, None, field, None, None, None, None, None)
            updated, _ = Looks._field_step(looks, 'cognize', torch.ones_like(unit).bool(),
                                           None, inputs, buffer)
            return updated.current

        histories = []
        for path in paths:
            with preserved(model):
                owner.clear_delay()
                show(path[0], False)
                entering = owner._concept_delay_opening.transpose(0, 1).clone()
                show('b', False)
                histories.append(pump(entering, 'b').detach().clone())

        def symbols(field):
            return opening_symbol_reading(owner, field.transpose(0, 1))[seats].transpose(0, 1)

        results = []
        for exchange in (False, True):
            margins = []
            for index in range(len(paths)):
                with preserved(model):
                    field = histories[index].clone()
                    if exchange:
                        field[:, first_order] = histories[1 - index][:, first_order]
                    current = pump(field, 'a')
                    forecast = predictor.sequence_logits(symbols(current), previous=symbols(field)).sigmoid()
                    c, d = forecast[0, exits, 0].tolist()
                    margins.append(c - d)
            results.append(margins)
        (p, q), (swapped_p, swapped_q) = results
        difference = (histories[0][:, first_order] - histories[1][:, first_order]).abs().max().item()
        report = dict(max_order_one_difference=difference, intact=results[0], exchanged=results[1])
        print('post-cognition C minus D', report)
        assert p > 0 > q and swapped_p < 0 < swapped_q, report
    finally:
        model.End()
