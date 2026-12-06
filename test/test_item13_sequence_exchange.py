"""Exchange only the order-one opening after B as the common A arrives."""
import pytest
import torch

from Assessment import preserved
from ModelAttention import stage_symbol_bank
from reading_fixtures import use_eager_reading
from test_item16_naming import naming_model, word_of
from test_item16_scene_field import known, present


class ExitPreferenceMissing(AssertionError):
    """The intact and exchanged fields failed the behavioral comparison."""


@pytest.mark.xfail(strict=True, raises=ExitPreferenceMissing,
                   reason="Order-one history has yet to determine the exit from A")
@torch.random.fork_rng(devices=[])
def test_exchange_order_one_after_b_swaps_the_exit_from_a(tmp_path, monkeypatch):
    torch.manual_seed(13)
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
        first_order = seats[predictor._bank_orders == 1]
        assert len(first_order) > 0 and owner.percept_delay
        ids = predictor._bank_ids.tolist()
        exits = [ids.index(word_of(model, letter)) for letter in 'cd']
        histories = []
        for path in paths:
            with preserved(model):
                owner.clear_delay()
                for letter in path[:2]:
                    show(letter, False)
                histories.append(owner._concept_delay_opening[first_order].clone())

        results = []
        for exchange in (False, True):
            margins = []
            for index, path in enumerate(paths):
                with preserved(model):
                    owner.clear_delay()
                    for letter in path[:2]:
                        show(letter, False)
                    torch.testing.assert_close(owner._concept_delay_opening[first_order], histories[index])
                    if exchange:
                        owner._concept_delay_opening.index_copy_(0, first_order, histories[1 - index])
                    previous = owner._concept_delay_opening[seats].transpose(0, 1).clone()
                    show('a', False)
                    current = owner._concept_delay_opening[seats].transpose(0, 1)
                    forecast = predictor.sequence_logits(current, previous=previous).sigmoid()
                    c, d = forecast[0, exits, 0].tolist()
                    margins.append(c - d)
            results.append(margins)
        (p, q), (swapped_p, swapped_q) = results
        if not (p > 0 > q and swapped_p < 0 < swapped_q):
            raise ExitPreferenceMissing(f'C minus D for P/Q, intact and exchanged: {results}')
    finally:
        model.End()
