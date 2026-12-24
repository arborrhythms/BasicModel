"""The closing is the transaction boundary across successive sentence bricks."""
import torch
import pytest


def test_disabled_sentence_prediction_leaves_adam_momentum_unused():
    from types import SimpleNamespace
    from Models import BasicModel
    predictor = torch.nn.Parameter(torch.tensor(2.))
    root = torch.nn.Parameter(torch.ones(1, 2))
    optimizer = torch.optim.Adam([predictor, root], lr=.1)
    predictor.square().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    before = predictor.detach().clone()
    from Layers import Error
    disc = SimpleNamespace()
    observation = dict(observed_depths=[1], observed=[root], arrival_count=torch.ones(1, dtype=torch.long),
        mask=torch.tensor([True]), layout='stm', roles=None, meanings=[None], reference_plans=[],
        clauses=[None])
    from Understanding import ConceptualField
    from SentenceUnderstanding import SentenceUnderstanding
    field = ConceptualField(torch.empty(0, dtype=torch.long), torch.empty(0, 1, 1, 2),
        torch.tensor([[[0, 1]]]), torch.tensor([[[1, 2]]]), None)
    record = SentenceUnderstanding(root, root[:, None].expand(-1, 3, -1),
        torch.ones(1, dtype=torch.long), root[:, None], torch.ones(1, 1, dtype=torch.long),
        root[:, None], torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1, dtype=torch.bool),
        None, torch.tensor(0), open_field=field)
    observation['entries'] = [SimpleNamespace(actions=torch.tensor([[0, 0, 0]]),
        concept_ids=torch.tensor([-1]), interpret_forced=False, tree=None)]
    model = SimpleNamespace(reconstruct_in_loop=False, symbol_field_loss_weight=0.,
        expectation_gain=0., symbolSpace=SimpleNamespace(expectation=disc),
        _publish_sentence_scratch=lambda state: None,
        _trial_understanding=lambda *args: record,
        _concept_owner=lambda: None,
        attention=SimpleNamespace(control=SimpleNamespace(_tree_layer=lambda arity: SimpleNamespace())),
        _sentence_leaf_positions=lambda record, row: torch.arange(1),
        _tensor_pushed_ideas=root[:, None],
        _sentence_observation=lambda *a, record, incoming_trust: dict(observation, record=record),
        _expectation_documents_for_slot=lambda *a: None)
    lang = [None] * 12
    lang[6], lang[10], lang[11] = root[:, None], root.repeat(1, 3)[:, None], torch.ones(1, 1)
    cost, *_ = BasicModel._sentence_path_cost(
        model, ((root[:, None],), lang, None), 0, torch.tensor([True]))
    # 1c5c7a258a books compose.silence on every sentence, with no host read
    # to skip it; with prediction disabled no term of the cost has a graph.
    torch.testing.assert_close(cost, torch.zeros(1), rtol=0, atol=0)
    if cost.requires_grad:
        cost.sum().backward()
    assert predictor.grad is None
    optimizer.step()
    torch.testing.assert_close(predictor, before, rtol=0, atol=0)


@pytest.mark.parametrize("compiled", [False, True])
def test_shared_word_folds_preserve_each_streams_values_and_gradients(compiled):
    from SentenceCompose import cached_word_sources

    def read(table, positions, active, cache):
        def fold(index):
            value = table[index, torch.arange(len(index))]
            return value.sin(), value.cos()
        return cached_word_sources(fold, cache, positions, active)

    if compiled:
        read = torch.compile(read, backend="eager", fullgraph=True)
    table = torch.linspace(-1, 1, 12).reshape(3, 2, 1, 2).requires_grad_()
    cache = (torch.zeros(3, 2, dtype=torch.bool),
             torch.zeros_like(table, requires_grad=True), torch.zeros_like(table, requires_grad=True))
    loss, expected_loss = 0., 0.
    # The second stream first arrives on round two. One stream reuses an
    # earlier position while the other reads a new one, then both replay.
    for indices, active in (([1, 0], [True, False]), ([1, 2], [True, True]),
                            ([0, 2], [True, True]), ([1, 2], [True, True])):
        positions, active = torch.tensor(indices), torch.tensor(active)
        (parts, wholes), cache = read(table, positions, active, cache)
        expected = table[positions, torch.arange(2)][active]
        torch.testing.assert_close(parts[active], expected.sin())
        torch.testing.assert_close(wholes[active], expected.cos())
        loss = loss + parts[active].sum() + wholes[active].sum()
        expected_loss = expected_loss + expected.sin().sum() + expected.cos().sum()
    assert cache[0].tolist() == [[True, False], [True, False], [False, True]]
    torch.testing.assert_close(torch.autograd.grad(loss, table)[0],
                               torch.autograd.grad(expected_loss, table)[0])
