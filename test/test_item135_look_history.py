"""The occurrence history used by the compose reader can be a tensor loop carry."""
import torch

from Attention import LookHistory


def test_history_carries_choices_and_policy_credit_under_while_loop():
    words = torch.tensor([[2, 1, 0], [0, -1, -1]])
    probability = torch.rand(2, 3)
    proposal = torch.rand(2, 3)
    initial = LookHistory(torch.zeros((), dtype=torch.long), torch.full_like(words, -1),
                          torch.zeros_like(words, dtype=torch.bool),
                          torch.zeros_like(probability), torch.zeros_like(proposal))

    def step(turn, actions, alternatives, probabilities, proposals):
        col = turn.reshape(1)
        word = words.index_select(1, col).squeeze(1)
        history = LookHistory(turn, actions, alternatives, probabilities, proposals)
        return tuple(history.append(word, word >= 0, probability.index_select(1, col).squeeze(1),
                                    proposal.index_select(1, col).squeeze(1)))

    result = torch.while_loop(lambda turn, *rest: turn < words.shape[1], step, tuple(initial))
    assert result[0].item() == 3
    assert torch.equal(result[1], words)
    assert torch.equal(result[2], words >= 0)
    assert torch.equal(result[3], probability) and torch.equal(result[4], proposal)
    assert initial.actions.eq(-1).all()
    p = probability[:, 0].detach().requires_grad_()
    first = initial.append(words[:, 0], words[:, 0] >= 0, p, proposal[:, 0])
    saved_cost = first.probabilities.square().sum()
    second = first.append(words[:, 1], words[:, 1] >= 0, p, proposal[:, 1])
    (saved_cost + second.probabilities.sum()).backward()
    torch.testing.assert_close(p.grad, 2 * p + 2)


def test_lesson_order_remains_fixed_as_streams_finish_at_different_rounds():
    from types import SimpleNamespace
    from AttentionLesson import ReadingLesson
    from SentenceLooks import Looks

    spans = torch.tensor([[[0, 3], [3, 4], [4, 7]], [[0, 1], [1, 2], [2, 2]]])
    delimiters = torch.tensor([[False, True, False], [False, True, False]])
    state = SimpleNamespace(spans=spans, delimiters=delimiters, accepted=torch.zeros_like(delimiters))
    lesson = ReadingLesson((((b'cat', 1), (b'cat', 0)), (b'a',)))
    model = SimpleNamespace(_attention_forms=([['cat', ' ', 'cat'], ['a', '.']],))
    path = Looks(model, state, 0, torch.ones(2, dtype=torch.bool))
    path.supplied = lesson
    path._walk_state = SimpleNamespace(supplied_order=path._supplied_order(state))
    assert path._supplied(state).tolist() == [2, 0]
    state.accepted[0, 2] = state.accepted[1, 0] = True
    assert path._supplied(state).tolist() == [0, -1]
    state.accepted[0, 0] = True
    assert path._supplied(state).tolist() == [-1, -1]
