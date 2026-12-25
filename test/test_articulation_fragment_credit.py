"""A multi-percept answer owns byte-local motor credit, including delimiters."""
import torch
from Articulation import painted_labels


def test_painted_sentence_credits_words_and_a_silent_space_at_their_positions():
    table = torch.tensor([[84,104,105,115], [32,-1,-1,-1], [105,115,-1,-1], [46,-1,-1,-1]])
    index = torch.arange(4)
    ids = torch.tensor([[[0], [1], [2], [3]]])
    strength = torch.tensor([[[.2], [0.], [.3], [.4]]])
    assert painted_labels(table, index, (ids, strength), ['This is.']).tolist() == [[[True],[True],[True],[True]]]
    # A space is not rewarded merely because one appears elsewhere.
    assert painted_labels(table, index, (ids, strength), [' Thisis.']).tolist() == [[[False],[False],[True],[True]]]


def test_fragment_credit_respects_placed_targets_and_padding():
    from What import PlacedText
    table = torch.tensor([[97], [32], [98]])
    index = torch.arange(3)
    ids = torch.tensor([[[0], [1], [2], [-1]]])
    activity = torch.tensor([[[1.], [0.], [1.], [0.]]])
    assert painted_labels(table, index, (ids, activity), [PlacedText('b', 2)]).tolist() == [[[False],[False],[True],[False]]]


def test_competing_sources_credit_the_emitted_sentence_fragments(monkeypatch):
    from types import SimpleNamespace
    from Articulation import Temporal
    from LocalLearning import LocalTrainingStep
    from MotorCortex import MotorResponse
    import FieldReverse

    table = torch.tensor([[97], [32], [98]])
    monkeypatch.setattr(FieldReverse, 'codebook', lambda _: ([0, 1, 2], table))
    session = LocalTrainingStep(.1)
    response = MotorResponse(3)
    model = SimpleNamespace(
        _concept_owner=lambda: SimpleNamespace(basic_percepts=SimpleNamespace(capacity=3)),
        inputSpace=SimpleNamespace(data=SimpleNamespace(
            what=lambda _: SimpleNamespace(available=True, what='a b'))),
        _sentence_answer_questions=(object(),),
        outputSpace=SimpleNamespace(motor_network=SimpleNamespace(response=response)),
        no_backprop=True, training=True, _inverse_session=session)
    menu = Temporal(torch.tensor([[[0], [2]]]), torch.zeros(1, 2),
                    torch.ones(1, 2, dtype=torch.bool))
    painted = (torch.tensor([[[0], [1], [2]]]), torch.tensor([[[1.], [0.], [1.]]]))
    with torch.no_grad():
        before = response(torch.tensor([[1]])).clone()
        menu.loss(model, painted=painted)
        for parameter, value in session.resolve().items():
            parameter.copy_(value)
        assert response(torch.tensor([[1]])).item() > before.item()
