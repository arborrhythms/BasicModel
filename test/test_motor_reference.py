"""A motor policy learns roles, without retaining answers as vocabulary."""
import torch

from MotorReference import reinforce, distribution, NOW, PRIOR, QUIET, PART


def test_role_credit_transfers_without_setting_an_action():
    counts = torch.zeros(6, 4)
    contexts = torch.tensor([0, 1, 2, 3])
    assert not distribution(counts, contexts).any()
    reinforce(counts, contexts, torch.tensor([PRIOR, QUIET, PART, NOW]))
    predicted = distribution(counts, contexts.flip(0))
    assert predicted.argmax(1).tolist() == [NOW, PART, QUIET, PRIOR]
    assert predicted.min() >= 0
    assert predicted.sum(1).lt(1).all()


def test_unavailable_and_conflicting_credit():
    counts = torch.zeros(6, 4)
    reinforce(counts, torch.tensor([0, 0, 1]), torch.tensor([NOW, QUIET, -1]))
    assert counts[0, NOW] == counts[0, QUIET] == 1
    assert not counts[1:].any()


def test_recover_only_a_learned_scalar_partner_and_abstain_on_ambiguity():
    from MotorReference import associated_form
    weights = torch.full((3, 32), .01)
    names = [3, 5]
    assert associated_form(weights, 1, names) == -1
    weights[0, [1, 3]] = .25
    weights[1, [2, 5]] = .25
    assert associated_form(weights, 1, names) == 3
    assert associated_form(weights, 2, names) == 5
    assert associated_form(weights, 4, names) == -1
    weights[2, [1, 5]] = .25
    assert associated_form(weights, 1, names) == -1


def test_role_credit_is_local_and_uses_the_same_canvas_for_word_and_value():
    from MotorReference import Reference
    addresses = torch.tensor([[-1, 1, 2, -1], [-1, 3, 4, -1]])
    weights = torch.tensor([[0., .8, 0., 0.], [0., 0., .8, 0.]])
    ref = Reference(torch.tensor([0, 4]), addresses, weights, (), torch.tensor([-1, 5]))
    activity = torch.zeros(6, 2)
    activity[0, :] = 1.
    result = ref.project(activity)
    assert result[:, 0].argmax() == 1
    assert result[4, 1] == result[5, 1] > result[0, 1]
    assert not result[2:6, 0].any()
    assert not result[1:4, 1].any()
    assert torch.equal(ref._replace(weights=torch.zeros_like(weights)).project(activity), activity)


def test_unavailable_history_does_not_address_a_different_stream():
    from MotorReference import Reference
    ref = Reference(torch.tensor([0]), torch.tensor([[-1, -1, 2, -1]]),
                    torch.tensor([[0., .9, 0., 0.]]), (), torch.tensor([-1]))
    activity = torch.rand(4, 1)
    assert torch.equal(ref.project(activity), activity)


def test_percept_history_follows_per_row_hard_reset():
    from types import SimpleNamespace
    from Models import BasicModel
    model = SimpleNamespace(_percept_delay_rows={0: [8], 1: [9]}, _what_recall_batch_size=2)
    BasicModel._clear_recall_history(model, [0])
    assert model._percept_delay_rows == {1: [9]}
    assert model._what_recall_batch_size == 2
    BasicModel._clear_recall_history(model)
    assert model._percept_delay_rows == {}
    assert model._what_recall_batch_size is None


def test_coincident_columns_remain_paired_when_another_pair_shares_the_row():
    from MotorReference import associated_form
    weights = torch.zeros(1, 32)
    weights[0, [1, 3]] = .125
    weights[0, [2, 5]] = .25
    assert associated_form(weights, 1, [3, 5]) == 3
    assert associated_form(weights, 2, [3, 5]) == 5


def test_present_empty_scalar_learns_from_a_paired_observation_only():
    from MotorReference import empty_scalar_partner
    counts = torch.zeros(10)
    assert empty_scalar_partner(counts) == -1
    counts[4] = 1
    assert empty_scalar_partner(counts) == 4
    counts[7] = 1
    assert empty_scalar_partner(counts) == -1


def test_scalar_pairing_does_not_teach_a_shared_fragment_as_the_name():
    from IntuitionField import maximal_forms
    forms = [b've', b'five', b'seven', b'', b're', b'three']
    readings = torch.tensor([[1., 1., 0., 0., 0., 0.],
                             [1., 0., 1., 0., 0., 0.],
                             [1., 0., 0., 0., 0., 0.],
                             [0., 0., 0., 0., 1., 1.]])
    expected = torch.eye(6)[[1, 2, 0, 5]]
    assert torch.equal(maximal_forms(readings, forms), expected)
