"""The shared operation choice preserves STM metadata exactly."""
import pytest
import torch
from Spaces import ConceptualSpace, LanguageOperationChoice


def state():
    from chunk_fixtures import from_stack
    return from_stack(torch.tensor([[[2.], [1.], [3.], [0.]]]), torch.tensor([3]),
            torch.tensor([[2, 1, 4, -1]]), torch.tensor([[0, 1, 2, -1]]),
            torch.tensor([[22, 11, 33, -1]]), torch.tensor([[.2, .1, .3, 0.]]),
            order_caps=(10, 10, 10, 3, 1))


def choice(kind, position=0):
    # A node's order is derived from its rule: the greater of a compound's
    # two operands, and the operand's own for non.
    from OrderContract import rule_id
    rule = {0: -1, 1: rule_id('compound'), 2: rule_id('non')}[kind]
    return LanguageOperationChoice(torch.tensor([[7.]]), torch.tensor([kind]),
        torch.tensor([position]), torch.tensor([0]), torch.tensor([kind != 0]),
        torch.tensor([.5]), torch.tensor([0]), torch.tensor([True]),
        order=torch.tensor([2]) if kind == 1 else None)._replace(rule_id=torch.tensor([rule]))


@pytest.mark.parametrize('position', [0, 1])
def test_unary_invalidates_only_its_operand_reference(position):
    from Memory import STMChunks
    # The vine read newest first: a unary node takes its operand's place.
    before = STMChunks.stack_view(state())
    after = STMChunks.stack_view(ConceptualSpace.apply_language_choice(state(), choice(2, position)))
    assert after[1].tolist() == [3]
    assert after[2].tolist() == before[2].tolist()
    torch.testing.assert_close(after[3], after[2], rtol=0, atol=0)
    assert after[4][0, position] == -1
    assert after[5][0, position] == 0
    other = 1 - position
    assert after[4][0, other] == before[4][0, other]
    assert before[4][0, position] != -1


def test_stop_preserves_all_slots_and_references():
    before = state()
    before[0][0, 0] = .7
    after = ConceptualSpace.apply_language_choice(before, choice(0))
    for a, b in zip(after, before):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_binary_shifts_surviving_reference_and_updates_orders():
    before = state()
    after = ConceptualSpace.apply_language_choice(before, choice(1))
    from Memory import STMChunks
    after = STMChunks.stack_view(after)
    assert after[1].tolist() == [2]
    assert after[2].tolist() == [[2, 4, -1, -1]]
    torch.testing.assert_close(after[3], after[2], rtol=0, atol=0)
    assert after[4].tolist() == [[-1, 33, -1, -1]]
    torch.testing.assert_close(after[5], torch.tensor([[0., .3, 0., 0.]]))
