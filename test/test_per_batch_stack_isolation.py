"""Lane isolation and gradient flow for detached teachers and live choices."""
import torch
from Language import SentenceTrace


def test_resize_invalidates_old_lanes():
    trace = SentenceTrace()
    trace.store_words(torch.tensor([[17]]))
    trace.ensure_batch(3)
    assert trace.words() == (None, None)
    trace.store_words(torch.tensor([[2], [3], [4]]))
    trace.clear_rows(1, 2)
    assert trace.words()[0].tolist() == [[2], [-1], [4]]


def test_sentence_trace_owns_detached_sentence_teacher():
    s = SentenceTrace(batch=2)
    s.begin_sentence()
    word_ids = torch.tensor([[11, 12, -1], [21, -1, -1]])
    word_mask = word_ids >= 0
    leaves = torch.randn(2, 3, 5, requires_grad=True)
    marginal = torch.softmax(torch.randn(2, 1, 3), dim=-1)
    can = torch.tensor([True, False])

    s.store_words(word_ids, word_mask)
    word_parts = torch.tensor([
        [[1, 2], [3, -1], [-1, -1]],
        [[4, 5], [-1, -1], [-1, -1]],
    ])
    word_part_mask = word_parts >= 0
    s.store_word_parts(word_parts, word_part_mask)
    s.store_leaves(leaves)
    s.record_reduction(marginal, can)

    stored_ids, stored_mask = s.words()
    stored_leaves = s.leaves()
    stored_step = s.reduction_trace()[0]
    assert torch.equal(stored_ids, word_ids)
    assert torch.equal(stored_mask, word_mask)
    stored_parts, stored_part_mask = s.word_parts()
    assert torch.equal(stored_parts, word_parts)
    assert torch.equal(stored_part_mask, word_part_mask)
    assert stored_leaves.grad_fn is None
    assert stored_step[0].grad_fn is None
    # The trace is an observation, not an alias of mutable producer storage.
    with torch.no_grad():
        leaves.zero_()
        marginal.zero_()
    assert torch.count_nonzero(stored_leaves) > 0
    assert torch.count_nonzero(stored_step[0]) > 0


def test_sentence_trace_clear_row_masks_all_teacher_artifacts():
    s = SentenceTrace(batch=2)
    s.begin_sentence()
    s.store_words(torch.tensor([[1, 2], [3, 4]]))
    s.store_word_parts(
        torch.tensor([[[1, -1], [2, -1]], [[3, 4], [5, -1]]]),
        torch.tensor([[[True, False], [True, False]],
                      [[True, True], [True, False]]]))
    s.store_leaves(torch.ones(2, 2, 3))
    marginal = torch.ones(2, 1, 1)
    can = torch.tensor([True, True])
    s.record_reduction(marginal, can)

    s.clear_rows(0, 1)

    ids, mask = s.words()
    assert torch.equal(ids[0], torch.tensor([-1, -1]))
    assert not bool(mask[0].any())
    part_ids, part_mask = s.word_parts()
    assert torch.equal(part_ids[0], torch.full((2, 2), -1))
    assert not bool(part_mask[0].any())
    assert torch.count_nonzero(s.leaves()[0]) == 0
    assert not bool(s.reduction_trace()[0][1][0])
    assert bool(s.reduction_trace()[0][1][1])


def test_sentence_trace_fixed_choices_are_mapped_and_row_scoped():
    s = SentenceTrace(batch=2)
    s.prepare_choices(
        2, 5, device="cpu", unary_rule_ids=(3, 4),
        binary_rule_ids=(7, 8, 9))
    s.record_choice(
        1, torch.tensor([8, 9]), arity=2,
        mask=torch.tensor([True, False]))
    s.record_choice(
        3, torch.tensor([4, 3]), arity=1,
        mask=torch.tensor([True, True]))

    rule_ids, arities, mask = s.choices()
    assert rule_ids.tolist() == [
        [-1, 8, -1, 4, -1],
        [-1, -1, -1, 3, -1],
    ]
    assert arities.tolist() == [
        [0, 2, 0, 1, 0],
        [0, 0, 0, 1, 0],
    ]
    assert mask.tolist() == [
        [False, True, False, True, False],
        [False, False, False, True, False],
    ]
    assert s.rule_map(1).tolist() == [3, 4]
    assert s.rule_map(2).tolist() == [7, 8, 9]

    s.clear_rows(0, 1)
    rule_ids, arities, mask = s.choices()
    assert not bool(mask[0].any())
    assert bool(mask[1, 3])
    assert int(rule_ids[1, 3]) == 3
    assert int(arities[1, 3]) == 1


def test_sentence_trace_choice_write_is_fullgraph_visible():
    s = SentenceTrace(batch=2)
    s.prepare_choices(
        2, 4, device="cpu", unary_rule_ids=(2,),
        binary_rule_ids=(5, 6))

    def write_choice(rule_ids, mask, local_loss):
        s.record_choice(
            2, rule_ids, arity=2, mask=mask,
            local_structural_loss=local_loss)
        ids, arities, active = s.choices()
        return ids.clone(), arities.clone(), active.clone()

    compiled = torch.compile(write_choice, backend="eager", fullgraph=True)
    local_loss = torch.tensor([0.25, 0.75], requires_grad=True)
    ids, arities, active = compiled(
        torch.tensor([5, 6]), torch.tensor([True, False]), local_loss)
    assert ids[:, 2].tolist() == [5, -1]
    assert arities[:, 2].tolist() == [2, 0]
    assert active[:, 2].tolist() == [True, False]
    forward_loss = s.forward_loss()
    assert forward_loss is not None
    forward_loss.backward()
    assert local_loss.grad.tolist() == [1.0, 0.0]
