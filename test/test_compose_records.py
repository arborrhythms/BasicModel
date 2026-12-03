"""Hard-path provenance and the exploration runtime transaction."""
from types import SimpleNamespace

import pytest
import torch

from Models import BasicModel
from Language import LanguageSpace


@pytest.mark.parametrize('committed', [False, True])
def test_retained_trial_reconstructs_every_admitted_leaf(committed):
    """The October 10 exploratory trace starts with `by`, then a binary fold.

    Before the trial hand-off `by` was masked out. Reusing that mask drops
    the first operand. Exercise the saved trace, including all packed rows,
    both while scoring and after the field is released at commit.
    """
    import json
    from pathlib import Path
    from SentenceAttention import SentenceField
    root = Path(__file__).resolve().parents[1]
    folder = root / 'test/fixtures/2026-10-10-item6/identity-corpus/development/passive-role-prototype/biased-failure-replay'
    saved = torch.load(folder / 'failure-context.pt', weights_only=True)
    context = json.loads((folder / 'failure-context.json').read_text())
    orders = [r['source_order'] for r in context['records']]
    rules, arities, mask = (saved[k] for k in ('rules', 'arities', 'mask'))
    language = SimpleNamespace(
        _cs_binary_rule_ids=rules[mask & (arities == 2)].unique(),
        _cs_unary_rule_ids=rules[mask & (arities == 1)].unique(),
        language_layer=SimpleNamespace(operation_layer=SimpleNamespace(pair_rewrites=())),
        local_op_from_rule_ids=LanguageSpace.local_op_from_rule_ids)
    trace = SimpleNamespace(choices=lambda: (rules, arities, mask),
                            _choice_positions=saved['positions'])
    field = object.__new__(SentenceField)
    field.scope = saved['word_active'] & (saved['sentence_ids'] == context['sentence'])
    field.positions = torch.arange(field.scope.shape[1])
    field.valid = torch.zeros_like(field.scope)
    # The turn at which each column arrived, -1 where none did.
    field.arrival_turn = torch.full(field.scope.shape, -1, dtype=torch.long)
    for b, order in enumerate(orders):
        field.valid[b, order] = True
        field.arrival_turn[b, order] = torch.arange(len(order))
    field.admission = field.valid.float()
    field.support = field.admission[..., None, None]
    field.source_order = lambda b: orders[b]
    isp = SimpleNamespace(_word_active_mask=saved['word_active'],
        _packed_sentence_ids=saved['sentence_ids'], _sentence_pack_enabled=True,
        _ar_grammar_leaf_mask=saved['grammar_leaf'])
    model = SimpleNamespace(_reconstruction_stack=lambda: trace, languageSpace=language,
        inputSpace=isp, conceptualSpace=SimpleNamespace(stm=SimpleNamespace(capacity=8)),
        _derivation_trace_capacity=lambda: 128, _sentence_field=field)
    with pytest.raises(ValueError, match='binary operation underflows'):
        BasicModel._derivation_program(model, t=context['sentence'])
    isp._ar_grammar_leaf_mask = field.grammar_leaves(isp._ar_grammar_leaf_mask)
    assert isp._ar_grammar_leaf_mask[2, 4]
    assert torch.equal(isp._ar_grammar_leaf_mask[~field.scope], saved['grammar_leaf'][~field.scope])
    if committed:
        model._sentence_field = None
        model._sentence_read_order = orders
    positions, actions, _, _ = BasicModel._derivation_program(model, t=context['sentence'])
    for b, order in enumerate(orders):
        assert positions[b, :len(order)].tolist() == order
        assert int((actions[b, :, 0] == 0).sum()) == len(order)


def _program_fixture():
    ids = torch.full((1, 14), -1, dtype=torch.long)
    arities = torch.zeros_like(ids)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    positions = torch.zeros_like(ids)
    # Push a, push b, then rewrite the older a and fold (rewrite(a), b).
    ids[0, 3:5] = torch.tensor([11, 10])
    arities[0, 3:5] = torch.tensor([1, 2])
    mask[0, 3:5] = True
    positions[0, 3] = 1
    trace = SimpleNamespace(choices=lambda: (ids, arities, mask),
                            _choice_positions=positions)
    language = SimpleNamespace(_cs_binary_rule_ids=torch.tensor([10]),
                               language_layer=SimpleNamespace(operation_layer=SimpleNamespace(pair_rewrites=())),
                               _cs_unary_rule_ids=torch.tensor([11]),
                               local_op_from_rule_ids=LanguageSpace.local_op_from_rule_ids)
    model = SimpleNamespace(_reconstruction_stack=lambda: trace, languageSpace=language,
        inputSpace=SimpleNamespace(_word_active_mask=torch.ones(1, 2, dtype=torch.bool)),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(capacity=2)), _derivation_trace_capacity=lambda: 16)
    return model, trace, ids


def test_older_slot_unary_is_preserved_in_the_committed_program():
    model, _, _ = _program_fixture()
    positions, actions, targets, _ = BasicModel._derivation_program(model)
    assert positions.tolist() == [[0, 1]]
    assert actions.tolist() == [[[0, -1, 0], [0, -1, 1], [2, 0, 1], [1, 0, -1]]]
    # Unary doubling and ordered binary subtraction expose an operand swap.
    stack = []
    for kind, _, word in actions[0].tolist():
        if kind == 0:
            stack.append([3., 5.][word])
        elif kind == 2:
            stack[-1-word] *= 2
        else:
            right, left = stack.pop(), stack.pop()
            stack.append(left - right)
    assert stack == [1.]
    assert targets[0, :4].tolist() == [0, 1, 2, 2]


def test_invalid_unary_position_is_not_silently_dropped():
    model, trace, _ = _program_fixture()
    trace._choice_positions[0, 3] = 2
    with pytest.raises(ValueError, match='unary position'):
        BasicModel._derivation_program(model)


def test_unknown_recorded_operation_is_not_silently_dropped():
    model, _, ids = _program_fixture()
    ids[0, 3] = 99
    with pytest.raises(ValueError, match='unknown recorded operation'):
        BasicModel._derivation_program(model)








def test_incomplete_forest_keeps_its_slots_for_reconstruction():
    buffer = torch.tensor([[[2., 3.], [5., 7.], [0., 0.]]])
    from chunk_fixtures import from_stack
    state = from_stack(buffer, torch.tensor([2]), torch.zeros(1, 3, dtype=torch.long),
        torch.zeros(1, 3, dtype=torch.long), torch.full((1, 3), -1, dtype=torch.long),
        torch.ones(1, 3))
    model = SimpleNamespace(conceptualSpace=SimpleNamespace(
        stm=SimpleNamespace(_buffer=buffer, state=state)))
    slots, depth = BasicModel._final_end_state(model, buffer[:, 1], torch.tensor([-2]))
    torch.testing.assert_close(slots, buffer)
    assert depth.tolist() == [-1]  # still ineligible for memory


def test_parallel_completion_guards_memory_without_serial_depths():
    model = SimpleNamespace(word_brackets=False, symbolSpace=SimpleNamespace(languageLayer=SimpleNamespace(
        _last_derivation={'complete': torch.tensor([True, False])})))
    assert BasicModel._compose_completed_rows(model).tolist() == [True, False]
    # A previous serial sentence has a different batch width. Parallel
    # context must use its own completion mask, not the stale serial depth.
    model._stm_post_depth = torch.tensor([-2])
    assert BasicModel._compose_completed_rows(model).tolist() == [True, False]
    model.word_brackets = True
    model._stm_post_depth = torch.tensor([-2, 1])
    assert BasicModel._compose_completed_rows(model).tolist() == [False, True]


def test_exploration_forces_one_used_round_for_each_packed_sentence():
    B, W, cap = 2, 4, 2
    actions = torch.full((B, 3 * W + W * 2 * cap), -1, dtype=torch.long)
    # Interleaved rows have distinct sets of used rounds, including both endings.
    actions[0, [0, 3, 20, 6, 9, 12]] = 2
    actions[1, [1, 21, 7, 13]] = 1
    attempted = actions >= 0
    model = SimpleNamespace(
        _reconstruction_stack=lambda: SimpleNamespace(_choice_actions=actions, _choice_attempted=attempted),
        inputSpace=SimpleNamespace(_word_active_mask=torch.ones(B, W, dtype=torch.bool),
            _packed_sentence_ids=torch.tensor([[0, 0, 1, 1], [0, 0, 1, 1]])),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(capacity=cap)))
    model._compose_round_owners = lambda actions: BasicModel._compose_round_owners(model, actions)
    copied, forced, owners = BasicModel._exploration_constraints(model)
    assert torch.equal(copied, actions)
    assert not bool((forced & ~attempted).any())
    for sid in (0, 1):
        assert ((owners == sid) & forced).sum(1).tolist() == [1, 1]














def test_one_word_packed_sentence_has_its_own_closing_and_program():
    model, trace, ids = _program_fixture()
    model.inputSpace._sentence_pack_enabled = True
    model.inputSpace._packed_sentence_ids = torch.tensor([[0, 1]])
    ids.fill_(-1)
    _ids, arities, mask = trace.choices()
    arities.zero_(); mask.zero_(); trace._choice_positions.zero_()
    # W=2, cap=2: final group at 6, first-word intermediate group at 10.
    ids[0, 10] = 11; arities[0, 10] = 1; mask[0, 10] = True
    owners, _, _ = BasicModel._compose_round_owners(model, ids)
    assert owners[0, 6:10].tolist() == [1] * 4
    assert owners[0, 10:14].tolist() == [0] * 4
    _, first, _, _ = BasicModel._derivation_program(model, t=0)
    final_positions, final, _, _ = BasicModel._derivation_program(model, t=1)
    assert first[0, :2].tolist() == [[0, -1, 0], [2, 0, 0]]
    assert final_positions.tolist() == [[1]]
    assert final[0, :1].tolist() == [[0, -1, 0]]


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('closing_budget', (0, 1))
def test_tensor_pipeline_records_both_one_word_packed_ends(tmp_path, monkeypatch, closing_budget):
    from test_compiled_word_chunk import _tiny_canonical_model
    from test_reverse_traversal import _stage_packed
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8',
                                  concept_rows=256, part_rows=128)
    model._tensor_peer_while_eager = True
    model.syntacticOrder = closing_budget
    # Unary-only rounds keep occupancy fixed and exhaust the declared budget.
    # That exposes a packed/final budget mismatch without a random STOP.
    chooser = model.languageSpace.language_layer.operation_layer.chooser
    def binary(x, candidates, *_args, **_kwargs):
        return (x.new_full((*x.shape[:2], 1), -1e6),
                x.new_full(candidates.shape[:-1], -1e6))
    def unary(x, candidates, *_args, **_kwargs):
        scores = x.new_full(candidates.shape[:-1], -1e6)
        scores[..., 0] = 0.
        return x.new_full((*x.shape[:2], 1), -1e6), scores
    chooser.score_binary, chooser.score_unary = binary, unary
    # This test calls the tensor body directly. Supply each word through
    # a supplied reading before exercising its two closing groups: the
    # staged read, which takes no look, is given every word as read.
    import ModelAttention
    stage = ModelAttention.stage_input
    def staged(model_):
        stage(model_)
        state = model_._attention_open() if model_._attention_open is not None else None
        if state is not None:
            live = state.spans[..., 1] > state.spans[..., 0]
            for word in range(live.shape[1]):
                state.record(torch.full((live.shape[0],), word), live[:, word])
            model_._attention_greedy = state.reading()
            ModelAttention.handoff(model_, model_._attention_greedy)
    monkeypatch.setattr(ModelAttention, 'stage_input', staged)
    def eager_while(condition, body, values):
        while bool(condition(*values)):
            values = body(*values)
        return values
    monkeypatch.setattr(torch, 'while_loop', eager_while)
    model._install_unit_span_fn()
    try:
        _stage_packed(model, [['a', 'b']])
        with torch.no_grad():
            # The tensor body records composition; the generated end field
            # and its output reader belong to the subsequent host close.
            _, state = model._forward_body(model._staged_in_sub, return_sentence_state=True)
        trace = model._reconstruction_stack()
        W = model.inputSpace._word_active_mask.shape[1]
        width = 2 * model.conceptualSpace.stm.capacity
        # The joining space is a delimiter, the last unit of the sentence it
        # follows: the first sentence ends at unit 1, whose closing is group 2.
        ids = model.inputSpace._packed_sentence_ids[0]
        assert ids[:3].tolist() == [0, 0, 1]
        end = int((ids == 0).nonzero().max())
        group = 3 * W + (end + 1) * width
        assert bool(trace._choice_attempted[0, 3 * W])
        assert bool(trace._choice_attempted[0, group])
        expected = min(closing_budget, width) if closing_budget > 0 else width
        assert int(trace._choice_attempted[0, 3 * W:3 * W + width].sum()) == expected
        assert int(trace._choice_attempted[0, group:group + width].sum()) == expected
    finally:
        model.End()
        model.symbolSpace.soft_reset()
