"""The training boundary must release both the graph and replay-owned state."""
from dataclasses import replace

import torch


def test_training_releases_final_publication_before_the_next_forward(tmp_path, monkeypatch):
    import util
    from test_compiled_word_chunk import _tiny_canonical_model

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, input_width=64, word_buckets='32',
                                  stm_capacity=32, batch_size=8)
    model.attention_budget = 3
    optimizer = model.getOptimizer(lr=.003)
    data = model.inputSpace.data
    for text in ('one plus two is three.', 'two plus one is three.'):
        texts = [text] * 8
        with data.runtime_batch(texts):
            monkeypatch.setattr(data, 'has_supervised_outputs', False)
            inputs = model.inputSpace.prepInput(texts)
            model.runBatch(train=True, optimizer=optimizer, batchSize=len(texts), split='runtime',
                           batch_override=(inputs, torch.empty(len(texts), 0)))
        assert model._single_backward_calls == 1
        assert [path for path, _ in model.held_graphs()] == []
        model.dispatch_per_row_reset([True] * len(texts))
        model.post_tick_compact()


def test_brick_cleanup_preserves_nested_trace_values_and_optimizer_leaves(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch)
    trace = model._reconstruction_stack()
    parameter = next(p for p in model.parameters() if p.requires_grad)
    value = parameter.reshape(-1)[:2].square()
    value.sum().backward()
    trace._chunk_state = (value, (value,))
    trace._case_state = (value,)
    trace._choice_action_records = value
    model.languageSpace._form_wholes = (value, parameter)
    model._tensor_pushed_ideas = value
    model._release_trained_brick()
    assert model.languageSpace._form_wholes[1] is parameter
    assert parameter.requires_grad and parameter.grad is not None
    for held in (trace._chunk_state[0], trace._chunk_state[1][0], trace._case_state[0],
                 trace._choice_action_records, model.languageSpace._form_wholes[0],
                 model._tensor_pushed_ideas):
        assert held.grad_fn is None
        assert torch.equal(held, value)


def test_replay_owned_bank_drops_table_graph():
    from BasicPercepts import BasicPercepts
    from test_item17_looks import hand_bank
    table = torch.randn(1, 2, 4, requires_grad=True).square()
    bank = replace(hand_bank([[1.]], [[1.]], [0], 1), table=table)
    object.__setattr__(bank, 'read_basis', (table,))
    table.sum().backward()
    BasicPercepts.release(bank)
    assert bank.read_basis is None
    assert bank.table.grad_fn is None
    assert torch.equal(bank.table, table)


def test_loop_checkpoints_reachable_through_a_deep_published_root():
    from Models import _carries_with_grad, _release_loop_checkpoints
    weight = torch.randn(2, 2, requires_grad=True)
    _, result = torch.while_loop(
        lambda t, value: t < 2,
        lambda t, value: (t + 1, torch.tanh(value @ weight).clone()),
        _carries_with_grad((torch.tensor(0), torch.ones(1, 2))))
    for _ in range(64):
        result = result.sin()
    result.sum().backward()
    assert _release_loop_checkpoints((result,)) > 0
    assert _release_loop_checkpoints((result,)) == 0


def test_symbol_arrival_reuses_graph_when_lane_producer_changes():
    from types import SimpleNamespace
    from torch._dynamo.testing import CompileCounter
    from SymbolField import SymbolField, _arrive_core

    counter = CompileCounter()
    owner = SimpleNamespace(_bank_addresses=torch.arange(3), _bank_orders=torch.zeros(3, dtype=torch.long))
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip',
                        _regions={'symbol_field_arrive': torch.compile(
                            _arrive_core, backend=counter, fullgraph=True)})
    keys = torch.eye(3)[None]
    logits = torch.zeros(1, 3, 2, requires_grad=True)
    field.pending = keys, logits, None, None
    state = keys.clone(), None, owner._bank_orders[None], None, owner._bank_addresses[None]
    lanes = torch.ones(1, 3, 2, requires_grad=True)
    for producer in (lanes.detach(), lanes):
        field.arrive(state, torch.tensor([True]), lanes=producer)
    assert counter.frame_count == 1
    field.loss().sum().backward()
    assert logits.grad is not None and lanes.grad is None


def test_first_upper_concepts_keep_the_same_compiled_seat_layout():
    from types import SimpleNamespace
    from Spaces import ConceptualSpace
    from FieldProjection import field_seats

    blocks = (512, 128, 32)
    owner = SimpleNamespace(_order_caps=lambda: blocks, _look_field_caps=lambda caps: caps)
    bucket = ConceptualSpace._bucketed_look_field_caps
    caps = bucket(owner, (9, 0, 0))
    assert caps == bucket(owner, (17, 1, 2)) == (256, 64, 32)
    assert bucket(owner, (300, 65, 32)) == blocks
    reached = torch.zeros(sum(blocks), 2, dtype=torch.bool)
    reached[2] = True
    before, _ = field_seats(reached, blocks, 1, live_caps=caps)
    assert (before[1:] == -1).all()
    reached[515, 1] = True
    after, _ = field_seats(reached, blocks, 1, live_caps=caps)
    assert torch.equal(before[:, 0], after[:, 0])
    assert after[256, 1] == 515 and (after[:, 1] >= 0).sum() == 2


def test_prepared_charge_has_one_layout_before_and_after_form_admission(monkeypatch):
    from types import SimpleNamespace
    from SentenceField import contents, prepare_charge_forms
    import Omission

    monkeypatch.setattr(Omission, 'target', lambda model: None)
    raw = torch.tensor([list(b'abaaba')])
    codes = torch.rand(260, 4, dtype=torch.float64, requires_grad=True)
    radix = SimpleNamespace(inverse_table=[bytes([i]) for i in range(256)],
                            byte_rows=lambda: torch.arange(256),
                            _basis=SimpleNamespace(lookup_rows=lambda ids: codes[ids]))
    owner = SimpleNamespace(_staged_concepts_in=raw[:, None],
                            perceptualSpace=SimpleNamespace(percept_store=radix))
    field = SimpleNamespace(where=torch.tensor([[[0, raw.shape[1]]]]))
    scope = torch.ones_like(raw, dtype=torch.bool)
    amounts = torch.rand(1, raw.shape[1], 256, dtype=torch.float64, requires_grad=True)
    for admission in ([], [b'zz'], [b'aba', b'ab', b'aa']):
        radix.inverse_table.extend(admission)
        prepared = prepare_charge_forms(owner, field)
        assert prepared[1][1].shape == (64, 8)
        expected = contents(radix, amounts, raw, scope, scope)
        actual = contents(radix, amounts, raw, scope, scope, prepared_forms=prepared)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for values in (actual, expected):
            assert torch.isfinite(values[0]).all()
        def gradients(result):
            return torch.autograd.grad(result[0].sum(), (amounts, codes))
        torch.testing.assert_close(gradients(actual), gradients(expected), rtol=0, atol=0)


def test_break_census_ignores_preamble_and_counts_repeated_breaks():
    from bench_sentence_speed import _graph_break_reasons

    warning = "W1212 torch/_dynamo/backends/debugging.py:58] eager backend ignoring extra kwargs\n"
    assert not _graph_break_reasons(warning)
    log = (warning + "Graph break in user code at loop.py:12\nGraph Break Reason: item\n"
           "Graph break (user stack suppressed due to duplicate graph break) in user code at "
           "loop.py:12\nGraph Break Reason: item\n")
    assert _graph_break_reasons(log) == {"loop.py:12 | item": 2}


def test_packing_inside_checkpoint_reuses_region_and_preserves_strided_gradients():
    from SentenceAttends import _packed_look_field
    from torch.utils.checkpoint import checkpoint
    from torch._dynamo.testing import CompileCounter
    counter = CompileCounter()
    region = torch.compile(lambda value: value.square().sum(), backend=counter, fullgraph=True)
    for tail in (7, 29, 13):
        state = torch.randn(8, 64 + tail, 2, requires_grad=True)
        view = state[:, :64].transpose(0, 1)[:, :, None]
        result = checkpoint(lambda value: region(_packed_look_field(value)), view,
                            use_reentrant=False, preserve_rng_state=False)
        expected = state[:, :64].contiguous().square().sum()
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(result, state), torch.autograd.grad(expected, state),
                                   rtol=0, atol=0)
    assert counter.frame_count == 1
