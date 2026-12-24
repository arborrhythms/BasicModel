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
    # The local session publishes its proposals once for each batch.
    commit, commits = optimizer.commit, []
    monkeypatch.setattr(optimizer, 'commit', lambda *a, **kw: (commits.append(1), commit(*a, **kw))[1])
    for text in ('one plus two is three.', 'two plus one is three.'):
        texts = [text] * 8
        with data.runtime_batch(texts):
            monkeypatch.setattr(data, 'has_supervised_outputs', False)
            inputs = model.inputSpace.prepInput(texts)
            model.runBatch(train=True, optimizer=optimizer, batchSize=len(texts), split='runtime',
                           batch_override=(inputs, torch.empty(len(texts), 0)))
        assert len(commits) == 1
        commits.clear()
        assert [path for path, _ in model.held_graphs()] == []
        model.dispatch_per_row_reset([True] * len(texts))
        model.post_tick_compact()


def test_brick_cleanup_preserves_nested_trace_values_and_optimizer_leaves(tmp_path, monkeypatch):
    from test_compiled_word_chunk import _tiny_canonical_model
    model = _tiny_canonical_model(tmp_path, monkeypatch)
    trace = model._reconstruction_stack()
    # A model is built with autograd off; one leaf is given a graph here.
    parameter = next(model.parameters()).requires_grad_(True)
    value = parameter.reshape(-1)[:2].square()
    value.sum().backward()
    trace._chunk_state = (value, (value,))
    trace._choice_action_records = value
    model.attention.control._form_wholes = (value, parameter)
    model._tensor_pushed_ideas = value
    model._release_trained_brick()
    assert model.attention.control._form_wholes[1] is parameter
    assert parameter.requires_grad and parameter.grad is not None
    for held in (trace._chunk_state[0], trace._chunk_state[1][0],
                 trace._choice_action_records, model.attention.control._form_wholes[0],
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
