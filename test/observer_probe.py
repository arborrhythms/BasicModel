"""Child process for the ordinary single-path observation contract."""
import torch


def test_ordinary_batch(tmp_path, monkeypatch, eager_reading):
    from test_compiled_word_chunk import _tiny_canonical_model
    from operators_gate_observer import capture_final_derivations, record, save_ownership

    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=1)
    try:
        optimizer = model.getOptimizer(lr=.003)
        inputs = model.inputSpace.prepInput(["alpha beta"])
        with capture_final_derivations() as rows:
            model.runBatch(train=False, batchSize=1, batch_override=(inputs, torch.empty(1, 0)))
        assert len(rows) == 1
        row = rows[0, 0]
        costs = row['cost_components']
        assert set(costs) == {'reconstruction', 'expectation', 'answer'}
        assert torch.isfinite(torch.tensor(list(costs.values()))).all()
        torch.testing.assert_close(torch.tensor(row['credit_total']),
                                   torch.tensor(costs['reconstruction']) + torch.tensor(costs['answer']))
        record(row)
        save_ownership(model, optimizer)
    finally:
        model.End()
