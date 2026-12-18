"""Disjoint writers and fixed expectation evidence."""
import pytest
import torch


def test_expectation_does_not_write_its_context_or_routing():
    from Expectation import ActivationPredictor
    layer = ActivationPredictor(4, 8)
    source = torch.rand(2, 3, 4, requires_grad=True)
    routing = torch.rand(2, 8, requires_grad=True)
    # Against a target of one: a Sigma/Pi predictor starts at exactly zero,
    # where a square has no gradient for anything to receive.
    (layer(source, routing) - 1).square().sum().backward()
    assert source.grad is None
    assert routing.grad is None
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in layer.parameters())


def test_answer_vocabulary_alias_keeps_perceptual_owner():
    from types import SimpleNamespace
    from Models import BasicModel
    vocabulary = torch.nn.Linear(2, 2, bias=False)
    output = torch.nn.Linear(2, 1, bias=False)
    output.add_module('_vocabulary', vocabulary)
    output.motor_network = None
    model = SimpleNamespace(outputSpace=output, synthesis_parameters=lambda: ())
    optimizer = torch.optim.SGD(output.parameters(), lr=.1)
    groups = BasicModel.objective_parameter_groups(model, optimizer)
    assert any(p is vocabulary.weight for p in groups['reconstruction'])
    assert not any(p is vocabulary.weight for p in groups['output'])
    assert any(p is output.weight for p in groups['output'])


@pytest.mark.parametrize('inverse', (False, True), ids=('optimizer', 'inverse'))
def test_linear_field_reader_and_definitions_have_their_declared_writers(tmp_path, inverse):
    from pathlib import Path
    import xml.etree.ElementTree as ET
    from recon_bench import _build_model
    import Models
    root = Path(Models.__file__).resolve().parents[1]
    # Preserve this fixture's taught definitions and dimensions; §3.1
    # requires its parallel field operations to be declared explicitly.
    config = ET.parse(root / 'data/XOR_symbols.xml')
    language = ET.SubElement(ET.SubElement(config.getroot(), 'SymbolSpace'), 'language')
    ET.SubElement(language, 'grammar').text = str(root / 'data/field.grammar')
    path = tmp_path / 'definitions.xml'
    config.write(path)
    model, _, _, _ = _build_model(str(path))
    try:
        from ConceptLessons import teach_concept_lessons
        teach_concept_lessons(model)
        # training.inverseSigmaPi: the conceptual Sigmas learn locally,
        # outside the optimizer, or through it.
        model.inverse_sigma_pi = inverse
        optimizer=model.getOptimizer(lr=.01)
        groups=model.objective_parameter_groups(optimizer)
        cs=model.conceptualSpaces[0]
        # The taught names are columns of the order-zero Sigma; the orders
        # above keep their coefficients in the store.
        # ConceptStore.values is a computed view. Check the actual leaves.
        store = cs._concept_allocator.layer(0)
        leaves = [cs.order_zero.value] + [c for sigma in store.orders for c in (sigma.value, sigma.contrary)]
        if inverse:
            # One local trainer owns them; no objective's optimizer group does.
            assert [t for t in model._inverse_session.sparse if t.cs is cs]
            assert not any(p is leaf for leaf in leaves for group in groups.values() for p in group)
        else:
            # The answer trains the order-zero Sigma through the motor readout.
            assert any(p is cs.order_zero.value for p in groups['output'])
            assert not any(p is cs.order_zero.value for p in groups['reconstruction'])
            for sigma in store.orders:
                for coefficients in (sigma.value, sigma.contrary):
                    assert any(p is coefficients for p in groups['reconstruction'])
                    assert not any(p is coefficients for p in groups['output'])
        assert all(any(p is q for q in groups['output'])
                   for p in model.outputSpace.field_readout.parameters())
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
@pytest.mark.parametrize('inverse', (False, True), ids=('optimizer', 'inverse'))
def test_trial_consumers_share_one_record_and_answer_cannot_write_it(monkeypatch, inverse):
    from pathlib import Path
    import Models
    import util
    from test_mm_xor import _fresh_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    root = Path(Models.__file__).resolve().parents[1]
    model, _, data = _fresh_model(str(root/'data/XOR_grammar.xml'))
    with torch.no_grad():
        model.outputSpace.field_readout.weight.fill_(.1)
    reconstructed, answered = [], []
    import SentenceField
    reconstruct = SentenceField.reconstruct
    answer = Models.BasicModel._sentence_numeric_error
    def read(owner, record, errors, active, **kwargs):
        reconstructed.append(record)
        return reconstruct(owner, record, errors, active, **kwargs)
    def score(self, state, sid, active, observation, **kwargs):
        record = observation['record']
        answered.append(record)
        cost = answer(self, state, sid, active, observation, **kwargs)
        gradients = torch.autograd.grad(cost.sum(), (observation['answer_field'].evidence,), retain_graph=True, allow_unused=True)
        assert any(g is not None and bool(g.abs().any()) for g in gradients)
        return cost
    raw, target = next(iter(data.data_loader(split='train', num_streams=4)))
    # This ownership check needs actual lexical handles. Repeated sensory
    # observations no longer allocate word identities.
    from nomination_fixtures import nominated_forms
    nominated_forms(model, ['hello world', 'hello there', 'loving world', 'loving there'])
    # Establish the prior sensory observation before the measured trial.
    with torch.no_grad():
        model.forward(model.inputSpace.prepInput(raw))
    model.End()
    monkeypatch.setattr(SentenceField, 'reconstruct', read)
    monkeypatch.setattr(Models.BasicModel, '_sentence_numeric_error', score)
    # The trial's answer reads the words the reading put on the tree, and
    # the loop forces no enqueue (572b84e38b): the reading is supplied.
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    model.inverse_sigma_pi = inverse
    optimizer = model.getOptimizer(lr=.01)
    discourse = model.symbolSpace.expectation
    expecting = [m for m in (*(cs.concept_expectation for cs in model.conceptualSpaces),
                             getattr(discourse, '_inter_predictor', None),
                             getattr(model, 'percept_expectation', None)) if m is not None]
    before = [{k: v.detach().clone() for k, v in m.named_parameters()} for m in expecting]
    try:
        batch = model.inputSpace.prepInput(raw), model.outputSpace.prepOutput(target)
        model.runBatch(train=True, optimizer=optimizer, batchSize=4, split='train', batch_override=batch)
        # The row is read once: one record, shared by both consumers.
        assert len(reconstructed) == len(answered) == 1
        assert reconstructed[0] is answered[0]
        assert reconstructed[0].primed.rows.shape[0] == 4
        from PrependedSymbols import word_view
        assert (word_view(model.inputSpace, 'concept_ids') > 0).any()
        torch.testing.assert_close(model._word_symbol_concept_ids(),
                                   word_view(model.inputSpace, 'concept_ids'))
        report = model.ownership_gradient_diagnostics(optimizer)
        assert report['conflicts'] == 0
        writers = {r['owner'] for r in report['parameters'] if r['writers']}
        if inverse:
            # Expectation's Sigma/Pi stages are no optimizer's: they learn
            # locally from the error their receipts took, committed after
            # the step. The trial moved them.
            assert {'reconstruction', 'output'} <= writers
            assert any(not torch.equal(held[k], v) for m, held in zip(expecting, before)
                       for k, v in m.named_parameters())
        else:
            assert {'reconstruction', 'expectation', 'output'} <= writers
        # Candidate selection has no pathwise derivative. A scorer writes
        # only when this unseeded trial samples a non-tied candidate departure.
        assert writers <= {'reconstruction', 'expectation', 'output', 'attention'}
        assert all(set(row['writers']) <= {'R', 'A'} for row in report['parameters'])
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


def test_disjoint_projection_uses_one_traversal_and_rechecks_live_edges(monkeypatch):
    from GradientProjection import backward, receipt
    model = torch.nn.Module()
    model.conceptualSpaces = ()
    model.reader = torch.nn.Parameter(torch.tensor([1., 2.]))
    model.writer = torch.nn.Parameter(torch.tensor([3., 4.]))
    model.idle = torch.nn.Parameter(torch.tensor(0.))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    # Inputs may be shared without making an optimizer leaf shared.
    x = torch.tensor([1., 2.], requires_grad=True)
    calls = []
    grad = torch.autograd.grad
    inside = []

    def counted(*args, **kwargs):
        # A default-device mode (a non-CPU run) dispatches the same call
        # through this attribute again: count the outer traversal only.
        if inside:
            return grad(*args, **kwargs)
        calls.append(kwargs.get('retain_graph', False))
        inside.append(True)
        try:
            return grad(*args, **kwargs)
        finally:
            inside.pop()

    monkeypatch.setattr(torch.autograd, 'grad', counted)
    model.reader.grad = torch.tensor([.25, .5])
    costs = dict(reconstruction=(x * model.reader).sum(),
                 output=(x * model.writer).sum() + model.reader.detach().sum())
    backward(model, costs, optimizer, 2., scale=4.)
    assert calls == [False]
    assert torch.equal(model.reader.grad, torch.tensor([8.25, 16.5]))
    assert torch.equal(model.writer.grad, torch.tensor([4., 8.]))
    assert model.idle.grad is None and x.grad is None
    assert model._projection_writers == {id(model.reader): {'R'}, id(model.writer): {'A'}}
    assert receipt(model)['reader']['fraction_projected'] == 0.

    # With the same objective names and parameter groups, a new answer
    # depends on the reader through a view. Project only its opposing part.
    calls.clear()
    optimizer.zero_grad(set_to_none=True)
    backward(model, dict(reconstruction=model.reader[0],
                         output=model.writer.sum() - 3 * model.reader.view(-1)[0] + model.reader[1]),
             optimizer, 1.)
    assert calls == [True, False]
    assert torch.equal(model.reader.grad, torch.ones(2))
    assert torch.equal(model.writer.grad, torch.ones(2))
    assert model._projection_writers[id(model.reader)] == {'R', 'A'}
    assert receipt(model)['reader']['fraction_projected'] == .5


def test_disjoint_projection_preserves_sparse_rows_and_missing_gradients():
    from GradientProjection import backward, receipt

    class NoWriter(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, grad):
            return None

    model = torch.nn.Module()
    model.conceptualSpaces = ()
    model.similarity_codebook = torch.nn.Module()
    weight = model.similarity_codebook.W = torch.nn.Parameter(torch.ones(5, 2))
    model.answer = torch.nn.Parameter(torch.tensor(1.))
    model.inactive = torch.nn.Parameter(torch.tensor(3.))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01)
    rows = torch.tensor([1, 1, 4])
    r = torch.nn.functional.embedding(rows, weight, sparse=True).sum()
    backward(model, dict(reconstruction=r, output=model.answer + NoWriter.apply(model.inactive)),
             optimizer, .5)
    assert weight.grad.is_sparse
    assert torch.equal(weight.grad.coalesce().indices(), torch.tensor([[1, 4]]))
    assert torch.equal(weight.grad.coalesce().values(), torch.tensor([[1., 1.], [.5, .5]]))
    assert model.inactive.grad is None and id(model.inactive) not in model._projection_writers
    assert model.answer.grad == 1.
    assert set(receipt(model)) == {'answer', '.similarity_codebook.W.row.1', '.similarity_codebook.W.row.4'}
