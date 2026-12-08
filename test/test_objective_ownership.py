"""Disjoint writers and fixed expectation evidence."""
import pytest
import torch


def test_expectation_does_not_write_its_context_or_routing():
    from Expectation import ActivationPredictor
    layer = ActivationPredictor(4, 8)
    source = torch.rand(2, 3, 4, requires_grad=True)
    routing = torch.rand(2, 8, requires_grad=True)
    layer(source, routing).square().sum().backward()
    assert source.grad is None
    assert routing.grad is None
    assert any(p.grad is not None and torch.count_nonzero(p.grad) for p in layer.parameters())


def test_objectives_write_only_their_owners_even_with_shared_graphs():
    from ObjectiveOwnership import backward_owned
    representation, predictor, reader = [torch.nn.Parameter(torch.tensor(1.)) for _ in range(3)]
    costs = {'reconstruction': representation,
             'expectation': 100 * representation + 2 * predictor,
             'output': 100 * representation + 3 * reader}
    owners = {'reconstruction': (representation,), 'expectation': (predictor,), 'output': (reader,)}
    backward_owned(costs, owners)
    assert representation.grad.item() == 1
    assert predictor.grad.item() == 2
    assert reader.grad.item() == 3


def test_reconstruction_pullback_cannot_credit_an_answer_parameter():
    from ObjectiveOwnership import backward_owned
    from SentenceCompose import fork_perception
    percept = torch.nn.Parameter(torch.tensor(2.))
    reader = torch.nn.Parameter(torch.tensor(3.))
    (leaf,), pullback = fork_perception((percept * 2,))
    backward_owned({'reconstruction': leaf, 'output': -leaf + reader},
                   {'reconstruction': (percept,), 'expectation': (), 'output': (reader,)},
                   pullback=pullback)
    assert percept.grad.item() == 2
    assert reader.grad.item() == 1


def test_answer_vocabulary_alias_keeps_perceptual_owner():
    from types import SimpleNamespace
    from Models import BasicModel
    from ObjectiveOwnership import backward_owned
    vocabulary = torch.nn.Linear(2, 2, bias=False)
    output = torch.nn.Linear(2, 1, bias=False)
    output.add_module('_vocabulary', vocabulary)
    model = SimpleNamespace(outputSpace=output, synthesis_parameters=lambda: ())
    optimizer = torch.optim.SGD(output.parameters(), lr=.1)
    groups = BasicModel.objective_parameter_groups(model, optimizer)
    assert any(p is vocabulary.weight for p in groups['reconstruction'])
    assert not any(p is vocabulary.weight for p in groups['output'])
    backward_owned({'reconstruction': vocabulary.weight.sum(),
                    'output': output.weight.sum() + 7 * vocabulary.weight.sum()}, groups)
    torch.testing.assert_close(vocabulary.weight.grad, torch.ones_like(vocabulary.weight))
    torch.testing.assert_close(output.weight.grad, torch.ones_like(output.weight))


def test_linear_field_reader_and_definitions_have_their_declared_writers(tmp_path):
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
        optimizer=model.getOptimizer(lr=.01)
        groups=model.objective_parameter_groups(optimizer)
        cs=model.conceptualSpaces[0]
        # The taught names are columns of the order-zero Sigma; the orders
        # above keep their coefficients in the store.
        for coefficients in (cs.order_zero.value, cs._concept_allocator.layer(0).values):
            assert any(p is coefficients for p in groups['reconstruction'])
            assert not any(p is coefficients for p in groups['output'])
        assert all(any(p is q for q in groups['output'])
                   for p in model.outputSpace.field_readout.parameters())
    finally:
        model.End()


@pytest.mark.usefixtures('taught_models')
def test_trial_consumers_share_one_record_and_answer_cannot_write_it(monkeypatch):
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
    # A word is found on its concept_mint_count-th reading (sigma-pi §21,
    # rule 20): the readings before the trial's own.
    for _ in range(model._concept_owner().concept_mint_count - 1):
        with torch.no_grad():
            model.forward(model.inputSpace.prepInput(raw))
        model.End()
    monkeypatch.setattr(SentenceField, 'reconstruct', read)
    monkeypatch.setattr(Models.BasicModel, '_sentence_numeric_error', score)
    # The trial's answer reads the words the reading put on the tree, and
    # the loop forces no enqueue (572b84e38b): the reading is supplied.
    from reading_fixtures import read_in_source_order
    read_in_source_order(model, monkeypatch)
    # Learned legality (item 1.2) leaves the untaught chooser free to take an
    # operator that cannot run, round after round, and never look: the
    # supplied reading names only the look and the enqueue after it.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    optimizer = model.getOptimizer(lr=.01)
    try:
        batch = model.inputSpace.prepInput(raw), model.outputSpace.prepOutput(target)
        model.runBatch(train=True, optimizer=optimizer, batchSize=4, split='train', batch_override=batch)
        assert len(reconstructed) == len(answered) == 2
        assert all(a is b for a, b in zip(reconstructed, answered))
        assert reconstructed[0].primed is reconstructed[1].primed
        assert reconstructed[0].primed.rows.shape[0] == 4
        from PrependedSymbols import word_view
        torch.testing.assert_close(model._word_symbol_concept_ids(),
                                   word_view(model.inputSpace, 'concept_ids'))
        report = model.ownership_gradient_diagnostics(optimizer)
        assert report['conflicts'] == 0
        writers = {r['owner'] for r in report['parameters'] if r['writers']}
        assert {'reconstruction', 'expectation', 'output'} <= writers
        # Candidate selection has no pathwise derivative. A scorer writes
        # only when this unseeded trial samples a non-tied candidate departure.
        assert writers <= {'reconstruction', 'expectation', 'output', 'attention'}
        assert all(set(row['writers']) <= {'R', 'A'} for row in report['parameters'])
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()
