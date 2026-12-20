"""Reading is certified after native checkpoint restoration, without supplying a walk."""
import pytest
import torch

from pretrain_reading import LESSON, ROOT, load_lesson, qualifies, run


def test_reading_lesson_keeps_reversals_and_repetitions_in_the_held_out_set():
    spec = load_lesson(LESSON)
    unseen = set(spec['test'])
    assert len(unseen) >= 100
    assert all(' '.join(reversed(text.split())) in unseen for text in unseen)
    assert any(len(set(text.split())) < len(text.split()) for text in unseen)
    assert set(spec['required']).issubset(unseen)
    assert not unseen.intersection(spec['train'] + spec['validation'])
    for split in ('train', 'validation'):
        assert set(' '.join(spec[split]).split()) == set(' '.join(unseen).split())


def test_a_required_pair_fails_even_above_the_percentage_bar():
    spec = load_lesson(LESSON)
    row = dict(correct=121, total=122, failures=spec['required'][:1])
    assert not qualifies({'sampled': row, 'evaluation': row}, spec['required'], .99)


def test_reading_lesson_updates_only_during_batches_shown_in_source_order(monkeypatch, eager_reading):
    import SentenceTraining
    from Models import BaseModel
    from data import Data
    from pretrain_reading import train_reader
    from taught_cut import taught_cut, install
    cut = taught_cut()
    data = Data()
    model, _ = BaseModel.from_config(str(ROOT / 'data/XOR_grammar.xml'), data=data)
    install(model, cut)
    optimizer = model.getOptimizer()
    run_batch, step = model.runBatch, optimizer.step
    batches_seen, steps_seen, shown = [], [], []
    objectives = []
    surrogate = SentenceTraining.surrogate
    inside = False

    def observe_objectives(costs, reconstruction_strength):
        objectives.append({name for name, cost in costs.items()
                           if torch.is_tensor(cost) and cost.requires_grad})
        return surrogate(costs, reconstruction_strength)

    def observe_batch(*args, **kwargs):
        nonlocal inside
        assert kwargs['train'] and kwargs['batch_override'][1].numel() == 0
        assert not data.has_supervised_outputs
        # The lesson shows each sentence read in its source order, and no answer.
        shown.append(model._attention_supplied_reading.parts)
        batches_seen.append(kwargs['batchSize'])
        inside = True
        try:
            return run_batch(*args, **kwargs)
        finally:
            inside = False

    def observe_step(*args, **kwargs):
        assert inside, 'the lesson trained outside the model presentation'
        steps_seen.append(True)
        return step(*args, **kwargs)

    monkeypatch.setattr(model, 'runBatch', observe_batch)
    monkeypatch.setattr(optimizer, 'step', observe_step)
    monkeypatch.setattr(SentenceTraining, 'surrogate', observe_objectives)
    try:
        data.load('xor')
        original_inputs = data.train_input
        spec = dict(train=['hello world', 'world hello'], validation=['hello hello'],
                    batch_size=2, epochs=1, minimum_accuracy=.99)
        turn = [value.detach().clone() for value in model.attention_network.saccade.parameters()]
        train_reader(model, spec, optimizer)
        assert batches_seen == [2] and steps_seen
        assert any('reconstruction' in names for names in objectives)
        # The shown reading taught Attention's turn.
        assert any(not torch.equal(now, was) for now, was in zip(model.attention_network.saccade.parameters(), turn))
        assert {tuple(tuple(part) for part in row) for row in shown[0]} == {
            ((b'hello', 0), (b'world', 0)), ((b'world', 0), (b'hello', 0))}
        assert getattr(model, '_attention_supplied_reading', None) is None
        assert data.train_input is original_inputs and data.has_supervised_outputs
        assert model.environment.training_step_count == 1
    finally:
        model.End()


def test_checkpoint_certifies_sampled_and_evaluation_reading(tmp_path, eager_reading):
    from Assessment import checkpoint_qualification
    from taught_cut import every_model_taught
    with every_model_taught():
        report = run(ROOT / 'data/XOR_grammar.xml', LESSON, tmp_path / 'run')
    assert report['passed'], report['test']
    for row in report['test'].values():
        assert row['total'] == 122 and row['correct'] / row['total'] >= .99
        assert set(row['failures']).isdisjoint(load_lesson(LESSON)['required'])
    restored = checkpoint_qualification(tmp_path / 'run/reader.ckpt', 'what is cat ?')
    assert restored['age'] == pytest.approx(report['age'])
    assert restored['status'] == ('qualified' if report['age'] >= restored['required']
                                   else 'not qualified at that age')

    # Start another corpus from the certified checkpoint using the normal optimizer.
    from data import Data
    from Models import BaseModel
    data = Data()
    model, _ = BaseModel.from_config(str(ROOT / 'data/XOR_grammar.xml'), data=data)
    try:
        assert model.load_weights(str(tmp_path / 'run/reader.ckpt'), require_match=True)
        assert model.inputSpace.data is model.outputSpace.data is data
        before = model.environment.training_step_count
        data.load('xor')
        model.runEpoch(optimizer=model.getOptimizer(), batchSize=4, split='train', max_batches=1)
        assert model.environment.training_step_count == before + 1
    finally:
        model.End()


def test_missing_or_nonfinite_checkpoint_age_cannot_qualify(tmp_path):
    from Assessment import checkpoint_qualification
    path = tmp_path / 'reader.ckpt'
    for state in ({}, {'age': torch.tensor(float('nan'))}):
        torch.save({'state_dict': state}, path)
        with pytest.raises(ValueError, match='age'):
            checkpoint_qualification(path, 'what is cat ?')


def request_credit(look, cost):
    """How much of ``cost`` reaches each of the request's three readers:
    the sought head (content), the avoided head (place) and the layer that
    reads the encoding (the caller). Linear heads take the gradient on their
    weights. A Sigma/Pi head learns locally (``InverseLearning``): what
    reaches it is the error its stages' inverse receipts take, which the
    local learner applies."""
    if look.use_sigma_pi:
        readers = [list(module.stages) for module in (look.ask, look.ask_against, look.encoder)]
        leaves = [stage._inverse_receipt for stages in readers for stage in stages]
    else:
        readers = [[look.ask], [look.ask_against], [look.first]]
        leaves = [module.weight for (module,) in readers]
    grads = iter(torch.autograd.grad(cost, leaves, allow_unused=True, retain_graph=True))
    credit = []
    for stages in readers:
        total = 0.
        for stage in stages:
            g = next(grads)
            if g is None:
                continue
            if look.use_sigma_pi:
                # The receipt holds the input, the output error and a count.
                g = g[2 * stage.pi.nInput:-1]
            total += float(g.abs().sum())
        credit.append(total)
    return tuple(credit)


@pytest.mark.parametrize('sigma_pi, cut', ((False, False), (True, True), (True, False)),
                         ids=('linear', 'sigma_pi', 'sigma_pi-uncut'))
def test_fixation_error_reaches_the_request_and_preserves_native_displacement(tmp_path, monkeypatch, eager_reading,
                                                                              sigma_pi, cut):
    """Measure the ordinary expectation term on the actual request and percept grid."""
    import Attention
    from LookForecast import OccurrenceCredit
    from Layers import Error
    from test_item17_places import model_for, nominate
    from test_item18_expect import read
    # This measures the gradient on a fixation. A completely free operator
    # draw can finish without a single look. Leave its request and every
    # occurrence choice free while supplying the look/enqueue mechanism.
    model = model_for(tmp_path, monkeypatch, rules='look enqueue',
                      architecture_overrides={'sigmaPiPredictors': sigma_pi, 'singlePump': False, 'sparseGraph': False})
    assert model.inputSpace.look_network.use_sigma_pi is sigma_pi
    from reading_fixtures import take_binary_rules
    take_binary_rules(model, monkeypatch)
    try:
        nominate(model, ('This', 'is', 'This is'))
        policy = []
        draw = Attention.occurrence_probabilities
        def measured(scores):
            probabilities = draw(scores)
            if probabilities.requires_grad:
                policy.append(probabilities)
            return probabilities
        monkeypatch.setattr(Attention, 'occurrence_probabilities', measured)
        register = OccurrenceCredit.register
        gradients = []
        def capture(credit, registry):
            register(credit, registry)
            cost = Error._value(registry._terms['attention.next_observation']).sum()
            if policy:
                choices = torch.autograd.grad(cost, policy, allow_unused=True, retain_graph=True)
                assert all(value is None for value in choices)
            gradients.append(request_credit(model.inputSpace.look_network, cost))
        monkeypatch.setattr(OccurrenceCredit, 'register', capture)
        observe, match = OccurrenceCredit.measure, Error.pyramid_match
        fields = []
        def capture_observation(credit, anticipated, span, **kwargs):
            def capture_grid(put, wanted, axes=(1,)):
                fields.append(wanted.detach())
                return match(put, wanted, axes)
            with monkeypatch.context() as context:
                context.setattr(Error, 'pyramid_match', staticmethod(capture_grid))
                return observe(credit, anticipated, span, **kwargs)
        monkeypatch.setattr(OccurrenceCredit, 'measure', capture_observation)
        # ``training.localBoundaryCut`` (on by default) stops credit at what
        # the look observes, not between its heads and its encoder.
        model.local_boundary_cut = cut
        optimizer = model.getOptimizer(lr=.01)
        for _ in range(2):
            policy.clear()
            read(model, 'This is This', training=True, optimizer=optimizer)
            model.End()
        assert policy
        assert all(max(row[lane] for row in gradients) > 0 for lane in range(2))
        # The heads hand their inverse credit to the encoder below them.
        assert max(row[2] for row in gradients) > 0
        observed = max(fields, key=lambda x: float(x.sum()))
        # Compare offline at the same width and mass, once at the native
        # places and once one byte away. Both inputs came from the look.
        original = torch.nn.functional.pad(observed, (0, 0, 0, 1))
        shifted = torch.nn.functional.pad(observed, (0, 0, 1, 0))
        exact, mass = match(original, original)
        displaced, same_mass = match(shifted, original)
        torch.testing.assert_close(exact, mass)
        torch.testing.assert_close(mass, same_mass)
        assert (displaced < exact).any()
        other_content, _ = match(original.roll(1, dims=-1), original)
        assert (other_content < exact).any()
        print('Request gradient magnitudes (content, place, hidden)', gradients,
              'pyramid match (exact, shifted, changed channels)',
              float(exact.sum()), float(displaced.sum()), float(other_content.sum()))
    finally:
        model.End()
