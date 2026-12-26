"""Decided round-one contracts; fixed examples never set a training seed."""
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch


@pytest.mark.parametrize('sigma_pi', [False, True], ids=['linear', 'sigma_pi'])
def test_look_gives_a_request_over_concepts_on_two_lanes(sigma_pi):
    """``look``'s request is expressed solely through a two-lane intension
    (``LookNetwork.ask`` / ``ask_against``): no separate bypass ``.where`` or
    ``.when`` heads exist on ``LookNetwork``."""
    from LookNetwork import LookNetwork
    from chooser_fixtures import randomize_head
    rows, streams = 3, 2
    read = LookNetwork(rows, 4, sigma_pi=sigma_pi)
    assert not hasattr(read, 'where')
    assert not hasattr(read, 'where_end')
    assert not hasattr(read, 'when')

    def lane(head, units):
        """A head's logits: the linear layer's, or the Sigma/Pi stack's read
        plus its own bias."""
        if not sigma_pi:
            return head(units)
        bias = read.ask_bias if head is read.ask else read.ask_against_bias
        return read._ask(head, units) + bias.to(units)

    x = read.encoding.of(read.given(torch.rand(streams, rows, 2), torch.rand(streams, rows, 2)))
    units = read.units(x)
    request = read.look(x)
    assert request.shape == (rows, streams, 2)
    # The tops start at nothing: every concept is asked for by one half.
    torch.testing.assert_close(request[:, :, 0], torch.full_like(request[:, :, 0], .5))
    torch.testing.assert_close(request[:, :, 1], torch.sigmoid(lane(read.ask_against, units)).T)
    # A read with weights asks by the logistic of its read, and the request's
    # gradient reaches the read's own weights.
    with torch.no_grad():
        if sigma_pi:
            randomize_head(read.ask)
            # Keep a hidden unit above the ReLU threshold here too: its For
            # row only adds, and its Against row (one width on) only removes.
            weight = read.encoder.stages[-1].sigma.weight
            weight[0].abs_()
            weight[len(weight) // 2].copy_(-weight[0])
        else:
            # Keep a hidden unit above the ReLU threshold for the gradient check.
            read.first.weight[0].zero_()
            read.first.bias[0] = 1.
            read.ask.weight.normal_()
            read.ask.bias.normal_()
    units = read.units(x)
    request = read(units)
    torch.testing.assert_close(request[:, :, 0], torch.sigmoid(lane(read.ask, units)).transpose(0, 1))
    torch.testing.assert_close(request[:, :, 1], torch.sigmoid(lane(read.ask_against, units)).T)
    request[..., 0].sum().backward()
    head, encoder = (read.ask, read.encoder) if sigma_pi else (read.ask, read.first)
    assert sum(float(p.grad.abs().sum()) for p in head.parameters() if p.grad is not None) > 0
    assert sum(float(p.grad.abs().sum()) for p in encoder.parameters() if p.grad is not None) > 0


def test_saved_review22_roots_recover_multisets_and_recompose_exactly():
    from Language import ConjunctionLayer, OperatorControl
    from DecompositionChooser import DecompositionChooser
    path = Path(__file__).resolve().parents[1] / 'test/fixtures/2026-10-05-operators-update/review22-miss.json'
    saved = json.loads(path.read_text())
    bank = torch.tensor(saved['codes'])[None].expand(4, -1, -1)
    roots = torch.tensor(saved['roots'])
    chooser = DecompositionChooser()
    # The captured roots retain their multisets and exact recomposition. The old
    # learned context weights are retired and are never installed.
    left, right, available, details = OperatorControl._bounded_binary_reconstruction(
        ConjunctionLayer(), roots, torch.zeros_like(roots), torch.zeros(4, dtype=torch.bool),
        torch.zeros(4, dtype=torch.bool), bank, torch.ones(4, 4, dtype=torch.bool), 4,
        chooser=chooser, return_details=True)
    assert available.all() and details['exact'].all()
    rows = torch.tensor(saved['rows'])
    indices = details['selected']
    recovered = torch.stack((rows[indices // 4], rows[indices % 4]), -1).sort(-1).values
    assert recovered.tolist() == [[0, 1], [0, 2], [1, 4], [2, 4]]
    torch.testing.assert_close(ConjunctionLayer().compose(left, right), roots)


def test_activation_features_standardized_only_over_valid_candidates():
    from test_decomposition_chooser import search
    from DecompositionChooser import DecompositionChooser
    bank = torch.tensor([[[.2, .8], [.7, .3], [.8, .4]]])
    details = search(bank, torch.tensor([[.12, .35]]), DecompositionChooser(),
        left_valid=torch.tensor([[True, True, False]]))[3]
    feature = details['features'][0, :2, 0, 1]
    torch.testing.assert_close(feature.mean(), torch.tensor(0.), atol=1e-6, rtol=0)
    torch.testing.assert_close(feature.square().mean(), torch.tensor(1.))
    assert details['features'][0, 2, 0, 1] == 0


def test_pole_operators_preserve_identity_and_keep_both_and_neither():
    from Language import NotLayer, NonLayer, ConjunctionLayer
    p = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [0., 0.], [.7, .2]])
    q = p.roll(1, 0)
    negate, withdraw = NotLayer(representation='poles'), NonLayer(representation='poles')
    conjunction = ConjunctionLayer(representation='poles')
    torch.testing.assert_close(negate(p), p.flip(-1))
    torch.testing.assert_close(withdraw(p), torch.zeros_like(p))
    torch.testing.assert_close(conjunction(p, q), torch.stack((torch.minimum(p[:, 0], q[:, 0]),
                                                            torch.maximum(p[:, 1], q[:, 1])), -1))
    assert not torch.equal(conjunction(p, q), conjunction(negate(p), q))
    code = torch.tensor([[.6, .2, .3]])
    from Intensions import positive
    assert torch.equal(NotLayer()(code).packed(), positive(code).swapped().packed())
    assert torch.equal(NonLayer()(code), code)


@pytest.mark.parametrize('attribute', ['footprintReads', 'footprintWrites'])
def test_footprint_mismatch_fails_at_load(attribute):
    from Language import Grammar
    with pytest.raises(ValueError, match='footprint'):
        Grammar()._fill_rule_list([], {'rule': dict(_='S = not.forward(S)', **{attribute: 'form'})})


def test_footprint_requires_a_declared_subsystem_writer(monkeypatch):
    from Language import Grammar, GRAMMAR_LAYER_CLASSES, NotLayer
    class Broken(NotLayer):
        effect_writes = ('budget',)
    monkeypatch.setitem(GRAMMAR_LAYER_CLASSES, 'broken', Broken)
    with pytest.raises(ValueError, match='footprint writes meaning'):
        Grammar()._fill_rule_list([], {'rule': 'S = broken.forward(S)'})


@pytest.mark.parametrize('kind', ['verb', 'modifier'])
def test_modifier_can_write_silent_coordinate_and_reverse_with_witness(kind):
    from Language import VerbLayer, ModifierLayer
    op = (VerbLayer if kind == 'verb' else ModifierLayer)(nInput=3, nOutput=3)
    shift = op._verb_shift if kind == 'verb' else op._modifier_shift
    operand = torch.tensor([[.6, .5, .35]], requires_grad=True)
    modifier = torch.tensor([[0., 1., 0.]])
    with torch.no_grad():
        shift[1, 1] = .25
    actual = op.compose(operand, modifier)
    assert actual[0, 1] > .5
    recovered, _ = op.reverse(actual, **{('verb_what' if kind == 'verb' else 'modifier_what'): modifier})
    torch.testing.assert_close(recovered, operand, atol=1e-6, rtol=1e-6)
    actual.sum().backward()
    assert shift.grad[1, 1] != 0


def test_identity_unary_cannot_exhaust_free_numeric_decoder(monkeypatch):
    from test_decoder_exploration import decoder
    model, policy = decoder(monkeypatch)
    model.attention.control._generate_binary_ops = (SimpleNamespace(meaning_layout=None, compose=lambda left,right: left+right),)
    model.attention.control._generate_unary_ops = (SimpleNamespace(meaning_layout=None, compose=lambda value:value),)
    model.attention.control.generate_unary_step = lambda parent, *a, **k: (
        parent, torch.zeros(parent.shape[0], dtype=torch.bool, device=parent.device))
    with torch.no_grad():
        policy.bias.copy_(torch.tensor([-1., 10., 2.]))
    event = torch.tensor([[[1., 2.], [0., 0.]]])
    output, count, truncated, _, actions, certified, residuals, frontier, features, tops = model._output_generate_walk(event, 8,
        require_symbols=False, return_trace=True)
    assert count.tolist() == [1] and not truncated.any()
    assert actions[0, 0] == 2
    torch.testing.assert_close(output[:, 0], event[:, 0])


def test_shipped_rule_footprints_and_alias_are_exhaustive():
    from Language import Grammar
    from AccessibleMind import OperatorFootprint, OperatorEffects
    grammar = Grammar(); grammar.load_from_grammar_file('complete.grammar')
    for rule in grammar.rules + grammar.thought_rules + grammar.ps_rules:
        OperatorFootprint(rule.footprint_reads, rule.footprint_writes).check_effects(
            OperatorEffects(rule.effect_reads, rule.effect_writes))
    rules = []
    grammar._fill_rule_list(rules, {'rule': dict(_='S = alias.forward(S)', implementation='not',
        footprintReads='meaning,poles,form', footprintWrites='meaning,poles,form')})
    assert rules[0].footprint_reads == rules[0].footprint_writes == ('meaning', 'poles', 'form')


@pytest.mark.parametrize('kind', ['verb', 'modifier'])
def test_gain_only_checkpoint_loads_with_zero_translation(kind):
    from Language import VerbLayer, ModifierLayer
    cls = VerbLayer if kind == 'verb' else ModifierLayer
    old, restored = cls(nInput=3, nOutput=3), cls(nInput=3, nOutput=3)
    state = {k: v for k, v in old.state_dict().items() if not k.endswith('_shift')}
    restored.load_state_dict(state, strict=True)
    x, y = torch.tensor([[.65, .5, .4]]), torch.tensor([[.1, .8, .2]])
    torch.testing.assert_close(restored.compose(x, y), old.compose(x, y), atol=0, rtol=0)


def test_answer_reader_covers_later_roles_after_pole_only_exclusion():
    """A zero first role must not silence the remaining answer at initialization."""
    from Layers import LDUReadout
    state = torch.random.get_rng_state().clone()
    reader = LDUReadout(48, 4)
    assert torch.equal(torch.random.get_rng_state(), state)
    value = torch.zeros(2, 48, requires_grad=True)
    with torch.no_grad():
        value[0, 16] = .25
        value[1, 32] = .75
    output = reader(value)
    assert not torch.equal(output[0], output[1])
    gradient, = torch.autograd.grad(output.sum(), value)
    assert bool(gradient.ne(0).all())
