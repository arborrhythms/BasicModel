"""Synchronous selection, request ownership and on-demand projection."""
import pytest
import torch

from CognitiveState import CognitiveState
from test_attention_look_act import B, D, V, _networks, _state, _tree


def test_forced_look_owns_request_and_gradient():
    net = _networks()
    tree = _tree()
    state = _state()
    rows = torch.ones(B, dtype=torch.bool)
    baseline = net.attention(state, tree)
    fixed = baseline.encoded
    first = net.look.look(fixed, rows)
    with torch.no_grad():
        net.attention.op_bias[0].add_(1.)
    changed = net.attention(state, tree)
    assert not torch.equal(baseline.scores, changed.scores)
    torch.testing.assert_close(changed.encoded, fixed, atol=0, rtol=0)
    assert torch.equal(changed.percepts, baseline.percepts)
    assert torch.equal(net.look.look(changed.encoded, rows), first)
    with torch.no_grad():
        net.look.ask_bias.zero_()
        net.look.ask.weight.zero_()
        net.look.ask.bias.zero_()
        net.look.ask_bias[0] = 1.
    request = net.look.look(fixed, rows)
    assert not torch.equal(first, request)
    assert torch.equal(changed.scores, net.attention(state, tree).scores)
    request[0, :, 0].sum().backward()
    assert net.look.ask_bias.grad[0] > 0
    assert net.attention.op_head.grad is None and net.attention.op_bias.grad is None


def test_equal_mass_implications_and_unexpected_evidence_can_change_choice(monkeypatch):
    import Salience
    def forbidden(*args, **kwargs):
        raise AssertionError("menu scoring descended into sensory space")

    for name in ("above", "reverse", "rows_asked", "rows_asked_lanes"):
        monkeypatch.setattr(Salience, name, forbidden)
    net = _networks()
    # A controlled readout, independent of any training outcome. Concepts
    # zero and one have the same mass and orthogonal code directions.
    with torch.no_grad():
        net.book.W.copy_(torch.eye(V, D))
        for parameter in net.attention.parameters():
            parameter.zero_()
        net.attention.first.weight[0, 2 * D] = 1.
        net.attention.first.weight[1, 2 * D + 1] = 1.
        net.attention.first.weight[2, D] = 2.
        net.attention.op_head[:3, :3] = torch.eye(3)
    empty = torch.zeros(B, V, 2)
    implications = empty.clone()
    implications[0, 0, 0] = implications[1, 1, 0] = 1.
    state = CognitiveState.from_open(empty, primed=implications, observed=empty)
    first = net.attention(state, None)
    assert first.scores.argmax(-1).tolist() == [0, 1]
    # An arbitrary raw opening cannot change the shared menu read.
    changed = net.attention(state.with_opened(torch.rand_like(empty)), None)
    torch.testing.assert_close(first, changed, atol=0, rtol=0)
    contrary = empty.clone()
    contrary[0, 0, 1] = 1.
    next_round = net.attention(state.with_symbols(contrary), None)
    assert next_round.scores.argmax(-1).tolist() == [2, 1]

    # Seek a different detail while the first is implied For and observed
    # Against. The sensory request must leave both records intact.
    with torch.no_grad():
        net.look.ask.weight.zero_()
        net.look.ask.bias.zero_()
        net.look.ask_bias.zero_()
        net.look.ask.bias[2] = 1.
    request = net.look.look(next_round.encoded, torch.ones(B, dtype=torch.bool))
    assert request[:, 0, 0].argmax() == 2
    assert implications[0, 0, 0] == contrary[0, 0, 1] == 1
    assert not implications[:, 2].any() and not contrary[:, 2].any()


@pytest.mark.usefixtures('serial_loop')
def test_live_menu_enqueue_and_thought_do_not_project(tmp_path, monkeypatch):
    from RoundProfile import measure
    from test_item14_tree_operators import supplied, leaves
    from test_item18_expect import lesson, read
    from test_item17_places import nominate

    model = lesson(tmp_path, monkeypatch, 'look done enqueue dequeue')
    try:
        nominate(model, ('alpha',))
        trees = supplied(model, monkeypatch, ['dequeue'])
        with torch.no_grad():
            _, profile = measure(lambda: read(model, 'alpha'))
        assert len(leaves(trees[-2])) == 1 and not leaves(trees[-1])
    finally:
        model.End()
    assert profile['networks']['Attention']['calls'] > profile['networks']['Sensation']['calls'] > 0
    traversals = profile['traversals']
    assert any(key.startswith('Sensation/') for key in traversals)
    assert not any(key.startswith(('Attention/', 'Cognition/')) for key in traversals)


def test_withheld_detail_cannot_enter_visible_context_or_its_gradient():
    from LookForecast import LookForecast
    evidence = torch.rand(B, 2, V, 2, requires_grad=True)
    visible = torch.tensor([[True, False], [False, True]])
    context = LookForecast._context(evidence, visible)
    other = torch.where(visible[..., None, None], evidence, 1 - evidence)
    assert torch.equal(context, LookForecast._context(other, visible))
    gradient, = torch.autograd.grad(context.sum(), evidence)
    assert not gradient[~visible].any()
    assert gradient[visible].any()


def test_mixed_projection_demand_uses_one_dispatch_packet():
    from SentenceAttends import _projection_demand
    from bench_sentence_speed import _run_host_read_census
    names = ('dequeue', 'imagine', 'visualize', 'act')

    def dispatch(trees, look, stroke=None):
        scheduled = (None, None, None, torch.tensor(look), None, None, torch.tensor(trees),
                     None, None, None, stroke)
        return _projection_demand(scheduled, names)

    assert dispatch([0, -1], [False, False]) == (False, False, {0, -1})
    assert dispatch([1, 3], [False, True]) == (True, True, {1, 3})
    result, reads = _run_host_read_census(
        lambda: dispatch([1, 2], [False, False], torch.tensor([True, False])))
    assert result == (False, True, {1, 2})
    assert reads['by_method'] == {'tolist': 1}


@pytest.mark.parametrize('speak', [False, True])
@pytest.mark.usefixtures('serial_loop')
def test_fixed_schedule_looks_once_and_preserves_reconstruction(monkeypatch, speak):
    from Assessment import begin_echo_lesson
    from Attention import ComposeRounds
    from Language import LanguageSpace
    from RoundProfile import measure
    from test_item11_joint_candidates import student

    act = LanguageSpace.TREE_OPERATORS.index("act")
    choose = ComposeRounds.choose

    def script(self, chooser, scores, *args, **kwargs):
        turn = int(self.turn)
        if turn == 0:
            column = chooser._look_menu_columns[0]
        elif turn == 1:
            column = chooser._push_menu_column[0]
        elif turn == 2 and speak:
            column = chooser._tree_menu_columns[act]
        else:
            column = chooser._look_menu_columns[1]
        forced = torch.full_like(scores, -16.)
        forced[:, column] = 16.
        return choose(self, chooser, forced, *args, **kwargs)

    monkeypatch.setattr(ComposeRounds, 'choose', script)

    def run(enabled):
        model = student()
        try:
            begin_echo_lesson(model)
            model.eval()
            model._install_unit_span_fn()
            model._fixed_round_schedule = True
            assert model.project_on_demand is False
            model.project_on_demand = enabled
            with torch.no_grad():
                report, profile = measure(lambda: model.understand(model.inputSpace.prepInput(['hi'])))
            return report.input_reconstruction.sentence_costs, profile
        finally:
            model.End()

    # Replay the process's fresh draw, including the model initialization.
    initial = torch.get_rng_state()
    reference, full = run(False)
    torch.set_rng_state(initial)
    # Project-on-demand may stop before the fixed schedule's last round,
    # so the two runs need not leave the generator in one state.
    actual, demand = run(True)
    assert torch.equal(actual, reference)
    assert full['networks']['Sensation']['calls'] > demand['networks']['Sensation']['calls'] == 1
    assert full['networks']['Action']['calls'] > demand['networks']['Action']['calls'] == int(speak)
    assert not any(key.startswith('Attention/') for key in demand['traversals'])
