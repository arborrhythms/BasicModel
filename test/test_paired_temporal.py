"""Paired short-term cognitive history and its single descent."""
from types import SimpleNamespace as NS

import torch

from CognitiveState import CognitiveState
from AttentionRF import SummitHeads
from GraphPump import Descent, intent
from Proprioception import SEATS, latch_seats, summit_record, summit_width


def test_uniform_shift_and_cached_activation():
    state = CognitiveState.from_open(torch.zeros(2, 11, 2)).temporal(5, 3)
    for step in range(11):
        old = state
        extension = torch.rand_like(state.symbols)
        points = torch.rand(2, 3, 6)
        state = state.advance(extension, points, torch.tensor([True, False]))
        assert torch.equal(state.trace[0, 1:], old.trace[0, :-1])
        assert torch.equal(state.focus[0, 1:], old.focus[0, :-1])
        assert torch.equal(state.trace[0, 0], extension[0])
        assert not state.trace[1].any() and not state.focus[1].any()
    assert state.trace.shape == (2, 8, 11, 2)
    assert state.focus.shape == (2, 8, 3, 6)
    assert torch.equal(state.recency(), torch.arange(8, 0, -1) / 8)
    # The extension is deliberately independent of the point. Reprojecting
    # it from an idea cannot produce these exact cached values.
    active = torch.tensor([True, False])
    next_state = state.activate(torch.tensor([6, 3]), active)
    assert torch.equal(next_state.trace[0, 0], state.trace[0, 6])
    assert torch.equal(next_state.focus[0, 0], state.focus[0, 6])
    assert torch.equal(next_state.trace[1], state.trace[1])
    reader = NS(_walk_state=NS(owner=None), model=NS(attention=NS(control=NS(TREE_OPERATORS=()))))
    inputs = NS(current=next_state.symbols, state=next_state)
    cmd = Descent(reader, inputs, None, None, None, active, None, (), None, temporal=active)
    source = intent(cmd).source
    assert source.shape == (11, 2, 1, 2)
    assert torch.equal(source[:, 0, 0], state.trace[0, 6])
    assert not source[:, 1].any()
    core = torch.rand(2, SEATS)
    record = summit_record(core, state.focus, torch.rand(2, 4))
    assert record.size(1) == SEATS + summit_width(5, 3)
    assert torch.equal(record[:, latch_seats()], core[:, latch_seats()])
    assert torch.equal(record[:, SEATS:-4].reshape_as(state.focus), state.focus)


def test_nested_ordered_contraction_before_any_relation_is_seated():
    live = torch.ones(2, dtype=torch.bool)
    state = CognitiveState.from_open(torch.zeros(2, 1, 2)).temporal(7)
    pair = torch.rand(2, 7)
    for operands in (pair, pair.flip(0)):
        state = state.advance(state.symbols, state.point(operands, torch.zeros(2))[:, None], live)
    op = torch.rand(1, 7).expand(2, -1)
    part = state.contract(op, live, ~live)
    assert not torch.equal(part[0], part[1])
    state = state.advance(state.symbols, part[:, None], live)
    shared = state.point(torch.rand(1, 7).expand(2, -1), torch.zeros(2))
    state = state.advance(state.symbols, shared[:, None], live)
    nested = state.contract(op, live, ~live)
    assert not torch.equal(nested[0], nested[1])
    assert state.unpack_point(nested)[1].eq(2).all()
    assert state.trace.shape[2] == 1


def test_project_heads_uses_one_matmul_across_orders():
    from torch.fx.experimental.proxy_tensor import make_fx
    heads = SummitHeads(12, 6, 3, 2)
    basis = tuple(torch.rand(n, 6) for n in (3, 5, 4))
    idea, order = torch.rand(2, 2, 6), torch.rand(2, 2) * 2
    graph = make_fx(lambda i, o: heads.project_heads(i, o, basis))(idea, order)
    assert sum(n.target in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default)
               for n in graph.graph.nodes) == 1
    assert graph(idea, order).shape == (2, 2, 12, 2)


def test_activate_and_outward_request_share_one_descent():
    from GraphPump import concentrate
    from Memory import ParseFrontier
    from SentenceAttends import LookInputs

    active = torch.ones(2, dtype=torch.bool)
    no = ~active
    inputs = LookInputs.of(None, None, None, torch.zeros(2, 5, 2), None, None, None, None)
    state = inputs.state.temporal(4, 2)
    for _ in range(8):
        state = state.advance(torch.rand_like(state.symbols), torch.rand_like(state.focus[:, 0]), active)
    syntax = ParseFrontier.empty(2, 4, 4)
    control = NS(composition_enabled=False, TREE_OPERATORS=('activate',))
    # No projection basis is available to an activate-only menu.
    reader = NS(model=NS(attention=NS(control=control)),
                _walk_state=NS(attention_network=NS(cortex=True), owner=None, recall_bank=None))
    proposing = torch.rand(5, 2, 1, 2)
    tick = Descent(reader, inputs._replace(state=state), inputs, syntax, None, active,
                   torch.tensor([0, -1]), ('activate',), None, highlighted=(proposing, active))
    missing = torch.full((2,), -1)
    leaf = NS(peak=NS(row=missing), codes=torch.rand(2, 4))
    updated = concentrate(tick, state, syntax, missing, no, leaf, torch.tensor([True, False]),
                          torch.tensor([7, 3]), no, state.focus[:, 0, 0], active)
    result = updated.inputs.state
    assert torch.equal(result.trace[0, 0], state.trace[0, 7])
    assert torch.equal(result.focus[0, 0], state.focus[0, 7])
    assert torch.equal(result.trace[1, 0], proposing[:, 1, 0])
    assert torch.equal(intent(updated).source.squeeze(2).transpose(0, 1), result.trace[:, 0])
    assert torch.equal(result.trace[:, 1:], state.trace[:, :-1])
