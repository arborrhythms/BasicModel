"""The Summit's two independent commands both work without a sensory replay."""
from types import SimpleNamespace as NS

import pytest
import torch

import GraphPump
from Memory import STMChunks as C


@torch.no_grad()
def test_recalled_point_speaks_without_percept_ids(tmp_path, monkeypatch):
    from Memory import LongTermMemory
    from MemoryCache import stage_recall
    from MotorCortex import open_canvas, motor_field
    from Output import single_output
    from SentenceAttends import AttendBuffer
    from test_item17_places import nominate
    from test_item18_expect import lesson

    model = lesson(tmp_path, monkeypatch, 'look done act store recall',
                   {'fourCortices': True, 'attentionBudget': 6})
    try:
        nominate(model, ('Felix', 'Aster'))
        model.eval()
        owner = model._concept_owner()
        from FieldReverse import spelling
        seat = next(seat for row, seat in owner._concept_allocator.brought.items()
                    if bytes(spelling(owner.basic_percepts, row)) == b'Felix')
        point = owner.similarity_codebook.lookup_rows(torch.tensor([seat]))
        durable = LongTermMemory(point.size(1), 4)
        working = LongTermMemory(point.size(1), 4)
        from CognitiveState import CognitiveState
        state = CognitiveState.from_open(torch.zeros(1, 2, 2)).temporal(point.size(1))
        yes = torch.ones(1, dtype=torch.bool)
        state = state.advance(state.symbols, state.point(point, yes.long() - 1)[:, None], yes)
        stored, rank = state.unpack_point(state.focus[:, 0, 0])
        durable.append_idea(stored[0], trust=1., order=int(rank[0]))
        _, bank, memory = stage_recall(durable, working, owner, None, 1)
        state = state.advance(state.symbols, state.point(point * .9, rank)[:, None], yes)
        recalled, hit, memory = state.recall(bank, memory, yes)
        cognition = state.advance(state.symbols, recalled[:, None], hit)
        tree = C.empty(1, 3, point.size(1))
        assert hit.all()
        slot = C.at(tree).clamp_min(0)
        assert C.gather(tree[C.PERCEPTS], slot).eq(-1).all()
        assert not C.gather(tree[C.PERCEPT_ACTIVITY], slot).any()
        net = model.attention.network
        grid = model.where_registry.band(torch.arange(4))
        state = NS(owner=owner, motor_network=model.outputSpace.motor_network,
                   attention_network=net, motor_text_grid=grid, has_act=True)
        reader = NS(_walk_state=state, _articulation=lambda inputs, live: None)
        canvas = open_canvas(1, 2, point.size(1), point)
        buffer = AttendBuffer(None, None, None, None, canvas)
        hidden = torch.rand(1, net.width)
        buffer, _, _ = GraphPump.act(reader, NS(current=point, state=cognition), tree, buffer, hidden,
                                     yes.float(), None, yes)
        assert buffer.painted[3].tolist() == [1]
        torch.testing.assert_close(buffer.painted[0][:, 0], point, rtol=0, atol=0)
        field = motor_field(model, buffer.painted)
        result = single_output(model, NS(grammar_trace=()), field)
        assert result.texts == ('Felix',)
    finally:
        model.End()


@pytest.mark.parametrize('count', [1, 3])
def test_summit_heads_reach_imagination(count):
    from AttentionRF import SummitHeads
    from ConceptGeometry import Geometry
    heads = SummitHeads(16, 4, 2, count)
    with torch.no_grad():
        heads.stages[0].sigma.rf_weights.uniform_(-1, 1)
    basis = (torch.eye(4), torch.eye(4))
    geometry = Geometry(torch.arange(8), torch.ones(8, dtype=torch.bool), torch.arange(8), (4, 4))
    current = torch.zeros(2, 8, 2)
    hidden = torch.rand(2, 16)
    ideas, orders = heads.emit(hidden)
    _, requests, encoded = heads.read(hidden, current, basis, separate=True)
    assert requests.shape == (2, count, 8, 2)
    assert requests.abs().sum((2, 3)).gt(0).all()
    net = NS(cortex=heads)
    reader = NS(_walk_state=NS(owner=None, attention_network=net),
                model=NS(attention=NS(control=NS(TREE_OPERATORS=('imagine',)))))
    live = torch.ones(2, dtype=torch.bool)
    tick = GraphPump.Descent(reader, NS(current=current), None, None, None, live,
                             torch.zeros(2, dtype=torch.long), ('imagine',), None,
                             query=NS(active=live, source=current))
    together = GraphPump.intent(GraphPump.highlight(tick, requests, geometry, live, heads=encoded))
    torch.testing.assert_close(together.source.squeeze(2).transpose(0, 1),
                               heads.project(ideas, orders, basis))
    for index in range(count):
        keep = torch.arange(count) == index
        highlighted = GraphPump.highlight(tick, requests * keep[None, :, None, None],
                                          geometry, live, heads=encoded)
        result = GraphPump.intent(highlighted)
        expected = heads.project(ideas[:, keep], orders[:, keep], basis)
        torch.testing.assert_close(result.source.squeeze(2).transpose(0, 1), expected)
