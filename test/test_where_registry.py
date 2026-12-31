"""Signed spatial ladders and the immutable effector grid."""
import pytest
import torch

from WhereRegistry import WhereRegistry


def registry():
    return WhereRegistry([
        ('text', 4096, (1, 0, 0)), ('scene', (7, 5, 2), (1, 1, 1)),
        ('proprioception', (1, 1, 25), (0, 0, 1)),
        ('motor', 4096, (-4096, 0, 0)), ('motor_intensity', (7, 5, 2), (-7, -5, -2))])


def test_signed_places_and_spans():
    r = registry()
    enc = r.encoding
    half = enc.maxVal // 2
    positions = torch.arange(-half, half)
    wires = enc.encode(positions)
    assert torch.equal(enc.decode_index(wires), positions)
    assert torch.equal(enc.decode(wires).round().long(), positions)
    assert torch.equal((wires[1:, 0] - .5).sign(), positions[1:].sign())
    ids = torch.arange(r.capacity)
    xyz = r.place(ids)
    assert torch.unique(xyz, dim=0).size(0) == len(ids)
    assert torch.equal(r.decode(r.band(ids)), ids)
    assert torch.equal(enc.decode_place(r.band(ids)), xyz)
    assert torch.equal(enc.decode_place(enc.encode_positions(xyz).flatten(-2)), xyz)
    for source, action in [('text', 'motor'), ('scene', 'motor_intensity')]:
        def places(name):
            return r.place(torch.arange(*r.slices[name]))
        assert torch.equal(places(action), -places(source))
        spans = torch.tensor([[0, 1], [1, 5]])
        encoded = r.encode_span(action, spans)
        expected = spans + r.slices[action][0]
        assert torch.equal(r.decode_span(encoded), expected)
        assert torch.equal(enc.decode_span_places(encoded), r.place(expected - torch.tensor([0, 1])))
    assert r.place(torch.tensor(r.slices['proprioception'][0])).tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match='share a place'):
        WhereRegistry([('a', 4, (-3, 0, 0)), ('b', 3, (-4, 0, 0))])


def test_motor_is_a_half_space_even_outside_declared_boxes():
    r = registry()
    xyz = torch.tensor([[-1, 0, 0], [-5000, 3, -123], [-1, -1, -1],
                        [1, 0, 0], [2, 2, 2], [0, 0, 25], [0, 0, 0]])
    wires = r.encoding.encode_place(xyz)
    assert torch.equal(r.is_motor(wires), xyz[:, 0] < 0)
    assert not r.is_motor(torch.zeros_like(wires)).any()


def test_compiled_stamped_writes_are_sparse_and_reuse_one_graph():
    from MotorCortex import open_canvas, write
    from Proprioception import MotorJunctions
    r = registry()
    points = torch.rand(2, 8)
    canvas = open_canvas(2, 8, 8, points, r, intensity=True)
    assert not canvas[0].any() and not canvas[1].any() and not canvas[3].any()
    assert r.is_motor(canvas[2]).all()
    graphs = []
    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward
    @torch.compile(backend=backend, fullgraph=True)
    def tick(canvas, wires):
        pressure = r.is_motor(wires).float()
        return write(canvas, MotorJunctions(points, pressure[:, None], wires, pressure))
    for index in (2, 0, 2):
        xyz = torch.tensor([[-1.1-index, .1, .1], [1., 0., 0.]])
        point = r.encoding.encode_place(xyz)
        wires = torch.cat((point, point), -1)
        updated, feedback = tick(canvas, wires)
        assert torch.equal(updated[2], canvas[2])
        assert torch.equal(feedback[0, :-2], canvas[2][0, index])
        assert torch.equal(updated[0][0, index], points[0])
        assert not updated[1][1].any() and not feedback[1].any()
        canvas = updated
    assert len(graphs) == 1
    assert canvas[3].tolist() == [2, 0]
