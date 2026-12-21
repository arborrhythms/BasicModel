"""Native 2-place [start, end] .where vector contract tests."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'bin'))

from architecture import AXIS_WIRES, POINT_WIRES, WHEN_WIRES, WHERE_AXES, WHERE_WIRES, canonical_shape
from WhereRegistry import WhereRegistry


def test_canonical_where_is_two_place_vector():
    assert POINT_WIRES == AXIS_WIRES * WHERE_AXES
    assert WHERE_WIRES == 2 * POINT_WIRES
    for space in ('InputSpace', 'PartSpace', 'ModalSpace', 'WholeSpace', 'SymbolSpace'):
        assert canonical_shape(space) == (WHERE_WIRES, WHEN_WIRES)
    assert canonical_shape('ConceptualSpace') == (0, 0)
    assert canonical_shape('OutputSpace') == (0, 0)


def test_registry_span_band_round_trips_regions_points_and_silence():
    reg = WhereRegistry([('text', 64), ('parts', 32)])
    spans = torch.tensor([[0, 5], [6, 11], [3, 4], [-1, -1], [10, 10]])
    codes = reg.span_band(spans)
    assert codes.shape == (5, WHERE_WIRES)
    assert reg.grid.shape == (96, POINT_WIRES)
    decoded = reg.decode_span(codes)
    expected = torch.tensor([[0, 5], [6, 11], [3, 4], [-1, -1], [-1, -1]])
    assert torch.equal(decoded, expected)
    # Single-point band is a zero-extent region [p, p].
    pts = torch.tensor([0, 7, -1])
    p_codes = reg.band(pts)
    assert p_codes.shape == (3, WHERE_WIRES)
    assert torch.equal(p_codes[..., :POINT_WIRES], p_codes[..., POINT_WIRES:])
    assert torch.equal(reg.decode(p_codes), torch.tensor([0, 7, -1]))
    assert torch.equal(reg.decode_span(p_codes), torch.tensor([[0, 1], [7, 8], [-1, -1]]))
    # Domain encode_span offsets by slice start.
    part_code = reg.encode_span('parts', torch.tensor([[2, 6]]))
    assert torch.equal(reg.decode_span(part_code), torch.tensor([[66, 70]]))


def test_registry_box_band_round_trips_3d_bounding_box():
    reg = WhereRegistry([('text', 16), ('scene', (8, 8, 1), (0, 2, 0))])
    lo = torch.tensor([[1, 3, 0], [-1, 0, 0]])
    hi = torch.tensor([[5, 7, 0], [2, 2, 0]])
    codes = reg.box_band(lo, hi)
    assert codes.shape == (2, WHERE_WIRES)
    corners = reg.encoding.decode_span_places(codes)
    assert corners.shape == (2, 2, WHERE_AXES)
    assert torch.equal(corners[0, 0], lo[0])
    assert torch.equal(corners[0, 1], hi[0])
    assert not codes[1].ne(0).any()


def test_proprioception_stroke_rows_use_single_where_wires():
    """The record keeps one where code for the last stroke. The rows before it,
    as wide, are silent: the place attended stands on the graph."""
    from Proprioception import record, rows, width
    layout = rows(10)
    assert layout['stroke'].start - layout['now'].stop == WHERE_WIRES
    assert layout['stroke'].stop - layout['stroke'].start == WHERE_WIRES
    assert width(10) == layout['motor_fill'] + 1
    reg = WhereRegistry([('text', 32)])
    stroke = reg.span_band(torch.tensor([[2, 7], [-1, -1]])).detach()
    from architecture import WHEN_WIRES
    made = record(torch.zeros(2, 10), torch.zeros(2), words_left=torch.zeros(2), unit_pending=torch.zeros(2),
                  motor_room=torch.zeros(2), now=torch.zeros(WHEN_WIRES), stroke=stroke)
    assert made.shape == (2, width(10))
    assert torch.equal(made[:, layout['stroke']], stroke.clamp(0, 1).to(made))
    assert not made[:, layout['now'].stop:layout['stroke'].start].ne(0).any()


def test_look_place_and_concept_evidence_preserve_region_extent():
    from ConceptEvidence import placement
    from SentenceAttends import look_place
    reg = WhereRegistry([('text', 32)])
    span = torch.tensor([[[1, 4], [6, 10], [15, 20]]])
    share = torch.tensor([[0.5, 0.25, 0.0]])
    bank = SimpleNamespace(registry=reg, span=span)
    lp = look_place(bank, share)
    assert lp.shape == (1, WHERE_WIRES)
    assert torch.equal(reg.decode_span(lp), torch.tensor([[1, 10]]))

    owner = SimpleNamespace(where_registry=reg)
    reading = SimpleNamespace(where=torch.tensor([[[2, 8], [-1, -1]]]), when=torch.tensor([[[0, 1], [-1, -1]]]))
    _, bands = placement(owner, reading, torch.zeros(1))
    assert bands.shape == (1, 2, WHERE_WIRES + WHEN_WIRES)
    assert torch.equal(reg.decode_span(bands[..., :WHERE_WIRES]), torch.tensor([[[2, 8], [-1, -1]]]))


def test_spatial_match_reads_two_place_direction_directly():
    from LookNetwork import spatial_match
    reg = WhereRegistry([('text', 32)])
    bank = SimpleNamespace(
        registry=reg,
        span=torch.tensor([[[0, 2], [0, 6], [8, 10]]]),
        where=torch.tensor([[[0, 2], [0, 6], [8, 10]]]),
        activity=torch.tensor([[1.0, 1.0, 1.0]]),
        place_axes=None,
        table=None,
    )
    direction = torch.zeros(1, WHERE_WIRES)
    # Positive weight along the end-corner x-axis favors the wider [0, 6] span at start 0.
    direction[0, POINT_WIRES:POINT_WIRES + AXIS_WIRES] = 1.0
    score = spatial_match(bank, direction)
    assert score.shape == (1, 3)
    assert score[0, 1] != score[0, 0]


def test_local_field_factor_is_exact_and_autograd_ties_reach_both_ports():
    from BasicPercepts import field_factor, lesser
    entries = torch.tensor([[[0., 0.]], [[.3, .7]], [[.7, .3]]])
    lanes = entries[None]
    reference = field_factor(lanes, entries)
    with torch.no_grad():
        assert torch.equal(field_factor(lanes, entries), reference)
    a = entries.clone().requires_grad_()
    b = entries.clone().requires_grad_()
    gradients = torch.autograd.grad(lesser(a, b).sum(), (a, b))
    assert all(torch.equal(g, torch.ones_like(a)) for g in gradients)


def test_axis_sharing_restores_exact_distances_including_gaps_before_softmax():
    from FieldReverse import where_match
    registry = WhereRegistry([('text', 256, (1, 0, 0)),
                              ('image', (5, 7), (1, 1, 1)),
                              ('symbols', (1, 1, 600), (0, 0, 1), 400)])
    grid = registry.grid.detach()
    wires = torch.rand(2, 7, WHERE_WIRES, device=grid.device)
    assert sum(m is not None for m in registry.distance_maps) == 2
    with torch.no_grad():
        reference = where_match(wires, grid, registry.axes, 3.)
        for tiled in (False, True):
            actual = where_match(wires, grid, registry.axes, 3.,
                                 distance_maps=registry.distance_maps,
                                 tiled=tiled, tile_elements=24000)
            assert torch.equal(actual, reference)
