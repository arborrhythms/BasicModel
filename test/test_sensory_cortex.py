"""A bounded sensory field over a complete indexed opening."""
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest
import torch

from BasicPercepts import PerceptBank, consume, muxed, stamp_bank_state, state_of, when_of, where_of
from HostReads import HostReads, accelerator_rules
from SensoryCortex import dictionary, index_input, inspection, local_position, source_position
from StreamBrick import slice_stream_bank
from WhereRegistry import WhereRegistry
from architecture import WHEN_WIRES


def test_text_cortex_default_matches_the_schema():
    data = Path(__file__).resolve().parents[1] / 'data'
    model = ET.parse(data / 'model.xml')
    schema = ET.parse(data / 'model.xsd')
    capacity = schema.find(".//{http://www.w3.org/2001/XMLSchema}element[@name='sensoryCortex']")
    assert model.findtext('.//architecture/sensoryCortex') == capacity.get('default') == '64'


def opening():
    registry = WhereRegistry([('text', 16)])
    span = torch.tensor([[[0, 1], [0, 2], [1, 2], [2, 3], [0, 0]]])
    token = torch.tensor([[0, 0, 0, 1, -1]])
    words = span[:, [1, 3]]
    real = token >= 0
    when = torch.tensor([[[17, 18], [17, 18]]])
    ticks = torch.rand(1, 1, WHEN_WIRES).expand(-1, 2, -1)
    content = torch.tensor([[[1., 0.], [.5, .4], [0., 1.], [1., 0.], [0., 0.]]])
    wires = torch.cat((registry.span_band(span).detach(), ticks[:, :1].expand(1, 5, -1)), -1)
    table = muxed(content, torch.stack((wires, 1 - wires), -1) * real[..., None, None])
    bank = PerceptBank((0, 1), torch.eye(2), span, token, torch.where(real, 17, -1),
                       table, real.float(), words, when, 2, 1, ticks, registry)
    drive = content.permute(2, 0, 1).contiguous()
    object.__setattr__(bank, 'cortex', (drive, torch.ones_like(drive), drive))
    object.__setattr__(bank, 'shared_instant', True)
    return bank


def test_content_shares_a_reference_and_location_and_time_round_trip():
    raw = opening()
    bank = index_input(raw, 2)
    assert bank.table.numel() == 0 and bank.read_basis is None
    assert bank.indexed.address[0, 0] == bank.indexed.address[0, 3]
    assert bank.indexed.address[0, 1] != bank.indexed.address[0, 2]
    assert bank.indexed.tick.size(1) == 1
    assert torch.equal(inspection(bank).table, raw.table)
    with pytest.raises(ValueError, match="sensoryCortex"):
        index_input(raw, 0)


def test_only_selected_extents_materialize_and_stamp_the_present_attention():
    raw = opening()
    bank = index_input(raw, 2)
    target = torch.tensor([[[1., 0.]], [[0., 0.]]])
    with accelerator_rules(), HostReads() as reads:
        cortex, own, _, _, idx, valid = slice_stream_bank(None, bank, None, bank.activity, expected=target)
    reads.assert_boundary()
    assert valid.all() and idx.tolist() == [[0, 3]]
    assert torch.equal(cortex.source_token, raw.token.gather(1, idx))
    assert torch.equal(cortex.table, raw.table[:, [0, 3]])
    assert torch.equal(own, torch.ones(1, 2))
    assert not torch.equal(*where_of(cortex.table, 2)[0].unbind())
    basic = SimpleNamespace(_state_entries=lambda rows, table: table.new_ones(len(rows), 4, 2))
    for stamp in (torch.tensor([[.7, .4]]), torch.tensor([[.2, .8]])):
        view = stamp_bank_state(cortex, stamp, basic=basic, for_read=True)
        assert torch.equal(when_of(view.table, 2)[..., 0], raw.when_band)
        assert torch.equal(state_of(view.table, 2)[..., 2:, 0], stamp[:, None].expand(-1, 2, -1))
    assert torch.equal(inspection(bank).table, raw.table)


def test_one_seat_can_revisit_all_unconsumed_parts_and_reserve_graph_operand():
    bank = index_input(opening(), 1)
    own = bank.activity
    request = torch.tensor([[[0., 0.]], [[1., 0.]]])
    _, _, _, _, idx, _ = slice_stream_bank(None, bank, None, own, expected=request)
    assert idx.item() == 2
    field = SimpleNamespace(index=idx)
    source = source_position(field, torch.tensor([0]))
    assert source.item() == 2
    assert local_position(field, source).item() == 0
    assert local_position(field, torch.tensor([-1])).item() == -1
    assert source_position(field, torch.tensor([-1])).item() == -1
    untouched, _ = consume(bank, own, source, torch.tensor([False]))
    assert torch.equal(untouched, own)
    own, _ = consume(bank, own, source, torch.tensor([True]))
    assert own.tolist() == [[1., 0., 0., 1., 0.]]
    for reserved, expected in ((source, 2), (None, 0)):
        _, _, _, _, idx, _ = slice_stream_bank(None, bank, None, own, expected=request, attachment=reserved)
        assert idx.item() == expected


def test_equal_contents_with_separate_gradients_are_never_aliased():
    codes = torch.ones(2, 3, 4, requires_grad=True)
    bank, keys = dictionary(codes)
    bank[keys[1, 2]].sum().backward()
    assert codes.grad.sum() == 4 and codes.grad[1, 2].eq(1).all()


def test_xml_limit_applies_before_ascent_and_until_descent(tmp_path, monkeypatch):
    import GraphPump
    from Assessment import begin_echo_lesson
    from test_item17_places import nominate
    from test_item18_expect import lesson

    model = lesson(tmp_path, monkeypatch, 'look enqueue act done',
                   dict(singlePump=True, sensoryCortex=2))
    try:
        assert model.sensory_cortex == 2
        begin_echo_lesson(model, include_act=True)
        model.eval()
        nominate(model, ('alpha',))
        observed = []
        propose = GraphPump.propose
        def trace(reader, ascent, peak, *args):
            source = reader._walk_state.bank
            field = ascent[5]
            assert source.indexed is not None and source.token.size(1) > 2
            assert source.table.numel() == 0
            assert field.selected_table.size(1) == field.index.size(1) == 2
            assert field.events.size(2) == ascent[0].evidence.size(2) == 2
            observed.append(source.indexed)
            leaf = propose(reader, ascent, peak, *args)
            assert leaf.percepts.size(-1) == leaf.activity.size(-1) == source.response_width
            assert 0 < source.response_width <= len(source.rows) < 256
            return leaf
        monkeypatch.setattr(GraphPump, 'propose', trace)
        with torch.no_grad(), accelerator_rules():
            model.understand(model.inputSpace.prepInput(['alpha']))
        assert observed and all(index is observed[0] for index in observed)
    finally:
        model.End()


def test_native_response_bound_preserves_companions_without_a_fixed_cap(monkeypatch):
    import BasicPercepts
    from SentenceAttends import strongest

    # Different extents cannot respond to one located leaf. Every row of
    # the same extent can, even when there are more than the old 256.
    widths = [1, 3, 3, 5] + [7] * 257
    bank = SimpleNamespace(rows=tuple(range(len(widths))), row_ids=torch.arange(len(widths)))
    basic = SimpleNamespace(place_rows=set(), conjunctions={}, _retired_ephemeral_rows=set(),
                            is_value=lambda row: False)
    monkeypatch.setattr(BasicPercepts, 'form_geometry', lambda _, row, **kw: (widths[row],))
    BasicPercepts.BasicPercepts.prepare_locations(basic, bank)
    assert bank.response_width == 257
    values = torch.rand(len(widths), 2).add_(1).requires_grad_()
    active = bank.native_width[:, None] == torch.tensor([3, 7])
    with accelerator_rules(), HostReads() as census:
        ids, power = strongest(bank.row_ids, values * active, bank.response_width)
    census.assert_boundary()
    assert ids[0, :2].sort().values.tolist() == [1, 2]
    assert ids[0, 2:].eq(-1).all()
    assert ids[1].sort().values.tolist() == list(range(4, 261))
    power.sum().backward()
    assert torch.equal(values.grad, active.float())


def test_inactive_stream_keeps_its_responses_when_another_batch_resizes():
    from Memory import ShortTermMemory, STMChunks as C

    stm = ShortTermMemory(batch=2, capacity=2, concept_dim=4)
    assert stm.state[C.PERCEPTS].numel() == stm.state[C.PERCEPT_ACTIVITY].numel() == 0
    tree = C.response_layout(stm.state, 3)
    tree, _ = C.hold(tree, torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.ones(2, 3),
                     torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.long))
    stm.set_state(tree)
    stm.set_state(C.response_layout(tuple(t[:1] for t in tree), 1))
    stm.ensure_batch(2)
    assert stm.state[C.PERCEPTS][:, 0].tolist() == [[1, -1, -1], [4, 5, 6]]
    assert stm.state[C.PERCEPT_ACTIVITY][:, 0].tolist() == [[1, 0, 0], [1, 1, 1]]


def test_narrower_opening_only_replaces_present_lane_responses():
    from Memory import STMChunks as C
    before = C.empty(2, 2, 4, percepts=3)
    before, _ = C.hold(before, torch.tensor([[2, 4, 6], [1, 3, 5]]), torch.ones(2, 3),
                       torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.long))
    present = torch.tensor([True, False])
    after = C.response_layout(C.forget_percepts(before, present), 1)
    after, _ = C.hold(after, torch.tensor([[8], [9]]), torch.ones(2, 1), present, torch.zeros(2, dtype=torch.long))
    merged = C.restore_responses(before, after, present)
    assert merged[C.PERCEPTS][:, 0].tolist() == [[8, -1, -1], [1, 3, 5]]
    assert merged[C.PERCEPT_ACTIVITY][:, 0].tolist() == [[1, 0, 0], [1, 1, 1]]


def test_output_can_mix_a_wide_stroke_with_a_narrow_held_leaf():
    from SentenceAttends import Attends
    power = torch.rand(2, 1, 3)
    where = torch.rand(2, 1, 24)
    painted = (torch.tensor([[[3, 2, 1]], [[-1, -1, -1]]]), power, where, torch.tensor([1, 0]))
    held = (torch.tensor([[[4]], [[5]]]), torch.ones(2, 1, 1), -where)
    reader = SimpleNamespace(_painted=painted, _held=held, _motor_output=False)
    ids, strength, place = Attends.output_readings(reader)
    assert ids.tolist() == [[[3, 2, 1]], [[5, -1, -1]]]
    assert torch.equal(strength[0], power[0]) and strength[1].tolist() == [[1., 0., 0.]]
    assert torch.equal(place[0], where[0]) and torch.equal(place[1], -where[1])
    reader._motor_output = True
    assert Attends.output_readings(reader)[0] is painted[0]


@pytest.mark.parametrize('capacity', [2, 8])
def test_admission_token_pairs_survive_late_indexing_and_turnover(capacity):
    from StreamBrick import build_stream_window
    raw = opening()
    plan = SimpleNamespace(starts=torch.tensor([[0, 1]]), ends=torch.tensor([[1, 2]]),
                           count=torch.tensor([2]), max_words=1)
    scope = raw.token[:, None] == torch.arange(2)[None, :, None]
    window = build_stream_window(raw, torch.ones(1, 2, dtype=torch.bool), scope, plan)
    bank = index_input(raw, capacity)
    expected = torch.rand(2, 1, 2)
    for turn in (0, 1):
        arguments = bank, torch.tensor([turn]), bank.activity
        new = slice_stream_bank(window, *arguments, expected=expected)
        old = slice_stream_bank(window._replace(token_pairs=None), *arguments, expected=expected)
        for attr in ('table', 'token', 'source_token', 'time', 'span'):
            assert torch.equal(getattr(new[0], attr), getattr(old[0], attr))
        assert torch.equal(new[0].source_token, raw.token.gather(1, new[4]))
