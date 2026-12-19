"""Only an accepted leaf owns a slot. Its witness originates in the ascent."""
from dataclasses import replace
from types import SimpleNamespace as NS

import torch

from architecture import WHERE_WIRES, WHEN_WIRES
from GraphPump import Leaf, Peak, enqueue
from LookNetwork import SharedEncoding
from Memory import STMChunks as C


def test_proposal_visible_without_owning_a_root_or_reading_descendants():
    graph = C.empty(1, 2, 4)
    graph[C.ROOTS][0, 0] = 2
    graph[C.DEPTH][0] = 1
    graph[C.BUFFER][0, 2] = torch.arange(4)
    graph[C.CHILDREN][0, 2] = torch.tensor([0, 1])
    graph[C.OPERATOR][0, 2] = 5
    net = SharedEncoding(16, stack=(2, 4), concept_dim=4)
    peak = Peak(torch.tensor([3]), torch.tensor([14]), torch.tensor([0]), torch.tensor([[.8, .6]]))
    leaf = Leaf(peak, torch.ones(1, 4), torch.zeros(1, WHERE_WIRES), torch.zeros(1, WHEN_WIRES),
                torch.tensor([[4]]), torch.ones(1, 1), None)
    def view():
        return net.root_view(graph, peak.evidence, leaf)
    initial = view()
    assert initial.shape == (1, net.stm_width)
    assert torch.equal(initial[0, :4], graph[C.BUFFER][0, 2])
    assert torch.equal(initial[0, 2*net.node_width:2*net.node_width+4], leaf.codes[0])
    graph[C.BUFFER][0, 1].fill_(2.)
    assert torch.equal(view(), initial)
    graph[C.CHILDREN][0, 2, 0] = -1
    assert not torch.equal(view(), initial)
    graph[C.CHILDREN][0, 2, 0] = 0
    graph[C.OPERATOR][0, 2] = 6
    assert not torch.equal(view(), initial)
    assert graph[C.DEPTH].item() == 1
    assert graph[C.ROOTS].tolist() == [[2, -1]]


def test_declined_and_unavailable_proposals_leave_tree_and_cursor_unchanged():
    from BasicPercepts import consume
    from GraphPump import deposit
    tree = C.empty(3, 2, 4, percepts=1)
    peak = Peak(torch.tensor([2, 2, -1]), torch.tensor([7, 7, -1]), torch.tensor([0, 0, -1]),
                torch.tensor([[.2, .5], [.2, .5], [0., 0.]]), span=torch.tensor([[1, 2]]*3))
    leaf = Leaf(peak, torch.ones(3, 4), torch.zeros(3, WHERE_WIRES), torch.zeros(3, WHEN_WIRES),
                torch.tensor([[2]]*3), torch.ones(3, 1), None)
    def commit(candidate, mask, state):
        assert candidate is leaf
        g, slot = deposit(state, candidate.peak, mask, candidate.codes, candidate.where, candidate.when,
                          None, candidate.percepts, candidate.activity, candidate.stamp)
        return g, slot >= 0
    result, written = enqueue(None, leaf, peak, torch.tensor([False, True, True]), tree, commit)
    bank = NS(span=peak.span[:, None], token=torch.zeros(3, 1, dtype=torch.long))
    own, covered = consume(bank, torch.ones(3, 1), peak.place, written)
    assert written.tolist() == covered.tolist() == [False, True, False]
    assert own[:, 0].tolist() == [1., 0., 1.]
    for old, new in zip(tree, result, strict=True):
        assert torch.equal(old[~written], new[~written])
    assert torch.equal(result[C.REGION][1, 0], peak.span[1])
    assert torch.equal(result[C.TRUTH][1, 0], peak.evidence[1])


def test_cached_cortex_matches_fresh_read_under_stamp_and_coverage(monkeypatch):
    import BasicPercepts as bp
    from Salience import rows_read
    spans = torch.tensor([[[0, 1], [1, 2], [0, 2], [0, 0]]])
    bank = bp.PerceptBank((0, 1), torch.rand(2, 4), spans, torch.tensor([[0, 0, 0, -1]]),
        torch.zeros(1, 4), torch.rand(1, 4, 4+2*(WHERE_WIRES+WHEN_WIRES)), torch.ones(1, 4),
        spans[:, 2:3], torch.zeros(1, 1, 2), width=4)
    object.__setattr__(bank, 'read_basis', tuple(torch.rand(2, 1, 4) for _ in range(4)))
    basic = NS(full=False, conjunctions={}, state_entries=torch.ones(2, 4),
               _state_entries=lambda rows, table: table.new_ones(2, 2, 2)*.5,
               _content_codes=lambda bank: bank.codes)
    cached = bp.BasicPercepts.sensory_cache(basic, bank)
    assert cached.cortex is not None and bank.cortex is None
    assert replace(cached, table=bank.table.clone()).cortex is None
    assert torch.equal(rows_read(basic, cached), rows_read(basic, bank))
    for stamp, own in ((torch.rand(1, 4, 2), bank.activity), (torch.ones(1, 4, 2), bank.activity*.25)):
        def read(source):
            stamped = bp.stamp_bank_state(source, stamp, basic=basic, for_read=True)
            return bp.BasicPercepts.read_bank(basic, stamped, own, located=True)
        expected = read(bank)
        def forbidden(*args):
            raise AssertionError('regathered the whole sensory table')
        with monkeypatch.context() as context:
            context.setattr(bp, 'attended', forbidden)
            actual = read(cached)
        assert torch.equal(actual.events, expected.events)
        assert torch.equal(actual.reading, expected.reading)
        assert torch.equal(actual.when, expected.when)


def test_pump_reads_both_graph_poles_and_priming_at_the_same_address():
    from ConceptGeometry import Geometry
    net = SharedEncoding(16, concept_dim=4)
    net._geometry = Geometry(torch.tensor([3, 8, 2, 3]), torch.tensor([True, True, True, False]),
                             torch.empty(0, dtype=torch.long))
    symbols = torch.rand(2, 16, 2)
    primed = torch.rand_like(symbols)
    fields = net.pump_fields(symbols, primed).reshape(2, 4, 5)
    for seat, address in enumerate([3, 8, 2]):
        assert torch.equal(fields[:, seat, :2], symbols[:, address])
        assert torch.equal(fields[:, seat, 2:4], primed[:, address])
        assert fields[:, seat, 4].eq((address + 1)/16).all()
    assert fields[:, 3].eq(0).all()


def test_distance_cannot_displace_a_stronger_illuminated_concept():
    from Spaces import ConceptualSpace
    cs = NS(strongest_concept=ConceptualSpace.strongest_concept, nVectors=8)
    evidence = torch.tensor([[[[.7, .1], [.5, .5]]]])
    field = NS(evidence=evidence, concept_ids=torch.tensor([4]),
               where=torch.tensor([[[0, 1], [100, 101]]]), wires=torch.rand(1, 2, WHERE_WIRES))
    sensory = NS(events=evidence, values=evidence, reading=torch.tensor([[0, 1]]))
    winner = ConceptualSpace.select_concept(cs, field, torch.tensor([3]), sensory,
        torch.ones(1, 2, dtype=torch.bool), located=True, previous=torch.tensor([[0, 0]]))
    assert winner.place.item() == 1
    assert torch.equal(winner.evidence, evidence[0, :, 1])


def test_temporal_illumination_preserves_alternatives_and_waits_for_commit():
    from Articulation import Temporal
    from BasicPercepts import consume
    span = torch.tensor([[[0, 1], [0, 3], [1, 2], [2, 3], [0, 0]]]).expand(2, -1, -1)
    activity = torch.tensor([[1., .6, .7, .9, 0.]]).expand(2, -1)
    temporal = Temporal(torch.zeros(2, 2, 1, dtype=torch.long),
                        torch.tensor([[1., 0.], [0., 1.]]), torch.ones(2, 2, dtype=torch.bool))
    bank = NS(span=span, token=torch.zeros(2, 5, dtype=torch.long))
    opening = temporal.illuminate(span, activity)
    assert torch.equal(opening[0], torch.tensor([1., .6, 0., 0., 0.]))
    assert torch.equal(opening[1], activity[1])
    for accept in (False, True):
        own, _ = consume(bank, activity, torch.tensor([0, 0]), torch.tensor([accept, False]))
        after = temporal.illuminate(span, own)
        if accept:
            assert torch.equal(after[0], torch.tensor([0., 0., .7, 0., 0.]))
        else:
            assert torch.equal(after, opening)


def test_proprioceptive_span_is_the_next_reading_origin_with_or_without_blink():
    from Articulation import Temporal
    from Proprioception import attended_where, record, seated
    positions = torch.rand(2, WHERE_WIRES)
    false = torch.zeros(2, dtype=torch.bool)
    public = record(false[:, None].expand(-1, 9), false, words_left=~false,
                    unit_pending=false, motor_room=~false, now=torch.zeros(WHEN_WIRES),
                    where=positions, stroke=1 - positions)
    for blink in (None, 4):
        packed = public if blink is None else torch.cat(
            (public[:, :blink], public[:, blink+1:], public[:, blink:blink+1]), 1)
        seats = seated(packed, torch.ones(2, 8))[..., 0]
        assert torch.equal(attended_where(seats, 9, blink), positions)
        assert not attended_where(torch.zeros_like(seats), 9, blink).any()
    temporal = Temporal(torch.zeros(2, 2, 1, dtype=torch.long),
                        torch.tensor([[1., 0.], [1., 0.]]), torch.ones(2, 2, dtype=torch.bool))
    spans = torch.tensor([[[0, 1], [2, 3], [2, 4]]]).expand(2, -1, -1)
    last = torch.tensor([[1, 2], [2, 4]])
    lit = temporal.illuminate(spans, torch.ones(2, 3), last)
    assert lit.tolist() == [[0., 1., 1.], [1., 0., 0.]]
