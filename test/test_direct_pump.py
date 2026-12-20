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


def test_the_graph_holds_the_place_last_attended():
    """The place last attended is the ``.where`` of the tree's newest root."""
    from GraphPump import last_place
    from Memory import STMChunks, ShortTermMemory
    tree = ShortTermMemory(batch=2, capacity=4, concept_dim=3).state
    assert not last_place(tree).any()
    live = torch.tensor([True, False])
    for _ in range(2):
        where = torch.rand(2, WHERE_WIRES)
        tree, _ = STMChunks.deposit(tree, torch.randn(2, 3), live, order=torch.zeros(2, dtype=torch.long),
                                    where=where)
        held = last_place(tree)
        torch.testing.assert_close(held[0], where[0].to(held))
        assert not held[1].any()


def test_attention_turns_to_the_shown_place_and_starts_with_every_place_equal():
    """The turn weighs the candidate places and adds no evidence. Untaught it
    leaves them equal; a shown reading costs it the surprise of that place."""
    from GraphPump import turn
    from Memory import ShortTermMemory
    spans = torch.tensor([[[0, 1], [0, 3], [4, 7]]]).expand(2, -1, -1)
    band = torch.rand(2, 3, WHERE_WIRES)
    registry = NS(span_band=lambda given: band)
    tree = ShortTermMemory(batch=2, capacity=4, concept_dim=3).state
    candidates = torch.tensor([[True, True, True], [True, False, True]])
    shown = torch.tensor([[False, True, False], [False, True, False]])
    silent = NS(turn=lambda last, places: places.new_zeros(places.shape[:2]))
    gain, cost = turn(silent, registry, tree, spans, candidates, shown)
    assert gain.eq(1).all()
    # The second row's shown place is no candidate: it has no lesson.
    torch.testing.assert_close(cost, torch.tensor([3.]).log().expand(2) * torch.tensor([1., 0.]))
    taught = NS(turn=lambda last, places: torch.tensor([[0., 2., 1.], [3., 9., 0.]]))
    gain, cost = turn(taught, registry, tree, spans, candidates, None)
    assert cost is None
    torch.testing.assert_close(gain, torch.tensor([[-2., 0., -1.], [0., 1., -3.]]).exp()
                               .where(candidates, torch.ones(())))


def test_the_turn_weighs_equal_concepts_and_cannot_light_an_absent_one():
    from Spaces import ConceptualSpace
    evidence = torch.tensor([[[[.5, 0.], [.5, 0.], [0., 0.]]]])
    live = torch.ones(1, 3, dtype=torch.bool)
    args = (evidence, torch.tensor([0]), torch.tensor([4]), live, 8)
    assert ConceptualSpace.strongest_concept(*args).place.item() == 0
    gain = torch.tensor([[.2, 1., 1.]])
    assert ConceptualSpace.strongest_concept(*args, gain=gain).place.item() == 1
    gain = torch.tensor([[0., 0., 1.]])
    assert ConceptualSpace.strongest_concept(*args, gain=gain).place.item() == -1

