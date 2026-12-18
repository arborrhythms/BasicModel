"""Credit belongs to a temporal projection, never to a test vocabulary."""
import torch

from Articulation import Temporal


def test_projection_learns_source_and_transfers_without_a_target_at_read_time():
    weights = torch.nn.Parameter(torch.zeros(8, 2))
    current = torch.eye(4)[:2]
    previous = torch.eye(4)[2:]
    rows = torch.arange(4)
    live = torch.ones(2, 2, dtype=torch.bool)
    def read():
        return Temporal.project(weights, current, previous, rows, live)
    before = read()
    broad = torch.rand(4, 2)
    torch.testing.assert_close(before.activity(broad), broad, rtol=0, atol=0)
    before.credit(torch.tensor([[False, True], [False, False]]),
                  torch.tensor([False, False]))[0].backward()
    with torch.no_grad():
        weights.sub_(weights.grad * 1e-5)
    after = read()
    assert not after.with_reading(~live).activity(torch.zeros_like(broad)).any()
    active = after.with_reading(live).activity(torch.zeros_like(broad))
    assert active[2, 0] > 0 and active[3, 1] > 0
    assert not active[:2].any()


def test_explicit_silence_supplies_credit_but_an_unknown_target_does_not():
    weights = torch.nn.Parameter(torch.zeros(8, 2))
    current = torch.eye(2)
    path = Temporal.project(weights, current, torch.zeros_like(current),
                            torch.arange(2), torch.ones(2, 1, dtype=torch.bool))
    loss = path.credit(torch.zeros(2, 2, dtype=torch.bool), torch.tensor([False, True]))
    assert loss[0] == 0 and loss[1] > 0
    loss.sum().backward()
    assert weights.grad[:, 0].sum() > 0 and not weights.grad[:, 1].any()


def test_motor_and_lexical_candidates_share_addresses_without_cross_lane_writes():
    from Articulation import Articulation
    from GraphPump import bottom_rows, output
    from MotorCortex import empty_canvas
    from Proprioception import MotorJunctions
    from SentenceAttends import strongest

    live = torch.ones(2, 1, dtype=torch.bool)
    lexical = Articulation(torch.tensor([[8], [9]]), torch.tensor([[[3, -1]], [[7, -1]]]),
                           torch.zeros(2, 1), live, ~live)
    route = Temporal(torch.tensor([[[3], [7]], [[7], [3]]]),
                     torch.tensor([[-3., 3.], [-3., 3.]]), live.expand(-1, 2), lexical)
    rows, valid, active = bottom_rows(torch.tensor([3]), route, 8)
    assert rows[valid].tolist() == [3, 7]
    ids, power = strongest(rows, active.activity(torch.zeros(len(rows), 2)))
    assert ids[:, 0].tolist() == [7, 3]
    canvas = empty_canvas(2, 2, ids.size(1), device=rows.device, dtype=torch.float32)
    stroke = MotorJunctions(ids, power, torch.zeros_like(canvas[2][:, 0]), torch.tensor([1., 0.]))
    result, _ = output(canvas, stroke, 8)
    assert result[3].tolist() == [1, 0]
    assert result[0][0, 0, 0] == 7
    assert not result[1][1].any()


def test_temporal_motor_uses_one_accepted_leaf_and_preserves_delayed_address():
    from Memory import STMChunks as C

    from OrderZero import EventSigma
    from architecture import WHERE_WIRES, WHEN_WIRES, STATE_WIRES
    sigma = EventSigma(3, 3 + WHERE_WIRES + WHEN_WIRES + STATE_WIRES)
    projection = sigma.operator()
    tree = C.empty(3, 1, sigma.width, percepts=2)
    origin = torch.ones_like(tree[C.WHERE][:, 0])
    where = torch.zeros_like(origin)
    accepted = torch.tensor([True, True, False])
    event = sigma.encode(sigma.mux(torch.eye(3), origin, torch.zeros(3, WHEN_WIRES)), projection)
    tree, at = C.deposit(tree, event, accepted)
    assert (tree[C.PERCEPTS] == -1).all() and not tree[C.WHERE].any()
    path = Temporal(torch.tensor([[[10], [11]], [[12], [13]], [[14], [15]]]),
                    torch.tensor([[3., 1.], [1., 3.], [3., 1.]]),
                    torch.tensor([[True, True], [True, True], [True, False]]))
    path = path._replace(vocabulary=(torch.tensor([4, 5, 6]), torch.eye(3)))
    spoken, place = path.from_tree(tree, where, sigma, projection)
    assert spoken.live.tolist() == [[True, False], [False, True], [False, False]]
    assert spoken.percepts[spoken.live].flatten().tolist() == [4, 13]
    assert torch.equal(place[0], origin[0])
    assert torch.equal(place[1:], where[1:])


def test_source_arbitration_retains_equal_delayed_evidence_before_saturation():
    sources = Temporal(torch.tensor([[[1], [2]]]).expand(3, -1, -1),
                       torch.tensor([[12., 12.], [13., 12.], [12., 12.]]),
                       torch.tensor([[True, True], [True, True], [True, False]]))
    assert sources.current_drive().tolist() == [False, True, True]
