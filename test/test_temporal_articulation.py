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
    from MotorCortex import open_canvas
    points = torch.rand(8, 4)
    canvas = open_canvas(2, 2, 4, points)
    stroke = MotorJunctions(points[ids[:, 0]], power[:, :1], torch.zeros_like(canvas[2][:, 0]),
                            torch.tensor([1., 0.]))
    result, _ = output(canvas, stroke, 8)
    assert result[3].tolist() == [1, 0]
    torch.testing.assert_close(result[0][0, 0], points[7])
    assert not result[1][1].any()


def test_temporal_motor_uses_one_accepted_leaf_or_the_delayed_percept():
    from Memory import STMChunks as C

    tree = C.empty(3, 1, 4, percepts=2)
    accepted = torch.tensor([True, True, False])
    tree, at = C.deposit(tree, torch.ones(3, 4), accepted)
    tree, _ = C.hold(tree, torch.tensor([[4, 2], [5, 3], [6, 7]]),
                     torch.ones(3, 2), accepted, at)
    path = Temporal(torch.tensor([[[10], [11]], [[12], [13]], [[14], [15]]]),
                    torch.tensor([[3., 1.], [1., 3.], [3., 1.]]),
                    torch.tensor([[True, True], [True, True], [True, False]]))
    spoken = path.from_tree(tree)
    assert spoken.live.tolist() == [[True, False], [False, True], [False, False]]
    # The current command carries the whole STM point. Only the delayed
    # command uses the prior source from the temporal menu.
    assert spoken.percepts[1, 1, 0] == 13
    assert torch.equal(spoken.live, path.from_tree(C.forget_percepts(tree, accepted)).live)


def test_an_answer_is_written_after_its_own_strokes_whatever_the_input_places():
    path = Temporal(torch.zeros(2, 2, 1, dtype=torch.long), torch.zeros(2, 2), torch.ones(2, 2, dtype=torch.bool),
                    widths=torch.tensor([5, 1, 4]))
    from MotorCortex import open_canvas
    points = torch.eye(3)
    path = path.bind(points)
    from RawMotor import BYTE_SCALE, WIDTH, unpack
    canvas = open_canvas(2, 3, WIDTH, points)
    assert path.end(canvas).tolist() == [0, 0]
    raw = unpack(canvas[0]).text_raw
    raw[0, 0, :5] = torch.tensor(list(b'Felix'), dtype=raw.dtype) / BYTE_SCALE
    raw[0, 1, 0] = ord('!') / BYTE_SCALE
    canvas[3][0] = 2
    assert path.end(canvas).tolist() == [6, 0]


def test_a_word_is_declined_only_where_the_sentence_holds_one_to_say():
    """Rows: ``say`` unsaid beside ``Felix`` wanted, then ``say`` alone."""
    from Articulation import Articulation
    from Memory import STMChunks as C
    live = torch.tensor([[True, True], [True, False]])
    words = Articulation(torch.tensor([[8, 9], [8, 9]]), torch.tensor([[[2, -1], [4, -1]]] * 2),
                         torch.tensor([[-8., 4.], [-8., 4.]]), live, torch.zeros_like(live))
    path = Temporal(torch.zeros(2, 2, 1, dtype=torch.long), torch.zeros(2, 2), torch.ones(2, 2, dtype=torch.bool),
                    words, wanted=torch.tensor([True, False]))
    points = torch.rand(8, 4)
    path = path.bind(points)
    declined = path.declined()
    assert declined.tolist() == [[True, False], [False, False]]

    def top(percepts):
        every = torch.ones(2, dtype=torch.bool)
        tree, at = C.deposit(C.empty(2, 1, 4, percepts=2), points[next(p for p in percepts if p != 7)].expand(2, -1), every)
        return C.hold(tree, torch.tensor([percepts] * 2), torch.ones(2, 2), every, at)[0]
    assert path.holds_declined(top([7, 2]), declined).tolist() == [True, False]
    # Continuous motor commands bypass the discrete menu. A refused
    # present word must not reactivate a delayed word in its place.
    driving = path._replace(scores=torch.tensor([[2., 1.], [2., 1.]]))
    assert driving.from_tree(top([2, 7])).live.tolist() == [[False, False], [True, False]]
    assert driving.from_tree(top([4, 7])).live.tolist() == [[True, False], [True, False]]
    assert path.holds_declined(top([7, 4]), declined).tolist() == [False, False]
    assert path.holds_declined(C.empty(2, 1, 4, percepts=2), declined).tolist() == [False, False]


def test_source_arbitration_retains_equal_delayed_evidence_before_saturation():
    sources = Temporal(torch.tensor([[[1], [2]]]).expand(3, -1, -1),
                       torch.tensor([[12., 12.], [13., 12.], [12., 12.]]),
                       torch.tensor([[True, True], [True, True], [True, False]]))
    assert sources.current_drive().tolist() == [False, True, True]


def test_lone_motor_target_follows_written_percept_even_at_zero_activity(monkeypatch):
    from types import SimpleNamespace as NS
    from LocalLearning import LocalTrainingStep
    from MotorCortex import MotorResponse
    import FieldReverse

    # The opening and the later STM read use different rows of the same form.
    monkeypatch.setattr(FieldReverse, 'codebook', lambda basic: ([3, 7], torch.tensor([[65], [65]])))
    motor = NS(response=MotorResponse(12), temporal_selection=torch.zeros(8, 2))
    answer = NS(available=True, what='')
    model = NS(inputSpace=NS(data=NS(what=lambda q: answer)), _sentence_answer_questions=[object()],
               _concept_owner=lambda: NS(basic_percepts=NS(capacity=12)),
               outputSpace=NS(motor_network=motor), no_backprop=True, training=True)
    view = Temporal(torch.tensor([[[3], [-1]]]), torch.ones(1, 2),
                    torch.tensor([[True, False]]), context=torch.tensor([1]))
    canvas = (torch.tensor([[[7, -1]]]), torch.zeros(1, 1, 2), torch.zeros(1, 1, 4), torch.ones(1))
    for text, sign in [('', -1), ('A', 1), ('B', 0)]:
        answer.what = text
        session = model._inverse_session = LocalTrainingStep(.003)
        view.loss(model, painted=canvas)
        assert not session.changes[motor.temporal_selection]['A'].any()
        update = session.changes[motor.response.readout]['A']
        assert not update[3].any()
        assert update[7].sign().eq(sign).all()
