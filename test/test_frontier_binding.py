"""Exercise actual native routing, simultaneous intake and cached speech."""
from types import SimpleNamespace

import torch
from Memory import STMChunks as C
from WffFrontier import Cache, Bindings, understand
from test_parallel_wff import addr, formula


def test_assignment_frontier_matches_reference():
    f = formula([(-1,-1),(-1,-1),(0,1),(2,-1)], negate=(3,))
    for size in (1, 2, 8, 16):
        for q in range(3):
            env = Bindings(torch.tensor([[7]]), torch.tensor([[2]]), torch.tensor([[7,7,-1,-1]]),
                           torch.rand(1,1,size,3,2), torch.rand(1,1,size)+.01, torch.tensor([[q]]))
            args = (f, addr(3), Cache.empty(f), env, size)
            expected = understand(*args)
            result = understand(*args, native=True)
            assert result.complete.all()
            torch.testing.assert_close(result.idea, expected.idea)
            assert torch.equal(result.cache.ready, expected.cache.ready)


def test_temporal_write_does_not_decide_read():
    from Articulation import Temporal
    chooser = SimpleNamespace(_look_menu_columns=torch.tensor([0,1]),
                              _push_menu_column=torch.tensor([2]), _tree_menu_columns=torch.tensor([3]))
    p = Temporal(torch.zeros(2,2,1), torch.ones(2,2), torch.ones(2,2,dtype=torch.bool))
    scores = p.menu(chooser, torch.zeros(2,4), (None,None,None,torch.tensor([0,1])), None, None,
                    pushes=torch.tensor([1,1]), available=torch.ones(2,dtype=torch.bool), independent=True)
    assert scores[0,2] == scores[1,2]
    assert scores[0,3] > scores[1,3]


def test_cached_root_exposes_a_code_without_selecting_a_spoken_word():
    from MotorCortex import motor_root
    tree = list(C.empty(1, 4, 2, nodes=4, percepts=1))
    n = tree[C.BUFFER].size(1)
    tree = tree[:C.TYPES] + [None, torch.eye(n,dtype=torch.bool)[None],
                            torch.zeros(1,n,2,2), torch.zeros(1,n,dtype=torch.bool)]
    tree[C.READY][0,2] = True
    tree[C.IDEA][0,2,0,1] = 1.
    tree[C.REACH][0,2,:2] = True
    tree[C.BUFFER][0,:4,0] = torch.tensor([.2,.4,0.,1.])
    tree[C.TRUTH].fill_(1.)
    tree[C.PERCEPTS].fill_(1)
    tree[C.PERCEPT_ACTIVITY].fill_(1.)
    before = tree[C.BUFFER].clone()
    code = motor_root(tree, torch.tensor([2]))
    assert code.tolist() == [[1., 0.]]
    tree[C.PERCEPTS].fill_(-1)
    assert torch.equal(motor_root(tree, torch.tensor([2])), code)
    assert torch.equal(tree[C.BUFFER], before)


def test_trim_only_after_last_reachable_turn():
    from StreamBrick import last_possible_finish
    lanes = [[6, 4, 6], [3, 3]]
    # Final duration six misses an admission window shorter than two
    # predecessor ticks. No last update could reach the tenth tick.
    assert last_possible_finish(lanes, 10, 2) == 6
    assert last_possible_finish(lanes, 10, 8) == 10


def test_publication_rate_distinguishes_partial_speech_and_engine_failure():
    from Assessment import reading_window
    row = dict(words=10, seconds=1., process_cpu_s=.5, scheduled=7,
               lane_rounds=[5,7], wff_published=1, wff_attempts=1, completed=4)
    report = reading_window([row])
    assert report['publication_per_attempt'] == 1.
    assert report['publication_per_sentence'] == .25
    assert reading_window([dict(row, wff_published=0, wff_attempts=0)])['publication_per_attempt'] is None
