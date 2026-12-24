"""Check the functional tick boundary, including the read made by a concurrent act."""
import torch
from Memory import STMChunks as C
import SentencePipeline as pipe


def forest():
    tree = list(C.empty(2, 4, 4))
    tree[C.DEPTH].fill_(1)
    tree[C.VINE][:, 0] = 4
    tree[C.CHILDREN][:, 2] = torch.tensor([0, 1])
    tree[C.CHILDREN][:, 3] = torch.tensor([1, 0])
    tree[C.CHILDREN][:, 4] = torch.tensor([2, 3])
    tree[C.BUFFER][:, :2].uniform_()
    tree[C.TRUTH][:, :2].uniform_()
    tree[C.ROWS][:, :5] = torch.arange(5)
    return tuple(tree)


def test_shared_children_lag_once_and_ragged_reset():
    tree = forest()
    codes = torch.rand(8, 4)
    live = torch.tensor([True, True])
    p = pipe.start(tree)
    step = torch.compile(pipe.descend, fullgraph=True, backend='eager')
    def tick(p, active):
        wave = step(p, tree, codes, active)
        return pipe.commit(p, wave, tree, tree, active), wave
    p, opening = tick(p, live)
    assert opening.previous.tolist() == [-1, -1]
    assert not p.cache.ready.any()
    p, children = tick(p, live)
    assert children.operation.tolist() == [1, 1] and children.previous.tolist() == [0, 0]
    assert children.completed[0].nonzero().flatten().tolist() == [0, 1, 2, 3]
    before = p.cache.idea.clone()
    p, parent = tick(p, live)
    assert parent.completed[0].nonzero().flatten().tolist() == [4]
    assert torch.equal(before[:, :4], p.cache.idea[:, :4])
    assert not tick(p, live)[1].completed.any()
    p = p.reset(torch.tensor([True, False]))
    assert p.cache.generation.tolist() == [1, 0]
    assert not p.cache.ready[0].any() and p.cache.ready[1, 4]
    p, wave = tick(p, torch.tensor([True, False]))
    assert wave.previous.tolist() == [-1, -1] and wave.operation.tolist() == [3, -1]
    assert not wave.completed.any()


def test_edit_invalidates_only_its_dependents():
    tree = forest()
    codes = torch.rand(8, 4)
    live = torch.tensor([True, True])
    p = pipe.start(tree)
    for _ in range(3):
        p = pipe.commit(p, pipe.descend(p, tree, codes, live), tree, tree, live)
    edited = list(tree)
    edited[C.CHILDREN] = tree[C.CHILDREN].clone()
    edited[C.CHILDREN][0, 2] = torch.tensor([1, 0])
    p = pipe.commit(p, pipe.descend(p, tree, codes, live), tree, tuple(edited), live)
    assert p.cache.ready[0, :5].tolist() == [True, True, False, True, False]
    assert p.cache.ready[1, :5].all()


def test_live_one_wave_per_choice_on_same_draws(tmp_path, monkeypatch):
    from Assessment import begin_echo_lesson
    from test_item18_expect import lesson
    from test_item17_places import nominate
    from Attention import ComposeRounds
    import GraphPump

    def run(enabled, patch):
        folder = tmp_path / str(enabled)
        folder.mkdir()
        patch.setenv('BASICMODEL_INCREMENTAL_AC', str(enabled))
        model = lesson(folder, patch, 'look enqueue act done', dict(fourCortices=True))
        events, traces, outputs = [], [], []
        try:
            begin_echo_lesson(model, include_act=True)
            model.eval()
            nominate(model, ('a',))
            def watch(owner, name, label):
                original = getattr(owner, name)
                def capture(*args, **kwargs):
                    value = original(*args, **kwargs)
                    events.append(label)
                    if label == 'D':
                        traces.append(value)
                    if label == 'S':
                        outputs.extend(value[3:6])
                    if label == 'M':
                        tree = args[2]
                        outputs.extend((tree[C.VINE], tree[C.DEPTH], tree[C.CHILDREN], value[1]))
                        if enabled:
                            assert len(tree) > C.READY
                    return value
                patch.setattr(owner, name, capture)
            watch(GraphPump, 'cognize', 'A')
            watch(pipe, 'descend', 'D')
            watch(model.attention.network.cortex, 'ascend', 'F')
            watch(ComposeRounds, 'choose', 'S')
            watch(GraphPump, 'act', 'M')
            watch(pipe, 'commit', 'C')
            with torch.no_grad():
                model.understand(model.inputSpace.prepInput(['a']))
            assert events.count('S') > 1
            assert ''.join(events) == ('ADFSMC' if enabled else 'ASM') * events.count('S')
            for i, wave in enumerate(traces):
                assert wave.tick.item() == i
                assert wave.operation.item() == i
                assert wave.previous.item() == i - 1
            return outputs
        finally:
            model.End()

    # Restore the fresh draw, including initialization. Never set a constant seed.
    with torch.random.fork_rng(devices=[]), monkeypatch.context() as patch:
        reference = run(0, patch)
    with torch.random.fork_rng(devices=[]), monkeypatch.context() as patch:
        actual = run(1, patch)
    for left, right in zip(reference, actual, strict=True):
        assert torch.equal(left, right)


def test_paired_reduction_intake_and_atomic_full_refusal():
    from GraphTree import Attachment
    from WffRound import reserve
    z = torch.zeros(2, dtype=torch.long)
    live = z == 0
    tree = C.empty(2, 2, 4, nodes=4)
    for _ in range(2):
        tree, _ = C.deposit(tree, torch.rand(2, 4), live, truth=torch.rand(2, 2))
    # Lane 1 already owns three of its four physical slots.
    tree[C.CHILDREN][1, 1, 0] = 2
    rule, push, failed = reserve(tree, z, live, ~live)
    assert failed.tolist() == [False, True]
    assert push.tolist() == [True, False]
    choice = Attachment(z+1, z, z, z+2, ~failed, ~failed, z, z+1, z, z-1, z+1,
                        torch.rand(2, 4), None)
    after, slot = C.deposit(C.apply_choice(tree, choice), torch.rand(2, 4), push)
    assert C.vine(tree).tolist() == [[0, 1], [0, 1]]
    assert C.vine(after)[1].tolist() == [0, 1] and rule[1] == -1
    parent, word = C.vine(after)[0]
    assert word == slot[0] and parent != word
    assert after[C.CHILDREN][0, parent].tolist() == [0, 1]
    assert torch.equal(after[C.BUFFER][:, :2], tree[C.BUFFER][:, :2])


def test_prepared_children_preserve_close_and_local_witness():
    from WffFrontier import Composer, Address
    from WffCompiler import Request, evaluate, start
    from WffRound import Syntax
    tree = forest()
    z = torch.zeros(2, dtype=torch.long)
    live = z == 0
    syntax = Syntax(tree, z, torch.zeros_like(tree[C.ROWS]), live)
    request = Request(syntax, Address(z-1, z), live, z-1)
    codes = torch.rand(8, 4)
    layer = Composer(4)
    state = start(tree, 1, pin_tree=False)
    p = pipe.start(tree)
    for _ in range(2):
        p = pipe.commit(p, pipe.descend(p, tree, codes, live, layer.weight), tree, tree, live)
    a = evaluate(request, state, codes, 2, composer=layer)
    b = evaluate(request, state, codes, 2, composer=layer, prepared=p.cache)
    assert a.publish.all() and b.publish.all()
    assert torch.equal(a.idea, b.idea)
    assert torch.equal(a.state.cache.ready, b.state.cache.ready)
    assert torch.equal(a.state.cache.idea, b.state.cache.idea)
    for x, y in zip(a.witness, b.witness, strict=True):
        assert torch.equal(x, y)
    again = evaluate(request, b.state, codes, 2, composer=layer, prepared=p.cache)
    assert not again.witness[-1].any()


def test_single_issue_keeps_unfinished_shared_parents():
    tree = forest()
    codes = torch.rand(8, 4)
    live = torch.tensor([True, True])
    wide = narrow = pipe.start(tree)
    for _ in range(6):
        wave = pipe.descend(narrow, tree, codes, live, single=True)
        assert (wave.completed.sum(-1) <= 1).all()
        narrow = pipe.commit(narrow, wave, tree, tree, live)
        wide = pipe.commit(wide, pipe.descend(wide, tree, codes, live), tree, tree, live)
    assert torch.equal(wide.cache.ready, narrow.cache.ready)
    assert torch.equal(wide.cache.idea, narrow.cache.idea)
