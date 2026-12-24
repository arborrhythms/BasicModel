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
