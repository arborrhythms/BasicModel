"""A join's node keeps its head's content until a seat with content answers."""
import types

import torch

import GraphTree
from Memory import STMChunks as C


def finished(monkeypatch, codes, rows):
    """Run ``GraphTree.finish`` on node 1 of two lanes whose seats answer
    with ``codes`` and ``rows``; returns the node's content before and after."""
    width = codes.size(1) + 3
    tree = list(C.empty(2, 4, width))
    carried = torch.arange(1., 2 * width + 1).view(2, width)
    tree[C.BUFFER] = tree[C.BUFFER].clone()
    tree[C.BUFFER][:, 1] = carried
    evidence = torch.tensor([[.5, 0.], [.25, 0.]])
    monkeypatch.setattr(GraphTree, 'result_peak', lambda *a: types.SimpleNamespace(row=rows, evidence=evidence))
    bank = types.SimpleNamespace(lookup_rows=lambda row, streams=False: codes)
    model = types.SimpleNamespace(attention=types.SimpleNamespace(control=types.SimpleNamespace(project_enabled=False)),
                                  _concept_owner=lambda: types.SimpleNamespace(similarity_codebook=bank))
    node = torch.tensor([1, 1])
    grammar = (None, None, (tuple(tree), (), None))
    ascent = (None,) * 7
    out = GraphTree.finish(model, grammar, node, torch.zeros(2, dtype=torch.long), ascent, None)
    return carried, out[2][0]


def test_an_answering_seat_with_an_empty_code_leaves_the_carried_content(monkeypatch):
    codes = torch.tensor([[0., 0., 0., 0.], [1., 0., 2., 0.]])
    rows = torch.tensor([7, 9])
    carried, tree = finished(monkeypatch, codes, rows)
    value = tree[C.BUFFER][:, 1]
    # Lane 0: the seat's code is empty, so the head's content stays whole.
    assert torch.equal(value[0], carried[0])
    # Lane 1: the seat's code is the content, the columns past it are kept.
    assert torch.equal(value[1, :4], codes[1])
    assert torch.equal(value[1, 4:], carried[1, 4:])
    # Both seats still name the node.
    assert tree[C.ROWS][:, 1].tolist() == [7, 9]


def test_no_seat_writes_nothing(monkeypatch):
    codes = torch.tensor([[3., 0., 0., 0.], [1., 0., 2., 0.]])
    carried, tree = finished(monkeypatch, codes, torch.tensor([-1, 9]))
    assert torch.equal(tree[C.BUFFER][0, 1], carried[0])
    assert torch.equal(tree[C.BUFFER][1, 1, :4], codes[1])
