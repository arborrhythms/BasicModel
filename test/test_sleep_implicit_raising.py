"""The durable sentence alone must suffice, including after a restart."""
from types import SimpleNamespace

import torch
import pytest

from FieldProjection import wholes
from Memory import LTM0
from Sleep import sleep
from test_item135_consolidation import _seed_store_rows


def _sleep(cs, memory):
    model = SimpleNamespace(conceptualSpace=cs, symbolSpace=SimpleNamespace(ltm_store=memory))
    return sleep(model)['consolidation']


def _reading(cs, source, target):
    field = wholes(cs, source)
    return field.evidence[field.concept_ids == target].reshape(2)


def _reload(memory, path):
    torch.save((memory.state_dict(), memory.parts.state_dict()), path)
    fresh = LTM0(memory.slots.shape[-1], capacity=memory.capacity)
    ideas, parts = torch.load(path, weights_only=True)
    fresh.load_state_dict(ideas)
    fresh.parts.load_state_dict(parts)
    return fresh


@pytest.mark.parametrize("pair", [(1., 0.), (0., .75), (.8, .2), (.2, .8)])
def test_class_from_remembered_relation_after_reload(tmp_path, pair):
    cs, store, a, b, r, t = _seed_store_rows()
    memory = LTM0(cs.nDim, capacity=16)
    memory.parts.add(a, b, truth_plus=pair[0], truth_minus=pair[1])
    fresh = _reload(memory, tmp_path / 'memory.pt')
    assert not cs.pending_relations()
    assert not _reading(cs, a, b).any()
    assert _sleep(cs, fresh)['admitted'] == 1
    result = _reading(cs, a, b)
    assert result[int(pair[1] > pair[0])] > 0
    assert result[int(pair[1] < pair[0])] == 0
    assert _sleep(cs, fresh)['admitted'] == 0
    torch.testing.assert_close(_reading(cs, a, b), result)
    assert not hasattr(cs._concept_allocator, 'raised')


@pytest.mark.parametrize("pair", [(1., 0.), (0., .8), (.2, .8)])
def test_wff_replay_uses_whole_evidence_and_not_sibling_as_operand(tmp_path, pair):
    cs, store, a, b, r, t = _seed_store_rows()
    memory = LTM0(cs.nDim, capacity=16)
    with torch.no_grad():
        cs.similarity_codebook.W[[r, t]] = torch.eye(cs.nDim)[:2]
    codes = cs.similarity_codebook.lookup_rows([r, t]).detach()
    clause = dict(root=1, held=torch.ones(2, dtype=torch.bool),
                  children=torch.tensor([[-1, -1], [0, -1]]), nodes=codes,
                  orders=torch.tensor([0, 1]), truth=torch.tensor([[1., 0.], pair]))
    memory.write_wff([clause])
    memory = _reload(memory, tmp_path / 'wff.pt')
    assert len(memory) == 2 + int(all(pair))
    assert not cs.pending_relations()
    assert not _reading(cs, a, b).any()
    assert _sleep(cs, memory)['admitted'] == 1
    assert _reading(cs, a, b)[int(pair[1] > pair[0])] > 0
    assert not _reading(cs, b, a).any()


def test_replay_declines_an_ambiguous_point():
    from test_cs_sparse_weights import _mint_row
    cs, store, a, b, r, t = _seed_store_rows()
    other = cs.new_concept()
    duplicate = _mint_row(cs, 0, other)
    store.symbol_table.principal(duplicate, other)
    memory = LTM0(cs.nDim, capacity=16)
    points = torch.eye(cs.nDim)[:2]
    with torch.no_grad():
        cs.similarity_codebook.W[[r, duplicate, t]] = points[[0, 0, 1]]
    memory.write_wff([dict(root=1, held=torch.ones(2, dtype=torch.bool),
                           children=torch.tensor([[-1, -1], [0, -1]]), nodes=points,
                           orders=torch.tensor([0, 1]), truth=torch.tensor([[1., 0.], [1., 0.]]))])
    assert _sleep(cs, memory)['admitted'] == 0
    assert not _reading(cs, a, b).any()
    assert not _reading(cs, other, b).any()


@torch.no_grad()
def test_replay_cannot_subtract_an_indirect_path_from_a_local_weight():
    from Layers import SelectedSigma
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    sigma = SelectedSigma(3, 3, 3)
    sigma.select([0, 1, 2], [[0, 1, 2], [1, 0, 2], [2, 0, 1]])
    sigma.value.fill_(1.)
    assert sigma.w(unsigned=True)[5] == 2
    sigma.set_w(5, 0., bounded=True)
    assert sigma.value[5] == 0
    assert sigma.w(unsigned=True)[5] == 1
    sigma.set_w(3, 0., bounded=True)
    assert sigma.value[3] == 1
    assert sigma.w(unsigned=True)[3] == 2
