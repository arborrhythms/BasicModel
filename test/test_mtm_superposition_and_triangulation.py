"""Acceptance checks for Item 0.9 MTM identity superposition, online type-raising,
summit co-activation, and multi-brick LTM use-count triangulation.

Covers ``doc/plans/2026-12-21-mtm-identity-superposition-and-triangulation.md``.
"""
import sys
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bin'))


class _DurableTouches(TorchDispatchMode):
    def __init__(self, store):
        super().__init__()
        self.own = {getattr(store, name).untyped_storage().data_ptr() for name in store.columns}
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        for value in tree_leaves((args, kwargs or {})):
            if (isinstance(value, torch.Tensor) and value.layout == torch.strided and value.numel()
                    and value.untyped_storage().data_ptr() in self.own):
                self.count += 1
        return func(*args, **(kwargs or {}))


@pytest.fixture(scope='module')
def built_model():
    from data import Data
    from Models import BaseModel
    model, _ = BaseModel.from_config(str(ROOT / 'data/MM_early.xml'), data=Data())
    return model


@pytest.fixture
def model(built_model):
    mtm = built_model._concept_owner().mtm
    built_model.ltm.reset()
    mtm.restore(None)
    object.__setattr__(mtm, 'idea_cache', None)
    saved_rows = mtm.resident_rows
    yield built_model
    mtm.resident_rows = saved_rows
    object.__setattr__(mtm, 'idea_cache', None)
    built_model.ltm.reset()


def _unit_basis(dim, indices):
    v = torch.zeros(dim, dtype=torch.float32)
    for idx in indices:
        v[idx % dim] = 1.0
    return v / v.norm().clamp_min(1e-12)


def test_query_returns_immediate_mtm_hits_and_delivers_ltm_at_next_brick(model):
    """Acceptance Check 1: immediate MTM cache hit + next-brick LTM delivery (zero sync leak)."""
    durable = model.ltm
    mtm = model._concept_owner().mtm
    mtm.resident_rows = 4
    object.__setattr__(mtm, 'idea_cache', None)

    dim = durable.nDim
    # Populate 6 distinct ideas with higher activity on the last 2 so the first idea starts non-resident.
    names = []
    target_vec = _unit_basis(dim, (0, 1))
    target_row = durable.append_idea(target_vec, trust=0.5)
    durable.activity[target_row] = 0.2
    names.append(durable.row_name(target_row))
    for i in range(1, 6):
        vec = _unit_basis(dim, (2 * i, 2 * i + 1))
        row = durable.append_idea(vec, trust=0.5)
        durable.activity[row] = 0.9 if i >= 4 else 0.3
        names.append(durable.row_name(row))
    target_name = names[0]

    # Brick 1: target is not yet resident; query touches zero durable LTM rows and queues LTM lookup.
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert store is not durable
        assert store.index_of_row(target_name) is None
        with _DurableTouches(durable) as touched:
            scores, idx = mtm.query(model, target_vec, top_k=2, min_score=0.5)
        assert touched.count == 0
        # Target was not resident during Brick 1.
        hit_names_b1 = [store.row_name(int(r)) for r in idx.tolist() if r >= 0]
        assert target_name not in hit_names_b1

    # Brick 2: target was delivered at the brick boundary and is now answered immediately from MTM.
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        assert store.index_of_row(target_name) is not None
        with _DurableTouches(durable) as touched:
            scores, idx = mtm.query(model, target_vec, top_k=1, min_score=0.5)
        assert touched.count == 0
        assert int(idx[0]) >= 0
        assert store.row_name(int(idx[0])) == target_name
        assert float(scores[0]) > 0.9


def test_vague_queries_across_bricks_triangulate_via_ltm_use_count(model):
    """Acceptance Check 2: repeated vague query() calls triangulate onto shared individual via LTM use_count."""
    durable = model.ltm
    mtm = model._concept_owner().mtm
    mtm.resident_rows = 8
    object.__setattr__(mtm, 'idea_cache', None)

    dim = durable.nDim
    # Orthogonal feature axes: red=(0), blue=(1), circle=(2), square=(3)
    feat_red = _unit_basis(dim, (0,))
    feat_circle = _unit_basis(dim, (2,))
    ind_a = _unit_basis(dim, (0, 2))  # red + circle (shared target)
    ind_b = _unit_basis(dim, (0, 3))  # red + square
    ind_c = _unit_basis(dim, (1, 2))  # blue + circle

    row_a = durable.append_idea(ind_a, trust=0.5)
    row_b = durable.append_idea(ind_b, trust=0.5)
    row_c = durable.append_idea(ind_c, trust=0.5)
    for r in (row_a, row_b, row_c):
        durable.activity[r] = 0.2
    name_a = durable.row_name(row_a)
    name_b = durable.row_name(row_b)
    name_c = durable.row_name(row_c)

    # Add 6 high-activity distractors on orthogonal axes so A, B, C start non-resident.
    for i in range(6):
        r = durable.append_idea(_unit_basis(dim, (4 + i,)), trust=0.5)
        durable.activity[r] = 0.9

    # Brick 1: vague query for "red" (matches A and B equally, orthogonal to C).
    with mtm.resident_ideas(model):
        mtm.query(model, feat_red, top_k=4, min_score=0.5)

    # After Brick 1 break, LTM lookup hit A and B (use_count == 1) and missed C (use_count == 0).
    assert int(durable.use_count[durable.index_of_row(name_a)]) == 1
    assert int(durable.use_count[durable.index_of_row(name_b)]) == 1
    assert int(durable.use_count[durable.index_of_row(name_c)]) == 0

    # Brick 2: vague query for "circle" (raw cosine equally matches A and C).
    # A is already resident with use_count=1 and strictly beats C (use_count=0).
    with mtm.resident_ideas(model):
        store = model.symbolSpace.ltm_store
        scores, idx = mtm.query(model, feat_circle, top_k=2, min_score=0.5)
        assert int(idx[0]) >= 0
        assert store.row_name(int(idx[0])) == name_a

    # After Brick 2 break, A has use_count=2 while B and C have use_count=1.
    assert int(durable.use_count[durable.index_of_row(name_a)]) == 2
    assert int(durable.use_count[durable.index_of_row(name_b)]) == 1
    assert int(durable.use_count[durable.index_of_row(name_c)]) == 1

    # Direct full-LTM query for "circle" also ranks A strictly ahead of C via use_count reinforcement.
    ltm_scores, ltm_idx = durable.recall_intension(feat_circle, top_k=2, min_score=0.5)
    assert durable.row_name(int(ltm_idx[0])) == name_a
    assert durable.row_name(int(ltm_idx[1])) == name_c
    assert float(ltm_scores[0]) > float(ltm_scores[1])


def test_soft_superposition_markov_prior_and_online_type_raising():
    """Acceptance Check 3: soft superposition + novel bias + clause sharpening + immediate online type-raising."""
    from MTMSuperposition import MTMIdentitySuperposition

    sup = MTMIdentitySuperposition(batch_size=1, max_chains=8, width=8, markov_decay=0.3, novel_bias=0.25)

    # 1. Novel individual: unexplained reference/bias neuron absorbs all mass (1.0).
    f_alec = _unit_basis(8, (0, 1))
    r1 = sup.soft_bind(0, f_alec, tick=1, concept_row=10)
    assert r1['novel_prob'] == pytest.approx(1.0, abs=1e-6)
    c_alec = r1['created_chain']
    assert c_alec >= 0

    # Second orthogonal novel individual.
    f_greg = _unit_basis(8, (2, 3))
    r2 = sup.soft_bind(0, f_greg, tick=2, concept_row=20)
    assert r2['novel_prob'] == pytest.approx(1.0, abs=1e-6)
    c_greg = r2['created_chain']
    assert c_greg >= 0 and c_greg != c_alec

    # 2. Ambiguous mention partially compatible with both stays in soft superposition,
    #    then sharpens onto Greg when a subsequent clause supplies Greg's features.
    f_ambig = _unit_basis(8, (0, 2))
    r3 = sup.soft_bind(0, f_ambig, tick=3, concept_row=30, novel_threshold=0.9)
    p_before = r3['chain_probs']
    assert float(p_before[c_alec]) > 0.0 and float(p_before[c_greg]) > 0.0
    assert r3['novel_prob'] > 0.0
    # Markov recency gives Greg (tick 2, dt=1) slightly higher prior than Alec (tick 1, dt=2).
    assert float(p_before[c_greg]) > float(p_before[c_alec])

    p_after = sup.sharpen_mention(0, r3['mention_idx'], f_greg, tick=4)
    assert float(p_after[c_greg]) > 0.99
    assert float(p_after[c_alec]) < 1e-4

    # 3. Immediate online type-raising: "Alec is he" (tick 1) then "Greg is he" (tick 5).
    sup.reset()
    d1 = sup.bind_handle(0, 'Alec', 'he', features=f_alec, token_order=0, tick=1, concept_row=10, handle_concept_row=5)
    assert d1['order'] == 0
    assert d1['type_raised'] is False
    assert d1['dominant'] == 'Alec'

    d2 = sup.bind_handle(0, 'Greg', 'he', features=f_greg, token_order=0, tick=5, concept_row=20, handle_concept_row=5)
    # Alec and Greg are NOT equated.
    assert sup.are_equated(0, 'Alec', 'Greg') is False
    # 'he' is immediately type-raised to order (k + 1) = 1 over {Alec, Greg}.
    assert d2['type_raised'] is True
    assert d2['order'] == 1
    assert {m['token'] for m in d2['members']} == {'Alec', 'Greg'}
    # Markov recency keeps newest referent Greg dominant.
    assert d2['dominant'] == 'Greg'
    weights = {m['token']: m['weight'] for m in d2['members']}
    assert weights['Greg'] > weights['Alec'] > 0.0

    # Older tie's raw salience decays further as time advances before Sleep/LTM consolidation.
    d_later = sup.handle_distribution(0, 'he', at_tick=15)
    sal_now = {m['token']: m['raw_salience'] for m in d2['members']}
    sal_later = {m['token']: m['raw_salience'] for m in d_later['members']}
    assert sal_later['Alec'] < sal_now['Alec']


def test_summit_coactivation_transfers_activation_and_drives_sigma_learning():
    """Acceptance Check 4: summit co-activation transfers activation across S_0 participants
    and increases learned Sigma association weights without a separate resolver."""
    from CognitiveState import CognitiveState
    from MTMSuperposition import MTMIdentitySuperposition
    from SigmaPi4 import Sigma4

    sup = MTMIdentitySuperposition(batch_size=1, max_chains=8, width=8)
    # Stitch S_0 participants row 1 and row 3 into one active S_1 chain.
    f = _unit_basis(8, (0, 1))
    sup.soft_bind(0, f, tick=1, concept_row=1)
    sup.soft_bind(0, f, tick=2, concept_row=3)

    V = 8
    opened = torch.zeros((1, V, 2), dtype=torch.float32)
    opened[0, 1, 0] = 1.0  # only row 1 is lit before summit
    cog = CognitiveState.from_open(opened, bind_slots=2)

    cog_summit = sup.coactivate_at_summit(cog)
    # Activation transfers to stitched participant row 3, leaving unstitched control row 5 silent.
    assert float(cog_summit.symbols[0, 1, 0]) == pytest.approx(1.0)
    assert float(cog_summit.symbols[0, 3, 0]) > 0.5
    assert float(cog_summit.symbols[0, 5, 0]) == 0.0

    # Ordinary Sigma4 concept learning driven purely by summit co-activation.
    sigma = Sigma4(nInput=V, nOutput=1)
    with torch.no_grad():
        sigma.weight.fill_(0.1)
    # In Sigma4, input lane 0 (for) of concept row r maps to column 2*r.
    w_before_stitched = float(sigma.weight[0, 2 * 3].detach())
    w_before_control = float(sigma.weight[0, 2 * 5].detach())

    opt = torch.optim.SGD(sigma.parameters(), lr=0.1)
    target = torch.tensor([[[1.0, 0.0]]], dtype=torch.float32)
    for _ in range(8):
        opt.zero_grad()
        x = cog_summit.symbols[:, :V, :]
        y = sigma(x)
        loss = (y - target).square().mean()
        loss.backward()
        opt.step()

    w_after_stitched = float(sigma.weight[0, 2 * 3].detach())
    w_after_control = float(sigma.weight[0, 2 * 5].detach())
    assert w_after_stitched > w_before_stitched + 1e-3
    assert w_after_control == pytest.approx(w_before_control, abs=1e-6)


def test_bind_features_keep_markov_and_typed_pi_per_lane():
    from MTMSuperposition import MTMIdentitySuperposition
    sup = MTMIdentitySuperposition(batch_size=2, width=2)
    query = torch.eye(2)
    chains = query.expand(2, -1, -1)
    age = torch.tensor([[1, 2], [2, 1]])
    types = torch.tensor([[True, True], [True, False]])
    features = torch.compile(sup.bind_features, backend='eager', fullgraph=True)
    prior, pi, joint = features(query, chains, age, types).unbind(-1)
    torch.testing.assert_close(prior, sup.markov_prior(age))
    assert torch.equal(pi, torch.tensor([[1., 0.], [0., 0.]]))
    assert torch.equal(joint, prior * pi)


@torch.no_grad()
def test_seated_chain_supplies_the_witness_that_output_distills():
    from IdentityCredit import BindTargetCritic, bind_round, open_links, publish_links, settle_bind
    from AttentionNetwork import OperatorCritic
    from LocalLearning import LocalTrainingStep
    from MTMSuperposition import MTMIdentitySuperposition
    from TemporaryPools import BindSymbolLinks

    links = BindSymbolLinks(1, bind_slots=3, max_members=3, width=4)
    sup = MTMIdentitySuperposition(width=4)
    scorer = BindTargetCritic()
    step = LocalTrainingStep(.01)
    gate = torch.tensor([True])
    one = gate.long()
    where = torch.zeros(1, links.where_wires)
    basis = torch.eye(4)
    links.bind_batch(gate, one, one + 1, basis[:1], where, one)
    sup.soft_bind(0, basis[1], tick=4, order=1, bind_seat=0)
    carry = links.initial_loop_carry(1, width=4, device=basis.device, dtype=basis.dtype)
    carry = bind_round(open_links(carry, links, sup), scorer, gate, basis[1:2], where,
                       torch.tensor([[1., 0.]]), one, superposition=sup)
    publish_links(links, carry, scorer, step)
    witness = links.link_target_features[links.link_pending]
    assert len(witness) == 1
    assert witness[0, 5] == 1.
    assert witness[0, 4] == sup.markov_prior(one).to(witness)[0]
    before = links.sigma_weight.clone()
    settle_bind(step, OperatorCritic(('bind',), 16, normalized=True, forest=True),
                torch.rand(1, 16), gate, one.float(), cost=.015625, rebate=.25, links=links)
    assert links.sigma_weight[0, 0, 2] < before[0, 0, 2]
    assert step.changes[scorer.cost_sigma]['Q'].ne(0).any()
