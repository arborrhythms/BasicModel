"""Plain-MLP SymbolField expectation and checkpoint migration tests."""

import torch

from Layers import SymbolExpectation
from Memory import STMChunks as Tree
from SymbolField import SymbolField


def test_activation_predictor_reads_stm_and_field_context(monkeypatch):
    from test_basicmodel import _populate_test_config
    from util import TheXMLConfig
    _populate_test_config()
    # The plain MLP predictor (``sigmaPiPredictors`` false) is an
    # optimizer's, and Adam fits it here. A Sigma/Pi predictor is no
    # optimizer's: its stages take the local inverse update.
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        False if key == 'architecture.sigmaPiPredictors' else get(key, *args, **kwargs)))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(38)
        owner = SymbolExpectation(8, 8, 8, hidden_dim=24)
    assert not owner.word_predictor.use_sigma_pi
    bank = torch.eye(8)
    owner.set_symbol_bank(bank)
    field = SymbolField(owner, strength=1., epsilon=1e-6, saturation='clip')

    cues = torch.arange(4)
    states = torch.arange(4)
    c_grid, s_grid = torch.meshgrid(cues, states, indexing='ij')
    c_flat, s_flat = c_grid.reshape(-1), s_grid.reshape(-1)
    rows = torch.arange(len(c_flat))
    active = torch.ones_like(s_flat, dtype=torch.bool)
    bits = torch.stack(((s_flat & 1) != 0, (s_flat & 2) != 0), -1).float()
    targets = (c_flat == s_flat)

    # Every symbol is seated at order zero.
    tree = Tree.empty(len(rows), 4, 8, percepts=1, order_caps=(8,))
    tree, _ = Tree.deposit(tree, bank[c_flat], active, row=c_flat)
    tree, operand = Tree.deposit(tree, bank[6].expand(len(rows), -1), active, row=torch.full_like(c_flat, 6))
    lanes = torch.zeros_like(tree[Tree.TRUTH])
    lanes[rows, operand] = bits
    field.source_lanes = lanes

    desired = torch.stack((targets, ~targets), -1).float()
    optimizer = torch.optim.Adam(owner.word_predictor.parameters(), lr=.03)
    for _ in range(250):
        field.anticipate(tree)
        logits = field.pending[1][:, 6]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, desired)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        field.anticipate(tree)
        preds = field.pending[1][:, 6] > 0
        assert preds[:, 0].equal(targets)


def test_older_expectation_drops_retired_process_weights_cleanly():
    from test_basicmodel import _populate_test_config
    _populate_test_config()
    owner = SymbolExpectation(4, 4, 4, hidden_dim=8)
    old = owner.state_dict()
    # The context network in either predictor mode (dense or Sigma/Pi).
    expected = {k: v.clone() for k, v in owner.word_predictor.context.state_dict().items()}
    old['_inter_predictor.participant_offset'] = torch.ones(8, 2)
    old['_inter_predictor.participant_update'] = torch.arange(32.).reshape(8, 4)
    owner.load_state_dict(old, strict=True)
    torch.testing.assert_close(owner.word_predictor.context.state_dict(), expected)
    assert not hasattr(owner.word_predictor, 'participant_update')
    assert not hasattr(owner.word_predictor, 'participant_offset')


def test_a_dense_activation_predictor_checkpoint_opens_in_a_sigma_pi_predictor():
    from Expectation import ActivationPredictor
    dense = ActivationPredictor(4, hidden=8, use_sigma_pi=False)
    stacks = ActivationPredictor(4, hidden=8, use_sigma_pi=True)
    built = {k: v.clone() for k, v in stacks.state_dict().items()}
    # Strictly: the dense layers are dropped and the stacks start as built.
    stacks.load_state_dict(dense.state_dict(), strict=True)
    assert stacks.state_dict().keys() == built.keys()
    for key, value in stacks.state_dict().items():
        assert torch.equal(value, built[key]), key
    # A Sigma/Pi checkpoint still reads back exactly.
    with torch.no_grad():
        for parameter in stacks.parameters():
            parameter.add_(1.)
    saved = {k: v.clone() for k, v in stacks.state_dict().items()}
    reread = ActivationPredictor(4, hidden=8, use_sigma_pi=True)
    reread.load_state_dict(saved, strict=True)
    for key, value in reread.state_dict().items():
        assert torch.equal(value, saved[key]), key


def test_durable_clause_keeps_measured_claim_and_available_episode_poles(monkeypatch):
    from ClauseRow import attach_clause_index
    from EpisodicMemory import entry_set, select
    from Memory import LTM0
    from Understanding import ConceptualField
    from architecture import WHERE_WIRES, WHEN_WIRES
    from test_clause_acceptance import SentenceFixture

    fixture = SentenceFixture(monkeypatch, percept_width=WHERE_WIRES + WHEN_WIRES)
    store = LTM0(fixture.cs.nDim, capacity=8, percept_width=WHERE_WIRES + WHEN_WIRES, episodic_concepts=2)
    attach_clause_index(fixture.model, store, fixture.cs)
    clause = fixture.clause(('disjunction', 'cat', 'mouse'))
    identity = torch.tensor([fixture.words['cat'][1]])
    coordinates = torch.zeros(1, 1, 2, dtype=torch.long)
    for poles in ((0., 0.), (.8, .8), (.8, .5)):
        field = ConceptualField(identity, torch.tensor(poles).reshape(1, 1, 1, 2), coordinates, coordinates, None)
        ids, values = select(field, store.episodic_capacity, torch.tensor([True]))
        store.write_clause(clause, evidence=poles, episode=(ids[0], values[0]))
    # Reload only durable tensors so the live tree and clause cannot supply
    # the answer. The referent is the cue for all three histories.
    restored = LTM0(fixture.cs.nDim, capacity=8, percept_width=WHERE_WIRES + WHEN_WIRES, episodic_concepts=2)
    restored.load_state_dict(store.state_dict())
    assert len(restored) == 3
    torch.testing.assert_close(restored.trust[:3], torch.tensor([0., 0., .5]))
    recovered = torch.cat([entry_set(restored, row).aligned(identity) for row in range(3)])
    torch.testing.assert_close(recovered, torch.tensor([[0., 0.], [.8, .8], [.8, .5]]))
