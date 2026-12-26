"""Small, deterministic witnesses for the local opening and inverse rules."""

import torch


def test_zero_key_associations_keep_lane_and_address_when_compacted():
    from Expectation import OpeningAssociation
    layer = OpeningAssociation()
    seats = torch.tensor([3, 12, 41, -1])
    current = torch.zeros(2, 4, 2)
    current[:, 0, 0] = torch.tensor([.250, .253])
    expected = torch.zeros_like(current)
    expected[0, 1, 0] = expected[1, 2, 1] = 1.
    blank = torch.zeros_like(current)
    changes = []
    for _ in range(32):
        layer(current, seats, blank, (expected, lambda p, d: changes.append(d)))
        with torch.no_grad():
            layer.weight.add_(changes.pop())
    scores = layer(current, seats, blank)
    assert scores.flatten(1).argmax(1).tolist() == [2, 5]
    assert not scores[:, -1].any()
    perm = torch.tensor([2, 1, 3, 0])
    torch.testing.assert_close(layer(current[:, perm], seats[perm], blank), scores[:, perm])


def test_inactive_omission_has_no_local_credit():
    from Expectation import OpeningAssociation
    layer = OpeningAssociation()
    seats = torch.tensor([2, 11])
    values = torch.eye(2)[None]
    changes = []
    layer(values, seats, values, (values, lambda p, d: changes.append(d), torch.tensor([False])))
    assert not changes.pop().any()
    layer.load_state_dict({}, strict=True)
    assert torch.equal(layer(values, seats, values), values)


def test_established_whole_precedes_free_candidates_and_admitted_runs():
    from FieldReverse import spelling_scores
    held = torch.tensor([.5, 1., 1.])[:, None, None]
    codes = torch.eye(3)
    inventory = torch.arange(3), (torch.tensor([0]), torch.tensor([1]))
    named = torch.tensor([True, True, False])
    assert spelling_scores(held, codes, inventory, promoted=named).argmax() == 0
    held[0] = 0
    assert spelling_scores(held, codes, inventory, promoted=named).argmax() == 1
    held[1] = 0
    assert spelling_scores(held, codes, inventory, promoted=named).argmax() == 2


def test_local_lexical_competition_changes_only_a_losing_whole():
    from types import SimpleNamespace as NS
    from LocalLearning import LocalLearningSession
    # The first Pi lights the run and its holder equally. Give the run
    # the stronger random-start analogue, plus a separate delay edge.
    names = (b'is', b'this', b'cat')
    identity = NS(inside={b'this': {b'is'}}, revision=1)
    basic = NS(words=dict(enumerate(range(3))), revision=1,
               _identity=lambda: identity, form_of=names.__getitem__)
    sigma = NS(owner_table=lambda: torch.tensor([[0, 3], [1, 4], [2, 5]]),
               value=torch.tensor([.04, .2, .001, .3, .01, .4]), K=2, nOutput=3)
    owner = NS(basic_percepts=basic, order_zero=sigma,
               _concept_allocator=NS(brought={0: 0, 1: 1, 2: 2}))
    sigma.four_routes = sigma.value[:, None, None] * torch.eye(2)
    step = LocalLearningSession.__new__(LocalLearningSession)
    changes = {}
    step._separate_lexical_reads(owner, changes)
    after = changes[sigma.value]
    assert after[2] > after[0]
    assert torch.equal(changes[sigma.four_routes], after[:, None, None] * torch.eye(2))
    assert (after != sigma.value).nonzero().flatten().tolist() == [2]
    step._separate_lexical_reads(owner, changes)
    assert torch.equal(after, changes[sigma.value])


def test_certified_numeric_endpoints_require_both_piles_and_keep_exact_fractions():
    from SigmaPi4 import _certify_endpoints
    # The first pile alone cannot distinguish (1, 0) from (.75, .25).
    matrix = torch.tensor([[1., 1.], [1., 0.]])
    exact = torch.tensor([[1., .75], [0., .25]])
    approximate = exact.clone()
    approximate[0, 0] -= 3 * torch.finfo(torch.float32).eps
    assert torch.equal(_certify_endpoints(approximate, matrix, matrix @ exact), exact)
    # An underdetermined but already exact fractional reading stays put.
    assert torch.equal(_certify_endpoints(exact, matrix[:1], matrix[:1] @ exact), exact)


def test_shared_predictor_keeps_opening_weights_across_reload():
    from Layers import SymbolExpectation
    model = SymbolExpectation(3, 4, 8)
    association = model.word_predictor.opening_association
    with torch.no_grad():
        association.weight[0, 0, 0] = .25
    restored = SymbolExpectation(3, 4, 8)
    state = model.state_dict()
    restored.load_state_dict(state)
    weight = restored.word_predictor.opening_association.weight
    torch.testing.assert_close(weight, association.weight)
    del state['_inter_predictor.opening_association.weight']
    restored.load_state_dict(state)
    assert not weight.any()


def test_sibling_signs_share_an_interpreted_leaf_but_cannot_sign_a_sign():
    from types import SimpleNamespace
    import pytest
    from ParseForest import ParseForest
    from Interpret import leaf_readings

    language = SimpleNamespace(_compose_unary_rules=[SimpleNamespace(method_name='sign')])
    journal = ParseForest.__new__(ParseForest)
    journal.steps = [(0, -1, 0), (2, 0, 0), (2, 0, 0)]
    journal.visits = (0, 1, 2)
    journal.operands = [(), (0,), (0,)]
    journal.roots = (1, 2)
    assert leaf_readings(language, journal, 1, forced=True) == ('sign',)
    journal.operands[2] = (1,)
    journal.roots = (2,)
    with pytest.raises(ValueError, match='interpreted leaf'):
        leaf_readings(language, journal, 1, forced=True)


def test_located_spelling_needs_support_to_fill_the_bracket():
    from FieldReverse import spelling_scores
    held = torch.tensor([.30, .10])[:, None, None]
    empty = torch.empty(0, dtype=torch.long)
    inventory = torch.arange(2), (empty, empty)
    extent = torch.tensor([1, 2]), torch.tensor([[2]])
    assert spelling_scores(held, torch.eye(2), inventory).argmax() == 0
    assert spelling_scores(held, torch.eye(2), inventory, extent=extent).argmax() == 1
    held[1] = 0
    assert spelling_scores(held, torch.eye(2), inventory, extent=extent).argmax() == 0


def test_bind_without_a_witness_leaves_a_working_request():
    from types import SimpleNamespace as NS
    from ThoughtStream import write

    model = NS(symbolSpace=NS(ltm_store=object()))
    request = NS(bindings=(('_producing_operation', 'bind'), ('_bind_role', 0)),
                 role_refs=(None, ('sym', 42), None), sentence_kind='relation',
                 role_mask=torch.ones(3, dtype=torch.bool))
    assert write(model, request, row=0) is None


def test_lazy_literal_inverse_preserves_close_directions():
    from SigmaPiOperator import Operator
    # A measured Pi bank. Squaring its condition number in the row Gram
    # lost 2.53e-5 in the inverse even though every mode was retained.
    bank = torch.tensor([
        [.148169801, .103179492, .0523463041, .0802852511, .0303212535, .0856978744],
        [.107909597, .0937244818, .102841936, .0853321627, .0273559764, .0828358382],
        [.0394206867, .114334390, .0756644234, .0194632821, .152871832, .0982453376],
        [.0688398629, .0860885605, .0988222584, .0946045369, .0823710859, .0692736730],
    ], dtype=torch.float32)
    op = Operator(bank, chart='pi', nonneg=True, lazy=True)
    torch.testing.assert_close(op.M, torch.linalg.pinv(bank.double()).float())
    torch.testing.assert_close(op.M, torch.linalg.pinv(bank))
