"""Credit stays local to simultaneous evidence and supervised output."""
from types import SimpleNamespace as NS

import torch

from IntuitionField import associate_opening, learn_pairs
from SentenceAttends import Attends


def test_coincidence_excludes_location_disjoint_intervals_and_frozen_seats():
    weights = torch.eye(3, 5) * .25
    sigma = NS(candidate_weight=weights, candidate_against=weights.clone(),
               candidate_start=4, n_candidates=3)
    raw = torch.zeros(5, 2, 2, 2)
    raw[0, 0, 0, 0] = raw[1, 0, 1, 0] = 1.
    raw[2, 1, 0, 0] = raw[3, 1, 1, 0] = 1.
    raw[4, :, 1, 0] = 1.
    perception = NS(keys=[('bp', i) for i in range(5)], values=raw)
    owner = NS(order_zero=sigma, _percept_field=perception, _frozen_rows=lambda: {4},
               basic_percepts=NS(place_rows={4}, where_seats=set()))
    model = NS(_concept_owner=lambda: owner, _paired_openings=[],
               where_registry=NS(slices={'text': (0, 4), 'scene': (4, 9)}))
    field = NS(where=torch.tensor([[[0, 2], [4, 5]]]*2), evidence=raw,
               when=torch.tensor([[[0, 2], [1, 2]], [[0, 1], [1, 2]]]))
    associate_opening(model, field)
    before = weights.clone()
    learn_pairs(owner, model._paired_openings)
    assert torch.equal(weights[[0, 2]], before[[0, 2]])
    assert weights[1, 0] > 0 and weights[1, 1] > 0 and not weights[1, 2:].any()
    assert (weights.sum(1) + sigma.candidate_against.sum(1) <= 1.).all()


def test_silent_supervised_path_can_learn_to_act_without_a_forced_action():
    logits = torch.zeros(2, 2, 3, requires_grad=True)
    actions = torch.tensor([[1, 1], [0, 1]])
    columns = dict(logits=logits, action=actions, failed=torch.zeros_like(actions).bool())
    model = NS(languageSpace=NS(TREE_OPERATORS=('act',)), round_reverse_rules=False,
               _sentence_answer_questions=(True, False),
               inputSpace=NS(data=NS(what=lambda q: NS(available=q, what='hello'))))
    path = NS(_motor_output=True, _round_count=2, model=model, round_column=columns.get,
              walk=NS(chooser=NS(fragment_kinds=())), present=torch.ones(2, dtype=torch.bool))
    Attends.emission_loss(path).sum().backward()
    assert logits.grad[0, 0, 2] < 0
    assert not logits.grad[0, 1].any() and not logits.grad[1].any()
    assert actions.tolist() == [[1, 1], [0, 1]]


def test_motor_inverse_keeps_a_small_full_row_command():
    from SigmaPi4 import SparseSigma4
    sigma = SparseSigma4(4, 2, 2, symbols=None, n_candidates=2)
    sigma.full_start = 0
    with torch.no_grad():
        sigma.candidate_weight.zero_()
        sigma.candidate_against.zero_()
        sigma.candidate_weight[:, :2].copy_(torch.eye(2) * 1.e-5)
    command = torch.tensor([[1.e-5], [0.]], requires_grad=True)
    result = sigma._complete_inverse(torch.zeros(2, 1), command, [0, 1], None, None)
    torch.testing.assert_close(result, torch.tensor([[1.], [0.]]))
    result.sum().backward()
    assert torch.isfinite(command.grad).all()


def test_motor_gradient_limit_scales_with_amp_and_preserves_nonfinite():
    from SigmaPi4 import SparseSigma4
    sigma = SparseSigma4(4, 2, 2, symbols=None, n_candidates=2)
    for param in (sigma.candidate_weight, sigma.candidate_against):
        param.grad = torch.tensor([[1., -1., .125, float('inf')]] * 2)
    sigma.bound_motor_gradients(2.)
    for param in (sigma.candidate_weight, sigma.candidate_against):
        torch.testing.assert_close(param.grad, torch.tensor([[.25, -.25, .125, float('inf')]] * 2))


def test_single_word_credit_can_stop_after_a_stroke_and_learn_silence():
    logits = torch.zeros(2, 3, 3, requires_grad=True)
    actions = torch.tensor([[2, 0, 1], [0, 1, 1]])
    columns = dict(logits=logits, action=actions, failed=torch.zeros_like(actions).bool())
    model = NS(languageSpace=NS(TREE_OPERATORS=('act',)), round_reverse_rules=False,
               _sentence_answer_questions=('name', ''),
               inputSpace=NS(data=NS(what=lambda q: NS(available=True, what=q))))
    path = NS(_motor_output=True, _round_count=3, model=model, round_column=columns.get,
              walk=NS(chooser=NS(fragment_kinds=())), present=torch.ones(2, dtype=torch.bool))
    Attends.emission_loss(path).sum().backward()
    assert logits.grad[0, 0, 2] < 0
    assert (logits.grad[0, 1:, 1] < 0).all()
    assert (logits.grad[1, :2, 1] < 0).all()
    assert not logits.grad[1, 2].any()


def test_naming_requires_repeated_mutually_unique_partners(monkeypatch):
    import GroundedSequence as sequence
    from Memory import SYMBOL

    assigned = []
    owner = NS(_word_definition_ids=lambda: {10, 11},
               _concept_allocator=NS(brought={20: 20, 21: 21}),
               basic_percepts=NS(is_value=lambda atom: True),
               concept_id_at_row=lambda row: row,
               definitions=NS(objects=lambda word: (), words=lambda obj: ()),
               interpret=NS(define=lambda word, obj: assigned.append((word, obj))))
    pairs = {}
    store = NS(parts=NS(transition_rows=lambda: pairs.keys(), reference_pairs=lambda rows: pairs),
               index_of_row=lambda name: name, referent=torch.tensor([[SYMBOL, i] for i in range(22)]))
    model = NS(_concept_owner=lambda: owner, symbolSpace=NS(ltm_store=store))
    monkeypatch.setattr(sequence, 'observed', lambda model: (20,))

    def practice(edges):
        pairs.clear()
        pairs.update({i: ((None, a), (None, b)) for i, (a, b) in enumerate(edges)})
        sequence.consolidate_naming(model)

    repeated = [(10, 20), (20, 10)] * 2
    practice(repeated[:-1])
    practice(repeated + [(11, 20)])
    practice(repeated + [(10, 21)])
    owner._online_learning_frozen = True
    practice(repeated)
    owner._online_learning_frozen = False
    owner.definitions.objects = lambda word: (21,)
    practice(repeated)
    assert not assigned
    owner.definitions.objects = lambda word: ()
    practice(repeated)
    assert assigned == [(10, 20)]
