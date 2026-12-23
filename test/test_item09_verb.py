import torch


def test_delayed_verb_is_a_sum_of_products_with_tied_reverse():
    from MeaningKernels import SigmaPiVerb
    relation = SigmaPiVerb(4).double()
    with torch.no_grad():
        relation.readout[:, 0] = torch.tensor([1., -1.])
    verb = torch.tensor([1., 0., 0., 0.], dtype=torch.double)
    before = torch.tensor([[.2, .3, .7, .8], [0., 1., 1., 0.]], dtype=torch.double)
    # Unit positive and negative evidence select equal mixtures of the
    # unchanged state and its two quadratic endpoint maps.
    expected = before.clone()
    expected[:, ::2] = (before[:, ::2] + 1 - (1-before[:, ::2]).square())/2
    expected[:, 1::2] = (before[:, 1::2] + before[:, 1::2].square())/2
    after = relation(before, verb)
    torch.testing.assert_close(after, expected, rtol=0, atol=1e-15)
    torch.testing.assert_close(relation(after, verb, inverse=True), before, rtol=0, atol=1e-15)
    assert torch.equal(relation(before, verb*0), before)


def test_teacher_uses_both_observed_endpoints_without_training_them():
    from MeaningKernels import SigmaPiVerb
    from MemoryState import distance
    relation = SigmaPiVerb(4)
    previous, current, word = [torch.rand(4, requires_grad=True) for _ in range(3)]
    loss = relation.teacher(previous, current, word)
    torch.testing.assert_close(loss, .5 * (distance(relation(previous, word), current, previous)
        + distance(relation(current, word, inverse=True), previous, current)))
    loss.backward()
    assert previous.grad is current.grad is word.grad is None
    assert relation.readout.grad.abs().max() > 0
