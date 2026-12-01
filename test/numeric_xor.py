"""Unseeded convex readout certificates on the model's numeric field."""
import torch
from recon_bench import _build_model


def fit(config='data/MM_xor.xml', *, promotion=True, iterations=32, steps=1, backward=None):
    model, *_ = _build_model(str(config))
    owner = model._concept_owner()
    # Without promotion no conjunction of the two axes is nominated.
    owner._promotion_enabled = owner._promotion_enabled and promotion
    values = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]).unsqueeze(-1)
    target = torch.tensor([0.,1.,1.,0.])
    model.train()
    # The gate is a test of one moment, with no past: nothing is one step
    # back before each pass (the hard reset's own clearing; the hard reset
    # itself also commits admissions and rebuilds the optimizer, which a
    # fit must not do between its evaluations).
    for _ in range(owner.concept_mint_count):
        owner.clear_delay()
        model.forward(values)
    # The readings' end, before the fit: the lists that waited are selected
    # (the boundary's admissions, without the rest of the hard reset), and
    # then every list, as at the end of a wiring period, so that a concept
    # made before a later percept was admitted may read it.
    owner.admit_pending()
    owner.order_zero_wiring.select()
    # The readout, and the order-zero Sigma's entries.
    sigma = owner.install_order_zero()
    learned = [*model.outputSpace.field_readout.parameters(), sigma.value]
    # The stop on a change of the loss lies far below the square of the
    # answers' tolerance (1e-6), so a fit is not stopped while one answer
    # still stands a millionth off.
    optimizer = torch.optim.LBFGS(learned,
        max_iter=iterations,tolerance_grad=1e-10,tolerance_change=2.**-60)
    evaluations = [0]
    def loss():
        optimizer.zero_grad()
        owner.clear_delay()
        prediction = model.forward(values)[2].reshape(-1)
        error = (prediction-target).square().mean()
        error.backward() if backward is None else backward(model,optimizer,error)
        evaluations[0] += 1
        return error
    for _ in range(steps):
        optimizer.step(loss)
    model.eval()
    owner.clear_delay()
    understood = model.understand(values)
    prediction = understood.execution[2].reshape(-1)
    reconstructed, _ = model.reverseReconstruct(understood)
    torch.testing.assert_close(reconstructed,values,rtol=0,atol=1e-6)
    model.xor_evaluations = evaluations[0]
    return model, prediction, float((prediction-target).square().mean().detach())


def certificate(config='data/MM_xor.xml'):
    model, prediction, error = fit(config)
    assert error < 1e-6
    torch.testing.assert_close(prediction,torch.tensor([0.,1.,1.,0.]),rtol=0,atol=1e-6)
    owner = model._concept_owner()
    basic = owner.basic_percepts
    if basic.full:
        return full_certificate(model, prediction, error)
    conjunction, = basic.conjunctions
    members = basic.conjunctions[conjunction]
    assert len(members) == 2
    # The conjunction is over two places' rows.
    assert all(member in basic.place_rows for member in members)
    places = [owner.concept_of_basic_percept(member) for member in members]
    row = owner.concept_of_basic_percept(conjunction)
    rows = [*places,row]
    weights = model.outputSpace.field_readout.weight[0,torch.tensor(rows)*2]
    # Rule 53: the conjunction is a strict whole of its two places' rows,
    # so each place reads against where the other is present, and the
    # readout takes the conjunction with the sign opposite the two places'
    # (which is positive depends on the configuration).
    assert torch.sign(weights[0]) == torch.sign(weights[1]) != 0
    assert torch.sign(weights[2]) == -torch.sign(weights[0])
    against = model.outputSpace.field_readout.weight[0,torch.tensor(rows)*2+1]
    print(dict(answers=prediction.detach().tolist(),weights=weights.detach().tolist(),
        against=against.detach().tolist(),promoted_row=int(row),mse=error))
    return model,prediction,error


def full_certificate(model, prediction, error):
    """With basicFullMatrices MTM reserves the conjunction's row over the two
    places; every concept reads every row of the order-zero Sigma, every
    entry begun at the random start, and all are learned. Each place's concept has come to hold a learned
    entry on a row other than its own; the readout reads those concepts."""
    owner = model._concept_owner()
    basic = owner.basic_percepts
    sigma = owner.order_zero
    places = sorted(basic.place_rows)
    assert len(places) == 2
    assert list(basic.conjunctions.values()) == [tuple(places)]
    concepts = [owner.concept_of_basic_percept(place) for place in places]
    learned = {concept: {source: round(weight, 4)
                         for source, weight in sigma.entries(concept) if source != place}
               for concept, place in zip(concepts, places)}
    assert all(any(abs(w) > 1e-3 for w in held.values()) for held in learned.values())
    print(dict(answers=prediction.detach().tolist(), learned=learned, mse=error,
               evaluations=getattr(model, 'xor_evaluations', None)))
    return model, prediction, error
