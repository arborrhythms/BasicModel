"""Unseeded exclusive-or certificates on the model's numeric field, learned
through order one and its Not.

A concept of order zero is a value from 0 to 1 and nothing tells against
it, so the exclusive-or of the two places is not a concept of order zero. It
is read one order up: a concept of order one states the concepts of order
zero that the two places and their conjunction brought, and reads each
through its symbol's Not. The answer is the readout of that concept alone.
Every weight, every Not and the readout are learned together by optimizer
steps from their starts; none is written by hand and no seed is set."""
import torch
from recon_bench import _build_model

#: The name of the concept of order one that is taught the exclusive-or.
XOR_CONCEPT = 70001

#: Adam's rate and its steps (hand-set, powers of two).
RATE = 2. ** -4
STEPS = 1 << 10


def _brought(owner):
    """The concepts of order zero that the places brought, then their
    conjunction's where one is nominated."""
    basic = owner.basic_percepts
    rows = sorted(basic.place_rows) + list(basic.conjunctions)
    return [owner.concept_of_basic_percept(row) for row in rows]


def xor_concept(model, values, *, promotion=True):
    """After the presentations, a concept of order one stated on the
    concepts of order zero of the two places and of their conjunction (each
    statement gives neither a weight nor a side). With ``promotion`` the
    presentations go on until MTM has nominated the conjunction, at most
    four times the mint count. Returns its row and the rows it states."""
    from order_fixtures import force_order
    owner = model._concept_owner()
    presented = 0
    while promotion and not owner.basic_percepts.conjunctions and presented < 4 * owner.concept_mint_count:
        model.forward(values)
        presented += 1
    rows = _brought(owner)
    force_order(owner, XOR_CONCEPT, 1)
    row = owner._csw_concept_row(1, XOR_CONCEPT)
    for member in rows:
        owner.add_concept_edge(row, member)
    return row, rows


def readout_of(model, row):
    """The readout's parameters, its gradient kept on the two lanes of
    concept ``row`` alone, so that the answer is that concept's."""
    readout = model.outputSpace.field_readout
    mask = torch.zeros_like(readout.weight)
    mask[:, 2 * row:2 * row + 2] = 1.
    readout.weight.register_hook(lambda grad: grad * mask)
    return list(readout.parameters())


def fit(config='data/MM_xor.xml', *, promotion=True, steps=STEPS, backward=None):
    model, *_ = _build_model(str(config))
    owner = model._concept_owner()
    # Without promotion no conjunction of the two axes is nominated.
    owner._promotion_enabled = owner._promotion_enabled and promotion
    values = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]).unsqueeze(-1)
    target = torch.tensor([0.,1.,1.,0.])
    model.train()
    for _ in range(owner.concept_mint_count):
        model.forward(values)
    row, members = xor_concept(model, values, promotion=promotion)
    store = owner._concept_allocator.layer(0)
    _, sigma, _ = store.sigma_of(row)
    # The readout of the concept of order one, the order-zero Sigma, the
    # Sigma of order one and the Not.
    learned = [*readout_of(model, row), owner.install_order_zero().value, sigma.value, store.not_layer.value]
    optimizer = torch.optim.Adam(learned, lr=RATE)
    evaluations, losses = [0], []
    def loss():
        optimizer.zero_grad()
        prediction = model.forward(values)[2].reshape(-1)
        error = (prediction-target).square().mean()
        error.backward() if backward is None else backward(model,optimizer,error)
        evaluations[0] += 1
        return error
    for step in range(steps):
        losses.append(float(optimizer.step(loss).detach()))
    model.eval()
    understood = model.understand(values)
    prediction = understood.execution[2].reshape(-1)
    reconstructed, _ = model.reverseReconstruct(understood)
    model.xor_evaluations = evaluations[0]
    model.xor_row, model.xor_members = row, members
    model.xor_losses = losses
    model.xor_reconstruction = float((reconstructed-values).abs().max())
    print(dict(answers=prediction.detach().tolist(), losses=losses[::max(1, steps // 8)] + losses[-1:],
               order_one=order_one_report(model), reconstruction_error=model.xor_reconstruction))
    torch.testing.assert_close(reconstructed,values,rtol=0,atol=1e-6)
    return model, prediction, float((prediction-target).square().mean().detach())


def order_one_report(model):
    """The concept of order one's entries: for each concept of order zero it
    states, its weight and its symbol's Not number."""
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    _, sigma, local = store.sigma_of(model.xor_row)
    nots = store.not_layer.value.detach()
    found = {}
    with torch.no_grad():
        for symbol in store.stated[model.xor_row].tolist():
            if symbol < 0:
                continue
            column = int(store.owners[symbol])
            found[store.column_row(column)] = dict(weight=round(float(sigma.entry([local], [column])[0]), 4),
                                                   not_number=round(float(nots[symbol]), 4))
    return found


def certificate(config='data/MM_xor.xml'):
    model, prediction, error = fit(config)
    assert error < 1e-6
    torch.testing.assert_close(prediction,torch.tensor([0.,1.,1.,0.]),rtol=0,atol=1e-6)
    owner = model._concept_owner()
    basic = owner.basic_percepts
    conjunction, = basic.conjunctions
    members = basic.conjunctions[conjunction]
    assert len(members) == 2
    # The conjunction is over two places' rows.
    assert all(member in basic.place_rows for member in members)
    # The concept of order one reads the places' concepts plain and the
    # conjunction's through a Not below zero, each weight above zero.
    report = order_one_report(model)
    denied = report[owner.concept_of_basic_percept(conjunction)]
    assert denied['not_number'] < 0 and denied['weight'] > 0
    assert all(report[owner.concept_of_basic_percept(member)]['not_number'] >= 0 for member in members)
    print(dict(answers=prediction.detach().tolist(), order_one=report, mse=error,
               evaluations=model.xor_evaluations))
    return model,prediction,error
