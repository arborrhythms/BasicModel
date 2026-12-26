"""Unseeded convex readout certificates on the model's numeric field."""
import torch
from recon_bench import _build_model


def linear_readout(config):
    """``config`` with a linear readout, one weight on each concept's value,
    and an order above zero for what no sum of the inputs gives (Alec,
    2026-12-25: "Using the output network to satisfy XOR does not test
    cognition itself, so let's create an output option that is simply
    linear (which will force xor to be learned in the right place)")."""
    import tempfile
    import xml.etree.ElementTree as ET
    from pathlib import Path
    tree = ET.parse(config)
    root = tree.getroot()
    output = root.find('OutputSpace')
    (output.find('readout') if output.find('readout') is not None
     else ET.SubElement(output, 'readout')).text = 'linear'
    layers = root.find('architecture/conceptLayers')
    layers.text = str(max(2, int(layers.text)))
    path = Path(tempfile.mkdtemp(prefix='numeric-xor-')) / Path(config).name
    tree.write(path)
    return path


def fit(config='data/MM_xor.xml', *, promotion=True, steps=4096, period=64, backward=None):
    model, *_ = _build_model(str(linear_readout(config)))
    owner = model._concept_owner()
    owner._promotion_enabled = owner._promotion_enabled and promotion
    values = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]).unsqueeze(-1)
    target = torch.tensor([0.,1.,1.,0.])
    model.train()
    # The gate is a test of one moment, with no past: nothing is one step
    # back before each pass (the hard reset's own clearing; the hard reset
    # itself also commits admissions and rebuilds the optimizer, which a
    # fit must not do between its evaluations).
    owner.clear_delay()
    model.forward(values)
    # The readings' end, before the fit: the lists that waited are selected
    # (the boundary's admissions, without the rest of the hard reset), and
    # then every list, as at the end of a wiring period, so that a concept
    # made before a later percept was admitted may read it.
    owner.admit_pending()
    sigma = owner.install_order_zero()
    # Existing sparse concepts may read other places. An unnamed place
    # is already accessible through the dense candidate weights.
    if owner.basic_full:
        places = sorted(owner.basic_percepts.place_rows)
        for place in places:
            row = owner.concept_of_basic_percept(place)
            if row is None:
                continue
            for other in places:
                if place != other:
                    sigma.state_input(row, other)
    sigma.select_stated()
    # The readout and the order-zero Sigma's entries are fitted together by
    # Adam at a constant step (Alec, 2026-12-01: "Adam, please"), at most
    # ``steps`` steps. Its small steps keep the Sigma's weights small, so W
    # stays well conditioned and the way back exact. After each step every
    # weight of the Sigma is back within its bounds (the step's projection);
    # every ``period`` steps a boundary selects the lists again, where a read
    # at zero is let go and proposed again on a side drawn anew
    # (``release_zeros``, ``draw_sides``). The fit ends once every answer is
    # within 2**-22 of its target.
    sigma = owner.install_order_zero()
    parameters = [*model.outputSpace.field_readout.parameters(), sigma.value]
    if getattr(sigma, 'candidate_weight', None) is not None:
        parameters.extend((sigma.candidate_weight, sigma.candidate_gain))
    if getattr(sigma, 'candidate_against', None) is not None:
        parameters.append(sigma.candidate_against)
    local = getattr(model, 'no_backprop', False)
    optimizer = model.getOptimizer(lr=1.) if local else torch.optim.Adam(parameters, lr=2.**-6)
    evaluations = 0
    while evaluations < steps:
        if local:
            optimizer.clear()
        else:
            optimizer.zero_grad()
        owner.clear_delay()
        prediction = model.forward(values)[2].reshape(-1)
        if float((prediction-target).abs().max().detach()) < 2.**-22:
            break
        error = (prediction-target).square().mean()
        if local:
            optimizer.numeric_target(target)
            optimizer.commit()
        else:
            error.backward() if backward is None else backward(model,optimizer,error)
            optimizer.step()
        evaluations += 1
        if evaluations % period == 0:
            sigma.select_stated(optimizer=optimizer)
    model.eval()
    owner.clear_delay()
    understood = model.understand(values)
    prediction = understood.execution[2].reshape(-1)
    reconstructed, _ = model.reverseReconstruct(understood)
    torch.testing.assert_close(reconstructed,values,rtol=0,atol=1e-6)
    model.xor_evaluations = evaluations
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


def carried(model):
    """How much of XOR's departure from a sum, f(0,0) - f(0,1) - f(1,0) +
    f(1,1), a linear readout takes from the concepts of order zero and from
    those above: each concept's own departure times its weight."""
    owner, readout = model._concept_owner(), model.outputSpace.field_readout
    values = torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]]).unsqueeze(-1)
    read = []
    hook = readout.register_forward_pre_hook(lambda _, args: read.append(args[0].detach()))
    try:
        model.eval()
        owner.clear_delay()
        model.understand(values)
    finally:
        hook.remove()
    lanes = read[-1].reshape(4, -1, 2)
    value = lanes[..., 0] - lanes[..., 1]
    share = (value[0] - value[1] - value[2] + value[3]) * readout.weights(lanes.size(1) > readout.capacity)[0]
    end = owner.order_slice(0)[1]
    return float(share[:end].sum()), float(share[end:].sum())


def full_certificate(model, prediction, error):
    """MTM observes the joint field. Both place concepts learn cross-place reads."""
    owner = model._concept_owner()
    basic = owner.basic_percepts
    sigma = owner.order_zero
    places = sorted(basic.place_rows)
    assert len(places) == 2
    concepts = [owner.concept_of_basic_percept(place) for place in places]
    # Implicit raising leaves the joint observation in MTM. The numeric
    # reader no longer mints a third percept from a repeated pair.
    assert not basic.conjunctions
    if all(concept is None for concept in concepts):
        # These places now occupy anonymous candidate seats. The fitted
        # solution must use both inputs together on a read-out seat, with
        # distinguishable responses, without naming either place in MTM.
        if model.outputSpace.field_readout.linear:
            # A linear readout only adds concepts' values (Alec, 2026-12-25:
            # "Using the output network to satisfy XOR does not test
            # cognition itself"). What no sum of the two inputs gives, the
            # -2 of 0 - 1 - 1 + 0, is then held by concepts, and by none of
            # order zero, which are sums of the places' values themselves.
            below, above = carried(model)
            assert abs(below) < 1e-3 and abs(above + 2) < 1e-3
        elif hasattr(sigma, 'full_start'):
            wp, wn = sigma._full_weights_lanes(places)
            assert torch.linalg.matrix_rank(torch.cat((wp, wn), 0).float()) == 2
            head = model.outputSpace.field_readout.weight.reshape(
                -1, model.outputSpace.field_readout.in_features // 2, 2)[
                :, sigma.full_start:sigma.full_start + sigma.n_candidates]
            reads = head.abs().amax((0, 2)) > 1e-3
            assert ((((wp + wn) > 1e-3).all(1)) & reads).any()
        else:
            weights = sigma.candidate_weight[:, places]
            assert torch.linalg.matrix_rank(weights.float()) == 2
            head = model.outputSpace.field_readout.anonymous.reshape(-1, len(weights), 2)
            reads = head.abs().amax((0, 2)) > 1e-3
            assert ((weights.abs() > 1e-3).all(1) & reads).any()
        assert not owner._concept_allocator.brought
        return model, prediction, error
    assert None not in concepts and len(set(concepts)) == 2
    joint = ('field', tuple(sorted((row, 0) for row in concepts)))
    candidate, = (entry for entry in owner.mtm.entries.values()
                  if entry.refinement.get('literal_key') == joint)
    assert set(candidate.support) == set(concepts)
    assert all(weight > 0 for weight in candidate.support.values())
    learned = {concept: {source: round(weight, 4)
                         for source, weight in sigma.entries(concept) if source in places and source != place}
               for concept, place in zip(concepts, places)}
    assert all(any(abs(w) > 1e-3 for w in held.values()) for held in learned.values())
    print(dict(answers=prediction.detach().tolist(), learned=learned, mse=error,
               evaluations=getattr(model, 'xor_evaluations', None)))
    return model, prediction, error
