"""Intensities in 0..1 at their input places, read as an image."""
from dataclasses import replace

import torch
from Understanding import ConceptualField


def intensities(numbers):
    """A reader's input as it is: each number an intensity from 0 to 1. A
    number below 0, above 1 or not a number is refused; numbers that are
    not in 0..1 are charted onto it before they are read (:func:`feeling`)."""
    if bool((torch.isnan(numbers) | (numbers < 0) | (numbers > 1)).any()):
        raise ValueError('a reader of intensities takes numbers from 0 to 1; '
                         'chart other numbers onto 0..1 (NumericPercepts.feeling) before they are read')
    return numbers


def feeling(numbers):
    """The logarithmic chart of numbers from zero to infinity onto 0..1, a
    step before a reader for numbers that are not intensities."""
    if bool((torch.isnan(numbers) | (numbers < 0)).any()):
        raise ValueError('numeric percepts require numbers from zero to infinity')
    # MPS has no float64; its native float32 chart still preserves the
    # certificate's unit values within the same reconstruction tolerance.
    precision = torch.float32 if numbers.device.type == 'mps' else torch.float64
    g = torch.log1p(numbers.to(precision))
    return torch.where(torch.isinf(g), 1., g/(1.+g)).to(numbers.dtype)


def number(values):
    values = values.to(torch.float32 if values.device.type == 'mps' else torch.float64)
    return torch.expm1(values/(1.-values))


class NumericPercepts:
    """The numeric stem: its input is an image, one intensity at each place
    of its box, read as an image's bank by the Pi over values."""
    def __init__(self, model, dimensions):
        self.model, self.dimensions = model, int(dimensions)

    def read(self, inputs):
        """Each place and the bracket over the input are readings. The input
        is an image's bank: each place whose intensity is above zero is an
        occurrence of the basic percept of intensity whose region holds it.
        A basic percept and its places are met, and each is nominated on the
        count that nominates a form and brings its concept then; so is each
        thing, adjacent atoms within the aperture, each an occurrence with a
        reading of its own (:meth:`BasicPercepts.BasicPercepts.with_things`);
        the promoted rows are read by the Pi over values, no value's row over
        more places than the aperture holds, and the order-zero Sigma reads
        them through the one Not on the current observation. The definitions above order zero are
        closed, and with the delay each concept's activation is kept for the
        step."""
        from FieldProjection import inventory, close
        from FamiliarTier import observe_intersection
        from Places import meet, nominate
        owner = self.model._concept_owner()
        raw = inputs.reshape(len(inputs), -1)
        values = intensities(raw if raw.is_floating_point() else raw.float())
        if values.shape[1] != self.dimensions:
            raise ValueError('numeric input disagrees with its declared dimensions')
        basic = owner.basic_percepts
        B, A = len(inputs), self.dimensions
        axes = torch.arange(A, device=values.device)
        places = self.model.where_registry.intervals('numeric', axes.expand(B, -1))
        percepts = basic.perceive_intensities(values)
        nominate(owner, percepts, 'value')
        bank = basic.value_bank(values, places, registry=self.model.where_registry,
                                when_encoding=self.model.when_encoding,
                                time=self.model.present())
        meet(owner, bank)
        # The things, runs of touching places, after the places are met.
        bank, things = basic.with_things(bank, percepts)
        nominate(owner, things, 'thing')
        nominated = sorted(basic.promoted_rows)
        bank = replace(bank, rows=tuple(nominated), codes=basic.bank_codes(nominated).to(values.device))
        self.model.perceptualSpace.set_sentence_bank(bank)
        presence = basic.read_bank(bank).values
        if self.model.training:
            # Record joint place support in MTM. Repetition alone does
            # not add a basic percept or promote a new concept.
            concepts = {index: owner.concept_of_basic_percept(row) for index, row in enumerate(nominated)
                        if row in basic.place_rows}
            promoting = owner._promotion_enabled and not getattr(owner, '_online_learning_frozen', False)
            place_of = {concept: nominated[index] for index, concept in concepts.items()
                        if concept is not None}
            for batch in range(B):
                lanes = [(concept, 0) for index, concept in concepts.items()
                         if concept is not None and float(presence[index, batch, A, 0].detach()) > 0]
                key = observe_intersection(owner, lanes, batch=batch)
                if key is not None and promoting:
                    entry = owner.mtm.entries[key]
                    if len(entry.readings) >= owner.concept_mint_count:
                        # Repeated joint support lets either place's concept learn to
                        # read the other places. The bounded Sigma chooses their
                        # weights and signs. No new percept or concept is minted.
                        for row in entry.support:
                            for other in entry.support:
                                if other != row:
                                    owner.add_concept_feature(row, 'bp', place_of[other])
                        # A cross-place read projected to zero is eligible
                        # again when its joint support recurs.
                        sigma = owner.order_zero
                        sigma.select_stated(rows=entry.support, optimizer=getattr(self.model, '_optimizer', None))
                owner.mtm.close(None, stream=batch, references=getattr(owner, '_field_activated_references', {}).get(batch, ()))
        rows = inventory(owner)
        lanes, inputs = presence, nominated
        if owner.percept_delay:
            # Keep the observation for subsequent thought.
            lanes, inputs = owner.delayed_percepts(presence, nominated, present_only=True)
        evidence = owner.order_zero_field(lanes, inputs, rows)
        # Each concept's sum before the chart, for the way back.
        sigma = owner.install_order_zero()
        if sigma.negation.scale:
            sums = sigma.sums(lanes[..., 0], inputs, rows, presence=True)
        else:
            presence_lanes = torch.stack((lanes[..., 0], torch.zeros_like(lanes[..., 0])), -1)
            sums = sigma.sums(presence_lanes, inputs, rows, piles=True)
        evidence = close(owner, rows, evidence, (presence, nominated), present_only=True)
        if owner.percept_delay:
            owner.keep_concept_activations(evidence, torch.as_tensor(rows, dtype=torch.long, device=evidence.device))
        ids = torch.tensor([owner.concept_id_at_row(row) for row in rows], device=values.device)
        when = torch.full_like(bank.where, self.model.present())
        return ConceptualField(ids, evidence, bank.where, when, percepts, sums=sums)

    def reverse(self, field):
        """The way back from what is read for: each basic percept's row
        that a concept of order zero of the field reads, by the Sigma's own
        way back (:meth:`Layers.SelectedSigma.reverse`, the chart undone
        and the weights inverted) from the concepts' values (for less
        against) at each reading, kept within 0 to 1; where a value is the
        chart of the sum the Sigma read (``field.sums``), that sum, which the
        chart's inverse cannot give back near one; at each place, the
        centroid of a percept of intensity times that degree, the greatest
        over the percepts. A row reads for only inside its region, so one
        is read for at a place. A thing's row gives its parts back in their
        order at their places, each its centroid times its degree
        (:meth:`BasicPercepts.BasicPercepts.thing_back`); where a thing's
        and a pixel's both give a place back, the lesser."""
        from Layers import clamp_activation
        owner = self.model._concept_owner()
        basic = owner.basic_percepts
        A = self.dimensions
        evidence = field.evidence
        values = evidence.new_zeros(evidence.shape[1], A, dtype=basic.value_codes.dtype)
        sigma = getattr(owner, 'order_zero', None)
        if sigma is not None and sigma.nnz:
            # The field's concepts of order zero, the Sigma's outputs, at their rows.
            rows = torch.tensor([-1 if row is None else int(row) for row in
                                 (owner._concept_row_of(int(cid)) for cid in field.concept_ids.tolist())],
                                dtype=torch.long, device=evidence.device)
            mine = (rows >= 0) & (rows < sigma.nOutput)
            y = evidence.new_zeros(sigma.nOutput, *evidence.shape[1:3]).index_copy(
                0, rows[mine], (evidence[..., 0] - evidence[..., 1])[mine])
            if sigma.negation.scale:
                a = y.new_zeros(y.shape).index_copy(0, rows[mine], sigma.negation.unchart(
                    evidence[mine], nonlinear=sigma.nonlinear))
                if field.sums is not None and sigma.nonlinear:
                    sums = y.new_zeros(y.shape).index_copy(0, rows[mine], field.sums.to(y)[mine])
                    a = torch.where(torch.tanh(sums) == y, sums, a)
            else:
                from Layers import bounded_atanh, EPS_LOG
                lanes = bounded_atanh(evidence[mine], EPS_LOG)
                if field.sums is not None:
                    # Closure can alter just one lane. Keep the original
                    # unsaturated sum on every lane that was unchanged.
                    sums = field.sums.to(evidence)[mine]
                    lanes = torch.where(sums.tanh() == evidence[mine], sums, lanes)
                a = evidence.new_zeros(sigma.nOutput, *evidence.shape[1:]).index_copy(0, rows[mine], lanes)
            # The basic percepts the Sigma reads: each of intensity, then each
            # thing; a row that holds no basic percept (not admitted, or with
            # no occurrence) is neither a value nor a thing.
            width = min(int(basic.capacity), len(basic.index))
            _, inputs, _ = sigma.entries_read()
            read = [p for p in sorted(set(inputs[(inputs >= 0) & (inputs < width)].tolist()))
                    if basic.occurrences[p] is not None]
            felt = [p for p in read if basic.is_value(p)]
            things = [p for p in read if p in basic.things]
            if felt or things:
                from Salience import past
                descend = sigma.back_rows if sigma.negation.scale else sigma.back_presence
                known = past(owner, y, present_only=True)
                degree = clamp_activation(descend(a.to(sigma.value), felt + things, known), 0., 1.)
                by_pixels = torch.zeros_like(values, dtype=torch.bool)
                if felt:
                    by_pixels = (degree[:len(felt), :, :A] > 0).any(0)
                    codes = basic.felt(felt).to(degree)
                    values = (degree[:len(felt), :, :A] * codes[:, None, None]).amax(0).to(values)
                if things:
                    registry = self.model.where_registry
                    lo, hi = registry.slices['numeric']
                    back, given = basic.thing_back(things, degree[len(felt):].to(values), field.where, registry, lo, hi)
                    back = back.to(values)
                    values = basic.reconstruct_place(values, by_pixels, back, given)
        return values.to(field.evidence).reshape(len(values), *self.model.inputSpace.inputShape)

    def forward(self, inputs):
        from Spaces import SubSpace
        from FieldProjection import key
        # The numeric stem bypasses InputSpace's word staging, which normally
        # establishes the active batch for the common answer/thought owner.
        self.model.symbolSpace.ensure_microbatch(len(inputs), 1)
        field = self.read(inputs)
        from IntuitionField import open_field
        bracket = torch.stack((field.where[..., 0].amin(1), field.where[..., 1].amax(1)), -1)
        field = open_field(self.model, field, bracket=bracket)
        owner = self.model._concept_owner()
        point = key(owner, field, order=0)
        carrier = SubSpace.from_tensor(point, inputShape=point.shape[1:], outputShape=point.shape[1:],
                                      nInputDim=point.shape[-1], nOutputDim=point.shape[-1])
        carrier._concept_ids, carrier._concept_activations = field.concept_ids, field.evidence
        self.model._combine_last_cs_sub = carrier
        self.model._numeric_field = field
        output = self.model.outputSpace.read_field(field, owner)
        return inputs, point, output, 0
