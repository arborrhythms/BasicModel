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
        The native value, place and shape rows participate immediately.
        The Pi over values reads these rows within the aperture, and the
        order-zero Sigma receives their presence without any nomination.
        """
        from FieldProjection import inventory, close
        from Places import meet, register_percepts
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
        register_percepts(basic, percepts)
        bank = basic.value_bank(values, places, registry=self.model.where_registry,
                                when_encoding=self.model.when_encoding,
                                time=self.model.present())
        meet(owner, bank)
        # The things, runs of touching places, after the places are met.
        bank, things = basic.with_things(bank, percepts)
        register_percepts(basic, things)
        sensory = sorted(basic.sensory_rows())
        bank = replace(bank, rows=tuple(sensory), codes=basic.bank_codes(sensory).to(values.device))
        self.model.perceptualSpace.set_sentence_bank(bank)
        perception = basic.read_bank(bank)
        object.__setattr__(owner, '_percept_field', perception)
        presence = perception.values
        rows = inventory(owner)
        lanes, inputs = presence, sensory
        if owner.percept_delay:
            # Keep the observation for subsequent thought.
            lanes, inputs = owner.delayed_percepts(presence, sensory, present_only=True)
        evidence = owner.order_zero_field(lanes, inputs, rows)
        # Each concept's sum before the chart, for the way back.
        sigma = owner.install_order_zero()
        if sigma.negation.scale:
            sums = sigma.sums(lanes[..., 0], inputs, rows, presence=True)
        else:
            presence_lanes = torch.stack((lanes[..., 0], torch.zeros_like(lanes[..., 0])), -1)
            sums = sigma.sums(presence_lanes, inputs, rows, piles=True)
        evidence = close(owner, rows, evidence, (presence, sensory), present_only=True)
        if getattr(self.model.outputSpace.field_readout, 'linear', False):
            # A linear readout has no product of its own: the orders above
            # zero read the numeric field too. The lanes readout keeps the
            # field it was certified on.
            evidence = self._ascend(owner, rows, evidence)
        if owner.percept_delay:
            owner.keep_concept_activations(evidence, torch.as_tensor(rows, dtype=torch.long, device=evidence.device))
        ids = torch.tensor([owner.concept_id_at_row(row) for row in rows], dtype=torch.long, device=values.device)
        read = torch.tensor(self._rows_read(basic), dtype=torch.long, device=values.device)
        return ConceptualField(ids, evidence, bank.where, bank.when, percepts, sums=sums, sensory=read)

    @staticmethod
    def _ascend(owner, rows, evidence):
        """Read the orders above zero at their seats, as a sentence's opening
        does. Closure alone follows stated definitions, so without this a
        numeric model's higher receptive fields would never see a reading."""
        if not len(owner._concept_allocator.layer(0).orders):
            return evidence
        ends = [owner.order_slice(k)[1] for k in range(len(owner._order_caps()))]
        starts = [0, *(sum(row < end for row in rows) for end in ends)]
        caps = tuple(hi - lo for lo, hi in zip(starts, starts[1:]))
        seats = torch.as_tensor(rows, dtype=torch.long, device=evidence.device)
        owner.__dict__['_numeric_columns'] = columns = []
        try:
            above, _, _ = owner._compose_at_rows(evidence[:caps[0]], caps, seats, packed=True)
        finally:
            del owner.__dict__['_numeric_columns']
        owner.__dict__['_numeric_reads'] = columns
        return torch.cat((evidence[:caps[0]], torch.maximum(evidence, above.to(evidence))[caps[0]:]))

    @staticmethod
    def _rows_read(basic):
        """The basic percepts the Sigma reads: each of intensity, then each
        thing; a row that holds no basic percept (not admitted, or with no
        occurrence) is neither a value nor a thing."""
        width = min(int(basic.capacity), len(basic.index))
        return [p for p in sorted(basic.sensory_rows()) if p < width and basic.occurrences[p] is not None]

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
        if sigma is not None and (sigma.nnz or hasattr(sigma, 'full_start')):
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
                # The chart undone is the one the Sigma read through
                # (``Negation.from_sums``): a normalized Sigma is linear,
                # held within 0 to 1, and its lanes are its sums already.
                linear = getattr(sigma.negation, 'column_normalized', False)
                lanes = evidence[mine] if linear else bounded_atanh(evidence[mine], EPS_LOG)
                if field.sums is not None:
                    # Closure can alter just one lane. Keep the original
                    # unsaturated sum on every lane that was unchanged.
                    sums = field.sums.to(evidence)[mine]
                    lanes = torch.where(sigma.negation.from_sums(sums) == evidence[mine], sums, lanes)
                a = evidence.new_zeros(sigma.nOutput, *evidence.shape[1:]).index_copy(0, rows[mine], lanes)
            # The rows the field's own read went down from; a percept admitted
            # since was not part of it.
            read = (self._rows_read(basic) if field.sensory is None
                    else [int(p) for p in field.sensory.tolist()])
        else:
            read = []
        if read:
            felt = [p for p in read if basic.is_value(p)]
            things = [p for p in read if p in basic.things]
            if felt or things:
                from Salience import past
                descend = sigma.back_rows if sigma.negation.scale else sigma.back_presence
                # Place and thing inputs contribute to the same sum. Solve
                # jointly on the native bracket before selecting values.
                support = None
                if hasattr(sigma, 'full_start'):
                    support = torch.ones(*field.where.shape[:2], len(read), device=y.device, dtype=torch.bool)
                    index = {p:i for i,p in enumerate(read)}
                    places = [p for p in read if p in basic.place_rows]
                    if places:
                        registry = self.model.where_registry
                        wires = torch.stack([basic.place_rows[p][0] for p in places])
                        address = registry.decode(wires.to(registry.grid)).to(field.where)
                        support[..., [index[p] for p in places]] = ((field.where[..., :1] <= address)
                                                                  & (address < field.where[..., 1:]))
                    if things:
                        support[:, :A, [index[p] for p in things]] = False
                        support[:, A + 1:] = False
                        support[:, A + 1:, [index[p] for p in things]] = True
                options = {} if support is None else dict(support=support)
                all_rows = descend(a.to(sigma.value), read, past(owner, y, present_only=True), **options)
                recovered = all_rows[[read.index(p) for p in felt + things]]
                degree = clamp_activation(recovered, 0., 1.)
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
