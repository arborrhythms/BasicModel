"""Attention requests concepts from the open field, the preceding look and
the state of the parse.

With the unit delay (``architecture.perceptDelay``) the preceding look is
read from the trace, what the cycle of each look leaves (:func:`prime`;
plan §9.5). The state of the parse is the whole STM stack, as it stands
after the last look's shift and reduces (plan §9.6, 1)."""
import torch
from torch import nn
from torch.nn import functional as F


class RequestRead(nn.Module):
    """The request's read over two fields, one availability flag, the last
    look's place and the STM stack. Where the reading ends is not read here:
    it is the compose loop's choice of ``done`` (:meth:`Language.choose_look`).

    ``stack`` is ``(capacity, width)``, the STM's entries and the width of
    an entry's value; the stack is read through ``stack_weight``
    (:meth:`Memory.STMChunks.request_view`), which starts at zero, so that
    at the start the request is what it is without the stack."""

    def __init__(self, rows, width, device=None, stack=(0, 0)):
        super().__init__()
        from Memory import STMChunks
        self.rows = int(rows)
        self.stack = (int(stack[0]), int(stack[1]))
        given = 4 * self.rows + 1
        self.first = nn.Linear(given, int(width), device=device)
        self.ask = nn.Linear(int(width), self.rows, device=device)
        from BasicPercepts import WHERE_WIRES, WHEN_WIRES
        # Two native place codes and the present.
        self.state_weight = nn.Parameter(self.first.weight.new_zeros(int(width), 2 * WHERE_WIRES + WHEN_WIRES))
        # The whole STM stack: each entry's value and scalars, and the depth.
        self.stack_weight = nn.Parameter(self.first.weight.new_zeros(int(width), STMChunks.request_width(*self.stack)))
        self.where = nn.Linear(int(width), WHERE_WIRES, device=device)
        self.where_end = nn.Linear(int(width), WHERE_WIRES, device=device)
        self.when = nn.Linear(int(width), WHEN_WIRES, device=device)
        for top in (self.ask, self.where, self.where_end, self.when):
            nn.init.zeros_(top.weight)
            nn.init.zeros_(top.bias)

    def given(self, opened, memory, found):
        return torch.cat((opened.flatten(1), memory.flatten(1), found[:, None].to(opened)), -1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A checkpoint made before the read took the stack has no
        # ``stack_weight``: it is read at zero, as it starts.
        state_dict.setdefault(prefix + 'stack_weight', torch.zeros_like(self.stack_weight))
        for name, value in self.when.named_parameters():
            state_dict.setdefault(prefix + 'when.' + name, torch.zeros_like(value))
        # A saved read's stop weights are ignored: the read has no stop.
        for name in ('stop.weight', 'stop.bias'):
            state_dict.pop(prefix + name, None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def units(self, x, state=None, stack=None):
        """The read's units from ``x`` (:meth:`given`), the last look's place
        ``state`` and the STM ``stack``, a state tuple
        (:class:`Memory.STMChunks`) as the parse holds it."""
        hidden = self.first(x)
        if state is not None:
            hidden = hidden + F.linear(state.to(hidden), self.state_weight)
        if stack is not None and self.stack_weight.shape[1]:
            from Memory import STMChunks
            hidden = hidden + F.linear(STMChunks.request_view(stack).to(hidden), self.stack_weight)
        return F.relu(hidden)

    def request(self, h):
        """The request ``[V, B, 2]``: asked for by the logistic of its read,
        asked against by nothing."""
        asked = torch.sigmoid(self.ask(h)).transpose(0, 1)
        return torch.stack((asked, torch.zeros_like(asked)), -1)

    def forward(self, units):
        """One query over concept evidence and the native location band."""
        location = torch.cat((self.where(units), self.where_end(units), self.when(units)), dim=-1).T
        return torch.cat((self.request(units), torch.stack((location, torch.zeros_like(location)), -1)))


def install(model):
    """The read of ``attend``, where the model reads by looks; and the mask
    input's tolerance."""
    from util import TheXMLConfig
    from AttentionObjective import tolerate_heterogeneity
    model.het_tolerance = float(TheXMLConfig.get('architecture.hetTolerance', default=1.))
    tolerate_heterogeneity(torch.zeros(1, 2), model.het_tolerance)
    model.request_read = None
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None or not hasattr(owner, 'similarity_codebook') or not model.attention_budget:
        return
    width = int(TheXMLConfig.get('architecture.requestReadWidth'))
    device = owner.similarity_codebook.W.device
    # The read's start is drawn from its own fork, so that installing it
    # moves no other draw of the model.
    stm = model.conceptualSpace.stm
    with torch.random.fork_rng(devices=[]):
        model.request_read = RequestRead(int(owner.nVectors), width, device='cpu',
                                         stack=(stm.capacity, stm.concept_dim)).to(device)
    with torch.no_grad():
        model.request_read.ask.bias.fill_(float(TheXMLConfig.get('architecture.requestReadStart')))


def place_axes(bank):
    """Normalize start coordinates across the page and ends among parts sharing a start."""
    if bank.registry is None or not bank.span.shape[1]:
        return None
    spans_obs, spans_where = bank.span, bank.where
    def endpoints(spans):
        start, stop = spans.unbind(-1)
        places = torch.stack((start, torch.maximum(start, stop - 1)), -1)
        return bank.registry.band(places).detach().unbind(-2)
    def normalize(value, live):
        center = (value * live[..., None]).sum(1, keepdim=True) / live.sum(1)[:, None, None].clamp_min(1)
        scale = ((value - center) * live[..., None]).abs().amax(1, keepdim=True)
        return center, scale.clamp_min(torch.finfo(value.dtype).eps)
    first, last = endpoints(spans_obs)
    live = (spans_obs[..., 1] > spans_obs[..., 0]) & (bank.activity > 0)
    center, scale = normalize(first, live)
    def basis(spans, first, last, live):
        # Alternatives at this byte share the positional log weight. Their
        # end coordinates distinguish extents without rewarding the position twice.
        start = spans[..., 0]
        # Compress physical addresses to positions in this bank. A scene
        # or memory range can start well beyond the length of the page.
        ordered = start.sort(dim=1).values.contiguous()
        index = torch.searchsorted(ordered, start.contiguous())[..., None]
        count = last.new_zeros(*start.shape, 1)
        count = count.scatter_add(1, index, live[..., None].to(count))
        index = index.expand_as(last)
        total = torch.zeros_like(count.expand(-1, -1, last.shape[-1])).scatter_add(
            1, index, last * live[..., None])
        relative = last - (total / count.clamp_min(1)).gather(1, index)
        return (torch.where(live[..., None], (first - center) / scale, 0.),
                torch.where(live[..., None], relative / scale, 0.))
    obs_start, obs_end = basis(spans_obs, first, last, live)
    first, last = endpoints(spans_where)
    read_start, read_end = basis(spans_where, first, last, spans_where[..., 1] > spans_where[..., 0])
    return (obs_start, obs_end), (read_start, read_end)


def prepare_place_axes(bank):
    """Hold the sentence's request-independent position and extent axes before its first round."""
    if bank.place_axes is None:
        object.__setattr__(bank, 'place_axes', place_axes(bank))


def spatial_match(bank, direction, *, readings=None, choose_extent=True):
    """Apply the request to observed parts, or to the first requested reading spans."""
    from BasicPercepts import WHERE_WIRES, when_of
    size = bank.span.shape[1] if readings is None else readings
    score = direction.new_zeros((len(direction), size))
    if not direction.shape[-1]:
        return score
    position, extent = direction[:, :2 * WHERE_WIRES].split(WHERE_WIRES, -1)
    axes = bank.place_axes if bank.place_axes is not None else place_axes(bank)
    if axes is not None:
        start, end = axes[0 if readings is None else 1]
        score = (start[:, :size] * position[:, None]).sum(-1)
        if choose_extent:
            score = score + (end[:, :size] * extent[:, None]).sum(-1)
    time = direction[:, 2 * WHERE_WIRES:]
    if time.shape[-1] and getattr(bank, 'table', None) is not None:
        band = when_of(bank.table, bank.width)[..., 0] if readings is None else bank.when_band
        if band is not None:
            score = score + (band[:, :size].to(time) * time[:, None]).sum(-1)
    return score


def lit_symbols(owner, field):
    """The activations over symbols as the chooser reads them, by index:
    of a field ``[B, V, 2]`` (each symbol's two lanes), the
    ``attendedPercepts`` most active symbols' codes ``[B, K, Dc]`` (the
    codebook's rows, read by index and detached) and their lanes ``[B, K,
    2]``, zero where a symbol is not lit. None where there is no field or no
    codebook."""
    codebook = getattr(owner, 'similarity_codebook', None)
    if field is None or codebook is None or getattr(codebook, 'W', None) is None:
        return None
    from BasicPercepts import attended_capacity
    lanes = field.detach()
    K = min(attended_capacity(), lanes.shape[1])
    strength, rows = lanes.amax(-1).topk(K, -1)
    lit = strength > 0
    with torch.no_grad():
        codes = codebook.lookup_rows(rows.flatten(), streams=True).reshape(*rows.shape, -1)
    lanes = lanes.gather(1, rows[..., None].expand(-1, -1, 2)) * lit[..., None]
    return codes * lit[..., None], lanes


def field_symbols(model):
    """:func:`lit_symbols` of the field's activation as the sentence's looks
    left it (``Looks.end``), None where no look has set it."""
    observation = getattr(getattr(getattr(model, 'conceptualSpace', None), 'stm', None), 'model_state', None)
    field = getattr(observation, 'field_activation', None)
    return None if field is None else lit_symbols(model._concept_owner(), field)


def at_rows(rows, field, V, B, index=None, *, detach=True):
    """A field's concepts at their inventory rows ``rows`` (``[S]`` or ``[S,
    B]``), ``[B, V, 2]``: each concept's greatest reading on each lane, in 0
    to 1. Motor preparation keeps the gradient to the field."""
    evidence = (field.evidence.detach() if detach else field.evidence)[:, :B]                                 # [S, B, W, 2]
    S = evidence.shape[0]
    rows = rows[:, None].expand(S, B) if rows.ndim == 1 else rows[:, :B]
    if index is None:
        value = evidence.amax(2).clamp(0., 1.)
    else:
        batch = torch.arange(B, device=index.device)
        value = evidence[:, batch, index.clamp_min(0)].clamp(0., 1.) * (index >= 0)[None, :, None]
    index = torch.where(rows >= 0, rows, V)[..., None].expand(-1, -1, 2)
    held = value.new_zeros(V + 1, B, 2).scatter_reduce(0, index, value, 'amax')[:V]
    return held.transpose(0, 1)


def spread_once(owner, held, graph=None):
    """The last look's field ``[B, V, 2]`` spread once (up then down on the
    structure, :func:`ConceptSpread.spread`), joined with what it held as
    the product on complements; detached."""
    from ConceptSpread import spread, union
    observed = held.transpose(0, 1)
    value, _ = spread(owner, observed, structure_=graph, native=True)
    return union(observed, value[:len(observed)]).transpose(0, 1).detach()



def prime(model, owner, observed, before=None, rows=None, asked=None, *, graph=None):
    """The cycle of one look (Alec, 2026-11-27; plan §9.5): "it is modified
    by expect() on the way up, and modified by attend() on the way down
    (unless attention is fully open, since attention is a mask). Then
    delayed". One traversal of the structure (:func:`ConceptSpread._flow`,
    a fan up and a share down over the Pi and the Sigma of every
    order):

    1. the delayed set, decayed: ``before`` ``[B, V, 2]``, what was kept at
       the last look, reduced by the conceptual space's decay of priming
       (``architecture.primingDecay``, the share kept);
    2. up, met by expectation: the look's field ``observed`` ``[B, V, 2]``
       rises through the structure, and at each concept, of every order,
       what rises is weighed against the delayed set there by
       :func:`Expectation.gain_field` at the strength of the field reads
       (``symbolExpectationGain``): what was expected is damped and what is
       new keeps its weight; it is joined with the delayed set, which rises
       with it;
    3. down, masked by attention: what descends to each concept is
       multiplied by ``asked`` ``[B, V, 2]``, ``attend``'s prediction at the
       look carried down to the concepts (:func:`Salience.concepts_asked`),
       its greater lane, in [0, 1]; with no ``asked`` (the opening,
       attention fully open) nothing is masked;
    4. delayed: what the traversal leaves at the concepts, what rose there
       joined with what descended, as the product on complements, is the
       trace, kept for the next look. The priming is that traversal.

    With no delayed set, the strength at zero and nothing masked it is the
    field spread once (:func:`spread_once`). Where ``rows`` ``[B]`` is false
    the trace is ``before``, unchanged. Returns the trace ``[B, V, 2]``,
    detached: expectation is never evidence."""
    from ConceptSpread import _flow, structure, union
    from Expectation import gain_field
    strength = float(getattr(model, 'word_expectation_gain', 0.))
    epsilon = float(getattr(model, 'expectation_epsilon', 1e-6))
    saturation = str(getattr(model, 'expectation_saturation', 'clip'))
    V = observed.shape[1]
    field = observed.detach().clamp(0., 1.).transpose(0, 1)                    # [V, B, 2]
    delayed = (torch.zeros_like(field) if before is None else
               float(getattr(owner, '_priming_decay', .9)) * before.detach().clamp(0., 1.).transpose(0, 1))

    def rise(source, up):
        new = union(source, up)
        head = gain_field(new[:V], delayed, strength=strength, epsilon=epsilon, saturation=saturation)
        return torch.cat((union(delayed, head.content), new[V:]))
    graph = structure(owner, field.device) if graph is None else graph
    mask = None
    if asked is not None:
        mask = field.new_ones(graph.size, field.shape[1], 1)
        mask[:V] = asked.detach().clamp(0., 1.).amax(-1, keepdim=True).transpose(0, 1)
    with torch.no_grad():
        source, up, down, _, _ = _flow(graph, field, None, 4 * (len(owner._order_caps()) + 1),
                                       native=True, rise=rise, mask=mask)
        trace = union(rise(source, up)[:V], down[:V]).transpose(0, 1).detach()
    if rows is not None:
        trace = torch.where(rows[:, None, None], trace, before)
    return trace
