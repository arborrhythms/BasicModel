"""The encoding Attention, ``look`` and ``act`` share, and ``look``'s own
network, which forms the request.

Each round the cognitive state and STM are encoded once
(:class:`SharedEncoding`): the summaries of the current field and of the
trace, proprioception's rows, and the working tree. With
the unit delay (``architecture.perceptDelay``) the trace is what the cycle
of each look leaves (:func:`prime`; plan §9.5). ``look`` reads the encoding and
forms the whole request (:class:`LookNetwork`)."""
import weakref
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F


# At the BasicModel width this bounds a converted codebook tile to ~2 MiB
# on small tables while capping larger banks at 8M elements (~16 MiB).
_PROJECTION_TILE_ELEMENTS = 1 << 20


def _tile_rows(weights):
    target_elems = max(_PROJECTION_TILE_ELEMENTS, min(weights.numel() // 8, 8 << 20))
    return max(1, target_elems // max(1, weights.shape[1]))


class _TiledCentroid(torch.autograd.Function):
    """Read native codebook rows without saving a second, bf16 codebook.
    The codebook is written in place while a sentence is read, so it is
    not pinned for the backward: the way back reads the codebook as it
    then stands, as :class:`_CodebookNormalizedLinear` does."""

    @staticmethod
    def forward(ctx, evidence, weights):
        ctx.weights = weights.detach()
        ctx.input_dtype = evidence.dtype
        tile = _tile_rows(weights)
        scaled = evidence.to(torch.bfloat16)
        total = evidence.new_zeros((evidence.shape[0], weights.shape[1]), dtype=torch.float32)
        for start in range(0, weights.shape[0], tile):
            bank = weights[start:start + tile].to(torch.bfloat16)
            total = total + (scaled[:, start:start + tile] @ bank).float()
            del bank  # release before casting the next tile
        return total.to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad):
        if not ctx.needs_input_grad[0]:
            return None, None
        weights = ctx.weights
        tile = _tile_rows(weights)
        pieces = [grad @ rows.to(torch.bfloat16).T for rows in weights.split(tile)]
        return torch.cat(pieces, dim=1).to(ctx.input_dtype), None


def _is_bf16_compute(tensor):
    device = tensor.device.type
    return (torch.get_autocast_dtype(device) == torch.bfloat16
            if torch.is_autocast_enabled(device) else tensor.dtype == torch.bfloat16)


def _centroid(evidence, weights):
    if _is_bf16_compute(evidence) and weights.numel() > _PROJECTION_TILE_ELEMENTS:
        return _TiledCentroid.apply(evidence, weights)
    return torch.matmul(evidence, weights.to(evidence.dtype))


def _tiled_normalized_linear_fwd(q, weights, inv_norm):
    tile = _tile_rows(weights)
    target_dtype = torch.bfloat16 if _is_bf16_compute(q) else q.dtype
    q_in = q if q.dtype == target_dtype else q.to(target_dtype)
    inv_in = inv_norm if inv_norm.device == q.device else inv_norm.to(device=q.device)
    pieces = []
    for start in range(0, weights.shape[0], tile):
        end = min(start + tile, weights.shape[0])
        bank = weights[start:end]
        if bank.device != q.device or bank.dtype != target_dtype:
            bank = bank.to(device=q.device, dtype=target_dtype)
        pieces.append(F.linear(q_in, bank) * inv_in[None, start:end])
        del bank
    return torch.cat(pieces, dim=-1)


def _tiled_normalized_linear_bwd(grad_out, weights, inv_norm, target_dtype):
    tile = _tile_rows(weights)
    g_in = grad_out if grad_out.dtype == target_dtype else grad_out.to(target_dtype)
    inv_in = (inv_norm if (inv_norm.device == grad_out.device and inv_norm.dtype == target_dtype)
              else inv_norm.to(device=grad_out.device, dtype=target_dtype))
    scaled = g_in * inv_in[None, :]
    total = grad_out.new_zeros((grad_out.shape[0], weights.shape[1]), dtype=torch.float32)
    for start in range(0, weights.shape[0], tile):
        end = min(start + tile, weights.shape[0])
        bank = weights[start:end]
        if bank.device != grad_out.device or bank.dtype != target_dtype:
            bank = bank.to(device=grad_out.device, dtype=target_dtype)
        total = total + torch.matmul(scaled[:, start:end], bank).float()
        del bank
    return total


class _TiledNormalizedLinear(torch.autograd.Function):
    """Normalized codebook linear projection over native rows without a full bf16 copy."""

    @staticmethod
    def forward(ctx, q, weights, inv_norm):
        ctx.save_for_backward(weights, inv_norm)
        ctx.input_dtype = q.dtype
        return _tiled_normalized_linear_fwd(q.to(torch.bfloat16), weights, inv_norm)

    @staticmethod
    def backward(ctx, grad_out):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        weights, inv_norm = ctx.saved_tensors
        total = _tiled_normalized_linear_bwd(grad_out, weights, inv_norm, torch.bfloat16)
        return total.to(ctx.input_dtype), None, None


def _normalized_linear(q, weights, inv_norm):
    if _is_bf16_compute(q) and weights.numel() > _PROJECTION_TILE_ELEMENTS:
        return _TiledNormalizedLinear.apply(q, weights, inv_norm)
    w = weights if (weights.device == q.device and weights.dtype == q.dtype) else weights.to(device=q.device, dtype=q.dtype)
    return F.linear(q, w) * inv_norm[None, :]


def live_codes(codebook, rows):
    """Current direction for an activation, without changing stored trust."""
    values = codebook.W[:rows].detach()
    geometry = getattr(codebook, 'mereology', None)
    if geometry is None or not geometry.meaning_pairs:
        return values
    start = geometry.percept_event_width
    direction = geometry.placement[:rows].detach()
    return torch.cat((values[:, :start], direction, values[:, start + geometry.meaning_pairs:]), -1)


class _CodebookNormalizedLinear(torch.autograd.Function):
    """Normalized codebook projection without pinning a large `W` snapshot in autograd."""

    @staticmethod
    def forward(ctx, q, codebook, rows, inv_norm):
        ctx.codebook = codebook
        ctx.rows = rows
        ctx.input_dtype = q.dtype
        ctx.compute_dtype = torch.bfloat16 if _is_bf16_compute(q) else q.dtype
        ctx.save_for_backward(inv_norm)
        W = live_codes(codebook, rows)
        if (W.device != q.device or W.dtype != ctx.compute_dtype) and W.numel() > _PROJECTION_TILE_ELEMENTS:
            return _tiled_normalized_linear_fwd(q, W, inv_norm)
        if W.device != q.device or W.dtype != q.dtype:
            W = W.to(device=q.device, dtype=q.dtype)
        return F.linear(q, W) * inv_norm[None, :]

    @staticmethod
    def backward(ctx, grad_out):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        (inv_norm,) = ctx.saved_tensors
        W = live_codes(ctx.codebook, ctx.rows)
        if (W.device != grad_out.device or W.dtype != ctx.compute_dtype) and W.numel() > _PROJECTION_TILE_ELEMENTS:
            grad_q = _tiled_normalized_linear_bwd(grad_out, W, inv_norm, ctx.compute_dtype).to(ctx.input_dtype)
            return grad_q, None, None, None
        if W.device != grad_out.device or W.dtype != grad_out.dtype:
            W = W.to(device=grad_out.device, dtype=grad_out.dtype)
        grad_q = torch.matmul(grad_out * inv_norm[None, :], W)
        return grad_q, None, None, None


def sigma_pi_stack(inputs, outputs, hidden, *, live=False, device=None):
    """The default (``architecture.sigmaPiPredictors``) Sigma/Pi replacement
    for a dense layer. Its last stage starts at zero, like the zeroed heads it
    replaces. ``live`` gives a ReLU-gated encoder unit singular values
    instead: a stack whose output is exactly zero passes no gradient
    through the ReLU, so it would never leave its start."""
    from SigmaPi4 import SigmaPi4Stack
    stack = SigmaPi4Stack(int(inputs), int(outputs), hidden=int(hidden), pairs=1,
                          mode='householder', n_reflections=4, reduce_output=True)
    if live:
        with torch.no_grad():
            nn.init.eye_(stack.stages[-1].sigma.weight)
    return stack if device is None else stack.to(device)


def sigma_pi_read(stack, x):
    """``stack`` over signed features ``x`` ``[..., D]`` read as smooth
    two-lane memberships (:func:`SigmaPi4.smooth_lanes`), in the stack's
    device and dtype; ``[..., outputs]`` in the stack's dtype."""
    from SigmaPi4 import smooth_lanes
    w = stack.stages[0].pi.raw
    def read(source):
        return stack(smooth_lanes(source.to(device=w.device, dtype=w.dtype)))

    if (not torch.compiler.is_compiling() and torch.is_grad_enabled()
            and x.numel() >= (1 << 17) and (w.requires_grad or x.numel() >= (1 << 18))):
        # Large STM and field encoders otherwise retain every membership,
        # log and product until the end of the entire packed brick.
        from torch.utils.checkpoint import checkpoint
        from HostReads import checkpoint_context
        return checkpoint(read, x, use_reentrant=False, preserve_rng_state=False,
                          context_fn=checkpoint_context)
    return read(x)


def drop_retired_keys(module, state_dict, prefix, *, own=()):
    """A checkpoint of the dense layers read by a Sigma/Pi module: the keys
    it no longer holds are dropped, and those it does not give start as
    built. The children named in ``own`` read their keys themselves (their
    own loads run after this one and may migrate what they find)."""
    current = {name: value for name, value in module.state_dict().items()
               if not name.startswith(tuple(f'{child}.' for child in own))}
    mine = [k for k in state_dict if k.startswith(prefix)
            and not k[len(prefix):].startswith(tuple(f'{child}.' for child in own))]
    for key in [k for k in mine if k[len(prefix):] not in current]:
        state_dict.pop(key)
    for name, target in current.items():
        value = state_dict.get(prefix + name)
        if value is None or value.shape != target.shape or value.dtype != target.dtype:
            state_dict[prefix + name] = target.detach().clone()


#: The occurrences of a sentence the percepts' rows have seats for. A
#: sentence's bank sets its own count of occurrences, so no bound on it can
#: be read from the model; a state that holds more than the seats is
#: refused (:meth:`SharedEncoding.forward`), and none is dropped.
PERCEPT_SEATS = 256


class _CodebookBank:
    """The codebook's rows and the inverse of their norms, as a reader of
    concepts holds them (``rows``, ``_codebook_ref``, ``_inv_norm_cache``)."""

    _geometry = None

    def _codebook_weights_and_inv_norm(self, device, dtype):
        cb = self._codebook_ref() if self._codebook_ref is not None else None
        if cb is None or getattr(cb, 'W', None) is None:
            raise RuntimeError(f'{type(self).__name__} geometry mode requires an active codebook')
        geometry = getattr(cb, 'mereology', None)
        if not torch.compiler.is_compiling():
            key = (cb.W.data_ptr(), getattr(cb.W, '_version', None),
                   geometry.placement._version if geometry is not None else None,
                   None if self._geometry is None else self._geometry.rows.data_ptr(),
                   device, dtype)
            cached = self._inv_norm_cache
            if cached is not None and cached[0] == key:
                return cached[1], cached[2]
        # A live bank is assembled by copy: only a changed one is worth it.
        raw_W = live_codes(cb, self.rows)
        if self._geometry is not None:
            raw_W = raw_W.index_select(0, self._geometry.rows)
        # Keep large banks native. The mixed-precision centroid casts only the
        # active tile, and the request projection owns its own operand dtype.
        dev_type = device.type if hasattr(device, 'type') else str(device).split(':', 1)[0]
        bf16 = (dtype == torch.bfloat16) or (
            torch.is_autocast_enabled(dev_type)
            and torch.get_autocast_dtype(dev_type) == torch.bfloat16)
        bank_dtype = (raw_W.dtype if bf16
                      and raw_W.numel() > _PROJECTION_TILE_ELEMENTS else dtype)
        if torch.compiler.is_compiling():
            # Tensor.to requires a Python bool. Guard the shape outside
            # the call when a compiled reading loop has a symbolic width.
            if raw_W.numel() <= 4_000_000:
                W = raw_W.to(device=device, dtype=bank_dtype, copy=True)
            else:
                W = raw_W.to(device=device, dtype=bank_dtype)
            inv_norm = raw_W.norm(dim=-1).clamp_min(1e-12).reciprocal().to(device=device, dtype=dtype)
            return W, inv_norm
        W = raw_W.to(device=device, dtype=bank_dtype)
        inv_norm = raw_W.norm(dim=-1).clamp_min(1e-12).reciprocal().to(device=device, dtype=dtype)
        # Snapshot small codebooks so in-place writes never bump the saved tensor version;
        # large codebooks avoid the ~500 MiB duplicate via _CodebookNormalizedLinear.
        cached_W = W.clone() if (self._geometry is None and W.numel() <= 4_000_000 and W is raw_W) else W
        self._inv_norm_cache = (key, cached_W, inv_norm)
        return cached_W, inv_norm


class Encoded(NamedTuple):
    """One round's shared encoding, what Attention, ``look`` and ``act``
    each read through a first layer of their own
    (:class:`SharedEncoding`). Every part is a tensor of a fixed width, at
    zero where the round holds nothing of it. Attention, ``look`` and
    ``act`` each read ``fields``, ``tail``, ``proprio`` and ``stm``;
    ``percepts`` is read by ``look`` alone, which selects among them."""
    #: The summaries of ``symbols`` and ``primed`` ``[B, fields_width]``.
    #: Read by all three.
    fields: torch.Tensor
    #: The binding seats' summary ``[B, 8]``, with the seats' gradient.
    #: Read by all three: Attention and ``look`` detached, ``act`` with
    #: the gradient, which its stroke's loss returns to the seats.
    tail: torch.Tensor
    #: Proprioception's rows ``[B, Proprioception.SEATS]``, one value each:
    #: the record, which holds the place of the last stroke. Read by all
    #: three.
    proprio: torch.Tensor
    #: The percepts' rows ``[B, 3 * percept_seats]``. Read by ``look`` only.
    percepts: torch.Tensor
    #: Ordered roots and their operands, read directly from cognition.
    stm: torch.Tensor


class SharedEncoding(_CodebookBank, nn.Module):
    """What Attention, ``look`` and ``act`` all read, computed once a round
    from the cognitive state and STM (:class:`Encoded`):

    - the summaries of the two fields Attention reads, ``symbols`` and
      ``primed``: for each order and lane the centroid of the lit rows against the
      codebook and the log of their mass (:meth:`given`);
    - the binding seats' summary, proprioception's rows and the percepts'
      rows, as the state holds them. The percepts have ``percept_seats``
      seats (:data:`PERCEPT_SEATS` where none is given); a state that
      holds more occurrences is refused, and none is dropped;
    - in a pump, direct graph activations and the ordered roots plus
      the provisional leaf. Standalone reads retain the operand summaries.

    With ``concept_dim == 0`` (a reader built alone on row-indexed fields)
    the fields are read flat and the stack through
    :meth:`Memory.ParseFrontier.request_view`, with no learned part."""

    def __init__(self, rows, device=None, stack=(0, 0), concept_dim=0, codebook=None, language=None,
                 percept_seats=PERCEPT_SEATS, order_caps=None, sigma_pi=None):
        super().__init__()
        from Memory import ParseFrontier
        from architecture import WHERE_WIRES, WHEN_WIRES, NODE_STATE_WIRES as STATE_WIRES
        from Proprioception import SEATS
        self.rows = int(rows)
        from util import TheXMLConfig
        self.stack = (int(stack[0]), int(stack[1]))
        self.wff_width = 2 * self.stack[1] if (concept_dim and self.stack[0] and
            TheXMLConfig.get('architecture.parallelWff', default=False)) else 0
        self.concept_dim = int(concept_dim)
        self._codebook_ref = None if codebook is None else weakref.ref(codebook)
        self._language_ref = None if language is None else weakref.ref(language)
        if self.wff_width:
            from WffFrontier import Composer
            self.wff_composer = Composer(self.stack[1])
        self._inv_norm_cache = None
        self._field_cache = {}
        speech = getattr(language, 'parts_of_speech', None)
        #: The grammar's operators: a node's maker is one of them.
        self.operators = len(getattr(speech, 'operations', ()))
        self.proprio_width = SEATS
        #: The occurrences of a sentence the percepts' rows have seats for.
        self.percept_seats = int(percept_seats)
        self.percept_width = 3 * self.percept_seats
        if self.concept_dim > 0:
            # Physical inventory boundaries are fixed at construction. Empty
            # orders have no geometry and consume no input parameters.
            caps = (self.rows,) if order_caps is None else tuple(order_caps)
            if not caps or min(caps) < 0 or sum(caps) != self.rows:
                raise ValueError('order capacities must partition the concept inventory')
            self.order_caps = tuple(width for width in caps if width)
            self.fields_width = len(self.order_caps) * 4 * (self.concept_dim + 1)
            # Valid, evidence pair, order, physical concept, activity,
            # operator presence, ordered links, recency and remembered.
            self.node_width = (self.stack[1] + 11 + WHERE_WIRES + WHEN_WIRES
                               + STATE_WIRES + self.operators)
            self.stm_width = ((self.stack[0] + 2) * self.node_width + self.stack[0] + 1
                              if self.stack[0] and self.stack[1] else 0)
        else:
            self.fields_width = 4 * self.rows
            self.stm_width = ParseFrontier.request_width(*self.stack)
        self.stm_width += self.wff_width

    def clear_caches(self):
        """Release the cached codebook rows and field summaries."""
        self._inv_norm_cache = None
        self._field_cache = {}

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        for key in tuple(state_dict):
            if key.startswith(prefix + "stm_node."):
                del state_dict[key]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _summary(self, field, slot):
        """One field's centroids and log masses, flattened in order then lane.
        Cache gradient-free summaries while field and codebook are unchanged."""
        W, inv_norm = self._codebook_weights_and_inv_norm(field.device, field.dtype)
        B = field.shape[0]
        V = W.shape[0] if self._geometry is not None else min(field.shape[1], W.shape[0])
        key = None
        if not torch.compiler.is_compiling() and not field.requires_grad:
            autocast = (torch.get_autocast_dtype(W.device.type)
                        if torch.is_autocast_enabled(W.device.type) else None)
            key = (id(field), getattr(field, '_version', None), W.data_ptr(), getattr(W, '_version', None),
                   W.device, W.dtype, B, V, field.dtype, autocast)
            cached = self._field_cache.get(slot)
            if cached is not None and cached[0] == key:
                return cached[2], cached[3]
        # Only combine coordinates in the same Sigma space. Even the
        # normalizing mass belongs to one order. When a packed geometry is
        # active, slice each order by its packed bucket width.
        if self._geometry is None:
            lanes = field[:, :V].transpose(1, 2)
            widths = self.order_caps
        else:
            lanes = self._geometry.take(field.transpose(0, 1)).permute(1, 2, 0)
            widths = (V,) if len(self.order_caps) == 1 else self._geometry.order_widths
        centers, totals = [], []
        start = 0
        for width in widths:
            stop = start + width
            block = lanes[..., start:stop]
            mass = block.sum(-1)
            if width:
                scaled = block / mass.clamp_min(1.)[..., None] * inv_norm[:V][start:stop]
                center = _centroid(scaled.flatten(0, 1), W[:V][start:stop]).reshape(B, 2 * self.concept_dim)
            else:
                center = field.new_zeros(B, 2 * self.concept_dim)
            centers.append(center)
            totals.append(mass)
            start = stop
        centroids = torch.cat(centers, dim=-1)
        masses = torch.log1p(torch.cat(totals, dim=-1).clamp_min(0.))
        if key is not None:
            self._field_cache[slot] = (key, field, centroids, masses)
        return centroids, masses

    def given(self, symbols, primed):
        """The two fields' summaries ``[B, fields_width]``: the centroids of
        ``symbols`` and of ``primed``, then their log masses."""
        if self.concept_dim > 0:
            now, mass_now = self._summary(symbols, 'symbols')
            before, mass_before = self._summary(primed, 'primed')
            fields = torch.cat((now, before, mass_now, mass_before), dim=-1)
        else:
            fields = torch.cat((symbols.flatten(1), primed.flatten(1)), -1)
        return fields

    def pump_fields(self, symbols, primed):
        """Native paired lanes. Keep the shared network's checkpoint width.

        Use physical addresses when both fields fit. In a sparse inventory
        use the same admitted seats as the graph, including the row identity
        so a padded seat cannot masquerade as a live concept. Very large
        dense inventories retain the existing order summaries instead of
        dropping any rows to fit.
        """
        if 4 * self.rows <= self.fields_width:
            pairs = torch.cat((symbols.flatten(1), primed.flatten(1)), 1)
        elif self._geometry is not None and 5 * self._geometry.rows.numel() <= self.fields_width:
            geometry = self._geometry
            ids = torch.where(geometry.live, geometry.rows + 1, 0).to(symbols) / self.rows
            pairs = torch.cat((geometry.take(symbols.transpose(0, 1)).transpose(0, 1),
                               geometry.take(primed.transpose(0, 1)).transpose(0, 1),
                               ids[None, :, None].expand(len(symbols), -1, -1)), -1).flatten(1)
        else:
            return self.given(symbols, primed)
        return F.pad(pairs, (0, self.fields_width - pairs.size(1)))

    def root_view(self, graph, like, leaf):
        """Read only the ordered roots and this pump's uncommitted leaf.

        Preserve the checkpoint width. The two historical operand summary
        slots hold the proposal and a reserved zero slot. Neither contributes
        to depth or owns an operand in the grammar.
        """
        from Memory import ParseFrontier as C
        if not self.concept_dim or not self.stm_width:
            return self.stm(graph, like)
        roots = C.vine(graph)
        seats = roots.clamp_min(0)
        live = roots >= 0
        count = graph[C.ROWS].size(1)

        def at(key):
            return C.gather(graph[key].detach(), seats)

        def scalar(value):
            return value[..., None].to(like)

        op = at(C.OPERATOR)
        language = None if self._language_ref is None else self._language_ref()
        if language is None or not self.operators:
            made = like.new_zeros(*roots.shape, self.operators)
        else:
            symbols = language.parts_of_speech._operation_symbols
            made = ((op[..., None] == symbols.to(like.device)) & (op[..., None] >= 0)).to(like)
        # Cached types exist in the WFF arena. Never traverse the subtree
        # merely to infer an order in a legacy arena.
        order = at(C.TYPES)[..., 0] + 1 if len(graph) > C.TYPES else torch.zeros_like(op)
        operator = scalar(op >= 0) if self.operators else scalar(op + 1) / self.rows
        ordered = torch.cat((at(C.BUFFER).to(like), scalar(live), at(C.TRUTH).to(like),
            scalar(order) * .25, scalar(at(C.ROWS) + 1) / self.rows, scalar(at(C.ACTIVATIONS)),
            operator, (at(C.CHILDREN) + 1).to(like) / count, at(C.WHERE).to(like),
            at(C.WHEN).to(like), at(C.STATE).to(like), made, scalar(at(C.RECENCY)),
            scalar(at(C.REMEMBERED))), -1)
        ordered = torch.where(live[..., None], ordered, 0.)
        peak = leaf.peak
        ready = peak.row >= 0
        truth = peak.evidence.detach().to(like)
        from FieldLogic import node_state
        proposed_state = node_state(truth)
        proposed = torch.cat((F.pad(leaf.codes.detach().to(like), (0, self.stack[1] - leaf.codes.size(1))),
            scalar(ready), truth, like.new_zeros(len(like), 1), scalar(peak.row + 1) / self.rows,
            truth.sum(-1, keepdim=True), like.new_zeros(len(like), 3), leaf.where.detach().to(like),
            leaf.when.detach().to(like), proposed_state, like.new_zeros(len(like), self.operators + 2)), -1)
        proposed = torch.where(ready[:, None], proposed, 0.)
        pieces = (ordered.flatten(1), proposed, torch.zeros_like(proposed),
                  (roots + 1).to(like) / count, scalar(graph[C.DEPTH]) / self.stack[0])
        if self.wff_width:
            poles = like.new_zeros(len(like), self.wff_width)
            if len(graph) > C.READY:
                known = live & at(C.READY)
                poles = torch.where(known[..., None, None], at(C.IDEA), 0.).amax(1).flatten(1).to(like)
            pieces = (*pieces, poles)
        return torch.cat(pieces, -1)

    def stm(self, stack, like):
        """Read the graph without a learned per-node encoder.

        Keep every root in order. Each ordered operand edge contributes to
        its side once, including repeated uses of a shared descendant.
        The chooser also reads individual nodes through TreeRead.
        """
        from Memory import ParseFrontier as C
        from TemporaryPools import TreeSymbols, BindSymbolLinks
        if stack is None or not self.stm_width:
            return like.new_zeros(len(like), self.stm_width)
        # A raw tree is accepted for standalone network calls.
        tree = stack if isinstance(stack, TreeSymbols) else BindSymbolLinks.tree_symbols(stack, self.rows)
        if not self.concept_dim:
            return C.request_view(tree.graph).to(like)
        n = tree.nodes
        count = n.valid.size(1)
        def scalar(value):
            return value[..., None].to(like)

        language = None if self._language_ref is None else self._language_ref()
        symbols = None if language is None else language.parts_of_speech._operation_symbols
        if symbols is None or not self.operators:
            made = like.new_zeros(*n.valid.shape, self.operators)
        else:
            made = ((n.op[..., None] == symbols.to(like.device)) & (n.op[..., None] >= 0)).to(like)
        # The chooser observes the node values as given. Reading the
        # graph must not retain a second route through earlier pumps.
        links = (n.children + 1).to(like) / count
        operator = scalar(n.op >= 0) if self.operators else scalar(n.op + 1) / self.rows
        metadata = torch.cat((scalar(n.valid),
            n.evidence.detach().to(like), scalar(n.order + 1) * .25,
            scalar(n.concept + 1) / self.rows, scalar(n.activity.detach()), operator,
            links, n.where.detach().to(like), n.when.detach().to(like), n.state.detach().to(like),
            made, scalar(n.recency.detach()), scalar(n.remembered)), -1)
        roots = n.vine
        # Reduce over graph edges without gathering a full vector per edge.
        children = n.children.transpose(1, 2)
        live = (children >= 0) & n.valid[:, None]
        weights = like.new_zeros(len(like), 2, count).scatter_add(
            2, children.clamp_min(0), live.to(like))
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        # Keep the wide value bank in place. Join values to metadata
        # only after selecting roots and reducing ordered edges.
        values = n.intension.detach().to(like)
        seats = roots.clamp_min(0)
        ordered = torch.cat((C.gather(values, seats), C.gather(metadata, seats)), -1)
        ordered = torch.where((roots >= 0)[..., None], ordered, 0.)
        operands = torch.cat((torch.bmm(weights, values), torch.bmm(weights, metadata)), -1).to(like)
        pieces = (ordered.flatten(1), operands.flatten(1),
                  (roots + 1).to(like) / count, scalar(n.depth) / self.stack[0])
        if self.wff_width:
            # Preserve coordinates and polarity independently, with no change
            # to the lexical stack read by the grammar and motor operators.
            poles = like.new_zeros(len(like), self.wff_width)
            if len(tree.graph) > C.READY:
                ready = (roots >= 0) & C.gather(tree.graph[C.READY], seats)
                ideas = C.gather(tree.graph[C.IDEA], seats)
                poles = torch.where(ready[..., None, None], ideas, 0.).amax(1).flatten(1).to(like)
            pieces = (*pieces, poles)
        return torch.cat(pieces, -1)

    @staticmethod
    def _tail_features(cognitive_state, device, dtype):
        """Compact ``[B, 8]`` summary over reserved ``bind_slice`` temporary
        ``Sigma`` seats, not detached."""
        B = int(cognitive_state.symbols.shape[0])
        slice_t = cognitive_state.bind_slice
        if int(slice_t.shape[1]) > 0:
            s = slice_t.to(device=device, dtype=dtype)
            mean_v = s.mean(dim=1)
            max_v = s.amax(dim=1)
            active_frac = (s > 0).to(dtype).mean(dim=1)
            rms = torch.linalg.vector_norm(s, dim=1) / (s.shape[1] ** .5)
            return torch.cat((mean_v, max_v, active_frac, rms), dim=-1)
        return torch.zeros((B, 8), device=device, dtype=dtype)

    def of(self, fields, stack=None, *, tail=None, proprio=None, percepts=None, leaf=None):
        """An :class:`Encoded` from its parts: ``fields`` (:meth:`given`),
        the STM tree ``stack``, and whichever of the rest is given."""
        B = fields.shape[0]
        zeros = lambda width: fields.new_zeros((B, width))
        stm = None if torch.compiler.is_compiling() else getattr(self, '_compiled_stm', None)
        if stm is not None:
            from TemporaryPools import TreeSymbols
            # These small views share the variable percept slab. Keep its
            # stride out of guards on the fixed STM and chooser regions.
            if isinstance(stack, TreeSymbols):
                stack = stack._replace(evidence=stack.evidence.contiguous())
            if proprio is not None:
                proprio = proprio.contiguous()
        if leaf is not None:
            kernel = None if torch.compiler.is_compiling() else getattr(self, '_compiled_roots', None)
            nodes = self.root_view(stack, fields, leaf) if kernel is None else kernel(self, stack, fields, leaf)
        else:
            nodes = self.stm(stack, fields) if stm is None else stm(self, stack, fields)
        return Encoded(
            fields,
            zeros(8) if tail is None else tail.to(fields),
            zeros(self.proprio_width) if proprio is None else proprio.to(fields),
            zeros(self.percept_width) if percepts is None else percepts.to(fields),
            nodes)

    def forward(self, cognitive_state, stack=None, *, include_percepts=True, leaf=None, temporal=False):
        """The round's :class:`Encoded` from the :class:`CognitiveState` and
        the STM tree ``stack``."""
        read = self.given if leaf is None else self.pump_fields
        fields = read(*cognitive_state.conceptual_fields())
        tail = (self._tail_features(cognitive_state, fields.device, fields.dtype)
                if int(cognitive_state.bind_slots) > 0 else None)
        proprio = cognitive_state.proprio_slice[..., 0] if int(cognitive_state.proprio_slots) else None
        percepts = None
        if include_percepts and int(cognitive_state.percept_slots):
            span = cognitive_state.percept_range
            rows = torch.cat((cognitive_state.opened[:, span, :1], cognitive_state.symbols[:, span]), -1)
            if rows.shape[1] > self.percept_seats:
                raise ValueError(f'the shared encoding seats {self.percept_seats} occurrences of a sentence '
                                 f'(SharedEncoding.percept_seats); the state holds {rows.shape[1]}')
            percepts = F.pad(rows, (0, 0, 0, self.percept_seats - rows.shape[1])).flatten(1)
        if temporal:
            # The grammar frontier is provenance, never a second Summit history.
            return Encoded(fields, fields.new_zeros(len(fields), 8) if tail is None else tail.to(fields),
                           fields.new_zeros(len(fields), self.proprio_width) if proprio is None else proprio.to(fields),
                           fields.new_zeros(len(fields), self.percept_width), cognitive_state.attention_features())
        tree = cognitive_state.tree if cognitive_state.tree is not None else stack
        return self.of(fields, tree, tail=tail, proprio=proprio, percepts=percepts, leaf=leaf)


class LookNetwork(_CodebookBank, nn.Module):
    """``look``'s own network: it forms the whole request, what to look
    for on each lane and where and when, from the round's shared encoding
    (:class:`Encoded`). The places it has read reach it on the graph, each
    with its node (``Encoded.stm``), and the present on proprioception's
    rows (``Proprioception.rows``: ``now``). Where the reading ends is not read here: it is
    Attention's choice of ``done``.

    Its first layer is its own: ``first`` over the fields' summaries, and a
    projection of each other part of the encoding (the binding seats,
    proprioception's rows, the percepts' rows, the tree readout), each
    starting at zero. Above it stand the request layers:
    ``ask`` and ``ask_against``, ``where``, ``where_end`` and ``when``.

    In codebook-geometry mode (``concept_dim > 0``) ``ask`` projects into
    ``concept_dim`` to score all inventory rows via normalized codebook
    inner products. A reader built alone holds an encoding of its own
    (``own_encoding``); the model's reads the model's
    (``model.shared_encoding``), which it does not own."""

    #: ``training.localBoundaryCut``: credit ends at what this network observes.
    _cut_observation = False

    def __init__(self, rows, width, device=None, stack=(0, 0), concept_dim=0, codebook=None, encoding=None,
                 sigma_pi=None):
        super().__init__()
        from BasicPercepts import WHERE_WIRES, WHEN_WIRES
        from util import TheXMLConfig
        #: Whether the first layer and the request heads are Sigma/Pi stacks
        #: (``architecture.sigmaPiPredictors``).
        self.use_sigma_pi = bool(TheXMLConfig.get('architecture.sigmaPiPredictors', default=True)
                                 if sigma_pi is None else sigma_pi)
        self.rows = int(rows)
        self.width = int(width)
        self.stack = (int(stack[0]), int(stack[1]))
        self.concept_dim = int(concept_dim)
        self._codebook_ref = None if codebook is None else weakref.ref(codebook)
        self._inv_norm_cache = None
        if encoding is None:
            self.own_encoding = SharedEncoding(self.rows, device=device, stack=self.stack,
                                               concept_dim=self.concept_dim, codebook=codebook,
                                               sigma_pi=self.use_sigma_pi)
            encoding = self.own_encoding
        self.__dict__['_encoding_ref'] = weakref.ref(encoding)
        #: Whether ``look``'s losses can reach a differentiable tree input.
        self.shared_gradient = bool(TheXMLConfig.get('architecture.sharedEncodingGradient', default=True))
        if self.use_sigma_pi:
            self._sigma_pi_layers(encoding, device)
            return

        self.first = nn.Linear(encoding.fields_width, self.width, device=device)
        if self.concept_dim > 0:
            self.ask = nn.Linear(self.width, self.concept_dim, bias=True, device=device)
            self.ask_bias = nn.Parameter(self.first.weight.new_zeros(1))
            self.ask_against = nn.Linear(self.width, self.concept_dim, bias=True, device=device)
            self.ask_against_bias = nn.Parameter(self.first.weight.new_zeros(1))
        else:
            self.ask = nn.Linear(self.width, self.rows, device=device)
            self.ask_bias = None
            self.ask_against = nn.Linear(self.width, self.rows, device=device)
            self.ask_against_bias = None

        def silent(inputs):
            layer = nn.Linear(inputs, self.width, bias=False, device=device)
            nn.init.zeros_(layer.weight)
            return layer
        self.tail_proj = silent(8)
        # Proprioception's rows, one value each: the record of the last
        # round, with the present.
        self.proprio_proj = silent(encoding.proprio_width)
        # The percepts' rows of the state: for each occurrence its own
        # activity and what the last look lit of it, sought and avoided.
        self.percept_proj = silent(encoding.percept_width)
        self.stm_proj = silent(encoding.stm_width) if encoding.stm_width else None
        for top in (self.ask, self.ask_against):
            nn.init.zeros_(top.weight)
            if top.bias is not None:
                nn.init.zeros_(top.bias)

    #: The logit range of a flat (``concept_dim == 0``) Sigma/Pi request
    #: head, whose stack reads out in ``[-1, 1]``.
    SIGMA_PI_LOGIT_SCALE = 4.0

    def _sigma_pi_layers(self, encoding, device):
        """The Sigma/Pi first layer and request heads: one encoder over the
        whole encoding ``look`` reads, and the two request heads, each with
        its start bias."""
        self.has_stm = encoding.stm_width > 0
        total_in = (encoding.fields_width + 8 + encoding.proprio_width + encoding.percept_width
                    + (encoding.stm_width if self.has_stm else 0))
        self.encoder = sigma_pi_stack(total_in, self.width, self.width, live=True, device=device)
        self.stm_proj = None
        out_dim = self.concept_dim if self.concept_dim > 0 else max(1, self.rows)
        ask_hidden = min(self.width, max(32, min(out_dim, 64)))
        self.ask = sigma_pi_stack(self.width, out_dim, ask_hidden, device=device)
        self.ask_against = sigma_pi_stack(self.width, out_dim, ask_hidden, device=device)
        # Start both poles with the same weak partial isometry. The initial
        # request stays balanced, while the uncut inverse has a well-defined
        # route to the encoder before the first learned Sigma update.
        with torch.no_grad():
            for head in (self.ask, self.ask_against):
                head.stages[-1].sigma.weight.diagonal().fill_(1 / 64)
        bias = 1 if self.concept_dim > 0 else out_dim
        self.ask_bias = nn.Parameter(torch.zeros(bias, device=device))
        self.ask_against_bias = nn.Parameter(torch.zeros(bias, device=device))

    def _ask(self, head, h):
        """A Sigma/Pi request head over ``h`` in the dtype of ``h``."""
        out = sigma_pi_read(head, h).to(h.dtype)
        return out * self.SIGMA_PI_LOGIT_SCALE if self.concept_dim <= 0 else out

    @property
    def encoding(self):
        """The shared encoding this reader reads (:class:`SharedEncoding`)."""
        ref = self.__dict__.get('_encoding_ref')
        return None if ref is None else ref()

    def __deepcopy__(self, memo):
        import copy
        result = self.__class__.__new__(self.__class__)
        memo[id(self)] = result
        ref = self.__dict__.get('_encoding_ref')
        for name, value in self.__dict__.items():
            if name != '_encoding_ref':
                result.__dict__[name] = copy.deepcopy(value, memo)
        target = None if ref is None else ref()
        if target is not None:
            # The copy reads the copy of the encoding: the one its owner's
            # copy holds, made here where this reader is copied first.
            target = copy.deepcopy(target, memo)
        result.__dict__['_encoding_ref'] = None if target is None else weakref.ref(target)
        return result

    def clear_caches(self):
        """Release the cached normalized codebook projection."""
        self._inv_norm_cache = None
        own = self._modules.get('own_encoding')
        if own is not None:
            own.clear_caches()

    def set_ask_start(self, value):
        val = float(value)
        if self.concept_dim > 0 or self.use_sigma_pi:
            self.ask_bias.fill_(val)
            self.ask_against_bias.fill_(val)
        else:
            self.ask.bias.fill_(val)
            self.ask_against.bias.fill_(val)

    def given(self, symbols, primed):
        """The two fields' summaries (:meth:`SharedEncoding.given`)."""
        return self.encoding.given(symbols, primed)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if self.use_sigma_pi:
            drop_retired_keys(self, state_dict, prefix)
        elif self.concept_dim > 0:
            current = self.state_dict()
            for name, target in current.items():
                key = prefix + name
                value = state_dict.get(key)
                if value is None or value.shape != target.shape or value.dtype != target.dtype:
                    state_dict[key] = target.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def units(self, encoded, rows=None):
        """``look``'s units from the round's ``encoded`` (:class:`Encoded`).
        ``rows`` ``[B]`` bool: the rows that make a look; the units of
        every other row are zero, whatever it holds."""
        if self.use_sigma_pi:
            parts = [encoded.fields, encoded.tail.detach(), encoded.proprio, encoded.percepts]
            if self.has_stm:
                parts.append(encoded.stm if self.shared_gradient else encoded.stm.detach())
            if self._cut_observation:
                parts = [part.detach() for part in parts]
            w = self.encoder.stages[0].pi.raw
            cat = torch.cat([part.to(device=w.device, dtype=w.dtype) for part in parts], -1)
            hidden = F.relu(sigma_pi_read(self.encoder, cat))
            if rows is not None:
                hidden = torch.where(rows[:, None], hidden, torch.zeros_like(hidden))
            return hidden
        hidden = self.first(encoded.fields)
        like = dict(device=hidden.device, dtype=hidden.dtype)
        hidden = hidden + self.tail_proj(encoded.tail.detach().to(**like))
        hidden = hidden + self.proprio_proj(encoded.proprio.to(**like))
        hidden = hidden + self.percept_proj(encoded.percepts.to(**like))
        if self.stm_proj is not None:
            stm = encoded.stm if self.shared_gradient else encoded.stm.detach()
            hidden = hidden + self.stm_proj(stm.to(**like))
        hidden = F.relu(hidden)
        if rows is not None:
            hidden = torch.where(rows[:, None], hidden, torch.zeros_like(hidden))
        return hidden

    def intension(self, h):
        """Two-lane intension ``[B, concept_dim, 2]`` in conceptual space (or None when flat)."""
        if self.concept_dim <= 0:
            return None
        if self.use_sigma_pi:
            return torch.stack((self._ask(self.ask, h), self._ask(self.ask_against, h)), -1)
        return torch.stack((self.ask(h), self.ask_against(h)), -1)

    def request(self, h, *, intension=None):
        """The request ``[V, B, 2]``: learned sought and avoided lanes over concepts."""
        if self.concept_dim > 0:
            W, inv_norm = self._codebook_weights_and_inv_norm(h.device, h.dtype)
            if intension is None:
                q = self._ask(self.ask, h) if self.use_sigma_pi else self.ask(h)
                q_against = self._ask(self.ask_against, h) if self.use_sigma_pi else self.ask_against(h)
            else:
                q, q_against = intension.unbind(-1)
            if self._geometry is None and not torch.compiler.is_compiling() and W.numel() > 4_000_000:
                cb = self._codebook_ref()
                logits = _CodebookNormalizedLinear.apply(q, cb, self.rows, inv_norm) + self.ask_bias
                logits_against = _CodebookNormalizedLinear.apply(q_against, cb, self.rows, inv_norm) + self.ask_against_bias
            else:
                logits = _normalized_linear(q, W, inv_norm) + self.ask_bias
                logits_against = _normalized_linear(q_against, W, inv_norm) + self.ask_against_bias
            asked = torch.sigmoid(logits).transpose(0, 1)
            asked_against = torch.sigmoid(logits_against).transpose(0, 1)
        elif self.use_sigma_pi:
            asked = torch.sigmoid(self._ask(self.ask, h) + self.ask_bias.to(h)).transpose(0, 1)
            asked_against = torch.sigmoid(self._ask(self.ask_against, h)
                                          + self.ask_against_bias.to(h)).transpose(0, 1)
        else:
            asked = torch.sigmoid(self.ask(h)).transpose(0, 1)
            asked_against = torch.sigmoid(self.ask_against(h)).transpose(0, 1)
        request = torch.stack((asked, asked_against), -1)
        if self._geometry is not None:
            return self._geometry.expand_rows(request, self.rows)
        return request

    def forward(self, units, rows=None):
        """One query over concept evidence ``[V, B, 2]`` derived solely from the
        two-lane intension. ``rows`` ``[B]`` bool masks inactive streams to zero."""
        request = self.request(units)
        if rows is not None:
            request = torch.where(rows[None, :, None], request, torch.zeros_like(request))
        return request

    def look_intension(self, encoded, rows=None):
        """Return ``(request [V, B, 2], intension [B, concept_dim, 2] | None)``."""
        units = self.units(encoded, rows)
        intent = self.intension(units)
        if rows is not None and intent is not None:
            intent = torch.where(rows[:, None, None], intent, torch.zeros_like(intent))
        if type(self).look is LookNetwork.look and 'look' not in self.__dict__:
            request = self.request(units, intension=intent)
            if rows is not None:
                request = torch.where(rows[None, :, None], request, torch.zeros_like(request))
        else:
            request = self.look(encoded, rows)
        return request, intent

    def look(self, encoded, rows=None):
        """The whole request of one round (:meth:`forward`), formed for the
        rows that make a look (``rows`` ``[B]`` bool; every row where not
        given) and zero for every other."""
        return self(self.units(encoded, rows), rows)


def install(model):
    """The read of ``look``, where the model reads by looks; and the mask
    input's tolerance."""
    from util import TheXMLConfig
    from AttentionObjective import tolerate_heterogeneity
    model.het_tolerance = float(TheXMLConfig.get('architecture.hetTolerance', default=1.))
    tolerate_heterogeneity(torch.zeros(1, 2), model.het_tolerance)
    model.inputSpace.look_network = None
    model.shared_encoding = None
    owner = model._concept_owner() if hasattr(model, '_concept_owner') else None
    if owner is None or not hasattr(owner, 'similarity_codebook') or not model.attention_budget:
        return
    width = int(TheXMLConfig.get('architecture.requestReadWidth'))
    device = owner.similarity_codebook.W.device
    # The read's start is drawn from its own fork, so that installing it
    # moves no other draw of the model.
    stm = model.conceptualSpace.stm
    shape = dict(stack=(stm.capacity, stm.concept_dim), concept_dim=int(owner.concept_dim),
                 codebook=owner.similarity_codebook)
    with torch.random.fork_rng(devices=[]):
        # The encoding the three networks share is the model's, and no
        # network's own.
        model.shared_encoding = SharedEncoding(
            int(owner.nVectors), device='cpu', order_caps=owner._order_caps(),
            language=getattr(getattr(model, 'attention', None), 'control', None), **shape).to(device)
        model.inputSpace.look_network = LookNetwork(
            int(owner.nVectors), width, device='cpu', encoding=model.shared_encoding, **shape).to(device)
    with torch.no_grad():
        model.inputSpace.look_network.set_ask_start(float(TheXMLConfig.get('architecture.requestReadStart')))


def place_axes(bank):
    """Normalize start coordinates across the page and ends among parts sharing a start."""
    if bank.registry is None or not bank.span.shape[1]:
        return None
    spans_obs, spans_where = bank.span, bank.where
    def endpoints(spans):
        from architecture import POINT_WIRES
        return bank.registry.span_band(spans).detach().split(POINT_WIRES, -1)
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


def spatial_match(bank, direction, *, readings=None, choose_extent=True, activity=None):
    """Apply the request to observed parts, or to the first requested reading spans."""
    from BasicPercepts import POINT_WIRES, WHERE_WIRES, when_of
    size = bank.span.shape[1] if readings is None else readings
    score = direction.new_zeros((len(direction), size))
    if not direction.shape[-1]:
        return score
    if direction.shape[-1] >= WHERE_WIRES:
        position, extent = direction[:, :WHERE_WIRES].split(POINT_WIRES, -1)
        time = direction[:, WHERE_WIRES:]
    else:
        position = direction[:, :min(POINT_WIRES, direction.shape[-1])]
        extent = position
        time = direction[:, POINT_WIRES:] if direction.shape[-1] > POINT_WIRES else direction.new_empty((len(direction), 0))
    axes = bank.place_axes if bank.place_axes is not None else place_axes(bank)
    if axes is not None and position.shape[-1] == POINT_WIRES:
        start, end = axes[0 if readings is None else 1]
        if activity is not None and bank.span.shape[1]:
            # A consumed occurrence has no activity. Express both the
            # current readings and their forecast in the same remaining
            # field of view. On a constant axis keep the original scale.
            reference = axes[0][0]
            live = ((activity > 0) & (bank.span[..., 1] > bank.span[..., 0]))[..., None]
            center = (reference * live).sum(1, keepdim=True) / live.sum(1, keepdim=True).clamp_min(1)
            scale = ((reference - center).abs() * live).amax(1, keepdim=True)
            scale = torch.where(scale > torch.finfo(scale.dtype).eps, scale, 1.)
            start = (start - center) / scale
            end = end / scale
        score = (start[:, :size] * position[:, None]).sum(-1)
        if choose_extent:
            score = score + (end[:, :size] * extent[:, None]).sum(-1)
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
    v_cap = min(int(field.shape[1]), int(codebook.W.shape[0]))
    lanes = field[:, :v_cap].detach()
    K = min(attended_capacity(), lanes.shape[1])
    strength, rows = lanes.amax(-1).topk(K, -1)
    lit = strength > 0
    with torch.no_grad():
        codes = codebook.lookup_rows(rows.flatten(), streams=True).reshape(*rows.shape, -1)
    lanes = lanes.gather(1, rows[..., None].expand(-1, -1, 2)) * lit[..., None]
    return codes * lit[..., None], lanes


def field_symbols(model):
    """:func:`lit_symbols` of the field's activation as the sentence's looks
    left it (``Attends.end``), None where no look has set it."""
    observation = getattr(getattr(getattr(model, 'conceptualSpace', None), 'stm', None), 'proprioception', None)
    field = getattr(observation, 'field_activation', None)
    return None if field is None else lit_symbols(model._concept_owner(), field)


def at_rows(rows, field, V, B, index=None, *, detach=True):
    """A field's concepts at their inventory rows ``rows`` (``[S]`` or ``[S,
    B]``), ``[B, V, 2]``: each concept's greatest reading on each lane, in 0
    to 1. Motor preparation keeps the gradient to the field."""
    evidence = (field.evidence.detach() if detach else field.evidence)[:, :B]                                 # [S, B, W, 2]
    return row_evidence(rows, evidence, V, B, index)


def row_evidence(rows, evidence, V, B, index=None):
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
    with torch.no_grad():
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
       multiplied by ``asked`` ``[B, V, 2]``, ``look``'s prediction at the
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
    with torch.no_grad():
        graph = structure(owner, field.device) if graph is None else graph
        mask = None
        if asked is not None:
            N = graph.size if graph.node_capacity is None else graph.node_capacity
            mask = field.new_ones(N, field.shape[1], 1)
            mask[:V] = asked.detach().clamp(0., 1.).amax(-1, keepdim=True).transpose(0, 1)
        source, up, down, _, _ = _flow(graph, field, None, 4 * (len(owner._order_caps()) + 1),
                                       native=True, rise=rise, mask=mask)
        trace = union(rise(source, up)[:V], down[:V]).transpose(0, 1).detach()
    if rows is not None:
        trace = torch.where(rows[:, None, None], trace, before)
    return trace
