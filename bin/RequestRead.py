"""Attention requests concepts from the open field, the preceding look and
the state of the parse.

With the unit delay (``architecture.perceptDelay``) the preceding look is
read from the trace, what the cycle of each look leaves (:func:`prime`;
plan §9.5). The state of the parse is the whole STM stack, as it stands
after the last look's shift and reduces (plan §9.6, 1)."""
import weakref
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
    """Read native codebook rows without saving a second, bf16 codebook."""

    @staticmethod
    def forward(ctx, evidence, weights):
        ctx.save_for_backward(weights)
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
        weights, = ctx.saved_tensors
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


class _CodebookNormalizedLinear(torch.autograd.Function):
    """Normalized codebook projection without pinning a large `W` snapshot in autograd."""

    @staticmethod
    def forward(ctx, q, codebook, rows, inv_norm):
        ctx.codebook = codebook
        ctx.rows = rows
        ctx.input_dtype = q.dtype
        ctx.compute_dtype = torch.bfloat16 if _is_bf16_compute(q) else q.dtype
        ctx.save_for_backward(inv_norm)
        W = codebook.W[:rows].detach()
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
        W = ctx.codebook.W[:ctx.rows].detach()
        if (W.device != grad_out.device or W.dtype != ctx.compute_dtype) and W.numel() > _PROJECTION_TILE_ELEMENTS:
            grad_q = _tiled_normalized_linear_bwd(grad_out, W, inv_norm, ctx.compute_dtype).to(ctx.input_dtype)
            return grad_q, None, None, None
        if W.device != grad_out.device or W.dtype != grad_out.dtype:
            W = W.to(device=grad_out.device, dtype=grad_out.dtype)
        grad_q = torch.matmul(grad_out * inv_norm[None, :], W)
        return grad_q, None, None, None


#: The occurrences of a sentence the read takes in: those past it are not
#: read (their rows stand in the state all the same).
PERCEPT_SEATS = 256


class RequestRead(nn.Module):
    """The request's read over two fields, one availability flag, the last
    look's place and the STM tree. Where the reading ends is not read here:
    it is the compose loop's choice of ``done`` (:meth:`Language.choose_look`).

    In codebook-geometry mode (``concept_dim > 0``), inputs are normalized
    codebook centroids and ``ask`` projects into ``concept_dim`` to score
    all inventory rows via normalized codebook inner products, reading the
    compacted flat STM view (:meth:`Memory.STMChunks.flat_view`) directly.
    Standalone tests with ``concept_dim == 0`` keep row-indexed projections."""

    def __init__(self, rows, width, device=None, stack=(0, 0), concept_dim=0, codebook=None):
        super().__init__()
        from Memory import STMChunks
        from BasicPercepts import WHERE_WIRES, WHEN_WIRES
        self.rows = int(rows)
        self.width = int(width)
        self.stack = (int(stack[0]), int(stack[1]))
        self.concept_dim = int(concept_dim)
        self._codebook_ref = None if codebook is None else weakref.ref(codebook)
        self._inv_norm_cache = None
        self._opened_given_cache = None
        self._memory_given_cache = None

        if self.concept_dim > 0:
            given = 4 * self.concept_dim + 5
            self.first = nn.Linear(given, self.width, device=device)
            self.ask = nn.Linear(self.width, self.concept_dim, bias=False, device=device)
            self.ask_bias = nn.Parameter(self.first.weight.new_zeros(1))
            self.ask_against = nn.Linear(self.width, self.concept_dim, bias=False, device=device)
            self.ask_against_bias = nn.Parameter(self.first.weight.new_zeros(1))
            stm_nodes = STMChunks.nodes(self.stack[0]) if self.stack[0] > 0 and self.stack[1] > 0 else 0
            if stm_nodes > 0:
                stm_hidden = min(32, max(8, self.width // 2))
                self.stm_node = nn.Linear(self.stack[1] + 7, stm_hidden, device=device)
                self.stm_proj = nn.Linear(stm_nodes * stm_hidden + 1, self.width, bias=False, device=device)
                nn.init.zeros_(self.stm_proj.weight)
            else:
                self.stm_node = None
                self.stm_proj = None
        else:
            given = 4 * self.rows + 1
            self.first = nn.Linear(given, self.width, device=device)
            self.ask = nn.Linear(self.width, self.rows, device=device)
            self.ask_bias = None
            self.ask_against = nn.Linear(self.width, self.rows, device=device)
            self.ask_against_bias = None
            self.stm_node = None
            self.stm_proj = None
            self.stack_weight = nn.Parameter(
                self.first.weight.new_zeros(self.width, STMChunks.request_width(*self.stack)))

        # Two native place codes and the present, plus reserved-tail pooling.
        self.state_weight = nn.Parameter(self.first.weight.new_zeros(self.width, 2 * WHERE_WIRES + WHEN_WIRES))
        self.tail_proj = nn.Linear(8, self.width, bias=False, device=device)
        nn.init.zeros_(self.tail_proj.weight)
        # Proprioception's rows of the field, one value each. Silent at the
        # start: the units are then those of a read without them.
        from Proprioception import SEATS
        self.proprio_proj = nn.Linear(SEATS, self.width, bias=False, device=device)
        nn.init.zeros_(self.proprio_proj.weight)
        # Attention's own percepts: silent until trained (set_ask_start).
        from Proprioception import OWN
        from util import TheXMLConfig
        self.own_head = nn.Linear(self.width, OWN, device=device)
        nn.init.zeros_(self.own_head.weight)
        nn.init.constant_(self.own_head.bias, float(TheXMLConfig.get('architecture.requestReadStart')))
        # The percepts' rows of the state: for each of the first
        # ``PERCEPT_SEATS`` occurrences its own activity and what the last
        # look lit of it, sought and avoided. Silent at the start.
        self.percept_proj = nn.Linear(3 * PERCEPT_SEATS, self.width, bias=False, device=device)
        nn.init.zeros_(self.percept_proj.weight)
        self.where = nn.Linear(self.width, WHERE_WIRES, device=device)
        self.where_end = nn.Linear(self.width, WHERE_WIRES, device=device)
        self.when = nn.Linear(self.width, WHEN_WIRES, device=device)
        for top in (self.ask, self.ask_against, self.where, self.where_end, self.when):
            nn.init.zeros_(top.weight)
            if top.bias is not None:
                nn.init.zeros_(top.bias)

    def clear_caches(self):
        """Release cached normalized codebook projections and opened/memory centroids."""
        self._inv_norm_cache = None
        self._opened_given_cache = None
        self._memory_given_cache = None

    def own_percepts(self, h):
        """Attention's own percepts ``[B, OWN]`` for this round, from its
        hidden state ``h``. The write is not detached."""
        return torch.sigmoid(self.own_head(h))

    def set_ask_start(self, value):
        val = float(value)
        self.own_head.bias.fill_(val)
        if self.concept_dim > 0:
            self.ask_bias.fill_(val)
            if getattr(self, 'ask_against_bias', None) is not None:
                self.ask_against_bias.fill_(val)
        else:
            self.ask.bias.fill_(val)
            if getattr(self, 'ask_against', None) is not None and self.ask_against.bias is not None:
                self.ask_against.bias.fill_(val)

    def _codebook_weights_and_inv_norm(self, device, dtype):
        cb = self._codebook_ref() if self._codebook_ref is not None else None
        if cb is None or getattr(cb, 'W', None) is None:
            raise RuntimeError('RequestRead geometry mode requires an active codebook')
        raw_W = cb.W[:self.rows].detach()
        # Keep large banks native. The mixed-precision centroid casts only the
        # active tile, and the request projection owns its own operand dtype.
        dev_type = device.type if hasattr(device, 'type') else str(device).split(':', 1)[0]
        bf16 = (dtype == torch.bfloat16) or (
            torch.is_autocast_enabled(dev_type)
            and torch.get_autocast_dtype(dev_type) == torch.bfloat16)
        bank_dtype = (raw_W.dtype if bf16
                      and raw_W.numel() > _PROJECTION_TILE_ELEMENTS else dtype)
        if torch.compiler.is_compiling():
            W = raw_W.to(device=device, dtype=bank_dtype, copy=raw_W.numel() <= 4_000_000)
            inv_norm = raw_W.norm(dim=-1).clamp_min(1e-12).reciprocal().to(device=device, dtype=dtype)
            return W, inv_norm
        key = (raw_W.data_ptr(), getattr(raw_W, '_version', None), device, dtype)
        cached = self._inv_norm_cache
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        W = raw_W.to(device=device, dtype=bank_dtype)
        inv_norm = raw_W.norm(dim=-1).clamp_min(1e-12).reciprocal().to(device=device, dtype=dtype)
        # Snapshot small codebooks so in-place writes never bump the saved tensor version;
        # large codebooks avoid the ~500 MiB duplicate via _CodebookNormalizedLinear.
        cached_W = W.clone() if (W.numel() <= 4_000_000 and W is raw_W) else W
        self._inv_norm_cache = (key, cached_W, inv_norm)
        return cached_W, inv_norm

    def given(self, opened, memory, found):
        if self.concept_dim > 0:
            W, inv_norm = self._codebook_weights_and_inv_norm(opened.device, opened.dtype)
            B = opened.shape[0]
            V = min(opened.shape[1], W.shape[0])
            w_ver = getattr(W, '_version', None)
            autocast_dtype = (
                torch.get_autocast_dtype(W.device.type)
                if torch.is_autocast_enabled(W.device.type)
                else None
            )
            if not torch.compiler.is_compiling() and not (opened.requires_grad and memory.requires_grad):
                opened_hit = None
                mem_hit = None
                if not opened.requires_grad:
                    okey = (
                        id(opened), getattr(opened, '_version', None),
                        W.data_ptr(), w_ver, W.device, W.dtype, B, V, opened.dtype, autocast_dtype,
                    )
                    ocached = getattr(self, '_opened_given_cache', None)
                    if ocached is not None and ocached[0] == okey:
                        opened_hit = (ocached[2], ocached[3])
                if not memory.requires_grad:
                    mkey = (
                        id(memory), getattr(memory, '_version', None),
                        W.data_ptr(), w_ver, W.device, W.dtype, B, V, memory.dtype, autocast_dtype,
                    )
                    mcached = getattr(self, '_memory_given_cache', None)
                    if mcached is not None and mcached[0] == mkey:
                        mem_hit = (mcached[2], mcached[3])
                if opened_hit is not None and mem_hit is not None:
                    return torch.cat((opened_hit[0], mem_hit[0], opened_hit[1], mem_hit[1],
                                      found[:, None].to(opened)), dim=-1)
                if opened_hit is None and mem_hit is None and not opened.requires_grad and not memory.requires_grad:
                    w4 = torch.cat((opened[:, :V].permute(2, 0, 1), memory[:, :V].permute(2, 0, 1)), dim=0)
                    mass = w4.sum(-1)
                    scaled = (w4 / mass.clamp_min(1.)[..., None]) * inv_norm[:V][None, None, :]
                    centroids = _centroid(scaled.reshape(4 * B, V), W[:V]).reshape(4, B, self.concept_dim)
                    c_op, c_mem = centroids.split(2, dim=0)
                    m_op, m_mem = mass[:2], mass[2:]
                    opened_centroids = c_op.permute(1, 0, 2).flatten(1)
                    opened_masses = torch.log1p(m_op.clamp_min(0.).T)
                    mem_centroids = c_mem.permute(1, 0, 2).flatten(1)
                    mem_masses = torch.log1p(m_mem.clamp_min(0.).T)
                    self._opened_given_cache = (okey, opened, opened_centroids, opened_masses)
                    self._memory_given_cache = (mkey, memory, mem_centroids, mem_masses)
                    return torch.cat((opened_centroids, mem_centroids, opened_masses, mem_masses,
                                      found[:, None].to(opened)), dim=-1)
                if opened_hit is None:
                    w_op = opened[:, :V].permute(2, 0, 1)
                    m_op = w_op.sum(-1)
                    s_op = (w_op / m_op.clamp_min(1.)[..., None]) * inv_norm[:V][None, None, :]
                    c_op = _centroid(s_op.reshape(2 * B, V), W[:V]).reshape(2, B, self.concept_dim)
                    opened_centroids = c_op.permute(1, 0, 2).flatten(1)
                    opened_masses = torch.log1p(m_op.clamp_min(0.).T)
                    if not opened.requires_grad:
                        self._opened_given_cache = (okey, opened, opened_centroids, opened_masses)
                else:
                    opened_centroids, opened_masses = opened_hit
                if mem_hit is None:
                    w_mem = memory[:, :V].permute(2, 0, 1)
                    m_mem = w_mem.sum(-1)
                    s_mem = (w_mem / m_mem.clamp_min(1.)[..., None]) * inv_norm[:V][None, None, :]
                    c_mem = _centroid(s_mem.reshape(2 * B, V), W[:V]).reshape(2, B, self.concept_dim)
                    mem_centroids = c_mem.permute(1, 0, 2).flatten(1)
                    mem_masses = torch.log1p(m_mem.clamp_min(0.).T)
                    if not memory.requires_grad:
                        self._memory_given_cache = (mkey, memory, mem_centroids, mem_masses)
                else:
                    mem_centroids, mem_masses = mem_hit
                return torch.cat((opened_centroids, mem_centroids, opened_masses, mem_masses,
                                  found[:, None].to(opened)), dim=-1)
            w4 = torch.cat((opened[:, :V].permute(2, 0, 1), memory[:, :V].permute(2, 0, 1)), dim=0)
            mass = w4.sum(-1)
            scaled = (w4 / mass.clamp_min(1.)[..., None]) * inv_norm[:V][None, None, :]
            centroids = _centroid(scaled.reshape(4 * B, V), W[:V]).reshape(4, B, self.concept_dim)
            centroids = centroids.permute(1, 0, 2).flatten(1)
            masses = torch.log1p(mass.clamp_min(0.).T)
            return torch.cat((centroids, masses, found[:, None].to(opened)), dim=-1)
        return torch.cat((opened.flatten(1), memory.flatten(1), found[:, None].to(opened)), -1)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A saved read's stop weights are ignored: the read has no stop.
        for name in ('stop.weight', 'stop.bias'):
            state_dict.pop(prefix + name, None)
        if self.concept_dim > 0:
            state_dict.pop(prefix + 'stack_weight', None)
            state_dict.pop(prefix + 'ask.bias', None)
            current = self.state_dict()
            for name, target in current.items():
                key = prefix + name
                value = state_dict.get(key)
                if value is None or value.shape != target.shape or value.dtype != target.dtype:
                    state_dict[key] = target.detach().clone()
        else:
            # A checkpoint made before the read took the stack has no
            # ``stack_weight``: it is read at zero, as it starts.
            state_dict.setdefault(prefix + 'stack_weight', torch.zeros_like(self.stack_weight))
            state_dict.setdefault(prefix + 'tail_proj.weight', torch.zeros_like(self.tail_proj.weight))
            # A checkpoint made before proprioception reads its rows at zero.
            state_dict.setdefault(prefix + 'proprio_proj.weight', torch.zeros_like(self.proprio_proj.weight))
            state_dict.setdefault(prefix + 'own_head.weight', self.own_head.weight.detach().clone())
            state_dict.setdefault(prefix + 'own_head.bias', self.own_head.bias.detach().clone())
            state_dict.setdefault(prefix + 'percept_proj.weight', torch.zeros_like(self.percept_proj.weight))
            state_dict.setdefault(prefix + 'ask_against.weight', torch.zeros_like(self.ask_against.weight))
            if self.ask_against.bias is not None:
                state_dict.setdefault(prefix + 'ask_against.bias', self.ask_against.bias.detach().clone())
            for name, value in self.when.named_parameters():
                state_dict.setdefault(prefix + 'when.' + name, torch.zeros_like(value))
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @staticmethod
    def _tail_features(cognitive_state, device, dtype):
        """Compact ``[B, 8]`` summary over reserved ``bind_slice`` temporary ``Sigma`` seats."""
        B = int(cognitive_state.symbols.shape[0])
        slice_t = cognitive_state.bind_slice
        if int(slice_t.shape[1]) > 0:
            s = slice_t.detach().to(device=device, dtype=dtype)
            mean_v = s.mean(dim=1)
            max_v = s.amax(dim=1)
            active_frac = (s > 0).to(dtype).mean(dim=1)
            rms = s.square().mean(dim=1).clamp_min(0).sqrt()
            return torch.cat((mean_v, max_v, active_frac, rms), dim=-1)
        return torch.zeros((B, 8), device=device, dtype=dtype)

    def units(self, x, state=None, stack=None, tail=None, proprio=None, percepts=None):
        """The read's units from ``x`` (:meth:`given`), the last look's place
        ``state`` and the STM ``stack``, a state tuple
        (:class:`Memory.STMChunks`) as the parse holds it."""
        hidden = self.first(x)
        if state is not None:
            hidden = hidden + F.linear(state.to(hidden), self.state_weight)
        if tail is not None and hasattr(self, 'tail_proj') and self.tail_proj is not None:
            hidden = hidden + self.tail_proj(tail.to(device=hidden.device, dtype=hidden.dtype))
        if proprio is not None:
            hidden = hidden + self.proprio_proj(proprio.to(device=hidden.device, dtype=hidden.dtype))
        if percepts is not None:
            hidden = hidden + self.percept_proj(percepts.to(device=hidden.device, dtype=hidden.dtype))
        if stack is not None:
            if self.stm_proj is not None:
                from Memory import STMChunks
                flat = STMChunks.flat_view(stack)
                buf = flat.intension.detach().to(hidden)
                valid = flat.valid.to(buf)[..., None]
                ev = flat.evidence.detach().to(buf)
                order_f = ((flat.order + 1).to(buf) * 0.2)[..., None]
                act_f = flat.activity.detach().to(buf)[..., None]
                has_op = (flat.op >= 0).to(buf)[..., None]
                has_child = (flat.children >= 0).any(-1).to(buf)[..., None]
                node_feats = torch.cat((buf, valid, ev, order_f, act_f, has_op, has_child), dim=-1) * valid
                node_emb = F.relu(self.stm_node(node_feats)) * valid
                depth_f = (flat.depth.to(buf) / float(max(1, self.stack[0])))[:, None]
                stm_flat = torch.cat((node_emb.flatten(1), depth_f), dim=-1)
                hidden = hidden + self.stm_proj(stm_flat)
            elif hasattr(self, 'stack_weight') and self.stack_weight.shape[1]:
                from Memory import STMChunks
                hidden = hidden + F.linear(STMChunks.request_view(stack).to(hidden), self.stack_weight)
        return F.relu(hidden)

    def encode_round(self, opened, memory, found, state=None, stack=None, tail=None):
        """Encode one round's shared attention state from field, memory, availability, place, and STM."""
        x = self.given(opened, memory, found)
        return self.units(x, state, stack, tail=tail)

    def encode_cognitive_state(self, cognitive_state, found, state=None, stack=None):
        """Encode one round directly from a unified symbolic :class:`CognitiveState`."""
        base = cognitive_state.effective_base
        has_tail = int(cognitive_state.bind_slots) > 0
        opened_b = cognitive_state.opened[:, :base, :]
        primed_b = cognitive_state.primed[:, :base, :]
        x = self.given(opened_b, primed_b, found)
        tail = self._tail_features(cognitive_state, x.device, x.dtype) if has_tail else None
        proprio = cognitive_state.proprio_slice[..., 0] if int(cognitive_state.proprio_slots) else None
        percepts = None
        if int(cognitive_state.percept_slots):
            span = cognitive_state.percept_range
            rows = torch.cat((cognitive_state.opened[:, span, :1], cognitive_state.symbols[:, span]), -1)
            rows = rows[:, :PERCEPT_SEATS]
            percepts = F.pad(rows, (0, 0, 0, PERCEPT_SEATS - rows.shape[1])).flatten(1)
        return self.units(x, state, stack, tail=tail, proprio=proprio, percepts=percepts)

    def request(self, h):
        """The request ``[V, B, 2]``: learned sought and avoided lanes over concepts."""
        if self.concept_dim > 0:
            W, inv_norm = self._codebook_weights_and_inv_norm(h.device, h.dtype)
            q = self.ask(h)
            q_against = self.ask_against(h)
            if not torch.compiler.is_compiling() and W.numel() > 4_000_000:
                cb = self._codebook_ref()
                logits = _CodebookNormalizedLinear.apply(q, cb, self.rows, inv_norm) + self.ask_bias
                logits_against = _CodebookNormalizedLinear.apply(q_against, cb, self.rows, inv_norm) + self.ask_against_bias
            else:
                logits = _normalized_linear(q, W, inv_norm) + self.ask_bias
                logits_against = _normalized_linear(q_against, W, inv_norm) + self.ask_against_bias
            asked = torch.sigmoid(logits).transpose(0, 1)
            asked_against = torch.sigmoid(logits_against).transpose(0, 1)
        else:
            asked = torch.sigmoid(self.ask(h)).transpose(0, 1)
            asked_against = torch.sigmoid(self.ask_against(h)).transpose(0, 1)
        return torch.stack((asked, asked_against), -1)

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
        model.request_read = RequestRead(
            int(owner.nVectors), width, device='cpu',
            stack=(stm.capacity, stm.concept_dim),
            concept_dim=int(owner.concept_dim),
            codebook=owner.similarity_codebook,
        ).to(device)
    with torch.no_grad():
        model.request_read.set_ask_start(float(TheXMLConfig.get('architecture.requestReadStart')))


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
