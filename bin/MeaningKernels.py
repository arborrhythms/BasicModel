"""Lane-preserving grammar maps and identity actions on the meaning block.

The form carrier has no parameters. Counts belong to a composition, not to
a word or a conceptual seat. Numerical methods here never inspect memory.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


def centroid(values, counts=None, *, whole=None):
    if len(values) == 1:
        parts = values[0]
    elif counts is None:
        counts = tuple(torch.ones_like(value[..., :1]) for value in values)
        parts = sum(values) / len(values)
    else:
        counts = tuple(torch.as_tensor(n, device=value.device, dtype=value.dtype)
                       for value, n in zip(values, counts))
        counts = tuple(n[..., None] if n.ndim == value.ndim-1 else n
                       for n, value in zip(counts, values))
        parts = sum(value * n for value, n in zip(values, counts)) / sum(counts).clamp_min(1)
    if whole is None:
        return parts
    from FormCentroids import as_whole
    mean, total, carrier = as_whole(whole)
    presence = torch.where(total < 1, total, torch.ones_like(total))
    # The lerp preserves exact common rails. The direct presence carrier
    # gives its complete derivative without a reciprocal-small-mass edge.
    value = parts * (1-presence*.5) + carrier*.5
    rails = torch.lerp(parts.detach(), mean.detach(), presence.detach()*.5)
    centered = rails + (value-value.detach())
    return torch.where(total > 0, centered, parts)


def uncenter(parent, whole):
    """Invert the presence-weighted whole contribution before splitting."""
    from FormCentroids import as_whole
    mean, total, carrier = as_whole(whole)
    presence = torch.where(total < 1, total, torch.ones_like(total))
    value = (parent-carrier*.5)/(1-presence*.5)
    # The exact mean keeps common rails exact in the inverse too. Preserve
    # the direct carrier's pullback without a normalized-mean derivative.
    half_presence = presence.detach()*.5
    rails = (parent.detach()-mean.detach()*half_presence)/(1-half_presence)
    parts = rails + (value-value.detach())
    return torch.where(total > 0, parts, parent)


def split_centroid(parent, known, counts, *, known_right=True, whole=None):
    if whole is not None:
        parent = uncenter(parent, whole)
    left, right = (torch.as_tensor(n, device=parent.device, dtype=parent.dtype) for n in counts)
    if left.ndim == parent.ndim-1:
        left, right = left[..., None], right[..., None]
    a, b = (left, right) if known_right else (right, left)
    return (parent * (a + b) - known * b) / a.clamp_min(torch.finfo(parent.dtype).tiny)


def exact_initial(value, transformed, neutral):
    """Exact identity value with the map's derivative at its neutral element."""
    return torch.where(neutral, transformed + (value - transformed).detach(), transformed)


class LaneKernel(nn.Module):
    """One chart-affine kernel, shared by two independent evidence lanes.

    The head's diagonal is positive, so a known context has an exact inverse.
    For a determiner this is a multiplicative (pi) fold in chart coordinates;
    the marker begins at the multiplicative identity.
    """
    def __init__(self, width):
        super().__init__()
        if width <= 0 or width % 2:
            raise ValueError('a meaning kernel requires two equal evidence lanes')
        size = width // 2
        self.log_scale = nn.Parameter(torch.zeros(size))
        self.context = nn.Parameter(torch.zeros(size, size))
        self.bias = nn.Parameter(torch.zeros(size))

    def forward(self, head, other=None, *, inverse=False):
        from Layers import cube_chart, cube_unchart
        lanes = head.unflatten(-1, (2, -1))
        scale = self.log_scale.clamp(-4, 4).exp()
        shift = self.bias
        if other is not None:
            shift = shift + F.linear(cube_chart(other.unflatten(-1, (2, -1))), self.context)
        result = cube_unchart((cube_chart(lanes) - shift) / scale if inverse else
                             cube_chart(lanes) * scale + shift).flatten(-2)
        neutral = (self.log_scale == 0).all() & (self.bias == 0).all() & (self.context == 0).all()
        return exact_initial(head, result, neutral)


def _reflection_directions(vectors):
    """A reflection depends only on direction. Scale by an exact power of two
    before forming the squared norm. Two shifts also cover subnormal inputs
    without requiring their reciprocal to fit in the working precision.
    """
    _, exponent = torch.frexp(vectors.abs().amax(-1, keepdim=True))
    half = torch.div(exponent, 2, rounding_mode='floor')
    one = torch.ones_like(vectors[..., :1])
    return vectors * torch.ldexp(one, -half) * torch.ldexp(one, half - exponent)


def householder(vectors):
    """Orthogonal product; a zero reflection vector is the identity."""
    size = vectors.shape[-1]
    eye = torch.eye(size, dtype=vectors.dtype, device=vectors.device)
    result = eye.expand(*vectors.shape[:-2], size, size)
    for vector in _reflection_directions(vectors).unbind(-2):
        norm = vector.square().sum(-1, keepdim=True)
        projected = (result @ vector[..., None])[..., 0]
        result = result - 2 * projected[..., :, None] * vector[..., None, :] / torch.where(norm > 0, norm, 1.)[..., None]
    return result


def householder_action(values, vectors, *, transpose=False, mask=None):
    """Apply the same product of reflections without its dense matrix.

    Q = H1 ... Hk: Q.T acts in forward reflection order, Q in reverse.
    The carried evidence lanes add one axis beside the vector coordinates.
    When ``mask`` is provided (shape ``[..., dim]``), each reflection vector is
    restricted to active coordinates before normalizing/applying so inactive
    coordinates stay strictly fixed and active coordinates get an exact
    orthogonal reflection on the active subspace.
    """
    if mask is not None:
        m = mask.to(dtype=vectors.dtype, device=vectors.device).unsqueeze(-2)
        vectors = vectors * m
    reflections = _reflection_directions(vectors).unbind(-2)
    for vector in reflections if transpose else reversed(reflections):
        norm = vector.square().sum(-1, keepdim=True)
        projected = (values * vector[..., None, :]).sum(-1, keepdim=True)
        values = values - 2 * projected * vector[..., None, :] / torch.where(norm > 0, norm, 1.)[..., None, :]
    return values


class VerbGroups(nn.Module):
    """Learned bases with host-owned fit witnesses and verb assignments."""
    def __init__(self, size, capacity=24, reflections=4, fit=.1):
        super().__init__()
        if capacity < 1 or reflections < 2 or reflections % 2 or not math.isfinite(fit) or fit < 0:
            raise ValueError('verb bases require positive capacity, paired reflections and nonnegative fit')
        vectors = torch.zeros(capacity, reflections, size)
        for i in range(reflections):
            vectors[:, i, (i // 2) % size] = 1
        self.vectors = nn.Parameter(vectors)
        self.capacity, self.fit = int(capacity), float(fit)
        self.assignments, self.witnesses, self.reports = {}, {}, []
        self.used = 0

    def forward(self, group):
        eye = torch.eye(self.vectors.shape[-1], device=self.vectors.device, dtype=self.vectors.dtype)
        if not torch.compiler.is_compiling() and not bool((group >= 0).any()):
            # An entirely unknown group denotes I. Avoid retaining batched
            # dense reflection intermediates which the mask would discard.
            # The empty sum preserves the original zero parameter gradient
            # (and therefore optimizer momentum updates) without a basis.
            zero = self.vectors.reshape(-1)[:0].sum()
            return (eye + zero).expand(*group.shape, *eye.shape)
        # Keep a scalar group as a tensor index inside nested cond/while
        # graphs; scalar subscription otherwise extracts an unbacked integer.
        vectors = self.vectors.index_select(0, group.clamp(0, self.capacity-1).reshape(-1))
        selected = householder(vectors.reshape(*group.shape, *self.vectors.shape[1:]))
        return torch.where((group >= 0)[..., None, None], selected, eye)

    def observe(self, verb, occurrence, residuals, current):
        """A distinct third failed fit chooses a retained basis or opens one."""
        residuals = tuple(float(x) for x in residuals)
        if (len(residuals) != self.capacity or not math.isfinite(current) or current < 0
                or not all(math.isfinite(x) and x >= 0 for x in residuals)):
            raise ValueError('one finite residual is required for each verb basis')
        report = dict(verb=verb, occurrence=occurrence, residual=float(current),
                      group=self.assignments.get(verb, -1), capacity=False)
        self.reports.append(report)
        if current <= self.fit:
            self.witnesses.pop(verb, None)
            return report
        witnesses = self.witnesses.setdefault(verb, [])
        if occurrence not in witnesses:
            witnesses.append(occurrence)
        if len(witnesses) < 3:
            return report
        best = min(range(self.used), key=lambda i: residuals[i]) if self.used else None
        if best is None or residuals[best] > self.fit:
            if self.used < self.capacity:
                best, self.used = self.used, self.used + 1
            else:
                report['capacity'] = True
        self.assignments[verb] = report['group'] = best
        self.witnesses.pop(verb, None)
        return report

    def get_extra_state(self):
        from IndependentComponents import _pack_state
        return _pack_state(dict(version=1, used=self.used, assignments=dict(self.assignments),
                    witnesses={key: tuple(value) for key, value in self.witnesses.items()}))

    def prepare_checkpoint(self, state, prefix):
        # The first swap freeze wrote the host dictionary directly. Keep
        # that readable while honoring the model's tensor-only envelope.
        from IndependentComponents import _pack_state
        key = prefix + '_extra_state'
        if key in state and not torch.is_tensor(state[key]):
            state[key] = _pack_state(state[key])

    def set_extra_state(self, state):
        from IndependentComponents import _unpack_state
        state = _unpack_state(state)
        if (state.get('version') != 1 or type(state.get('used')) is not int
                or not 0 <= state['used'] <= self.capacity):
            raise ValueError('invalid verb-group checkpoint')
        assignments = dict(state['assignments'])
        if any(type(v) is not int or not 0 <= v < state['used'] for v in assignments.values()):
            raise ValueError('invalid verb-group assignment')
        witnesses = {key: list(value) for key, value in state['witnesses'].items()}
        if any(len(value) >= 3 or len(value) != len(set(value)) for value in witnesses.values()):
            raise ValueError('invalid verb-group recurrence witnesses')
        self.used, self.assignments, self.witnesses = state['used'], assignments, witnesses
        self.reports = []


class MeaningBasis(nn.Module):
    """The verb phrase's reflections, read from its object's meaning."""
    def __init__(self, width, *, reflections=4):
        super().__init__()
        if width <= 0 or width % 2 or reflections < 2 or reflections % 2:
            raise ValueError('a meaning basis requires paired lanes and reflections')
        size = width // 2
        vectors = torch.zeros(reflections, size, width)
        for i in range(reflections):
            vectors[i, (i // 2) % size, (i // 2) % size] = 1
            vectors[i, (i // 2) % size, size + (i // 2) % size] = 1
        self.vectors = nn.Parameter(vectors)

    def read(self, meaning):
        size = self.vectors.shape[1]
        support = meaning.unflatten(-1, (2, size)).ne(0).any(-2)
        vectors = F.linear(meaning, self.vectors.flatten(0, 1)).unflatten(-1, self.vectors.shape[:2])
        return vectors * support[..., None, :], support

    def forward(self, meaning):
        vectors, support = self.read(meaning)
        return householder(vectors), support


class MeaningAction(nn.Module):
    """Gain on each lane, in a carried phrase basis or the verb's group basis."""
    def __init__(self, width, *, capacity=24, reflections=4, fit=.1, modifier=False):
        super().__init__()
        if width <= 0 or width % 2:
            raise ValueError('a meaning action requires two equal lanes')
        size = width // 2
        self.readout = nn.Parameter(torch.zeros(size, width))
        self.groups = VerbGroups(size, 1 if modifier else capacity, reflections, fit)
        # The verb operator owns the object basis. Change reads that same
        # module through the phrase's retained source reference.
        object.__setattr__(self, 'object_basis', None)
        self.modifier = modifier
        try:
            from util import TheXMLConfig
            self.naive = bool(TheXMLConfig.get('architecture.naive', default=False))
        except Exception:
            self.naive = False

    def bind_basis(self, basis):
        object.__setattr__(self, 'object_basis', basis)

    def _carried_object(self, value, present):
        if value is not None and self.object_basis is None:
            if present is None:
                raise ValueError('an object basis requires the verb operator that owns it')
            torch._assert_async(~present.any(), 'a phrase carries an undeclared object basis')
            return None, None
        return value, present

    def spectrum(self, verb):
        raw = F.linear(verb, self.readout)
        sparse = raw.sign() * (raw.abs() - .1).clamp_min(0)
        return (raw + (sparse-raw).detach()).clamp(-4, 4)

    def basis(self, value, *, object_value=None, group=None, object_present=None):
        size = self.readout.shape[0]
        eye = torch.eye(size, dtype=value.dtype, device=value.device)
        q = eye if group is None else self.groups(group)
        if self.modifier:
            q = self.groups(torch.zeros((), dtype=torch.long, device=value.device))
        support = torch.ones_like(value[..., :size], dtype=torch.bool)
        if object_value is not None:
            object_q, support = self.object_basis(object_value)
            if object_present is None:
                q = object_q
            else:
                q = torch.where(object_present[..., None, None], object_q, q)
                support = torch.where(object_present[..., None], support, True)
        return q, support

    def _basis_action(self, chart, *, object_value=None, group=None,
                      object_present=None, transpose=False):
        # Forward action needs Q times two vectors, not every column of Q.
        # Each saved intermediate is [..., 2, size], instead of [..., size,
        # size]. The inverse below still constructs its restricted SPD solve.
        if self.modifier:
            group = torch.zeros((), dtype=torch.long, device=chart.device)
        result = chart
        if group is not None:
            vectors = self.groups.vectors.index_select(0, group.clamp(0, self.groups.capacity-1).reshape(-1))
            vectors = vectors.reshape(*group.shape, *self.groups.vectors.shape[1:])
            selected = householder_action(chart, vectors, transpose=transpose)
            result = torch.where((group >= 0)[..., None, None], selected, chart)
        if object_value is not None:
            vectors, _ = self.object_basis.read(object_value)
            selected = householder_action(chart, vectors, transpose=transpose)
            result = selected if object_present is None else torch.where(
                object_present[..., None, None], selected, result)
        return result

    def forward(self, value, verb, *, object_value=None, group=None,
                object_present=None, inverse=False):
        from Layers import cube_chart, cube_unchart
        object_value, object_present = self._carried_object(object_value, object_present)
        # Unknown groups and absent objects have exactly the identity basis.
        # Eager evaluation need not build a dense matrix for that masked path.
        # The compiled path retains the tensor-only general expression.
        neutral_basis = object_value is None and group is None
        if not self.modifier and neutral_basis:
            w = self.spectrum(verb)
            lanes = value.unflatten(-1, (2, -1))
            chart = cube_chart(lanes, bounded=False)
            result = torch.where(lanes != 0, cube_unchart(chart * ((-w if inverse else w).exp()[..., None, :])), 0.).flatten(-2)
            return exact_initial(value, result, (w == 0).all(-1, keepdim=True))
        if inverse and self.naive:
            q, allowed = self.basis(value, object_value=object_value, group=group,
                                    object_present=object_present)
        else:
            allowed = torch.ones_like(value[..., :self.readout.shape[0]], dtype=torch.bool)
            if object_value is not None:
                allowed = object_value.unflatten(-1, (2, self.readout.shape[0])).ne(0).any(-2)
                if object_present is not None:
                    allowed = torch.where(object_present[..., None], allowed, True)
        w = self.spectrum(verb) * allowed
        size = w.shape[-1]
        lanes = value.unflatten(-1, (2, size))
        present = lanes.ne(0)
        chart = torch.where(present, cube_chart(lanes, bounded=False), 0.)
        basis = dict(object_value=object_value, group=group, object_present=object_present)
        if inverse:
            if self.naive:
                # Debug-only naive path: dense SPD matrix + torch.linalg.solve_ex.
                action = (q * w.exp()[..., None, :]) @ q.transpose(-1, -2)
                mask = present[..., :, None] & present[..., None, :]
                restricted = torch.where(mask, action[..., None, :, :], 0.) + torch.diag_embed((~present).to(value))
                solved, info = torch.linalg.solve_ex(restricted, chart[..., None], check_errors=False)
                torch._assert_async((info == 0).all(), 'meaning action inverse is singular')
                changed = solved[..., 0]
            else:
                from SigmaPi4 import householder_masked_pcg
                changed = householder_masked_pcg(
                    lambda v, transpose=False: self._basis_action(v, transpose=transpose, **basis),
                    w,
                    chart,
                    present,
                    steps=10,
                )
        else:
            projected = self._basis_action(chart, transpose=True, **basis)
            changed = self._basis_action(projected*w.exp()[..., None, :], **basis)
        result = torch.where(present, cube_unchart(changed), 0.).flatten(-2)
        result = torch.where(allowed[..., None, :].expand_as(lanes).flatten(-2), result, value)
        return exact_initial(value, result, (w == 0).all(-1, keepdim=True))

    def teacher(self, before, observed, verb, **basis):
        """Score both directions of one observed transition with the same verb weights."""
        from MemoryState import distance
        before, observed, verb = before.detach(), observed.detach(), verb.detach()
        forward = distance(self(before, verb, **basis), observed, before)
        backward = distance(self(observed, verb, inverse=True, **basis), before, observed)
        return (forward + backward) * .5


class HouseholderTemporalVerb(nn.Module):
    """Solve-free SVD temporal verb map ``W = Q_out @ diag(d) @ Q_in^T``.

    Parameterizes orthogonal input and output factors ``Q_in`` and ``Q_out``
    as sequential Householder reflection products with signed diagonal gains
    ``d`` (plus optional verb conditioning). Reversal computes the exact
    1-pass Moore-Penrose pseudoinverse ``Q_in @ D^+ @ Q_out^T`` without dense
    ``[dim, dim]`` materialization or any ``torch.linalg`` solve.

    When ``mask`` is supplied (shape ``[..., dim]``), each reflection vector is
    restricted to active coordinates *before* forming/applying its reflection so
    inactive coordinates are annihilated and active coordinates see an exact
    subspace-restricted orthogonal SVD whose 1-pass reverse is its exact
    Moore-Penrose pseudoinverse.
    """

    def __init__(
        self,
        dim: int,
        *,
        reflections: int = 8,
        verb_dim: int | None = None,
        zero_tol: float = 1e-6,
        damp: float = 0.0,
        init_gain: float = 1.0,
        identity_init: bool = False,
    ):
        super().__init__()
        self.dim = int(dim)
        self.reflections = int(reflections)
        self.zero_tol = float(zero_tol)
        self.damp = float(damp)
        if self.dim <= 0:
            raise ValueError('HouseholderTemporalVerb requires positive dim')
        if self.reflections < 0:
            raise ValueError('HouseholderTemporalVerb requires nonnegative reflections')
        if identity_init:
            if self.reflections % 2:
                raise ValueError('identity_init requires an even number of reflections')
            v_in = torch.zeros(self.reflections, self.dim)
            v_out = torch.zeros(self.reflections, self.dim)
            for i in range(self.reflections):
                v_in[i, (i // 2) % self.dim] = 1.0
                v_out[i, (i // 2) % self.dim] = 1.0
        elif self.reflections > 0:
            v_in = F.normalize(torch.randn(self.reflections, self.dim), dim=-1)
            v_out = F.normalize(torch.randn(self.reflections, self.dim), dim=-1)
        else:
            v_in = torch.empty(0, self.dim)
            v_out = torch.empty(0, self.dim)
        self.v_in = nn.Parameter(v_in)
        self.v_out = nn.Parameter(v_out)
        self.gains = nn.Parameter(torch.full((self.dim,), float(init_gain)))
        if verb_dim is not None:
            from SigmaPiOperator import SignedSigmaMap
            self.verb_readout = SignedSigmaMap(int(verb_dim), self.dim)
            with torch.no_grad():
                self.verb_readout.weight.zero_()
                self.verb_readout.bias.zero_()
        else:
            self.verb_readout = None

    def diagonal(self, *, verb=None, mask=None):
        """Return signed diagonal gains ``d`` masked to active coordinates."""
        d = self.gains
        if verb is not None and self.verb_readout is not None:
            d = d + self.verb_readout(verb)
        if mask is not None:
            d = torch.where(mask.to(dtype=torch.bool, device=d.device), d, torch.zeros_like(d))
        return d

    def _apply_q(self, x, vectors, *, transpose=False, mask=None):
        if vectors.shape[-2] == 0:
            return torch.where(mask.to(dtype=torch.bool, device=x.device), x, torch.zeros_like(x)) if mask is not None else x
        return householder_action(x.unsqueeze(-2), vectors, transpose=transpose, mask=mask).squeeze(-2)

    def forward(self, x, *, verb=None, mask=None, inverse=False):
        """Apply ``y = W x`` (or its exact 1-pass Moore-Penrose pseudoinverse if ``inverse=True``)."""
        if inverse:
            return self.reverse(x, verb=verb, mask=mask)
        if mask is not None:
            x = torch.where(mask.to(dtype=torch.bool, device=x.device), x, torch.zeros_like(x))
        d = self.diagonal(verb=verb, mask=mask)
        h = self._apply_q(x, self.v_in, transpose=True, mask=mask)
        h = h * d
        return self._apply_q(h, self.v_out, transpose=False, mask=mask)

    def reverse(self, y, *, verb=None, mask=None):
        """Apply the exact 1-pass solve-free Moore-Penrose pseudoinverse ``W^+ y = Q_in D^+ Q_out^T y``."""
        if mask is not None:
            y = torch.where(mask.to(dtype=torch.bool, device=y.device), y, torch.zeros_like(y))
        d = self.diagonal(verb=verb, mask=mask)
        active = d.abs() > self.zero_tol
        if self.damp > 0.0:
            d_inv = torch.where(active, d / (d * d + self.damp * self.damp), torch.zeros_like(d))
        else:
            d_inv = torch.where(active, 1.0 / torch.where(active, d, torch.ones_like(d)), torch.zeros_like(d))
        h = self._apply_q(y, self.v_out, transpose=True, mask=mask)
        h = h * d_inv
        return self._apply_q(h, self.v_in, transpose=False, mask=mask)

    def dense_weight(self, *, verb=None, mask=None):
        """Materialize ``W = Q_out @ diag(d) @ Q_in^T`` for tests and inspection."""
        d = self.diagonal(verb=verb, mask=mask)
        v_in, v_out = self.v_in, self.v_out
        if mask is not None:
            m = mask.to(dtype=v_in.dtype, device=v_in.device).unsqueeze(-2)
            v_in = v_in * m
            v_out = v_out * m
        q_in = householder(v_in)
        q_out = householder(v_out)
        w = (q_out * d[..., None, :]) @ q_in.transpose(-1, -2)
        if mask is not None:
            active_2d = mask.to(dtype=torch.bool, device=w.device)
            active_pair = active_2d[..., :, None] & active_2d[..., None, :]
            w = torch.where(active_pair, w, torch.zeros_like(w))
        return w
