"""Native individual folds and legacy sparse coding of change coordinates.

Individuals occupy ordinary concept rows; their witnesses are retained LTM
occurrences. Only B owns a dictionary and a sparse-coding objective, pending
its temporal-difference teacher. Addresses and word spellings never enter
a numerical identity score.
"""
from dataclasses import dataclass
import io
import math

import torch
from torch import nn
from torch.nn import functional as F


def _pack_state(state):
    """Keep the model's tensor-only weight contract for variable metadata."""
    stream = io.BytesIO()
    torch.save(state, stream)
    return torch.frombuffer(bytearray(stream.getvalue()), dtype=torch.uint8).clone()


def _unpack_state(state):
    if torch.is_tensor(state):
        if state.dtype != torch.uint8 or state.ndim != 1:
            raise ValueError('invalid independent-component metadata tensor')
        return torch.load(io.BytesIO(bytes(state.detach().cpu().tolist())),
                          map_location='cpu', weights_only=True)
    return state


@dataclass(frozen=True)
class SparseEncoding:
    codes: torch.Tensor
    reconstruction: torch.Tensor
    residual: torch.Tensor


class ColumnDictionary(nn.Module):
    """Native signatures, relevance and witnesses; no sparse inference or admission."""
    def __init__(self, dimension):
        super().__init__()
        if dimension < 1:
            raise ValueError('column dimension must be positive')
        self.dimension = int(dimension)
        self.directions = nn.ParameterDict()
        self.relevance = nn.ParameterDict()
        self.register_buffer('_anchor', torch.empty(0), persistent=False)
        self._witnesses = {}
        self._next_id = 1
        self.admissions = []

    @property
    def ids(self):
        return tuple(int(key) for key in self.directions)

    def matrix(self, features=None):
        if not self.directions:
            width = self.dimension if features is None else len(features)
            return self._anchor.new_zeros(0, width)
        values = F.normalize(torch.stack(tuple(self.directions.values())), dim=-1)
        return values if features is None else values.index_select(-1, features)

    def pruning_candidates(self):
        """Item 5 consumes these values; this owner never deletes a concept."""
        return tuple(int(key) for key, scale in self.relevance.items()
                     if float(scale.detach()) <= 0)

    def access_count(self, identity):
        return len(self._witnesses.get(int(identity), ()))

    def get_extra_state(self):
        return _pack_state(dict(version=1, dimension=self.dimension, next_id=self._next_id,
                    witnesses={key: sorted(value, key=repr) for key, value in self._witnesses.items()}))

    def set_extra_state(self, state):
        state = _unpack_state(state)
        if state.get('version') != 1 or state.get('dimension') != self.dimension:
            raise ValueError('incompatible independent-component dictionary checkpoint')
        self._next_id = int(state['next_id'])
        self._witnesses = {int(key): set(value) for key, value in state.get('witnesses', {}).items()}

    def prepare_checkpoint(self, state_dict, prefix):
        for name, target in (('directions.', self.directions), ('relevance.', self.relevance)):
            for key, value in state_dict.items():
                if key.startswith(prefix + name):
                    local = key[len(prefix + name):]
                    shape = (self.dimension,) if name == 'directions.' else ()
                    if (not local.isdigit() or int(local) <= 0 or str(int(local)) != local
                            or not torch.is_tensor(value) or tuple(value.shape) != shape
                            or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
                        raise ValueError('invalid independent-component column checkpoint')
                    if local not in target:
                        target[local] = nn.Parameter(torch.zeros_like(value, device=self._anchor.device))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        self.prepare_checkpoint(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

class SparseDictionary(ColumnDictionary):
    """Legacy B innovation coding, pending its temporal-difference teacher.

    Greedy support is added only while it lowers the remainder. Sparse energy
    and recurrence apply to changes, never to A's individual signatures.
    """
    def __init__(self, dimension, *, max_sources, prior_scale, mint_threshold,
                 recurrence=4):
        super().__init__(dimension)
        if dimension < 1 or max_sources < 1 or recurrence < 1:
            raise ValueError('component dimensions, source count and recurrence must be positive')
        if not math.isfinite(prior_scale) or prior_scale <= 0:
            raise ValueError('the sparsity prior scale must be finite and positive')
        if not math.isfinite(mint_threshold) or mint_threshold <= 0:
            raise ValueError('the component mint threshold must be finite and positive')
        self.dimension, self.max_sources = int(dimension), int(max_sources)
        self.prior_scale, self.mint_threshold = float(prior_scale), float(mint_threshold)
        self.recurrence = int(recurrence)
        self._pending = []

    def encode(self, values, *, features=None, max_sources=None):
        width = self.dimension if features is None else len(features)
        if values.shape[-1] != width:
            raise ValueError('component observations must use the declared event coordinates')
        matrix = self.matrix(features).to(values)
        if not len(matrix):
            return SparseEncoding(values.new_zeros(*values.shape[:-1], 0),
                                  torch.zeros_like(values), values)
        scales = torch.stack(tuple(self.relevance.values())).clamp_min(0).to(values)
        projected = values @ matrix.T
        count = min(self.max_sources if max_sources is None else int(max_sources), len(matrix))
        if count < 1:
            raise ValueError('a component observation needs a positive source ceiling')
        selected = torch.empty(*values.shape[:-1], 0, dtype=torch.long, device=values.device)
        used = torch.zeros_like(projected, dtype=torch.bool)
        coefficients = torch.zeros_like(projected)
        reconstruction, residual = torch.zeros_like(values), values
        continuing = torch.ones(values.shape[:-1], dtype=torch.bool, device=values.device)
        for step in range(count):
            score = ((residual @ matrix.T) * scales).abs().masked_fill(used, -torch.inf)
            next_column = score.argmax(-1, keepdim=True)
            selected = torch.cat((selected, next_column), -1)
            active = matrix[selected]
            if getattr(self, 'naive', False):
                gram = active @ active.transpose(-1, -2)
                ridge = torch.eye(step + 1, device=values.device, dtype=values.dtype) * 1e-6
                coordinates = torch.linalg.solve(gram + ridge,
                    projected.gather(-1, selected).unsqueeze(-1)).squeeze(-1)
            else:
                from SigmaPi4 import cgls_solve_free
                active_t = active.transpose(-1, -2)
                coordinates = cgls_solve_free(
                    lambda c: (c.unsqueeze(-2) @ active).squeeze(-2),
                    lambda r: (r.unsqueeze(-2) @ active_t).squeeze(-2),
                    values,
                    steps=max(12, 2 * (step + 1)),
                    damping=1e-6,
                )
            sparse = F.softshrink(coordinates, self.prior_scale) * scales[selected]
            proposed = torch.zeros_like(projected).scatter(-1, selected, sparse)
            recovered = proposed @ matrix
            remainder = values - recovered
            energy = residual.square().sum(-1)
            tolerance = torch.finfo(values.dtype).eps * values.square().sum(-1).clamp_min(1.)
            continuing = continuing & (remainder.square().sum(-1) < energy - tolerance)
            coefficients = torch.where(continuing[..., None], proposed, coefficients)
            reconstruction = torch.where(continuing[..., None], recovered, reconstruction)
            residual = values - reconstruction
            used = used.scatter(-1, next_column, True)
        return SparseEncoding(coefficients, reconstruction, residual)

    def loss(self, population, *, features=None, source_limits=None):
        """Mean sparse-coding energy over the population, independent of batching."""
        if not population.numel():
            return population.sum() * 0
        # Sum over coordinates, mean over observations: adding unused event
        # capacity cannot make a residual or its admission threshold smaller.
        limits = ([self.max_sources] * len(population) if source_limits is None else list(source_limits))
        if len(limits) != len(population) or any(count < 1 for count in limits):
            raise ValueError('one positive grammar source ceiling is required per observation')
        reconstruction, sparse_prior = population.new_zeros(()), population.new_zeros(())
        for count in sorted(set(limits)):
            rows = torch.tensor([i for i, limit in enumerate(limits) if limit == count],
                                device=population.device, dtype=torch.long)
            encoded = self.encode(population.index_select(0, rows), features=features, max_sources=count)
            reconstruction = reconstruction + .5 * encoded.residual.square().sum() / len(population)
            sparse_prior = sparse_prior + self.prior_scale * encoded.codes.abs().sum() / len(population)
        if not self.directions:
            return reconstruction
        matrix = self.matrix()
        gram = matrix @ matrix.T
        off_diagonal = gram - torch.diag_embed(gram.diagonal())
        coherence = off_diagonal.square().sum() / max(1, len(matrix) * (len(matrix) - 1))
        scales = torch.stack(tuple(self.relevance.values())).clamp_min(0)
        relevance_prior = self.prior_scale * scales.mean()
        return reconstruction + sparse_prior + self.prior_scale * coherence + relevance_prior

    @torch.no_grad()
    def observe(self, value, *, witness, prediction=None, allocate=None, max_sources=None, allow_mint=True):
        """Admit unexplained recurring content after a kept closing, as an effect.

        ``allocate`` reserves an order-one native concept or returns None when
        its physical inventory is full. No trial calls this method. Pending
        prototypes retain at most the recurrence count's distinct witnesses.
        """
        if value.shape != (self.dimension,) or not bool(torch.isfinite(value).all()):
            raise ValueError('component admission needs one finite event-coordinate vector')
        encoded = self.encode(value, max_sources=max_sources)
        for identity, used in zip(self.ids, encoded.codes.ne(0).tolist()):
            if used:
                self._witnesses.setdefault(identity, set()).add(witness)
        if not allow_mint:
            return
        # Witness the whole observed row, but admit only the part of its
        # surprise that existing columns cannot explain.
        surprise = value if prediction is None else value - prediction
        residual = self.encode(surprise, max_sources=max_sources).residual
        if float(residual.norm()) <= self.mint_threshold:
            return
        direction = F.normalize(residual.detach().to(self._anchor), dim=-1)
        if self.directions:
            # Shrinkage can leave a large residual parallel to an admitted
            # direction. It witnesses that source again in either orientation.
            similarity, index = (self.matrix() @ direction).abs().max(0)
            if float(similarity) >= 1 - self.mint_threshold:
                self._witnesses.setdefault(self.ids[int(index)], set()).add(witness)
                return
        pending = next((entry for entry in self._pending
                        if float((entry['direction'] @ direction).abs()) >= 1 - self.mint_threshold), None)
        if pending is None:
            pending = dict(direction=direction.clone(), witnesses=[])
            self._pending.append(pending)
        if witness in pending['witnesses']:
            return
        if len(pending['witnesses']) < self.recurrence:
            pending['witnesses'].append(witness)
        if len(pending['witnesses']) < self.recurrence:
            return
        identity = self._next_id if allocate is None else allocate(pending['direction'])
        if identity is None:
            return
        key = str(int(identity))
        if int(identity) <= 0 or key in self.directions:
            raise ValueError('component admission requires a fresh positive native concept identity')
        self.directions[key] = nn.Parameter(pending['direction'].clone())
        self.relevance[key] = nn.Parameter(self._anchor.new_tensor(1.))
        self._witnesses[int(identity)] = set(pending['witnesses'])
        self._next_id = max(self._next_id, int(identity) + 1)
        self._pending = [entry for entry in self._pending if entry is not pending]
        self.admissions.append(int(identity))

    def get_extra_state(self):
        state = _unpack_state(super().get_extra_state())
        state['pending'] = [dict(direction=entry['direction'].detach().cpu(),
                                 witnesses=list(entry['witnesses'])) for entry in self._pending]
        return _pack_state(state)

    def set_extra_state(self, state):
        state = _unpack_state(state)
        super().set_extra_state(state)
        self._pending = [dict(direction=entry['direction'].to(self._anchor),
                              witnesses=list(entry['witnesses'])) for entry in state.get('pending', ())]

class EventChart:
    """Order-zero event coordinates, with independent evidence lanes.

    Only the conceptual content enters this chart. Native and outer address
    bands never become independent components. The chart's code snapshot is
    detached; the current observation may carry a graph.
    """
    def __init__(self, rows, codes, *, capacity, content_width, meaning_start=None,
                 meaning_pairs=None, pole_stride=None):
        self.rows = rows.to(dtype=torch.long, device=codes.device)
        self.capacity, self.content_width = int(capacity), int(content_width)
        self.meaning_start, self.meaning_pairs = meaning_start, meaning_pairs
        self.pole_stride = meaning_pairs if pole_stride is None else pole_stride
        self.width = codes.shape[-1]
        if meaning_start is None:
            self.basis = F.normalize(codes[..., :content_width].detach(), dim=-1)
        else:
            self.basis = F.normalize(codes[..., meaning_start:meaning_start + meaning_pairs].detach(), dim=-1)
        self.features = torch.cat((self.rows, self.rows + self.capacity))

    def project(self, values):
        if self.meaning_start is None:
            positive = values[..., :self.content_width] @ self.basis.T.to(values)
            negative = torch.zeros_like(positive)
        else:
            start, count = self.meaning_start, self.meaning_pairs
            positive = values[..., start:start + count] @ self.basis.T.to(values)
            offset = start + self.pole_stride
            negative = values[..., offset:offset + count] @ self.basis.T.to(values)
        return torch.cat((positive, negative), -1)

    def expand(self, values):
        shape = (*values.shape[:-1], 2 * self.capacity)
        indices = self.features.to(values.device).expand(*values.shape[:-1], -1)
        return values.new_zeros(shape).scatter(-1, indices, values)

    def render(self, values, *, like=None):
        count = len(self.rows)
        positive, negative = values[..., :count], values[..., count:]
        shape = (*values.shape[:-1], self.width)
        result = values.new_zeros(shape) if like is None else like.detach().clone()
        if self.meaning_start is None:
            result[..., :self.content_width] = positive @ self.basis.to(values)
        else:
            start, pairs = self.meaning_start, self.meaning_pairs
            result[..., start:start + pairs] = positive @ self.basis.to(values)
            offset = start + self.pole_stride
            result[..., offset:offset + pairs] = negative @ self.basis.to(values)
        return result


class IndependentComponents(nn.Module):
    """ConceptualSpace owns A, B and their occurrence-addressed statistics.

    LTM remains the observation store. The only added durable population is
    the surprise in identified column coordinates, not sentence input traces.
    The bounded situation supplies candidates; this owner never scans LTM to
    choose a referent. Admission occurs solely on committed observations.
    """
    def __init__(self, owner, *, weight, prior_scale, mint_threshold, recurrence=4):
        super().__init__()
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('independence weight must be finite and nonnegative')
        object.__setattr__(self, 'owner', owner)
        self.weight = float(weight)
        self.capacity = int(owner.nVectors)
        options = dict(prior_scale=prior_scale, mint_threshold=mint_threshold, recurrence=recurrence)
        self.verbs = SparseDictionary(3 * self.capacity, max_sources=1, **options)
        self._innovations = {}
        self._chart = None
        # Native witness rows cannot outnumber the constructed codebook seats.
        self.register_buffer('_basis_rows', torch.full((self.capacity,), -1, dtype=torch.long), persistent=False)
        self._basis_count = 0
        self._basis_revision = None
        self._observation_revision = None
        self._retained_witnesses = frozenset()
        self._inventory_rebuilds = self._witness_rebuilds = 0
        self.admission_drops = 0
        from ReferenceClose import ReferenceClose
        self.reference_close = ReferenceClose(self)

    @property
    def source_capacity(self):
        return int(getattr(self.owner, 'stm_capacity', getattr(self.owner.stm, 'capacity', 8)))

    def getParameters(self):
        return list(self.parameters())

    def begin_forward(self):
        """One pre-reading dictionary and LTM population snapshot for both trials."""
        from Spaces import _concept_alloc_of
        owner = self.owner
        basis = owner.similarity_codebook
        alloc = _concept_alloc_of(owner)
        layer = alloc.layer()
        revision = (id(layer._tensor_row_keys), len(layer._tensor_row_keys),
                    getattr(layer, '_record_revision', 0), owner._order_caps(),
                    len(alloc.retired))
        if revision != self._basis_revision:
            rows = sorted(row for row in layer._tensor_row_keys if owner._order0_inventory_row(row))
            if len(rows) > self.capacity:
                raise RuntimeError('component witness rows exceed constructed capacity')
            self._basis_count = len(rows)
            self._basis_rows[:len(rows)].copy_(self._basis_rows.new_tensor(rows))
            self._basis_revision = revision
            self._inventory_rebuilds += 1
        indices = self._basis_rows[:self._basis_count]
        codes = basis.lookup_rows(indices).detach() if len(indices) else basis.W[:0].detach()
        derived = getattr(basis, 'mereology', None)
        self._chart = EventChart(indices, codes, capacity=self.capacity,
            content_width=int(owner.nWhat),
            meaning_start=None if derived is None else derived.percept_event_width,
            meaning_pairs=None if derived is None else derived.meaning_pairs,
            pole_stride=None if derived is None else derived.reserved_pairs)
        store = owner._closed_clause_store()
        if store is not None:
            retained = [store.row_name(row) for row in range(len(store))]
            revision = (id(store.slots),store.slots._version,len(store))
        else:
            retained, revision = (), None
        if revision != self._observation_revision:
            self._retained_witnesses = frozenset(map(int, retained))
            self._observation_revision = revision
            self._witness_rebuilds += 1
        self._innovations = {identity: value for identity, value in self._innovations.items()
                             if identity in self._retained_witnesses}

    def _ready(self):
        if self._chart is None:
            self.begin_forward()
        return self._chart

    @property
    def individual_ids(self):
        from IdentityRows import individuals
        return individuals(self.owner)

    def column_point(self, identity):
        from IdentityRows import point
        return point(self.owner, identity)

    def role_orders(self, meaning):
        """A reference or the retained bank address types a role; never its cosine."""
        result = torch.full((3,), -1, device=meaning.roles.device, dtype=torch.long)
        if getattr(meaning, 'symbol_orders', None) is not None:
            index = meaning.symbol_logits.detach().sigmoid().amax(-1).argmax()
            result[0] = meaning.symbol_orders[index]
        else:
            for role, reference in enumerate(getattr(meaning, 'role_refs', (None,)*3)):
                if reference is not None:
                    result[role] = self.owner._concept_source_order(reference)
        return result

    def innovation(self, observation, prediction, *, orders, prediction_orders):
        """Project each typed role within its order, then subtract scalar readings."""
        from IdentityRows import coordinates, point
        axes = F.normalize(torch.stack([coordinates(self.owner, point(self.owner, cid))
                                        for cid in self.individual_ids]), dim=-1)
        native = orders.new_tensor([self.owner._concept_source_order(cid) for cid in self.individual_ids])
        observed = (observation @ axes.T.to(observation)) * (orders[:, None] == native)
        expected = (prediction @ axes.T.to(prediction)) * (prediction_orders[:, None] == native)
        values = observed - expected.to(observed)
        rows = [self.owner._concept_row_of(cid) for cid in self.individual_ids]
        if any(row is None for row in rows):
            raise RuntimeError('an identity has lost its native conceptual row')
        indices = torch.tensor(rows, dtype=torch.long, device=values.device).expand(3, -1)
        return values.new_zeros(3, self.capacity).scatter(-1, indices, values).flatten()

    def cost(self, meanings, predictions, active, *, clauses=None):
        """Legacy B energy only; A receives no sparse-coding pressure."""
        chart = self._ready()
        like = chart.basis
        past = list(self._innovations.values())
        changes = (torch.stack([value.to(like) for value in past]) if past else
                   like.new_zeros(0, 3 * self.capacity))
        losses = []
        for b, meaning in enumerate(meanings):
            loss = like.new_zeros(())
            if meaning is not None:
                prediction = predictions[b] if predictions is not None else None
                if prediction is not None and self.individual_ids:
                    residual = self.innovation(meaning.roles.detach(), prediction.roles.detach(),
                        orders=self.role_orders(meaning), prediction_orders=self.role_orders(prediction)).detach()
                    loss = self.verbs.loss(torch.cat((changes, residual[None]), 0))
                elif len(changes):
                    loss = self.verbs.loss(changes)
            losses.append(loss)
        return torch.where(active, torch.stack(losses), 0.)

    @torch.no_grad()
    def _allocate_change(self, direction):
        from Spaces import _concept_alloc_of
        owner = self.owner
        try:
            owner._preflight_concept_row(1)
            owner._preflight_concept_allocation(1, context='change component')
        except RuntimeError:
            self.admission_drops += 1
            return None
        identity = owner.new_concept(order=1)
        alloc = _concept_alloc_of(owner)
        alloc.settle(identity)
        if owner._csw_concept_row(1, identity) is None:
            raise RuntimeError('component inventory changed after allocation preflight')
        return identity

    @torch.no_grad()
    def commit(self, row, meaning, prediction=None):
        if getattr(self.owner, '_online_learning_frozen', False):
            return
        chart = self._ready()
        if not len(chart.rows):
            return
        if prediction is None or not self.individual_ids:
            return
        store = self.owner._closed_clause_store()
        occurrence = store.occurrence_of(row)
        identity = store.row_name(row) if isinstance(row, int) else store.row(row)['row_id']
        witness = (occurrence, int(store.names_issued))
        before = {id(p) for p in self.parameters()}
        # A's individuals were admitted from the kept NP occurrences at this
        # close. Whole-row residual recurrence is not individual identity.
        # The deferred order-two mechanism owns cross-document recurrence.
        residual = self.innovation(meaning.roles.detach(), prediction.roles.detach(),
            orders=self.role_orders(meaning), prediction_orders=self.role_orders(prediction))
        self._innovations[identity] = residual.detach().clone()
        self.verbs.observe(residual, witness=witness,
            allocate=self._allocate_change)
        model = getattr(self.owner, '_model', None)
        if model is not None:
            model.__dict__.setdefault('_fresh_synthesis_params', []).extend(
                p for p in self.parameters() if id(p) not in before)

    def candidate_frames(self, frames):
        """Working identities over the retained addresses, computed on read."""
        from dataclasses import replace
        result = {}
        records = self.reference_close.context_records(frames)
        for identity, value in self.reference_close.individuals(records).items():
            address = self.reference_close.address(identity)
            if address is None:
                continue
            frame = frames[value['position'][0]]
            result[address] = replace(frame, point=value['content'])
        return tuple(result.items())[-self.source_capacity:]

    def candidates(self, frames):
        return tuple(identity for identity, _ in self.candidate_frames(frames))

    def pruning_candidates(self):
        return dict(verbs=self.verbs.pruning_candidates())

    @torch.no_grad()
    def migrate_identity_rows(self):
        """Validate native identity content after every checkpoint restore."""
        from IdentityRows import validate_retained
        validate_retained(self.owner)
        store = self.owner._closed_clause_store()
        if store is not None:
            store._participant_cache = None

    def get_extra_state(self):
        return _pack_state(dict(version=1, innovations=self._innovations, admission_drops=self.admission_drops))

    def set_extra_state(self, state):
        state = _unpack_state(state)
        if state.get('version') != 1:
            raise ValueError('incompatible independent-component population checkpoint')
        self._innovations = state['innovations']
        self.admission_drops = int(state['admission_drops'])
        self._chart = None
        self._basis_revision = self._observation_revision = None

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # A pre-6.5 checkpoint has no component parameters or recurrence yet.
        if not any(key.startswith(prefix) for key in state_dict):
            for name, value in self.state_dict().items():
                state_dict[prefix + name] = value
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
