"""MTM identity superposition, Markov temporal salience, online type-raising, and summit co-activation.

Implements Sections 2, 3, and 4 of ``doc/plans/2026-12-21-mtm-identity-superposition-and-triangulation.md``:

- **Soft-superposition ``bind()`` & Markov temporal salience:** incoming mentions
  compete across active MTM ``S_1`` identity chains via
  ``P_Markov(c_k | delta_t) * Pi(features(m_t), features(c_k))`` normalized with
  an unexplained reference/bias neuron that absorbs mass for novel individuals.
  Ambiguous mentions stay in soft superposition until subsequent clauses sharpen
  their distribution through ``Pi`` compatibility.
- **Immediate online type-raising:** binding distinct ``S_0`` tokens to the same
  handle (e.g. ``"Alec is he"`` then ``"Greg is he"``) immediately raises the
  handle to an order-``(k + 1)`` disjunctive type over ``{Alec, Greg}`` rather
  than equating ``Alec = Greg``, while the Markov recency prior keeps the newest
  referent dominant and decays older ties before ``Sleep`` / LTM consolidation.
- **Summit co-activation:** at summit (after Ascend, before Descend), active
  references in :class:`CognitiveState` weight each MTM ``S_1`` chain by its
  superposition mass and co-activate its stitched ``S_0`` participants inside
  ``CognitiveState``, driving ordinary ``Sigma``/``Pi`` concept learning purely
  through co-activation.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

import torch
from TemporaryPools import BindSymbolLinks


def _fit_vector(vec: Any, width: int, *, device, dtype) -> torch.Tensor:
    if vec is None:
        return torch.zeros((width,), device=device, dtype=dtype)
    t = torch.as_tensor(vec, device=device, dtype=dtype).reshape(-1)
    if t.numel() >= width:
        return t[:width]
    out = torch.zeros((width,), device=device, dtype=dtype)
    out[:t.numel()] = t
    return out


def pi_compatibility(mention: torch.Tensor, chains: torch.Tensor) -> torch.Tensor:
    """Non-negative ``Pi`` content/type compatibility in ``[0, 1]``.

    Computes normalized positive inner product between ``mention`` ``[D]`` and
    ``chains`` ``[M, D]``. Exact alignment returns ``1.0``; orthogonal or
    opposing feature vectors return ``0.0``.
    """
    m = mention.float()
    c = chains.float()
    m_norm = m.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    c_norm = c.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # Accept one query or a lane batch without mixing lanes in matmul.
    query = m / m_norm
    cos = ((c / c_norm) @ query if m.ndim == 1 else
           ((c / c_norm) * query.unsqueeze(-2)).sum(-1)).clamp(0., 1.)
    valid = (m_norm > 1e-12) & (c_norm.squeeze(-1) > 1e-12)
    return torch.where(valid, cos, 0.).to(mention.dtype)


class MTMIdentitySuperposition(BindSymbolLinks):
    """Per-stream MTM ``S_0``/``S_1`` superposition, online type-raising, and summit co-activation."""

    def __init__(
        self,
        batch_size: int = 1,
        *,
        bind_slots: int = 8,
        where_wires: int = 12,
        max_chains: int = 16,
        max_participants: int = 8,
        width: int = 16,
        markov_decay: float = 0.25,
        novel_bias: float = 0.25,
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__(batch_size, bind_slots=bind_slots, max_members=max_participants,
                         where_wires=where_wires, width=width, device=device, dtype=dtype)
        B = max(1, int(batch_size))
        M = max(2, int(max_chains))
        P = max(2, int(max_participants))
        D = max(1, int(width))

        self.batch_size = B
        self.max_chains = M
        self.max_participants = P
        self.width = D
        self.markov_decay = float(markov_decay)
        self.novel_bias = float(novel_bias)

        # S_1 identity chains per stream
        self.register_buffer('chain_active', torch.zeros((B, M), device=device, dtype=torch.bool), persistent=False)
        self.register_buffer('chain_last_tick', torch.full((B, M), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer('chain_order', torch.zeros((B, M), device=device, dtype=torch.long), persistent=False)
        self.register_buffer('chain_features', torch.zeros((B, M, D), device=device, dtype=dtype), persistent=False)
        self.register_buffer('chain_bind_seat', torch.full((B, M), -1, device=device, dtype=torch.long), persistent=False)

        # Stitched S_0 participants per S_1 chain
        self.register_buffer('part_valid', torch.zeros((B, M, P), device=device, dtype=torch.bool), persistent=False)
        self.register_buffer('part_concept_row', torch.full((B, M, P), -1, device=device, dtype=torch.long), persistent=False)
        self.register_buffer('part_mass', torch.zeros((B, M, P), device=device, dtype=dtype), persistent=False)
        self.register_buffer('part_tick', torch.full((B, M, P), -1, device=device, dtype=torch.long), persistent=False)

        # Host-side symbolic handle/token maps per stream (non-graph metadata for online type-raising)
        self._token_chain: list[dict[Any, int]] = [{} for _ in range(B)]
        self._handles: list[dict[Any, dict[str, Any]]] = [{} for _ in range(B)]
        self._mentions: list[list[dict[str, Any]]] = [[] for _ in range(B)]

    @torch.no_grad()
    def resize_streams(self, batch: int, device=None) -> None:
        new_b = max(1, int(batch))
        target_dev = self.chain_features.device if device is None else torch.device(device)
        if new_b == self.batch_size and target_dev == self.chain_features.device:
            return
        keep = min(self.batch_size, new_b)
        super().resize_streams(new_b, device=target_dev)
        self._token_chain = (self._token_chain[:keep] + [{} for _ in range(max(0, new_b - keep))])
        self._handles = (self._handles[:keep] + [{} for _ in range(max(0, new_b - keep))])
        self._mentions = (self._mentions[:keep] + [[] for _ in range(max(0, new_b - keep))])
        self.batch_size = new_b

    @torch.no_grad()
    def reset(self, stream=None):
        if torch.is_tensor(stream) and stream.dtype == torch.bool:
            stream = stream.nonzero().flatten()
        super().reset(stream)
        if stream is None:
            indices = range(self.batch_size)
        elif isinstance(stream, int):
            indices = (stream,)
        else:
            indices = torch.arange(self.batch_size)[torch.as_tensor(stream, device='cpu')].flatten().tolist()
        for i in indices:
            self._token_chain[i].clear()
            self._handles[i].clear()
            self._mentions[i].clear()

    def _clear_mask(self, mask):
        # A recycled seat cannot keep stitched participants of its former identity.
        n = len(mask)
        seat = self.chain_bind_seat[:n]
        retired = (seat >= 0) & mask.gather(1, seat.clamp(0, self.bind_slots - 1))
        for name, buf in self.named_buffers():
            if name.startswith(('chain_', 'part_')):
                buf[:n].masked_fill_(retired if buf.ndim == 2 else retired[..., None], self._empty(name))
        super()._clear_mask(mask)

    def _clear_slot(self, s, slot):
        mask = torch.zeros_like(self.sigma_active)
        mask[s, slot] = True
        self._clear_mask(mask)

    def _seat_prototype(self, stream, chain):
        # Member zero is the only prototype used by the pump. Keep occurrence
        # evidence and provenance on the other members intact.
        seat = int(self.chain_bind_seat[stream, chain])
        if 0 <= seat < self.bind_slots and self.sigma_ledger[stream, seat]:
            tick = self.chain_last_tick[stream, chain]
            if tick > self.sigma_tick[stream, seat, 0]:
                self.sigma_intension[stream, seat, 0].copy_(self.chain_features[stream, chain])
                self.sigma_tick[stream, seat, 0].copy_(tick)
                self.sigma_order[stream, seat].copy_(self.chain_order[stream, chain])

    def snapshot(self) -> dict[str, Any]:
        import copy
        return {
            'buffers': {name: buf.detach().cpu().clone() for name, buf in self.named_buffers()},
            'token_chain': copy.deepcopy(self._token_chain),
            'handles': copy.deepcopy(self._handles),
            'mentions': copy.deepcopy(self._mentions),
        }

    @torch.no_grad()
    def restore(self, state: Optional[dict[str, Any]], *, device=None) -> None:
        if not state:
            self.reset()
            return
        buffers = state.get('buffers', {})
        if 'chain_active' in buffers:
            self.resize_streams(len(buffers['chain_active']), device=device)
        for name, buf in self.named_buffers():
            if name in buffers:
                buf.copy_(buffers[name].to(device=buf.device, dtype=buf.dtype))
        import copy
        if 'token_chain' in state:
            self._token_chain = copy.deepcopy(state['token_chain'])[:self.batch_size]
            while len(self._token_chain) < self.batch_size:
                self._token_chain.append({})
        if 'handles' in state:
            self._handles = copy.deepcopy(state['handles'])[:self.batch_size]
            while len(self._handles) < self.batch_size:
                self._handles.append({})
        if 'mentions' in state:
            self._mentions = copy.deepcopy(state['mentions'])[:self.batch_size]
            while len(self._mentions) < self.batch_size:
                self._mentions.append([])

    def _alloc_chain(self, stream: int) -> int:
        s = int(stream)
        free = (~self.chain_active[s]).nonzero(as_tuple=False).flatten()
        if free.numel() > 0:
            k = int(free[0].item())
        else:
            # Prefer unseated descriptions over live ledger identities.
            age = self.chain_last_tick[s].masked_fill(self.chain_bind_seat[s] >= 0, torch.iinfo(torch.long).max)
            k = int(age.argmin())
        # Symbolic references are host metadata. Retire them here, before a
        # recycled slot acquires a different meaning, never in the scan.
        tokens = self._token_chain[s]
        for key in tuple(tokens):
            if tokens[key] == k:
                del tokens[key]
        for record in self._handles[s].values():
            members = record['members']
            for key in tuple(members):
                if members[key]['chain'] == k:
                    del members[key]
            if record['type_chain'] == k:
                record['type_chain'] = -1
            if len(members) <= 1:
                record['type_raised'] = False
                record['order'] = next((m['order'] for m in members.values()), 0)
        for mention in self._mentions[s]:
            mention['probs'][k] = 0
        self.chain_bind_seat[s, k] = -1
        return k

    def _read_seats(self, s):
        """At a symbolic read, expose each pump identity once to host choosers.

        The participant lists carry no independent lifetime for a seated
        identity. No host-side enumeration runs in the compiled pump.
        """
        live = self.sigma_ledger[s] & ~self.sigma_scheduled_delete[s]
        for seat in live.nonzero().flatten().tolist():
            active = self.chain_active[s] & (self.chain_bind_seat[s] == seat)
            if active.any():
                k = int(active.long().argmax())
            else:
                k = self._alloc_chain(s)
                self.part_valid[s, k].zero_()
                self.part_mass[s, k].zero_()
                self.chain_active[s, k] = True
                self.chain_bind_seat[s, k] = seat
            self.chain_features[s, k].copy_(self.sigma_intension[s, seat, 0])
            self.chain_last_tick[s, k].copy_(self.sigma_tick[s, seat, 0])
            self.chain_order[s, k].copy_(self.sigma_order[s, seat])


    @torch.no_grad()
    def _add_participant(
        self,
        stream: int,
        chain_idx: int,
        *,
        concept_row: int,
        mass: float,
        tick: int,
    ) -> int:
        s, k = int(stream), int(chain_idx)
        row = int(concept_row)
        valid = self.part_valid[s, k]
        if row >= 0:
            existing = (valid & (self.part_concept_row[s, k] == row)).nonzero(as_tuple=False).flatten()
            if existing.numel() > 0:
                p = int(existing[0].item())
                self.part_mass[s, k, p] = max(float(self.part_mass[s, k, p]), float(mass))
                self.part_tick[s, k, p] = int(tick)
                return p
        free = (~valid).nonzero(as_tuple=False).flatten()
        p = int(free[0].item()) if free.numel() > 0 else int(self.part_tick[s, k].argmin().item())
        self.part_valid[s, k, p] = True
        self.part_concept_row[s, k, p] = row
        self.part_mass[s, k, p] = float(mass)
        self.part_tick[s, k, p] = int(tick)
        return p

    def markov_prior(self, delta_t: torch.Tensor) -> torch.Tensor:
        """Finite-order Markov temporal salience prior ``exp(-decay * max(0, delta_t))``."""
        return torch.exp(-self.markov_decay * delta_t.float().clamp_min(0.0))

    def bind_features(self, mention, chains, delta_t, same_type):
        """The same Markov and Pi factors for a packed menu of MTM seats."""
        prior = self.markov_prior(delta_t)
        compat = pi_compatibility(mention, chains).float() * same_type
        return torch.stack((prior, compat, prior * compat), -1)

    def score_candidates(
        self,
        stream: int,
        features: Any,
        *,
        tick: int,
        novel_bias: Optional[float] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute soft-superposition distribution over active ``S_1`` chains + novel reference neuron.

        Returns ``(chain_probs [max_chains], novel_prob scalar)`` summing to 1.
        """
        s = int(stream)
        dev = self.chain_features.device
        dt = self.chain_features.dtype
        feat = _fit_vector(features, self.width, device=dev, dtype=dt)
        self._read_seats(s)
        active = self.chain_active[s]
        bias = float(self.novel_bias if novel_bias is None else novel_bias)
        bias_t = torch.tensor(max(1e-6, bias), device=dev, dtype=torch.float32)

        if not bool(active.any()):
            return torch.zeros((self.max_chains,), device=dev, dtype=dt), torch.tensor(1.0, device=dev, dtype=dt)

        delta_t = (int(tick) - self.chain_last_tick[s]).clamp_min(0)
        prior = self.markov_prior(delta_t)
        compat = pi_compatibility(feat, self.chain_features[s]).float()
        unnorm = torch.where(active, prior * compat, torch.zeros_like(prior))
        denom = bias_t + unnorm.sum()
        chain_probs = (unnorm / denom).to(dt)
        novel_prob = (bias_t / denom).to(dt)
        return chain_probs, novel_prob

    @torch.no_grad()
    def soft_bind(
        self,
        stream: int,
        features: Any,
        *,
        tick: int,
        concept_row: int = -1,
        order: int = 0,
        bind_seat: int = -1,
        novel_threshold: float = 0.5,
        novel_bias: Optional[float] = None,
    ) -> dict[str, Any]:
        """Introduce a mention in soft superposition across existing MTM chains + novel neuron.

        When the unexplained reference/bias neuron absorbs mass ``>= novel_threshold``
        (or no active chains match), a fresh ``S_1`` chain is allocated for the novel
        individual while preserving soft superposition weights across all candidates.
        """
        s = int(stream)
        dev = self.chain_features.device
        dt = self.chain_features.dtype
        feat = _fit_vector(features, self.width, device=dev, dtype=dt)
        chain_probs, novel_prob = self.score_candidates(s, feat, tick=tick, novel_bias=novel_bias)

        created_chain = -1
        seated = self.chain_active[s] & (self.chain_bind_seat[s] == bind_seat) & (bind_seat >= 0)
        if seated.any():
            k = int(seated.long().argmax())
            if tick >= self.chain_last_tick[s, k]:
                self.chain_features[s, k].copy_(feat)
                self.chain_order[s, k] = max(0, int(order))
                self.chain_last_tick[s, k] = int(tick)
            chain_probs[k] += novel_prob
        elif float(novel_prob) >= float(novel_threshold):
            k = self._alloc_chain(s)
            self.chain_active[s, k] = True
            self.chain_last_tick[s, k] = int(tick)
            self.chain_order[s, k] = max(0, int(order))
            self.chain_features[s, k].copy_(feat)
            self.chain_bind_seat[s, k] = int(bind_seat)
            self.part_valid[s, k].zero_()
            self.part_concept_row[s, k].fill_(-1)
            self.part_mass[s, k].zero_()
            self.part_tick[s, k].fill_(-1)
            if concept_row >= 0:
                self._add_participant(s, k, concept_row=concept_row, mass=float(novel_prob), tick=tick)
            created_chain = k

        # Stitch the mention into every active chain with nonzero superposition mass.
        probs_with_novel = chain_probs.clone()
        if created_chain >= 0:
            probs_with_novel[created_chain] = novel_prob
        for k in range(self.max_chains):
            if not bool(self.chain_active[s, k]):
                continue
            mass = float(probs_with_novel[k])
            if mass <= 1e-6:
                continue
            if k != created_chain:
                # Only update a chain's prototype features and recency when the mention is dominant,
                # so ambiguous mentions in soft superposition do not contaminate competing chains.
                if mass >= 0.5:
                    old = self.chain_features[s, k]
                    self.chain_features[s, k].copy_(old + mass * (feat - old))
                    self.chain_last_tick[s, k] = int(tick)
                if bind_seat >= 0 and created_chain < 0 and not seated.any() and k == int(chain_probs.argmax()):
                    self.chain_bind_seat[s, k] = int(bind_seat)
                if concept_row >= 0:
                    self._add_participant(s, k, concept_row=concept_row, mass=mass, tick=tick)

        for k in range(self.max_chains):
            self._seat_prototype(s, k)
        mention_idx = len(self._mentions[s])
        self._mentions[s].append({
            'tick': int(tick),
            'concept_row': int(concept_row),
            'probs': probs_with_novel.detach().clone(),
            'novel_prob': float(novel_prob),
            'created_chain': created_chain,
        })
        return {
            'mention_idx': mention_idx,
            'chain_probs': probs_with_novel,
            'novel_prob': float(novel_prob),
            'created_chain': created_chain,
        }

    @torch.no_grad()
    def sharpen_mention(
        self,
        stream: int,
        mention_idx: int,
        clause_features: Any,
        *,
        tick: int,
    ) -> torch.Tensor:
        """Sharpen an ambiguous mention's soft superposition via subsequent-clause ``Pi`` compatibility."""
        s = int(stream)
        entry = self._mentions[s][int(mention_idx)]
        dev = self.chain_features.device
        dt = self.chain_features.dtype
        feat = _fit_vector(clause_features, self.width, device=dev, dtype=dt)
        prior = entry['probs'].to(device=dev, dtype=torch.float32)
        compat = pi_compatibility(feat, self.chain_features[s]).float()
        updated = torch.where(self.chain_active[s], prior * compat, torch.zeros_like(prior))
        total = updated.sum()
        if float(total) > 1e-12:
            updated = updated / total
        else:
            updated = prior
        entry['probs'] = updated.to(dt)
        # Propagate sharpened superposition mass onto stitched S_0 participant entries.
        row = entry['concept_row']
        if row >= 0:
            for k in range(self.max_chains):
                if not bool(self.chain_active[s, k]):
                    continue
                valid = self.part_valid[s, k] & (self.part_concept_row[s, k] == row)
                if bool(valid.any()):
                    self.part_mass[s, k, valid] = updated[k].to(dt)
                    self.part_tick[s, k, valid] = int(tick)
        return entry['probs']

    @torch.no_grad()
    def bind_handle(
        self,
        stream: int,
        token_key: Any,
        handle_key: Any,
        *,
        features: Any,
        token_order: int = 0,
        tick: int = 0,
        concept_row: int = -1,
        handle_concept_row: int = -1,
    ) -> dict[str, Any]:
        """Bind an ``S_0`` token to a handle, immediately type-raising on distinct tokens.

        Example: ``bind_handle(0, 'Alec', 'he', ..., tick=1)`` followed by
        ``bind_handle(0, 'Greg', 'he', ..., tick=5)`` keeps ``Alec`` and ``Greg``
        in distinct ``S_0`` chains (never equating them) and immediately raises
        ``'he'`` to an order-``(k + 1)`` disjunctive type over ``{'Alec', 'Greg'}``
        with Markov temporal salience keeping ``'Greg'`` dominant.
        """
        s = int(stream)
        dev = self.chain_features.device
        dt = self.chain_features.dtype
        feat = _fit_vector(features, self.width, device=dev, dtype=dt)

        # Ensure the S_0 token owns its own distinct chain (never merged with another token).
        token_map = self._token_chain[s]
        if token_key in token_map:
            t_chain = token_map[token_key]
            self.chain_last_tick[s, t_chain] = int(tick)
            self.chain_features[s, t_chain].copy_(feat)
        else:
            t_chain = self._alloc_chain(s)
            token_map[token_key] = t_chain
            self.chain_active[s, t_chain] = True
            self.chain_last_tick[s, t_chain] = int(tick)
            self.chain_order[s, t_chain] = max(0, int(token_order))
            self.chain_features[s, t_chain].copy_(feat)
            self.chain_bind_seat[s, t_chain] = -1
            self.part_valid[s, t_chain].zero_()
            self.part_concept_row[s, t_chain].fill_(-1)
            self.part_mass[s, t_chain].zero_()
            self.part_tick[s, t_chain].fill_(-1)
        if concept_row >= 0:
            self._add_participant(s, t_chain, concept_row=concept_row, mass=1.0, tick=tick)

        # Update or type-raise the handle.
        handles = self._handles[s]
        rec = handles.get(handle_key)
        if rec is None:
            rec = {
                'order': max(0, int(token_order)),
                'type_raised': False,
                'handle_concept_row': int(handle_concept_row),
                'members': {},
                'type_chain': -1,
            }
            handles[handle_key] = rec
        elif handle_concept_row >= 0:
            rec['handle_concept_row'] = int(handle_concept_row)

        rec['members'][token_key] = {
            'chain': t_chain,
            'order': max(0, int(token_order)),
            'tick': int(tick),
            'concept_row': int(concept_row),
        }

        if len(rec['members']) > 1:
            max_member_order = max(m['order'] for m in rec['members'].values())
            rec['order'] = max_member_order + 1
            rec['type_raised'] = True
            # Maintain a dedicated order-(k+1) S_1 disjunctive chain for the raised handle.
            h_chain = rec['type_chain']
            if h_chain < 0 or not bool(self.chain_active[s, h_chain]):
                h_chain = self._alloc_chain(s)
                rec['type_chain'] = h_chain
                self.chain_active[s, h_chain] = True
                self.part_valid[s, h_chain].zero_()
                self.part_concept_row[s, h_chain].fill_(-1)
                self.part_mass[s, h_chain].zero_()
                self.part_tick[s, h_chain].fill_(-1)
            self.chain_order[s, h_chain] = rec['order']
            self.chain_last_tick[s, h_chain] = int(tick)
            dist = self.handle_distribution(s, handle_key, at_tick=tick)
            # Disjunctive feature vector weighted by Markov recency, and stitched participants.
            disj_feat = torch.zeros((self.width,), device=dev, dtype=dt)
            if rec['handle_concept_row'] >= 0:
                self._add_participant(s, h_chain, concept_row=rec['handle_concept_row'], mass=1.0, tick=tick)
            for m in dist['members']:
                disj_feat = disj_feat + float(m['weight']) * self.chain_features[s, m['chain']]
                if m['concept_row'] >= 0:
                    self._add_participant(s, h_chain, concept_row=m['concept_row'], mass=float(m['weight']), tick=m['tick'])
            self.chain_features[s, h_chain].copy_(disj_feat)
            return dist

        # Single referent so far: also stitch handle concept row onto the token's chain for co-activation.
        if handle_concept_row >= 0:
            self._add_participant(s, t_chain, concept_row=handle_concept_row, mass=1.0, tick=tick)
        return self.handle_distribution(s, handle_key, at_tick=tick)

    @torch.no_grad()
    def bind_perception(self, stream, token, handle, *, features, concept_row, tick):
        """Bind the perceived symbol for this discourse."""
        self.bind_handle(stream, token, handle, features=features, tick=tick, concept_row=concept_row)
        chain = self._token_chain[stream][token]
        if self.chain_bind_seat[stream, chain] >= 0:
            return
        slot = self._reserve_slot(stream)
        if slot < 0:
            return
        self._clear_slot(stream, slot)
        self.chain_bind_seat[stream, chain] = slot
        self.sigma_active[stream, slot] = True
        self.sigma_kind[stream, slot] = self.KIND_BIND
        self.sigma_order[stream, slot] = 0
        self.sigma_concept_row[stream, slot, 0] = concept_row
        self.sigma_intension[stream, slot, 0].copy_(self.chain_features[stream, chain])
        self.sigma_weight[stream, slot, 0] = 1.
        self.link_valid[stream, slot, 0] = True

    def are_equated(self, stream: int, token_a: Any, token_b: Any) -> bool:
        """Return whether two ``S_0`` tokens share the same underlying identity chain."""
        s = int(stream)
        token_map = self._token_chain[s]
        if token_a not in token_map or token_b not in token_map:
            return False
        return token_map[token_a] == token_map[token_b]

    def handle_distribution(
        self,
        stream: int,
        handle_key: Any,
        *,
        at_tick: Optional[int] = None,
    ) -> dict[str, Any]:
        """Return the Markov-weighted referent distribution for ``handle_key`` at ``at_tick``."""
        s = int(stream)
        rec = self._handles[s].get(handle_key)
        if rec is None:
            return {'handle': handle_key, 'order': 0, 'type_raised': False, 'members': (), 'dominant': None}
        members = rec['members']
        now = max((m['tick'] for m in members.values()), default=0) if at_tick is None else int(at_tick)
        raw = []
        for tok, info in members.items():
            dt = max(0, now - info['tick'])
            w = float(torch.exp(torch.tensor(-self.markov_decay * dt)))
            raw.append((tok, info, w))
        total = sum(w for _, _, w in raw) or 1.0
        scored = [
            {
                'token': tok,
                'chain': info['chain'],
                'order': info['order'],
                'tick': info['tick'],
                'concept_row': info['concept_row'],
                'weight': w / total,
                'raw_salience': w,
            }
            for tok, info, w in raw
        ]
        scored.sort(key=lambda item: (-item['weight'], -item['tick']))
        return {
            'handle': handle_key,
            'order': rec['order'],
            'type_raised': rec['type_raised'],
            'members': tuple(scored),
            'dominant': (scored[0]['token'] if scored else None),
        }

    def coactivate_at_summit(
        self,
        cog_state,
        *,
        gain: float = 1.0,
    ):
        """Run MTM summit co-activation over ``CognitiveState`` (after Ascend, before Descend).

        1. Active references in ``cog_state.symbols`` weight each active MTM ``S_1`` chain
           by the strongest active reference on that chain (base concept rows and optional
           ``bind_slice`` seat).
        2. Each weighted ``S_1`` chain co-activates all of its stitched ``S_0`` participants
           inside ``cog_state.symbols`` proportional to ``gain * chain_weight * part_mass``.
        """
        tree = self.attach(cog_state, snapshot=False)
        return cog_state if tree is None else tree.ascend(cog_state, gain=gain)

    def attach(self, cog_state, *, snapshot=True):
        """Address the active chains once. A descent can outlive a bind edit."""
        symbols = cog_state.symbols
        batch = min(len(symbols), self.batch_size)
        base = int(cog_state.effective_base)
        if not batch or not base:
            return None
        rows = self.part_concept_row[:batch].to(symbols.device)
        valid = (self.chain_active[:batch, :, None].to(symbols.device)
                 & self.part_valid[:batch].to(symbols.device) & (rows >= 0) & (rows < base))
        mass = self.part_mass[:batch].to(symbols)[..., None]
        seat = self.chain_bind_seat[:batch].to(symbols.device) if cog_state.bind_slots else None
        if snapshot and seat is not None:
            seat = seat.clone()
        # clamp and the boolean expression above already own their storage.
        return MTMTree(rows.clamp(0, base - 1), valid, mass.clone() if snapshot else mass, seat)


class MTMTree(NamedTuple):
    """Sparse S0 -> S1 -> S0 edges, shared by the two directions of a tick."""
    rows: torch.Tensor
    valid: torch.Tensor
    mass: torch.Tensor
    seat: Optional[torch.Tensor]

    def waking(self, simulated):
        """Exclude imaginary evidence and requests from the shared chain snapshot."""
        mask = simulated[:len(self.rows), None, None]
        return self._replace(valid=self.valid & ~mask)

    def messages(self, activity, valid, *, bind=None, gain=1.):
        # All chains see the same input. A shared child cannot relay a
        # newly received message to another chain in this tick.
        drive = (activity * self.mass).masked_fill(~valid[..., None], -torch.inf).amax(2)
        if bind is not None:
            seat = self.seat
            count = bind.size(1)
            address = seat.clamp(0, count - 1)[..., None].expand(-1, -1, 2)
            held = bind.gather(1, address)
            drive = torch.where(((seat >= 0) & (seat < count))[..., None],
                                torch.maximum(drive, held), drive)
        live = valid.any(-1) & (drive.abs().sum(-1) > 0)
        drive = torch.where(live[..., None], drive, 0.)
        source = (float(gain) * drive[:, :, None] * self.mass).clamp(0., 1.)
        return source.masked_fill(~(valid & live[..., None])[..., None], -torch.inf).flatten(1, 2)

    def ascend(self, cog_state, *, gain=1.):
        """Complete cross-order returns before any AC winner is finalized."""
        symbols = cog_state.symbols
        batch = len(self.rows)
        index = self.rows.flatten(1)[..., None].expand(-1, -1, 2)
        activity = symbols[:batch].gather(1, index).reshape(*self.rows.shape, 2)
        bind = cog_state.bind_slice[:batch] if self.seat is not None else None
        source = self.messages(activity, self.valid, bind=bind, gain=gain)
        out = symbols[:batch].scatter_reduce(1, index, source, 'amax')
        if batch < len(symbols):
            out = torch.cat((out, symbols[batch:]), 0)
        return cog_state.with_symbols(out)

    def descend(self, focus, geometry, size):
        """Expand compact requests and associated targets in one physical scatter."""
        batch, width, _ = focus.shape
        n = len(self.rows)
        if not width or not size or not len(geometry.inverse):
            return geometry.expand_rows(focus.transpose(0, 1), size)
        # Only admitted requests drive chains. Neither padding, bind seats
        # nor ascending evidence can turn an open request into a named one.
        cap = min(size, len(geometry.inverse))
        address = geometry.inverse[self.rows.clamp_max(cap - 1)]
        valid = self.valid & (self.rows < cap) & (address >= 0) & (address < width)
        index = address.clamp(0, width - 1).flatten(1)[..., None].expand(-1, -1, 2)
        activity = focus[:n].gather(1, index).reshape(*self.rows.shape, 2)
        messages = self.messages(activity, valid).to(focus)
        rows = self.rows.flatten(1).clamp_max(size)
        if n < batch:
            rows = torch.nn.functional.pad(rows, (0, 0, 0, batch-n), value=size)
            messages = torch.nn.functional.pad(messages, (0, 0, 0, 0, 0, batch-n))
        target = torch.where(geometry.live & (geometry.rows < size), geometry.rows, size)
        indices = torch.cat((target.expand(batch, -1), rows), 1)
        values = torch.cat((focus, messages), 1)
        result = focus.new_zeros(batch, size + 1, 2).scatter_reduce(
            1, indices[..., None].expand_as(values), values, 'amax')
        return result[:, :size].transpose(0, 1)
