"""Scalar Bellman / Viterbi credit assignment and cross-round graph detachment.

Replaces cross-round backpropagation through time with:
1. ``detach_carry`` at round boundaries so each round retains only 1-step local
   gradients into its policy, critic, and 1-hop perceptual/conceptual heads.
2. ``bellman_trace_backup``: pure device-tensor backward sweep computing
   per-segment cost-to-go returns ``G_t``, baseline/critic advantages, and the
   1-step critic regression loss with zero host reads and no cross-sentence
   bleed in ``S > 1`` bricks.
3. ``tree_bellman_backup``: reverse-topological tree Bellman backup over
   resident STM parent->child links so binary/unary reductions route terminal
   credit directly to their constituent operand subtrees.
"""

from __future__ import annotations

import torch


def detach_carry(value):
    """Recursively detach tensor leaves in nested loop carries without host reads."""
    if torch.is_tensor(value):
        return value.detach()
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    if isinstance(value, tuple):
        if hasattr(value, '_fields'):
            return type(value)(*(detach_carry(v) for v in value))
        return tuple(detach_carry(v) for v in value)
    if isinstance(value, list):
        return [detach_carry(v) for v in value]
    if isinstance(value, dict):
        return {k: detach_carry(v) for k, v in value.items()}
    return value


def bellman_trace_backup(
    step_costs: torch.Tensor,
    terminal_cost: torch.Tensor,
    taken: torch.Tensor,
    *,
    gamma: float = 1.0,
    values: torch.Tensor | None = None,
    td_lambda: float = 1.0,
    segment_ids: torch.Tensor | None = None,
    num_segments: int = 1,
):
    """Backward scalar Bellman backup along active rounds ``[B, R]``.

    Parameters
    ----------
    step_costs : torch.Tensor ``[B, R]``
        Immediate detached scalar cost incurred at each round (round cost +
        illegal penalty + optional detached local prediction error).
    terminal_cost : torch.Tensor ``[B]`` or ``[B, S]`` or ``[B, R]``
        Terminal outcome cost per stream (if ``[B]``), per segment (if
        ``[B, S]`` with ``segment_ids``), or already placed per round (``[B, R]``).
    taken : torch.Tensor ``[B, R]`` bool
        True for executed rounds up to each sentence's ``done``.
    values : torch.Tensor | None ``[B, R]``
        Optional scalar outlook predictions ``V_phi(s_t)`` with local gradients.
    td_lambda : float
        Eligibility trace mixing factor in ``[0, 1]`` (``1.0`` = exact Monte
        Carlo trajectory return; ``< 1.0`` blends bootstrapped ``V(s_{t+1})``).
    segment_ids : torch.Tensor | None ``[B, R]`` long
        Segment/sentence index per round for ``S > 1`` bricks. Prevents returns
        from bleeding across sentence boundaries within the same brick.

    Returns
    -------
    advantages : torch.Tensor ``[B, R]`` (detached)
    targets : torch.Tensor ``[B, R]`` (detached cost-to-go ``G_t``)
    critic_loss : torch.Tensor | None ``[B]`` (``0.5 * MSE(V_t, G_t)`` on taken rounds)
    """
    B, R = taken.shape
    dtype = step_costs.dtype if step_costs.is_floating_point() else torch.float32
    device = taken.device
    costs = step_costs.detach().to(device=device, dtype=dtype)

    if terminal_cost.ndim == 2 and terminal_cost.shape == (B, R):
        term_per_round = terminal_cost.detach().to(device=device, dtype=dtype)
        use_direct_terminal = True
    else:
        use_direct_terminal = False
        if terminal_cost.ndim == 1:
            term_seg = terminal_cost.detach().to(device=device, dtype=dtype)[:, None]
        elif terminal_cost.ndim == 2:
            term_seg = terminal_cost.detach().to(device=device, dtype=dtype)
        else:
            raise ValueError(f"Unsupported terminal_cost shape {tuple(terminal_cost.shape)}")

    if segment_ids is None:
        seg = torch.zeros((B, R), dtype=torch.long, device=device)
    else:
        seg = segment_ids.to(device=device, dtype=torch.long).clamp_min(0)

    # Map each turn to the next taken turn, skipping holes. A segment
    # change terminates the edge even if the same id reappears later.
    terminal = term_per_round if use_direct_terminal else term_seg.gather(
        1, seg.clamp_max(term_seg.size(1) - 1))
    turn = torch.arange(R, device=device).expand(B, R)
    ordered = torch.where(taken, turn, R).sort(1).values
    rank = taken.long().cumsum(1)
    following = torch.nn.functional.pad(ordered, (0, 1), value=R).gather(1, rank)
    index = following.clamp_max(max(R - 1, 0))
    linked = taken & (following < R) & (seg == seg.gather(1, index))
    # Compose affine Bellman updates in parallel. Each pass doubles the
    # distance represented by a column. A terminal column has slope zero.
    lam = float(td_lambda) if values is not None and td_lambda < 1. else 1.
    base = torch.where(linked, 0., terminal)
    if lam != 1.:
        critic = values.detach().to(device=device, dtype=dtype)
        base = torch.where(linked, (1. - lam) * critic.gather(1, index), base)
    targets = torch.where(taken, costs + float(gamma) * base, 0.)
    slope = linked.to(dtype) * (float(gamma) * lam)
    distance = 1
    while distance < R:
        targets = torch.where(linked, targets + slope * targets.gather(1, index), targets)
        if distance * 2 < R:
            linked = linked & linked.gather(1, index)
            slope = slope * slope.gather(1, index)
            index = index.gather(1, index)
        distance *= 2

    if values is not None:
        val_f = values.to(device=device, dtype=dtype)
        advantages = torch.where(taken, targets - val_f.detach(), 0.0)
        sq_err = torch.where(taken, (val_f - targets).square(), 0.0)
        denom = taken.sum(-1).to(dtype).clamp_min(1.0)
        critic_loss = 0.5 * sq_err.sum(-1) / denom
        return advantages.detach(), targets, critic_loss

    # Leave-one-out per-round batch baseline when no learned critic head is attached.
    masked_g = torch.where(taken, targets, 0.0)
    peers = (taken.sum(0) - taken.long()).to(dtype).clamp_min(1.0)
    baseline = (masked_g.sum(0, keepdim=True) - masked_g) / peers.unsqueeze(0)
    advantages = torch.where(taken, masked_g - baseline, 0.0)
    return advantages.detach(), targets, None


@torch.no_grad()
def tree_bellman_backup(
    node_costs: torch.Tensor,
    terminal_cost: torch.Tensor,
    parent_left: torch.Tensor,
    parent_right: torch.Tensor,
    valid_nodes: torch.Tensor,
    root_slot: torch.Tensor,
) -> torch.Tensor:
    """Propagate scalar terminal cost top-down along a static STM parse tree ``[B, N]``.

    Unlike a purely linear clock-time sweep, a binary reduction node ``p = (u, v)``
    distributes its future return directly to both constituent child subtrees ``u``
    and ``v`` in reverse topological order without host reads.
    """
    B, N = valid_nodes.shape
    dtype = node_costs.dtype if node_costs.is_floating_point() else torch.float32
    device = valid_nodes.device
    costs = torch.where(valid_nodes, node_costs.to(device=device, dtype=dtype), 0.0)
    node_ret = torch.zeros((B, N), device=device, dtype=dtype)

    safe_root = root_slot.clamp(0, max(0, N - 1))
    has_root = (root_slot >= 0) & (root_slot < N)
    if N > 0:
        root_vals = torch.where(has_root, terminal_cost.to(device=device, dtype=dtype), 0.0)
        node_ret.scatter_add_(1, safe_root[:, None], root_vals[:, None])

    ar = torch.arange(B, device=device)
    for idx in range(N - 1, -1, -1):
        live = valid_nodes[:, idx]
        ret_p = torch.where(live, node_ret[:, idx] + costs[:, idx], 0.0)
        node_ret[:, idx] = ret_p
        for child_col in (parent_left[:, idx], parent_right[:, idx]):
            has_c = live & (child_col >= 0) & (child_col < N)
            c_safe = child_col.clamp(0, max(0, N - 1))
            add_v = torch.where(has_c, ret_p, 0.0)
            node_ret[ar, c_safe] = node_ret[ar, c_safe] + add_v
    return node_ret


from typing import NamedTuple


class Decision(NamedTuple):
    episode: torch.Tensor
    action: torch.Tensor
    predicted: torch.Tensor
    cost: torch.Tensor
    features: torch.Tensor


class Bellman(NamedTuple):
    """A pending transition per lane, plus one deferred outcome per segment."""
    pending: Decision
    final: Decision
    change: torch.Tensor
    coverage: torch.Tensor
    witnesses: torch.Tensor
    errors: torch.Tensor

    @classmethod
    def empty(cls, like, lanes, episodes, actions, width):
        def blank(shape):
            x = like.new_zeros(shape, dtype=torch.float32)
            return Decision(x.long() - 1, x.long() - 1, x, x.clone(), x.new_zeros(*shape, width))
        w = like.new_zeros(actions, width, dtype=torch.float32)
        return cls(blank((lanes,)), blank((lanes, episodes)), w, w.new_zeros(actions),
                   torch.zeros_like(w), w.new_zeros(actions))

    def _learn(self, record, target, valid):
        action = record.action.reshape(-1).clamp_min(0)
        active = (valid & (record.action >= 0)).reshape(-1)
        delta = torch.where(active, (target - record.predicted).reshape(-1), 0.)
        features = torch.where(active[:, None], record.features.reshape(len(action), -1), 0.)
        update = features * (delta / (features.square().sum(1) + 1.e-6))[:, None]
        if torch.compiler.is_compiling():
            # MLX has no index_put lowering. Reduce lanes of the same
            # action together, keeping the accumulator in fp32 under AMP.
            rows = torch.arange(self.change.size(0), device=action.device)
            route = (rows[:, None] == action).float()
            with torch.autocast(action.device.type, enabled=False):
                return self._replace(change=self.change + route @ update.float(),
                    coverage=self.coverage + (route * active.float()).sum(1),
                    witnesses=self.witnesses + route @ features.float(),
                    errors=self.errors + (route * delta).sum(1))
        return self._replace(
            change=self.change.index_add(0, action, update),
            coverage=self.coverage.index_add(0, action, active.float()),
            witnesses=self.witnesses.index_add(0, action, features),
            errors=self.errors.index_add(0, action, delta))

    def drain(self, terminal):
        """Archive before a rollover or cutoff, without looking at the next episode."""
        old = self.pending
        mask = terminal & (old.action >= 0)
        at = torch.arange(self.final.action.size(1), device=mask.device)
        write = mask[:, None] & (old.episode[:, None] == at)
        final = Decision(*(torch.where(write[..., None] if x.ndim == 2 else write, x[:, None], slot)
                           for x, slot in zip(old, self.final)))
        return self._replace(pending=old._replace(action=torch.where(mask, -1, old.action)), final=final)

    def observe(self, q, legal, action, episode, active, cost, features, gamma=1.):
        live = active & legal.any(-1)
        state = self.drain(~live | (episode != self.pending.episode))
        minimum = q.masked_fill(~legal, torch.inf).amin(-1)
        continuation = torch.where(live, minimum, 0.)
        state = state._learn(state.pending, state.pending.cost + gamma * continuation, live)
        picked = legal & (torch.arange(q.size(1), device=q.device) == action[:, None])
        valid = live & picked.any(1)
        selected = torch.where(picked, q, 0.).sum(1)
        return state._replace(pending=Decision(episode, torch.where(valid, action, -1),
            torch.where(valid, selected, 0.).float(), cost.float(), features.float()))

    def finish(self, terminal_cost):
        state = self.drain(self.pending.action >= 0)
        return state._learn(state.final, state.final.cost + terminal_cost, state.final.action >= 0)


def pump_transition(state, q, legal, chosen, episode, active, cost, features, closed):
    """Single pure region for the pending decision and any closing lanes."""
    return state.observe(q, legal, chosen, episode, active, cost, features).drain(closed)


class CostTape(NamedTuple):
    """Realized choices, frozen until SentenceCredit supplies the terminal cost."""
    state: torch.Tensor
    action: torch.Tensor
    cost: torch.Tensor
    episode: torch.Tensor
    active: torch.Tensor
    motor: torch.Tensor

    @classmethod
    def empty(cls, like, capacity, lanes, width):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(capacity, lanes, *shape, dtype=dtype, device=like.device)
        return cls(zeros(width), zeros(dtype=torch.long)-1, zeros(),
                   zeros(dtype=torch.long), zeros(dtype=torch.bool), zeros(dtype=torch.long)-1)

    def record(self, turn, features, action, cost, episode, active, motor):
        """Seat each lane in its own sentence page, including asynchronous closes."""
        cap, width = self.active.shape
        batch = action.size(0)
        lane = torch.arange(batch, device=action.device)
        page = episode.clamp(0, width // batch - 1)
        # The stream limit forces close before cap. Park inactive writes
        # outside the live prefix so padding cannot overwrite the last action.
        slot = torch.where(active, turn, cap - 1) * width + page * batch + lane

        def put(bank, value):
            flat = bank.flatten(0, 1)
            return flat.index_copy(0, slot, value.detach().to(bank)).view_as(bank)

        return CostTape(put(self.state, features), put(self.action, torch.where(active, action, -1)),
                        put(self.cost, cost), put(self.episode, episode), put(self.active, active),
                        put(self.motor, torch.where(active, motor, -1)))

    def returns(self, terminal, horizon, max_step, max_terminal=1., successor=None):
        """Exact segmented suffix returns. A shorter external page may supply
        (next Q, legal, episode) to bootstrap lanes continuing past its cut.
        """
        scale = 1.25 * (horizon * max_step + max_terminal)
        step = self.cost.clamp(0., max_step) / scale
        last = torch.where(self.active, self.episode, -1).amax(0)
        lane = torch.arange(last.size(0), device=last.device) % terminal.size(0)
        if terminal.ndim == 1:
            # A single path-level answer belongs only to its last sentence.
            final = last.view(-1, terminal.size(0)).amax(0).index_select(0, lane)
            end = terminal.index_select(0, lane)[None] * (self.episode == final)
        else:
            labels = terminal.index_select(0, lane)
            end = labels.T.gather(0, self.episode.clamp(0, labels.size(1)-1))
        end = end.clamp(0., max_terminal) / scale
        if successor is not None:
            q, legal, next_episode = successor
            bootstrap = torch.where(legal, q, torch.inf).amin(1)
            continues = (next_episode == last) & legal.any(1)
            end = torch.where((self.episode == last) & continues,
                              bootstrap.clamp(0., .8), end)
        # Associative suffix sum. Segment ids increase independently per lane.
        total = torch.where(self.active, step, 0.)
        distance = 1
        while distance < len(total):
            tail = total[distance:] * (self.episode[:-distance] == self.episode[distance:])
            total = torch.cat((total[:-distance] + tail, total[-distance:]), 0)
            distance *= 2
        return torch.where(self.active, (total + end).clamp(0., .8), 0.)
