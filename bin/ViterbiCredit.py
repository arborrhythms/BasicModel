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


class ClosedChain(NamedTuple):
    """Invert actual graph attachments. Only the closing tree supplies leaves.

    The comparison space is the opening concept activation (row, pole).
    A lossy command never creates a reversible edge. A node overwritten
    since issue cannot stand in for the original operator.
    """
    opening: torch.Tensor
    edges: torch.Tensor
    root: torch.Tensor
    rows: torch.Tensor
    truth: torch.Tensor
    operators: torch.Tensor

    @classmethod
    def empty(cls, like, capacity, pages, concepts, seats):
        def ids(*shape):
            return torch.full(shape, -1, dtype=torch.long, device=like.device)
        return cls(like.new_zeros(pages, concepts, 2), ids(capacity, pages, 5),
                   ids(pages), ids(pages, seats), like.new_zeros(pages, seats, 2),
                   ids(pages, seats))

    def observe(self, cursor, episode, active, close, source, tree, node, mode):
        from Memory import STMChunks as C
        pages = len(self.root)
        batch = len(active)
        page = episode.clamp(0, pages // batch - 1) * batch + torch.arange(batch, device=node.device)
        def put(bank, mask, arrival):
            prior = bank.index_select(0, page)
            selected = mask.reshape(batch, *([1] * (prior.ndim - 1)))
            return bank.index_copy(0, page, torch.where(selected, arrival.detach().to(prior), prior))
        slot = node.clamp_min(0)
        children = C.gather(tree[C.CHILDREN], slot)
        op = C.gather(tree[C.OPERATOR], slot)
        reversible = active & (node >= 0) & (op >= 0) & (children >= 0).any(1)
        edge = torch.cat((node[:, None], op[:, None], children, mode.long()[:, None]), 1)
        at = torch.where(active, cursor, len(self.edges)-1) * pages + page
        edges = self.edges.flatten(0, 1).index_copy(0, at, torch.where(reversible[:, None], edge, -1))
        # A prior STM root is not a new sentence. Round-zero done
        # cannot claim credit for any carried context.
        complete = active & close & (cursor > 0) & (tree[C.DEPTH] == 1)
        return ClosedChain(put(self.opening, active & (cursor == 0), source), edges.view_as(self.edges),
                           put(self.root, complete, C.root(tree)), put(self.rows, complete, tree[C.ROWS]),
                           put(self.truth, complete, tree[C.TRUTH]), put(self.operators, complete, tree[C.OPERATOR]))

    def recover(self):
        """Only the completed root supplies energy to the inverse."""
        from SigmaPiOperator import paired
        seats = torch.arange(self.rows.size(1), device=self.root.device)
        frontier = (self.root[:, None] == seats) & (self.root[:, None] >= 0)
        # Carry the actual closed evidence. A retained operand witnesses
        # support but cannot create either pole when its parent is silent.
        signal = torch.where(frontier[..., None], self.truth, 0.)
        # Reverse only an attachment on the current frontier. Blink,
        # timeout and decay have no operand edges to invert.
        # The scalar sum and difference have one-row matrices (1, ±1).
        # Both pseudoinverses are the signed transpose divided by two.
        split = self.truth.new_full((2, 1), .5)
        split[1] = -.5
        for edge in self.edges.flip(0).unbind():
            parent, op, left, right, mode = edge.unbind(1)
            match = (seats == parent[:, None]) & (self.operators == op[:, None]) & (op[:, None] >= 0)
            expand = (frontier & match).any(1, keepdim=True)
            children = (seats == left[:, None]) | (seats == right[:, None])
            incoming = torch.where(match[..., None], signal, 0.).amax(1, keepdim=True)
            incoming = torch.where((mode == 1)[:, None, None], incoming.flip(-1), incoming)
            # Structural edges retain the operand's polarity support.
            released = torch.minimum(self.truth, incoming)
            plus, minus = paired(split, incoming.transpose(0, 1)).unbind(0)
            negative = (mode == 3)[:, None] & (seats == right[:, None])
            scalar = torch.where(negative[..., None], minus[:, None], plus[:, None])
            # Arithmetic arguments are nonnegative scalars.
            amount = (scalar[..., 0] - scalar[..., 1]).relu()
            numeric = torch.stack((amount, torch.zeros_like(amount)), -1)
            released = torch.where((mode >= 2)[:, None, None], numeric, released)
            signal = torch.maximum(torch.where(match[..., None], 0., signal),
                                   torch.where((expand & children)[..., None], released, 0.))
            frontier = (frontier & ~match) | (expand & children)
        leaf = frontier & (self.operators < 0) & (self.rows >= 0) & (self.rows < self.opening.size(1))
        recovered = torch.zeros_like(self.opening).scatter_reduce(
            1, torch.where(leaf, self.rows, 0)[..., None].expand_as(self.truth),
            torch.where(leaf[..., None], signal, 0.), 'amax')
        return recovered, leaf.any(1)

    def loss(self, learning=None, weight=0.):
        recovered, available = self.recover()
        norm = self.opening.float().abs().sum((1, 2))
        residual = (recovered.float() - self.opening.float()).abs().sum((1, 2))
        loss = torch.where(available & (norm > 0), (residual / (norm + 1.e-8)).clamp_max(1.), 1.)
        if learning is not None and weight:
            learning.closed_targets(recovered, weight * loss * available)
        return loss


class CostTape(NamedTuple):
    """Realized choices, frozen until SentenceCredit supplies the terminal cost."""
    state: torch.Tensor
    action: torch.Tensor
    cost: torch.Tensor
    episode: torch.Tensor
    active: torch.Tensor
    motor: torch.Tensor
    chain: ClosedChain | None = None
    concurrent: torch.Tensor | None = None
    nodes: torch.Tensor | None = None

    @classmethod
    def empty(cls, like, capacity, lanes, width):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(capacity, lanes, *shape, dtype=dtype, device=like.device)
        return cls(zeros(width), zeros(dtype=torch.long)-1, zeros(),
                   zeros(dtype=torch.long), zeros(dtype=torch.bool), zeros(dtype=torch.long)-1)

    def parallel(self, roots):
        # Extra actions are intake, understand and one unary per root.
        shape = (*self.active.shape, roots + 2)
        return self._replace(concurrent=self.action.new_full(shape, -1),
                             nodes=self.action.new_full((*shape[:2], roots + 4), -1))

    def record(self, turn, features, action, cost, episode, active, motor, concurrent=None, nodes=None, *, write_if=None):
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

        if write_if is None:
            state = put(self.state, features)
        else:
            # Only the ordinary no-grad loop owns a private journal. Preserve
            # even the padding slots on a frozen tick, with a lane-sized read.
            state = self.state
            flat = state.flatten(0, 1)
            rows = torch.where(write_if, features.detach().to(state), flat.index_select(0, slot))
            flat.index_copy_(0, slot, rows)
        return CostTape(state, put(self.action, torch.where(active, action, -1)),
                        put(self.cost, cost), put(self.episode, episode), put(self.active, active),
                        put(self.motor, torch.where(active, motor, -1)), self.chain,
                        None if concurrent is None else put(self.concurrent, concurrent),
                        None if nodes is None else put(self.nodes, nodes))

    def witnesses(self, returns):
        """Each executed command owns the same transition and successor value."""
        rows = torch.stack((self.action, self.motor), -1)
        if self.concurrent is not None:
            rows = torch.cat((rows, self.concurrent), -1)
        return rows, self.active[..., None] & (rows >= 0), returns[..., None].expand_as(rows)

    def returns(self, terminal, horizon, max_step, max_terminal=1., successor=None, inverse_weight=0., learning=None):
        """Exact segmented suffix returns. A shorter external page may supply
        (next Q, legal, episode) to bootstrap lanes continuing past its cut.
        """
        # A large illegal-action bound must not dilute terminal accuracy.
        # Give a worst-case trajectory at most one terminal budget while
        # preserving all ratios between legal step costs and short horizons.
        worst = horizon * max_step
        budget = min(worst, max_terminal) if max_terminal else worst
        scale = 1.25 * (budget + max_terminal) or 1.
        step = self.cost.clamp(0., max_step) * (budget / worst if worst else 1.) / scale
        last = torch.where(self.active, self.episode, -1).amax(0)
        lane = torch.arange(last.size(0), device=last.device) % terminal.size(0)
        if terminal.ndim == 1:
            # A single path-level answer belongs only to its last sentence.
            final = last.view(-1, terminal.size(0)).amax(0).index_select(0, lane)
            end = terminal.index_select(0, lane)[None] * (self.episode == final)
        else:
            labels = terminal.index_select(0, lane)
            end = labels.T.gather(0, self.episode.clamp(0, labels.size(1)-1))
        if self.chain is not None:
            end = end + inverse_weight * self.chain.loss(learning, inverse_weight)[None]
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
