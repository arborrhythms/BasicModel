"""OnlineCredit is the live TD(0) learner. The scalar Bellman / Viterbi
backups below also serve offline examples and reference comparisons.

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


def intrinsic_cost(effort, error_change, luminosity_change, *, alpha_e=1., alpha_l=1.):
    """Local changes only. No reinforcement gradient reaches the world model."""
    return (effort + alpha_e * error_change - alpha_l * luminosity_change).detach()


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

    if terminal_cost.ndim == 1 and segment_ids is not None:
        # A single outcome belongs to the last active sentence alone.
        last = torch.where(taken, seg, -1).amax(1, keepdim=True)
        term_per_round = torch.where(seg == last, term_seg, 0.)
        use_direct_terminal = True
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
        from Memory import ParseFrontier as C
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


class DecisionBatch(NamedTuple):
    """A supplied dataset for the offline ring export and structural exercise."""
    state: torch.Tensor
    action: torch.Tensor
    cost: torch.Tensor
    episode: torch.Tensor
    active: torch.Tensor
    motor: torch.Tensor
    chain: ClosedChain | None = None
    concurrent: torch.Tensor | None = None
    nodes: torch.Tensor | None = None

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
        terminal = terminal.detach()
        worst = horizon * max_step
        budget = min(worst, max_terminal) if max_terminal else worst
        scale = 1.25 * (budget + max_terminal) or 1.
        step = self.cost.detach().clamp(-max_step, max_step) * (budget / worst if worst else 1.) / scale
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
        end = end.clamp(-max_terminal, max_terminal) / scale
        if successor is not None:
            q, legal, next_episode = successor
            bootstrap = torch.where(legal, q, torch.inf).amin(1)
            continues = (next_episode == last) & legal.any(1)
            end = torch.where((self.episode == last) & continues,
                              bootstrap.clamp(-.8, .8), end)
        # Associative suffix sum. Segment ids increase independently per lane.
        total = torch.where(self.active, step, 0.)
        distance = 1
        while distance < len(total):
            tail = total[distance:] * (self.episode[:-distance] == self.episode[distance:])
            total = torch.cat((total[:-distance] + tail, total[-distance:]), 0)
            distance *= 2
        return torch.where(self.active, (total + end).clamp(-.8, .8), 0.)


class Decision(NamedTuple):
    """A pending decision per lane. A closed sentence keeps its final decision."""
    state: torch.Tensor
    action: torch.Tensor
    cost: torch.Tensor
    episode: torch.Tensor
    active: torch.Tensor
    motor: torch.Tensor
    turn: torch.Tensor
    issuer: torch.Tensor
    linked: torch.Tensor
    concurrent: torch.Tensor | None = None
    logs: torch.Tensor | None = None
    positive: torch.Tensor | None = None
    negative: torch.Tensor | None = None
    logits: torch.Tensor | None = None

    # [page, delegation, (menu address, realized inner cost)]. Negative
    # addresses are padding. A simultaneous action retains its own target.
    options: torch.Tensor | None = None

    def prices(self, actions, goals, base, *, terminal=None):
        from IdentityCredit import option_cost
        ordinary = goals[:, None].expand_as(actions)
        if terminal is not None:
            # The grammar witness owns one round of the answer budget.
            # Keep the simultaneous motor return and explicit options whole.
            grammar = goals - terminal + base * terminal
            ordinary = torch.cat((grammar[:, None], ordinary[:, 1:]), 1)
        if self.options is None:
            return ordinary
        addresses, costs = self.options.unbind(-1)
        match = (actions[:, :, None] == addresses[:, None]) & (addresses[:, None] >= 0)
        inner = torch.where(match, costs[:, None], 0.).sum(-1)
        return torch.where(match.any(-1), option_cost(inner, base), ordinary)

    def rows(self, indices):
        return Decision(*(None if x is None else x.index_select(0, indices) for x in self))

    def witnesses(self):
        actions = torch.stack((self.action, self.motor), -1)
        if self.concurrent is not None:
            actions = torch.cat((actions, self.concurrent), -1)
        return actions, self.active[:, None] & (actions >= 0)

    def target(self, successor):
        """One physical step. Learn only from legal successors in this episode."""
        return self.cost + successor

    def terminal(self, labels):
        lane = torch.arange(len(self.cost), device=labels.device) % len(labels)
        if labels.ndim == 1:
            last = torch.where(self.active, self.episode, -1).view(-1, len(labels)).amax(0)
            return labels[lane] * (self.episode == last[lane])
        return labels[lane, self.episode.clamp(0, labels.size(1)-1)]


class OnlineCredit(NamedTuple):
    """Overwrite the pending slot only after teaching its incoming transition.

    Pages are indexed by sentence and lane, never by horizon. The sole
    history of selected graph sections is the optional STM edge chain.
    """
    pending: Decision
    chain: ClosedChain | None = None
    live_logs: torch.Tensor | None = None
    motor_sum: torch.Tensor | None = None

    @staticmethod
    def bodily_cost(poles):
        """The same detached price for exogenous and contingent outcomes."""
        pleasure, pain = poles.detach().unbind(-1)
        return pain - pleasure

    def accumulate_motor(self, episode, hidden, witness, issuing):
        # One row per sentence, independent of the number of strokes.
        at = self.address(episode)
        previous = self.motor_sum.index_select(0, at)
        # Bind credit to the opening observation, before a self-issued
        # stroke changes the next graph reading. Keep counting live rounds.
        seen = previous[:, -1:]
        evidence = torch.where(seen > 0, previous[:, :-1], torch.cat((hidden, witness), 1))
        sample = torch.cat((evidence, seen + 1.), 1).detach()
        updated = torch.where(issuing[:, None], sample.float(), previous)
        return self._replace(motor_sum=self.motor_sum.index_copy(0, at, updated))

    @classmethod
    def empty(cls, like, lanes, width, control, *, critic=None, batch=None):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(lanes, *shape, dtype=dtype, device=like.device)
        idx = zeros(dtype=torch.long) - 1
        live_logs = None
        cache = {}
        if critic is not None:
            n, h = critic.cost_pi.shape[:2]
            # Only the current episode can bootstrap. Keep its exact logs
            # hot and rematerialize terminal logs once from frozen states.
            if batch is not None and batch < lanes:
                live_logs = idx.new_zeros((batch, 2, width), dtype=torch.float32)
            cache = dict(logs=zeros(2, width) if live_logs is None else None,
                         positive=zeros(n, h), negative=zeros(n, h),
                         logits=zeros(n))
        return cls(Decision(zeros(width), idx, zeros(), idx.clone(), zeros(dtype=torch.bool),
                            idx.clone(), idx.clone(), zeros(control), zeros(dtype=torch.bool), **cache),
                   live_logs=live_logs)

    def parallel(self, roots):
        return self._replace(pending=self.pending._replace(
            concurrent=self.pending.action.new_full((len(self.pending.cost), roots + 2), -1)))

    def address(self, episode):
        batch = len(episode)
        return (episode.clamp(0, len(self.pending.cost) // batch - 1) * batch
                + torch.arange(batch, device=episode.device))

    def bootstrap(self, session, network, turn, episode, active, q, legal, *, observed=None):
        prior = self.pending.rows(self.address(episode))
        if self.live_logs is not None:
            prior = prior._replace(logs=self.live_logs)
        # A later decision replaces the pending slot. Settle a gap at its
        # actual step cost, without borrowing a non-adjacent successor.
        replace = active & legal.any(1) & prior.active & (prior.episode == episode)
        linked = replace & (prior.turn + 1 == turn)
        watching = None
        if observed is not None and 'look' in network.critic.names:
            # The field requested at t is measured at t+1, before rollover.
            watching = linked & (prior.action == network.critic.names.index('look'))
            option = torch.stack((torch.where(watching, prior.action, -1), observed.detach()), 1)[:, None]
            prior = prior._replace(options=option if prior.options is None else
                                   torch.cat((prior.options, option), 1))
        best = q.masked_fill(~legal, torch.inf).amin(1)
        session.cost_credit(network, prior._replace(active=replace),
                            prior.target(torch.where(linked, best, 0.)))
        return watching

    def record(self, turn, features, action, cost, episode, active, motor,
               concurrent=None, nodes=None, *, write_if=None, receipt=None, options=None):
        slot = self.address(episode)
        old = self.pending
        if write_if is not None:
            active = active & write_if
        width = old.issuer.size(1)
        # Only a contiguous decision can have issued this tick's field.
        linked = (old.active[slot] & (old.episode[slot] == episode)
                  & (old.turn[slot] + 1 == turn))
        def put(bank, value):
            if bank is None:
                return None
            mask = active.view(-1, *([1] * (bank.ndim - 1)))
            new = torch.where(mask, value.detach().to(bank), bank.index_select(0, slot))
            # Packed eager rounds own the page and already mask idle lanes.
            # Traced scans and speculative rounds still need functional writes.
            if write_if is not None:
                return bank.index_copy_(0, slot, new)
            return bank.index_copy(0, slot, new)
        arrivals = Decision(features, action, cost, episode, active, motor, turn.expand_as(action),
                            old.state[slot, :width], linked, concurrent, *(receipt or ()), options=options)
        logs = self.live_logs
        if logs is not None:
            logs = torch.where(active[:, None, None], receipt[0].detach(), logs)
        return self._replace(pending=Decision(*map(put, old, arrivals)), live_logs=logs)

    @staticmethod
    def scale_terminal(terminal):
        """Compress signed terminal costs smoothly into (-0.5, 0.5).

        Unscaled terminals (typically 2.8–11.9) saturate OperatorCritic's
        1.0 clamp exclusively on the last decision (always ``done`` when
        chosen), making ``done`` look maximally expensive relative to
        stalling for extra rounds. Smoothly bounding terminal cost below
        0.5 preserves monotonicity and leaves headroom for Bellman step
        costs so stopping cleanly beats wasting tail turns.
        """
        t = terminal.detach().float()
        return 0.5 * t / (1. + t.abs())

    def close(self, session, network, terminal, inverse_weight, *, answer=None):
        pending = self.pending
        if self.live_logs is not None:
            with torch.autocast(pending.state.device.type, enabled=False):
                logs = network.critic.memberships(pending.state)
            pending = pending._replace(logs=logs)
        end = residual = pending.terminal(self.scale_terminal(terminal))
        if self.chain is not None:
            end = end + inverse_weight * self.chain.loss(session, inverse_weight)
        if getattr(getattr(network, 'critic', None), 'forest', False) and pending.concurrent is None:
            session.cost_credit(network, pending, pending.target(end), terminal=residual)
        else:
            session.cost_credit(network, pending, pending.target(end))
        if answer is None:
            session.finish_online(network)
        else:
            session.finish_online(network, pending.terminal(answer).view(-1, len(answer)))
