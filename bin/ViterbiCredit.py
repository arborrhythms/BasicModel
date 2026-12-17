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
