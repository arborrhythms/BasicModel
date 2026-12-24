"""Order-pipelined (wavefront / systolic) Ascent and Descent Sigma/Pi kernels.

Because weights remain frozen for an entire brick and local-learning sample
counts accumulate additively per order, all K conceptual orders can execute
concurrently on disjoint M-lane slots in a single wavefront step:

- ``AscentWavefront`` runs orders ``0 .. K-1`` in parallel, admitting a new
  M-lane micro-batch at Order 0 after every single order step and emitting
  completed Summit outputs from Order K-1.
- ``DescentWavefront`` runs orders ``K-1 .. 0`` in parallel, admitting a new
  M-lane micro-batch at Order K-1 and emitting Sensory outputs from Order 0.
- ``WavefrontScheduler`` decouples lanes whose Summit thinking operators have
  different slot budgets (``OperationSeats.operator_slot_budget``: 1 vs 2 slots)
  so heavier ops never stall peers waiting to enter Ascent or Descent.

Both a PyTorch backend (for CPU/MPS verification everywhere) and a compiled MLX
backend (``mx.compile`` + ``mx.async_eval`` double-buffering on Apple Silicon)
are provided with identical semantics.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Sequence

import torch


def geometric_order_caps(total_rows: int, num_orders: int) -> tuple[int, ...]:
    """Mirror ``ConceptualSpace._order_caps`` geometric taper."""
    if num_orders < 1:
        raise ValueError("num_orders must be >= 1")
    if total_rows < num_orders:
        return tuple(int(i < total_rows) for i in range(num_orders))
    lo, hi = 1, total_rows
    while lo < hi:
        base = (lo + hi + 1) // 2
        if sum(max(1, base >> order) for order in range(num_orders)) <= total_rows:
            lo = base
        else:
            hi = base - 1
    widths = [max(1, lo >> order) for order in range(num_orders)]
    widths[0] += total_rows - sum(widths)
    return tuple(widths)


@dataclass(frozen=True)
class OrderStageWeights:
    """Frozen Sigma/Pi weights for one directional stack of K orders.

    Order ``k`` maps ``in_width[k] -> out_width[k]`` via:
    ``y = (x @ sigma.T) * sigmoid(x @ pi.T)``.
    """

    sigma: tuple[torch.Tensor, ...]
    pi: tuple[torch.Tensor, ...]

    def __post_init__(self) -> None:
        if not self.sigma or len(self.sigma) != len(self.pi):
            raise ValueError("sigma and pi must have the same nonzero length")

    @property
    def num_orders(self) -> int:
        return len(self.sigma)

    @property
    def in_widths(self) -> tuple[int, ...]:
        return tuple(int(w.shape[1]) for w in self.sigma)

    @property
    def out_widths(self) -> tuple[int, ...]:
        return tuple(int(w.shape[0]) for w in self.sigma)


def build_stage_weights(
    stage_widths: Sequence[int],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[OrderStageWeights, OrderStageWeights]:
    """Create matched upward and downward frozen Sigma/Pi weights with fresh RNG."""
    if len(stage_widths) < 2:
        raise ValueError("stage_widths must have at least 2 entries (input + >=1 order)")
    up_s, up_p, dn_s, dn_p = [], [], [], []
    for i in range(len(stage_widths) - 1):
        w_in, w_out = int(stage_widths[i]), int(stage_widths[i + 1])
        s_in = (1.0 / w_in) ** 0.5
        s_out = (1.0 / w_out) ** 0.5
        up_s.append(torch.randn(w_out, w_in, device=device, dtype=dtype) * s_in)
        up_p.append(torch.randn(w_out, w_in, device=device, dtype=dtype) * s_in)
        dn_s.append(torch.randn(w_in, w_out, device=device, dtype=dtype) * s_out)
        dn_p.append(torch.randn(w_in, w_out, device=device, dtype=dtype) * s_out)
    return OrderStageWeights(tuple(up_s), tuple(up_p)), OrderStageWeights(tuple(dn_s), tuple(dn_p))


def _torch_sigma_pi(x: torch.Tensor, sigma: torch.Tensor, pi: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    y = (x @ sigma.T) * torch.sigmoid(x @ pi.T)
    return y * mask.to(y.dtype)[:, None]


def sequential_ascent(
    x: torch.Tensor,
    weights: OrderStageWeights,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference lock-step upward pass across orders ``0 .. K-1``."""
    m = torch.ones(x.shape[0], device=x.device, dtype=torch.float32) if mask is None else mask.float()
    mass = torch.zeros(weights.num_orders, device=x.device, dtype=torch.float32)
    h = x
    for k in range(weights.num_orders):
        h = _torch_sigma_pi(h, weights.sigma[k], weights.pi[k], m)
        mass[k] = m.sum()
    return h, mass


def sequential_descent(
    x: torch.Tensor,
    weights: OrderStageWeights,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference lock-step downward pass across orders ``K-1 .. 0``."""
    m = torch.ones(x.shape[0], device=x.device, dtype=torch.float32) if mask is None else mask.float()
    mass = torch.zeros(weights.num_orders, device=x.device, dtype=torch.float32)
    h = x
    for k in range(weights.num_orders - 1, -1, -1):
        h = _torch_sigma_pi(h, weights.sigma[k], weights.pi[k], m)
        mass[k] = m.sum()
    return h, mass


class AscentWavefront:
    """K-stage upward wavefront kernel executing all K orders concurrently on M-lane slots."""

    def __init__(self, weights: OrderStageWeights, slot_width: int):
        if slot_width < 1:
            raise ValueError("slot_width must be >= 1")
        self.weights = weights
        self.K = weights.num_orders
        self.M = int(slot_width)
        dev = weights.sigma[0].device
        dt = weights.sigma[0].dtype
        self.slots = [torch.zeros(self.M, w, device=dev, dtype=dt) for w in weights.in_widths]
        self.masks = [torch.zeros(self.M, device=dev, dtype=torch.float32) for _ in range(self.K)]
        self.sample_mass = torch.zeros(self.K, device=dev, dtype=torch.float32)

    def reset(self) -> None:
        for s in self.slots:
            s.zero_()
        for m in self.masks:
            m.zero_()
        self.sample_mass.zero_()

    @torch.no_grad()
    def step(
        self,
        x_in: torch.Tensor | None = None,
        mask_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run all K orders once, emit Order K-1 output, shift stages, admit x_in at Order 0."""
        outs = [
            _torch_sigma_pi(self.slots[k], self.weights.sigma[k], self.weights.pi[k], self.masks[k])
            for k in range(self.K)
        ]
        out_masks = list(self.masks)
        for k in range(self.K):
            self.sample_mass[k] = self.sample_mass[k] + out_masks[k].sum()

        emitted = outs[-1]
        emitted_mask = out_masks[-1]

        for k in range(self.K - 1, 0, -1):
            self.slots[k] = outs[k - 1]
            self.masks[k] = out_masks[k - 1]

        if x_in is None:
            self.slots[0] = torch.zeros_like(self.slots[0])
            self.masks[0] = torch.zeros_like(self.masks[0])
        else:
            if x_in.shape[0] != self.M:
                raise ValueError(f"expected {self.M} lanes, got {x_in.shape[0]}")
            self.slots[0] = x_in
            self.masks[0] = (
                torch.ones(self.M, device=x_in.device, dtype=torch.float32)
                if mask_in is None
                else mask_in.to(device=x_in.device, dtype=torch.float32)
            )
        return emitted, emitted_mask

    @torch.no_grad()
    def run_batches(
        self,
        inputs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Stream a sequence of M-lane batches through the wavefront and drain completely."""
        n = len(inputs)
        emitted: list[tuple[torch.Tensor, torch.Tensor]] = []
        # Wavefront latency is K+1 steps from first admission to first valid emit.
        for t in range(n + self.K):
            if t < n:
                x_in, m_in = inputs[t]
                out, om = self.step(x_in, m_in)
            else:
                out, om = self.step(None, None)
            if t >= self.K:
                emitted.append((out, om))
        return emitted


class DescentWavefront:
    """K-stage downward wavefront kernel (Order K-1 -> ... -> 0) on M-lane slots."""

    def __init__(self, weights: OrderStageWeights, slot_width: int):
        if slot_width < 1:
            raise ValueError("slot_width must be >= 1")
        self.weights = weights
        self.K = weights.num_orders
        self.M = int(slot_width)
        dev = weights.sigma[0].device
        dt = weights.sigma[0].dtype
        # Pipeline index s corresponds to order k = K - 1 - s.
        self.orders = tuple(range(self.K - 1, -1, -1))
        self.slots = [torch.zeros(self.M, weights.in_widths[k], device=dev, dtype=dt) for k in self.orders]
        self.masks = [torch.zeros(self.M, device=dev, dtype=torch.float32) for _ in range(self.K)]
        self.sample_mass = torch.zeros(self.K, device=dev, dtype=torch.float32)

    def reset(self) -> None:
        for s in self.slots:
            s.zero_()
        for m in self.masks:
            m.zero_()
        self.sample_mass.zero_()

    @torch.no_grad()
    def step(
        self,
        x_in: torch.Tensor | None = None,
        mask_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run all K orders downward once, emit Order 0 output, admit x_in at Order K-1."""
        outs = [
            _torch_sigma_pi(self.slots[s], self.weights.sigma[k], self.weights.pi[k], self.masks[s])
            for s, k in enumerate(self.orders)
        ]
        out_masks = list(self.masks)
        for s, k in enumerate(self.orders):
            self.sample_mass[k] = self.sample_mass[k] + out_masks[s].sum()

        emitted = outs[-1]
        emitted_mask = out_masks[-1]

        for s in range(self.K - 1, 0, -1):
            self.slots[s] = outs[s - 1]
            self.masks[s] = out_masks[s - 1]

        if x_in is None:
            self.slots[0] = torch.zeros_like(self.slots[0])
            self.masks[0] = torch.zeros_like(self.masks[0])
        else:
            if x_in.shape[0] != self.M:
                raise ValueError(f"expected {self.M} lanes, got {x_in.shape[0]}")
            self.slots[0] = x_in
            self.masks[0] = (
                torch.ones(self.M, device=x_in.device, dtype=torch.float32)
                if mask_in is None
                else mask_in.to(device=x_in.device, dtype=torch.float32)
            )
        return emitted, emitted_mask

    @torch.no_grad()
    def run_batches(
        self,
        inputs: Sequence[tuple[torch.Tensor, torch.Tensor | None]],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Stream a sequence of M-lane batches downward and drain completely."""
        n = len(inputs)
        emitted: list[tuple[torch.Tensor, torch.Tensor]] = []
        for t in range(n + self.K):
            if t < n:
                x_in, m_in = inputs[t]
                out, om = self.step(x_in, m_in)
            else:
                out, om = self.step(None, None)
            if t >= self.K:
                emitted.append((out, om))
        return emitted


class WavefrontScheduler:
    """Schedule B lanes across AscentWavefront, variable-latency Thought, and DescentWavefront.

    Each lane carries a requested operator name whose Thought slot budget comes
    from ``OperationSeats.operator_slot_budget`` (1 or 2 slots). Heavier 2-slot
    operators take an extra thought cycle without blocking 1-slot peers from
    entering the next Ascent or Descent wavefront admission slot.
    """

    def __init__(
        self,
        ascent: AscentWavefront,
        descent: DescentWavefront,
        *,
        slot_budget_fn: Callable[[str], int] | None = None,
    ):
        if ascent.M != descent.M:
            raise ValueError("ascent and descent wavefronts must share slot width M")
        if slot_budget_fn is None:
            from OperationSeats import operator_slot_budget
            slot_budget_fn = operator_slot_budget
        self.ascent = ascent
        self.descent = descent
        self.M = ascent.M
        self.slot_budget_fn = slot_budget_fn

    def _pack(self, queue: deque[tuple[int, torch.Tensor]], width: int, device, dtype):
        batch = torch.zeros(self.M, width, device=device, dtype=dtype)
        mask = torch.zeros(self.M, device=device, dtype=torch.float32)
        ids = [-1] * self.M
        for i in range(self.M):
            if not queue:
                break
            lane_id, vec = queue.popleft()
            batch[i] = vec
            mask[i] = 1.0
            ids[i] = lane_id
        return batch, mask, ids

    @torch.no_grad()
    def run_round(
        self,
        sensory_inputs: torch.Tensor,
        op_names: Sequence[str],
        thought_fn: Callable[[int, str, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Execute one full Ascent -> Thought(1 or 2 slots) -> Descent cycle for all B lanes."""
        B = sensory_inputs.shape[0]
        if len(op_names) != B:
            raise ValueError(f"expected {B} op names, got {len(op_names)}")
        dev, dt = sensory_inputs.device, sensory_inputs.dtype
        self.ascent.reset()
        self.descent.reset()

        need_ascent: deque[tuple[int, torch.Tensor]] = deque(
            (i, sensory_inputs[i]) for i in range(B)
        )
        need_descent: deque[tuple[int, torch.Tensor]] = deque()
        thinking: dict[int, tuple[int, torch.Tensor]] = {}
        in_flight_asc: deque[list[int]] = deque([([-1] * self.M) for _ in range(self.ascent.K)])
        in_flight_desc: deque[list[int]] = deque([([-1] * self.M) for _ in range(self.descent.K)])

        final_out = torch.zeros_like(sensory_inputs)
        done = [False] * B
        steps = 0
        asc_admissions = 0
        desc_admissions = 0

        w_asc_in = self.ascent.weights.in_widths[0]
        w_desc_in = self.descent.weights.in_widths[-1]

        while not all(done):
            steps += 1
            # Advance thinking lanes by 1 slot; move finished ones to need_descent.
            finished_think = []
            for lane_id, (slots_left, summit_vec) in thinking.items():
                if slots_left <= 1:
                    finished_think.append((lane_id, summit_vec))
                else:
                    thinking[lane_id] = (slots_left - 1, summit_vec)
            for lane_id, summit_vec in finished_think:
                del thinking[lane_id]
                desc_vec = thought_fn(lane_id, op_names[lane_id], summit_vec)
                need_descent.append((lane_id, desc_vec))

            # Admit up to M lanes into Ascent and Descent simultaneously.
            if need_ascent:
                x_a, m_a, ids_a = self._pack(need_ascent, w_asc_in, dev, dt)
                asc_admissions += 1
            else:
                x_a = m_a = None
                ids_a = [-1] * self.M
            if need_descent:
                x_d, m_d, ids_d = self._pack(need_descent, w_desc_in, dev, dt)
                desc_admissions += 1
            else:
                x_d = m_d = None
                ids_d = [-1] * self.M

            out_a, mask_a = self.ascent.step(x_a, m_a)
            out_d, mask_d = self.descent.step(x_d, m_d)
            in_flight_asc.append(ids_a)
            in_flight_desc.append(ids_d)
            emit_ids_a = in_flight_asc.popleft()
            emit_ids_d = in_flight_desc.popleft()

            for i, lane_id in enumerate(emit_ids_a):
                if lane_id >= 0 and mask_a[i] > 0:
                    budget = int(self.slot_budget_fn(op_names[lane_id]))
                    if budget < 1:
                        raise ValueError(f"invalid slot budget {budget} for {op_names[lane_id]!r}")
                    thinking[lane_id] = (budget, out_a[i].clone())

            for i, lane_id in enumerate(emit_ids_d):
                if lane_id >= 0 and mask_d[i] > 0:
                    final_out[lane_id] = out_d[i]
                    done[lane_id] = True

            if steps > B * (self.ascent.K + self.descent.K + 8) + 32:
                raise RuntimeError("WavefrontScheduler exceeded step safety bound")

        return final_out, dict(
            steps=steps,
            ascent_admissions=asc_admissions,
            descent_admissions=desc_admissions,
        )


def compile_mlx_wavefront(
    up_weights: OrderStageWeights,
    down_weights: OrderStageWeights,
    slot_width: int,
    *,
    dtype_name: str = "float32",
):
    """Build compiled single-step MLX wavefront functions (up, down, and tandem).

    Requires ``mlx.core`` (Apple Silicon). Returns a namespace dict with
    ``sequential_up``, ``sequential_down``, ``step_up``, ``step_down``,
    ``step_tandem``, initial slot arrays, and converted weight tuples.
    """
    import mlx.core as mx

    mx_dtype = getattr(mx, dtype_name)
    K = up_weights.num_orders
    if down_weights.num_orders != K:
        raise ValueError("up_weights and down_weights must have the same number of orders")

    def _to_mx(t: torch.Tensor):
        return mx.array(t.detach().cpu().float().numpy()).astype(mx_dtype)

    up_s = tuple(_to_mx(w) for w in up_weights.sigma)
    up_p = tuple(_to_mx(w) for w in up_weights.pi)
    dn_s = tuple(_to_mx(w) for w in down_weights.sigma)
    dn_p = tuple(_to_mx(w) for w in down_weights.pi)

    def _sp(x, s, p, m):
        y = (x @ s.T) * mx.sigmoid(x @ p.T)
        return y * m[:, None].astype(y.dtype)

    def _seq_up(x, m):
        h = x
        mass = []
        for k in range(K):
            h = _sp(h, up_s[k], up_p[k], m)
            mass.append(mx.sum(m))
        return h, mx.stack(mass)

    def _seq_dn(x, m):
        h = x
        mass = [None] * K
        for k in range(K - 1, -1, -1):
            h = _sp(h, dn_s[k], dn_p[k], m)
            mass[k] = mx.sum(m)
        return h, mx.stack(mass)

    def _step_up(x_in, m_in, slots, masks, mass):
        outs = [_sp(slots[k], up_s[k], up_p[k], masks[k]) for k in range(K)]
        add_mass = mx.stack([mx.sum(masks[k]) for k in range(K)])
        new_slots = [x_in] + outs[:-1]
        new_masks = [m_in] + masks[:-1]
        return outs[-1], masks[-1], new_slots, new_masks, mass + add_mass

    orders_dn = tuple(range(K - 1, -1, -1))

    def _step_dn(x_in, m_in, slots, masks, mass):
        outs = [_sp(slots[s], dn_s[k], dn_p[k], masks[s]) for s, k in enumerate(orders_dn)]
        add_by_order = [None] * K
        for s, k in enumerate(orders_dn):
            add_by_order[k] = mx.sum(masks[s])
        new_slots = [x_in] + outs[:-1]
        new_masks = [m_in] + masks[:-1]
        return outs[-1], masks[-1], new_slots, new_masks, mass + mx.stack(add_by_order)

    def _step_tandem(
        x_up, m_up, up_slots, up_masks, up_mass,
        x_dn, m_dn, dn_slots, dn_masks, dn_mass,
    ):
        u_out, u_om, u_ns, u_nm, u_mass = _step_up(x_up, m_up, up_slots, up_masks, up_mass)
        d_out, d_om, d_ns, d_nm, d_mass = _step_dn(x_dn, m_dn, dn_slots, dn_masks, dn_mass)
        return u_out, u_om, u_ns, u_nm, u_mass, d_out, d_om, d_ns, d_nm, d_mass

    def zero_up_state():
        slots = [mx.zeros((slot_width, w), dtype=mx_dtype) for w in up_weights.in_widths]
        masks = [mx.zeros((slot_width,), dtype=mx.float32) for _ in range(K)]
        mass = mx.zeros((K,), dtype=mx.float32)
        return slots, masks, mass

    def zero_dn_state():
        slots = [mx.zeros((slot_width, down_weights.in_widths[k]), dtype=mx_dtype) for k in orders_dn]
        masks = [mx.zeros((slot_width,), dtype=mx.float32) for _ in range(K)]
        mass = mx.zeros((K,), dtype=mx.float32)
        return slots, masks, mass

    return dict(
        mx=mx,
        dtype=mx_dtype,
        K=K,
        M=slot_width,
        sequential_up=mx.compile(_seq_up),
        sequential_down=mx.compile(_seq_dn),
        step_up=mx.compile(_step_up),
        step_down=mx.compile(_step_dn),
        step_tandem=mx.compile(_step_tandem),
        zero_up_state=zero_up_state,
        zero_dn_state=zero_dn_state,
    )
