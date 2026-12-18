"""Zero-autograd inverse-remainder learning for BasicModel Pi and Sigma layers.

Replaces cross-layer backpropagation with local bidirectional inverse-remainder
updates across every Pi and Sigma module family:

* Dense 4-value stacks (:class:`SigmaPi4.SigmaPi4Stack`, ``SigmaPi4Layer``,
  ``Pi4``, ``Sigma4``, ``OrthogonalSVDLinear``, ``SequentialHouseholder``,
  ``GivensButterflyOrthogonal``), with optional singular-value cap ``s_max <= 1``
  and a single scalar readout gain outside the bidirectional loop.
* Sparse conceptual orders (:class:`Layers.SparseSigma4` / ``SelectedSigma``,
  :class:`SigmaPi4.SparsePi4` / ``SparsePiLDU``, :class:`Layers.OrderFieldPi`,
  :class:`OrderZero.SparsePositivePi`, and :class:`IntuitionLayer.IntuitionLayer`).

Also provides :func:`audit_pi_sigma_coverage` to account for 100% of trainable
parameters in a full :class:`Models.BasicModel` and flag non-Pi/Sigma modules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import torch
from torch import nn

from Layers import EPS_LOG, bounded_atanh, membership_log, signed_lanes


SIGMA_PI_MODULE_CLASSES: frozenset[str] = frozenset({
    "Pi4",
    "Sigma4",
    "OrthogonalSVDLinear",
    "SequentialHouseholder",
    "GivensButterflyOrthogonal",
    "SigmaPi4Layer",
    "SigmaPi4Stack",
    "SparseSigma4",
    "SelectedSigma",
    "SparsePi4",
    "SparsePiLDU",
    "OrderFieldPi",
    "SparsePositivePi",
    "SparsePositiveSVDLayer",
    "IntuitionLayer",
    "PiLayer",
    "SigmaLayer",
    "PiLayer3",
    "SigmaLayer3",
    "LinearLayer",
})


@dataclass
class InverseSigmaPiConfig:
    """Hyperparameters and stability controls for zero-autograd inverse training."""

    lr: float = 0.05
    layer_lr_ratio: float = 0.35
    settle_steps: int = 3
    settle_rate: float = 0.4
    svd_s_max: float | None = 1.0
    ridge_damp: float = 1e-2
    weight_decay: float = 1e-4
    precision_normalize: bool = True
    orthogonal_remainder: bool = True
    use_readout_gain: bool = True
    readout_gain_lr: float = 0.05
    fan_in_normalize: bool = True


# ---------------------------------------------------------------------------
# Biological plausibility audit
# ---------------------------------------------------------------------------

def audit_pi_sigma_coverage(model: nn.Module) -> dict[str, Any]:
    """Classify every trainable parameter of ``model`` as Sigma/Pi vs non-Sigma/Pi."""
    sigma_pi_by_cls: dict[str, list[dict[str, Any]]] = {}
    non_sigma_pi_by_cls: dict[str, list[dict[str, Any]]] = {}
    non_sigma_pi_by_subsystem: dict[str, dict[str, Any]] = {}

    total_elems = 0
    sigma_pi_elems = 0
    non_sigma_pi_elems = 0
    frozen_elems = 0

    for name, param in model.named_parameters():
        numel = int(param.numel())
        if not param.requires_grad:
            frozen_elems += numel
            continue
        total_elems += numel
        mod_name = name.rsplit(".", 1)[0] if "." in name else ""
        mod = model.get_submodule(mod_name) if mod_name else model
        cls_name = type(mod).__name__
        entry = {
            "name": name,
            "module_class": cls_name,
            "shape": tuple(param.shape),
            "numel": numel,
        }
        if cls_name in SIGMA_PI_MODULE_CLASSES:
            sigma_pi_elems += numel
            sigma_pi_by_cls.setdefault(cls_name, []).append(entry)
        else:
            non_sigma_pi_elems += numel
            non_sigma_pi_by_cls.setdefault(cls_name, []).append(entry)
            subsystem = _classify_non_sigma_pi_subsystem(name, cls_name)
            sub = non_sigma_pi_by_subsystem.setdefault(
                subsystem, {"numel": 0, "classes": set(), "examples": []}
            )
            sub["numel"] += numel
            sub["classes"].add(cls_name)
            if len(sub["examples"]) < 6:
                sub["examples"].append(f"{name} ({cls_name}, {tuple(param.shape)})")

    if sigma_pi_elems + non_sigma_pi_elems != total_elems:
        raise RuntimeError("audit accounting mismatch between Sigma/Pi and non-Sigma/Pi sums")

    return {
        "total_trainable_elems": total_elems,
        "frozen_elems": frozen_elems,
        "sigma_pi_elems": sigma_pi_elems,
        "non_sigma_pi_elems": non_sigma_pi_elems,
        "sigma_pi_fraction": sigma_pi_elems / max(1, total_elems),
        "non_sigma_pi_fraction": non_sigma_pi_elems / max(1, total_elems),
        "sigma_pi_by_class": {
            cls: {"count": len(items), "numel": sum(i["numel"] for i in items), "params": items}
            for cls, items in sorted(sigma_pi_by_cls.items(), key=lambda kv: -sum(i["numel"] for i in kv[1]))
        },
        "non_sigma_pi_by_class": {
            cls: {"count": len(items), "numel": sum(i["numel"] for i in items), "params": items}
            for cls, items in sorted(non_sigma_pi_by_cls.items(), key=lambda kv: -sum(i["numel"] for i in kv[1]))
        },
        "non_sigma_pi_by_subsystem": {
            k: {"numel": v["numel"], "classes": sorted(v["classes"]), "examples": v["examples"]}
            for k, v in sorted(non_sigma_pi_by_subsystem.items(), key=lambda kv: -kv[1]["numel"])
        },
    }


def _classify_non_sigma_pi_subsystem(param_name: str, cls_name: str) -> str:
    if "look_network" in param_name or cls_name == "LookNetwork":
        return "LookNetwork (InputSpace MLP/projections)"
    if "operation_layer" in param_name or "chooser" in param_name or cls_name == "MLPTransformChooser":
        return "Symbolic Chooser / OperationSelectionLayer"
    if "meaning_kernel" in param_name or cls_name == "LaneKernel":
        return "Syntactic LaneKernel (orthogonal rotation/scale banks)"
    if "attention_network" in param_name or cls_name == "AttentionNetwork":
        return "AttentionNetwork (dense op_head & gates)"
    if "expectation" in param_name or "_inter_predictor" in param_name or cls_name == "ActivationPredictor":
        return "ActivationPredictor (context MLP expectations)"
    if cls_name == "MotorNetwork" or "motor_network" in param_name:
        return "MotorNetwork (non-SigmaPi4 band/selection/scale heads)"
    if cls_name in ("Codebook", "BytesFallbackEncoder", "Embedding", "PrimitiveProperties"):
        return "Codebooks & Embeddings"
    return f"Auxiliary ({cls_name})"


def format_plausibility_report(audit: dict[str, Any]) -> str:
    """Format a markdown summary of Sigma/Pi vs non-Sigma/Pi parameter coverage."""
    total = audit["total_trainable_elems"]
    sp_pct = 100.0 * audit["sigma_pi_fraction"]
    nsp_pct = 100.0 * audit["non_sigma_pi_fraction"]
    lines = [
        f"Total trainable parameters: {total:,} "
        f"(Pi/Sigma: {audit['sigma_pi_elems']:,} [{sp_pct:.2f}%], "
        f"Non-Pi/Sigma: {audit['non_sigma_pi_elems']:,} [{nsp_pct:.2f}%])",
        "",
        "| Category | Class / Subsystem | Params | % of Trainable |",
        "| --- | --- | ---: | ---: |",
    ]
    for cls, info in audit["sigma_pi_by_class"].items():
        pct = 100.0 * info["numel"] / max(1, total)
        lines.append(f"| Pi/Sigma | `{cls}` ({info['count']} tensors) | {info['numel']:,} | {pct:.2f}% |")
    for sub, info in audit["non_sigma_pi_by_subsystem"].items():
        pct = 100.0 * info["numel"] / max(1, total)
        cls_list = ", ".join(f"`{c}`" for c in info["classes"])
        lines.append(f"| Flagged Non-Pi/Sigma | {sub} [{cls_list}] | {info['numel']:,} | {pct:.2f}% |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Closed-form zero-autograd orthogonal factor updates
# ---------------------------------------------------------------------------

@torch.no_grad()
def householder_local_step(
    module,
    x: torch.Tensor,
    signal_out: torch.Tensor,
    *,
    reverse: bool = False,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ``@torch.no_grad()`` ascent directions for ``SequentialHouseholder``.

    Returns ``(delta_vs, signal_in)`` matching the exact directional derivative
    of ``<signal_out, Q(x)>`` w.r.t. ``module.vs`` and ``x`` without autograd.
    """
    orig_shape = x.shape
    if module.k == 0:
        return torch.zeros_like(module.vs), signal_out.reshape(orig_shape)
    v, coeffs = module._coeffs(mask)
    x_flat = x.reshape(-1, module.dim)
    g = signal_out.reshape(-1, module.dim).clone()
    order = list(range(module.k - 1, -1, -1)) if reverse else list(range(module.k))

    states: list[torch.Tensor] = []
    cur = x_flat
    for idx in order:
        states.append(cur)
        vi = v[idx]
        ci = coeffs[idx]
        proj = (cur @ vi).unsqueeze(-1)
        cur = cur - (ci * proj) * vi

    # Reverse the dependent signal in order, but evaluate every norm
    # together and keep zero-length reflection gates on device.
    live = (v * v).sum(-1) > 1e-12
    delta_vs = torch.zeros_like(module.vs)
    for pos in range(len(order) - 1, -1, -1):
        idx = order[pos]
        xi = states[pos]
        vi = v[idx]
        ci = coeffs[idx]
        p = (xi @ vi).unsqueeze(-1)
        q = (g @ vi).unsqueeze(-1)
        dv_raw = -ci * ((p * g + q * xi - (ci * p * q) * vi).sum(dim=0))
        if mask is not None:
            dv_raw = dv_raw * mask[idx].to(dtype=dv_raw.dtype, device=dv_raw.device)
        delta_vs[idx] = torch.where(live[idx], dv_raw, 0.)
        g = torch.where(live[idx], g - (ci * q) * vi, g)
    return delta_vs, g.reshape(orig_shape)


@torch.no_grad()
def givens_local_step(
    module,
    x: torch.Tensor,
    signal_out: torch.Tensor,
    *,
    reverse: bool = False,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ``@torch.no_grad()`` ascent directions for ``GivensButterflyOrthogonal``.

    Returns ``(delta_theta, signal_in)`` matching the exact directional derivative
    of ``<signal_out, Q(x)>`` w.r.t. ``module.theta`` and ``x`` without autograd.
    """
    orig_shape = x.shape
    if module.n_levels == 0 or module.pair_count == 0:
        return torch.zeros_like(module.theta), signal_out.reshape(orig_shape)

    x_flat = x.reshape(-1, module.dim)
    g_flat = signal_out.reshape(-1, module.dim)
    if module.M > module.dim:
        x_flat = torch.nn.functional.pad(x_flat, (0, module.M - module.dim))
        g_flat = torch.nn.functional.pad(g_flat, (0, module.M - module.dim))

    if mask is not None:
        m_full = mask.to(dtype=torch.bool, device=x.device)
        if module.M > module.dim:
            m_full = torch.nn.functional.pad(m_full, (0, module.M - module.dim), value=False)
    else:
        m_full = None

    sweeps = list(range(module.n_sweeps - 1, -1, -1)) if reverse else list(range(module.n_sweeps))
    levels = list(range(module.n_levels - 1, -1, -1)) if reverse else list(range(module.n_levels))

    saved: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    y = x_flat
    for sw in sweeps:
        c_all = torch.cos(module.theta[sw])
        s_all = torch.sin(module.theta[sw])
        for k in levels:
            p = module.perms[k]
            inv_p = module.inv_perms[k]
            vp = module.valid_pairs[k]
            cr = torch.where(vp, c_all[k], torch.ones_like(c_all[k]))
            sr = torch.where(vp, s_all[k], torch.zeros_like(s_all[k]))
            active = vp
            if m_full is not None:
                mp = m_full.index_select(0, p).reshape(module.pair_count, 2)
                active = vp & mp[:, 0] & mp[:, 1]
                cr = torch.where(active, cr, torch.ones_like(cr))
                sr = torch.where(active, sr, torch.zeros_like(sr))
            pairs = y.index_select(1, p).reshape(y.shape[0], module.pair_count, 2)
            x0, x1 = pairs[..., 0], pairs[..., 1]
            if reverse:
                n0 = cr * x0 + sr * x1
                n1 = -sr * x0 + cr * x1
            else:
                n0 = cr * x0 - sr * x1
                n1 = sr * x0 + cr * x1
            out_pairs = torch.stack((n0, n1), dim=-1).reshape(y.shape[0], module.M)
            y = out_pairs.index_select(1, inv_p)
            saved.append((sw, k, cr, sr, active, n0, n1))

    delta_theta = torch.zeros_like(module.theta)
    g = g_flat
    for sw, k, cr, sr, active, n0, n1 in reversed(saved):
        p = module.perms[k]
        inv_p = module.inv_perms[k]
        g_pairs = g.index_select(1, p).reshape(g.shape[0], module.pair_count, 2)
        g0, g1 = g_pairs[..., 0], g_pairs[..., 1]
        if reverse:
            d_k = (n1 * g0 - n0 * g1).sum(dim=0)
            g0_in = cr * g0 - sr * g1
            g1_in = sr * g0 + cr * g1
        else:
            d_k = (-n1 * g0 + n0 * g1).sum(dim=0)
            g0_in = cr * g0 + sr * g1
            g1_in = -sr * g0 + cr * g1
        delta_theta[sw, k] = torch.where(active, d_k, torch.zeros_like(d_k))
        g_in_pairs = torch.stack((g0_in, g1_in), dim=-1).reshape(g.shape[0], module.M)
        g = g_in_pairs.index_select(1, inv_p)

    if module.M > module.dim:
        g = g[:, :module.dim]
    return delta_theta, g.reshape(orig_shape)


def _orthogonal_local_step(
    module, x: torch.Tensor, signal_out: torch.Tensor, *, reverse: bool = False
) -> tuple[nn.Parameter | None, torch.Tensor, torch.Tensor]:
    if hasattr(module, "vs"):
        d_param, d_x = householder_local_step(module, x, signal_out, reverse=reverse)
        return module.vs, d_param, d_x
    if hasattr(module, "theta"):
        d_param, d_x = givens_local_step(module, x, signal_out, reverse=reverse)
        return module.theta, d_param, d_x
    raise TypeError(f"Unsupported orthogonal factor {type(module).__name__}")


def _svd_inverse_and_remainder(
    svd, x_flat: torch.Tensor, z_target: torch.Tensor, z_actual: torch.Tensor, *, damp: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(E_self, r_self, x_target_exp)`` via damped SVD transpose (no matrix solve)."""
    h_actual = svd.q_out.forward(z_actual)
    h_target = svd.q_out.forward(z_target)
    sigma = svd.singular_values()
    d = max(float(damp), float(svd.damp), 1e-6)
    s_inv = sigma / (sigma * sigma + d * d)
    if svd.n_in <= svd.n_out:
        s_self = h_actual[..., :svd.rank] * s_inv
        s_tgt = h_target[..., :svd.rank] * s_inv
    else:
        s_self = torch.nn.functional.pad(h_actual * s_inv, (0, svd.n_in - svd.rank))
        s_tgt = torch.nn.functional.pad(h_target * s_inv, (0, svd.n_in - svd.rank))
    E_self = svd.q_in.reverse(s_self)
    r_self = x_flat - E_self
    x_target_exp = svd.q_in.reverse(s_tgt)
    return E_self, r_self, x_target_exp


# ---------------------------------------------------------------------------
# Dense SigmaPi4Stack trainer
# ---------------------------------------------------------------------------

class InverseSigmaPiStackTrainer:
    """Zero-autograd inverse-remainder trainer for ``SigmaPi4Stack`` (and ``SigmaPi4Layer``)."""

    def __init__(self, stack, cfg: InverseSigmaPiConfig | None = None):
        self.stack = stack
        self.cfg = cfg if cfg is not None else InverseSigmaPiConfig()
        self.stages = list(getattr(stack, "stages", [stack]))
        self.readout_gain: float = 1.0
        self._rms_state = {}
        self.enforce_svd_constraints_()

    @torch.no_grad()
    def enforce_svd_constraints_(self) -> None:
        if self.cfg.svd_s_max is None:
            return
        s_max = float(self.cfg.svd_s_max)
        for stage in self.stages:
            svd = getattr(stage.sigma, "svd", None)
            if svd is None:
                continue
            svd.s_max = s_max
            if svd.zero:
                svd.raw_sigma.clamp_(-s_max, s_max)
            else:
                cap = s_max - svd.s_min
                if cap > 1e-6:
                    max_raw = math.log(math.expm1(cap)) if cap < 20.0 else cap
                    svd.raw_sigma.clamp_max_(max_raw)

    def _precision_scale(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        if not self.cfg.precision_normalize:
            return tensor
        rms = tensor.square().mean().sqrt().clamp_min(1e-6)
        prev = self._rms_state.get(key, rms)
        ema = 0.9 * prev + 0.1 * rms
        self._rms_state[key] = ema
        return tensor / ema.clamp_min(1e-3)

    @torch.no_grad()
    def forward(self, x_lanes: torch.Tensor) -> torch.Tensor:
        y = self.stack(x_lanes)
        if self.cfg.use_readout_gain:
            y = y * self.readout_gain
        return y

    @staticmethod
    @torch.no_grad()
    def _sparse_transpose_expectation(sigma, a_sum: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Compute unweighted transpose expectation ``E = W^T a`` over ``four_routes``."""
        device = sigma.table.device
        table = sigma.table.to(device)
        live = (table >= 0) & (table < sigma.nInput)
        tgt_idx = torch.where(live, table, sigma.nInput).reshape(-1)
        out_pad = a_sum.new_zeros(sigma.nInput + 1, *a_sum.shape[1:])
        if sigma.four_routes is not None:
            routes = sigma.four_routes.view(sigma.nOutput, sigma.K, 2, 2).clamp_min(0.0).to(device)
            a_k = a_sum.to(device).unsqueeze(1).expand(-1, sigma.K, *([-1] * (a_sum.ndim - 1)))
            contrib = torch.einsum("ok...j,okij->ok...i", a_k, routes)
        else:
            w = torch.where(live, sigma.value.to(device).clamp_min(0.0).view(sigma.nOutput, sigma.K), 0.0)
            a_k = a_sum.to(device).unsqueeze(1).expand(-1, sigma.K, *([-1] * (a_sum.ndim - 1)))
            contrib = a_k * w.reshape(sigma.nOutput, sigma.K, *([1] * (a_k.ndim - 2)))
        contrib = torch.where(
            live.reshape(sigma.nOutput, sigma.K, *([1] * (contrib.ndim - 2))),
            contrib,
            torch.zeros_like(contrib),
        ).reshape(-1, *a_sum.shape[1:])
        out_pad.index_add_(0, tgt_idx, contrib)
        ids = inputs.to(device=device, dtype=torch.long)
        valid_ids = (ids >= 0) & (ids < sigma.nInput)
        return out_pad.index_select(0, torch.where(valid_ids, ids, sigma.nInput))

    @torch.no_grad()
    def step(self, x_lanes: torch.Tensor, y_target: torch.Tensor | None, *, output_error=None, diagnostics=True) -> dict[str, float]:
        """Perform one zero-autograd forward + inverse-remainder local update step."""
        cfg = self.cfg
        L = len(self.stages)

        # 1. Forward pass caching per-stage activations cleanly without autograd.
        records: list[dict[str, torch.Tensor]] = []
        cur = x_lanes
        for stage in self.stages:
            pi_out = stage.pi(cur)
            flat, lead = stage.sigma._flatten_lanes(pi_out)
            if stage.sigma.nonneg:
                L_f, d_f, U_f = stage.sigma._nonneg_factors()
                z_lin = stage.sigma._nonneg_forward_linear(flat, L_f, d_f, U_f)
            else:
                z_lin = stage.sigma.svd.forward(flat)
            z_tot = z_lin + stage.sigma.bias if stage.sigma.bias is not None else z_lin
            y_act = torch.tanh(z_tot) if stage.sigma.nonlinear else z_tot
            sig_out = stage.sigma._unflatten_lanes(y_act, lead, stage.sigma.nOutput)
            if stage.reduce_output:
                out_k = (sig_out[..., 0, :] - sig_out[..., 1, :]).clamp(-1.0, 1.0)
            else:
                out_k = sig_out
            records.append({
                "x_in": cur,
                "pi_out": pi_out,
                "flat": flat,
                "z_lin": z_lin,
                "y_act": y_act,
                "sig_out": sig_out,
                "out": out_k,
            })
            cur = out_k

        y_raw = cur
        gain = self.readout_gain if cfg.use_readout_gain else 1.0
        y_pred = y_raw * gain
        if output_error is not None:
            y_target = y_pred - output_error.reshape_as(y_pred)
        if diagnostics:
            loss = float((y_pred - y_target).square().mean())

        # Local scalar readout gain update (outside sigma <= 1 bidirectional stack).
        if cfg.use_readout_gain:
            err_top = y_target - y_pred
            denom = float((y_raw * y_raw).sum()) + 1e-6
            dg = float((y_raw * err_top).sum()) / denom
            self.readout_gain = max(0.05, min(20.0, self.readout_gain + cfg.readout_gain_lr * dg))
            target_internal = y_target / max(self.readout_gain, 1e-4)
        else:
            target_internal = y_target

        # 2. Optional fast bidirectional activity settling across intermediate stage boundaries.
        h_bound: list[torch.Tensor] = [x_lanes] + [r["out"].clone() for r in records]
        h_bound[-1] = h_bound[-1] + cfg.settle_rate * (target_internal - h_bound[-1])
        if cfg.settle_steps > 0 and L > 1:
            for _ in range(int(cfg.settle_steps)):
                # Top-down inverse proposals meet bottom-up forward proposals at each boundary.
                for k in range(L - 1, 0, -1):
                    stage_k = self.stages[k]
                    rev_k = stage_k.reverse(h_bound[k + 1]).clamp(1e-4, 1.0)
                    fwd_k = self.stages[k - 1](h_bound[k - 1])
                    mid = 0.5 * (fwd_k + rev_k)
                    h_bound[k] = ((1.0 - cfg.settle_rate) * h_bound[k] + cfg.settle_rate * mid).clamp(1e-4, 1.0)
                h_bound[-1] = records[-1]["out"] + cfg.settle_rate * (target_internal - records[-1]["out"])

        # 3. Simultaneous top-down inverse-remainder updates (buffered across all stages).
        buffered_updates: list[tuple[nn.Parameter, torch.Tensor]] = []
        max_sigma = 0.0
        energy_ratios: list[float] = []
        remainder_norms: list[float] = []
        orth_cosines: list[float] = []

        B_count = max(1, x_lanes.reshape(-1, *x_lanes.shape[-2:]).shape[0])
        target_k = h_bound[-1] if cfg.settle_steps > 0 else target_internal

        for k in range(L - 1, -1, -1):
            stage = self.stages[k]
            rec = records[k]
            lr_stage = cfg.lr * (cfg.layer_lr_ratio ** (L - 1 - k))

            # Sigma4 discrepancy
            lead = rec["pi_out"].shape[:-2]
            if stage.reduce_output:
                raw_out = rec["out"]
                err = target_k - raw_out
                # Symmetric push onto (for, against) lanes
                y_sig_target = rec["sig_out"].clone()
                y_sig_target[..., 0, :] = (y_sig_target[..., 0, :] + 0.5 * err).clamp(-0.999, 0.999)
                y_sig_target[..., 1, :] = (y_sig_target[..., 1, :] - 0.5 * err).clamp(-0.999, 0.999)
                tgt_flat = (
                    y_sig_target.transpose(-1, -2).reshape(*lead, stage.sigma._out2)
                    if stage.sigma.lane_dim == -2 else y_sig_target.reshape(*lead, stage.sigma._out2)
                )
            else:
                tgt_flat = (
                    target_k.transpose(-1, -2).reshape(*lead, stage.sigma._out2)
                    if stage.sigma.lane_dim == -2 else target_k.reshape(*lead, stage.sigma._out2)
                )
            delta_z = tgt_flat - rec["y_act"]
            if stage.sigma.nonlinear:
                delta_z = delta_z * (1.0 - rec["y_act"] * rec["y_act"]).clamp_min(0.05)

            delta_z = self._precision_scale(f"sigma_{k}", delta_z)
            # Clip local z step before inverting to prevent explosion on unbounded naive runs.
            delta_z = delta_z.clamp(-2.0, 2.0)
            z_star = rec["z_lin"] + delta_z

            svd = stage.sigma.svd
            if svd is not None:
                fan_scale = (1.0 / math.sqrt(max(1, svd.n_in))) if cfg.fan_in_normalize else 1.0
                lr_sig = lr_stage * fan_scale
                sigma = svd.singular_values()
                if diagnostics:
                    max_sigma = max(max_sigma, float(sigma.abs().max()))

                u = svd.q_in.forward(rec["flat"])
                if svd.n_in <= svd.n_out:
                    v_core = u * sigma
                    v_pad = torch.nn.functional.pad(v_core, (0, svd.n_out - svd.n_in)) if svd.n_out > svd.n_in else v_core
                else:
                    v_core = u[..., :svd.rank] * sigma
                    v_pad = v_core

                # Local q_out step
                e_v = svd.q_out.forward(delta_z)
                q_out_p, d_q_out, _ = _orthogonal_local_step(svd.q_out, v_pad, delta_z, reverse=True)
                buffered_updates.append((q_out_p, lr_sig * d_q_out / B_count - cfg.weight_decay * q_out_p))

                # Local raw_sigma step with optional orthogonal-remainder alignment + Oja decay
                ds_base = (u[..., :svd.rank] * e_v[..., :svd.rank]).mean(dim=0)
                if svd.zero:
                    d_raw_sigma = ds_base
                else:
                    grad_softplus = torch.sigmoid(svd.raw_sigma).clamp_min(1e-2)
                    d_raw_sigma = ds_base * grad_softplus
                d_raw_sigma = d_raw_sigma - cfg.weight_decay * svd.raw_sigma
                buffered_updates.append((svd.raw_sigma, lr_sig * d_raw_sigma))

                # Inverse expectation + orthogonal remainder diagnostics and q_in local step
                E_self, r_self, x_tgt_exp = _svd_inverse_and_remainder(
                    svd, rec["flat"], z_star, rec["z_lin"], damp=cfg.ridge_damp
                )
                if diagnostics:
                    x_n2 = float((rec["flat"] * rec["flat"]).sum()) + 1e-12
                    E_n2 = float((E_self * E_self).sum())
                    r_n2 = float((r_self * r_self).sum())
                    energy_ratios.append((E_n2 + r_n2) / x_n2)
                    remainder_norms.append(math.sqrt(r_n2 / B_count))
                    denom_cos = math.sqrt(max(1e-12, E_n2 * r_n2))
                    orth_cosines.append(float((E_self * r_self).sum()) / denom_cos)

                if cfg.orthogonal_remainder:
                    # Inverse-remainder signal combines top-down correction (delta_x = x_tgt_exp - E_self)
                    # with damped orthogonal unexplained remainder.
                    delta_x = x_tgt_exp - E_self
                    e_u = svd.q_in.forward(delta_x)
                    sig_eff = sigma
                    u_sig = torch.nn.functional.pad(
                        e_v[..., :svd.rank] * sig_eff, (0, svd.n_in - svd.rank)
                    ) if svd.n_in > svd.rank else (e_v[..., :svd.rank] * sig_eff)
                    q_in_sig = 0.5 * (u_sig + e_u)
                else:
                    q_in_sig = torch.nn.functional.pad(
                        e_v[..., :svd.rank] * sigma, (0, svd.n_in - svd.rank)
                    ) if svd.n_in > svd.rank else (e_v[..., :svd.rank] * sigma)
                    delta_x = svd.q_in.reverse(q_in_sig)

                q_in_p, d_q_in, _ = _orthogonal_local_step(svd.q_in, rec["flat"], q_in_sig, reverse=False)
                buffered_updates.append((q_in_p, lr_sig * d_q_in / B_count - cfg.weight_decay * q_in_p))

                if stage.sigma.bias is not None:
                    buffered_updates.append((stage.sigma.bias, lr_sig * delta_z.mean(dim=0)))

                x_pi_flat_target = rec["flat"] + (cfg.settle_rate if cfg.settle_steps > 0 else 1.0) * delta_x
                _, lead = stage.sigma._flatten_lanes(rec["pi_out"])
                y_pi_target = stage.sigma._unflatten_lanes(x_pi_flat_target, lead, stage.pi.nOutput).clamp(1e-4, 1.0)
            else:
                y_pi_target = stage.sigma.reverse(tgt_flat.reshape_as(rec["sig_out"])).clamp(1e-4, 1.0)

            # Pi4 local log-domain update (separate positive k=0 and negative k=1 lanes)
            pi = stage.pi
            pi_fan = (1.0 / max(1, pi.nInput)) if cfg.fan_in_normalize else 1.0
            lr_pi = lr_stage * pi_fan
            Lx = membership_log(rec["x_in"])     # [B, 2, nInput]
            Ly = membership_log(rec["pi_out"])   # [B, 2, nOutput]
            Ly_star = membership_log(y_pi_target)
            dLy = self._precision_scale(f"pi_{k}", Ly_star - Ly)
            dLy = dLy.clamp(-3.0, 3.0)
            signs = torch.where(pi.raw < 0, -1.0, 1.0)
            # Average over all leading dims except (-2, -1)
            Lx_flat = Lx.reshape(B_count, pi.lanes, pi.nInput)
            dLy_flat = dLy.reshape(B_count, pi.lanes, pi.nOutput)
            hebb = torch.einsum("bki,bko->kio", Lx_flat, dLy_flat) / float(B_count)
            d_raw = signs * hebb - cfg.weight_decay * pi.raw
            buffered_updates.append((pi.raw, lr_pi * d_raw))

            if k > 0:
                x_prev_exp = pi.reverse(y_pi_target)
                if cfg.settle_steps > 0:
                    target_k = ((1.0 - cfg.settle_rate) * h_bound[k] + cfg.settle_rate * x_prev_exp).clamp(1e-4, 1.0)
                else:
                    target_k = x_prev_exp.clamp(1e-4, 1.0)

        # 4. Apply all buffered updates simultaneously (prevent mid-pass target shift).
        for param, step_val in buffered_updates:
            param.add_(torch.where(torch.isfinite(step_val).all(), step_val.clamp(-0.5, 0.5), 0.))
        self.enforce_svd_constraints_()
        if not diagnostics:
            return {}

        return {
            "loss": loss,
            "max_sigma": max_sigma,
            "energy_ratio": sum(energy_ratios) / max(1, len(energy_ratios)),
            "remainder_norm": sum(remainder_norms) / max(1, len(remainder_norms)),
            "orthogonality_cos": sum(orth_cosines) / max(1, len(orth_cosines)),
            "readout_gain": float(self.readout_gain),
        }


# ---------------------------------------------------------------------------
# Sparse ConceptualSpace + Perception Pi/Sigma trainer
# ---------------------------------------------------------------------------

class _LocalRows:
    """One bank's proposals, indexed by physical row for this brick only.

    Each proposal is computed against the same unmodified weights. The mean
    of capped nonnegative rows is itself capped and nonnegative. Keep only
    touched rows, with no inventory-sized parameter mirror or checkpoint state.
    """
    def __init__(self, weight):
        self.weight = weight
        self.rows = []
        self.proposals = []

    def add(self, rows, proposal):
        if len(rows):
            self.rows.append(rows)
            self.proposals.append(proposal.to(self.weight))

    def apply_local_updates(self):
        if not self.rows:
            return
        ids = torch.cat(self.rows)
        proposed = torch.cat(self.proposals)
        rows, index, count = ids.unique(return_inverse=True, return_counts=True)
        if len(rows) == len(ids):
            self.weight.index_copy_(0, ids, proposed)
            return
        # Average changes relative to the old row to preserve small steps.
        delta = proposed - self.weight[ids]
        update = delta.new_zeros(len(rows), *delta.shape[1:]).index_add_(0, index, delta)
        update /= count.reshape(-1, *([1] * (update.ndim - 1)))
        self.weight.index_copy_(0, rows, self.weight[rows] + update)


class InverseConceptualOrderTrainer:
    """Zero-autograd inverse-remainder trainer across sparse conceptual orders.

    Covers:
    * ``cs.order_zero`` (:class:`Layers.SparseSigma4`)
    * ``store.orders[k]`` (:class:`Layers.SparseSigma4`)
    * ``store.symbol_table.pi`` (:class:`SigmaPi4.SparsePi4`)
    * ``store.field_pi[k]`` (:class:`Layers.OrderFieldPi`)
    * optional ``basic_pi`` (:class:`OrderZero.SparsePositivePi`)
    * ``cs.intuition`` (:class:`IntuitionLayer.IntuitionLayer`)
    """

    def __init__(self, cs, cfg: InverseSigmaPiConfig | None = None, *, basic_pi=None):
        self.cs = cs
        self.store = cs._concept_allocator.layer(0)
        self.cfg = cfg if cfg is not None else InverseSigmaPiConfig()
        self.basic_pi = basic_pi
        self._pending = None
        self._rms_state = {}
        self.enforce_spectral_cap_()

    def _propose(self, layer, name, rows, proposal):
        weight = getattr(layer, name).view(-1, *proposal.shape[1:])
        if self._pending is None:
            weight.index_copy_(0, rows, proposal.to(weight))
            return
        key = (layer, name)
        if key not in self._pending:
            self._pending[key] = _LocalRows(weight)
        self._pending[key].add(rows, proposal)

    @torch.no_grad()
    def apply_brick(self, receipts):
        self._pending = {}
        try:
            sigma_batches = {}
            for order, receipt in receipts:
                self.apply_receipt(order, receipt, batches=sigma_batches)
            for (sigma, rate, *_), group in sigma_batches.items():
                self._candidate_batch(sigma, rate, group)
            for bank in self._pending.values():
                bank.apply_local_updates()
        finally:
            self._pending = None

    @staticmethod
    def _active(x):
        return x.flatten(1).ne(0).any(1)

    def _sigma_rows(self, sigma, rows, delta, ids, inputs, lr):
        """Only contract the two live axes. No [inventory,K,B,E,2] gather."""
        live = self._active(delta)
        # A frozen concept's row does not move: the gradient path zeroes its
        # entries (Layers._zero_frozen_rows; order zero's rows are read from
        # the owner, as ConceptualSpace._zero_frozen_entries reads them).
        frozen = set(getattr(sigma, 'frozen_rows', ()))
        if sigma is getattr(self.cs, 'order_zero', None) and getattr(self.cs, '_frozen_concepts', None):
            frozen |= {row for row in self.cs._frozen_rows() if row < sigma.nOutput}
        if frozen:
            live = live & ~torch.isin(rows, torch.tensor(sorted(frozen), dtype=rows.dtype, device=rows.device))
        rows, delta = rows[live], delta[live]
        used = self._active(inputs) & (ids >= 0) & (ids < sigma.nInput)
        if hasattr(sigma, 'source_range'):
            lo, hi = sigma.source_range
            used &= ((ids >= lo) & (ids < hi)) | (ids >= sigma._bias_column)
        ids, inputs = ids[used], inputs[used]
        if not len(rows) or not len(ids):
            return
        x, d = inputs.float().flatten(1, -2), delta.float().flatten(1, -2)
        start = getattr(sigma, 'full_start', sigma.nOutput)
        sparse = (rows < start) | (rows >= start + getattr(sigma, 'n_candidates', 0))
        r = rows[sparse]
        cap = self.cfg.svd_s_max
        if len(r):
            table = sigma.table[r]
            symbol = table.clamp_min(0) % sigma.nSymbols
            if sigma.floating:
                symbol = sigma.owners().to(ids.device)[symbol]
            table = torch.where(table >= 0, symbol, -1)
            pos = ids.new_full((sigma.nInput + 1,), len(ids))
            pos[ids] = torch.arange(len(ids), device=ids.device)
            slot = pos[torch.where((table >= 0) & (table < sigma.nInput), table, sigma.nInput)]
            i, j = (slot < len(ids)).nonzero(as_tuple=True)
            src, err = x[slot[i, j]], d[sparse][i]
            rate = lr / x.size(1) / (table >= 0).sum(1)[i].clamp_min(1)
            if sigma.four_routes is not None:
                w = sigma.four_routes.view(sigma.nOutput, sigma.K, 2, 2)
                step = (src.transpose(1, 2) @ err) * rate[:, None, None]
                axes = (1, 2)
            else:
                w = sigma.value.view(sigma.nOutput, sigma.K)
                step = ((src[..., 0]-src[..., 1]) * (err[..., 0]-err[..., 1])).sum(1) * rate
                axes = (1,)
            block = w[r]
            block[i, j] = (block[i, j] + step.to(w)).clamp_min(0)
            if cap is not None:
                block *= cap / block.norm(dim=axes, keepdim=True).clamp_min(cap)
            name = 'four_routes' if sigma.four_routes is not None else 'value'
            self._propose(sigma, name, r, block)
        seats = rows[~sparse] - start
        if len(seats):
            err = d[~sparse].flatten(1)
            pos, neg = sigma.candidate_weight, sigma.candidate_against
            blocks = []
            for w, v in ((pos, x), (neg, x.flip(-1))):
                block = w[seats]
                step = (err @ v.flatten(1).T) * (lr / err.size(1) / len(ids))
                block.index_add_(1, ids, step.to(w))
                blocks.append(block.clamp_min_(0))
            if cap is not None:
                norm = sum(b.square().sum(1, keepdim=True) for b in blocks).sqrt()
                for b in blocks:
                    b.mul_(cap / norm.clamp_min(cap))
            self._propose(sigma, 'candidate_weight', seats, blocks[0])
            self._propose(sigma, 'candidate_against', seats, blocks[1])

    def _candidate_batch(self, sigma, lr, group):
        """Contract matched candidate-only descents together after the break.

        Receipts have already passed the per-round validity and RMS checks.
        Keep separate row counts and norm caps before averaging proposals.
        """
        pos, neg = sigma.candidate_weight, sigma.candidate_against
        rows, delta, ids, inputs = group[0]
        width = len(ids) * delta[0].numel()
        # Bound temporary operands on long bricks and wide openings.
        tile = max(1, min(32, (1 << 22) // max(width, pos.numel())))
        for offset in range(0, len(group), tile):
            chunk = group[offset:offset + tile]
            rows, errors, ids, pairs = zip(*chunk)
            seats = torch.stack(rows) - sigma.full_start
            d = torch.stack(errors).float().flatten(2)
            columns = torch.stack(ids)
            current, delay = map(torch.stack, zip(*pairs))
            x = torch.cat((current, delay.expand(-1, -1, -1, current.size(3), -1)), 1).float()
            used = x.flatten(2).ne(0).any(-1)
            counts = used.sum(1)
            active = d.ne(0).any(-1) & (counts > 0)[:, None]
            rate = lr / d.size(2) / counts.clamp_min(1)
            blocks = []
            for w, v in ((pos, x), (neg, x.flip(-1))):
                step = d.bmm(v.flatten(2).transpose(1, 2)) * rate[:, None, None]
                block = w[seats]
                block.scatter_add_(2, columns[:, None].expand_as(step), step.to(w))
                blocks.append(block.clamp_min_(0))
            cap = self.cfg.svd_s_max
            if cap is not None:
                norm = sum(b.square().sum(-1, keepdim=True) for b in blocks).sqrt()
                for b in blocks:
                    b.mul_(cap / norm.clamp_min(cap))
            take = seats[active]
            self._propose(sigma, 'candidate_weight', take, blocks[0][active])
            self._propose(sigma, 'candidate_against', take, blocks[1][active])

    def _percepts(self, ids, obs, decoded, held, down):
        # The decoder reads signed presences. Match by physical address,
        # excluding padding and unobserved rows from both learning rules.
        if not len(decoded):
            return
        order = decoded.argsort()
        loc = order[torch.searchsorted(decoded[order], ids).clamp_max(len(order)-1)]
        active = (ids >= 0) & (decoded[loc] == ids) & self._active(obs)
        if not active.any():
            return
        ids, obs = ids[active], obs[active]
        diff = signed_lanes(held[loc[active]]) - obs
        if not diff.isfinite().all():
            return
        lr = self.cfg.lr * self.cfg.layer_lr_ratio ** len(self.store.orders)
        err = self._precision_scale("percept", diff).clamp(-1, 1)
        # A larger denominator lowers the reconstructed presence. Strengthen
        # an active route when its reconstruction overshoots the observation.
        rows = self._active(down).nonzero().flatten()
        self._sigma_rows(self.cs.order_zero, rows, down[rows], ids, err, lr)
        basic = getattr(self.cs, "basic_percepts", None)
        for bank in (getattr(basic, "pi", None), getattr(basic, "value_pi", None)):
            if bank is None:
                continue
            valid = ids < bank.n_rows
            r = ids[valid]
            if not len(r):
                continue
            w = bank.raw_values[r].clamp_min(0) * bank.mask[r]
            seen = obs[valid, ..., 0]
            change = (membership_log(seen) * err[valid, ..., 0] * (seen > 0)).flatten(1).mean(1)
            step = lr * w * change[:, None] / w.square().sum(1, keepdim=True).clamp_min(1e-6)
            self._propose(bank, 'raw_values', r, (bank.raw_values[r] + step).clamp_min(0))

    def _products(self, cols, logs, values, pools, lr):
        packed = isinstance(values, tuple)
        size, values = values if packed else (len(values), values)
        active = self._active(logs) & (cols >= 0) & (cols < size)
        cols, logs = cols[active], logs[active]
        if not len(cols):
            return
        logs = self._precision_scale("products", logs).clamp(-2, 2)
        # A field product supersedes its stated symbol on promoted seats.
        stated = torch.ones_like(cols, dtype=torch.bool)
        lo = 0
        for layer, field in zip((p for p in self.store.field_pi if p.nOutput), pools):
            if field is None:
                lo += layer.nOutput
                continue
            inside = (cols >= lo) & (cols < lo + layer.nOutput)
            r = cols[inside] - lo
            coords = layer.coordinates[r]
            live = coords[:, 0] >= 0
            stated[inside] = ~live
            r, coords = r[live], coords[live]
            if len(r):
                src = field[..., coords.clamp_min(0)].movedim(-2, 0)
                error = logs[inside][live].unsqueeze(-1)
                power = layer.exponents[r]
                required = ((coords >= 0) & (power > 0)).view(len(r), *([1] * (src.ndim - 2)), -1)
                complete = ((src > 0) | ~required).all(-1, keepdim=True)
                chart = torch.where(src > 0, src, 1.).log()
                step = (chart * error * complete).flatten(1, -2).mean(1)
                self._propose(layer, 'exponents', r, (power + lr * step * (coords >= 0)).clamp_min(0))
            if hasattr(layer, 'full_start'):
                seat = cols - lo - layer.full_start
                dense = inside & (seat >= 0) & (seat < layer.n_candidates)
                stated &= ~dense
                if dense.any():
                    x = field.flatten(0, -2)
                    err = logs[dense].flatten(1)
                    # d log(Pi) / d exponent is the input log coordinate.
                    # Silent readings do not carry any product evidence.
                    rows = seat[dense]
                    w = layer.candidate_weight
                    chart = membership_log(x.to(err))
                    required = layer.receptive_weights()[rows] >= 1
                    missing = required.to(err) @ (x <= 0).to(err).T
                    valid = x.any(-1) & (missing == 0)
                    change = (err * valid) @ chart / x.size(0)
                    self._propose(layer, 'candidate_weight', rows, (w[rows] + lr * change.to(w)).clamp_min(0))
            lo += layer.nOutput
        pi = self.store.symbol_table.pi
        count = int(pi._n)
        if not count or not stated.any():
            return
        row, inp = pi.entry_row[:count], pi.entry_input[:count]
        lookup = cols.new_full((pi.nOutput,), -1)
        lookup[cols[stated]] = torch.arange(len(cols), device=cols.device)[stated]
        edge = ((lookup[row] >= 0) & (inp >= 0) & (inp < size)).nonzero().flatten()
        x = values[edge if packed else inp[edge]].gather(-1, pi.lane_sources[edge, None, None, :].expand(-1, *values.shape[1:]))
        delta = (membership_log(x) * (x > 0) * logs[lookup[row[edge]]]).flatten(1).mean(1)
        floor = (pi.entry_kind[edge] == pi.DIAGONAL).to(pi.value)
        self._propose(pi, 'value', edge, torch.maximum(floor, pi.value[edge] + lr * delta))

    @torch.no_grad()
    def apply_receipt(self, order, receipt, *, batches=None):
        """Consume one matched descent, after the optimizer succeeds."""
        if order == 0:
            self._percepts(*receipt)
            return
        rows, residual, ids, inputs, cols, logs, values, pools = receipt
        if not residual.any() or not residual.isfinite().all():
            return
        k = self.store._order_of_sigma.index(order)
        lr = self.cfg.lr * self.cfg.layer_lr_ratio ** (len(self.store.orders) - 1 - k)
        error = self._precision_scale(f"sigma{order}", residual).clamp(-1, 1)
        sigma = self.store.orders[k]
        # Salience packs just the legal source block, bias and delay for
        # a full bank without indexed routes. All its rows are candidates.
        if isinstance(inputs, tuple) and batches is not None and len(rows):
            key = (sigma, lr, rows.shape, error.shape, ids.shape, inputs[0].shape, inputs[1].shape)
            batches.setdefault(key, []).append((rows, error, ids, inputs))
        else:
            if isinstance(inputs, tuple):
                current, delay = inputs
                inputs = torch.cat((current, delay.expand(-1, -1, current.size(2), -1)))
            self._sigma_rows(sigma, rows, error, ids, inputs, lr)
        self._products(cols, logs, values, pools, lr)

    @torch.no_grad()
    def enforce_spectral_cap_(self) -> float:
        """Keep active sparse row norms bounded (``<= svd_s_max``) across Sigma orders."""
        cap = self.cfg.svd_s_max
        max_norm = 0.0
        sigmas = [self.cs.order_zero, *list(self.store.orders)]
        for sigma in sigmas:
            if hasattr(sigma, 'full_start') and cap is not None:
                pos, neg = sigma.candidate_weight, sigma.candidate_against
                norm = (pos.square() + neg.square()).sum(1, keepdim=True).sqrt()
                scale = cap / norm.clamp_min(cap)
                pos.mul_(scale)
                neg.mul_(scale)
            if sigma.four_routes is not None:
                sigma.four_routes.clamp_min_(0.0)
                w = sigma.four_routes.view(sigma.nOutput, sigma.K, 2, 2)
                lane_norm = w.square().sum(dim=(1, 2)).sqrt()
                if cap is not None:
                    scale = torch.where(lane_norm > cap, float(cap) / lane_norm.clamp_min(1e-8), 1.0)
                    w.mul_(scale[:, None, None, :])
                    lane_norm = w.square().sum(dim=(1, 2)).sqrt()
                cur_max = float(lane_norm.max()) if lane_norm.numel() else 0.0
                max_norm = max(max_norm, cur_max)
            else:
                sigma.value.clamp_min_(0.0)
                w = sigma.value.view(sigma.nOutput, sigma.K)
                row_norm = w.square().sum(dim=1).sqrt()
                if cap is not None:
                    scale = torch.where(row_norm > cap, float(cap) / row_norm.clamp_min(1e-8), 1.0)
                    w.mul_(scale[:, None])
                    row_norm = w.square().sum(dim=1).sqrt()
                cur_max = float(row_norm.max()) if row_norm.numel() else 0.0
                max_norm = max(max_norm, cur_max)
        return max_norm

    def _precision_scale(self, key: str, tensor: torch.Tensor) -> torch.Tensor:
        if not self.cfg.precision_normalize:
            return tensor
        rms = tensor.square().mean().sqrt().clamp_min(1e-6)
        prev = self._rms_state.get(key, rms)
        ema = 0.9 * prev + 0.1 * rms
        self._rms_state[key] = ema
        return tensor / ema.clamp_min(1e-3)

    @staticmethod
    @torch.no_grad()
    def _sigma_local_hebbian(
        sigma,
        input_lanes: torch.Tensor,      # [nInput_or_S, ..., 2]
        input_ids: torch.Tensor,        # [P] indices into sigma.nInput
        delta_target: torch.Tensor,     # [nOutput, ..., 2]
        lr: float,
        weight_decay: float,
        fan_in_normalize: bool,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Compute exact local outer-product update for active ``SparseSigma4`` entries."""
        device = sigma.table.device
        # Index input_lanes by sigma.table using valid lookup
        table = sigma.table.to(device)               # [nOutput, K]
        live = (table >= 0) & (table < sigma.nInput)
        # Build lookup from input id -> row in input_lanes
        P = int(input_ids.shape[0])
        id_t = input_ids.to(device=device, dtype=torch.long)
        in_map = torch.full((sigma.nInput + 1,), P, dtype=torch.long, device=device)
        valid_in = (id_t >= 0) & (id_t < sigma.nInput)
        in_map[torch.where(valid_in, id_t, sigma.nInput)] = torch.arange(P, device=device)

        slot_pos = in_map[torch.where(live, table, sigma.nInput)]
        in_live = live & (slot_pos < P)
        padded_in = torch.cat((input_lanes.to(device), input_lanes.new_zeros(1, *input_lanes.shape[1:])), dim=0)
        x_tab = padded_in.index_select(0, slot_pos.clamp_max(P).reshape(-1)).reshape(
            sigma.nOutput, sigma.K, *padded_in.shape[1:]
        )  # [nOutput, K, ..., 2]
        d_tab = delta_target.to(device).unsqueeze(1).expand(-1, sigma.K, *([-1] * (delta_target.ndim - 1)))

        # Reduce all middle dimensions (batch, readings) into an outer product over (in_lane, out_lane).
        x_flat = x_tab.reshape(sigma.nOutput, sigma.K, -1, 2)
        d_flat = d_tab.reshape(sigma.nOutput, sigma.K, -1, 2)
        denom = float(max(1, x_flat.shape[2]))
        if fan_in_normalize:
            row_fan = live.sum(dim=1, keepdim=True).clamp_min(1).to(x_flat.dtype)[:, :, None, None]
            denom_t = denom * row_fan
        else:
            denom_t = denom

        mask_k = in_live[:, :, None, None]
        if sigma.four_routes is not None:
            # Separate updates for all 4 unsigned pathways (for/against -> for/against).
            hebb = torch.einsum("okbi,okbj->okij", x_flat, d_flat) / denom_t
            hebb = torch.where(mask_k, hebb, torch.zeros_like(hebb)).reshape(-1, 2, 2)
            cur = sigma.four_routes.view(-1, 2, 2)
            upd = lr * hebb - (lr * weight_decay) * torch.where(live.reshape(-1, 1, 1), cur, 0.0)
            return [(sigma.four_routes, upd)]
        # Scalar positive/signed route
        x_s = x_flat[..., 0] - x_flat[..., 1]
        d_s = d_flat[..., 0] - d_flat[..., 1]
        hebb = (x_s * d_s).sum(dim=-1) / (denom_t.squeeze(-1).squeeze(-1) if isinstance(denom_t, torch.Tensor) else denom_t)
        hebb = torch.where(in_live, hebb, torch.zeros_like(hebb)).reshape(-1)
        upd = lr * hebb - (lr * weight_decay) * torch.where(live.reshape(-1), sigma.value, 0.0)
        return [(sigma.value, upd)]

    @staticmethod
    @torch.no_grad()
    def _sparse_transpose_expectation(sigma, a_sum: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        """Compute unweighted transpose expectation ``E = W^T a`` over ``four_routes``."""
        device = sigma.table.device
        table = sigma.table.to(device)
        live = (table >= 0) & (table < sigma.nInput)
        tgt_idx = torch.where(live, table, sigma.nInput).reshape(-1)
        out_pad = a_sum.new_zeros(sigma.nInput + 1, *a_sum.shape[1:])
        if sigma.four_routes is not None:
            routes = sigma.four_routes.view(sigma.nOutput, sigma.K, 2, 2).clamp_min(0.0).to(device)
            a_k = a_sum.to(device).unsqueeze(1).expand(-1, sigma.K, *([-1] * (a_sum.ndim - 1)))
            contrib = torch.einsum("ok...j,okij->ok...i", a_k, routes)
        else:
            w = torch.where(live, sigma.value.to(device).clamp_min(0.0).view(sigma.nOutput, sigma.K), 0.0)
            a_k = a_sum.to(device).unsqueeze(1).expand(-1, sigma.K, *([-1] * (a_sum.ndim - 1)))
            contrib = a_k * w.reshape(sigma.nOutput, sigma.K, *([1] * (a_k.ndim - 2)))
        contrib = torch.where(
            live.reshape(sigma.nOutput, sigma.K, *([1] * (contrib.ndim - 2))),
            contrib,
            torch.zeros_like(contrib),
        ).reshape(-1, *a_sum.shape[1:])
        out_pad.index_add_(0, tgt_idx, contrib)
        ids = inputs.to(device=device, dtype=torch.long)
        valid_ids = (ids >= 0) & (ids < sigma.nInput)
        return out_pad.index_select(0, torch.where(valid_ids, ids, sigma.nInput))

    @torch.no_grad()
    def step(
        self,
        percept_lanes: torch.Tensor,     # [P, B, R, 2]
        percept_rows: torch.Tensor,      # [P] indices into order_zero.nInput
        *,
        target_concepts: torch.Tensor | None = None,  # optional [V, B, R, 2]
        basic_memberships: torch.Tensor | None = None,
        field_inputs: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """One zero-autograd inverse-remainder step over all orders of ``ConceptualSpace``."""
        import Salience
        cfg = self.cfg
        cs = self.cs
        store = self.store
        device = percept_lanes.device
        percept_ids = torch.as_tensor(percept_rows, dtype=torch.long, device=device).reshape(-1)
        V = int(cs.nVectors)
        n_orders = 1 + len(store.orders)

        # 1. Bottom-up forward pass across all orders
        o0 = cs.order_zero.read_lanes(percept_lanes, percept_ids, torch.arange(cs.order_zero.nOutput, device=device))
        opening = o0[:cs._order_caps()[0]]
        # Local replay uses physical seats. The live inventory may be
        # packed differently per stream and must never advance the delay.
        c_bottom, _, _ = cs._compose_at_rows(
            opening, cs._order_caps(), torch.arange(V, device=device), packed=False)
        if field_inputs is None:
            field_inputs = c_bottom

        # Initialize settled concept state (nudge top order if supervision provided, else settle via Salience)
        c_settled = c_bottom.clone()
        if target_concepts is not None:
            c_settled = c_settled + cfg.settle_rate * (target_concepts.to(c_settled) - c_settled)

        # 2. Fast bidirectional settling rounds between bottom-up reads and top-down Salience.above
        n_settle = max(1, int(cfg.settle_steps)) if cfg.settle_steps > 0 else 0
        for _ in range(n_settle):
            above_prop = Salience.above(cs, c_settled, charted=True)
            c_settled = ((1.0 - cfg.settle_rate) * c_bottom + cfg.settle_rate * above_prop).clamp(0.0, 1.0)
            if target_concepts is not None:
                cap0 = cs._order_caps()[0]
                c_settled[cap0:] = target_concepts[cap0:].to(c_settled)

        # 3. Top-down inverse projection down to Order 0 and percepts
        down_concepts = Salience.above(cs, c_settled, charted=True) if n_settle == 0 else c_settled
        # Order-0 expectation back onto percept rows (charted inverse)
        o0_n = cs.order_zero.nOutput
        o0_sum_tgt = bounded_atanh(down_concepts[:o0_n].clamp(-0.999, 0.999), EPS_LOG) if cs.order_zero.nonlinear else down_concepts[:o0_n]
        if cfg.orthogonal_remainder:
            p_hat_lanes = self._sparse_transpose_expectation(cs.order_zero, o0_sum_tgt, percept_ids)
        elif cs.order_zero.uses_lane_routes():
            p_hat_lanes = cs.order_zero.back_rows_lanes(o0_sum_tgt, percept_ids)
        else:
            p_hat_signed = cs.order_zero.back_rows(o0_sum_tgt[..., 0] - o0_sum_tgt[..., 1], percept_ids)
            p_hat_lanes = signed_lanes(p_hat_signed)

        # Signed percept remainder: E = p_hat_lanes, r_0 = percept_lanes - E
        r_0 = percept_lanes - p_hat_lanes
        recon_mse = float(r_0.square().mean())
        x0_n2 = float((percept_lanes * percept_lanes).sum()) + 1e-12
        E0_n2 = float((p_hat_lanes * p_hat_lanes).sum())
        r0_n2 = float((r_0 * r_0).sum())
        energy_ratio_0 = (E0_n2 + r0_n2) / x0_n2

        # 4. Collect buffered local updates simultaneously across all orders
        updates: list[tuple[torch.Tensor, torch.Tensor]] = []
        order_remainders: dict[str, float] = {"order_0_percept_mse": recon_mse}

        # --- Order 0 SparseSigma4 ---
        lr_0 = cfg.lr * (cfg.layer_lr_ratio ** (n_orders - 1))
        # Percept remainder pulls percept target toward observation, and back-projects through order_zero forward discrepancy
        p_error = self._precision_scale("cs_o0_p", r_0)
        o0_rows = torch.arange(o0_n, device=device)
        o0_from_p = (
            cs.order_zero.sums(p_error.clamp_min(0.0), percept_ids, o0_rows, piles=True)
            - cs.order_zero.sums((-p_error).clamp_min(0.0), percept_ids, o0_rows, piles=True)
        )
        o0_top_down = down_concepts[:o0_n] - o0
        # Combine top-down expectation discrepancy + upward-projected percept reconstruction error
        o0_delta = o0_from_p + cfg.settle_rate * o0_top_down
        o0_delta = self._precision_scale("cs_o0", o0_delta).clamp(-1.0, 1.0)
        updates.extend(self._sigma_local_hebbian(
            cs.order_zero, percept_lanes, percept_ids, o0_delta,
            lr_0, cfg.weight_decay, cfg.fan_in_normalize
        ))

        def candidates(layer, ids, lanes, delta, rate):
            if not hasattr(layer, 'full_start'):
                return
            # The non-negative routes map same and opposite lanes.
            start = layer.full_start
            error = delta[start:start + layer.n_candidates].flatten(1)
            count = max(1, error.shape[1] * lanes.shape[0])
            for weights, inputs in ((layer.candidate_weight, lanes),
                                    (layer.candidate_against, lanes.flip(-1))):
                if weights is None:
                    continue
                valid = (ids >= 0) & (ids < weights.shape[1])
                if hasattr(layer, 'source_range'):
                    lo, hi = layer.source_range
                    valid &= ((ids >= lo) & (ids < hi)) | (ids >= layer._bias_column)
                change = (error @ inputs.flatten(1).T) * (rate / count)
                step = torch.zeros_like(weights)
                step.index_add_(1, ids.clamp(0, weights.shape[1]-1), (change * valid).to(step))
                updates.append((weights, step))

        candidates(cs.order_zero, percept_ids, percept_lanes, o0_delta, lr_0)
        # --- Higher Orders: SparseSigma4 + SparsePi4 (symbols) ---
        pi = store.symbol_table.pi
        row_offset = cs._order_caps()[0]
        # Build input view indexed by physical rows [0..V)
        for k, sigma_k in enumerate(store.orders):
            lr_k = cfg.lr * (cfg.layer_lr_ratio ** (n_orders - 2 - k))
            order_rows = sigma_k.nOutput
            in_rows = torch.arange(sigma_k.nInput, device=device)
            # Re-read sigma_k's actual symbol/owner input lanes for c_bottom vs down_concepts
            c_below_actual = c_bottom[:sigma_k.nInput]
            if sigma_k.floating:
                # SparseSigma4 with floating=True reads symbol_table.pi outputs over owner concepts
                if int(pi._n) > 0:
                    sym_vals = pi.forward(c_bottom, torch.arange(c_bottom.shape[0], device=device),
                                          torch.arange(sigma_k.nSymbols, device=device))
                else:
                    sym_vals = c_bottom[:sigma_k.nSymbols]
                in_vals = sym_vals
                in_ids = torch.arange(sym_vals.shape[0], device=device)
            else:
                in_vals = c_below_actual
                in_ids = in_rows

            actual_k = c_bottom[row_offset:row_offset + order_rows]
            target_k = down_concepts[row_offset:row_offset + order_rows]
            err_k = (target_k - actual_k)
            if sigma_k.nonlinear:
                err_k = err_k * (1.0 - actual_k * actual_k).clamp_min(0.05)

            # Inverse prediction error mapped through order-k back_lanes onto symbol/concept inputs
            back_k_in = sigma_k.back_rows_lanes(err_k, in_ids) if sigma_k.uses_lane_routes() else signed_lanes(
                sigma_k.back_rows(err_k[..., 0] - err_k[..., 1], in_ids)
            )
            order_remainders[f"order_{k + 1}_mse"] = float(err_k.square().mean())
            err_k_scaled = self._precision_scale(f"cs_order_{k + 1}", err_k).clamp(-1.0, 1.0)
            updates.extend(self._sigma_local_hebbian(
                sigma_k, in_vals, in_ids, err_k_scaled,
                lr_k, cfg.weight_decay, cfg.fan_in_normalize
            ))

            candidates(sigma_k, in_ids, in_vals, err_k_scaled, lr_k)

            # Update SparsePi4 (symbols) from symbol-level discrepancy if live entries exist
            if k == 0 and sigma_k.floating and int(pi._n) > 0:
                n_pi = int(pi._n)
                sym_in = pi.entry_input[:n_pi].clamp(0, c_bottom.shape[0] - 1).to(device)
                sym_row = pi.entry_row[:n_pi].clamp(0, max(0, sym_vals.shape[0] - 1)).to(device)
                log_in = membership_log(c_bottom.index_select(0, sym_in))
                sym_diff = self._precision_scale("cs_sym_pi", back_k_in.index_select(0, sym_row)).clamp(-2.0, 2.0)
                hebb_pi = (log_in * sym_diff).reshape(n_pi, -1).mean(dim=-1)
                upd_pi = torch.zeros_like(pi.value)
                upd_pi[:n_pi] = lr_k * hebb_pi - (lr_k * cfg.weight_decay) * pi.value[:n_pi]
                updates.append((pi.value, upd_pi))

            row_offset += order_rows

        # --- OrderFieldPi local update (when field_inputs supplied) ---
        if field_inputs is not None and hasattr(store, "field_pi"):
            for fp in store.field_pi:
                coords = fp.coordinates.to(device)
                live_fp = coords >= 0
                if bool(live_fp.any()):
                    f_in = field_inputs.index_select(
                        0, coords.clamp(0, field_inputs.shape[0] - 1).reshape(-1)
                    ).reshape(coords.shape[0], coords.shape[1], *field_inputs.shape[1:])
                    log_f = membership_log(f_in).mean(dim=tuple(range(2, f_in.ndim)))
                    upd_fp = torch.where(live_fp, -cfg.lr * cfg.weight_decay * fp.exponents + 1e-2 * cfg.lr * log_f, 0.0)
                    updates.append((fp.exponents, upd_fp))

        # --- OrderZero SparsePositivePi local update (when basic_memberships supplied) ---
        if self.basic_pi is not None and basic_memberships is not None:
            bpi = self.basic_pi
            n_b = min(int(bpi.n_rows), percept_lanes.shape[0])
            if n_b > 0:
                p_obs_pos = percept_lanes[:n_b, ..., 0].mean(dim=tuple(range(1, percept_lanes.ndim - 1)))
                p_hat_pos = p_hat_lanes[:n_b, ..., 0].mean(dim=tuple(range(1, p_hat_lanes.ndim - 1)))
                b_err = self._precision_scale("basic_pi", p_obs_pos - p_hat_pos).clamp(-1.0, 1.0)
                safe_idx = bpi._safe_idx()[:n_b].to(device)
                gathered_m = basic_memberships.to(device)[..., safe_idx]
                if gathered_m.ndim > 2:
                    reduce_dims = tuple(range(gathered_m.ndim - 2))
                    gathered_m = gathered_m.mean(dim=reduce_dims)
                log_m = torch.log(gathered_m.clamp_min(bpi.EPS))
                mask_b = bpi.mask[:n_b].to(device)
                upd_b = torch.zeros_like(bpi.raw_values)
                upd_b[:n_b] = torch.where(
                    mask_b,
                    lr_0 * (log_m * b_err[:n_b, None]) - (lr_0 * cfg.weight_decay) * bpi.raw_values[:n_b],
                    0.0,
                )
                updates.append((bpi.raw_values, upd_b))

        # In live lessons the observation is indexed by physical percept,
        # not by a contiguous prefix. Infer member logs by the minimum-norm
        # inverse of each observed product, restricted to its active edges.
        basic = getattr(cs, 'basic_percepts', None)
        for bank in (getattr(basic, 'pi', None), getattr(basic, 'value_pi', None)):
            if bank is None or not bank.n_rows:
                continue
            ids = percept_ids.clamp(0, bank.n_rows - 1)
            w = bank.weights().index_select(0, ids)
            denom = w.square().sum(-1, keepdim=True).clamp_min(1e-6)
            obs = percept_lanes[..., 0]
            discrepancy = (membership_log(obs) * r_0[..., 0] * (obs > 0)).flatten(1).mean(1)
            change = lr_0 * w / denom * (discrepancy * (ids == percept_ids))[:, None]
            step = torch.zeros_like(bank.raw_values).index_add_(0, ids, change.to(w))
            updates.append((bank.raw_values, step))

        # --- IntuitionLayer local update ---
        intuition = getattr(cs, "intuition", None)
        if intuition is not None and getattr(intuition, "_indices", None):
            sigma_map = intuition._indices.get("sigma", {})
            if sigma_map:
                idx_s = torch.tensor(list(sigma_map.values()), dtype=torch.long, device=device)
                disc_s = (c_settled.mean(dim=tuple(range(1, c_settled.ndim))) - c_bottom.mean(dim=tuple(range(1, c_bottom.ndim)))).abs()
                step_s = torch.zeros_like(intuition.sigma)
                step_s.index_add_(0, idx_s, (-cfg.lr * cfg.weight_decay) * intuition.sigma.index_select(0, idx_s) + 0.05 * cfg.lr * disc_s.mean())
                updates.append((intuition.sigma, step_s))

                pi_map = intuition._indices.get("pi", {})
                if pi_map:
                    idx_p = torch.tensor(list(pi_map.values()), device=device)
                    step_p = torch.zeros_like(intuition.pi)
                    step_p.index_add_(0, idx_p, -cfg.lr * disc_s.mean() *
                                      intuition.pi.index_select(0, idx_p))
                    updates.append((intuition.pi, step_p))

        # 5. Apply all sparse updates simultaneously, then enforce spectral/nonneg bounds
        for param, step_val in updates:
            if torch.isfinite(step_val).all():
                param.add_(step_val.clamp(-0.5, 0.5)).clamp_min_(0.)
        max_row_norm = self.enforce_spectral_cap_()

        return {
            "percept_recon_mse": recon_mse,
            "order_remainders": order_remainders,
            "max_row_norm": max_row_norm,
            "energy_ratio": energy_ratio_0,
        }


__all__ = [
    "SIGMA_PI_MODULE_CLASSES",
    "InverseSigmaPiConfig",
    "InverseSigmaPiStackTrainer",
    "InverseConceptualOrderTrainer",
    "audit_pi_sigma_coverage",
    "format_plausibility_report",
    "givens_local_step",
    "householder_local_step",
]


class _LocalBridge(torch.autograd.Function):
    """Only the boundary activation survives. The receipt is a non-parameter
    leaf so AOT can accumulate repeated calls without mutating Python state.
    When ``cut_upstream`` is enabled, the boundary severs the upstream
    autograd chain (returning ``None`` for ``dx``) while still recording the
    local inverse-remainder receipt for this stack's weights.
    """
    @staticmethod
    def forward(ctx, x, receipt, layer, cut_upstream=False):
        ctx.layer = layer
        ctx.receipt_dtype = receipt.dtype
        ctx.cut_upstream = bool(cut_upstream)
        y = layer._direct(x)
        ctx.save_for_backward(x, y)
        return y

    @staticmethod
    @torch.no_grad()
    def backward(ctx, error):
        x, y = ctx.saved_tensors
        layer = ctx.layer
        err_y = error.to(y.dtype)
        dx = None if ctx.cut_upstream else layer.reverse_change(x, y, err_y).to(x)
        r_dtype = ctx.receipt_dtype
        a = x.reshape(-1, 2 * layer.pi.nInput).to(r_dtype)
        b = err_y.reshape(a.shape[0], -1).to(r_dtype)
        live = b.ne(0).any(-1, keepdim=True)
        receipt = torch.cat((a * live, b, live.to(r_dtype)), -1).sum(0)
        return dx, receipt, None, None


class InverseSession:
    """Own local learning for one optimizer lifetime."""
    def __init__(self, model, lr, *, cut_upstream=False):
        from SigmaPi4 import SigmaPi4Layer, SigmaPi4Stack
        self.dense = []
        self.sparse = []
        self.candidate_shrink = getattr(model, "candidate_shrink", .01)
        self.recording = False
        self.receipts = []
        self.cut_upstream = bool(cut_upstream)
        for module in model.modules():
            if type(module).__name__ in SIGMA_PI_MODULE_CLASSES - {'LinearLayer'}:
                module._inverse_local = True
                for p in module.parameters(recurse=False):
                    p.requires_grad_(False)
                    p.grad = None
        depth = {id(stage): i for stack in model.modules() if isinstance(stack, SigmaPi4Stack) or type(stack).__name__ == "MotorNetwork"
                 for i, stage in enumerate(reversed(stack.stages))}
        entry_stages = {id(stack.stages[0]) for stack in model.modules()
                        if (isinstance(stack, SigmaPi4Stack) or type(stack).__name__ == "MotorNetwork") and stack.stages}
        non_entry_stages = {id(stage) for stack in model.modules()
                            if (isinstance(stack, SigmaPi4Stack) or type(stack).__name__ == "MotorNetwork")
                            for stage in stack.stages[1:]}
        for layer in model.modules():
            if isinstance(layer, SigmaPi4Layer):
                layer.requires_grad_(False)
                layer._cut_upstream = self.cut_upstream and (id(layer) in entry_stages or id(layer) not in non_entry_stages)
                cfg = InverseSigmaPiConfig(lr=lr * .5 ** depth.get(id(layer), 0),
                                           use_readout_gain=False, settle_steps=1)
                trainer = InverseSigmaPiStackTrainer(layer, cfg)
                size = 2 * layer.pi.nInput + (1 if layer.reduce_output else 2) * layer.sigma.nOutput + 1
                layer.register_buffer('_inverse_receipt', layer.pi.raw.new_zeros(size, requires_grad=True),
                                      persistent=False)
                self.dense.append(trainer)
        for cs in getattr(model, 'conceptualSpaces', ()):
            if getattr(cs, 'order_zero', None) is not None:
                self.sparse.append(InverseConceptualOrderTrainer(
                    cs, InverseSigmaPiConfig(lr=lr, settle_steps=1)))

    def clear(self):
        self.receipts.clear()
        for trainer in self.dense:
            trainer.stack._inverse_receipt.requires_grad_(True).grad = None

    @torch.no_grad()
    def commit(self):
        # Post-step work only. One validity vector per device replaces
        # two synchronized scalar checks per dense operation.
        groups = {}
        for trainer in self.dense:
            receipt = trainer.stack._inverse_receipt.grad
            if receipt is not None:
                groups.setdefault(receipt.device, []).append((trainer, receipt))
        for group in groups.values():
            valid = torch.stack([(r[-1] != 0) & r.isfinite().all() for _, r in group])
            for (trainer, receipt), ok in zip(group, valid.tolist(), strict=True):
                if not ok:
                    continue
                layer = trainer.stack
                width = 2 * layer.pi.nInput
                p_dtype = layer.pi.raw.dtype
                x = (receipt[:width] / receipt[-1]).to(p_dtype).reshape(1, 2, -1)
                trainer.step(x, None, output_error=(receipt[width:-1] / receipt[-1]).to(p_dtype), diagnostics=False)
        for trainer in self.sparse:
            trainer.apply_brick((order, receipt) for owner, order, receipt in self.receipts
                                if owner is trainer.cs)
            first = trainer.cs.order_zero
            if hasattr(first, '_graph_matrix'):
                from SparseGraph import adopt
                for sigma in (first, *trainer.store.orders):
                    if not hasattr(sigma, 'rf_live'):
                        continue
                    banks = [sigma._graph_matrix]
                    pi = trainer.store.field_pi[sigma.candidate_order]
                    if hasattr(pi, 'rf_live'):
                        banks.append(pi._graph_matrix)
                    adopt(banks, self.candidate_shrink)
        self.clear()


class _SparseBridge(torch.autograd.Function):
    """Read immutable sparse routes, retaining only their boundary addresses."""
    @staticmethod
    def forward(ctx, x, inputs, rows, module, options):
        ctx.module = module
        ctx.shape = x.shape
        ctx.symbol = options is None
        ctx.save_for_backward(inputs.clone(), rows.clone())
        if ctx.symbol:
            return module._sparse_forward(x, inputs, rows)
        return module._direct_lanes(x, inputs, rows, **options)

    @staticmethod
    @torch.no_grad()
    def backward(ctx, error):
        ids, rows = ctx.saved_tensors
        layer = ctx.module
        # Gather's adjoint sums duplicate requests before the inverse read.
        index = torch.where((rows >= 0) & (rows < layer.nOutput), rows, layer.nOutput)
        out = error.new_zeros(layer.nOutput + 1, *error.shape[1:])
        index = index.reshape(*index.shape, *([1] * (error.ndim - index.ndim)))
        out.scatter_add_(0, index.expand_as(error), error)
        dx = (layer.back_logs(out[:-1], ids) if ctx.symbol else
              layer.back_rows_lanes(out[:-1], ids))
        return dx.reshape(ctx.shape), None, None, None, None
