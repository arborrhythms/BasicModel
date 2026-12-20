"""Benchmark and ablation harness for zero-autograd inverse-remainder Pi/Sigma learning.

Run:
    BASICMODEL_DEVICE=cpu PYTHONPATH=bin .venv/bin/python bin/bench_inverse_sigma_pi.py
"""
from __future__ import annotations

import copy
import math
import os
import sys
import time

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_BIN = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_BIN)
_TEST = os.path.join(_ROOT, "test")
for p in (_BIN, _TEST):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
import Salience
from InverseLearning import (
    InverseConceptualOrderTrainer,
    InverseSigmaPiConfig,
    InverseSigmaPiStackTrainer,
    audit_pi_sigma_coverage,
    format_plausibility_report,
)
from Layers import bound_weights, signed_lanes
from SigmaPi4 import SigmaPi4Stack


def _to_lanes(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((
        x.clamp_min(0.05),
        (-x).clamp_min(0.05),
    ), dim=-2)


def _eval_dense_arm(task: str, arm: str, trial: int, steps: int) -> dict[str, float]:
    torch.manual_seed(100 + trial)
    if task == "xor":
        x_raw = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
        x_lanes = _to_lanes(x_raw)
        y_target = torch.tensor([[-1.0], [1.0], [1.0], [-1.0]])
        hidden = 16
    elif task == "smooth":
        g = torch.Generator().manual_seed(777)
        x_raw = torch.rand(32, 2, generator=g) * 1.6 - 0.8
        x_lanes = _to_lanes(x_raw)
        # Range intentionally exceeds [-1, 1] slightly to exercise readout gain.
        y_target = (1.3 * torch.sin(2.0 * x_raw[:, 0]) * torch.cos(1.5 * x_raw[:, 1])
                    + 0.6 * x_raw[:, 0].square()).unsqueeze(-1)
        hidden = 24
    else:
        raise ValueError(task)

    s_max = 1.0 if arm == "stabilized_inv" else None
    stack = SigmaPi4Stack(2, 1, hidden=hidden, pairs=2, seed=trial, mode="householder", s_max=s_max)
    start_t = time.perf_counter()

    if arm == "backprop":
        gain = torch.nn.Parameter(torch.ones(())) if task == "smooth" else None
        params = list(stack.parameters()) + ([gain] if gain is not None else [])
        opt = torch.optim.Adam(params, lr=0.05)
        start_loss = float(((stack(x_lanes) * (gain if gain is not None else 1.0)) - y_target).square().mean())
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            pred = stack(x_lanes)
            if gain is not None:
                pred = pred * gain
            loss = (pred - y_target).square().mean()
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = stack(x_lanes) * (gain if gain is not None else 1.0)
            end_loss = float((pred - y_target).square().mean())
            acc = float(((pred > 0) == (y_target > 0)).float().mean())
            max_sigma = max(float(s.sigma.operator().sigma.abs().max()) for s in stack.stages)
            energy_ratio = float("nan")
    else:
        if arm == "naive_inv":
            cfg = InverseSigmaPiConfig(
                lr=0.15,
                layer_lr_ratio=1.0,
                settle_steps=0,
                settle_rate=1.0,
                svd_s_max=None,
                ridge_damp=1e-4,
                weight_decay=0.0,
                precision_normalize=False,
                orthogonal_remainder=False,
                use_readout_gain=(task == "smooth"),
                readout_gain_lr=0.05,
                fan_in_normalize=False,
            )
        elif arm == "stabilized_inv":
            cfg = InverseSigmaPiConfig(
                lr=0.25 if task == "xor" else 0.12,
                layer_lr_ratio=0.5,
                settle_steps=2,
                settle_rate=0.4,
                svd_s_max=1.0,
                ridge_damp=1e-2,
                weight_decay=1e-4,
                precision_normalize=True,
                orthogonal_remainder=True,
                use_readout_gain=True,
                readout_gain_lr=0.1,
                fan_in_normalize=True,
            )
        else:
            raise ValueError(arm)

        trainer = InverseSigmaPiStackTrainer(stack, cfg)
        start_loss = float((trainer.forward(x_lanes) - y_target).square().mean())
        last_stats = None
        for _ in range(steps):
            last_stats = trainer.step(x_lanes, y_target)
        pred = trainer.forward(x_lanes)
        end_loss = float((pred - y_target).square().mean())
        acc = float(((pred > 0) == (y_target > 0)).float().mean())
        max_sigma = float(last_stats["max_sigma"])
        energy_ratio = float(last_stats["energy_ratio"])

    dt = time.perf_counter() - start_t
    return {
        "start_loss": start_loss,
        "end_loss": end_loss,
        "acc": acc,
        "max_sigma": max_sigma,
        "energy_ratio": energy_ratio,
        "sec": dt,
    }


def run_experiment_a():
    print("\n=== EXPERIMENT A: Dense SigmaPi4Stack (2 stages, 3 trials/arm) ===")
    for task, steps in (("xor", 300), ("smooth", 400)):
        print(f"\nTask={task}, steps={steps}")
        print(f"{'Arm':18s} | {'Mean End MSE':12s} | {'Min/Max MSE':21s} | {'Acc':6s} | {'MaxSig':6s} | {'E+R Ratio':9s} | {'Sec':6s}")
        print("-" * 92)
        for arm in ("backprop", "naive_inv", "stabilized_inv"):
            runs = [_eval_dense_arm(task, arm, t, steps) for t in range(3)]
            mses = [r["end_loss"] for r in runs]
            accs = [r["acc"] for r in runs]
            sigs = [r["max_sigma"] for r in runs]
            ers = [r["energy_ratio"] for r in runs]
            secs = [r["sec"] for r in runs]
            er_s = f"{sum(ers)/len(ers):9.4f}" if not math.isnan(ers[0]) else "      n/a"
            print(f"{arm:18s} | {sum(mses)/len(mses):12.5f} | {min(mses):9.5f} / {max(mses):9.5f} | "
                  f"{sum(accs)/len(accs):6.2f} | {max(sigs):6.3f} | {er_s} | {sum(secs)/len(secs):6.3f}")


def _build_two_order_probe():
    from symbol_fixtures import readable, weigh, wire_percepts
    from test_cs_sparse_weights import _cs, _mint_row
    cs = _cs(nS=64, order=2)
    x, y = _mint_row(cs, 0, 9001), _mint_row(cs, 0, 9002)
    A = _mint_row(cs, 1, 9101)
    readable(cs, x, y)
    cs.install_order_zero()
    # Both Order-0 concepts share percepts 0 and 1 (coupled 2-order problem, non-identity back_rows).
    wire_percepts(cs, x, 0, 1)
    wire_percepts(cs, y, 0, 1)
    store = cs._concept_allocator.layer(0)
    with torch.no_grad():
        r0 = cs.order_zero.four_routes.view(cs.order_zero.nOutput, cs.order_zero.K, 2, 2)
        r0.zero_()
        r0[x, 0] = torch.tensor([[0.55, 0.0], [0.0, 0.55]])
        r0[x, 1] = torch.tensor([[0.15, 0.0], [0.0, 0.15]])
        r0[y, 0] = torch.tensor([[0.15, 0.0], [0.0, 0.15]])
        r0[y, 1] = torch.tensor([[0.55, 0.0], [0.0, 0.55]])
    for part in (x, y):
        weigh(cs, cs.add_concept_edge(A, part), 0.45)

    p_batches = torch.tensor([
        [[0.30, 0.00], [0.60, 0.00]],
        [[0.75, 0.05], [0.25, 0.10]],
        [[0.15, 0.60], [0.80, 0.00]],
        [[0.50, 0.20], [0.40, 0.30]],
    ])  # [B=4, P=2, 2]
    p_lanes = p_batches.transpose(0, 1).unsqueeze(2).contiguous()
    return cs, store, (x, y, A), p_lanes


def _eval_experiment_b_arm(arm: str, steps: int = 1024) -> dict[str, float]:
    cs, store, _, p_lanes = _build_two_order_probe()
    V = int(cs.nVectors)
    rows = cs._field_inventory_rows()
    t0 = time.perf_counter()

    if arm == "oa_autograd":
        params = [p for p in cs.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=0.05)
        mses = []
        max_norm = 0.0
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            o0 = cs.order_zero.read_lanes(p_lanes, [0, 1], torch.arange(cs.order_zero.nOutput))
            field = cs.cs_forward_content(o0[:cs._order_caps()[0]])
            c_all = torch.zeros(V + 1, *field.shape[1:]).index_add(
                0, torch.where(rows >= 0, rows, V), field
            )[:V]
            o0_sum = Salience.descend_orders(cs, c_all, charted=True)[:cs.order_zero.nOutput]
            p_hat = cs.order_zero.back_rows_lanes(o0_sum, [0, 1])
            loss = (p_hat - p_lanes).square().mean()
            mses.append(float(loss))
            loss.backward()
            opt.step()
            with torch.no_grad():
                for s in (cs.order_zero, *store.orders):
                    if s.four_routes is not None:
                        s.four_routes.clamp_min_(0.0)
                        rn = s.four_routes.view(s.nOutput, s.K, 2, 2).square().sum(dim=(1, 2, 3)).sqrt()
                        max_norm = max(max_norm, float(rn.max()))
    else:
        cfg_map = {
            "naive_single_pass": InverseSigmaPiConfig(
                lr=0.10, layer_lr_ratio=1.0, settle_steps=0, settle_rate=1.0,
                svd_s_max=None, weight_decay=0.0, precision_normalize=False,
                orthogonal_remainder=False, fan_in_normalize=False,
            ),
            "ctrl_asym_lr_only": InverseSigmaPiConfig(
                lr=0.10, layer_lr_ratio=0.35, settle_steps=0, settle_rate=1.0,
                svd_s_max=None, weight_decay=0.0, precision_normalize=False,
                orthogonal_remainder=False, fan_in_normalize=True,
            ),
            "ctrl_plus_settle": InverseSigmaPiConfig(
                lr=0.10, layer_lr_ratio=0.35, settle_steps=3, settle_rate=0.4,
                svd_s_max=None, weight_decay=0.0, precision_normalize=False,
                orthogonal_remainder=False, fan_in_normalize=True,
            ),
            "ctrl_plus_svd_cap": InverseSigmaPiConfig(
                lr=0.10, layer_lr_ratio=0.35, settle_steps=3, settle_rate=0.4,
                svd_s_max=1.0, weight_decay=1e-4, precision_normalize=False,
                orthogonal_remainder=False, fan_in_normalize=True,
            ),
            "stabilized_full": InverseSigmaPiConfig(
                lr=0.05, layer_lr_ratio=0.35, settle_steps=3, settle_rate=0.4,
                svd_s_max=1.0, weight_decay=1e-4, precision_normalize=True,
                orthogonal_remainder=True, fan_in_normalize=True,
            ),
        }
        trainer = InverseConceptualOrderTrainer(cs, cfg_map[arm])
        mses = []
        max_norm = 0.0
        for _ in range(steps):
            res = trainer.step(p_lanes, [0, 1])
            mse = float(res["percept_recon_mse"])
            mses.append(mse)
            max_norm = max(max_norm, float(res["max_row_norm"]))
            if not math.isfinite(mse) or mse > 1e4:
                break

    dt = time.perf_counter() - t0
    diverged = int(any((not math.isfinite(m)) or (m > max(1.0, mses[0] * 1.5)) for m in mses))
    return {
        "steps_run": len(mses),
        "start_mse": mses[0],
        "min_mse": min(mses),
        "end_mse": mses[-1],
        "diverged": diverged,
        "max_row_norm": max_norm,
        "sec": dt,
    }


def run_experiment_b():
    print("\n=== EXPERIMENT B: 2-Order ConceptualSpace 1,024-step Probe ===")
    arms = (
        "oa_autograd",
        "naive_single_pass",
        "ctrl_asym_lr_only",
        "ctrl_plus_settle",
        "ctrl_plus_svd_cap",
        "stabilized_full",
    )
    print(f"{'Arm':20s} | {'Steps':5s} | {'Start MSE':10s} | {'Min MSE':10s} | {'End MSE':10s} | {'Div':3s} | {'MaxNorm':7s} | {'Sec':6s}")
    print("-" * 92)
    for arm in arms:
        r = _eval_experiment_b_arm(arm, steps=1024)
        print(f"{arm:20s} | {r['steps_run']:5d} | {r['start_mse']:10.5f} | {r['min_mse']:10.5f} | "
              f"{r['end_mse']:10.5f} | {r['diverged']:3d} | {r['max_row_norm']:7.3f} | {r['sec']:6.2f}")


def run_experiment_c():
    print("\n=== EXPERIMENT C: BasicModel_dev4096.xml Biological Plausibility Audit ===")
    from Models import BasicModel
    cfg_path = os.path.join(_ROOT, "data", "BasicModel_dev4096.xml")
    model, _ = BasicModel.from_config(cfg_path, target_device="cpu")
    audit = audit_pi_sigma_coverage(model)
    print(format_plausibility_report(audit))


if __name__ == "__main__":
    run_experiment_a()
    run_experiment_b()
    run_experiment_c()
