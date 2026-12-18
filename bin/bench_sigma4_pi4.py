#!/usr/bin/env python3
"""Benchmark old solve-bearing Sigma/Pi vs new solve-free Sigma4/Pi4 on MPS.

Measures eager and Inductor (MPS) forward+reverse+backward step latency,
speedup over solve-bearing baselines, reverse accuracy vs naive reference,
peak MPS memory, and compile time across:
  - SigmaLayer / SigmaLayer3 vs Sigma4 (Householder / Givens / nonneg CGLS)
  - PiLayer2 / PiLayer3 vs Pi4 (factor-only CGLS)
  - SelectedSigma (unit_solve) vs SparseSigma4 (CGLS)
  - SparsePiLDU (unit_solve) vs SparsePi4 (CGLS)
  - MeaningAction (naive=True solve_ex) vs MeaningAction (Householder PCG)
  - SigmaPiStack vs SigmaPi4Stack

Run on ArborStudio.local (MPS):
  BASICMODEL_DEVICE=mps .venv/bin/python bin/bench_sigma4_pi4.py \
      --device mps --output output/item1-2/sigma4_pi4_bench.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def configure_mps_inductor() -> None:
    os.environ.setdefault("BASICMODEL_MPS_IOBUF", "16")
    os.environ.setdefault("BASICMODEL_MPS_FUSE", "64")
    os.environ.setdefault("BASICMODEL_MPS_REALIZE", "8")
    import util
    import torch._inductor.config as inductor_config
    util.configure_metal_fusion(inductor_config, lambda *_a: None)


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _mem_mb(device: torch.device) -> tuple[float, float]:
    if device.type == "mps":
        return (
            torch.mps.current_allocated_memory() / (1024 ** 2),
            torch.mps.driver_allocated_memory() / (1024 ** 2),
        )
    return 0.0, 0.0


def _clear(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


def _bench_fn(step_fn, device: torch.device, *, warmup: int = 3, iters: int = 12,
              compile_inductor: bool = False) -> dict:
    _clear(device)
    compile_s = 0.0
    fn = step_fn
    if compile_inductor:
        torch.compiler.reset()
        fn = torch.compile(step_fn, backend="inductor", fullgraph=False)
        t0 = time.perf_counter()
        out = fn()
        if out.requires_grad:
            out.backward()
        _sync(device)
        compile_s = time.perf_counter() - t0

    for _ in range(warmup):
        out = fn()
        if out.requires_grad:
            out.backward()
        _sync(device)

    alloc_before, _ = _mem_mb(device)
    times_ms = []
    for _ in range(iters):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        if out.requires_grad:
            out.backward()
        _sync(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    alloc_after, drv_after = _mem_mb(device)

    if compile_inductor:
        torch.compiler.reset()

    return {
        "median_ms": round(statistics.median(times_ms), 3),
        "p10_ms": round(min(times_ms), 3),
        "compile_s": round(compile_s, 3),
        "alloc_mb": round(max(alloc_before, alloc_after), 2),
        "driver_mb": round(drv_after, 2),
    }


def _zero_grads(*params):
    for p in params:
        if p.grad is not None:
            p.grad = None


def bench_dense_sigma(device: torch.device, compile_mode: bool) -> list[dict]:
    from Layers import SigmaLayer
    from SigmaPi4 import Sigma4
    from Legacy import SigmaLayer3

    rows = []
    configs = [
        (64, 64, 16, "square-64"),
        (144, 144, 16, "square-144"),
        (400, 600, 16, "wide-400x600"),
        (1024, 2048, 8, "wide-1024x2048"),
    ]
    for n_in, n_out, batch, label in configs:
        torch.manual_seed(0)
        x_signed = (torch.rand(batch, n_in, device=device) * 0.6 + 0.1).requires_grad_(True)
        x_lanes = (torch.rand(batch, n_in, 2, device=device) * 0.6 + 0.1).requires_grad_(True)

        # 1. SigmaLayer (solve_triangular)
        sig1 = SigmaLayer(n_in, n_out, nonlinear=True, naive=False).to(device)
        sig1.set_sigma(0)
        def run_sig1():
            _zero_grads(x_signed, *sig1.parameters())
            y = sig1(x_signed)
            rx = sig1.reverse(y)
            return rx.sum() + y.sum()

        # 2. SigmaLayer3 (torch.linalg.pinv)
        sig3 = SigmaLayer3(n_in, n_out).to(device)
        def run_sig3():
            _zero_grads(x_signed, *sig3.parameters())
            y = sig3(x_signed)
            rx = sig3.reverse(y)
            return rx.sum() + y.sum()

        # 3. Sigma4 (Householder / Givens auto)
        sig4 = Sigma4(n_in, n_out, nonlinear=True, mode="auto", naive=False).to(device)
        sig4_ref = Sigma4(n_in, n_out, nonlinear=True, mode="auto", naive=True).to(device)
        sig4_ref.load_state_dict(sig4.state_dict())
        with torch.no_grad():
            y4 = sig4(x_lanes)
            r4 = sig4.reverse(y4)
            r4_ref = sig4_ref.reverse(y4)
            rel_err = float((r4 - r4_ref).norm() / r4_ref.norm().clamp_min(1e-8))
        def run_sig4():
            _zero_grads(x_lanes, *sig4.parameters())
            y = sig4(x_lanes)
            rx = sig4.reverse(y)
            return rx.sum() + y.sum()

        candidates = [
            ("SigmaLayer (solve_triangular)", run_sig1, float("nan")),
            ("SigmaLayer3 (linalg.pinv)", run_sig3, float("nan")),
            ("Sigma4 (solve-free SVD)", run_sig4, rel_err),
        ]
        if n_in <= 400:
            sig4_nn = Sigma4(n_in, n_out, nonlinear=True, nonneg=True, cgls_steps=12, naive=False).to(device)
            sig4_nn_ref = Sigma4(n_in, n_out, nonlinear=True, nonneg=True, naive=True).to(device)
            sig4_nn_ref.load_state_dict(sig4_nn.state_dict())
            with torch.no_grad():
                ynn = sig4_nn(x_lanes)
                rnn = sig4_nn.reverse(ynn)
                rnn_ref = sig4_nn_ref.reverse(ynn)
                nn_err = float((rnn - rnn_ref).norm() / rnn_ref.norm().clamp_min(1e-8))
            def run_sig4_nn():
                _zero_grads(x_lanes, *sig4_nn.parameters())
                y = sig4_nn(x_lanes)
                rx = sig4_nn.reverse(y)
                return rx.sum() + y.sum()
            candidates.append(("Sigma4 (nonneg CGLS-12)", run_sig4_nn, nn_err))

        for name, fn, err in candidates:
            try:
                stats = _bench_fn(fn, device, compile_inductor=compile_mode)
                rows.append({
                    "group": "dense_sigma",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "rev_rel_err": None if err != err else round(err, 7),
                    **stats,
                })
            except Exception as exc:
                rows.append({
                    "group": "dense_sigma",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "error": repr(exc)[:180],
                })
    return rows


def bench_dense_pi(device: torch.device, compile_mode: bool) -> list[dict]:
    from SigmaPi4 import Pi4
    from Legacy import PiLayer3

    rows = []
    for n, batch, label in ((64, 16, "sq-64"), (256, 16, "sq-256"), (512, 8, "sq-512")):
        torch.manual_seed(1)
        m = (torch.rand(batch, 2, n, device=device) * 0.7 + 0.2).requires_grad_(True)
        pi3 = PiLayer3(n, n, free=False, naive=False).to(device)
        pi4 = Pi4(n, n, lane_dim=-2, free=False, contractive=True, cgls_steps=12, naive=False).to(device)
        pi4_ref = Pi4(n, n, lane_dim=-2, free=False, contractive=True, naive=True).to(device)
        pi4_ref.load_state_dict(pi4.state_dict())
        with torch.no_grad():
            z = pi4(m)
            r4 = pi4.reverse(z)
            r_ref = pi4_ref.reverse(z)
            rel_err = float((r4 - r_ref).norm() / r_ref.norm().clamp_min(1e-8))

        def run_pi3():
            _zero_grads(m, *pi3.parameters())
            z_ = pi3(m)
            return pi3.reverse(z_).sum() + z_.sum()

        def run_pi4():
            _zero_grads(m, *pi4.parameters())
            z_ = pi4(m)
            return pi4.reverse(z_).sum() + z_.sum()

        for name, fn, err in (
            ("PiLayer3 (solve_triangular)", run_pi3, None),
            ("Pi4 (CGLS-12 solve-free)", run_pi4, round(rel_err, 7)),
        ):
            try:
                stats = _bench_fn(fn, device, compile_inductor=compile_mode)
                rows.append({
                    "group": "dense_pi",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "rev_rel_err": err,
                    **stats,
                })
            except Exception as exc:
                rows.append({
                    "group": "dense_pi",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "error": repr(exc)[:180],
                })
    return rows


def bench_sparse_ldu(device: torch.device, compile_mode: bool) -> list[dict]:
    from Layers import SelectedSigma, SparsePiLDU
    from SigmaPi4 import SparsePi4, SparseSigma4

    rows = []
    # Build K=8 sparse chain DAGs of depth ~6 where unit_solve pays deep sweeps.
    for n, K, label in ((256, 8, "sparse-256-K8"), (1024, 8, "sparse-1024-K8")):
        torch.manual_seed(2)
        pi3 = SparsePiLDU(n, n, n * K).to(device)
        pi4 = SparsePi4(n, n, n * K, cgls_steps=12, naive=False).to(device)
        for r in range(n):
            pi3.add(r, r, 1.0)
            pi4.add(r, r, 1.0)
        for r in range(1, n):
            for step in (1, 3, 7):
                c = r - step
                if c >= 0:
                    w = 0.2
                    pi3.add(r, c, w)
                    pi4.add(r, c, w)
        pi3.load_state_dict(pi4.state_dict())

        m = (torch.rand(n, 4, 2, device=device) * 0.6 + 0.2).requires_grad_(True)
        inputs = torch.arange(n, device=device)
        out_rows = torch.arange(n, device=device)
        with torch.no_grad():
            z = pi4(m, inputs, out_rows)
            b4 = pi4.reverse(z, inputs)
            b3 = pi3.reverse(z, inputs)
            pi_err = float((b4 - b3).norm() / b3.norm().clamp_min(1e-8))

        def run_pi3():
            _zero_grads(m, *pi3.parameters())
            z_ = pi3(m, inputs, out_rows)
            return pi3.reverse(z_, inputs).sum()

        def run_pi4():
            _zero_grads(m, *pi4.parameters())
            z_ = pi4(m, inputs, out_rows)
            return pi4.reverse(z_, inputs).sum()

        candidates = []
        if not compile_mode:
            candidates.append(("SparsePiLDU (unit_solve)", run_pi3, None))
        candidates.append(("SparsePi4 (CGLS-12)", run_pi4, round(pi_err, 7)))
        for name, fn, err in candidates:
            try:
                stats = _bench_fn(fn, device, compile_inductor=compile_mode)
                rows.append({
                    "group": "sparse_pi",
                    "shape": f"{label}-chain{pi3.longest_chain}",
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "rev_rel_err": err,
                    **stats,
                })
            except Exception as exc:
                rows.append({
                    "group": "sparse_pi",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "error": repr(exc)[:180],
                })

        # SparseSigma4 vs SelectedSigma (chain depth across both L and U triangles)
        sig3 = SelectedSigma(n, n, K, symbols=n).to(device)
        sig4 = SparseSigma4(n, n, K, symbols=n, cgls_steps=12, naive=False).to(device)
        owners = torch.arange(n, device=device)
        sig3.owners = lambda: owners
        sig4.owners = lambda: owners
        table = torch.full((n, K), -1, dtype=torch.long, device=device)
        table[:, 0] = torch.arange(n, device=device)
        for off in range(1, K):
            src = (torch.arange(n, device=device) - off * 3).clamp_min(0)
            table[:, off] = torch.where(torch.arange(n, device=device) >= off * 3, src, -1)
        sig3.select(list(range(n)), table)
        sig4.select(list(range(n)), table)
        with torch.no_grad():
            sig4.value.copy_(sig3.value)
            a = torch.randn(n, 8, device=device) * 0.2
            s4_b = sig4.back(a)
            s3_b = sig3.back(a)
            sig_err = float((s4_b - s3_b).norm() / s3_b.norm().clamp_min(1e-8))
        a_g = torch.randn(n, 8, device=device, requires_grad=True)

        def run_sig3():
            _zero_grads(a_g, sig3.value)
            return sig3.back(a_g).sum()

        def run_sig4():
            _zero_grads(a_g, sig4.value)
            return sig4.back(a_g).sum()

        for name, fn, err in (
            (f"SelectedSigma (unit_solve depth={sig3.depth_upper}+{sig3.depth_lower})", run_sig3, None),
            ("SparseSigma4 (CGLS-12)", run_sig4, round(sig_err, 7)),
        ):
            try:
                stats = _bench_fn(fn, device, compile_inductor=compile_mode)
                rows.append({
                    "group": "sparse_sigma",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "rev_rel_err": err,
                    **stats,
                })
            except Exception as exc:
                rows.append({
                    "group": "sparse_sigma",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "error": repr(exc)[:180],
                })
    return rows


def bench_meaning_action(device: torch.device, compile_mode: bool) -> list[dict]:
    from MeaningKernels import MeaningAction

    rows = []
    for size, batch, label in ((64, 16, "action-64"), (256, 8, "action-256")):
        torch.manual_seed(3)
        act_naive = MeaningAction(2 * size, capacity=8, reflections=4).to(device)
        act_naive.naive = True
        act_pcg = MeaningAction(2 * size, capacity=8, reflections=4).to(device)
        act_pcg.load_state_dict(act_naive.state_dict())
        act_pcg.naive = False
        with torch.no_grad():
            act_naive.readout.normal_(0.0, 0.5)
            act_naive.groups.vectors.normal_(0.0, 1.0)
            act_pcg.load_state_dict(act_naive.state_dict())

        val = (torch.rand(batch, 2 * size, device=device) * 0.4 + 0.3).requires_grad_(True)
        # Mask out 20% of coordinates cleanly
        with torch.no_grad():
            mask = torch.rand_like(val) > 0.2
            val.data.mul_(mask)
        verb = torch.randn(batch, 2 * size, device=device)
        group = torch.arange(batch, device=device) % 8
        with torch.no_grad():
            r_ref = act_naive(val, verb, group=group, inverse=True)
            r_pcg = act_pcg(val, verb, group=group, inverse=True)
            rel_err = float((r_pcg - r_ref).norm() / r_ref.norm().clamp_min(1e-8))

        def run_naive():
            _zero_grads(val, *act_naive.parameters())
            return act_naive(val, verb, group=group, inverse=True).sum()

        def run_pcg():
            _zero_grads(val, *act_pcg.parameters())
            return act_pcg(val, verb, group=group, inverse=True).sum()

        candidates = [
            ("MeaningAction (Householder PCG-10)", run_pcg, round(rel_err, 7)),
        ]
        if not compile_mode:
            candidates.insert(0, ("MeaningAction (naive solve_ex)", run_naive, None))
        for name, fn, err in candidates:
            try:
                stats = _bench_fn(fn, device, compile_inductor=compile_mode)
                rows.append({
                    "group": "meaning_action",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "rev_rel_err": err,
                    **stats,
                })
            except Exception as exc:
                rows.append({
                    "group": "meaning_action",
                    "shape": label,
                    "backend": "inductor" if compile_mode else "eager",
                    "variant": name,
                    "error": repr(exc)[:180],
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=os.environ.get("BASICMODEL_DEVICE", "mps"))
    parser.add_argument("--output", type=Path, default=Path("output/item1-2/sigma4_pi4_bench.json"))
    parser.add_argument("--skip-inductor", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "mps":
        configure_mps_inductor()

    all_rows = []
    modes = [False] if args.skip_inductor else [False, True]
    for compile_mode in modes:
        tag = "inductor" if compile_mode else "eager"
        print(f"=== Running {tag} benchmarks on {device} ===", flush=True)
        for runner in (bench_dense_sigma, bench_dense_pi, bench_sparse_ldu, bench_meaning_action):
            part = runner(device, compile_mode)
            for row in part:
                print(json.dumps(row), flush=True)
            all_rows.extend(part)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"device": str(device), "rows": all_rows}, indent=2) + "\n")
    print(f"Saved {len(all_rows)} benchmark rows to {args.output}")


if __name__ == "__main__":
    main()
