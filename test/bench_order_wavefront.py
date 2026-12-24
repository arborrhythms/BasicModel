"""Benchmark compiled MLX order-pipelined Ascent/Descent wavefronts on Apple Silicon.

Compares sequential K-order Sigma/Pi execution (B=48) against K-stage
wavefront-pipelined Ascent, Descent, and bidirectional tandem execution with
``mx.async_eval`` double-buffering across M in {8, 16, 24, 48} and fp32/bf16.
"""
from __future__ import annotations

import argparse
import json
from statistics import median
import time

import torch

from OrderWavefront import (
    build_stage_weights,
    compile_mlx_wavefront,
    geometric_order_caps,
)


def _median_us(fn, warmup: int = 5, trials: int = 7, iters: int = 20) -> float:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter() - t0) * 1e6 / iters)
    return median(samples)


def bench_arm(total_rows: int, num_orders: int, B: int, M: int, dtype_name: str, n_sweeps: int) -> dict:
    import mlx.core as mx

    caps = geometric_order_caps(total_rows, num_orders)
    # Realistic sensory input width matches Order 0 input projection width (256 -> Order 0 -> ... -> Order K-1).
    stage_widths = [256, *caps]
    up_w, dn_w = build_stage_weights(stage_widths, dtype=torch.float32)
    bundle = compile_mlx_wavefront(up_w, dn_w, slot_width=M, dtype_name=dtype_name)
    mx_dtype = bundle["dtype"]
    K = bundle["K"]

    # Stream n_sweeps * B total lanes as sequential B-lane batches and as M-lane wavefront slots.
    assert B % M == 0, f"B={B} must be divisible by M={M}"
    chunks_per_sweep = B // M
    total_chunks = n_sweeps * chunks_per_sweep

    up_in_full = [mx.random.normal((B, stage_widths[0])).astype(mx_dtype) for _ in range(n_sweeps)]
    dn_in_full = [mx.random.normal((B, stage_widths[-1])).astype(mx_dtype) for _ in range(n_sweeps)]
    m_full = mx.ones((B,), dtype=mx.float32)
    m_chunk = mx.ones((M,), dtype=mx.float32)
    m_zero = mx.zeros((M,), dtype=mx.float32)
    z_up = mx.zeros((M, stage_widths[0]), dtype=mx_dtype)
    z_dn = mx.zeros((M, stage_widths[-1]), dtype=mx_dtype)

    up_chunks = [up_in_full[c // chunks_per_sweep][(c % chunks_per_sweep) * M : ((c % chunks_per_sweep) + 1) * M]
                 for c in range(total_chunks)]
    dn_chunks = [dn_in_full[c // chunks_per_sweep][(c % chunks_per_sweep) * M : ((c % chunks_per_sweep) + 1) * M]
                 for c in range(total_chunks)]
    mx.eval(*up_in_full, *dn_in_full, m_full, m_chunk, m_zero, z_up, z_dn)
    mx.reset_peak_memory()

    # Reference outputs for parity check.
    ref_up = [bundle["sequential_up"](x, m_full)[0] for x in up_in_full]
    ref_dn = [bundle["sequential_down"](x, m_full)[0] for x in dn_in_full]
    mx.eval(*ref_up, *ref_dn)

    def run_seq_up():
        outs = [bundle["sequential_up"](x, m_full)[0] for x in up_in_full]
        mx.eval(*outs)
        return outs

    def run_seq_dn():
        outs = [bundle["sequential_down"](x, m_full)[0] for x in dn_in_full]
        mx.eval(*outs)
        return outs

    def run_wf_up(double_buffer: bool = True):
        slots, masks, mass = bundle["zero_up_state"]()
        emitted = []
        for t in range(total_chunks + K):
            x_in, m_in = (up_chunks[t], m_chunk) if t < total_chunks else (z_up, m_zero)
            out, om, slots, masks, mass = bundle["step_up"](x_in, m_in, slots, masks, mass)
            if double_buffer and (t % 2 == 1):
                mx.async_eval(slots, masks, mass, out)
            if t >= K:
                emitted.append(out)
        mx.eval(*emitted, mass)
        return emitted, mass

    def run_wf_dn(double_buffer: bool = True):
        slots, masks, mass = bundle["zero_dn_state"]()
        emitted = []
        for t in range(total_chunks + K):
            x_in, m_in = (dn_chunks[t], m_chunk) if t < total_chunks else (z_dn, m_zero)
            out, om, slots, masks, mass = bundle["step_down"](x_in, m_in, slots, masks, mass)
            if double_buffer and (t % 2 == 1):
                mx.async_eval(slots, masks, mass, out)
            if t >= K:
                emitted.append(out)
        mx.eval(*emitted, mass)
        return emitted, mass

    def run_seq_both():
        outs_u = [bundle["sequential_up"](x, m_full)[0] for x in up_in_full]
        outs_d = [bundle["sequential_down"](x, m_full)[0] for x in dn_in_full]
        mx.eval(*outs_u, *outs_d)

    def run_wf_tandem():
        us, um, umass = bundle["zero_up_state"]()
        ds, dm, dmass = bundle["zero_dn_state"]()
        eu, ed = [], []
        for t in range(total_chunks + K):
            xu, mu = (up_chunks[t], m_chunk) if t < total_chunks else (z_up, m_zero)
            xd, md = (dn_chunks[t], m_chunk) if t < total_chunks else (z_dn, m_zero)
            uo, uom, us, um, umass, do, dom, ds, dm, dmass = bundle["step_tandem"](
                xu, mu, us, um, umass, xd, md, ds, dm, dmass
            )
            if t % 2 == 1:
                mx.async_eval(us, um, umass, ds, dm, dmass, uo, do)
            if t >= K:
                eu.append(uo)
                ed.append(do)
        mx.eval(*eu, *ed, umass, dmass)
        return eu, ed, umass, dmass

    # Parity check against sequential B=48 reference.
    eu, umass = run_wf_up(double_buffer=True)
    ed, dmass = run_wf_dn(double_buffer=True)
    got_up = mx.concatenate(eu, axis=0).reshape(n_sweeps, B, -1)
    got_dn = mx.concatenate(ed, axis=0).reshape(n_sweeps, B, -1)
    max_err_up = float(mx.max(mx.abs(got_up - mx.stack(ref_up, axis=0))).item())
    max_err_dn = float(mx.max(mx.abs(got_dn - mx.stack(ref_dn, axis=0))).item())
    mass_ok = (
        all(float(v) == float(n_sweeps * B) for v in umass.tolist())
        and all(float(v) == float(n_sweeps * B) for v in dmass.tolist())
    )

    seq_up_us = _median_us(run_seq_up) / n_sweeps
    wf_up_us = _median_us(run_wf_up) / n_sweeps
    seq_dn_us = _median_us(run_seq_dn) / n_sweeps
    wf_dn_us = _median_us(run_wf_dn) / n_sweeps
    seq_both_us = _median_us(run_seq_both) / n_sweeps
    wf_tandem_us = _median_us(run_wf_tandem) / n_sweeps
    peak_mib = mx.get_peak_memory() / (2**20)

    return dict(
        dtype=dtype_name,
        caps=list(caps),
        B=B,
        M=M,
        n_sweeps=n_sweeps,
        seq_up_us=round(seq_up_us, 1),
        wf_up_us=round(wf_up_us, 1),
        up_speedup=round(seq_up_us / wf_up_us, 3),
        seq_dn_us=round(seq_dn_us, 1),
        wf_dn_us=round(wf_dn_us, 1),
        dn_speedup=round(seq_dn_us / wf_dn_us, 3),
        seq_both_us=round(seq_both_us, 1),
        wf_tandem_us=round(wf_tandem_us, 1),
        tandem_speedup=round(seq_both_us / wf_tandem_us, 3),
        max_err_up=max_err_up,
        max_err_dn=max_err_dn,
        mass_ok=mass_ok,
        mlx_peak_mib=round(peak_mib, 2),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-rows", type=int, default=4096)
    p.add_argument("--num-orders", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--sweeps", type=int, default=16)
    args = p.parse_args()

    print(f"GEOMETRY total_rows={args.total_rows} K={args.num_orders} caps={list(geometric_order_caps(args.total_rows, args.num_orders))} B={args.batch_size} sweeps={args.sweeps}", flush=True)
    for dt in ("float32", "bfloat16"):
        for M in (8, 16, 24, 48):
            row = bench_arm(args.total_rows, args.num_orders, args.batch_size, M, dt, args.sweeps)
            print("WAVEFRONT", json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
