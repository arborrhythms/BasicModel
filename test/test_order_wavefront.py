"""CPU parity tests for order-pipelined Ascent/Descent wavefront kernels."""
import torch

from OperationSeats import operator_slot_budget
from OrderWavefront import (
    AscentWavefront,
    DescentWavefront,
    WavefrontScheduler,
    build_stage_weights,
    geometric_order_caps,
    sequential_ascent,
    sequential_descent,
)


def test_geometric_order_caps_sums_and_tapers():
    caps = geometric_order_caps(4096, 6)
    assert len(caps) == 6
    assert sum(caps) == 4096
    assert all(caps[i] >= caps[i + 1] > 0 for i in range(len(caps) - 1))


def test_ascent_and_descent_wavefront_match_sequential_and_sample_mass():
    stage_widths = [96, 128, 64, 32, 16]
    up_w, dn_w = build_stage_weights(stage_widths, dtype=torch.float32)
    M = 4
    n_batches = 5

    asc_wf = AscentWavefront(up_w, slot_width=M)
    desc_wf = DescentWavefront(dn_w, slot_width=M)

    asc_inputs = []
    expected_asc = []
    expected_asc_mass = torch.zeros(up_w.num_orders)
    for b in range(n_batches):
        x = torch.randn(M, stage_widths[0])
        m = (torch.rand(M) > 0.25).float()
        if b == 0:
            m[0] = 1.0
        asc_inputs.append((x, m))
        y, mass = sequential_ascent(x, up_w, m)
        expected_asc.append((y, m))
        expected_asc_mass += mass

    got_asc = asc_wf.run_batches(asc_inputs)
    assert len(got_asc) == n_batches
    for (gy, gm), (ey, em) in zip(got_asc, expected_asc, strict=True):
        assert torch.equal(gm, em)
        assert torch.allclose(gy, ey, atol=1e-5, rtol=1e-5)
    assert torch.equal(asc_wf.sample_mass, expected_asc_mass)

    desc_inputs = []
    expected_desc = []
    expected_desc_mass = torch.zeros(dn_w.num_orders)
    for b in range(n_batches):
        x = torch.randn(M, stage_widths[-1])
        m = (torch.rand(M) > 0.25).float()
        desc_inputs.append((x, m))
        y, mass = sequential_descent(x, dn_w, m)
        expected_desc.append((y, m))
        expected_desc_mass += mass

    got_desc = desc_wf.run_batches(desc_inputs)
    assert len(got_desc) == n_batches
    for (gy, gm), (ey, em) in zip(got_desc, expected_desc, strict=True):
        assert torch.equal(gm, em)
        assert torch.allclose(gy, ey, atol=1e-5, rtol=1e-5)
    assert torch.equal(desc_wf.sample_mass, expected_desc_mass)


def test_wavefront_scheduler_mixed_one_and_two_slot_thought_parity():
    stage_widths = [64, 64, 32, 16]
    up_w, dn_w = build_stage_weights(stage_widths, dtype=torch.float32)
    B = 13
    M = 4
    sensory = torch.randn(B, stage_widths[0])
    # Mix 1-slot and 2-slot operators from OperationSeats.operator_slot_budget.
    palette = ("look", "bind", "enqueue", "remember", "apply", "imagine", "extend", "done")
    op_names = [palette[i % len(palette)] for i in range(B)]
    assert any(operator_slot_budget(n) == 1 for n in op_names)
    assert any(operator_slot_budget(n) == 2 for n in op_names)

    # Pure per-lane thought transformation (independent of arrival order).
    gain = torch.randn(stage_widths[-1]) * 0.5 + 1.0

    def thought_fn(lane_id: int, op_name: str, summit_vec: torch.Tensor) -> torch.Tensor:
        scale = 0.75 if operator_slot_budget(op_name) == 2 else 1.25
        return summit_vec * gain * scale

    scheduler = WavefrontScheduler(AscentWavefront(up_w, M), DescentWavefront(dn_w, M))
    got, stats = scheduler.run_round(sensory, op_names, thought_fn)

    # Sequential reference per lane.
    asc_ref, asc_mass = sequential_ascent(sensory, up_w)
    thought_ref = torch.stack([thought_fn(i, op_names[i], asc_ref[i]) for i in range(B)])
    desc_ref, desc_mass = sequential_descent(thought_ref, dn_w)

    assert torch.allclose(got, desc_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(scheduler.ascent.sample_mass, asc_mass)
    assert torch.equal(scheduler.descent.sample_mass, desc_mass)
    assert stats["ascent_admissions"] == (B + M - 1) // M
    assert stats["descent_admissions"] >= (B + M - 1) // M
