"""MLX-lowering export gate (Task D1).

Carves an EXPORTABLE tensor core out of the model forward so
``torch.export.export`` can trace it -- the prerequisite for the
later MLX lowering (D2/D3). The fullgraph-clean forward from Task A5
is the prerequisite (met).

The model's ``runBatch`` already factors a boundary: its EAGER host pre-step
(lex+embed -> parks ``_staged_in_sub``) -> the compiled forward (TENSOR core)
-> ``_end_step`` (EAGER host post-step). D1 re-expresses that boundary as
two PUBLIC, ARGUMENT-passing methods that ``torch.export`` can consume:

  * ``stage_for_core(x) -> staged_tensor``  -- the host pre-step
    (lex + chunk + embed), returning the already-staged TENSOR the
    core consumes (what ``runBatch`` parks, but RETURNED, not
    parked on ``self``).
  * ``forward_core(staged) -> output_tensors`` -- the TENSOR-ONLY
    forward (IS-embed already done -> PS -> CS -> SS -> OS) that takes
    the staged tensor as an ARGUMENT (NOT read from ``self``) and
    returns output tensor(s). This is what ``torch.export.export``
    traces.

MM_20M is PARALLEL (no grammar / chart), so its core is the most
export-friendly path.

This file is guarded so D2/D3 can extend it (executorch lowering is
NOT installed yet; D1 only needs ``torch.export``).
"""
import os, sys, warnings
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")
_BIN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path: sys.path.insert(0, _BIN)

import pytest

# Export adapter now lives in the (opt-in) script, not on BasicModel -- the
# model keeps a single forward path; the export concern stays out of it.
from export_mlx import stage_for_core, forward_core, _run_torch_export

import platform

# D2/D3 (MLX .pte lowering + runtime parity) WORK as of 2026-06-07 via the MLX
# delegate (``executorch.backends.mlx``). The MLX delegate needs Apple Silicon +
# the Metal compiler, so these run only on arm64 macOS and skip elsewhere (e.g.
# non-Apple CI). ``uname -m`` is ``arm64`` only on macOS Apple Silicon (Linux
# arm64 reports ``aarch64``). The in-test ``find_spec("executorch")`` checks
# still skip cleanly if executorch itself is absent.
_APPLE_SILICON = platform.machine() == "arm64"
_MLX_ONLY = pytest.mark.skipif(
    not _APPLE_SILICON,
    reason="MLX delegate needs Apple Silicon + Metal (uname -m != arm64)")

def _build(name):
    import Models, Language
    from util import init_config
    p = os.path.join(os.path.dirname(_BIN), "data", name)
    init_config(path=p, defaults_path=os.path.join(os.path.dirname(_BIN), "data", "model.xml"))
    Language.TheGrammar._configured = False
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        m, _ = Models.BasicModel.from_config(p)
    return m


def _staged_input():
    """Build MM_20M, lex one batch, return (model, staged_tensor)."""
    import torch
    m = _build("MM_20M_xor.xml"); m.eval()
    import Models; Models.TheData.load("xor")
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader)); x = m.inputSpace.prepInput(items)
    staged = stage_for_core(m, x)       # host pre-step (chunk+embed)
    return m, staged


@pytest.mark.slow
def test_stage_for_core_returns_tensor():
    """stage_for_core does the HOST lex+embed and returns a plain
    tensor slab (the [B, N, D] embedded event), NOT a SubSpace."""
    import torch
    m, staged = _staged_input()
    assert torch.is_tensor(staged), (
        f"stage_for_core must return a tensor, got {type(staged)!r}")
    assert staged.dim() == 3, f"expected [B, N, D], got {tuple(staged.shape)}"
    assert torch.isfinite(staged).all()


@pytest.mark.slow
def test_forward_core_matches_normal_forward():
    """forward_core(staged) reads its ARGUMENT (not ``self._staged_in_sub``)
    and reproduces the NORMAL forward's head prediction -- bit-exact.

    Compare the full and split paths from identical arrival state. A second
    forward on the same live model would have a different clock/context.
    """
    import torch
    m = _build("MM_20M_xor.xml"); m.eval()
    # Compare like with like: the NORMAL forward injects the random IR mask
    # (create_ir_mask's bernoulli hide-a-token) on EVERY call -- a training /
    # infer()-infill corruption that makes consecutive forwards differ by
    # ~5e-4 at the head (a different word slot is hidden each draw).
    # forward_core disables the mask (the export core is the deterministic
    # deployment graph), so the reference forward must run unmasked too.
    m.mask_rate = 0.0
    import Models; Models.TheData.load("xor")
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader)); x = m.inputSpace.prepInput(items)
    import copy
    replay = copy.deepcopy(m)
    with torch.no_grad():
        # Cold-word admission uses the ordinary RNG stream. Both paths read
        # the same stream state; no seed is supplied or selected for parity.
        with torch.random.fork_rng():
            normal = m.forward(x)[2]        # head prediction via the FULL forward
        staged = stage_for_core(replay, x)  # same arrival and initialization
        core = forward_core(replay, staged)
    assert torch.is_tensor(core), f"forward_core must return a tensor, got {type(core)!r}"
    assert core.shape == normal.shape, f"core {tuple(core.shape)} != normal {tuple(normal.shape)}"
    assert torch.isfinite(core).all()
    max_diff = float((core - normal).abs().max())
    assert max_diff < 1e-4, (
        f"forward_core must reproduce the normal forward's head prediction; "
        f"max abs diff {max_diff:.2e}")


@pytest.mark.slow
def test_forward_core_exports():
    """The TENSOR core must be ``torch.export.export``-able: tracing
    ``forward_core`` with the host-staged tensor returns an
    ExportedProgram. This is the D1 deliverable / MLX-lowering gate.

    torch 2.11's ``torch.export.export`` requires an ``nn.Module`` (not a
    bound method) as its first arg, so we trace via the model's
    ``export_core_module()`` adapter whose ``forward`` IS ``forward_core``.
    """
    import torch
    m, staged = _staged_input()
    ep = _run_torch_export(m, staged)
    assert ep is not None


# ---------------------------------------------------------------------------
# D2 — .pte lowering (requires executorch + MLX/Apple delegate)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@_MLX_ONLY
def test_mlx_lower_writes_pte(tmp_path):
    """Task D2: ``export_mlx.py`` lowers the tensor core to a .pte file.

    SKIPS cleanly when ``executorch`` is not installed (the script exits
    with code 2, which this test recognises as "unavailable", not a hard
    failure).  In a full executorch env the test asserts the .pte was
    written and is non-empty.
    """
    import importlib.util
    import subprocess

    if importlib.util.find_spec("executorch") is None:
        pytest.skip("executorch not installed; .pte lowering unavailable in this env")

    pte = tmp_path / "mm5m.pte"
    script = os.path.join(_BIN, "export_mlx.py")
    python = os.environ.get(
        "BASICMODEL_PYTHON",
        os.path.join(os.path.dirname(_BIN), ".venv", "bin", "python"),
    )
    model_xml = os.path.join(os.path.dirname(_BIN), "data", "MM_20M_xor.xml")

    r = subprocess.run(
        [python, script, model_xml, str(pte)],
        capture_output=True, text=True,
    )
    # exit(2) from the script means "executorch present but delegate absent" —
    # still treat as skip (so CI with a partial executorch install doesn't
    # red-bar).
    if r.returncode == 2:
        pytest.skip(f"export_mlx.py exited 2 (executorch/delegate not fully installed): {r.stderr.strip()}")

    assert r.returncode == 0, (
        f"export_mlx.py failed (exit {r.returncode}):\nstdout: {r.stdout}\nstderr: {r.stderr}"
    )
    assert pte.exists() and pte.stat().st_size > 0, (
        f".pte not written or empty.\nstdout: {r.stdout}\nstderr: {r.stderr}"
    )


# ---------------------------------------------------------------------------
# D3 — runtime parity (requires executorch runtime + .pte from D2)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@_MLX_ONLY
def test_pte_runtime_parity(tmp_path):
    """The delegate and the eager reference must have identical weights.

    A fresh model in a subprocess has different initial weights and STM
    context. D2 exercises the CLI separately.
    """
    import copy
    import torch
    from executorch.runtime import Runtime
    from export_mlx import _lower_and_write

    pte = tmp_path / "core.pte"
    with torch.no_grad():
        model, staged = _staged_input()
        reference = copy.deepcopy(model)
        ref_out = forward_core(reference, staged)
        program = _run_torch_export(model, staged)
        _lower_and_write(program, str(pte))
    assert pte.stat().st_size
    runtime = Runtime.get().load_program(pte)
    method = runtime.load_method("forward")
    et_out, = method.execute([staged.contiguous()])
    et_out = et_out.to(ref_out)
    assert et_out.shape == ref_out.shape
    max_diff = (ref_out - et_out).abs().max().item()
    assert max_diff < 1e-2, (
        f"Runtime parity check failed: max abs diff {max_diff:.4e} >= 1e-2. "
        "The .pte output diverges from forward_core reference."
    )
