#!/usr/bin/env python3
"""Plan 1.2 Step 0 benchmark: packed sentence speed on data/BasicModel.xml + math corpus.

Measures steady-state sentences/second ("Packed training throughput"), Python/Torch calls
per sentence, host reads (with callers and Sigma4 exclusions), graph breaks
(TORCH_LOGS=graph_breaks), torch.profiler CPU+MPS activity, memory footprint, and phase
time breakdown across path scoring, the read, the optimizer step, the close,
reconstruction, and the two saved-tensor hooks.
"""
from __future__ import annotations

import argparse
import cProfile
import contextlib
import functools
import gc
import inspect
import io
import json
import os
import pstats
import random
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


def _sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _memory_snapshot(device: torch.device) -> dict:
    snap = {"rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    if device.type == "mps":
        snap["mps_alloc_bytes"] = int(torch.mps.current_allocated_memory())
        snap["mps_driver_bytes"] = int(torch.mps.driver_allocated_memory())
    elif device.type == "cuda":
        snap["cuda_alloc_bytes"] = int(torch.cuda.max_memory_allocated(device))
        snap["cuda_reserved_bytes"] = int(torch.cuda.max_memory_reserved(device))
    return snap


def _cut_cache_path(value):
    """An empty CLI argument disables caching, including in child processes."""
    return Path(value) if value else None


def _load_cut_cache(whole, path):
    """Load only a complete compatible snapshot; stale caches need calibration.

    Validate before loading because load_state_dict can copy matching tensors
    before raising for a different key or shape.
    """
    if not path.is_file():
        return False
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = whole.state_dict()
    if not (isinstance(state, dict) and state.keys() == expected.keys()
            and all(isinstance(state[key], torch.Tensor)
                    and state[key].shape == value.shape
                    for key, value in expected.items())):
        return False
    whole.load_state_dict(state)
    return True


def _build_model_and_data(model_path: Path, dataset: str, seed: int, cut_cache: Path | None = None):
    import util
    from Models import BaseModel
    from data import TheData

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg_resolved = str(model_path.resolve())
    defaults_resolved = str((ROOT / "data" / "model.xml").resolve())
    util.init_config(path=cfg_resolved, defaults_path=defaults_resolved)

    def _ensure_cut(model):
        model._install_unit_span_fn()
        if cut_cache is None or cut_cache == "" or model.wholeSpace is None:
            return
        cache_path = Path(cut_cache)
        t_cut0 = time.perf_counter()
        if _load_cut_cache(model.wholeSpace, cache_path):
            cut_source = f"loaded cache {cache_path}"
        else:
            words = ("the", "cat", "dog", "saw", "big", "red", "ball", "ran", "old", "man", "fox", "hat")
            readings, passes, marks = 4, 8, ".?"
            n = len(words)
            singles = [word for word in words for _ in range(readings)]
            pairs = [f"{word} {words[(i + k + 1) % n]}" for i, word in enumerate(words) for k in range(readings)]
            closed_by_mark = {
                mark: [
                    item
                    for i in range(n)
                    for item in (
                        f"{words[i]} {words[(i + 1) % n]}",
                        f"{words[(i + 2) % n]} {words[(i + 1) % n]}{mark}",
                        f"{words[(i + 3) % n]} {words[(i + 4) % n]}",
                        f"{words[(i + 5) % n]} {words[(i + 4) % n]}{mark}",
                    )
                ]
                for mark in marks
            }
            step_batch = int(getattr(model.wholeSpace, "boundary_update_every", 4) or 4)

            def present(rows):
                with torch.no_grad():
                    for start in range(0, len(rows), step_batch):
                        batch = rows[start:start + step_batch]
                        try:
                            _, raw = model.inputSpace.forward(model.inputSpace.prepInput(batch))
                            extent = max(len(text.encode()) for text in batch)
                            width = 1 << (extent + 1).bit_length()
                            window = raw[..., :width]
                            model.wholeSpace.observe_boundaries(window)
                            model.wholeSpace.Reset()
                        finally:
                            model.End()

            fn = model.inputSpace._unit_span_fn
            present(singles)
            for _ in range(passes):
                present(pairs)
                if fn(b"the cat") == [(0, 3), (3, 4), (4, 7)]:
                    break
            for mark in marks:
                probe_closed = b"the cat" + mark.encode()
                for _ in range(passes):
                    present(closed_by_mark[mark])
                    if fn(probe_closed) == [(0, 3), (3, 4), (4, 7), (7, 8)]:
                        break

            expected_zero = ["zero", " ", "plus", " ", "one", " ", "is", " ", "one", "."]
            zero_units = [b"zero plus one is one."[a:b].decode("utf-8", "replace") for a, b in fn(b"zero plus one is one.")]
            if (
                fn(b"the cat") != [(0, 3), (3, 4), (4, 7)]
                or fn(b"the cat.") != [(0, 3), (3, 4), (4, 7), (7, 8)]
                or fn(b"the cat?") != [(0, 3), (3, 4), (4, 7), (7, 8)]
                or zero_units != expected_zero
            ):
                raise RuntimeError(
                    f"taught_cut assertions failed: the cat={fn(b'the cat')}, "
                    f"the cat.={fn(b'the cat.')}, the cat?={fn(b'the cat?')}, "
                    f"zero={zero_units}"
                )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.wholeSpace.state_dict(), cache_path)
            cut_source = f"trained taught_cut in {time.perf_counter() - t_cut0:.2f}s -> {cache_path}"
        model.wholeSpace._predicate_masks()
        model._install_unit_span_fn()
        fn = model.inputSpace._unit_span_fn
        if fn is not None:
            p1 = [b"zero plus one is one."[a:b].decode("utf-8", "replace") for a, b in fn(b"zero plus one is one.")]
            p2 = [b"Ref(1) is one."[a:b].decode("utf-8", "replace") for a, b in fn(b"Ref(1) is one.")]
            print(f"[cut] {cut_source}; probes: {p1} | {p2}", flush=True)

    target_device = util.TheDevice.get()
    if target_device.type == "mps":
        util.init_device("cpu")
        try:
            TheData.load(dataset)
            if dataset == "math_chain":
                TheData.refresh_math_chain(answer_line=False)
            model, _ = BaseModel.from_config(cfg_resolved, data=TheData, target_device=target_device)
            _ensure_cut(model)
        finally:
            util.init_device(target_device)
        model.to(target_device)
        TheData.toDevice()
        if model.propertySpace is not None:
            model.propertySpace._predicate_masks()
        model._install_unit_span_fn()
    else:
        TheData.load(dataset)
        if dataset == "math_chain":
            TheData.refresh_math_chain(answer_line=False)
        model, _ = BaseModel.from_config(cfg_resolved, data=TheData)
        _ensure_cut(model)

    if util.TheCompileBackend != "none":
        model.enable_compiled_step()
    optimizer = model.getOptimizer()
    model._optimizer = optimizer
    return model, optimizer, target_device


def _classify_cprofile_phases(prof: cProfile.Profile, brick_seconds: float) -> dict:
    """Attribute cumulative & own seconds from a steady-brick cProfile to Plan 1.2 phases."""
    stats = pstats.Stats(prof).stats
    # Each key is (filename, line, funcname) -> (cc, nc, tt, ct, callers)
    targets = {
        "path_scoring": (
            ("Models.py", "score"),
            ("SentencePath.py", "objectives"),
            ("SentenceCredit.py", "path_costs"),
            ("SentencePath.py", "finish"),
        ),
        "grammar_round": (
            ("Models.py", "packed_round"),
            ("Models.py", "stage_cs_lang"),
            ("Models.py", "word_step"),
            ("Language.py", "choose_operation"),
            ("SentenceAttends.py", "_body_step"),
            ("Language.py", "invoke_structural_face"),
            ("Layers.py", "compose_blocks"),
        ),
        "pooling": (("Symbols.py", "_pool_field"), ("Symbols.py", "_pool_field_grad"), ("Symbols.py", "_pool_activity_grad")),
        "local_vjps": (("SigmaPi4.py", "backward"), ("PerceptProperties.py", "backward")),
        "the_read": (
            ("SentenceAttends.py", "_seen"),
            ("Salience.py", "reverse"),
            ("SentenceAttends.py", "run"),
            ("Models.py", "_run_sentence_word_bricks"),
            ("FamiliarTier.py", "open_bank"),
            ("Spaces.py", "cs_lookup"),
            ("BasicPercepts.py", "lookup_rows"),
            ("Spaces.py", "_bind_attended_concepts"),
        ),
        "optimizer_step": (
            ("Optimizer.py", "step"),
            ("Optimizer.py", "_step_without_finite_preflight"),
            ("Models.py", "_sentence_train_step"),
        ),
        "the_close": (
            ("Models.py", "close_arrivals"),
            ("SentenceBoundary.py", "finish"),
            ("Memory.py", "close"),
        ),
        "reconstruction": (
            ("Models.py", "_reconstruct_sentence"),
            ("Models.py", "_complete_input_reconstruction"),
            ("Models.py", "_packed_reconstruction_loss"),
            ("FieldReverse.py", "reconstruct"),
        ),
        "backward": (
            ("autograd/__init__.py", "backward"),
            ("_engine_run_backward", "_engine_run_backward"),
        ),
        "saved_sentence_values": (),
        "thought_logits_clone_hook": (),
    }
    phase_details = {}
    for phase, matchers in targets.items():
        matched = []
        cum = 0.0
        own = 0.0
        calls = 0
        for (fn, line, name), (cc, nc, tt, ct, _) in stats.items():
            base = os.path.basename(fn)
            if phase == "thought_logits_clone_hook":
                hit = base == "Models.py" and name == "<lambda>" and 5980 <= line <= 5984
            elif phase == "backward":
                hit = (
                    (fn.endswith("torch/autograd/__init__.py") and name == "backward")
                    or "run_backward" in name
                )
            else:
                hit = (base, name) in matchers
            if hit:
                matched.append(
                    {
                        "site": f"{base}:{line}:{name}",
                        "calls": nc,
                        "own_seconds": tt,
                        "cum_seconds": ct,
                    }
                )
                own += tt
                cum += ct
                calls += nc
        phase_details[phase] = {
            "calls": calls,
            "own_seconds": own,
            "sum_cum_seconds": cum,
            "matched": sorted(matched, key=lambda x: -x["cum_seconds"]),
        }
    # Count backward separately (run_backward) and thought_logits saved_tensors_hooks if invoked
    total_python_calls = sum(nc for (_, nc, _, _, _) in stats.values())
    torch_calls = 0
    for (fn, _, name), (_, nc, _, _, _) in stats.items():
        if (
            "/torch/" in fn
            or "torch." in name
            or "torch._C" in name
            or name.startswith("<built-in method torch.")
            or "'torch._C.TensorBase'" in name
        ):
            torch_calls += nc
    top_own = []
    for (fn, line, name), (_, nc, tt, ct, _) in sorted(stats.items(), key=lambda item: -item[1][2])[:25]:
        short_fn = fn.split("/basicmodel/")[-1] if "/basicmodel/" in fn else (
            fn.split("/site-packages/")[-1] if "/site-packages/" in fn else fn
        )
        top_own.append(
            {
                "site": f"{short_fn}:{line}:{name}",
                "calls": nc,
                "own_seconds": tt,
                "cum_seconds": ct,
            }
        )
    top_cum = []
    for (fn, line, name), (_, nc, tt, ct, _) in sorted(stats.items(), key=lambda item: -item[1][3])[:25]:
        short_fn = fn.split("/basicmodel/")[-1] if "/basicmodel/" in fn else (
            fn.split("/site-packages/")[-1] if "/site-packages/" in fn else fn
        )
        top_cum.append(
            {
                "site": f"{short_fn}:{line}:{name}",
                "calls": nc,
                "own_seconds": tt,
                "cum_seconds": ct,
            }
        )
    constructors = {}
    for (_, _, name), (_, nc, tt, _, callers) in stats.items():
        for operation in ("tensor", "as_tensor", "arange", "new_tensor"):
            if name == f"<built-in method torch.{operation}>" or name.startswith(f"<method '{operation}' of "):
                constructors[operation] = dict(calls=nc, own_seconds=tt, callers=[
                    dict(site=f"{os.path.basename(path)}:{lineno}:{func}", calls=counts[1])
                    for (path, lineno, func), counts in
                    sorted(callers.items(), key=lambda item: -item[1][1])[:10]])
                break
    return {
        "brick_seconds": brick_seconds,
        "constructors": constructors,
        "total_python_calls": total_python_calls,
        "torch_calls": torch_calls,
        "phases": phase_details,
        "top_own": top_own,
        "top_cum": top_cum,
    }


SIGMA4_EXCLUSIONS = frozenset({
    "set_w",
    "diagonal",
    "place_negated",
    "draw_sides",
    "contrary",
    "contrary_adjustment",
    "lane_coefficients",
    "counted_lanes",
    "_signed_read",
    "unit_solve",
    "depth_upper",
    "depth_lower",
    "read_lanes",
    "from_sums",
    "unchart",
    "twin",
    "twin_of",
})


def _run_host_read_census(fn):
    methods = {
        name: getattr(torch.Tensor, name)
        for name in ("tolist", "item", "__bool__", "__int__", "__float__")
    }
    by_method = Counter()
    by_device = Counter()
    by_site = Counter()

    def wrapped(name, orig):
        @functools.wraps(orig)
        def wrapper(self, *args, **kwargs):
            frame = inspect.currentframe().f_back
            while frame and ("_device.py" in frame.f_code.co_filename or "overrides.py" in frame.f_code.co_filename):
                frame = frame.f_back
            if frame is not None:
                fn_path = frame.f_code.co_filename
                short = fn_path.split("/basicmodel/")[-1] if "/basicmodel/" in fn_path else os.path.basename(fn_path)
                site = f"{short}:{frame.f_lineno}:{frame.f_code.co_name}:{name}"
            else:
                site = f"?:0:?:{name}"
            by_method[name] += 1
            by_device[self.device.type] += 1
            by_site[site] += 1
            return orig(self, *args, **kwargs)

        return wrapper

    for name, orig in methods.items():
        setattr(torch.Tensor, name, wrapped(name, orig))
    try:
        out = fn()
    finally:
        for name, orig in methods.items():
            setattr(torch.Tensor, name, orig)
    top_sites = []
    for k, v in by_site.most_common(50):
        parts = k.split(":")
        func_name = parts[2] if len(parts) >= 3 else ""
        top_sites.append({
            "site": k,
            "calls": v,
            "sigma4_excluded": func_name in SIGMA4_EXCLUSIONS,
        })
    return out, {
        "total": int(sum(by_method.values())),
        "by_method": dict(by_method),
        "by_device": dict(by_device),
        "top_sites": top_sites,
    }


class _StopTorchProfile(BaseException):
    pass


def _run_torch_profiler_brick(device: torch.device, fn):
    from Models import BasicModel

    activities = [torch.profiler.ProfilerActivity.CPU]
    has_mps_act = False
    if device.type == "mps" and hasattr(torch.profiler.ProfilerActivity, "MPS"):
        activities.append(torch.profiler.ProfilerActivity.MPS)
        has_mps_act = True
    fallback_reason = None
    stopped_early = False
    orig_step = BasicModel._sentence_train_step
    seen = [0]

    def _run_with_activities(acts):
        nonlocal stopped_early
        seen[0] = 0
        stopped_early = False
        sched = torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1)
        prof_holder = [None]

        def wrapped_step(self, *a, **kw):
            out = orig_step(self, *a, **kw)
            seen[0] += 1
            p = prof_holder[0]
            if p is not None:
                if seen[0] >= 2:
                    _sync(device)
                p.step()
            if seen[0] >= 2:
                raise _StopTorchProfile()
            return out

        BasicModel._sentence_train_step = wrapped_step
        try:
            with torch.profiler.profile(
                activities=acts,
                schedule=sched,
                record_shapes=False,
            ) as prof:
                prof_holder[0] = prof
                try:
                    fn()
                    _sync(device)
                except _StopTorchProfile:
                    stopped_early = True
            return prof
        finally:
            BasicModel._sentence_train_step = orig_step

    try:
        prof = _run_with_activities(activities)
    except Exception as exc:
        if not has_mps_act:
            return {"error": repr(exc), "cpu_top": [], "mps_top": []}
        fallback_reason = repr(exc)
        activities = [torch.profiler.ProfilerActivity.CPU]
        prof = _run_with_activities(activities)
    rows_cpu = []
    rows_mps = []
    for evt in prof.key_averages():
        cpu_total = getattr(evt, "cpu_time_total", 0.0) / 1e6
        cpu_self = getattr(evt, "self_cpu_time_total", 0.0) / 1e6
        mps_total = (getattr(evt, "device_time_total", 0.0) or getattr(evt, "mps_time_total", 0.0) or 0.0) / 1e6
        mps_self = (getattr(evt, "self_device_time_total", 0.0) or getattr(evt, "self_mps_time_total", 0.0) or 0.0) / 1e6
        item = {
            "key": evt.key,
            "count": int(evt.count),
            "cpu_total_s": cpu_total,
            "cpu_self_s": cpu_self,
            "mps_total_s": mps_total,
            "mps_self_s": mps_self,
        }
        rows_cpu.append(item)
        if mps_total > 0:
            rows_mps.append(item)
    return {
        "profiled_sentences": 1 if seen[0] >= 2 else max(1, seen[0]),
        "stopped_early": stopped_early,
        "activities": [str(a) for a in activities],
        "mps_fallback_reason": fallback_reason,
        "cpu_top": sorted(rows_cpu, key=lambda x: -x["cpu_self_s"])[:20],
        "mps_top": sorted(rows_mps, key=lambda x: -x["mps_total_s"])[:20],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=ROOT / "data/BasicModel.xml")
    ap.add_argument("--data", default="math_chain")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--warmup-bricks", type=int, default=2)
    ap.add_argument("--measure-bricks", type=int, default=3)
    ap.add_argument("--sentences-per-brick", type=int, choices=tuple(range(1, 17)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cut-cache", type=_cut_cache_path, default=ROOT / "output/item1-2/cut_state.pt")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument(
        "--mode",
        choices=("all", "work", "rounds", "steady", "cprofile", "host_reads", "torch_profiler", "graph_breaks"),
        default="all",
    )
    ap.add_argument("--echo-menu", action="store_true",
                    help="Open the echo lesson operators, including voluntary act.")
    ap.add_argument("--fixed-schedule", action="store_true",
                    help="Exercise the accelerator round schedule on CPU, including masked rounds.")
    ap.add_argument("--isolate-profiles", action="store_true")
    ap.add_argument("--skip-torch-profiler", action="store_true")
    ap.add_argument("--skip-graph-breaks", action="store_true")
    ap.add_argument("--graph-breaks-only", action="store_true")
    args = ap.parse_args()

    if args.calibrate_only:
        from BatchSizing import calibrate_model_batch_size
        model, optimizer, device = _build_model_and_data(
            args.model, args.data, args.seed, cut_cache=args.cut_cache
        )
        calibrate_model_batch_size(model, optimizer, split="train", device=device)
        cal = dict(getattr(model, "_batch_calibration", {}) or {})
        print(f"CALIBRATION_JSON={json.dumps(cal)}", flush=True)
        return

    if args.output is None and not args.graph_breaks_only and args.mode != "graph_breaks":
        ap.error("--output is required")

    calibrated_info = None
    if args.batch_size is None:
        import xml.etree.ElementTree as ET
        _xml_bs_node = ET.parse(args.model).getroot().find("./architecture/training/batchSize")
        _xml_bs = int(_xml_bs_node.text.strip()) if (_xml_bs_node is not None and _xml_bs_node.text) else 1
        if _xml_bs == 0:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--calibrate-only",
                "--model", str(args.model),
                "--data", str(args.data),
                "--seed", str(args.seed),
            ]
            cmd.extend(["--cut-cache", "" if args.cut_cache is None else str(args.cut_cache)])
            sub_env = dict(os.environ)
            sub_env["MODEL_COMPILE"] = "none"
            proc = subprocess.run(cmd, env=sub_env, text=True, capture_output=True, check=True)
            for line in proc.stdout.splitlines():
                if line.startswith("CALIBRATION_JSON="):
                    calibrated_info = json.loads(line.split("=", 1)[1])

    model, optimizer, device = _build_model_and_data(
        args.model, args.data, args.seed, cut_cache=args.cut_cache
    )
    if args.sentences_per_brick:
        model.sentences_per_brick = args.sentences_per_brick
    model._fixed_round_schedule = args.fixed_schedule
    if args.echo_menu:
        from Assessment import begin_echo_lesson
        begin_echo_lesson(model)
    _raw_bs = args.batch_size if args.batch_size is not None else model.cfg["architecture"]["training"]["batchSize"]
    if args.batch_size is not None:
        batch_size = int(args.batch_size)
        if hasattr(model, "resize_streams"):
            model.resize_streams(batch_size)
        model._batch_size_calibrated = True
    elif calibrated_info is not None and "batch_size" in calibrated_info:
        batch_size = int(calibrated_info["batch_size"])
        if hasattr(model, "resize_streams"):
            model.resize_streams(batch_size)
        model._batch_calibration = calibrated_info
        model._batch_size_calibrated = True
    elif getattr(model, "_auto_batch_size", False) or int(_raw_bs) == 0:
        from BatchSizing import calibrate_model_batch_size
        batch_size = calibrate_model_batch_size(model, optimizer, split="train", device=device)
    else:
        batch_size = int(_raw_bs)
    _cal = getattr(model, "_batch_calibration", None)
    if _cal is not None:
        print(
            f"[batch] calibrated batch_size={batch_size} "
            f"(fixed={_cal['fixed_bytes']/(1024**3):.2f} GiB, "
            f"b1={_cal['mem_b1']/(1024**3):.2f} GiB, "
            f"b2={_cal['mem_b2']/(1024**3):.2f} GiB, "
            f"budget={_cal['budget_bytes']/(1024**3):.2f} GiB, "
            f"share={_cal['share']})",
            flush=True,
        )
    else:
        print(f"[batch] resolved batch_size={batch_size} (auto={getattr(model, '_auto_batch_size', False)})", flush=True)

    if args.graph_breaks_only or args.mode == "graph_breaks":
        with contextlib.redirect_stdout(io.StringIO()):
            model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train", max_batches=max(1, args.warmup_bricks))
        return

    args.output.mkdir(parents=True, exist_ok=True)
    brick_records = []
    throughput_lines = []
    phase_tag = "warmup"

    import util
    from Models import BasicModel

    orig_msg = util.TheMessage
    def capture_msg(*a, **kw):
        text = " ".join(str(x) for x in a)
        if "Packed training throughput:" in text:
            throughput_lines.append({"phase": phase_tag, "line": text})
        return orig_msg(*a, **kw)

    util.TheMessage = capture_msg
    import Models as _models_mod
    _models_mod.TheMessage = capture_msg

    orig_run_batch = BasicModel.runBatch
    current_profiler_mode = None
    cprofile_result = None
    profiler_result = None
    host_read_result = None

    def timed_run_batch(self, *a, **kw):
        nonlocal cprofile_result, profiler_result, host_read_result
        from torch._dynamo.utils import compilation_time_metrics, counters

        idx = len(brick_records)
        before_graphs = dict(counters["stats"])
        before_breaks = sum(counters["graph_break"].values())
        timers = ("_compile.compile_inner", "backward._backward_impl")
        offsets = [len(compilation_time_metrics.get(name, ())) for name in timers]

        active_rounds = []
        def invoke():
            from SentenceAttends import Attends
            operators = Attends.operators
            def observe(reader):
                result = operators(reader)
                if result is not None:
                    active_rounds.append(result.rounds.detach())
                return result
            Attends.operators = observe
            try:
                return orig_run_batch(self, *a, **kw)
            finally:
                Attends.operators = operators

        brick_prof = None
        brick_torch_prof = None
        brick_host_reads = None

        _sync(device)
        t0 = time.perf_counter()
        round_profile = None
        if current_profiler_mode == "work":
            from RoundProfile import measure_work, work_report
            res, measured = measure_work(invoke, functools.partial(_sync, device))
        elif current_profiler_mode == "rounds":
            from RoundProfile import measure
            barrier = None if device.type == "cpu" else functools.partial(_sync, device)
            res, round_profile = measure(invoke, synchronize=barrier)
            _sync(device)
        elif current_profiler_mode == "cprofile":
            brick_prof = cProfile.Profile()
            # cProfile can lose events across autograd worker threads.
            # Count submissions at the Python boundary, independently of
            # custom Functions' backward callbacks inside an engine run.
            submissions = Counter()
            engine = torch.autograd._engine_run_backward
            def counted(*args, **kwargs):
                frame = sys._getframe(2)
                submissions[f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}:{frame.f_code.co_name}"] += 1
                return engine(*args, **kwargs)
            torch.autograd._engine_run_backward = counted
            try:
                brick_prof.enable()
                res = invoke()
                _sync(device)
            finally:
                brick_prof.disable()
                torch.autograd._engine_run_backward = engine
        elif current_profiler_mode == "host_reads":
            res, brick_host_reads = _run_host_read_census(invoke)
            _sync(device)
        elif current_profiler_mode == "torch_profiler":
            holder = {}
            def _wrapped():
                holder["res"] = invoke()
            brick_torch_prof = _run_torch_profiler_brick(device, _wrapped)
            res = holder.get("res")
        else:
            res = invoke()
            _sync(device)
        elapsed = time.perf_counter() - t0

        completed = (
            getattr(self, '_last_stream_completed', None)
            if getattr(self, '_active_stream_plan', None) is not None else None
        )
        present = getattr(self.inputSpace, '_sentence_present_mask', None)
        if brick_torch_prof is not None and brick_torch_prof.get("stopped_early"):
            sentences = int(brick_torch_prof.get("profiled_sentences", 1))
        elif completed and sum(int(c) for c in completed) > 0:
            sentences = sum(int(c) for c in completed)
        else:
            sentences = int(present.sum()) if torch.is_tensor(present) else int(kw.get("batchSize") or batch_size)
        new_graphs = counters["stats"].get("unique_graphs", 0) - before_graphs.get("unique_graphs", 0)
        compile_s = sum(
            sum(compilation_time_metrics.get(name, ())[offset:])
            for name, offset in zip(timers, offsets, strict=True)
        )
        costs = {
            k: float(v.detach()) if torch.is_tensor(v) else v
            for k, v in (self.primary_costs() or {}).items()
        }
        mem = _memory_snapshot(device)
        rec = {
            "sentences_per_brick": model.sentences_per_brick,
            "completed_per_lane": None if not completed else [int(c) for c in completed],
            "peak_rss_bytes": mem["rss_bytes"] * (1 if sys.platform == 'darwin' else 1024),
            "echo_menu": args.echo_menu,
            "rounds_per_sentence": None if not active_rounds else sum(int(r.sum()) for r in active_rounds) / max(1, sentences),
            "brick": idx,
            "phase": phase_tag,
            "seconds": elapsed,
            "sentences": sentences,
            "sentences_per_second": sentences / max(elapsed, 1e-9),
            "graphs": int(new_graphs),
            "graph_breaks": sum(counters["graph_break"].values()) - before_breaks,
            "compiler_seconds": float(compile_s),
            "primary_costs": costs,
            "memory": mem,
        }
        if current_profiler_mode == "work":
            rec["work"] = work_report(measured)
        if round_profile is not None:
            rec["round_profile"] = round_profile
        brick_records.append(rec)
        print(f"[brick {idx} ({phase_tag})] sentences={sentences} seconds={elapsed:.3f}s ({rec['sentences_per_second']:.3f} sent/s) graphs={new_graphs} compile={compile_s:.2f}s costs={costs}", flush=True)

        if brick_prof is not None:
            cprofile_result = _classify_cprofile_phases(brick_prof, elapsed)
            cprofile_result["sentences"] = sentences
            cprofile_result["engine_submissions"] = dict(submissions)
            cprofile_result["run_backward_per_sentence"] = sum(submissions.values()) / max(1, sentences)
            cprofile_result["python_calls_per_sentence"] = cprofile_result["total_python_calls"] / max(1, sentences)
            cprofile_result["torch_calls_per_sentence"] = cprofile_result["torch_calls"] / max(1, sentences)
        if brick_host_reads is not None:
            host_read_result = {
                **brick_host_reads,
                "sentences": sentences,
                "per_sentence": brick_host_reads["total"] / max(1, sentences),
            }
        if brick_torch_prof is not None:
            profiler_result = {**brick_torch_prof, "sentences": sentences}
        return (None, {}) if res is None else res

    BasicModel.runBatch = timed_run_batch
    steady_wall_seconds = 0.0
    profile_bricks = []
    brick_multiplier = 1
    try:
        # 1. Warmup pass (compile graphs before measurement)
        phase_tag = "warmup"
        if args.warmup_bricks > 0:
            model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train",
                           max_batches=args.warmup_bricks * brick_multiplier)
            _clear_device_cache(device)

        if args.mode in ("work", "rounds", "cprofile", "host_reads", "torch_profiler"):
            phase_tag = args.mode
            if brick_multiplier > 1 and args.mode in ("cprofile", "host_reads"):
                start_idx = len(brick_records)
                if args.mode == "cprofile":
                    prof = cProfile.Profile()
                    submissions = Counter()
                    engine = torch.autograd._engine_run_backward
                    def counted(*a, **kw):
                        frame = sys._getframe(2)
                        submissions[f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}:{frame.f_code.co_name}"] += 1
                        return engine(*a, **kw)
                    torch.autograd._engine_run_backward = counted
                    _sync(device)
                    t0 = time.perf_counter()
                    try:
                        prof.enable()
                        model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train",
                                       max_batches=brick_multiplier)
                        _sync(device)
                    finally:
                        prof.disable()
                        torch.autograd._engine_run_backward = engine
                    elapsed = time.perf_counter() - t0
                    sents = sum(r["sentences"] for r in brick_records[start_idx:])
                    cprofile_result = _classify_cprofile_phases(prof, elapsed)
                    cprofile_result["sentences"] = sents
                    cprofile_result["engine_submissions"] = dict(submissions)
                    cprofile_result["run_backward_per_sentence"] = sum(submissions.values()) / max(1, sents)
                    cprofile_result["python_calls_per_sentence"] = cprofile_result["total_python_calls"] / max(1, sents)
                    cprofile_result["torch_calls_per_sentence"] = cprofile_result["torch_calls"] / max(1, sents)
                else:
                    _, brick_host_reads = _run_host_read_census(
                        lambda: model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train",
                                               max_batches=brick_multiplier))
                    _sync(device)
                    sents = sum(r["sentences"] for r in brick_records[start_idx:])
                    host_read_result = {
                        **brick_host_reads,
                        "sentences": sents,
                        "per_sentence": brick_host_reads["total"] / max(1, sents),
                    }
            else:
                current_profiler_mode = args.mode
                model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train",
                               max_batches=brick_multiplier)
                current_profiler_mode = None
            mode_payload = {
                "mode": args.mode, "fixed_schedule": args.fixed_schedule,
                "bricks": brick_records,
                "cprofile": cprofile_result,
                "host_reads": host_read_result,
                "torch_profiler": profiler_result,
            }
            (args.output / f"_mode_{args.mode}.json").write_text(json.dumps(mode_payload, indent=2) + "\n")
            return

        # 2. Uninstrumented steady-state pass
        phase_tag = "steady"
        t_steady0 = time.perf_counter()
        model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train",
                       max_batches=args.measure_bricks * brick_multiplier)
        _sync(device)
        steady_wall_seconds = time.perf_counter() - t_steady0
        _clear_device_cache(device)

        # 3. In-process profiled single-brick passes when not isolating subprocesses
        if args.mode == "all" and not args.isolate_profiles:
            phase_tag = "cprofile"
            current_profiler_mode = "cprofile"
            model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train", max_batches=brick_multiplier)
            _clear_device_cache(device)

            phase_tag = "host_reads"
            current_profiler_mode = "host_reads"
            model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train", max_batches=brick_multiplier)
            _clear_device_cache(device)

            if not args.skip_torch_profiler:
                phase_tag = "torch_profiler"
                current_profiler_mode = "torch_profiler"
                model.runEpoch(optimizer=optimizer, batchSize=batch_size, split="train", max_batches=brick_multiplier)
                _clear_device_cache(device)
            current_profiler_mode = None
    finally:
        BasicModel.runBatch = orig_run_batch
        util.TheMessage = orig_msg
        _models_mod.TheMessage = orig_msg

    steady_records = [r for r in brick_records if r["phase"] == "steady"]
    steady_sents = sum(r["sentences"] for r in steady_records)
    steady_secs = sum(r["seconds"] for r in steady_records)
    steady_throughput_lines = [entry["line"] for entry in throughput_lines if entry["phase"] == "steady"]

    schedule_flags = [flag for flag, enabled in (
        ("--fixed-schedule", args.fixed_schedule),
        ("--echo-menu", args.echo_menu)) if enabled]
    if args.mode == "all" and args.isolate_profiles:
        # Release parent MPS allocations before spawning isolated child subprocesses.
        del model, optimizer
        _clear_device_cache(device)
        modes = ["cprofile", "host_reads"] + ([] if args.skip_torch_profiler else ["torch_profiler"])
        for m in modes:
            cmd = [
                sys.executable, __file__,
                "--model", str(args.model),
                "--data", args.data,
                "--batch-size", str(batch_size),
                "--warmup-bricks", "0",
                "--measure-bricks", "1",
                "--cut-cache", "" if args.cut_cache is None else str(args.cut_cache),
                "--seed", str(args.seed),
                "--mode", m,
                "--output", str(args.output),
            ]
            if args.sentences_per_brick:
                cmd.extend(["--sentences-per-brick", str(args.sentences_per_brick)])
            cmd.extend(schedule_flags)
            proc = subprocess.run(cmd, env=dict(os.environ))
            if proc.returncode != 0:
                raise RuntimeError(f"isolated {m} subprocess failed with exit code {proc.returncode}")
            payload = json.loads((args.output / f"_mode_{m}.json").read_text())
            profile_bricks.extend(payload.get("bricks", []))
            if m == "cprofile":
                cprofile_result = payload.get("cprofile")
            elif m == "host_reads":
                host_read_result = payload.get("host_reads")
            elif m == "torch_profiler":
                profiler_result = payload.get("torch_profiler")

    # 4. Graph breaks subprocess
    graph_breaks_summary = None
    if args.mode == "all" and not args.skip_graph_breaks and (util.TheCompileBackend != "none" or args.isolate_profiles):
        gb_compile_backend = util.TheCompileBackend if util.TheCompileBackend != "none" else "inductor"
        gb_env = dict(os.environ)
        gb_env["TORCH_LOGS"] = "graph_breaks"
        gb_env["MODEL_COMPILE"] = gb_compile_backend
        gb_warmup = 1 if (args.isolate_profiles and args.warmup_bricks == 0) else args.warmup_bricks
        proc = subprocess.run(
            [
                sys.executable, __file__,
                "--model", str(args.model),
                "--data", args.data,
                "--batch-size", str(batch_size),
                "--warmup-bricks", str(gb_warmup),
                "--cut-cache", "" if args.cut_cache is None else str(args.cut_cache),
                "--seed", str(args.seed),
                *(["--sentences-per-brick", str(args.sentences_per_brick)] if args.sentences_per_brick else []),
                *schedule_flags,
                "--mode", "graph_breaks",
                "--output", str(args.output / "_gb_tmp"),
            ],
            capture_output=True,
            text=True,
            env=gb_env,
        )
        raw_gb = proc.stderr + "\n" + proc.stdout
        (args.output / "graph_breaks.log").write_text(raw_gb)
        reasons = Counter()
        total_breaks = 0
        for block in raw_gb.split("Graph break in user code at "):
            first = block.splitlines()[0] if block.splitlines() else ""
            if "Reason:" in block or ".py:" in first:
                loc = first.strip()
                m_reason = re.search(r"Reason:\s*(.+)", block)
                reason = m_reason.group(1).strip() if m_reason else "unknown"
                reasons[f"{loc} | {reason[:120]}"] += 1
                total_breaks += 1
        err_lines = [line for line in proc.stderr.splitlines() if line.strip()]
        graph_breaks_summary = {
            "compile_backend": gb_compile_backend,
            "returncode": proc.returncode,
            "total_breaks": total_breaks,
            "top_breaks": [{"break": k, "count": v} for k, v in reasons.most_common(30)],
            "error_tail": err_lines[-10:] if proc.returncode != 0 else [],
        }

    summary = {
        "model": str(args.model),
        "dataset": args.data,
        "device": str(device),
        "compile_backend": util.TheCompileBackend,
        "batch_size": batch_size,
        "seed": args.seed,
        "fixed_schedule": args.fixed_schedule,
        "steady_wall_seconds": steady_wall_seconds,
        "steady_throughput_lines": steady_throughput_lines,
        "throughput_lines": throughput_lines,
        "bricks": brick_records,
        "profile_bricks": profile_bricks,
        "steady_sentences": steady_sents,
        "steady_seconds": steady_secs,
        "steady_sentences_per_second": steady_sents / max(steady_secs, 1e-9),
        "cprofile": cprofile_result,
        "host_reads": host_read_result,
        "torch_profiler": profiler_result,
        "graph_breaks": graph_breaks_summary,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[summary] steady={summary['steady_sentences_per_second']:.3f} sent/s, steady_throughput_lines={steady_throughput_lines}")


if __name__ == "__main__":
    main()
