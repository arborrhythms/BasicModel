"""Runtime memory-based batch sizing when ``batchSize=0``."""

import copy
import ctypes
import ctypes.util
import gc
import math
import os
import resource
import sys

import torch

from mps_memory import MPS_HIGH_WATERMARK_RATIO

_MAX_AUTO_BATCH = 1024
_AMP_OFF = frozenset({"", "none", "off", "false", "0", "no"})
_AMP_MODES = frozenset({"off", "fp16", "bf16"})


def _canonical_amp_mode(raw: str | None) -> str:
    text = "" if raw is None else str(raw).strip().lower()
    if text in _AMP_OFF:
        return "off"
    if text in _AMP_MODES:
        return text
    raise ValueError(f"Unknown AMP mode {raw!r}. Valid values: off, bf16, fp16")


def resolve_amp_mode(cfg: dict | None = None, *, amp_mode: str | None = None) -> str:
    """Resolve active AMP precision: explicit > env MODEL_AMP > util.MODEL_AMP > XML <amp>."""
    if amp_mode is not None:
        return _canonical_amp_mode(amp_mode)
    env_raw = os.environ.get("MODEL_AMP", "").strip()
    if env_raw:
        return _canonical_amp_mode(env_raw)
    try:
        import util
        util_mode = _canonical_amp_mode(getattr(util, "MODEL_AMP", "bf16"))
        if util_mode != "off":
            return util_mode
    except ImportError:
        pass
    if isinstance(cfg, dict):
        arch = cfg.get("architecture", cfg)
        if isinstance(arch, dict):
            xml_amp = arch.get("amp")
            if xml_amp is not None and str(xml_amp).strip():
                return _canonical_amp_mode(str(xml_amp))
    return "bf16"


def validate_batch_memory_share(share: float) -> float:
    """Validate that ``training.batchMemoryShare`` lies in ``(0, 1]`` and is a power of two."""
    share = float(share)
    if not math.isfinite(share) or not (0.0 < share <= 1.0):
        raise ValueError(f"training.batchMemoryShare must lie in (0, 1] (got {share})")
    exp = math.log2(share)
    if abs(exp - round(exp)) > 1e-9:
        raise ValueError(f"training.batchMemoryShare must be a power of two (got {share})")
    return share


class _DarwinUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups",
            "pageins", "wired_size", "resident_size", "phys_footprint",
            "proc_start_abstime", "proc_exit_abstime",
        )
    ]


def _host_process_memory_bytes() -> int:
    if sys.platform == "darwin":
        try:
            lib = ctypes.CDLL(ctypes.util.find_library("System"))
            usage = _DarwinUsage()
            if lib.proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) == 0 and usage.phys_footprint > 0:
                return int(usage.phys_footprint)
        except (AttributeError, OSError, ValueError):
            pass
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return rss if sys.platform == "darwin" else rss * 1024


def process_memory_bytes(device=None) -> int:
    """Measure current/peak process device memory footprint in bytes."""
    if hasattr(device, "get") and callable(device.get):
        device = device.get()
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
        return int(max(torch.cuda.max_memory_allocated(dev), torch.cuda.memory_reserved(dev)))
    if dev.type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
        return int(max(torch.mps.current_allocated_memory(), torch.mps.driver_allocated_memory()))
    return _host_process_memory_bytes()


def _host_ram_bytes() -> int:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, OSError, ValueError):
        pass
    return 8 * (1024 ** 3)


def available_device_memory_bytes(device=None) -> int:
    """Return usable memory in bytes assuming this process runs alone."""
    if hasattr(device, "get") and callable(device.get):
        device = device.get()
    dev = torch.device(device) if device is not None else torch.device("cpu")
    if dev.type == "cpu":
        env_dev = os.environ.get("BASICMODEL_DEVICE", "").strip().lower().split(":", 1)[0]
        if env_dev == "mps" and torch.backends.mps.is_available():
            dev = torch.device("mps")
        elif env_dev == "cuda" and torch.cuda.is_available():
            dev = torch.device("cuda")
    cap = _host_ram_bytes()

    env_cap = os.environ.get("BASICMODEL_MEMORY_CAP_BYTES")
    if env_cap:
        try:
            parsed = int(env_cap)
            if parsed > 0:
                cap = min(cap, parsed)
        except ValueError:
            pass

    if dev.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(dev)
        cap = int(props.total_memory)
        if env_cap:
            try:
                parsed = int(env_cap)
                if parsed > 0:
                    cap = min(cap, parsed)
            except ValueError:
                pass
        return max(1, cap)

    if dev.type == "mps" and torch.backends.mps.is_available():
        rec = int(torch.mps.recommended_max_memory())
        raw_ratio = os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO")
        if raw_ratio is None or raw_ratio == "":
            raw_ratio = MPS_HIGH_WATERMARK_RATIO
        try:
            ratio = float(raw_ratio)
        except ValueError:
            ratio = float(MPS_HIGH_WATERMARK_RATIO)
        if ratio > 0.0 and rec > 0:
            cap = min(cap, int(rec * ratio))
        return max(1, cap)

    try:
        soft_as, _ = resource.getrlimit(resource.RLIMIT_AS)
        if soft_as != resource.RLIM_INFINITY and soft_as > 0:
            cap = min(cap, int(soft_as))
    except (AttributeError, OSError, ValueError):
        pass
    return max(1, cap)


def _space_cfg(cfg: dict, name: str) -> dict:
    if name in cfg and isinstance(cfg[name], dict):
        return cfg[name]
    arch = cfg.get("architecture", {})
    if isinstance(arch, dict) and name in arch and isinstance(arch[name], dict):
        return arch[name]
    return {}


def estimate_footprint_bytes(cfg: dict, *, amp_mode: str | None = None) -> tuple[int, int]:
    """Estimate ``(fixed_bytes, per_row_bytes)`` from XML model parameters and AMP dtype."""
    arch = cfg.get("architecture", cfg) if isinstance(cfg, dict) else {}
    space_names = ("InputSpace", "PartSpace", "ConceptualSpace", "WholeSpace", "OutputSpace")
    prev_dim = 1
    dims = {}
    nvectors = {}
    for name in space_names:
        sc = _space_cfg(cfg, name)
        raw_dim = int(sc.get("nDim", 0) or 0)
        dim = prev_dim if raw_dim == 0 else raw_dim
        prev_dim = dim
        dims[name] = dim
        nvectors[name] = max(0, int(sc.get("nVectors", 0) or 0))

    cs_cfg = _space_cfg(cfg, "ConceptualSpace")
    cs_dim = max(1, dims["ConceptualSpace"])
    cs_vec = max(1, nvectors["ConceptualSpace"])
    ps_dim = max(1, dims["PartSpace"])
    ws_dim = max(1, dims["WholeSpace"])

    concept_layers = max(1, int(arch.get("conceptLayers", 2) or 2))
    binding_depth = max(1, int(arch.get("bindingDepth", 1) or 1))
    stm_cap = max(1, int(cs_cfg.get("stmCapacity", 8) or 8))
    stm_nodes = max(1, 2 * stm_cap - 1)
    req_width = max(1, int(arch.get("requestReadWidth", 64) or 64))
    intuition_cap = max(0, int(arch.get("intuitionCapacity", 4096) or 4096))
    place_cap = max(0, int(arch.get("placeCapacity", 1024) or 1024))
    raw_chooser_hidden = int(arch.get("transformChooserHidden", 0) or 0)
    chooser_hidden = raw_chooser_hidden if raw_chooser_hidden > 0 else cs_dim
    chooser_depth = max(1, int(arch.get("transformChooserDepth", 1) or 1))

    # Parameters + grad + Adam moments stay in fp32 (16 bytes/elem across tables & MLPs)
    space_param_elems = sum(nvectors[name] * dims[name] for name in space_names)
    stm_hidden = min(32, max(8, req_width // 2))
    req_elems = (
        (4 * cs_dim + 5) * req_width
        + req_width * cs_dim
        + stm_nodes * (cs_dim + 7) * stm_hidden
        + (stm_nodes * stm_hidden + 1) * req_width
    )
    derived_param_elems = (
        (cs_vec * cs_dim) // 4
        + intuition_cap * cs_dim
        + req_elems
        + binding_depth * (ps_dim * ps_dim + ws_dim * ws_dim)
        + concept_layers * (cs_dim * cs_dim)
        + (chooser_depth + 1) * chooser_hidden * chooser_hidden
    )
    param_bytes = (space_param_elems + derived_param_elems) * 16

    sym_cfg = _space_cfg(cfg, "SymbolSpace")
    ltm_cap = max(0, int(sym_cfg.get("ltmCapacity", 0) or 0))
    rel_cap = max(0, int(sym_cfg.get("relationCapacity", 0) or 0))
    ltm_slot_bytes = max(512, cs_dim * 2 + 128)
    store_bytes = ltm_cap * ltm_slot_bytes + rel_cap * 64 + place_cap * 64
    driver_headroom = min(1_280 * (1024 ** 2), max(64 * (1024 ** 2), (param_bytes + store_bytes) // 2))
    fixed_bytes = max(1, int(param_bytes + store_bytes + driver_headroom))

    # Per-stream persistent buffers plus AMP-scaled forward/backward activation tape
    mode = resolve_amp_mode(cfg, amp_mode=amp_mode)
    stream_buf_bytes = 6 * 4 * sum(nvectors.values()) + stm_nodes * cs_dim * 16
    word_cap = max(1, int(arch.get("occurrenceCapacity", 256) or 256))
    explore = max(0, int(arch.get("explorePaths", 1) or 0))
    depth_scale = max(0.5, (binding_depth + concept_layers) / 9.0)
    stm_scale = max(1.0, stm_cap / 8.0)
    act_dtype_scale = 0.55 if mode in ("bf16", "fp16") else 1.0
    activation_bytes = int(round(
        5632 * word_cap * (1 + explore) * cs_dim * depth_scale * stm_scale * act_dtype_scale
    ))
    per_row_bytes = max(1, int(stream_buf_bytes + activation_bytes))
    return int(fixed_bytes), int(per_row_bytes)


def calibrate_batch_size(
    fixed_bytes: int,
    mem_b1: int,
    mem_b2: int,
    batch_1: int,
    batch_2: int,
    budget_bytes: int,
) -> int:
    """Resolve the largest batch fitting ``budget_bytes`` from a two-point slope."""
    if batch_2 <= batch_1:
        raise ValueError("batch_2 must exceed batch_1")
    slope = max(1, int(mem_b2 - mem_b1) // int(batch_2 - batch_1))
    effective_fixed = max(int(fixed_bytes), int(mem_b1) - int(batch_1) * slope)
    headroom = int(budget_bytes) - effective_fixed
    if headroom <= 0:
        return 1
    return max(1, min(_MAX_AUTO_BATCH, int(headroom // slope)))


def _model_device(model, device=None) -> torch.device:
    if device is not None:
        return torch.device(device.get() if hasattr(device, "get") and callable(device.get) else device)
    for param in model.parameters():
        return param.device
    for buf in model.buffers():
        return buf.device
    return torch.device("cpu")


def calibrate_model_batch_size(
    model,
    optimizer=None,
    *,
    split: str = "train",
    device=None,
    batch_1: int = 1,
    batch_2: int = 2,
    memory_bytes: int | None = None,
) -> int:
    """Measure one short brick at two batch sizes and choose the largest batch
    fitting ``training.batchMemoryShare`` of usable memory without mutating training state."""
    cfg = getattr(model, "cfg", {}) or {}
    arch = cfg.get("architecture", cfg) if isinstance(cfg, dict) else {}
    trn = arch.get("training", {}) if isinstance(arch, dict) else {}
    share = validate_batch_memory_share(float(trn.get("batchMemoryShare", 0.5)))

    dev = _model_device(model, device)
    avail = available_device_memory_bytes(dev) if memory_bytes is None else max(1, int(memory_bytes))
    budget = int(avail * share)

    if getattr(model, "_preflight_active", False):
        return max(1, int(getattr(model, "_resolved_batch_size", 1)))

    data = getattr(model, "data", None)
    if data is None and getattr(model, "inputSpace", None) is not None:
        data = getattr(model.inputSpace, "data", None)
    split_inputs = getattr(data, f"{split}_input", None) if data is not None else None
    if split_inputs is None or len(split_inputs) < int(batch_2) or budget <= 0:
        fallback = resolve_auto_batch_size(cfg, device=dev, memory_bytes=avail)
        model.set_run_marks(batch_size_calibrated=True)
        return fallback

    saved_preflight = bool(getattr(model, "_preflight_active", False))
    saved_train_seen = int(getattr(model, "_train_batches_seen", 0) or 0)
    saved_epoch_seen = int(getattr(model, "_epoch_batches_seen", 0) or 0)
    saved_ckpt_bs = getattr(model, "_checkpoint_batch_size", None)
    saved_resume_cur = copy.deepcopy(getattr(model, "_resume_corpus_cursor", None))
    saved_ckpt_cur = copy.deepcopy(getattr(model, "_checkpoint_corpus_cursor", None))
    saved_word_serial = int(getattr(model, "_word_observation_serial", 0) or 0)
    ss = getattr(model, "symbolSpace", None)
    freeze_targets = list(dict.fromkeys([
        s for s in (
            *getattr(model, "spaces", ()),
            getattr(model, "inputSpace", None),
            getattr(model, "perceptualSpace", None),
            getattr(model, "conceptualSpace", None),
            *getattr(model, "conceptualSpaces", ()),
            getattr(model, "wholeSpace", None),
            ss,
            getattr(ss, "subspace", None) if ss is not None else None,
        )
        if s is not None
    ]))
    saved_frozen = [(s, getattr(s, "_online_learning_frozen", False)) for s in freeze_targets]

    had_qconds = hasattr(model, "question_conditioners")
    saved_qcond_keys = set(model.question_conditioners.keys()) if had_qconds else set()
    had_qcond = hasattr(model, "question_conditioner")
    saved_qcond = getattr(model, "question_conditioner", None)

    saved_ps_tensors = []
    ps = getattr(model, "perceptualSpace", None)
    if ps is not None:
        owned_bases = getattr(ps, "_owned_bases", None)
        what_basis = owned_bases["what"] if (owned_bases is not None and "what" in owned_bases) else None
        if what_basis is not None:
            w = getattr(what_basis, "W", None)
            if torch.is_tensor(w):
                with torch.no_grad():
                    saved_ps_tensors.append((w, w.detach().clone()))
            for bname in ("fixed_row_mask", "fixed_row_codes", "fixed_form_rows"):
                buf = getattr(what_basis, bname, None)
                if torch.is_tensor(buf):
                    with torch.no_grad():
                        saved_ps_tensors.append((buf, buf.detach().clone()))
        for bname in ("form_part_rows", "form_word_rows", "byte_store_rows"):
            buf = getattr(ps, bname, None)
            if torch.is_tensor(buf):
                with torch.no_grad():
                    saved_ps_tensors.append((buf, buf.detach().clone()))
    ltm_store = getattr(ss, "ltm_store", None) if ss is not None else None
    saved_ltm_count = int(ltm_store.count.item()) if (ltm_store is not None and hasattr(ltm_store, "count")) else 0
    saved_ltm_names_issued = (
        int(ltm_store.names_issued.item())
        if (ltm_store is not None and hasattr(ltm_store, "names_issued"))
        else 0
    )
    saved_ltm_forget = (
        {
            k: getattr(ltm_store, k).detach().clone()
            for k in ("forget_passes", "forget_sentences", "forget_last_sentence", "forget_pending")
            if hasattr(ltm_store, k) and torch.is_tensor(getattr(ltm_store, k))
        }
        if ltm_store is not None
        else {}
    )
    lang_space = getattr(ss, "languageSpace", None) if ss is not None else None
    saved_free_transient = (
        lang_space._free_transient_ids.detach().clone()
        if (lang_space is not None and hasattr(lang_space, "_free_transient_ids")
            and torch.is_tensor(lang_space._free_transient_ids))
        else None
    )
    ws = getattr(model, "wholeSpace", None)
    saved_ws_buffers = []
    if ws is not None:
        sb = getattr(ws, "_standalone_bytes_seen", None)
        if torch.is_tensor(sb):
            saved_ws_buffers.append((sb, sb.detach().clone()))
        mc = getattr(ws, "member_cut", None)
        if mc is not None:
            for _, buf in mc.named_buffers():
                if torch.is_tensor(buf):
                    saved_ws_buffers.append((buf, buf.detach().clone()))
    omission = getattr(model, "omission", None)
    saved_omission_obs = (
        omission.observations.detach().clone()
        if omission is not None and hasattr(omission, "observations") and torch.is_tensor(omission.observations)
        else None
    )
    pe = getattr(model, "percept_expectation", None)
    saved_pe_buffers = []
    if pe is not None:
        for bname in ("known", "updates"):
            buf = getattr(pe, bname, None)
            if torch.is_tensor(buf):
                saved_pe_buffers.append((buf, buf.detach().clone()))
        moments = getattr(pe, "moments", None)
        if moments is not None:
            for _, buf in moments.named_buffers():
                if torch.is_tensor(buf):
                    saved_pe_buffers.append((buf, buf.detach().clone()))

    cs_list = tuple(dict.fromkeys([
        *getattr(model, "conceptualSpaces", ()),
        *([model.conceptualSpace] if getattr(model, "conceptualSpace", None) is not None else []),
    ]))
    saved_cs = []
    for cs in cs_list:
        alloc = getattr(cs, "_concept_allocator", None)
        stm_ms = getattr(getattr(cs, "stm", None), "model_state", None)
        when_time_snap = stm_ms.when_time.detach().clone() if stm_ms is not None and hasattr(stm_ms, "when_time") and torch.is_tensor(stm_ms.when_time) else None
        when_code_snap = stm_ms.when_code.detach().clone() if stm_ms is not None and hasattr(stm_ms, "when_code") and torch.is_tensor(stm_ms.when_code) else None
        saved_cs.append((
            cs,
            cs.concept_mint_count,
            getattr(cs, "admission_count", 2),
            cs.mtm.mint_count,
            copy.deepcopy(cs.mtm.sightings),
            copy.deepcopy(cs.mtm.entries),
            copy.deepcopy(cs.mtm.names),
            copy.deepcopy(cs.mtm.pending),
            cs.mtm.pending_step,
            copy.deepcopy(cs.mtm.placement_contexts()),
            cs.mtm.candidate_counter,
            cs.mtm.transient_used.clone(),
            dict(cs.mtm.closes),
            {k: dict(v) for k, v in cs.mtm.accesses.items()},
            tuple(cs.mtm.m1._retrieved_meta.keys()),
            stm_ms,
            when_time_snap,
            when_code_snap,
        ))

    saved_rng = torch.get_rng_state()
    saved_mps_rng = (
        torch.mps.get_rng_state()
        if dev.type == "mps" and torch.backends.mps.is_available() and hasattr(torch.mps, "get_rng_state")
        else None
    )

    saved_groups = []
    saved_state_keys = set()
    if optimizer is not None:
        saved_state_keys = set(optimizer.state.keys())
        for group in optimizer.param_groups:
            saved_groups.append((group, group.get("lr"), group.get("weight_decay")))
            group["lr"] = 0.0
            group["weight_decay"] = 0.0

    gc.collect()
    fixed_bytes = process_memory_bytes(dev)
    mem_b1 = mem_b2 = fixed_bytes
    calibrated = None
    try:
        model.set_run_marks(preflight_active=True, batch_calibrating=True)
        for s in freeze_targets:
            object.__setattr__(s, "_online_learning_frozen", True)
        for cs_rec in saved_cs:
            cs = cs_rec[0]
            cs.concept_mint_count = 1 << 30
            cs.admission_count = 1 << 30
            cs.mtm.mint_count = 1 << 30

        model.resize_streams(batch_1)
        model.runEpoch(optimizer=optimizer, batchSize=batch_1, split=split, max_batches=1)
        model.End()
        gc.collect()
        mem_b1 = process_memory_bytes(dev)

        model.set_run_marks(resume_corpus_cursor=copy.deepcopy(saved_resume_cur),
                            checkpoint_corpus_cursor=copy.deepcopy(saved_ckpt_cur))

        try:
            model.resize_streams(batch_2)
            model.runEpoch(optimizer=optimizer, batchSize=batch_2, split=split, max_batches=1)
            model.End()
            gc.collect()
            mem_b2 = process_memory_bytes(dev)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                gc.collect()
                if dev.type == "mps" and torch.backends.mps.is_available():
                    try:
                        torch.mps.empty_cache()
                    except RuntimeError:
                        pass
                elif dev.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                calibrated = 1
            else:
                raise

        if calibrated is None:
            if mem_b2 > mem_b1:
                calibrated = calibrate_batch_size(fixed_bytes, mem_b1, mem_b2, batch_1, batch_2, budget)
            else:
                # The probes wrote their own batch into cfg (resize_streams),
                # so the estimate is asked for directly, not through batchSize.
                calibrated = estimate_auto_batch_size(cfg, device=dev, memory_bytes=avail)
    finally:
        for group, lr, wd in saved_groups:
            if lr is None:
                group.pop("lr", None)
            else:
                group["lr"] = lr
            if wd is None:
                group.pop("weight_decay", None)
            else:
                group["weight_decay"] = wd
        if optimizer is not None:
            sub_opts = getattr(optimizer.state, "_optimizers", None) or (optimizer,)
            for sub in sub_opts:
                for key in list(sub.state.keys()):
                    if key not in saved_state_keys:
                        sub.state.pop(key, None)
            optimizer.zero_grad(set_to_none=True)

        model.End()
        if not had_qconds and hasattr(model, "question_conditioners"):
            delattr(model, "question_conditioners")
        elif had_qconds and hasattr(model, "question_conditioners"):
            for k in list(model.question_conditioners.keys()):
                if k not in saved_qcond_keys:
                    del model.question_conditioners[k]
        if not had_qcond and hasattr(model, "question_conditioner"):
            delattr(model, "question_conditioner")
        elif had_qcond:
            model.question_conditioner = saved_qcond
        if saved_omission_obs is not None and omission is not None:
            omission.observations.copy_(saved_omission_obs)
        for buf, snap in saved_pe_buffers:
            buf.copy_(snap)
        for (cs, cmc, ac, mmc, sightings, entries, names, pending, pending_step,
             place_ctx, cand_cnt, trans_used, closes, accesses, retrieved_refs,
             stm_ms, when_time_snap, when_code_snap) in saved_cs:
            cs.concept_mint_count = cmc
            cs.admission_count = ac
            cs.mtm.mint_count = mmc
            cs.mtm.sightings = sightings
            cs.mtm.entries = entries
            cs.mtm.names = names
            cs.mtm.pending = pending
            cs.mtm.pending_step = pending_step
            cs.mtm.set_placement_contexts(place_ctx)
            cs.mtm.candidate_counter = cand_cnt
            cs.mtm.transient_used.copy_(trans_used)
            cs.mtm.closes = closes
            cs.mtm.accesses = accesses
            cs.mtm.clear_retrieved()
            for r_stream, r_ref in retrieved_refs:
                cs.mtm.cache_retrieved(r_ref, stream=r_stream)
            if stm_ms is not None:
                if when_time_snap is not None:
                    stm_ms.when_time.copy_(when_time_snap)
                if when_code_snap is not None:
                    stm_ms.when_code.copy_(when_code_snap)
            if hasattr(cs, "_cs_open_field"):
                object.__setattr__(cs, "_cs_open_field", None)

        with torch.no_grad():
            for tgt, snap in saved_ws_buffers:
                tgt.copy_(snap)
            if saved_free_transient is not None:
                lang_space._free_transient_ids.copy_(saved_free_transient)
        if ltm_store is not None:
            if saved_ltm_count == 0 and hasattr(ltm_store, "reset"):
                ltm_store.reset()
            elif hasattr(ltm_store, "compact_rows"):
                ltm_store.compact_rows(range(saved_ltm_count))
            with torch.no_grad():
                if hasattr(ltm_store, "names_issued"):
                    ltm_store.names_issued.fill_(saved_ltm_names_issued)
                for k, snap in saved_ltm_forget.items():
                    getattr(ltm_store, k).copy_(snap)
            if hasattr(ltm_store, "clear_caches"):
                ltm_store.clear_caches()
        if ss is not None:
            if getattr(ss, "expectation", None) is not None and hasattr(ss.expectation, "reset"):
                ss.expectation.reset()
            if getattr(ss, "what_memory", None) is not None and hasattr(ss.what_memory, "reset"):
                ss.what_memory.reset()
            if hasattr(ss, "Reset"):
                ss.Reset(hard=True)
        for space in getattr(model, "spaces", ()):
            if hasattr(space, "Reset"):
                space.Reset(hard=True)
        with torch.no_grad():
            for tgt, snap in saved_ps_tensors:
                tgt.copy_(snap)
        for s, prev_frozen in saved_frozen:
            object.__setattr__(s, "_online_learning_frozen", prev_frozen)

        torch.set_rng_state(saved_rng)
        if saved_mps_rng is not None and hasattr(torch.mps, "set_rng_state"):
            torch.mps.set_rng_state(saved_mps_rng)

        model.set_run_marks(preflight_active=saved_preflight, batch_calibrating=False,
            train_batches_seen=saved_train_seen, epoch_batches_seen=saved_epoch_seen,
            checkpoint_batch_size=saved_ckpt_bs, resume_corpus_cursor=saved_resume_cur,
            checkpoint_corpus_cursor=saved_ckpt_cur, word_observation_serial=saved_word_serial)

    model.resize_streams(calibrated)
    gc.collect()
    if dev.type == "mps" and torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except RuntimeError:
            pass
    elif dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.set_run_marks(batch_size_calibrated=True, batch_calibration={
        "fixed_bytes": int(fixed_bytes),
        "mem_b1": int(mem_b1),
        "mem_b2": int(mem_b2),
        "batch_1": int(batch_1),
        "batch_2": int(batch_2),
        "budget_bytes": int(budget),
        "available_bytes": int(avail),
        "share": float(share),
        "amp_mode": resolve_amp_mode(cfg),
        "batch_size": int(calibrated),
    })
    return int(calibrated)


def resolve_auto_batch_size(
    cfg: dict,
    device=None,
    *,
    memory_bytes: int | None = None,
    amp_mode: str | None = None,
) -> int:
    """Resolve ``training.batchSize``: explicit >0 passes through; 0 sizes to memory."""
    arch = cfg.get("architecture", cfg)
    trn = arch.get("training", {})
    raw = int(trn.get("batchSize", 1))
    if raw < 0:
        raise ValueError(f"training.batchSize must be non-negative (got {raw})")
    if raw > 0:
        return raw
    return estimate_auto_batch_size(cfg, device, memory_bytes=memory_bytes, amp_mode=amp_mode)


def estimate_auto_batch_size(
    cfg: dict,
    device=None,
    *,
    memory_bytes: int | None = None,
    amp_mode: str | None = None,
) -> int:
    """The batch that fits ``training.batchMemoryShare`` of usable memory by the
    configuration's estimated footprint, whatever ``training.batchSize`` holds."""
    arch = cfg.get("architecture", cfg)
    trn = arch.get("training", {})
    share = validate_batch_memory_share(float(trn.get("batchMemoryShare", 0.5)))

    avail = available_device_memory_bytes(device) if memory_bytes is None else max(1, int(memory_bytes))
    budget = int(avail * share)
    fixed_bytes, per_row_bytes = estimate_footprint_bytes(cfg, amp_mode=amp_mode)
    headroom = budget - fixed_bytes
    if headroom <= 0:
        return 1
    return max(1, min(_MAX_AUTO_BATCH, int(headroom // max(1, per_row_bytes))))
