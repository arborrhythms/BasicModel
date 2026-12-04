"""Runtime memory-based batch sizing when ``batchSize=0``."""

import os
import resource

import torch

from mps_memory import MPS_HIGH_WATERMARK_RATIO

_MAX_AUTO_BATCH = 1024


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


def estimate_footprint_bytes(cfg: dict) -> tuple[int, int]:
    """Estimate ``(fixed_bytes, per_row_bytes)`` for ``cfg`` in fp32."""
    arch = cfg.get("architecture", cfg)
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

    # Parameters + grad + Adam moments (~16 bytes/elem across owned codebooks & stores)
    param_bytes = 0
    for name in space_names:
        param_bytes += nvectors[name] * dims[name] * 16

    cs_cfg = _space_cfg(cfg, "ConceptualSpace")
    cs_dim = max(64, dims["ConceptualSpace"])
    cs_vec = max(1, nvectors["ConceptualSpace"])
    # Derived CS tables (order_zero, concept_parts, request_read, intuit_map)
    param_bytes += (cs_vec * cs_dim // 4) * 16 + (32_533_056 + 8_133_248 + 8_390_272) * 16

    sym_cfg = _space_cfg(cfg, "SymbolSpace")
    ltm_cap = max(0, int(sym_cfg.get("ltmCapacity", 0) or 0))
    rel_cap = max(0, int(sym_cfg.get("relationCapacity", 0) or 0))
    # Preallocated LTM slots (~2048 bytes/slot across dense buffers) + relation edges (~64 bytes) + driver headroom
    store_bytes = ltm_cap * 2048 + rel_cap * 64 + 1_280 * (1024 ** 2)
    fixed_bytes = max(1, param_bytes + store_bytes)

    # Per-stream persistent buffers across spaces plus forward/backward tape proportional to W * paths * cs_dim
    stream_buf_bytes = 6 * 4 * sum(nvectors.values())
    trn = arch.get("training", {}) if isinstance(arch, dict) else {}
    word_cap = max(1, int(arch.get("occurrenceCapacity", 256) or 256))
    explore = max(0, int(arch.get("explorePaths", 1) or 0))
    # Calibrated to Step 0 BasicModel.xml (W=256, explore=1, cs_dim=1008 -> ~2.71 GiB/row)
    activation_bytes = 5632 * word_cap * (1 + explore) * cs_dim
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
    headroom = int(budget_bytes) - int(fixed_bytes)
    if headroom <= 0:
        return 1
    return max(1, min(_MAX_AUTO_BATCH, int(headroom // slope)))


def resolve_auto_batch_size(cfg: dict, device=None, *, memory_bytes: int | None = None) -> int:
    """Resolve ``training.batchSize``: explicit >0 passes through; 0 sizes to memory."""
    arch = cfg.get("architecture", cfg)
    trn = arch.get("training", {})
    raw = int(trn.get("batchSize", 1))
    if raw < 0:
        raise ValueError(f"training.batchSize must be non-negative (got {raw})")
    if raw > 0:
        return raw

    share = float(trn.get("batchMemoryShare", 0.5))
    if not (0.0 < share <= 1.0):
        raise ValueError(f"training.batchMemoryShare must lie in (0, 1] (got {share})")

    avail = available_device_memory_bytes(device) if memory_bytes is None else max(1, int(memory_bytes))
    budget = int(avail * share)
    fixed_bytes, per_row_bytes = estimate_footprint_bytes(cfg)
    headroom = budget - fixed_bytes
    if headroom <= 0:
        return 1
    return max(1, min(_MAX_AUTO_BATCH, int(headroom // max(1, per_row_bytes))))
