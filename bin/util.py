"""Shared utilities for the basicmodel project."""

import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import warnings
from contextlib import contextmanager, nullcontext
from functools import lru_cache

from mps_memory import apply_mps_allocator_env

# Apply these before importing torch.  MPS uses unified system memory, so an
# unlimited allocator can make the whole Mac (including SSH) unresponsive.
# Explicit environment values still win.
apply_mps_allocator_env()

import torch


# ---------------------------------------------------------------------------
# Device management
# ---------------------------------------------------------------------------

def init_runtime_env():
    """Configure writable runtime/cache paths before optional GUI imports.

    This keeps CLI runs from stalling while matplotlib/fontconfig try to build
    caches under unwritable home directories (common in sandboxed or iCloud
    workspaces). Environment overrides still win because ``setdefault`` is used.
    """
    runtime_root = os.path.join(tempfile.gettempdir(), "basicmodel-runtime")
    mpl_dir = os.path.join(runtime_root, "mplconfig")
    cache_dir = os.path.join(runtime_root, "cache")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", cache_dir)
    # Inductor's C++ cache defaults to the macOS temp folder, which purges
    # files untouched for three days; the precompiled header's source is
    # read only when the .pch is built, so it was purged while the .pch
    # survived, and the rewritten header (new mtime) made clang reject the
    # .pch ("has been modified since the precompiled header was built").
    # A persistent cache directory avoids the mismatch.
    os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR",
        os.path.join(os.path.expanduser("~"), ".cache", "torchinductor"))
    return runtime_root


# Initialize runtime/cache paths on import so callers do not need to do it manually.
RUNTIME_ROOT = init_runtime_env()

class DeviceHandle(str):
    """str subclass representing a torch device that adds an optimized() query.

    Inherits from str so it can be passed directly wherever PyTorch expects a
    device string (device=TheDevice, tensor.to(TheDevice), etc.).
    """

    @property
    def type(self):
        """Device type string, e.g. 'cpu', 'cuda', 'mps'.

        Strips any trailing ``:N`` index suffix.
        """
        return self.split(":")[0]

    @property
    def index(self):
        """Device index, or None for devices without an index.

        Parses the ``:N`` suffix when present; bare device strings
        (e.g. ``cpu``, ``mps``) return None.
        """
        parts = self.split(":")
        return int(parts[1]) if len(parts) > 1 else None

    def optimized(self):
        """True when running on a real accelerator (cuda or mps), False on cpu.

        Cheap check used to gate accelerator-only fast paths so a CPU
        run does not pay autocast / cuDNN-prep overhead.
        """
        return self.type != "cpu"




def resolve_device(name=""):
    """Resolve a device name string to a torch.device.

    Special cases:
      - 'gpu'      -> best available accelerator (cuda > mps > cpu)
      - 'cuda[:N]' -> require CUDA to be available
      - 'mps'      -> require MPS to be available
      - 'cpu'      -> CPU

    Empty string or None falls back to CPU. Any other non-empty string is
    delegated to ``torch.device()`` so standard PyTorch device syntaxes such
    as ``xpu`` remain usable.
    """
    name = (name or "").strip().lower()
    if not name:
        return torch.device("cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "gpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        else:
            _warn_if_cuda_unavailable_but_nvidia_visible()
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("cuda"):
        if not torch.cuda.is_available():
            _warn_if_cuda_unavailable_but_nvidia_visible()
            raise ValueError(f"Requested device '{name}' but CUDA is not available.")
        return torch.device(name)
    if name.startswith("mps"):
        if not torch.backends.mps.is_available():
            raise ValueError("Requested device 'mps' but MPS is not available.")
        return torch.device(name)
    try:
        return torch.device(name)
    except (TypeError, RuntimeError, ValueError) as e:
        raise ValueError(f"Unknown device override '{name}'.") from e

@lru_cache(maxsize=1)
def _visible_nvidia_gpu_present():
    """Best-effort check for a process-visible NVIDIA GPU on non-macOS hosts.

    Inspects ``CUDA_VISIBLE_DEVICES`` (returns False for ``-1`` /
    ``none``), checks for ``/dev/nvidia*`` device nodes, and falls
    back to ``nvidia-smi -L``. Cached so the probe runs at most once.
    """
    if platform.system() == "Darwin":
        return False

    hidden = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip().lower()
    if hidden in {"-1", "none"}:
        return False

    for path in ("/dev/nvidiactl", "/dev/nvidia0", "/proc/driver/nvidia/version"):
        if os.path.exists(path):
            return True

    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False

    try:
        result = subprocess.run(
            [nvidia_smi, "-L"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except Exception:
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


@lru_cache(maxsize=1)
def _warn_if_cuda_unavailable_but_nvidia_visible():
    """Warn once when an NVIDIA GPU appears visible but PyTorch CUDA is unavailable.

    Diagnoses the common "PyTorch built without CUDA, falling back to
    CPU silently" trap. ``@lru_cache`` ensures only one warning fires
    per process even if multiple device resolves attempt it.
    """
    if platform.system() == "Darwin" or torch.cuda.is_available():
        return
    if _visible_nvidia_gpu_present():
        warnings.warn(
            "NVIDIA GPU detected, but torch.cuda.is_available() is False. "
            "Falling back to CPU. Check that this environment has CUDA-enabled "
            "PyTorch and compatible NVIDIA drivers.",
            RuntimeWarning,
            stacklevel=2,
        )


def auto_device():
    """Select the runtime device using the same policy as resolve_device().

    Honors ``BASICMODEL_DEVICE`` when set; otherwise falls back to the
    'gpu' alias (cuda > mps > cpu). Returns a DeviceHandle so callers
    can ``.optimized()`` on the result.
    """
    override = os.environ.get("BASICMODEL_DEVICE", "").strip().lower()
    if os.environ.get("MODEL_COMPILE", "").strip().lower() == "mlx":
        # The ExecuTorch delegate owns Metal. Host staging uses CPU pointers.
        return DeviceHandle("cpu")
    target = override if override else "gpu"
    return DeviceHandle(str(resolve_device(target)))

class _DeviceHolder:
    """Mutable container for the process-wide device.

    ``from util import TheDevice`` imports this holder once.  Call
    ``TheDevice.get()`` to obtain the current ``DeviceHandle``, or pass
    ``TheDevice`` directly where PyTorch expects a device (``__str__``
    delegates to the live value).

    ``init_device()`` updates the held value; all importers see the change
    immediately through ``.get()`` and ``str(TheDevice)``.
    """
    __slots__ = ('_device',)

    def __init__(self, device):
        """Hold the initial device; later changes use ``set``."""
        self._device = device

    def get(self):
        """Return the current DeviceHandle.

        Callers should use this rather than reading ``_device`` so the
        module-level singleton remains the single source of truth.
        """
        return self._device

    def set(self, device):
        """Update the held device.

        Any importer that re-reads ``TheDevice.get()`` will see the
        change immediately; existing references to the prior handle
        are not updated.
        """
        self._device = device

    # Convenience: str(TheDevice) returns the device string so existing
    # code like ``f"Device: {TheDevice}"`` still works.
    def __str__(self):
        """Delegate to the held device's string form."""
        return str(self._device)

    def __repr__(self):
        """Repr including the wrapping holder name."""
        return f"TheDevice({self._device!r})"

    # Delegate DeviceHandle properties for direct access
    @property
    def type(self):
        """Delegate to the held DeviceHandle's ``type``."""
        return self._device.type

    @property
    def index(self):
        """Delegate to the held DeviceHandle's ``index``."""
        return self._device.index

    def optimized(self):
        """Delegate to the held DeviceHandle's ``optimized()``."""
        return self._device.optimized()


# The canonical device for this process.
TheDevice = _DeviceHolder(auto_device())


_DEFAULT_DEVICE_SUSPENDED = 0


def _set_torch_default_device():
    # CPU is already PyTorch's native allocation default. Installing its
    # Python DeviceContext makes Dynamo inline that dispatcher for every
    # tensor operation, including every branch of the bounded inverse walk.
    # Removing that redundant mode keeps CPU allocation identical and leaves
    # accelerator selection explicit when one is requested.
    if _DEFAULT_DEVICE_SUSPENDED > 0 or TheDevice.type == 'cpu':
        torch.set_default_device(None)
    else:
        torch.set_default_device(str(TheDevice.get()))


_set_torch_default_device()


def _mps_autocast_hop_fallthrough():
    """Let every HigherOrderOperator fall through MPS autocast, as it does
    CPU, CUDA and XPU autocast. Returns whether this call installed it.

    PyTorch 2.15's torch._ops._HIGHER_ORDER_OP_DEFAULT_FALLTHROUGH_DISPATCH_KEYS
    lists AutocastCPU, AutocastCUDA, and AutocastXPU, omitting AutocastMPS.
    When FakeTensorProp or AOTAutograd runs under MPS bf16/fp16 autocast,
    any HigherOrderOperator (e.g. while_loop, cond) raises NotImplementedError
    at DispatchKey.AutocastMPS unless registered as a fallthrough. An eager
    ``torch.while_loop``/``torch.cond`` compiles itself
    (``_hop_compile_and_call``) even when ``compile()`` is skipped, so this is
    installed at import, not only when the model is compiled."""
    import torch._ops as _torch_ops
    _mps_ac_key = getattr(torch._C.DispatchKey, "AutocastMPS", None)
    if _mps_ac_key is None or getattr(_torch_ops, "_basicmodel_mps_autocast_hop_patch", False):
        return False
    _default_keys = getattr(_torch_ops, "_HIGHER_ORDER_OP_DEFAULT_FALLTHROUGH_DISPATCH_KEYS", None)
    if isinstance(_default_keys, list) and _mps_ac_key not in _default_keys:
        _default_keys.append(_mps_ac_key)
    for _hop in list(getattr(_torch_ops, "_higher_order_ops", {}).values()):
        if (_mps_ac_key not in getattr(_hop, "py_kernels", ())
                and _hop.non_fallthrough_keys.has(_mps_ac_key)):
            _hop.fallthrough(_mps_ac_key)
    _torch_ops._basicmodel_mps_autocast_hop_patch = True
    return True


if torch.backends.mps.is_available():
    _mps_autocast_hop_fallthrough()


@contextmanager
def suspend_default_device():
    """Run runtime tensor execution without PyTorch's Python DeviceContext mode.

    Eliminates ~290k/step Python ``__torch_function__`` dispatches on MPS and
    CUDA while preserving default-device allocation during model construction.
    Set ``BASICMODEL_KEEP_DEFAULT_DEVICE=1`` to disable.
    """
    if os.environ.get("BASICMODEL_KEEP_DEFAULT_DEVICE", "0").strip().lower() in ("1", "true", "yes", "on"):
        yield
        return
    global _DEFAULT_DEVICE_SUSPENDED
    _DEFAULT_DEVICE_SUSPENDED += 1
    if _DEFAULT_DEVICE_SUSPENDED == 1 and TheDevice.type != 'cpu':
        torch.set_default_device(None)
    try:
        yield
    finally:
        _DEFAULT_DEVICE_SUSPENDED -= 1
        if _DEFAULT_DEVICE_SUSPENDED == 0:
            _set_torch_default_device()


def init_device(device=None):
    """Override the process-wide device.  None re-runs auto-detection.

    Updates both the ``TheDevice`` holder and PyTorch's default device
    so subsequent tensor constructors land on the right backend.
    """
    TheDevice.set(auto_device() if device is None else DeviceHandle(str(device)))
    _set_torch_default_device()


def buffer(*size, **kwargs):
    """Allocate a zero tensor on TheDevice.  Accepts the same args as torch.zeros.

    Saves boilerplate at every call site that wants a scratch tensor
    on the active device without repeating ``device=TheDevice.get()``.
    """
    return torch.zeros(*size, **kwargs, device=TheDevice.get())


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

_PARSE_WORD_RE     = re.compile(r'[a-zA-Z]+|[0-9]|[^a-zA-Z0-9\s]|\s')
_PARSE_SENTENCE_END_RE = re.compile(r'[.!?]+|\r?\n+')
_SENTENCE_CLOSERS = frozenset("\"')]}»”’")
_SENTENCE_ABBREVIATIONS = frozenset({
    "co", "corp", "dr", "e.g", "etc", "fig", "i.e", "inc", "jr",
    "ltd", "mr", "mrs", "ms", "no", "prof", "sr", "st", "u.k",
    "u.s", "vs",
})
_SENTENCE_TITLE_ABBREVIATIONS = frozenset({
    "dr", "mr", "mrs", "ms", "prof", "sr", "st",
})
_SENTENCE_DOTTED_NAME_ABBREVIATIONS = frozenset({"u.k", "u.s"})


def _sentence_chunks(text):
    """Yield ``(surface, char_start)`` for conservative sentence boundaries.

    A period is a boundary only when it is followed (after closing quotes or
    brackets) by whitespace/end-of-input and is not part of a decimal,
    abbreviation, initial, or dotted acronym. This avoids the old FineWeb
    failure where ``(i.e., ... etc.).`` became ``"i."``, ``"e."``, a
    fragment, and the zero-word pseudo-sentence ``")."``.
    """
    start = 0
    for match in _PARSE_SENTENCE_END_RE.finditer(text):
        punct_start, punct_end = match.span()
        terminal = match.group()
        if terminal.startswith(("\r", "\n")):
            # FineWeb newlines are structural paragraph/list boundaries. The
            # old punctuation-only splitter fused headings, table rows, and
            # bullet items into several-hundred-word pseudo-sentences.
            raw = text[start:punct_start]
            stripped = raw.strip()
            if stripped and any(char.isalnum() for char in stripped):
                leading = len(raw) - len(raw.lstrip())
                yield stripped, start + leading
            start = punct_end
            continue
        # Internal punctuation (decimal/domain/abbreviation component) cannot
        # end a sentence without an intervening whitespace boundary.
        if punct_end < len(text) and not text[punct_end].isspace() \
                and text[punct_end] not in _SENTENCE_CLOSERS:
            continue

        end = punct_end
        while end < len(text) and text[end] in _SENTENCE_CLOSERS:
            end += 1
        if end < len(text) and not text[end].isspace():
            continue

        if terminal == ".":
            # Decimal point: the no-whitespace rule above handles the usual
            # ``3.14`` form; keep this explicit for separated source quirks.
            before = text[punct_start - 1] if punct_start > 0 else ""
            after = text[punct_end] if punct_end < len(text) else ""
            if before.isdigit() and after.isdigit():
                continue

            prefix = text[start:punct_start]
            token_match = re.search(
                r"([A-Za-z]+(?:\.[A-Za-z]+)*)$", prefix)
            token = token_match.group(1).lower() if token_match else ""
            dotted_initials = (
                "." in token
                and all(len(piece) == 1 for piece in token.split(".")))
            next_nonspace = end
            while (next_nonspace < len(text)
                   and text[next_nonspace].isspace()):
                next_nonspace += 1
            followed_by_name = (
                next_nonspace < len(text)
                and text[next_nonspace].isupper())
            followed_by_lower = (
                next_nonspace < len(text)
                and text[next_nonspace].islower())
            if (token in _SENTENCE_TITLE_ABBREVIATIONS
                    or token in {"e.g", "i.e"}
                    or (token in _SENTENCE_ABBREVIATIONS
                        and followed_by_lower)
                    or (dotted_initials
                        and (followed_by_lower
                             or token
                             in _SENTENCE_DOTTED_NAME_ABBREVIATIONS))
                    or (len(token) == 1 and followed_by_name)):
                continue

        raw = text[start:end]
        stripped = raw.strip()
        if stripped and any(char.isalnum() for char in stripped):
            leading = len(raw) - len(raw.lstrip())
            yield stripped, start + leading
        start = end

    raw = text[start:]
    stripped = raw.strip()
    if stripped and any(char.isalnum() for char in stripped):
        leading = len(raw) - len(raw.lstrip())
        yield stripped, start + leading


def parse(data, lex="words"):
    """Tokenize *data* at the granularity given by *lex*.

    Modes:
        "bytes"     -- one token per input byte (``chr(byte)``, offset).
                       Operates on raw bytes / byte tensors directly so
                       there is no UTF-8 decode/encode round-trip --
                       tokenizing N input bytes always returns exactly
                       N tokens. (The legacy decode-then-encode path
                       could expand the byte count when the input
                       contained invalid UTF-8 sequences -- a cursor
                       slab cut mid-multi-byte produces a U+FFFD
                       replacement that re-encodes to 3 bytes, so
                       1023 raw bytes could become 1028 tokens.)
        "words"     -- regex words / punctuation / whitespace runs.
        "sentences" -- split at [.!?]; trailing non-terminated text
                       becomes a final token.

    Returns a list of ``(token_text, byte_start)`` tuples in every mode.
    Byte offsets cover the original string contiguously (words mode) or
    point to the sentence's first non-whitespace character (sentences mode).
    """
    if lex in ("bytes", "byte"):
        # Direct byte path: avoid str round-trip so the token count
        # equals the input byte count exactly.
        if torch.is_tensor(data):
            raw = bytes(data.to(torch.uint8).flatten().tolist())
        elif isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytes(data)
        elif isinstance(data, str):
            raw = data.encode('utf-8')
        else:
            raw = bytes(data)
        return [(chr(b), i) for i, b in enumerate(raw)]

    if isinstance(data, bytes):
        text = data.decode('utf-8', errors='replace')
    elif isinstance(data, str):
        text = data
    else:
        text = str(data)

    if lex in ("sentences", "sentence"):
        spans = []
        for stripped, char_start in _sentence_chunks(text):
            byte_start = len(text[:char_start].encode('utf-8'))
            spans.append((stripped, byte_start))
        return spans

    if lex in ("words", "word"):
        spans = []
        byte_pos = 0
        for m in _PARSE_WORD_RE.finditer(text):
            tok = m.group()
            spans.append((tok, byte_pos))
            byte_pos += len(tok.encode('utf-8'))
        return spans

    raise ValueError(
        f"parse(): unknown lex mode {lex!r}; "
        f"expected one of 'bytes', 'words', 'sentences'."
    )


# ---------------------------------------------------------------------------
# Compilation backend management
# ---------------------------------------------------------------------------

_COMPILE_BACKENDS = ("inductor", "eager", "aot_eager")
_COMPILE_OFF      = frozenset({"none", "off", "false", "0", "no"})

def auto_compile_backend(*, no_backprop=False):
    """Select the compilation backend from MODEL_COMPILE env var.

    Recognised values (case-insensitive):
      none / off / false / 0 / no  -> skip compilation entirely (return "none")
      inductor                     -> force torch.compile(backend='inductor')
      eager                        -> force torch.compile(backend='eager')
      aot_eager                    -> force torch.compile(backend='aot_eager')
      auto                         -> try inductor -> eager -> aot_eager
      (empty / unset)              -> "auto"
    """
    override = os.environ.get("MODEL_COMPILE", "").strip().lower()
    if not override:
        # Default backend by device. The inductor -> Metal (MPS) backend has an
        # upstream codegen bug: a multi-dim reduction emits an undeclared
        # ``r0_0`` index, so MM_20M / MM_xor hard-fail to compile on MPS
        # (program_source: "use of undeclared identifier 'r0_0'"). Use the GPU
        # EAGERLY there (torch.compile backend='eager' -- dynamo, no inductor)
        # until PyTorch fixes inductor-MPS. CUDA / CPU keep the inductor "auto"
        # path. Override explicitly with MODEL_COMPILE=inductor to force it.
        try:
            _dev = str(resolve_device(
                os.environ.get("BASICMODEL_DEVICE", "").strip().lower() or "gpu"))
        except Exception:
            _dev = "cpu"
        if _dev.startswith("mps"):
            return "inductor" if no_backprop else "eager"
        return "auto"
    # Dedicated training runtimes own the compilation boundary.
    if override in ("mlx", "mlx-native", "mlx-brick", "inductor-round", "inductor-brick"):
        return "none"
    if override in _COMPILE_OFF:
        return "none"
    if override == "auto":
        return "auto"
    if override in _COMPILE_BACKENDS:
        return override
    raise ValueError(
        f"Unknown MODEL_COMPILE value '{override}'. "
        f"Valid values: none, auto, {', '.join(_COMPILE_BACKENDS)}"
    )

# The canonical compilation backend for this process.
TheCompileBackend = auto_compile_backend()
_backend_explicit = False


def model_backend(model):
    """Resolve the MPS default after XML parsing, respecting explicit overrides."""
    if (getattr(model, 'no_backprop', False) and TheCompileBackend == 'eager'
            and not _backend_explicit and not os.getenv('MODEL_COMPILE', '').strip()):
        return auto_compile_backend(no_backprop=True)
    return TheCompileBackend


def init_compile_backend(backend=None):
    """Override the process-wide compilation backend.  None re-runs auto-detection.

    Mutates the module-level ``TheCompileBackend`` global. Subsequent
    calls to ``compile()`` use the new value.
    """
    global TheCompileBackend, _backend_explicit
    _backend_explicit = backend is not None
    TheCompileBackend = auto_compile_backend() if backend is None else backend


_COMPILE_MODES = (
    "default",
    "reduce-overhead",
    "max-autotune",
    "max-autotune-no-cudagraphs",
)


def _torch_version_at_least(major, minor):
    """Return whether the running torch release is at least ``major.minor``."""
    match = re.match(r"^\s*(\d+)\.(\d+)", str(torch.__version__))
    if match is None:
        return False
    return tuple(map(int, match.groups())) >= (int(major), int(minor))


def _effective_compile_mode(mode, device):
    """Return the backend mode that is meaningful on ``device``.

    CUDA-graph-bearing modes are CUDA policies, not generic GPU policies.
    PyTorch 2.12/2.13 nevertheless let ``triton.cudagraphs=True`` perturb MPS
    lowering.  For the differentiated ``torch.while_loop`` sentence graph
    that moves the reverse-loop condition from a CPU comparison to a
    one-thread Metal comparison followed by an MPS-to-host scalar read.  Metal
    then reproducibly crashes while releasing that command buffer
    (``MTLResourceListChunkFreeEntries``).

    PyTorch 2.14 fixes the failing scheduler/runtime path: the complete W=512
    training graph runs with raw ``max-autotune``, reports one graph and no
    recompiles, and correctly skips actual CUDAGraph capture on MPS.  Retain
    the compatibility downgrade only for pre-2.14 MPS builds.  Real CUDA and
    2.14+ MPS retain the requested mode unchanged.
    """
    mode = str(mode)
    device_type = (
        device.type if isinstance(device, torch.device)
        else str(device).split(":", 1)[0].lower()
    )
    if device_type == "mps" and not _torch_version_at_least(2, 14):
        if mode == "max-autotune":
            return "max-autotune-no-cudagraphs"
        if mode == "reduce-overhead":
            return "default"
    return mode


def auto_compile_mode():
    """Select torch.compile mode from ``MODEL_COMPILE_MODE`` env var.

    Recognised values (case-insensitive):
      default          -> Inductor kernel fusion only.
      reduce-overhead  -> Inductor + CUDAGraphs.
      max-autotune     -> Inductor + CUDAGraphs + autotune.
      max-autotune-no-cudagraphs
                       -> autotune without CUDAGraphs.
      (empty / unset)  -> "max-autotune"; "default" on MPS before torch 2.14.

    The non-MPS default is ``max-autotune`` -- empirical winner on the GB10
    training bench (basicmodel/bin/bench_compile.py, MM_20M_legacy.xml,
    bf16 + trie BPE, training pass, --batches 8 each):

        eager                       mean=39.5s   min=22.5s  max=71.0s
        default                     mean=99.6s   min=24.3s  max=165.0s
        max-autotune-no-cudagraphs  mean=94.3s   min=24.0s  max=204.7s
        reduce-overhead             mean=32.4s   min=23.3s  max=59.6s
        max-autotune                mean=30.9s   min=24.9s  max=42.0s   <-- winner

    Earlier results from the test-pass bench (forward only, fp32, no
    trie) had ``max-autotune-no-cudagraphs`` as the winner because
    CUDAGraph capture of the per-shape diversity was a wall-clock
    sink. Under training (forward + backward + step) with trie BPE
    and bf16, the picture inverted: ``max-autotune`` and
    ``reduce-overhead`` (the CUDAGraph-bearing modes) now beat both
    the no-cudagraphs autotune and eager, with much smaller tails
    (max-autotune max=42s vs no-cudagraphs max=204s). Re-bench when
    architecture changes meaningfully (new spaces, subsymbolicOrder,
    N-halving width) since shape diversity drives the trade-off.
    """
    override = os.environ.get("MODEL_COMPILE_MODE", "").strip().lower()
    if not override:
        # Before PyTorch 2.14 the complete higher-order word loop's
        # max-autotune backward could crash inside Metal's completion-queue
        # resource release (EXC_BAD_ACCESS in MTLResourceListChunkFreeEntries),
        # a backend lifetime failure Python cannot catch, so those MPS builds
        # keep Inductor's default mode. 2.14 fixed that path (see
        # ``_effective_compile_mode``); from there MPS autotunes like CUDA/CPU.
        try:
            _dev = str(resolve_device(
                os.environ.get(
                    "BASICMODEL_DEVICE", "").strip().lower() or "gpu"))
        except Exception:
            _dev = "cpu"
        if _dev.startswith("mps") and not _torch_version_at_least(2, 14):
            return "default"
        return "max-autotune"
    if override in _COMPILE_MODES:
        return override
    raise ValueError(
        f"Unknown MODEL_COMPILE_MODE value '{override}'. "
        f"Valid values: {', '.join(_COMPILE_MODES)}"
    )

# The canonical torch.compile mode for this process.
TheCompileMode = auto_compile_mode()


def init_compile_mode(mode=None):
    """Override the process-wide torch.compile mode. None re-runs env detection.

    Mutates the module-level ``TheCompileMode`` global so subsequent
    ``compile()`` calls pick up the new mode.
    """
    global TheCompileMode
    TheCompileMode = auto_compile_mode() if mode is None else mode


# ---------------------------------------------------------------------------
# Debug mode
# ---------------------------------------------------------------------------
#
# MODEL_DEBUG gates expensive in-training checks (finite-param guards, tensor
# stat dumps).  Two layers of control:
#   1. Python's ``-O`` flag strips ``assert`` statements at bytecode compile
#      time (``__debug__`` becomes False), so asserts used as guards cost
#      nothing in an optimized run.
#   2. The MODEL_DEBUG env var toggles the runtime branches that wrap the
#      asserts (and any side-effecting stat prints, which cannot be expressed
#      as asserts).  MODEL_DEBUG=0 short-circuits before the tensor ops.
# Callers should gate with ``if not MODEL_DEBUG: return`` and then use
# ``assert`` for the actual check so ``-O`` strips the inner work too.

_DEBUG_ON = {"1", "true", "yes", "on"}


def _read_model_debug():
    return os.environ.get("MODEL_DEBUG", "").strip().lower() in _DEBUG_ON


MODEL_DEBUG = _read_model_debug()


def init_model_debug(enabled=None):
    """Override the process-wide debug flag.  None re-reads MODEL_DEBUG.

    Mutates the module-level ``MODEL_DEBUG`` global. Truthy value
    enables expensive in-training stat / finite checks.
    """
    global MODEL_DEBUG
    MODEL_DEBUG = _read_model_debug() if enabled is None else bool(enabled)


# ---------------------------------------------------------------------------
# Model compilation
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _inductor_space_prefixes():
    """Collect path prefixes that need quoting in inductor shell commands.

    Returns absolute, normalized paths containing spaces, sorted longest-
    first so the longer match in ``_rewrite_inductor_cmd_line`` wins
    over a shorter prefix. Cached because the set is process-stable.
    """
    candidates = {
        os.getcwd(),
        sys.prefix,
        sys.exec_prefix,
        sys.base_prefix,
        os.path.dirname(torch.__file__),
    }
    candidates.update(sys.path)
    candidates.update(sysconfig.get_paths().values())

    prefixes = []
    for path in candidates:
        if not path:
            continue
        path = os.path.normpath(os.path.abspath(path))
        if " " not in path:
            continue
        prefixes.append(path)
    return tuple(sorted(set(prefixes), key=len, reverse=True))


def _rewrite_inductor_cmd_line(cmd_line, prefixes=None):
    """Quote known path prefixes so shlex.split keeps them intact.

    Wraps each unquoted occurrence of a known space-bearing prefix in
    double quotes. Defaults ``prefixes`` to ``_inductor_space_prefixes()``.
    """
    if prefixes is None:
        prefixes = _inductor_space_prefixes()
    for prefix in prefixes:
        cmd_line = re.sub(
            rf'(?<!["\']){re.escape(prefix)}(?!["\'])',
            f'"{prefix}"',
            cmd_line,
        )
    return cmd_line


def _patch_inductor_paths():
    """Monkey-patch torch inductor to quote path prefixes containing spaces.

    Wraps ``cpp_builder._run_compile_cmd`` to pre-rewrite the command
    line. Idempotent (sets ``_basicmodel_path_patch``). Silently
    suppresses any patch failure so the import side effect cannot
    break callers that don't compile.
    """
    try:
        from torch._inductor import cpp_builder
        if getattr(cpp_builder, "_basicmodel_path_patch", False):
            return
        _orig = cpp_builder._run_compile_cmd
        prefixes = _inductor_space_prefixes()
        if not prefixes:
            return

        def _patched_run_compile_cmd(cmd_line, cwd):
            return _orig(_rewrite_inductor_cmd_line(cmd_line, prefixes), cwd)

        cpp_builder._run_compile_cmd = _patched_run_compile_cmd
        cpp_builder._basicmodel_path_patch = True
    except Exception:
        pass


def configure_metal_fusion(config, log):
    """Use the model's Metal buffer budget for both training and explicit captures."""
    # Metal caps kernel arguments at 31 buffers, but the inductor MPS
    # scheduler is limit-unaware: a large fusion binds one constant
    # buffer per distinct input, and the MM-scale forward produced
    # kernels with ~118 args ("number of constant buffers exceeds
    # maximum supported (31)", 6 kernels, deterministic — 2026-07-07,
    # fullgraph trace of MM_20M_grammar). ``max_fusion_unique_io_
    # buffers`` is the buffer-count-aware fusion cap (default None =
    # unlimited); 24 leaves headroom for the runtime's own bindings.
    # Verified: 6 failing kernels -> 0; compile completes. Config-level
    # so out-of-process compile workers inherit it.
    if getattr(config, "max_fusion_unique_io_buffers", "absent") is None:
        # Unique-I/O is a PROXY for Metal's 31-buffer kernel-arg cap:
        # big fused reductions add accumulator/temp buffers beyond the
        # unique-I/O count, so wide graphs (the N=64 whole-sentence
        # config) can still overflow at 24 where the N=8 graph fit.
        # BASICMODEL_MPS_IOBUF tunes it down (12 is a safe floor);
        # BASICMODEL_MPS_FUSE additionally caps nodes-per-fusion.
        _iobuf = int(os.environ.get("BASICMODEL_MPS_IOBUF", "24"))
        config.max_fusion_unique_io_buffers = _iobuf
        _fuse = os.environ.get("BASICMODEL_MPS_FUSE")
        if _fuse:
            config.max_fusion_size = int(_fuse)
        # Scalar loss-term chains inline transitively at lowering
        # (34 0-dim reads in one Metal kernel on the N=64 config --
        # over the 31-buffer arg limit; immune to the fusion caps).
        # BASICMODEL_MPS_REALIZE tightens inductor's realization
        # thresholds so long accumulation chains materialize into
        # intermediate buffers (more, smaller kernels).
        _rlz = os.environ.get("BASICMODEL_MPS_REALIZE")
        if _rlz:
            config.realize_acc_reads_threshold = int(_rlz)
            config.realize_reads_threshold = min(
                int(_rlz), config.realize_reads_threshold)
            config.realize_acc_reads_size_threshold = 0
        log(f"MPS: inductor max_fusion_unique_io_buffers={_iobuf}"
             + (f", max_fusion_size={_fuse}" if _fuse else "")
             + " (Metal 31-buffer kernel-arg limit)")


def compile(model, verbose=True, fullgraph=False, backend=None, dynamic=None):
    """Try to torch.compile the model; return the (possibly compiled) model.

    ``fullgraph=True`` is the strict no-graph-break gate: any graph
    break raises instead of silently falling back to eager around it.
    The caller passes it only for the non-grammar forward path (the
    recon-then-eliminate program drove that to 0 breaks); grammar-
    bearing configs pass ``fullgraph=False`` so the
    ``@torch.compiler.disable``'d grammar entry stays a tolerated
    (deferrable) break instead of a hard error.

    Respects ``TheCompileBackend`` (set by ``MODEL_COMPILE`` env var):
      "none" -> skip compilation entirely.
      "auto" -> try inductor -> eager -> aot_eager, return first success.
      <name> -> try only that backend; fall back to uncompiled on failure.

    Respects ``TheCompileMode`` (set by ``MODEL_COMPILE_MODE`` env var):
      "default"         -> Inductor kernel fusion only (no CUDAGraphs).
      "reduce-overhead" -> Inductor + CUDAGraphs; faster runtime, slow compile.
      "max-autotune"    -> Inductor + CUDAGraphs + autotune; slowest compile.

    The device default is ``max-autotune``; MPS builds before torch 2.14 use ``default``.
    Set ``MODEL_COMPILE_MODE`` to override it explicitly. CUDA-graph-bearing
    requests are reduced to their non-CUDAGraph equivalent on MPS; CUDA
    retains the requested mode unchanged. The
    CUDAGraph-bearing modes recompile
    per distinct static shape; for architectures with many shapes
    (N-halving / subsymbolicOrder), wall-clock can be dominated by
    per-shape capture. ``default`` skips that entirely.

    Patches inductor compile commands first when paths contain spaces.
    """
    def _msg(text):
        if verbose:
            print(text)

    if TheCompileBackend == "none":
        _msg("Model compilation skipped (MODEL_COMPILE=none)")
        _msg(f"Debug checks: {'ON (MODEL_DEBUG)' if MODEL_DEBUG else 'OFF'}"
             f"{'' if __debug__ else ' [asserts stripped by -O]'}")
        return model

    _msg(f"Debug checks: {'ON (MODEL_DEBUG)' if MODEL_DEBUG else 'OFF'}"
         f"{'' if __debug__ else ' [asserts stripped by -O]'}")
    _patch_inductor_paths()
    import torch.utils._sympy.functions as _tsf
    if not getattr(_tsf.Identity._eval_evalf, "_basicmodel_identity_evalf_patch", False):
        def _identity_eval_evalf(self, prec):
            return self.args[0]._eval_evalf(prec)
        _identity_eval_evalf._basicmodel_identity_evalf_patch = True
        _tsf.Identity._eval_evalf = _identity_eval_evalf
    # Retained backward donation policy is scoped in CompilerEffects.

    # dynamo specializes (guards on the value of) integer attributes of
    # nn.Modules. The grammar rule-cursor / generation counters
    # (``SyntacticLayer._cursor_compose_gen`` et al.) advance every
    # batch, so each change fails the guard and forces a recompile --
    # the measured ``unique_graphs > 1`` that prevents stable CUDAGraph
    # capture. Treat nn.Module int attributes as dynamic (PyTorch's own
    # recommended remedy for exactly this recompile symptom); the
    # cursor logic is plain Python control flow, not graph structure,
    # so unspecializing it changes no numerics.
    import torch._dynamo as _dyn
    # Dynamo's recompile_limit is per code object (and matching ID-guarded
    # objects); accumulated_recompile_limit separately bounds all instances of
    # that code object. Keep the latter unchanged. Declared initial phases can
    # compile, but CompileGuard rejects guard churn in an already admitted phase.
    _dyn.config.recompile_limit = max(
        64, int(getattr(_dyn.config, "recompile_limit", 0) or 0))
    _dyn.config.allow_unspec_int_on_nn_module = True
    _dyn.config.force_nn_module_property_static_shapes = bool(getattr(backend, "local_learning", False))

    # MPS: Inductor injects a device-side error buffer
    # (``c10::metal::ErrorMessages* error_buf``) into any kernel whose
    # codegen adds the "error" header. A large fusion (the MM-scale 2N×N
    # glue + slot-cascade kernels run past 10k generated Metal lines) can
    # then exceed Metal's hard 31-buffer binding limit and kernel
    # compilation fails with "no 'buffer' resource location available for
    # 'error_buf'" — observed on ``MM_20M_legacy.xml`` (2026-06-11; reproduced
    # 2026-06-19). There are TWO emitters of that header in
    # ``torch/_inductor/codegen/mps.py``:
    #   1. ``check_bounds`` (indirect-LOAD bounds) -- gated by
    #      ``config.assert_indirect_indexing`` via ``generate_assert``.
    #   2. ``device_assert_async`` (``torch._check`` / ``aten._assert_async``,
    #      e.g. the embedding-scatter index validation) -- NOT gated by that
    #      config, so disabling (1) alone still leaves ``error_buf`` (the
    #      pre-2026-06-19 mitigation missed this and MM_20M still failed).
    # Both are runtime SAFETY asserts; dropping them on MPS makes
    # out-of-range / failed-check indices UNCHECKED (the pre-error_buf
    # behavior) but removes the extra buffer argument so the kernel stays
    # within the 31-buffer limit. CUDA / CPU keep their checks (no such
    # binding limit). The class-method no-ops cover the case where the
    # config change does not reach codegen; the config set covers any
    # out-of-process compile worker (config serializes, monkeypatches do
    # not).
    try:
        if str(TheDevice.get()).startswith("mps"):
            import torch._inductor.config as _ind
            _ind.assert_indirect_indexing = False
            from torch._inductor.codegen import mps as _mps_cg
            _mps_cg.MetalKernel.device_assert_async = (
                lambda self, cond, msg: None)
            _mps_cg.MetalKernel.check_bounds = (
                lambda self, expr, size, lower, upper: None)
            # Model assertions must still fire. ATen's Metal assertion reads
            # its scalar predicate on the GPU in a separate kernel, so a
            # large fused producer needs no extra error-buffer binding.
            from torch._inductor import lowering
            assert_op = torch.ops.aten._assert_async.msg
            lower_assert = lowering.lowerings[assert_op]
            if not getattr(lower_assert, '_basicmodel_mps_assert', False):
                metal_assert = lowering.fallback_handler(assert_op, add_to_fallback_set=False)

                def lower_model_assert(condition, message):
                    if condition.get_device().type == 'mps':
                        return metal_assert(condition, message)
                    return lower_assert(condition, message)

                lower_model_assert._basicmodel_mps_assert = True
                lowering.lowerings[assert_op] = lower_model_assert
                # A graph cached under the old lowering omitted these checks.
                torch.compiler.config.cache_key_tag += '/basicmodel-mps-aten-assert'
            _msg("MPS: explicit assertions use native Metal kernels; fused "
                 "index checks disabled for the 31-buffer limit")
            # torch 2.12 inductor-MPS ``DTYPE_TO_METAL`` omits ``uint16``, so
            # any kernel that casts to it (torch's ``arange``/``eye``
            # decomposition picks uint16 for small ranges) hard-fails codegen
            # with ``KeyError: torch.uint16`` in ``mps.py:to_dtype`` -- observed
            # 2026-07-07 on the full-router serial forward once the upstream
            # ``r0_1`` codegen bug (the reason this config used to run eager on
            # MPS) was fixed. ``uint16`` IS a Metal scalar (``ushort``); add the
            # mapping so those kernels codegen. Config-level list so the
            # out-of-process compile worker inherits it too.
            if getattr(torch, "uint16", None) is not None:
                _mps_cg.DTYPE_TO_METAL.setdefault(torch.uint16, "ushort")
                _msg("MPS: inductor DTYPE_TO_METAL patched with uint16->ushort")
            # PyTorch 2.12.1 Metal ``any`` reduction metadata bug: the
            # accumulator is declared with Metal's spelling ``"bool"`` and
            # that STRING is also stored on its CSEVariable as ``.dtype``.
            # A fused boolean consumer (notably ``bitwise_and``) then asks
            # generic dtype propagation to construct ``torch.empty(...,
            # dtype="bool")`` and codegen fails with ``dtype=str``. Preserve
            # the Metal declaration but restore the CSE metadata to the torch
            # dtype supplied to the reducer. The guards make this MPS-only,
            # idempotent, and a no-op once upstream returns torch dtype
            # metadata itself.
            _metal_kernel = _mps_cg.MetalKernel
            _reduce_any = getattr(
                _metal_kernel, "_reduction_nocache", None)
            if (callable(_reduce_any)
                    and not getattr(
                        _reduce_any, "_basicmodel_any_dtype_patch", False)):
                _reduce_any_original = _reduce_any

                def _reduce_any_dtype_patched(
                        self, dtype, src_dtype, reduction_type, value):
                    if reduction_type in ("max", "min") and src_dtype == torch.bool:
                        res_u8 = _reduce_any_original(
                            self, torch.uint8, torch.uint8, reduction_type, value)
                        return self.cse.generate(
                            self.stores, f"static_cast<bool>({res_u8})", dtype=torch.bool)
                    result = _reduce_any_original(
                        self, dtype, src_dtype, reduction_type, value)
                    if (reduction_type == "any"
                            and isinstance(dtype, torch.dtype)
                            and hasattr(result, "dtype")
                            and isinstance(result.dtype, str)):
                        result.dtype = dtype
                    return result

                _reduce_any_dtype_patched._basicmodel_any_dtype_patch = True
                _metal_kernel._reduction_nocache = (
                    _reduce_any_dtype_patched)
                torch.compiler.config.cache_key_tag += '/basicmodel-mps-bool-minmax'
                _msg("MPS: inductor any-reduction dtype metadata patched "
                     "(Metal 'bool' -> torch.bool)")
            _masked_orig = getattr(_mps_cg.MetalOverrides, "masked", None)
            if (callable(_masked_orig)
                    and not getattr(
                        _masked_orig, "_basicmodel_masked_dtype_patch", False)):
                import itertools
                from torch._inductor.codegen.mps import DTYPE_TO_METAL, value_to_metal
                from torch._inductor.loop_body import LoopBodyBlock
                from torch._inductor.utils import IndentedBuffer
                from torch._inductor.virtualized import V

                def _masked_dtype_patched(mask, body, other):
                    other_str = value_to_metal(other)
                    scoped_body = IndentedBuffer()
                    with V.kernel.swap_buffers(scoped_body), scoped_body.indent():
                        V.kernel.cse.iter_buffer_ids = itertools.count()
                        V.kernel.cse.name_prefix += "_scoped"
                        rc = body()
                    decl_dtype = rc.dtype
                    if (decl_dtype == torch.float32
                            and isinstance(body, LoopBodyBlock)):
                        float_ops = {
                            "truediv", "true_divide", "sigmoid", "exp", "exp2",
                            "expm1", "log", "log10", "log1p", "log2", "sqrt",
                            "rsqrt", "sin", "cos", "tan", "sinh", "cosh", "tanh",
                            "asin", "acos", "atan", "erf", "erfc", "lgamma", "pow",
                        }
                        has_float = False
                        has_int64 = False
                        for node in body.graph.nodes:
                            if node.op == "call_method" and node.target == "load":
                                ld_dtype = V.graph.get_dtype(node.args[1])
                                if ld_dtype.is_floating_point:
                                    has_float = True
                                    break
                                if ld_dtype == torch.int64:
                                    has_int64 = True
                            elif node.op == "call_method":
                                tgt = str(node.target)
                                if tgt in float_ops:
                                    has_float = True
                                    break
                                if tgt == "constant" and isinstance(node.args[0], float):
                                    has_float = True
                                    break
                                if tgt in ("to_dtype", "index_expr", "value_expr") and len(node.args) >= 2:
                                    dt = node.args[1]
                                    if isinstance(dt, torch.dtype):
                                        if dt.is_floating_point:
                                            has_float = True
                                            break
                                        if dt == torch.int64:
                                            has_int64 = True
                        if not has_float and has_int64:
                            decl_dtype = torch.int64
                            rc.dtype = torch.int64
                    cache_key = f"{mask}:{scoped_body.getvalue()}:{rc}:{other_str}"
                    var = V.kernel.cse.try_get(cache_key)
                    if not var:
                        var = V.kernel.cse.newvar(dtype=decl_dtype)
                        V.kernel.cse.put(cache_key, var)
                        V.kernel.compute.writelines(
                            [f"{DTYPE_TO_METAL[decl_dtype]} {var};", f"if ({mask}) {{"]
                        )
                        with V.kernel.compute.indent():
                            V.kernel.compute.splice(scoped_body)
                            V.kernel.compute.writeline(
                                f"{var} = static_cast<decltype({var})>({rc});"
                            )
                        V.kernel.compute.writeline(
                            f"}} else {var} = static_cast<decltype({var})>({other_str});"
                        )
                    return var

                _masked_dtype_patched._basicmodel_masked_dtype_patch = True
                _mps_cg.MetalOverrides.masked = staticmethod(_masked_dtype_patched)
                _msg("MPS: inductor masked integer dtype metadata patched "
                     "(prevents float index subscript errors)")
            _sr_lowering = lowering.lowerings.get(torch.ops.aten.scatter_reduce_.two)
            if (callable(_sr_lowering)
                    and not getattr(_sr_lowering, "_basicmodel_mps_contig_patch", False)):
                from torch._inductor import ir as _sr_ir

                def _mps_scatter_reduce_inplace(self, dim, index, src, reduce, *, include_self=True):
                    if (self.get_device().type == "mps"
                            and self.get_dtype() == torch.int64
                            and reduce in ("amin", "amax")):
                        self = _sr_ir.ExternKernel.require_contiguous(self)
                    return _sr_lowering(self, dim, index, src, reduce, include_self=include_self)

                def _mps_scatter_reduce(x, dim, index, src, reduction_type, **kwargs):
                    return _mps_scatter_reduce_inplace(
                        lowering.clone(x), dim, index, src, reduction_type, **kwargs)

                _mps_scatter_reduce_inplace._basicmodel_mps_contig_patch = True
                _mps_scatter_reduce._basicmodel_mps_contig_patch = True
                lowering.lowerings[torch.ops.aten.scatter_reduce_.two] = _mps_scatter_reduce_inplace
                lowering.lowerings[torch.ops.aten.scatter_reduce.two] = _mps_scatter_reduce
                torch.compiler.config.cache_key_tag += '/basicmodel-mps-sr-contig'
                _msg("MPS: int64 scatter_reduce_(amin/amax) lowering enforces contiguous self")
            import torch._functorch._aot_autograd.runtime_wrappers as _aot_rw
            import torch._functorch._aot_autograd.graph_compile as _aot_gc
            if not getattr(_aot_rw.make_runtime_safe, "_basicmodel_none_tangent_patch", False):
                _orig_make_runtime_safe = _aot_rw.make_runtime_safe
                _orig_codegen_bw_prologue = _aot_rw._codegen_backward_prologue

                def _make_runtime_safe_patched(fw_metadata, maybe_subclass_meta):
                    specs = []
                    for t in getattr(fw_metadata, "traced_tangents", ()):
                        if isinstance(t, torch.Tensor):
                            shape = tuple(int(s) if isinstance(s, int) else None for s in t.shape)
                            specs.append((shape, t.dtype, t.device))
                        else:
                            specs.append(None)
                    fw_metadata._basicmodel_tangent_specs = specs
                    return _orig_make_runtime_safe(fw_metadata, maybe_subclass_meta)

                def _codegen_bw_prologue_patched(fw_metadata, maybe_subclass_meta, codegen_unwrap_fn):
                    prologue_fn = _orig_codegen_bw_prologue(
                        fw_metadata, maybe_subclass_meta, codegen_unwrap_fn)
                    specs = getattr(fw_metadata, "_basicmodel_tangent_specs", None)
                    if not specs or maybe_subclass_meta is not None:
                        return prologue_fn

                    def _prologue_materialize_none(
                            ctx_saved_tensors, ctx_symints, ctx_opaque_objects, flat_args):
                        all_args = prologue_fn(
                            ctx_saved_tensors, ctx_symints, ctx_opaque_objects, flat_args)
                        ts = len(ctx_symints) + len(ctx_saved_tensors) + len(ctx_opaque_objects)
                        for j, spec in enumerate(specs):
                            idx = ts + j
                            if idx < len(all_args) and all_args[idx] is None and spec is not None:
                                shape, dtype, dev = spec
                                if all(s is not None for s in shape):
                                    all_args[idx] = torch.zeros(shape, dtype=dtype, device=dev)
                        return all_args

                    return _prologue_materialize_none

                _make_runtime_safe_patched._basicmodel_none_tangent_patch = True
                _codegen_bw_prologue_patched._basicmodel_none_tangent_patch = True
                _aot_rw.make_runtime_safe = _make_runtime_safe_patched
                _aot_gc.make_runtime_safe = _make_runtime_safe_patched
                _aot_rw._codegen_backward_prologue = _codegen_bw_prologue_patched
                _msg("MPS: AOTAutograd backward prologue materializes None tangents as zeros")
            if _mps_autocast_hop_fallthrough():
                _msg("MPS: HigherOrderOperator AutocastMPS fallthrough enabled (matches AutocastCPU/CUDA)")
            # A carried zero-width metadata tensor in the real W=512
            # while-loop reaches Inductor's read-realization heuristic. In
            # PyTorch 2.12.1 the heuristic divides total read size by the
            # largest dependency size without handling the legitimate
            # all-zero case (0 / 0). Such a dependency has no storage work to
            # realize, so preserve the stock decision everywhere else and
            # return False only for that upstream ZeroDivisionError.
            from torch._inductor import ir as _inductor_ir
            _enough_reads = getattr(
                _inductor_ir.StorageBox,
                "has_accumulated_enough_reads_by_size", None)
            if (callable(_enough_reads)
                    and not getattr(
                        _enough_reads,
                        "_basicmodel_zero_read_patch", False)):
                _enough_reads_original = _enough_reads

                def _enough_reads_without_zero_division(self, threshold):
                    try:
                        return _enough_reads_original(self, threshold)
                    except ZeroDivisionError:
                        return False

                _enough_reads_without_zero_division._basicmodel_zero_read_patch = True
                _inductor_ir.StorageBox.has_accumulated_enough_reads_by_size = (
                    _enough_reads_without_zero_division)
                _msg("MPS: zero-size while-loop dependencies excluded from "
                     "Inductor read-realization ratio")
            # A full W=16 recurrence accumulates a shared scalar bias
            # gradient once for each of its 16 word ticks (two linear uses per
            # tick).  Inductor represents that as one generated Metal kernel
            # with 32 constant scalar inputs.  Metal permits only 31 buffers,
            # and neither the normal fusion nor realization limits split this
            # post-AOT scalar accumulation.  Do not broaden the fallback to
            # arbitrary kernels: recognize only a one-output, >31-input,
            # scalar ``in_ptrN[0]`` sum and emit its call as normal MPS
            # stack/sum/copy operations in the generated Python wrapper.  The
            # W-loop remains one fullgraph=True Inductor callable; this is
            # merely a backend-safe lowering for an otherwise unrepresentable
            # scalar-gradient kernel.
            _scheduling = _mps_cg.MetalScheduling
            # PyTorch 2.12.1 gives each MPS scheduler instance its own
            # ``generated_kernel_N`` counter. Higher-order operators create
            # one scheduler for the parent graph and additional schedulers
            # for their subgraphs, so ``torch.while_loop`` emits several
            # different kernels all named ``generated_kernel_0`` into the
            # same Python wrapper/Metal library. Besides making the batched
            # Metal source fail to compile with a duplicate mangled name,
            # the repeated Python global would make every subgraph call the
            # final kernel assigned to that name.
            #
            # SubgraphPythonWrapperCodegen.next_kernel_suffix() already
            # delegates to the root wrapper specifically to prevent kernel
            # clashes. Seed MPS's local counter from that shared allocator
            # for each new source. This preserves deterministic cache keys
            # while making parent, condition, and body kernels unique.
            _define_kernel_names = getattr(
                _scheduling, "define_kernel", None)
            if (callable(_define_kernel_names)
                    and not getattr(
                        _define_kernel_names,
                        "_basicmodel_subgraph_name_patch", False)):
                _define_kernel_names_original = _define_kernel_names

                def _define_kernel_subgraph_names_patched(
                        scheduler, src_code, node_schedule, kernel):
                    from torch._inductor.virtualized import V
                    wrapper = V.graph.wrapper_code
                    if (not V.graph.cpp_wrapper
                            and src_code not in wrapper.src_to_kernel):
                        scheduler._kernel_fn_counter = int(
                            wrapper.next_kernel_suffix())
                    return _define_kernel_names_original(
                        scheduler, src_code, node_schedule, kernel)

                _define_kernel_subgraph_names_patched._basicmodel_subgraph_name_patch = True
                _scheduling.define_kernel = (
                    _define_kernel_subgraph_names_patched)
                _msg("MPS: inductor subgraph Metal kernel names allocated "
                     "from the shared wrapper (torch.while_loop)")

            # The autograd implementation of ``torch.while_loop`` indexes its
            # saved-tensor tape with the runtime trip count. Those views have
            # an unbacked symbolic storage offset. The post-grad add+mm ->
            # addmm pattern in PyTorch 2.12.1 tries to re-create every matched
            # FakeTensor in the enclosing fake mode; doing that compares the
            # symbolic offset to zero and raises GuardOnDataDependentSymNode.
            # Both directions of the optional rewrite touch FakeTensor
            # metadata: add+mm -> addmm and addmm -> pointwise add+mm. Skip
            # only those matches when any node contains an unbacked symbol.
            # Ordinary (statically addressed) addmm matches, and every other
            # post-grad optimization, remain enabled.
            try:
                from torch._inductor.fx_passes import post_grad as _post_grad
                from torch.fx.experimental.symbolic_shapes import (
                    has_free_unbacked_symbols as _has_unbacked,
                )
                for _pattern_entries in (
                        _post_grad.pass_patterns[2].patterns.values()):
                    for _entry in _pattern_entries:
                        if (getattr(_entry, "handler", None) not in (
                                _post_grad.addmm,
                                _post_grad.unfuse_bias_add_to_pointwise)
                                or getattr(
                                    _entry,
                                    "_basicmodel_unbacked_addmm_patch",
                                    False)):
                            continue
                        _addmm_check_original = _entry.extra_check

                        def _addmm_check_without_unbacked_tape(
                                match,
                                _original=_addmm_check_original):
                            matched_values = torch.utils._pytree.tree_leaves(
                                (match.args, match.kwargs))
                            for node in matched_values:
                                if not isinstance(node, torch.fx.Node):
                                    continue
                                value = node.meta.get("val")
                                if (isinstance(value, torch.Tensor)
                                        and _has_unbacked(value)):
                                    return False
                            return _original(match)

                        _entry.extra_check = (
                            _addmm_check_without_unbacked_tape)
                        _entry._basicmodel_unbacked_addmm_patch = True
                _msg("MPS: unbacked while-loop tape views excluded from "
                     "post-grad addmm fuse/unfuse rewrites")
            except Exception:
                pass

            # The generated reverse of ``torch.while_loop`` carries one
            # accumulated gradient for every differentiable captured input.
            # Metal graph results can expose an aligned physical row stride
            # (for example 1056 for a logical width of 1032), while the
            # one-step reverse graph returns the logical contiguous stride.
            #
            # The generic HOP fake-tensor check rejects that stride-only
            # difference before Inductor sees the loop. Inductor's WhileLoop
            # lowering immediately applies ``require_exact_strides`` to every
            # body output, specifically because an output becomes the next
            # iteration's input. Permit only this MPS stride difference here;
            # shape, dtype, device, quantization, and all other metadata must
            # remain identical, after which the lowerer restores the exact
            # carried layout.
            try:
                import importlib as _importlib
                _while_loop_module = _importlib.import_module(
                    "torch._higher_order_ops.while_loop")
                _check_loop_meta = (
                    _while_loop_module.check_meta_consistency)
                if (callable(_check_loop_meta)
                        and not getattr(
                            _check_loop_meta,
                            "_basicmodel_mps_carry_layout_patch", False)):
                    _check_loop_meta_original = _check_loop_meta

                    def _check_loop_meta_allow_mps_stride(
                            lhs, rhs, lhs_name, rhs_name,
                            include_contiguity=True):
                        try:
                            return _check_loop_meta_original(
                                lhs, rhs, lhs_name, rhs_name,
                                include_contiguity=include_contiguity)
                        except torch._dynamo.exc.UncapturedHigherOrderOpError as exc:
                            # The stock checker has already compared every
                            # pair, including device, and reports one
                            # ``differ in`` line for every failed field. Its
                            # own report is more robust for int/SymInt pairs
                            # than duplicating that private logic here.
                            differences = [
                                line.strip()
                                for line in str(exc).splitlines()
                                if " differ in " in line
                            ]
                            stride_only = (
                                bool(differences)
                                and all(
                                    (" differ in 'stride:" in line
                                     or " differ in 'memory_format:" in line)
                                    for line in differences))
                            differing_indices = [
                                int(match.group(1))
                                for line in differences
                                if (match := re.search(
                                    r"pair\[(\d+)\]", line)) is not None
                            ]
                            mps_only = (
                                len(differing_indices) == len(differences)
                                and all(
                                    isinstance(lhs[index], torch.Tensor)
                                    and isinstance(rhs[index], torch.Tensor)
                                    and lhs[index].device.type == "mps"
                                    and rhs[index].device == lhs[index].device
                                    for index in differing_indices))
                            if stride_only and mps_only:
                                return None
                            raise

                    _check_loop_meta_allow_mps_stride._basicmodel_mps_carry_layout_patch = True
                    _while_loop_module.check_meta_consistency = (
                        _check_loop_meta_allow_mps_stride)
                    _msg("MPS: stride-only reverse while-loop metadata "
                         "differences delegated to Inductor exact-stride "
                         "lowering")
            except Exception:
                pass

            try:
                import importlib as _importlib
                _wl = _importlib.import_module("torch._higher_order_ops.while_loop")
                _wl_utils = _importlib.import_module("torch._higher_order_ops.utils")
                _wl_scan = _importlib.import_module("torch._higher_order_ops.scan")
                _aot = _importlib.import_module("torch._functorch.aot_autograd")
                _pytree = _importlib.import_module("torch.utils._pytree")
                _orig_wl_bw = getattr(_wl.WhileLoopAutogradOp, "backward", None)
                if (callable(_orig_wl_bw)
                        and not getattr(_orig_wl_bw, "_basicmodel_non_grad_mask_patch", False)):

                    def _create_bw_fn_masked(fn, args, grad_masks):
                        dummy_aot_config = _aot.AOTConfig(
                            fw_compiler=None,
                            bw_compiler=None,
                            partition_fn=None,
                            decompositions={},
                            num_params_buffers=0,
                            aot_id=0,
                            keep_inference_input_mutations=False,
                        )
                        n_primals = len(args)
                        bw_fn = _aot.create_joint(
                            _wl_utils.prepare_fw_with_masks_all_requires_grad(fn),
                            aot_config=dummy_aot_config,
                        )

                        def flat_fn(*args_and_grad_outs):
                            primals = args_and_grad_outs[:n_primals]
                            tangents = args_and_grad_outs[n_primals:]
                            fw_outs, grad_args = bw_fn(primals, tangents)
                            if len(args) != len(grad_args):
                                raise AssertionError(
                                    f"Expected {len(args)} grad_args, got {len(grad_args)}"
                                )
                            grad_args = [
                                torch.zeros_like(arg)
                                if need and isinstance(arg, torch.Tensor) and grad is None
                                else (grad if need else None)
                                for grad, arg, need in zip(grad_args, primals, grad_masks)
                            ]
                            return _wl_utils._clone_aliasing_output(args_and_grad_outs, grad_args)

                        return flat_fn

                    def _while_loop_backward_masked(ctx, *grads):
                        carries_tensor_masks = [
                            bool(isinstance(t, torch.Tensor) and t.dtype.is_floating_point)
                            for t in ctx.carries
                        ]
                        add_offset = 4 + len(ctx.carries)
                        additional_inputs_tensor_masks = [
                            bool(
                                isinstance(t, torch.Tensor)
                                and t.dtype.is_floating_point
                                and (t.requires_grad or bool(ctx.needs_input_grad[add_offset + i]))
                            )
                            for i, t in enumerate(ctx.additional_inputs)
                        ]
                        bw_body_fn = _create_bw_fn_masked(
                            ctx.fw_body_fn,
                            ctx.carries + ctx.additional_inputs,
                            [True] * len(ctx.carries) + additional_inputs_tensor_masks,
                        )
                        init_idx = torch.zeros((), dtype=torch.int64)
                        init_grad_carries = tuple(
                            grad.clone(memory_format=torch.contiguous_format)
                            if isinstance(grad, torch.Tensor)
                            else grad
                            for grad in _wl_utils.filter_with_masks(grads, carries_tensor_masks)
                        )
                        init_grad_additional_inputs = tuple(
                            torch.zeros_like(t)
                            for need_keep, t in zip(
                                additional_inputs_tensor_masks, ctx.additional_inputs
                            )
                            if need_keep
                        )
                        fw_carries = [
                            torch.cat([carry.unsqueeze(0), carries[:-1]])
                            for carry, carries in zip(ctx.carries, ctx.fw_outputs)
                        ]
                        for fw_carry, carry in zip(fw_carries, ctx.carries):
                            fw_carry.requires_grad_(carry.requires_grad)

                        _, spec = _pytree.tree_flatten(
                            (
                                init_idx,
                                init_grad_carries,
                                init_grad_additional_inputs,
                                ctx.fw_outputs,
                                ctx.additional_inputs,
                            )
                        )

                        def cond_fn(*flat_args):
                            (
                                idx,
                                grad_carries,
                                grad_additional_inputs,
                                fw_carries_arg,
                                additional_inputs,
                            ) = _pytree.tree_unflatten(flat_args, spec)
                            if not isinstance(fw_carries_arg[0], torch.Tensor):
                                raise AssertionError(
                                    f"expected fw_carries[0] to be torch.Tensor, got {type(fw_carries_arg[0])}"
                                )
                            return idx < fw_carries_arg[0].size(0)

                        def body_fn(*flat_args):
                            (
                                idx,
                                grad_carries,
                                grad_additional_inputs,
                                fw_carries_arg,
                                additional_inputs,
                            ) = _pytree.tree_unflatten(flat_args, spec)
                            reversed_idx = fw_carries_arg[0].size(0) - idx - 1
                            selected_fw_carries = [
                                ckp.select(0, reversed_idx.item()) for ckp in fw_carries_arg
                            ]
                            cur_grad_carries, cur_grad_additional_inputs = _wl_scan.split_into_chunks(
                                bw_body_fn(*selected_fw_carries, *additional_inputs, *grad_carries),
                                [len(ctx.carries), len(ctx.additional_inputs)],
                            )
                            if not all(isinstance(t, torch.Tensor) for t in cur_grad_carries):
                                raise AssertionError(
                                    f"all cur_grad_carries must be tensors, got {[type(t) for t in cur_grad_carries]}"
                                )
                            cur_grad_carries_tensors = _wl_utils.filter_with_masks(
                                cur_grad_carries, carries_tensor_masks
                            )
                            cur_grad_additional_inputs_tensors = _wl_utils.filter_with_masks(
                                cur_grad_additional_inputs, additional_inputs_tensor_masks
                            )
                            return (
                                idx + 1,
                                *cur_grad_carries_tensors,
                                *(
                                    cur_grad + grad
                                    for cur_grad, grad in zip(
                                        cur_grad_additional_inputs_tensors, grad_additional_inputs
                                    )
                                ),
                            )

                        args_single_step_bw = (
                            init_idx,
                            *init_grad_carries,
                            *init_grad_additional_inputs,
                            *fw_carries,
                            *ctx.additional_inputs,
                        )
                        cond_gm = _wl_utils.materialize_as_graph(
                            cond_fn,
                            args_single_step_bw,
                            ctx._fw_include_key_set,
                            ctx._fw_exclude_key_set,
                            force_enable_grad=True,
                        )
                        body_gm = _wl_utils.materialize_as_graph(
                            body_fn,
                            args_single_step_bw,
                            ctx._fw_include_key_set,
                            ctx._fw_exclude_key_set,
                            force_enable_grad=True,
                        )
                        _, final_grad_carries, final_grad_additional_inputs = _wl_scan.split_into_chunks(
                            _wl.while_loop_op(
                                cond_gm,
                                body_gm,
                                (
                                    init_idx,
                                    *init_grad_carries,
                                    *init_grad_additional_inputs,
                                ),
                                (*fw_carries, *ctx.additional_inputs),
                            ),
                            [1, len(init_grad_carries), len(init_grad_additional_inputs)],
                        )
                        return (
                            None,
                            None,
                            None,
                            None,
                            *_wl_utils.fill_none_with_masks(final_grad_carries, carries_tensor_masks),
                            *_wl_utils.fill_none_with_masks(
                                final_grad_additional_inputs, additional_inputs_tensor_masks
                            ),
                        )

                    _while_loop_backward_masked._basicmodel_non_grad_mask_patch = True
                    _wl.WhileLoopAutogradOp.backward = staticmethod(_while_loop_backward_masked)
                    _msg("MPS: while_loop backward skips zero-grad buffers for "
                         "non-differentiable additional_inputs")
            except Exception:
                pass

            _define_kernel = getattr(_scheduling, "define_kernel", None)
            if (callable(_define_kernel)
                    and not getattr(
                        _define_kernel, "_basicmodel_scalar_sum_patch", False)):
                _define_kernel_original = _define_kernel

                def _is_oversized_scalar_sum(src_code):
                    inputs = re.findall(r"constant [^*]+\* in_ptr(\d+),",
                                        src_code)
                    if len(inputs) <= 31:
                        return False
                    if src_code.count("device ") != 1:
                        return False
                    if src_code.count("out_ptr") < 1:
                        return False
                    # All inputs must be scalar element-zero reads, and the
                    # sole result must be a scalar element-zero write.
                    for index in range(len(inputs)):
                        if src_code.count(f"in_ptr{index}[0]") != 1:
                            return False
                    return (src_code.count("[x0]") == 0
                            and re.search(
                                r"out_ptr\d+\[0\] = static_cast<[^>]+>\(tmp\d+\);",
                                src_code) is not None)

                def _define_kernel_scalar_sum_patched(
                        scheduler, src_code, node_schedule, kernel):
                    # The Python wrapper has torch in scope.  C++ wrappers
                    # cannot express this tiny eager MPS fallback, so retain
                    # the stock codegen there (the training path is Python).
                    from torch._inductor.virtualized import V
                    if (not V.graph.cpp_wrapper
                            and _is_oversized_scalar_sum(src_code)):
                        name = (
                            f"basicmodel_mps_scalar_sum_"
                            f"{scheduler._kernel_fn_counter}")
                        scheduler._kernel_fn_counter += 1
                        kernel._basicmodel_mps_scalar_sum = True
                        return name
                    return _define_kernel_original(
                        scheduler, src_code, node_schedule, kernel)

                _define_kernel_scalar_sum_patched._basicmodel_scalar_sum_patch = True
                _scheduling.define_kernel = _define_kernel_scalar_sum_patched

            _call_kernel = getattr(_metal_kernel, "call_kernel", None)
            if (callable(_call_kernel)
                    and not getattr(
                        _call_kernel, "_basicmodel_scalar_sum_patch", False)):
                _call_kernel_original = _call_kernel

                def _call_kernel_scalar_sum_patched(
                        kernel, name, node=None, deallocate_ws=True):
                    if not getattr(kernel, "_basicmodel_mps_scalar_sum", False):
                        return _call_kernel_original(
                            kernel, name, node=node,
                            deallocate_ws=deallocate_ws)
                    from torch._inductor.virtualized import V
                    output_names = [
                        arg for arg in kernel.args.output_buffers.keys()
                        if arg not in kernel.removed_buffers]
                    input_names = [
                        arg for arg in kernel.args.input_buffers.keys()
                        if arg not in kernel.removed_buffers]
                    if len(output_names) != 1 or len(input_names) <= 31:
                        raise RuntimeError(
                            "MPS scalar-sum fallback received an unexpected "
                            "kernel signature")
                    # ``copy_`` preserves Inductor's preallocated output
                    # buffer and stack/sum use ordinary MPS kernels, neither
                    # of which has a 32-buffer argument interface.
                    V.graph.wrapper_code.writeline(
                        f"{output_names[0]}.copy_(torch.stack(("
                        f"{', '.join(input_names)}), dim=0).sum(dim=0))")

                _call_kernel_scalar_sum_patched._basicmodel_scalar_sum_patch = True
                _metal_kernel.call_kernel = _call_kernel_scalar_sum_patched
                _msg("MPS: oversized scalar-gradient sums lowered via "
                     "stack/sum/copy wrapper fallback")
            if not getattr(backend, 'local_learning', False):
                configure_metal_fusion(_ind, _msg)
    except Exception:
        pass

    effective_mode = _effective_compile_mode(TheCompileMode, TheDevice.get())
    if effective_mode != TheCompileMode:
        _msg(
            "MPS: CUDA-graph compile option disabled "
            f"({TheCompileMode} -> {effective_mode}); "
            "real CUDA targets retain the requested mode")

    compile_kwargs = {} if dynamic is None else {'dynamic': dynamic}
    if backend is not None:
        return (torch.compile(model, backend=backend, fullgraph=fullgraph, **compile_kwargs)
                if callable(backend)
                else torch.compile(model, mode=effective_mode, backend=backend, fullgraph=fullgraph, **compile_kwargs))

    from CompileGuard import guarded_compile
    backends = _COMPILE_BACKENDS if TheCompileBackend == "auto" else (TheCompileBackend,)
    for backend in backends:
        try:
            compiled = guarded_compile(
                model, mode=effective_mode, backend=backend,
                fullgraph=fullgraph, **compile_kwargs)
            requested = (
                "" if effective_mode == TheCompileMode
                else f", requested_mode={TheCompileMode}")
            _msg(f"Model compiled ({backend}, mode={effective_mode}"
                 f"{requested}, fullgraph={fullgraph})")
            return compiled
        except Exception as e:
            _msg(
                f"Model compile failed ({backend}, mode={effective_mode}): {e}")

    _msg("Model compilation failed, running eager")
    return model


# ---------------------------------------------------------------------------
# Automatic mixed precision
# ---------------------------------------------------------------------------
#
# MODEL_AMP gates torch.autocast around forward/backward regions.  Default is
# bf16.  Valid values:
#   bf16 (or unset / empty)      -> torch.autocast(dtype=bfloat16), no scaler
#   off / none / false / 0 / no  -> fp32 (no autocast)
#   fp16                         -> torch.autocast(dtype=float16); on CUDA
#                                   a singleton GradScaler is returned
# fp16 on CPU is unsupported by torch and falls back to fp32 with a
# one-shot warning; CUDA and MPS run autocast in fp16 and bf16, with a
# GradScaler for fp16.
# Env var wins; XML <amp> is a checked-in default applied only when the
# env var is unset (see ModelFactory.run for the hydration).

_AMP_MODES = ("off", "fp16", "bf16")
_AMP_OFF   = frozenset({"none", "off", "false", "0", "no"})
_AMP_DEFAULT = "bf16"
_AMP_WARNED = False
_AMP_FIRST_LOGGED = False


def _read_model_amp():
    """Parse ``MODEL_AMP`` env var into a canonical ``'off'``/``'fp16'``/``'bf16'``.

    Defaults to ``'bf16'`` when unset or empty; treats common falsy
    spellings as ``'off'``. Raises ``ValueError`` on an unrecognized value
    so misconfigs surface loudly rather than silently disabling autocast.
    """
    raw = os.environ.get("MODEL_AMP", "").strip().lower()
    if not raw:
        return _AMP_DEFAULT
    if raw in _AMP_OFF:
        return "off"
    if raw in _AMP_MODES:
        return raw
    raise ValueError(
        f"Unknown MODEL_AMP value {raw!r}. "
        f"Valid values: off, {', '.join(m for m in _AMP_MODES if m != 'off')}"
    )


MODEL_AMP = _read_model_amp()
TheAmpScaler = None  # lazily constructed on first fp16+cuda call


def init_model_amp(mode=None):
    """Override the process-wide AMP mode.  None re-reads MODEL_AMP.

    Resets the GradScaler singleton and the one-shot warning / log
    flags so the next ``amp_context()`` call reports the new mode.
    """
    global MODEL_AMP, TheAmpScaler, _AMP_WARNED, _AMP_FIRST_LOGGED
    MODEL_AMP = _read_model_amp() if mode is None else mode
    TheAmpScaler = None
    _AMP_WARNED = False
    _AMP_FIRST_LOGGED = False


def autocast_compute_dtype(device, fallback=None):
    """Return the dtype that torch.autocast would coerce ops to for
    ``device``, or ``fallback`` (default: float32) when autocast is off.

    Use this to allocate intermediate buffers (e.g. CKY chart score /
    vector tensors) so subsequent in-place writes from autocast-promoted
    ops don't hit a destination/source dtype mismatch.

    PyTorch's autocast only promotes the *output* of ops it tracks; pre-
    allocated buffers keep their original dtype, so ``empty_score =
    torch.full(..., dtype=data.dtype)`` followed by ``empty_score[...] =
    nn.Linear(data)`` raises when autocast is on (linear emits bf16, the
    buffer is fp32). This helper picks the right buffer dtype up front.
    """
    if fallback is None:
        fallback = torch.float32
    try:
        dev_type = device.type if hasattr(device, 'type') else str(device)
    except Exception:
        dev_type = "cpu"
    # PyTorch 2.4+ unified API. Handles all device types ('cpu',
    # 'cuda', 'mps', etc.) — the older per-device APIs
    # (``is_autocast_cpu_enabled`` / ``get_autocast_cpu_dtype``) are
    # deprecated in current PyTorch and have been dropped here.
    try:
        if torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
    except (TypeError, AttributeError):
        pass
    return fallback


def witness_dtype():
    """Keep compact witnesses except for explicit full-precision MLX pages."""
    if os.getenv("MODEL_COMPILE", "").lower() == "mlx" and MODEL_AMP == "off":
        return torch.float32
    return torch.bfloat16


def amp_context(*, scaler=True):
    """Return ``(autocast_cm, scaler)`` for the current MODEL_AMP setting.

    The context manager is a fresh instance each call (autocast CMs are
    single-use).  The scaler is a process-wide singleton so optimizer
    step/update bookkeeping stays consistent across batches.

    Prints a one-shot status line on the first call so the operator can
    confirm at a glance which path engaged (active / off / CPU fp16
    fallback). Re-armed by ``init_model_amp``.
    """
    global TheAmpScaler, _AMP_WARNED, _AMP_FIRST_LOGGED
    mode = MODEL_AMP
    if mode == "off":
        if not _AMP_FIRST_LOGGED:
            print("[AMP] off (fp32, MODEL_AMP=off)")
            _AMP_FIRST_LOGGED = True
        return nullcontext(), None
    dev = TheDevice.type  # "cpu" | "cuda" | "mps" (ROCm exposes "cuda")
    if dev == "cpu" and mode == "fp16":
        if not _AMP_WARNED:
            print("MODEL_AMP=fp16 unsupported on CPU; running fp32.")
            _AMP_WARNED = True
        if not _AMP_FIRST_LOGGED:
            print("[AMP] fp16 requested but disabled on CPU -> fp32")
            _AMP_FIRST_LOGGED = True
        return nullcontext(), None
    dtype = torch.float16 if mode == "fp16" else torch.bfloat16
    cm = torch.autocast(device_type=dev, dtype=dtype)
    if not _AMP_FIRST_LOGGED:
        print(f"[AMP] {mode} active on {dev} (autocast dtype={dtype})")
        _AMP_FIRST_LOGGED = True
    if scaler and mode == "fp16" and dev in ("cuda", "mps"):
        if TheAmpScaler is None:
            TheAmpScaler = torch.amp.GradScaler(dev)
        return cm, TheAmpScaler
    return cm, None


# ---------------------------------------------------------------------------
# Message sink
# ---------------------------------------------------------------------------

class Message():
    """Tiny callable wrapper so legacy code can swap out message sinks later.

    Always emits ``\\r\\n`` so output renders correctly both locally and when
    streamed over SSH with a pseudo-terminal (``ssh -t``).  ``flush=True``
    so progress is visible under shell redirect / nohup / log files (which
    block-buffer stdout by default and would otherwise hide progress until
    a 4-8 KB block fills).
    """
    def __call__(self, txt, newline="\r\n"):
        """Emit ``txt`` with a CRLF terminator, flushed for live logs."""
        print(txt, end=newline, flush=True)

TheMessage = Message()

# ---------------------------------------------------------------------------
# XML configuration
# ---------------------------------------------------------------------------

_MISSING = object()   # sentinel for required config lookups


class XMLConfig:
    """Centralized XML configuration store.

    Holds a merged dict parsed from one or more XML files.
    Supports dot-path access, section-scoped lookups, and
    reload/overlay for multi-file config inheritance.

    ``get()`` raises ``KeyError`` when the path is absent and no
    *default* is supplied -- so missing configuration is surfaced
    immediately rather than propagating ``None`` through the system.
    """

    def __init__(self, path=None, defaults_path=None):
        """Build an empty config; optionally seed from defaults and overlay path.

        ``defaults_path`` populates the base; ``path`` is overlay-merged
        on top. ``_requirements`` collects the keys callers declare as
        required so misconfigs raise rather than return None.
        """
        self._data = {}
        self._sources = []
        self._requirements = []
        if defaults_path:
            self.load(defaults_path)
        if path:
            self.overlay(path)

    # --- Loading ---

    def load(self, path):
        """Parse an XML file, replacing current data.

        Resets ``_sources`` to ``[path]``. Use ``overlay`` to merge
        instead of replacing.
        """
        self._data = self._parse_xml(path)
        self._apply_legacy_renames(self._data, path)
        self._sources = [path]

    # Sub-trees that an overlay file *replaces wholesale* rather than
    # deep-merging. Presence of any of these keys in the overlay
    # signals that the overlay XML takes full ownership of that
    # sub-tree -- the defaults' contents are dropped, not merged in.
    #
    # Currently a single entry: ``SymbolSpace.language.grammar``. A model
    # XML that defines its own <grammar> block fully owns the rule set;
    # the model.xml defaults' space_role-scoped grammar does not leak in.
    _NON_MERGING_PATHS = (
        ('SymbolSpace', 'language', 'grammar'),
    )

    def overlay(self, path):
        """Deep-merge another XML file on top of current data.

        Sub-trees listed in ``_NON_MERGING_PATHS`` are replaced
        wholesale when present in the overlay; other keys merge.
        """
        over = self._parse_xml(path)
        self._apply_legacy_renames(over, path)
        for section in over:
            if section not in self._data:
                self._data[section] = over[section]
            else:
                self._data[section] = self._deep_merge(
                    self._data[section], over[section],
                    path=(section,))
        self._sources.append(path)

    @staticmethod
    def _apply_legacy_renames(data, source_path):
        """Rewrite retired element names in a parsed config dict.

        Retired architecture knobs are rejected at ingestion.
        """
        architecture = data.get("architecture", {}) or {}
        policy = None
        for key in ('notScale', 'prematureMeasuring'):
            if key in architecture:
                value = architecture.pop(key)
                if value not in (0, 1):
                    raise ValueError(f'{source_path}: {key} must be 0 or 1')
                migrated = 'yes' if value else 'no'
                if policy is not None and policy != migrated:
                    raise ValueError(f'{source_path}: conflicting evidence settings')
                policy = migrated
        if policy is not None:
            if architecture.setdefault('collapseEveryOrder', policy) != policy:
                raise ValueError(f'{source_path}: conflicting evidence settings')
        if architecture.get('collapseEveryOrder', 'yes') not in ('yes', 'no', 'optional'):
            raise ValueError(f'{source_path}: collapseEveryOrder must be yes, no or optional')
        for retired in ('subsymbolicNoop', 'conceptualWidth', 'subsymbolicOrder', 'symbolicOrder', 'subsymbolicLoop', 'serial', 'modeSchedule', 'readingAttention', 'globalAttention', 'globalAttentionConsume', 'selectedThoughtBudget', 'thinkingBudget'):
            if retired in architecture:
                raise ValueError(f'{source_path}: <{retired}> is retired; '
                                 'use the typed bracket and attentionBudget')
        if 'reducePressure' in architecture:
            raise ValueError(f'{source_path}: <reducePressure> is retired; '
                             'the load left is a path cost (reductionCost)')
        if 'transformChooser' in architecture:
            raise ValueError(f'{source_path}: <transformChooser> is retired; '
                             'the chooser of acts is the network alone')

        training=architecture.get('training',{}) or {}
        for retired in ('interLossWeight','armaScale','interContrastiveWeight','selectedThoughtPolicyWeight'):
            if retired in training:
                raise ValueError(f'{source_path}: <{retired}> is retired; use per-level expectation and the ordinary paired grammar credit')

    def reload(self):
        """Re-parse all previously loaded sources in order.

        Discards the in-memory ``_data`` and replays ``load`` /
        ``overlay`` for each recorded source. Useful when a source
        file is edited at runtime.
        """
        paths = list(self._sources)
        if not paths:
            return
        self.load(paths[0])
        for p in paths[1:]:
            self.overlay(p)

    # --- Access ---

    def get(self, dotted_path, default=_MISSING):
        """Dot-path lookup: ``cfg.get('architecture.training.numEpochs')``.

        Raises ``KeyError`` when the path is absent and no *default*
        is supplied.  Pass an explicit *default* (including ``None``)
        for genuinely optional / nullable config keys.
        """
        keys = dotted_path.split(".")
        node = self._data
        for k in keys:
            if isinstance(node, dict) and k in node:
                node = node[k]
            else:
                if default is _MISSING:
                    raise KeyError(
                        f"Config key not found: {dotted_path!r} "
                        f"(missing at {k!r})"
                    )
                return default
        return node

    def set(self, dotted_path, value):
        """Dot-path setter for runtime overrides.

        Creates intermediate dicts along the path when missing so the
        caller doesn't have to pre-build the nesting structure.
        """
        keys = dotted_path.split(".")
        node = self._data
        for k in keys[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[keys[-1]] = value

    def section(self, name):
        """Return a top-level section dict.

        Raises ``KeyError`` when the section is absent.
        """
        if name not in self._data:
            raise KeyError(f"Config section not found: {name!r}")
        return self._data[name]

    @property
    def data(self):
        """Raw dict access for backward compatibility.

        Returns the live ``_data`` dict (not a copy); callers must
        treat it as read-only.
        """
        return self._data

    # --- Requirements ---

    def require(self, check, description):
        """Register a config constraint.

        *check* is a callable ``check(cfg) -> bool``.  Returning
        ``False`` or raising an exception means the requirement failed.
        """
        self._requirements.append((check, description))

    def validate(self):
        """Run all registered requirements.  Raises ``ValueError`` on
        the first failure, then clears the list so a subsequent
        ``create()`` starts fresh.
        """
        try:
            for check, desc in self._requirements:
                try:
                    if check(self) is False:
                        raise ValueError(
                            f"Config requirement failed: {desc}")
                except KeyError as e:
                    raise ValueError(
                        f"Config requirement failed: {desc}") from e
        finally:
            self._requirements.clear()

    # --- Derived properties ---

    @property
    def objectSize(self):
        """nWhere + nWhen encoding overhead per vector.

        From canonical_shape("InputSpace") -- where/when are architectural
        constants (modality re-architecture), not per-config scalars.
        """
        from architecture import canonical_shape
        nw, nn = canonical_shape("InputSpace")
        return nw + nn

    @property
    def nObjects(self):
        """Total codebook vectors across all spaces.

        Sums ``nVectors`` across the five canonical spaces; absent
        sections are skipped (no error).
        """
        total = 0
        for s in ("InputSpace", "PartSpace", "ConceptualSpace",
                  "OutputSpace"):
            try:
                total += self.space(s, "nVectors")
            except KeyError:
                pass
        for s in ("PropertySpace", "WholeSpace"):
            try:
                total += self.space(s, "nVectors")
                break
            except KeyError:
                pass
        return total

    def encodingSize(self, nDim):
        """Full vector width: nDim + objectSize.

        Used by spaces to allocate their per-row buffers including
        the nWhere / nWhen encoding tail.
        """
        return nDim + self.objectSize

    # --- BasicModel convenience ---

    def training(self, key, default=_MISSING):
        """Shorthand for architecture.training.<key>.

        Raises ``KeyError`` when the key is absent and no *default*
        is supplied.
        """
        return self.get(f"architecture.training.{key}", default)

    def data_param(self, key, default=_MISSING):
        """Shorthand for architecture.data.<key>.

        Raises ``KeyError`` when the key is absent and no *default*
        is supplied.
        """
        return self.get(f"architecture.data.{key}", default)

    def data_type(self):
        """Resolve the data space_role: ``"embedding"`` (text / LM) or ``"numeric"``
        (dense slab). Canonical home is ``<data><dataType>`` (was the retired
        architecture-level ``<modelType>``); an architecture-level ``dataType``
        is accepted as a fallback for dict-based test overrides (which deep-
        merge at the architecture level and never round-trip through the XSD).
        Default ``"numeric"``."""
        dt = self.get("architecture.data.dataType", None)
        if dt is None:
            dt = self.get("architecture.dataType", "numeric")
        return dt

    _MISSING = object()

    def space(self, space_name, key, default=_MISSING):
        """Lookup key in <SpaceName>, fall back to <architecture>.

        Space sections are top-level siblings of <architecture> in the XML.
        Equivalent to BasicModelFactory.get_space_param.

        Raises ``KeyError`` when the key is absent from both the space
        section and the architecture section -- unless ``default`` is
        provided, in which case it is returned. Raises ``ValueError``
        when the same scalar key is listed more than once inside a
        space section (the XML parser folds repeated sibling tags into
        a list; for scalar config keys that's a dup-by-mistake whose
        downstream symptom -- ``int + list`` from arithmetic on the
        list -- is opaque, so we surface a pointed error here instead).
        """
        # Try space-specific section first (top-level). PropertySpace and
        # legacy WholeSpace name the same property-analysis section.
        lookup_names = (space_name,)
        if space_name == "PropertySpace":
            lookup_names = ("PropertySpace", "WholeSpace")
        elif space_name == "WholeSpace":
            lookup_names = ("WholeSpace", "PropertySpace")
        for _sname in lookup_names:
            if _sname in self._data:
                space = self._data[_sname]
                if isinstance(space, dict) and key in space:
                    v = space[key]
                    if isinstance(v, list):
                        raise ValueError(
                            f"Config key {key!r} in section {_sname!r} "
                            f"is duplicated (parsed as {v!r}). Each scalar "
                            f"config key may appear at most once per space "
                            f"section. Remove the duplicate <{key}> tag(s) "
                            f"in the model XML."
                        )
                    return v
        # Fall back to architecture-level default. The architecture section
        # itself may be absent in a partial/stale global config; that must
        # NOT shadow a supplied ``default`` (the docstring contract is "raises
        # only when the key is absent from both sections AND no default is
        # given"). Guard the section lookup so a missing <architecture> degrades
        # to the default rather than raising KeyError up into callers that
        # passed one (e.g. the heat-retrieval knob reads in
        # LanguageLayer.unreduce, where a raise would silently disable the
        # heat path).
        try:
            arch = self.section("architecture")
        except KeyError:
            arch = {}
        if key in arch:
            v = arch[key]
            if isinstance(v, list):
                raise ValueError(
                    f"Config key {key!r} in section 'architecture' "
                    f"is duplicated (parsed as {v!r}). Each scalar "
                    f"config key may appear at most once. Remove the "
                    f"duplicate <{key}> tag(s) in the model XML."
                )
            return v
        if default is not XMLConfig._MISSING:
            return default
        raise KeyError(
            f"Config key {key!r} not found in section {space_name!r} "
            f"or 'architecture'"
        )

    def nOutput(self, space_name):
        """Return raw nOutput for a space (0 = sentinel meaning 'same as nInput').

        Thin wrapper around ``self.space(space_name, 'nOutput')``;
        keeps sentinel handling at the call site.
        """
        return self.space(space_name, "nOutput")

    def tetralemma_policy(self, space_name):
        """Return (allow_excluded_middle, allow_contradiction, neither_threshold)
        for ``space_name``, applying inheritance from the shared
        ``<architecture><TetralemmaPolicy>`` block when
        ``<tetralemmaOverride enabled="false">``.

        Per spec O4 of the lift/lower/bivector design, the conceptual
        and symbolic layers share a default tetralemma policy unless a
        per-space override is enabled. ``space_name`` is the XML section
        tag ("ConceptualSpace", "WholeSpace", ...).

        Returns a 3-tuple. Defaults: permit NEITHER, forbid BOTH
        (Kleene). The shared block lives under ``<architecture>``;
        the legacy top-level ``<TetralemmaPolicy>`` is still read as a
        fallback for any config not yet migrated.
        """
        override_node = self.get(
            f"{space_name}.tetralemmaOverride", default=None)
        override_enabled = False
        if isinstance(override_node, dict):
            override_enabled = (str(override_node.get("enabled", "false"))
                                .strip().lower() == "true")
        if override_enabled:
            section = f"{space_name}.TetralemmaPolicy"
        else:
            section = "architecture.TetralemmaPolicy"
            if self.get(section, default=None) is None:
                section = "TetralemmaPolicy"
        return (
            int(self.get(f"{section}.allowExcludedMiddle", default=1)),
            int(self.get(f"{section}.allowContradiction", default=1)),
            float(self.get(f"{section}.neitherThreshold", default=0.1)),
        )

    def nInput(self, space_name):
        """Return raw nInput for a space (0 = sentinel meaning 'derive from previous space').

        Thin wrapper around ``self.space(space_name, 'nInput')``.
        """
        return self.space(space_name, "nInput")

    # --- Serialization ---

    def to_xml(self):
        """Serialize back to XML string.

        Round-trips ``_data`` into an ``<model>`` root. Lists become
        repeated sibling tags; booleans render lowercase ``true``/
        ``false``; ``"_"`` keys (text payloads) are dropped.
        """
        import xml.etree.ElementTree as ET

        def _dict_to_elem(tag, value):
            """Build an ET element (or list of elements) from a nested config value."""
            elem = ET.Element(tag)
            if isinstance(value, dict):
                for k, v in value.items():
                    if k == "_":
                        continue
                    elem.append(_dict_to_elem(k, v))
            elif isinstance(value, list):
                # Return multiple elements for lists
                elems = []
                for item in value:
                    elems.append(_dict_to_elem(tag, item))
                return elems
            elif isinstance(value, bool):
                elem.text = str(value).lower()
            else:
                elem.text = str(value)
            return elem

        root = ET.Element("model")
        for section, content in self._data.items():
            if isinstance(content, dict):
                root.append(_dict_to_elem(section, content))
            else:
                root.append(_dict_to_elem(section, content))
        return ET.tostring(root, encoding="unicode")

    # --- Parsing ---

    @staticmethod
    def _parse_xml(path):
        """Parse an XML file into a nested dict with auto-coercion.

        Leaf nodes are cast to bool/int/float/str.  Elements with children
        become nested dicts.  Repeated sibling tags aggregate into lists.
        Elements with XML attributes produce dicts with '_' for the text value.
        """
        import xml.etree.ElementTree as ET

        def _parse_element(elem):
            """Recursively coerce one element into a Python value or dict.

            Leaves return scalar (bool/int/float/str), or ``{"_": val, ...attrs}``
            when XML attributes are present. Element trees with children
            return a dict whose duplicate tags aggregate into lists.
            """
            children = list(elem)
            if not children:
                text = elem.text.strip() if elem.text else ""
                if text.lower() in ("true", "false"):
                    val = text.lower() == "true"
                else:
                    try:
                        val = int(text)
                    except ValueError:
                        try:
                            val = float(text)
                        except ValueError:
                            # Simple arithmetic: evaluate expressions
                            # containing only digits, *, +, -, /, parens,
                            # and whitespace (e.g. "8192*6", "4+2").
                            import re
                            if re.fullmatch(r'[\d\s\+\-\*\/\(\)\.]+', text):
                                try:
                                    result = eval(text)  # safe: only digits+ops
                                    val = int(result) if result == int(result) else float(result)
                                except Exception:
                                    val = text
                            else:
                                val = text
                if elem.attrib:
                    return {"_": val, **elem.attrib}
                return val
            d = {}
            for child in children:
                parsed = _parse_element(child)
                if child.tag in d:
                    existing = d[child.tag]
                    if isinstance(existing, list):
                        existing.append(parsed)
                    else:
                        d[child.tag] = [existing, parsed]
                else:
                    d[child.tag] = parsed
            return d

        if not os.path.exists(path):
            return {}
        tree = ET.parse(path)
        root = tree.getroot()
        if root.find('.//WholeSpace/propertyBasis') is not None:
            raise ValueError('WholeSpace propertyBasis is retired: every WholeSpace is a property basis '
                             '(two-truths spec §11.4, September 28). Remove the element.')
        # Saved recipes can contain the old execution switches. They no
        # longer select implementations. Validate the migrated XML against
        # the same schema before admitting any remaining settings.
        migrated = False
        for arch in root.findall('architecture'):
            for item in list(arch):
                if item.tag == 'columnNormalizedSigmaPi':
                    item.tag = 'NormalizePercepts'
                    migrated = True
                elif item.tag in ('singlePump','attentionDownward','sparseGraph','directSparsePi','projectOnDemand'):
                    if list(item) or item.attrib or (item.text or '').strip() not in ('true','false','1','0'):
                        raise ValueError(f'Bad legacy switch {item.tag}')
                    arch.remove(item)
                    migrated = True
                elif item.tag in ('pipelinedRounds', 'laggedRounds', 'synchronousRounds'):
                    # The single pump is the only loop. A file may still decline the others.
                    text = (item.text or '').strip()
                    if list(item) or item.attrib or text not in ('true', 'false', '1', '0'):
                        raise ValueError(f'Bad legacy switch {item.tag}')
                    if item.tag != 'synchronousRounds' and text in ('true', '1'):
                        raise ValueError(f'{item.tag} was removed with the pipelined schedule')
                    arch.remove(item)
                    migrated = True
                elif item.tag == 'sigmaPiVersion':
                    # Only the fourth Sigma and Pi remain; an older file may still name them.
                    if list(item) or item.attrib or (item.text or '').strip() != '4':
                        raise ValueError('sigmaPiVersion below 4 was removed')
                    arch.remove(item)
                    migrated = True
                elif item.tag == 'motorLayers':
                    # The motor network has one sparse reader; the depth selects nothing (Legacy.motor_layers).
                    if list(item) or item.attrib or (item.text or '').strip() not in ('1', '2'):
                        raise ValueError('architecture.motorLayers must be 1 or 2')
                    arch.remove(item)
                    migrated = True
        for training in root.findall('architecture/training'):
            for item in training.findall('inverseSigmaPi'):
                # The Sigma/Pi stages learn by the inverse alone. A file may still say so.
                text = (item.text or '').strip()
                if list(item) or item.attrib or text not in ('true', 'false', '1', '0'):
                    raise ValueError(f'Bad legacy switch {item.tag}')
                if text in ('false', '0'):
                    raise ValueError('inverseSigmaPi=false was removed with the optimizer-owned Sigma/Pi')
                training.remove(item)
                migrated = True
        XMLConfig._validate_against_schema(path, tree if migrated else None)
        cfg = {}
        for section in root:
            cfg[section.tag] = _parse_element(section)
        return cfg

    # Cache of abspath -> mtime for configs that already validated cleanly,
    # so the defaults file and repeated loads don't re-run the validator.
    # A file re-validates automatically when its mtime changes.
    _SCHEMA_VALIDATION_CACHE = {}
    # One-time guard so the "no validator backend" notice prints once.
    _SCHEMA_VALIDATOR_WARNED = False

    @staticmethod
    def _validate_against_schema(xml_path, migrated=None):
        """Validate ``xml_path`` against the ``model.xsd`` schema.

        This is the precursor gate for model creation:
        ``create_from_config`` -> ``init_config`` -> ``load``/``overlay``
        parse every config through here, so an invalid config raises
        BEFORE any Space is constructed.

        Schema resolution prefers a ``model.xsd`` sibling of the XML, then
        falls back to the canonical ``<project>/data/model.xsd`` -- so temp
        / variant configs written outside ``data/`` still validate against
        the real schema.

        Hard-fails (raises ``ValueError``) on a schema violation. The check
        is skipped only when no validator backend is available (neither the
        ``lxml`` package nor the ``xmllint`` CLI); that case emits a
        one-time warning rather than silently passing, and does not block
        loading on missing tooling.
        """
        if not xml_path or not os.path.exists(xml_path):
            return
        sibling = os.path.join(
            os.path.dirname(os.path.abspath(xml_path)), "model.xsd")
        canonical = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "model.xsd")
        xsd_path = sibling if os.path.exists(sibling) else (
            canonical if os.path.exists(canonical) else None)
        if xsd_path is None:
            return
        abspath = os.path.abspath(xml_path)
        try:
            mtime = os.path.getmtime(abspath)
        except OSError:
            mtime = None
        if (mtime is not None
                and XMLConfig._SCHEMA_VALIDATION_CACHE.get(abspath) == mtime):
            return
        if migrated is None:
            errors = XMLConfig._run_schema_validation(xsd_path, abspath)
        else:
            with tempfile.NamedTemporaryFile(suffix='.xml') as updated:
                migrated.write(updated, encoding='utf-8')
                updated.flush()
                errors = XMLConfig._run_schema_validation(xsd_path, updated.name)
        if errors is None:
            return  # no validator backend; already warned once
        if errors:
            raise ValueError(
                f"XML schema validation failed for {xml_path}\n"
                f"  (schema: {xsd_path})\n{errors}\n"
                f"Fix the config, or update data/model.xsd if this is a "
                f"new config element.")
        if mtime is not None:
            XMLConfig._SCHEMA_VALIDATION_CACHE[abspath] = mtime

    @staticmethod
    def _run_schema_validation(xsd_path, xml_path):
        """Run the schema validator. Returns ``""`` when valid, an
        error-detail string when invalid, or ``None`` when no validator
        backend (the ``lxml`` package or the ``xmllint`` CLI) is available.
        """
        # Prefer lxml (in-process, fast) when installed.
        try:
            from lxml import etree as _lxml_etree
        except ImportError:
            _lxml_etree = None
        if _lxml_etree is not None:
            try:
                schema = _lxml_etree.XMLSchema(_lxml_etree.parse(xsd_path))
                doc = _lxml_etree.parse(xml_path)
            except Exception as exc:
                return f"could not parse schema/document: {exc}"
            if schema.validate(doc):
                return ""
            return "\n".join(
                f"  line {e.line}: {e.message}" for e in schema.error_log)
        # Fall back to the xmllint CLI (ships with libxml2; no Python dep).
        import shutil
        import subprocess
        xmllint = shutil.which("xmllint")
        if xmllint is None:
            if not XMLConfig._SCHEMA_VALIDATOR_WARNED:
                import warnings
                warnings.warn(
                    "XML schema validation skipped: neither the 'lxml' "
                    "package nor the 'xmllint' CLI is available. Install "
                    "either to enable config validation against "
                    "data/model.xsd.",
                    RuntimeWarning, stacklevel=4)
                XMLConfig._SCHEMA_VALIDATOR_WARNED = True
            return None
        try:
            proc = subprocess.run(
                [xmllint, "--noout", "--schema", xsd_path, xml_path],
                capture_output=True, text=True)
        except Exception:
            return None  # tooling failure -> skip, don't block on infra
        if proc.returncode == 0:
            return ""
        return (proc.stderr or "").strip()

    @staticmethod
    def _deep_merge(base, overlay, path=()):
        """Recursively merge overlay into base (overlay wins on conflicts).

        ``path`` tracks the dotted location of the current sub-tree
        relative to the document root, so the merge can short-circuit
        to wholesale-replacement at sub-trees registered in
        ``_NON_MERGING_PATHS``.
        """
        merged = dict(base)
        for k, v in overlay.items():
            sub_path = path + (k,)
            if sub_path in XMLConfig._NON_MERGING_PATHS:
                # Wholesale replacement: drop the defaults' sub-tree.
                merged[k] = v
                continue
            if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
                merged[k] = XMLConfig._deep_merge(merged[k], v, path=sub_path)
            else:
                merged[k] = v
        return merged


# The canonical config for this process.
# Always load model.xml defaults so that Space constructors can read
# config keys even when create_from_config() hasn't been called yet.
_defaults_xml = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "model.xml")
TheXMLConfig = XMLConfig(defaults_path=_defaults_xml if os.path.exists(_defaults_xml) else None)


def init_config(path=None, defaults_path=None):
    """Load (or reload) TheXMLConfig from file(s).

    Clears any stale requirements then re-runs ``load`` on the
    defaults and ``overlay`` on the main path. Mutates the
    process-wide ``TheXMLConfig`` singleton.
    """
    global TheXMLConfig
    TheXMLConfig._requirements.clear()  # clear stale requirements from prior create()/tests
    if defaults_path:
        TheXMLConfig.load(defaults_path)
    if path:
        TheXMLConfig.overlay(path)


# ---------------------------------------------------------------------------
# Path management
# ---------------------------------------------------------------------------

class ProjectPaths:
    """Centralized path resolution for the basicmodel project.

    Class-level constants for the project root and standard
    subdirectories (data, output). Helper classmethods resolve
    relative paths and ensure output dirs exist before write.
    """
    BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
    PROJECT_DIR = os.path.dirname(BASE_DIR)  # basicmodel/ root
    DATA_DIR    = os.path.join(PROJECT_DIR, "data")
    OUTPUT_DIR  = os.path.join(PROJECT_DIR, "output")

    @classmethod
    def ensure_output_dir(cls):
        """Create ``OUTPUT_DIR`` if missing; return the absolute path."""
        os.makedirs(cls.OUTPUT_DIR, exist_ok=True)
        return cls.OUTPUT_DIR

    @classmethod
    def output_path(cls, filename):
        """Absolute path to ``OUTPUT_DIR/<filename>`` (creates the dir)."""
        return os.path.join(cls.ensure_output_dir(), filename)

    @classmethod
    def output_stem(cls, stem):
        """Absolute path to ``OUTPUT_DIR/<stem>`` (no extension joined)."""
        return os.path.join(cls.ensure_output_dir(), stem)

    @classmethod
    def resolve_xml(cls, path):
        """Resolve an XML path relative to PROJECT_DIR if not absolute.

        Lets call sites accept either short ``data/foo.xml`` or full
        absolute paths without branching at every entry point.
        """
        if not os.path.isabs(path):
            return os.path.join(cls.PROJECT_DIR, path)
        return path


def atomic_torch_save(obj, path):
    """torch.save to ``{path}.tmp`` then atomically rename onto ``path``.

    Leaves the original ``path`` untouched if the save fails. Any stale
    ``{path}.tmp`` orphan at the target (from a prior crashed save) is
    removed first, and a partial tmp from this save is cleaned up on
    failure so orphans cannot accumulate.
    """
    tmp_path = f"{path}.tmp"
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    try:
        torch.save(obj, tmp_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    os.replace(tmp_path, path)


_VALID_USE_GRAMMAR = ("all", "thoughtFree", "none")


def parse_use_grammar(value) -> str:
    """Normalize useGrammar config into the tri-state {"all", "thoughtFree", "none"}.

    Raises ``ValueError`` for any non-string or unknown value so XML
    typos surface at config-load time rather than silently disabling
    grammar dispatch downstream.
    """
    if not isinstance(value, str):
        raise ValueError(
            f"useGrammar must be a string, got {type(value).__name__}"
        )
    if value not in _VALID_USE_GRAMMAR:
        raise ValueError(
            f"useGrammar must be one of {_VALID_USE_GRAMMAR}, got {value!r}"
        )
    return value
