"""Export a staged BasicModel tensor program to an ExecuTorch .pte.

    python bin/export_mlx.py data/MM_20M_xor.xml out.pte
    python bin/export_mlx.py training.pt2 training.pte
    python bin/export_mlx.py local-critic.xml page.pte --rounds 50

Use --pump-data math_chain to capture a real training transaction.
A .pt2 destination saves the PyTorch program. A .pte destination must
pass single-partition MLX lowering. Without --pump-data a no-backprop pump
with a cost critic consumes staged decisions through BrickEngine. Other
models use the staged body/head adapter.
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings

# ---------------------------------------------------------------------------
# Resolve bin/ onto sys.path so we can import Models, Language, util
# ---------------------------------------------------------------------------
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

# Fix KMP duplicate-lib issue common on macOS (harmless on Linux).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
os.environ.setdefault("MODEL_COMPILE", "eager")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Export BasicModel tensor core to ExecuTorch .pte")
    p.add_argument("model_xml",
                   help="Model XML config or a saved pump .pt2 with example inputs")
    p.add_argument("output_pte",
                   help="Destination path for the .pte binary")
    p.add_argument('--rounds', type=int, help='per-sentence budget for training capture, or staged decision count')
    p.add_argument('--pump-data', help='capture a complete training transaction from this dataset')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--sentences-per-brick', type=int, default=2)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Phase 1 helpers (no executorch needed)
# ---------------------------------------------------------------------------

def _build_model(model_xml: str):
    """Load and eval the model from *model_xml*. Returns the BasicModel."""
    import Models
    import Language
    from util import init_config

    _REPO_ROOT = os.path.dirname(_SCRIPT_DIR)
    defaults = os.path.join(_REPO_ROOT, "data", "model.xml")
    # init_config expects a path WITHOUT the .xml suffix (it appends it).
    # Pass the raw path — init_config handles both forms.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        Language.TheGrammar._configured = False
        init_config(path=model_xml, defaults_path=defaults)
        m, _ = Models.BasicModel.from_config(model_xml)
    m.eval()
    return m


def stage_for_core(model, x):
    """HOST pre-step: lex + chunk + embed ``x`` -> staged ``[B, N, D]`` tensor.

    Reuses the model's NORMAL staging (start spaces + ``inputSpace.forward``)
    and parks the stem shell on ``model._staged_in_sub`` for ``forward_core``
    to rebind the export argument into. The export concern lives HERE in the
    (opt-in, speculative) script rather than on ``BasicModel`` -- the model
    keeps one body and head. The host also establishes the arrival time and
    source context before exposing the staged tensor.
    """
    import torch
    if isinstance(x, torch.Tensor):
        model.resize_streams(len(x))
        try:
            x = x.to(next(model.parameters()).device)
        except StopIteration:
            pass
    # The host owns the same arrival boundary as BasicModel.forward. The
    # exported tensor graph neither advances time nor admits source records.
    from Occurrence import stage_sources
    source = getattr(x, '_sentence_source', None)
    split, prepared = source if source is not None else ('train', None)
    stage_sources(model, split, prepared, x)
    model._advance_when_time()
    model._snapshot_sentence_codes()
    model._start_spaces_for_forward()
    model._spaces_started_for_forward = True
    # Eager stem: lex (IS) -> embed (PS) -> finalize bookkeeping, so the
    # host-side tokenization runs OUTSIDE the exported tensor core
    # (2026-06-07 eager-embed-stage).
    in_sub = model._lex_embed_stem(x)
    model._staged_in_sub = in_sub
    # Pure tensor core: park an empty inter-sentence seed so the in-trace read
    # is a pure attr read (no predictor call inside the core).
    return in_sub.materialize() if in_sub is not None else None


def forward_core(model, staged):
    """TENSOR-ONLY core: rebind ``staged`` into the parked stem shell and run
    the ordinary body and head. Return the prediction before the host-only
    public symbol update, which cannot affect that prediction.

    The random IR mask (``create_ir_mask``'s BERT-style ``torch.bernoulli``
    hide-a-token) is DISABLED for the core: it is a training / ``infer()``
    infill corruption, and the exported core is the DEPLOYMENT inference
    graph -- a baked-in bernoulli would make every .pte call nondeterministic
    and parity untestable. Zeroing ``mask_rate`` here also keeps the
    ``bernoulli`` node out of the ``torch.export`` trace (``create_ir_mask``
    early-returns on ``rate <= 0``). Save/restore so the live model's
    training-path masking is untouched."""
    in_sub = model._staged_in_sub
    in_sub.set_event(staged)
    _saved_mask_rate = model.mask_rate
    model.mask_rate = 0.0
    try:
        # The prediction uses the ordinary body and head. Public symbol
        # publication follows the head and reads host-side identity records;
        # it is not an input to this prediction-only export.
        model.symbol_states = []
        model._unified_j_iterations = 0
        model.symbolic_state = model.wholeSpace.empty_state(batch=staged.shape[0]).to(staged.device)
        body = model._forward_body(in_sub)
        head = model._forward_head(body)
        out = head.materialize() if head is not None else None
        if out is not None:
            out = model.environment.normalizer.denormalize(out, which='output')
    finally:
        model.mask_rate = _saved_mask_rate
    return out


def _get_staged_input(m):
    """Load the xor dataset, pull one batch, return the staged [B,N,D] tensor."""
    import Models
    Models.TheData.load("xor")
    loader = m.inputSpace.data.data_loader(split="train", num_streams=4)
    items, _ = next(iter(loader))
    x = m.inputSpace.prepInput(items)
    staged = stage_for_core(m, x)
    return staged


def _run_torch_export(m, staged):
    """Phase 1: trace the tensor core with torch.export. Returns ExportedProgram."""
    import torch

    class ExportCore(torch.nn.Module):
        """``nn.Module`` whose ``forward`` IS ``forward_core(model, .)`` --
        torch 2.11's ``torch.export.export`` wants an ``nn.Module``, not a
        bound method. Registers the model as a child so every parameter and
        fixed context buffer read by the graph has an owning module."""

        def __init__(self, model):
            super().__init__()
            self._model = model
            # The exported prediction has one staged input and the context
            # captured at construction. Own every fixed-size STM seed as a
            # buffer; each call works on copies, never mutating a lifted
            # constant or carrying a previous graph invocation's chunks.
            self._stm_seeds = []
            for stream, space in enumerate(model.conceptualSpaces):
                names = []
                for name, value in space.stm.__dict__.items():
                    if name.startswith('_live_') and torch.is_tensor(value):
                        key = f'stm_{stream}_{name}'
                        self.register_buffer(key, value.detach().clone())
                        names.append((name, key))
                self._stm_seeds.append(tuple(names))

        def forward(self, staged):
            for space, names in zip(self._model.conceptualSpaces, self._stm_seeds):
                for name, key in names:
                    object.__setattr__(space.stm, name, getattr(self, key).clone())
            return forward_core(self._model, staged)

    print("[export_mlx] Phase 1 — torch.export.export ...", flush=True)
    ep = torch.export.export(ExportCore(m), (staged,))
    # A zero-width reservation is an empty view, never a write. Keeping
    # copy_ would turn it into an invalid mutable MLX buffer at load time.
    for node in list(ep.graph.nodes):
        if node.target == torch.ops.aten.copy_.default and not node.meta['val'].numel():
            node.replace_all_uses_with(node.args[0])
            ep.graph.erase_node(node)
    ep.graph.eliminate_dead_code()
    ep.graph_module.recompile()
    ep.validate()
    print(f"[export_mlx] torch.export OK, {len(ep.graph.nodes)} nodes", flush=True)
    return ep


# ---------------------------------------------------------------------------
# Phase 2 helpers (executorch required — ALL imports guarded)
# ---------------------------------------------------------------------------

def _get_partitioner():
    """Return an ExecuTorch Apple-Silicon partitioner, preferring the MLX delegate.

    Finalised against executorch 1.3.1 (installed here; it BUNDLES the MLX
    backend + ``mlx.metallib`` runtime):
      * MLX is the purpose-built Apple-Silicon-GPU delegate
        (``executorch.backends.mlx.partitioner.MLXPartitioner``), built for this
        executorch / torch 2.12 stack -- the right default. Requires Apple
        Silicon + the Metal compiler (ships with Xcode).
      * CoreML (``CoreMLPartitioner``) is a fallback, but its coremltools 9.0
        crashes converting torch-2.12 graphs (optimize_linear MIL pass).
      * MPS is DEPRECATED (removed in executorch 1.4); last resort only.

    ``EXPORT_MLX_BACKEND=mlx|coreml|mps`` forces one backend; default tries
    MLX -> CoreML -> MPS. Returns (partitioner_instance, name_str).
    """
    forced = os.environ.get("EXPORT_MLX_BACKEND", "").strip().lower()

    def _mlx():
        from executorch.backends.mlx.partitioner import (  # type: ignore[import]
            MLXOperatorSupport,
            MLXPartitioner,
        )
        from executorch.exir.backend.canonical_partitioners.pattern_op_partitioner import (  # type: ignore[import]
            generate_partitions_from_list_of_nodes,
        )

        class BasicModelMLXPartitioner(MLXPartitioner):
            """Avoid MLX delegate kernels that fail on BasicModel gathers."""

            _UNSAFE_TARGET_FRAGMENTS = (
                "aten.index.",
                "aten.index_select.",
                "aten.gather.",
                "aten.take_along_dim.",
            )

            @classmethod
            def _is_basicmodel_unsafe(cls, target) -> bool:
                text = str(target)
                return any(fragment in text
                           for fragment in cls._UNSAFE_TARGET_FRAGMENTS)

            def ops_to_not_decompose(self, ep):
                ops, predicate = super().ops_to_not_decompose(ep)
                ops = [
                    op for op in ops
                    if not self._is_basicmodel_unsafe(op)
                ]
                return ops, predicate

            def generate_partitions(self, edge_program):
                class BasicModelMLXOperatorSupport(MLXOperatorSupport):
                    def is_node_supported(_self, submodules, node):
                        if (
                            getattr(node, "op", None) == "call_function"
                            and BasicModelMLXPartitioner._is_basicmodel_unsafe(
                                getattr(node, "target", ""))
                        ):
                            return False
                        return super().is_node_supported(submodules, node)

                self.supported_ops = BasicModelMLXOperatorSupport(
                    edge_program=edge_program,
                    compile_specs=self.delegation_spec.compile_specs,
                )
                partitions = generate_partitions_from_list_of_nodes(
                    edge_program.graph_module,
                    op_support=self.supported_ops,
                )
                return self._include_sym_size_nodes_in_partitions(
                    edge_program.graph_module, partitions)

        return BasicModelMLXPartitioner(), "BasicModelMLXPartitioner"

    def _coreml():
        from executorch.backends.apple.coreml.partition import CoreMLPartitioner  # type: ignore[import]
        return CoreMLPartitioner(), "CoreMLPartitioner"

    def _mps():
        from executorch.backends.apple.mps.partition.mps_partitioner import (  # type: ignore[import]
            MPSPartitioner,
        )
        from executorch.exir.backend.compile_spec_schema import CompileSpec  # type: ignore[import]
        # MPS (deprecated) requires compile_specs and ships no helper; pass a
        # minimal fp16=off spec to match the fp32 export.
        specs = [CompileSpec("use_fp16", bytes([0]))]
        return MPSPartitioner(compile_specs=specs), "MPSPartitioner (deprecated MPS fallback)"

    order = {"mlx": [_mlx], "coreml": [_coreml], "mps": [_mps]}.get(
        forced, [_mlx, _coreml, _mps])
    last_exc = None
    for _fn in order:
        try:
            return _fn()
        except (ImportError, ModuleNotFoundError) as exc:
            last_exc = exc

    raise ImportError(
        "No ExecuTorch Apple partitioner importable (tried "
        "executorch.backends.mlx / apple.coreml / apple.mps)."
        + (f" Last error: {last_exc}" if last_exc else "")
    )


def _lower_and_write(ep, output_pte: str) -> None:
    """Phase 2: lower ExportedProgram to .pte and write to *output_pte*.

    ALL executorch imports are inside this function so their absence never
    crashes Phase 1.
    """
    try:
        # ExecuTorch edge-transform + lower API (executorch >= 0.3).
        from executorch.exir import to_edge_transform_and_lower  # type: ignore[import]
    except (ImportError, ModuleNotFoundError):
        # Older executorch used a two-step API; try that as a fallback.
        try:
            from executorch.exir import to_edge  # type: ignore[import]
            _LEGACY_API = True
        except (ImportError, ModuleNotFoundError) as exc:
            raise ImportError("executorch.exir not importable") from exc
    else:
        _LEGACY_API = False

    partitioner, p_name = _get_partitioner()
    print(f"[export_mlx] Phase 2 — lowering with {p_name} ...", flush=True)

    if not _LEGACY_API:
        edge_prog = to_edge_transform_and_lower(ep, partitioner=[partitioner])
    else:
        # Legacy two-step: to_edge -> .to_backend -> .to_executorch
        from executorch.exir.backend.backend_api import to_backend  # type: ignore[import]
        edge_prog = to_edge(ep).to_backend([partitioner])

    et_prog = edge_prog.to_executorch()
    pte_buf: bytes = et_prog.buffer

    os.makedirs(os.path.dirname(os.path.abspath(output_pte)) or ".", exist_ok=True)
    with open(output_pte, "wb") as fh:
        fh.write(pte_buf)

    size_kb = len(pte_buf) / 1024
    print(f"[export_mlx] wrote {output_pte} ({size_kb:.1f} KB)", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    args = _parse_args(argv)

    # -----------------------------------------------------------------------
    # Phase 1 — always runs (torch.export only, no executorch needed)
    # -----------------------------------------------------------------------
    if args.model_xml.endswith('.pt2'):
        if args.pump_data or args.rounds is not None or not args.output_pte.endswith('.pte'):
            raise ValueError('a saved training program fixes its data layout and round schedule and requires a .pte destination')
        from PumpExport import lower_saved
        lower_saved(args.model_xml, args.output_pte)
        return 0
    if args.pump_data:
        from PumpExport import training_program
        training_program(args.model_xml, args.pump_data, args.batch_size,
                         args.sentences_per_brick, args.rounds, args.output_pte)
        return 0
    m = _build_model(args.model_xml)
    critic = getattr(getattr(m, 'attention_network', None), 'critic', None)
    if args.rounds is not None and critic is None:
        raise ValueError('--rounds requires training.sigmaPiCostCritic')
    if getattr(m, 'no_backprop', False) and getattr(m, 'single_pump', False) and critic is not None:
        from BrickEngine import Engine, example, lower
        from Language import round_cost, illegal_operator_cost
        cfg = m.cfg['architecture']['training']
        count = m.attention_budget if args.rounds is None else args.rounds
        if count < 1:
            raise ValueError('round count must be positive')
        engine = Engine(critic, float(cfg['learningRate']), m.attention_budget,
                        min(1., max(0., round_cost() + illegal_operator_cost())))
        inputs = example(critic, int(cfg['batchSize']), count)
        os.makedirs(os.path.dirname(os.path.abspath(args.output_pte)), exist_ok=True)
        lower(engine, inputs, args.output_pte)
        print(f'Wrote {count} staged Attention rounds and ring commit in one MLX partition')
        return 0
    staged = _get_staged_input(m)
    ep = _run_torch_export(m, staged)

    # -----------------------------------------------------------------------
    # Phase 2 — executorch lowering (guarded)
    # -----------------------------------------------------------------------
    try:
        import executorch  # noqa: F401  — presence probe
    except (ImportError, ModuleNotFoundError):
        print(
            "[export_mlx] executorch not installed; cannot lower to .pte — "
            "install executorch + the MLX/Apple delegate and re-run.",
            file=sys.stderr,
        )
        sys.exit(2)  # exit(2) = "skip" signal (not a hard failure)

    try:
        _lower_and_write(ep, args.output_pte)
    except (ImportError, ModuleNotFoundError) as exc:
        print(
            f"[export_mlx] executorch import error during lowering: {exc}\n"
            "Ensure executorch and the MLX/Apple delegate are installed and "
            "that the import paths in export_mlx.py match the installed version.",
            file=sys.stderr,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
