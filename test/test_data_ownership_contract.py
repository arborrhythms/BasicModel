"""Data Ownership and Preallocated Tensor Contract audit and ratchet tests."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path

import torch


os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))


_TORCH_MODULE_INTERNALS = frozenset({
    "_parameters",
    "_buffers",
    "_non_persistent_buffers_set",
    "_backward_pre_hooks",
    "_backward_hooks",
    "_is_full_backward_hook",
    "_forward_hooks",
    "_forward_hooks_with_kwargs",
    "_forward_hooks_always_called",
    "_forward_pre_hooks",
    "_forward_pre_hooks_with_kwargs",
    "_state_dict_hooks",
    "_state_dict_pre_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
    "_modules",
})

_CROSS_OWNER_TYPE_TOKENS = ("Space", "Model", "Memory", "LTM", "SubSpace")
_CROSS_OWNER_AST_ALIASES = frozenset({
    "owner",
    "cs",
    "wholeSpace_ref",
    "perceptualSpace_ref",
    "stm",
    "mtm",
    "model",
    "symbolSpace",
})

# Explicit Phase 1/2/4 tightened ratchet limits:
# (max_mutable_containers, max_cross_owner_refs)
OWNER_RATCHET_LIMITS = {
    # 14 since push became a round of the loop: this fixture now makes a compose
    # departure, whose record (_last_compose_score_function) the model keeps.
    "BasicModel": (14, 2),
    "PartSpace": (8, 1),
    "WholeSpace": (7, 2),
    "ConceptualSpace": (10, 2),
    "SymbolSpace": (1, 0),
    "ShortTermMemory": (1, 1),
    "MediumTermMemory": (0, 0),
    "LTM0": (1, 0),
}
MAX_AST_CROSS_OWNER_PRIVATE_WRITES = 225


def _canonical_owners(model):
    return {
        "BasicModel": model,
        "PartSpace": model.perceptualSpace,
        "WholeSpace": model.wholeSpace,
        "ConceptualSpace": model.conceptualSpaces[-1],
        "SymbolSpace": model.symbolSpace,
        "ShortTermMemory": model.stm,
        "MediumTermMemory": model.mtm,
        "LTM0": model.ltm,
    }


def _snapshot_owner(obj):
    bufs = (
        {
            name: (None if buf is None else (tuple(buf.shape), buf.untyped_storage()._cdata))
            for name, buf in obj.named_buffers(recurse=False)
        }
        if hasattr(obj, "named_buffers")
        else {}
    )
    params = (
        {name for name, _ in obj.named_parameters(recurse=False)}
        if hasattr(obj, "named_parameters")
        else set()
    )
    containers = 0
    cross_refs = 0
    unreg_tensors = 0
    for key, value in obj.__dict__.items():
        if key in _TORCH_MODULE_INTERNALS:
            continue
        if isinstance(value, (dict, list, set)):
            containers += 1
        elif torch.is_tensor(value):
            if key not in bufs and key not in params:
                unreg_tensors += 1
        elif value is not None and any(tok in type(value).__name__ for tok in _CROSS_OWNER_TYPE_TOKENS):
            cross_refs += 1
    return bufs, containers, cross_refs, unreg_tensors


def test_data_ownership_contract_audit_and_ratchet():
    from Models import BaseModel
    from What import What
    from data import Data
    import util

    saved = (
        torch.get_default_device(),
        str(util.TheDevice.get()),
        util.TheCompileBackend,
        util.TheCompileMode,
    )
    util.init_device("cpu")
    util.init_compile_backend("none")
    util.init_config()
    try:
        model, _ = BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
        opt = model.getOptimizer()
        model._optimizer = opt
        model.train()
        texts = ["hello world hello", "world hello world", "red blue red", "blue red blue"]
        data = model.inputSpace.data

        snapshots = []
        for _ in range(2):
            with data.runtime_batch(texts):
                data.has_supervised_outputs = False
                source = model.inputSpace.prepInput(texts)
                questions = tuple(What.present(i, split="runtime") for i in range(len(texts)))
                model.runBatch(
                    train=True,
                    optimizer=opt,
                    batchSize=len(texts),
                    split="runtime",
                    questions=questions,
                    batch_override=(source, torch.empty(len(texts), 0)),
                )
            model.End()
            model.dispatch_per_row_reset([True] * len(texts))
            assert model.__dict__.get("_sentence_target") is None
            snapshots.append({name: _snapshot_owner(obj) for name, obj in _canonical_owners(model).items()})

        step1, step2 = snapshots
        for name, (max_containers, max_cross) in OWNER_RATCHET_LIMITS.items():
            bufs1, _, _, _ = step1[name]
            bufs2, containers2, cross2, unreg2 = step2[name]
            assert set(bufs1) == set(bufs2), f"{name} registered buffer keys drifted between steps"
            for buf_name in bufs1:
                if bufs1[buf_name] is not None and bufs2[buf_name] is not None:
                    assert bufs1[buf_name][0] == bufs2[buf_name][0], (
                        f"{name}.{buf_name} shape changed across steady steps: "
                        f"{bufs1[buf_name][0]} -> {bufs2[buf_name][0]}"
                    )
            assert containers2 <= max_containers, f"{name} mutable containers {containers2} > {max_containers}"
            assert cross2 <= max_cross, f"{name} cross-owner refs {cross2} > {max_cross}"
        assert step2["BasicModel"][3] <= 8, f"BasicModel unregistered tensors {step2['BasicModel'][3]} > 8"
        assert len(step2["ShortTermMemory"][0]) >= 21
        mtm = _canonical_owners(model)["MediumTermMemory"]
        assert torch.is_tensor(mtm._close_ticks._values) and torch.is_tensor(mtm._close_ticks._present)
        assert torch.is_tensor(mtm._access_clocks._ticks) and torch.is_tensor(mtm._access_clocks._present)

        from Memory import IdeaRows, LTM0, LTM1, MediumTermMemory, Memory, ShortTermMemory, StagedIdeas
        assert Memory.Ideas is IdeaRows and Memory.Relations is LTM1
        assert model.ltm.m0 is model.ltm
        assert model.ltm.m1 is model.ltm.parts
        assert model.mtm.m0 is model.mtm._cache
        assert model.mtm.m1 is model.mtm.m0.parts
        assert isinstance(model.mtm.m0, Memory.Ideas) and isinstance(model.mtm.m1, Memory.Relations)
        assert model.stm.m0 is model.stm._thought_stores
        assert isinstance(model.stm.m1, tuple)
        assert all(isinstance(x, Memory) for x in (model.stm, model.mtm, model.ltm))
        assert {"stm", "mtm", "ltm", "perceptualSpace", "symbolSpace"}.issubset(model._modules)
        assert all(cs.stm is model.stm and cs.mtm is model.mtm for cs in model.conceptualSpaces)
        assert model.symbolSpace.ltm_store is model.ltm
        assert model.percept_expectation is model.perceptualSpace.percept_expectation
        assert model.where_registry is model.perceptualSpace.where_registry
        assert [n for n, mod in model.named_modules() if isinstance(mod, ShortTermMemory)] == ["stm"]
        assert [n for n, mod in model.named_modules() if isinstance(mod, MediumTermMemory)] == ["mtm"]
        assert [
            n for n, mod in model.named_modules()
            if isinstance(mod, LTM0) and not isinstance(mod, StagedIdeas)
        ] == ["ltm"]
    finally:
        default_dev, dev_str, backend, mode = saved
        torch.set_default_device(default_dev)
        util.init_device(dev_str)
        util.init_compile_backend(backend)
        util.init_compile_mode(mode)


def test_lazy_last_leaf_readings_preserves_shape():
    from Models import BaseModel
    from What import What
    from data import Data
    import util

    saved = (torch.get_default_device(), str(util.TheDevice.get()), util.TheCompileBackend, util.TheCompileMode)
    util.init_device("cpu")
    util.init_compile_backend("none")
    util.init_config()
    try:
        model, _ = BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
        opt = model.getOptimizer()
        model._optimizer = opt
        model.train()
        texts = ["hello world hello", "world hello world"]
        data = model.inputSpace.data
        with data.runtime_batch(texts):
            data.has_supervised_outputs = False
            source = model.inputSpace.prepInput(texts)
            questions = tuple(What.present(i, split="runtime") for i in range(len(texts)))
            model.runBatch(
                train=True,
                optimizer=opt,
                batchSize=len(texts),
                split="runtime",
                questions=questions,
                batch_override=(source, torch.empty(len(texts), 0)),
            )
        model.End()
        # Not computed until accessed.
        assert "_last_leaf_readings_cache" not in model.__dict__
        readings = model._last_leaf_readings
        assert isinstance(readings, tuple)
        assert "_last_leaf_readings_cache" in model.__dict__
    finally:
        default_dev, dev_str, backend, mode = saved
        torch.set_default_device(default_dev)
        util.init_device(dev_str)
        util.init_compile_backend(backend)
        util.init_compile_mode(mode)


def test_static_ast_cross_owner_private_writes_ratchet():
    hits = []
    for path in sorted(BIN.glob("*.py")):
        if not path.stem.isidentifier():
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and target.attr.startswith("_")
                        and isinstance(target.value, ast.Name)
                        and target.value.id in _CROSS_OWNER_AST_ALIASES
                    ):
                        hits.append((path.name, node.lineno, target.value.id, target.attr))
    assert len(hits) <= MAX_AST_CROSS_OWNER_PRIVATE_WRITES, (
        f"Cross-owner private writes grew: {len(hits)} > {MAX_AST_CROSS_OWNER_PRIVATE_WRITES}"
    )


def test_mtm_stream_and_access_tensor_maps_zero_scalar_dense():
    from torch.utils._python_dispatch import TorchDispatchMode
    from Memory import _AccessClockTensorMap, _StreamClockTensorMap

    closes = _StreamClockTensorMap()
    closes[None] = 3
    closes[2] = 7
    assert closes == {None: 3, 2: 7}

    accesses = _AccessClockTensorMap(capacity=4)
    row = accesses.setdefault("k1", {None: 1, 2: 4})
    row[5] = 9
    assert list(reversed(row)) == [5, 2, None]
    assert accesses == {"k1": {None: 1, 2: 4, 5: 9}}

    scalar_ops = []

    class _ScalarWatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if "local_scalar_dense" in str(func):
                scalar_ops.append(str(func))
            return func(*args, **(kwargs or {}))

    with _ScalarWatch():
        assert closes.get(None, 0) == 3
        assert closes[2] == 7
        assert None in closes and 99 not in closes
        assert len(closes) == 2
        assert list(closes) == [None, 2]
        assert accesses["k1"][2] == 4
        assert next(reversed(accesses.get("k1", {})), None) == 5
        assert len(accesses) == 1
        popped = accesses.pop("k1", {})
    assert popped == {None: 1, 2: 4, 5: 9}
    assert accesses == {}
    assert not scalar_ops, f"Unexpected _local_scalar_dense dispatches on map reads: {scalar_ops}"


def test_basicmodel_diagnostics_opt_out_keeps_credit():
    from Models import BaseModel
    from What import What
    from data import Data
    import util

    saved = (torch.get_default_device(), str(util.TheDevice.get()), util.TheCompileBackend, util.TheCompileMode)
    util.init_device("cpu")
    util.init_compile_backend("none")
    util.init_config()
    try:
        model, _ = BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
        opt = model.getOptimizer()
        model._optimizer = opt
        model.train()
        model.set_diagnostics(False)
        texts = ["hello world hello", "world hello world"]
        data = model.inputSpace.data
        with data.runtime_batch(texts):
            data.has_supervised_outputs = False
            source = model.inputSpace.prepInput(texts)
            questions = tuple(What.present(i, split="runtime") for i in range(len(texts)))
            model.runBatch(
                train=True,
                optimizer=opt,
                batchSize=len(texts),
                split="runtime",
                questions=questions,
                batch_override=(source, torch.empty(len(texts), 0)),
            )
        model.End()
        model.dispatch_per_row_reset([True] * len(texts))
        assert "_path_comparisons" not in model.__dict__
        assert "_last_open_attention" not in model.__dict__
        credit = model._last_sentence_credit
        assert credit["winner"].shape[0] == len(texts)
    finally:
        default_dev, dev_str, backend, mode = saved
        torch.set_default_device(default_dev)
        util.init_device(dev_str)
        util.init_compile_backend(backend)
        util.init_compile_mode(mode)


def test_memory_hierarchy_and_m0_m1_representations():
    from Memory import (
        LINK_IDENTITY,
        LINK_PENDING,
        LINK_PERCEPT,
        LINK_RETRIEVED,
        LINK_SYMBOL,
        OCCURRENCE,
        RELATION,
        SYMBOL,
        IdeaRows,
        LTM0,
        LTM1,
        MediumTermMemory,
        Memory,
        MTM0,
        MTM1,
        MTMLinks,
        ShortTermMemory,
        STM0,
        STM1,
        STMChunks,
        StagedIdeas,
        WHERE_WIRES,
        _StreamClockTensorMap,
    )
    import copy
    import util

    util.init_config()
    assert issubclass(ShortTermMemory, Memory)
    assert issubclass(MediumTermMemory, Memory)
    assert issubclass(LTM0, Memory)
    assert Memory.Ideas is IdeaRows and Memory.Relations is LTM1
    assert issubclass(MTM0, Memory.Ideas) and issubclass(MTM1, Memory.Relations)
    assert issubclass(MTMLinks, Memory.Relations)
    assert ShortTermMemory.memory_tier == "stm"
    assert MediumTermMemory.memory_tier == "mtm"
    assert LTM0.memory_tier == "ltm"
    assert StagedIdeas.memory_tier == "mtm"
    assert MTM0.memory_tier == "mtm"

    assert set(STMChunks.M0_FIELDS) | set(STMChunks.M1_FIELDS) == set(STMChunks.FIELDS)
    assert set(STMChunks.M0_FIELDS).isdisjoint(set(STMChunks.M1_FIELDS))
    assert (STMChunks.OCCURRENCE, STMChunks.SYMBOL, STMChunks.RELATION) == (OCCURRENCE, SYMBOL, RELATION) == (1, 2, 3)

    # Phase 3: MediumTermMemory as a unified (M0, M1) link-predominant LTM cache.
    mtm = MediumTermMemory(8, horizon=2, n_vectors=16)
    assert not hasattr(mtm, "_ledger_dirty") and not hasattr(mtm, "_sync_mtm_ledgers")
    assert not isinstance(mtm.entries, dict) and not isinstance(mtm.names, dict)
    assert not isinstance(mtm.pending, dict) and not isinstance(mtm.sightings, dict)
    assert not isinstance(mtm._placement_contexts, dict)
    assert mtm.m0 is mtm._cache
    assert mtm.m1 is mtm.m0.parts
    assert isinstance(mtm.m0, MTM0) and isinstance(mtm.m0, Memory.Ideas)
    assert isinstance(mtm.m1, MTMLinks) and isinstance(mtm.m1, Memory.Relations)

    # 1. Identities for bind(): open, promote, and pending open-reference links.
    occ = ("ltm", "stm-v1", 0)
    tok = mtm.open(occ, kind=5, when=1, value=torch.ones(4, device="cpu"))
    tid = mtm.entries[tok].transient
    assert tid is not None
    assert len(mtm.m0) == 1
    assert mtm.m1.has_link((SYMBOL, int(tid)), (SYMBOL, 5), LINK_IDENTITY)
    assert mtm.m1.has_link((OCCURRENCE, 0), (SYMBOL, int(tid)), LINK_IDENTITY)

    mtm.promote(tok, 7)
    assert mtm.m1.has_link((SYMBOL, 7), (SYMBOL, 5), LINK_IDENTITY)
    assert not mtm.m1.has_link((SYMBOL, int(tid)), (SYMBOL, 5), LINK_IDENTITY)
    assert mtm.m1.has_link((OCCURRENCE, 0), (SYMBOL, 7), LINK_IDENTITY)

    from Meaning import ConceptualMeaning
    mtm.hold_pending(occ, ConceptualMeaning.from_description(torch.ones(4, device="cpu"), role_refs=(occ, None, None), bindings={'_open_references': (('referent', 0),)}))
    assert mtm.m1.count_of(LINK_PENDING) == 1

    # 2. LTM entries retrieved with query(): pure M1 LINK_RETRIEVED edges without M0 growth.
    m0_before = len(mtm.m0)
    assert mtm.cache_retrieved(("ltm", "name-v1", 3), stream=0)
    assert mtm.cache_retrieved(("sym", 11), stream=0)
    assert len(mtm.m0) == m0_before
    assert set(mtm.retrieved(stream=0)) == {("ltm", "name-v1", 3), ("sym", 11)}
    assert mtm.m1.count_of(LINK_RETRIEVED) == 2
    assert mtm.m1.has_link((OCCURRENCE, 3), (SYMBOL, 1), LINK_RETRIEVED)
    assert mtm.m1.has_link((SYMBOL, 11), (SYMBOL, 1), LINK_RETRIEVED)
    mtm.forget(("ltm", "name-v1", 3))
    assert set(mtm.retrieved(stream=0)) == {("sym", 11)}
    assert mtm.m1.count_of(LINK_RETRIEVED) == 1

    # 3. Links to percepts and symbols: ('bp', idx), sightings, and placements.
    bp_tok = mtm.open(("bp", 4), kind=5, when=2, value=torch.ones(4, device="cpu"))
    bp_tid = mtm.entries[bp_tok].transient
    assert mtm.m1.has_link((OCCURRENCE, 4), (SYMBOL, int(bp_tid)), LINK_PERCEPT)
    mtm.forget(("bp", 4))
    assert mtm.m1.count_of(LINK_PERCEPT) == 0

    m0_before = len(mtm.m0)
    assert mtm.sight(42, 9) == 1
    assert len(mtm.m0) == m0_before
    assert mtm.m1.has_link((SYMBOL, 42), (SYMBOL, 1), LINK_SYMBOL)
    mtm.sightings[42].add(10)
    assert mtm.m1.has_link((SYMBOL, 42), (SYMBOL, 2), LINK_SYMBOL)
    assert not mtm.m1.has_link((SYMBOL, 42), (SYMBOL, 1), LINK_SYMBOL)
    mtm.sightings[42].discard(9)
    assert mtm.m1.has_link((SYMBOL, 42), (SYMBOL, 1), LINK_SYMBOL)
    mtm.record_placement_context(0, object(), 13)
    assert len(mtm.m0) == m0_before
    assert mtm.m1.has_link((OCCURRENCE, 0), (SYMBOL, 13), LINK_SYMBOL)
    del mtm._placement_contexts[0]
    assert not mtm.m1.has_link((OCCURRENCE, 0), (SYMBOL, 13), LINK_SYMBOL)
    mtm.record_placement_context(0, object(), 13)
    assert mtm.m1.has_link((OCCURRENCE, 0), (SYMBOL, 13), LINK_SYMBOL)

    copied_entries = copy.deepcopy(mtm.entries)
    assert type(copied_entries) is dict and tok in copied_entries

    ltm = LTM0(WHERE_WIRES + 4, capacity=8, relation_capacity=16)
    ltm.append_idea(torch.zeros(WHERE_WIRES + 4), evidence=(1.0, 0.0))
    ltm.keep_transitions(0, ltm.row_names[:0])
    assert isinstance(ltm._transitions_last, _StreamClockTensorMap)
    assert torch.is_tensor(ltm._transitions_last._values) and torch.is_tensor(ltm._transitions_last._present)

    # Verify close() expires stale LINK_RETRIEVED links after horizon closes.
    for _ in range(mtm.horizon + 2):
        mtm.close(ltm, stream=0)
    assert mtm.m1.count_of(LINK_RETRIEVED) == 0

    # Verify forget/restore keep unified (M0, M1) consistent.
    mtm.forget(occ)
    mtm.pending.clear()
    mtm.sightings.clear()
    mtm._placement_contexts.clear()
    tok = mtm.open(occ, kind=5, when=1, value=torch.ones(4, device="cpu"))
    mtm.promote(tok, 7)
    saved_state = mtm.state()
    mtm.forget(occ)
    assert len(mtm.m0) == 0
    assert len(mtm.m1) == 0
    mtm.restore(saved_state)
    assert len(mtm.m0) == 1
    assert mtm.m1.has_link((SYMBOL, 7), (SYMBOL, 5), LINK_IDENTITY)

    # Verify real LTM0.recall_identities populates LINK_RETRIEVED on owner.mtm.m1.
    from Models import BaseModel
    from QueryWork import QueryWorkBudget
    from data import Data
    saved_env = (torch.get_default_device(), str(util.TheDevice.get()), util.TheCompileBackend, util.TheCompileMode)
    util.init_device("cpu")
    util.init_compile_backend("none")
    try:
        m_recall, _ = BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
        owner_recall = m_recall._concept_owner()
        r_idx = m_recall.ltm.append_idea(torch.zeros(m_recall.ltm.nDim), evidence=(1.0, 0.0))
        rec_frame = m_recall.ltm.row(r_idx)
        m_recall.ltm.recall_identities([rec_frame], work=QueryWorkBudget(16), stream=0)
        assert owner_recall.mtm.m1.count_of(LINK_RETRIEVED) == 1
        assert rec_frame["occurrence"] in owner_recall.mtm.retrieved(stream=0)
    finally:
        d_dev, d_str, d_be, d_m = saved_env
        torch.set_default_device(d_dev)
        util.init_device(d_str)
        util.init_compile_backend(d_be)
        util.init_compile_mode(d_m)

    # Phase 4: ShortTermMemory lossless (STM0, STM1) projection from STMChunks.
    stm = ShortTermMemory(batch=1, capacity=4, concept_dim=6, nodes=8).to("cpu")
    with torch.no_grad():
        stm._live_buffer[0, 0] = torch.arange(1.0, 7.0, device="cpu")
        stm._live_buffer[0, 1] = torch.arange(11.0, 17.0, device="cpu")
        stm._live_buffer[0, 2] = torch.arange(21.0, 27.0, device="cpu")
        stm._live_chunk_truth[0, 0] = torch.tensor([0.8, 0.0], device="cpu")
        stm._live_chunk_children[0, 2] = torch.tensor([0, 1], device="cpu")
        stm._live_chunk_stack[0, 2] = 0
        stm._live_depth[0] = 1
    stm0, stm1 = stm.export_m0_m1(stream=0)
    assert isinstance(stm0, STM0) and isinstance(stm0, Memory.Ideas)
    assert isinstance(stm1, STM1) and isinstance(stm1, Memory.Relations)
    assert len(stm0) == 3
    assert len(stm1) == 1
    assert stm1.find((OCCURRENCE, 0), (OCCURRENCE, 1)) is not None
    torch.testing.assert_close(stm0.slots[:3].cpu(), stm._live_buffer[0, :3].cpu(), rtol=0, atol=0)
    assert abs(stm0.trust[0].item() - 0.8) < 1e-6

    # STM0 preallocated _working_slots and StoreRow M0/M1 view.
    assert len(stm0._working_slots) == stm0.capacity
    stm0.working[stm0.row_name(0)] = {"sentence_kind": "idea"}
    assert stm0._working_slots[0] == {"sentence_kind": "idea"}
    assert stm0.working.get(stm0.row_name(0)) == {"sentence_kind": "idea"}
    stm0.compact_rows([0])
    assert stm0._working_slots[0] == {"sentence_kind": "idea"}
    stm0.expire()
    assert all(slot is None for slot in stm0._working_slots)
    row_stores = stm._thought_stores[0]
    assert isinstance(row_stores.m0_of(0), STM0) and isinstance(row_stores.m0_of(0), Memory.Ideas)
    assert isinstance(row_stores.m1_of(0), STM1) and isinstance(row_stores.m1_of(0), Memory.Relations)
    assert bool(row_stores.live_mask()[0])


def test_doc_spans_single_owner_and_transient_reset():
    from Models import BaseModel
    from data import Data
    import util

    saved = (torch.get_default_device(), str(util.TheDevice.get()), util.TheCompileBackend, util.TheCompileMode)
    util.init_device("cpu")
    util.init_compile_backend("none")
    util.init_config()
    try:
        model, _ = BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
        ps = model.perceptualSpace
        ispace = model.inputSpace
        assert "doc_spans" not in ps.__dict__
        assert "doc_sources" not in ps.__dict__
        assert "doc_spans" not in ispace.__dict__
        assert "doc_sources" not in ispace.__dict__
        assert ps.doc_spans == [] and ps.doc_sources == []
        from Spaces import Embedding
        if isinstance(ps.subspace.what, Embedding):
            assert ps.doc_spans is ps.subspace.what.doc_spans
            assert ps.doc_sources is ps.subspace.what.doc_sources
        else:
            class _FakeEmb(Embedding):
                def __init__(self):
                    torch.nn.Module.__init__(self)
                    self.doc_spans = [[("a", (0, 1))]]
                    self.doc_sources = [torch.tensor([1], dtype=torch.uint8)]
            fake = _FakeEmb()
            orig_what = ps.subspace.what
            try:
                ps.subspace.what = fake
                assert ps.doc_spans is fake.doc_spans
                assert ps.doc_sources is fake.doc_sources
            finally:
                ps.subspace.what = orig_what

        for name in (
            "_last_sentence_field", "_last_field_cost", "_last_sentence_understanding",
            "_last_output_walk_trace", "_last_output_comparison",
            "_last_thought_comparison", "_last_answer_target",
        ):
            setattr(model, name, object())
        model.dispatch_per_row_reset([True])
        assert model._last_sentence_field is None
        for name in (
            "_last_field_cost", "_last_sentence_understanding",
            "_last_output_walk_trace", "_last_output_comparison",
            "_last_thought_comparison", "_last_answer_target",
        ):
            assert name not in model.__dict__
    finally:
        default_dev, dev_str, backend, mode = saved
        torch.set_default_device(default_dev)
        util.init_device(dev_str)
        util.init_compile_backend(backend)
        util.init_compile_mode(mode)


def test_tree_eval_kernels_cache_and_eager_live_caps():
    from Models import BaseModel
    from data import Data
    import TreeEvaluation
    import util

    saved = (torch.get_default_device(), str(util.TheDevice.get()), util.TheCompileBackend, util.TheCompileMode)
    util.init_device("cpu")
    util.init_compile_backend("none")
    util.init_config()
    try:
        model, _ = BaseModel.from_config(str(ROOT / "data/XOR_grammar.xml"), data=Data())
        lang = model.languageSpace
        first = TreeEvaluation.kernels(lang)
        cached = lang.__dict__.get("_tree_eval_kernels_cache")
        assert isinstance(cached, tuple) and TreeEvaluation.kernels(lang) == first
        assert lang.__dict__.get("_tree_eval_kernels_cache") is cached

        # In-place symbol update must invalidate the cached kernel table.
        symbols = lang.parts_of_speech._operation_symbols
        orig = symbols.clone()
        try:
            with torch.no_grad():
                symbols.fill_(-1)
            assert TreeEvaluation.kernels(lang) == []
        finally:
            with torch.no_grad():
                symbols.copy_(orig)
        assert TreeEvaluation.kernels(lang) == first

        cs = model._concept_owner()
        cs.eval()
        active = torch.ones((1, 2), dtype=torch.bool)
        rows_t = torch.tensor([0], dtype=torch.long)
        blocks = cs._order_caps()[: max(2, int(cs._symbolic_order)) + 1]
        explicit_caps = tuple(max(min(blocks[0], int(cs.outputShape[0])), 2) if i == 0 else min(b, 4) for i, b in enumerate(blocks))
        caps, rows, ids = cs._bind_attended_concepts(active, rows_t, live_caps=explicit_caps)
        assert caps == explicit_caps
        assert rows.shape == (sum(explicit_caps), 2)
        assert ids.shape == (sum(explicit_caps), 2)
    finally:
        default_dev, dev_str, backend, mode = saved
        torch.set_default_device(default_dev)
        util.init_device(dev_str)
        util.init_compile_backend(backend)
        util.init_compile_mode(mode)
