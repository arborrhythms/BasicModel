from action_fixtures import action_with_basis
"""Focused persistence tests for host-side learned structure.

Concept ids, relation records and word-keyed mereology registries are plain
Python state by design, so ``state_dict`` cannot cover them.  These tests pin
the integrated checkpoint sidecar that keeps a resume from re-minting them.
"""

import os
import sys
import types

os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BIN = os.path.join(_ROOT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

import torch

import Models
from Layers import ConceptAllocator


def _allocator():
    return ConceptAllocator(
        layer_sizer=lambda _order: (
            9, 8, torch.device("cpu"), None),
        order_cap=lambda: 2,
    )


def _model_with(cs, ws):
    if not hasattr(cs, 'nVectors'):
        cs.nVectors = cs._concept_allocator.layer().nOutput
    if not hasattr(cs, '_order_caps'):
        cs._order_caps = lambda: (4, 4)
    if not hasattr(cs, 'order_slice'):
        cs.order_slice = lambda order: (4*order, 4*(order+1))
    if not hasattr(cs, 'definitions'):
        cs.definitions = cs._concept_allocator.definitions
    from Memory import MediumTermMemory
    if not hasattr(cs, 'mtm'):
        cs.mtm = MediumTermMemory(64, horizon=16)
    if not hasattr(cs, 'similarity_codebook'):
        cs.similarity_codebook = types.SimpleNamespace(W=torch.zeros(1, 8))
    model = Models.BaseModel()
    model.name = "StructuralCheckpointTest"
    model.spaces = []
    model.conceptualSpaces = [cs]
    model.wholeSpace = model.propertySpace = ws
    return model


def _two_orders():
    """An allocator whose store has rows of order one (0..3) and of order
    two (4..7), so that a concept of order two reads one of order one as it
    is: a statement on a column of the reader's own order or above raises
    the reader (:meth:`Layers.ConceptStore._raised`)."""
    alloc = _allocator()
    alloc.order_blocks = lambda: (0, 4, 4)
    return alloc


def test_integrated_checkpoint_restores_allocator_and_identity_caches(tmp_path):
    alloc = _two_orders()
    word, obj, kind = (alloc.new_concept() for _ in range(3))
    alloc.add(word, "part", 7)
    alloc.add(word, "whole", 41)
    alloc.add(obj, "part", -1)
    alloc.add(obj, "whole", 0)
    alloc.layer().embed_pair(
        kind, whole_ref=("sym", word), part_ref=("sym", obj))
    alloc.settle(kind)
    alloc.relate_idx[(7, 41)] = word
    alloc.singletons.add(obj)
    alloc.identity[word] = (7, 41)

    layer = alloc.layer()
    layer.assign_row(("concept", word), capacity=4, base=0)
    layer.assign_row(("concept", kind), capacity=4, base=4)
    # Row 5, of order two, reads the word's own symbol, of order one, made
    # with its row.
    column = layer.column_of_thing(('sym', layer.symbol_table.of(word)))
    from symbol_fixtures import write_entry
    write_entry(layer, 5, column, 0.625)

    cs = types.SimpleNamespace(
        _concept_allocator=alloc,
        _autobound_percept_ids={7},
        _recognized_words={"cat": 7},
        _words_concept_id=word,
        _percept_word_concept={7: (word, obj)},
        _object_word_concept={obj: word},
        _priming_bridge={word: (frozenset({7}), 41)},
        _frozen_concepts={word},
        _frozen_named={"words": word},
        _concept_admission_drops={"word/object": 2},
    )
    ws = types.SimpleNamespace(
        _word_whole_ss={"cat": 41},
        _mereology_raised={41},
        _property_class_whole={(1, 3): 44},
        _anchored_pids={7: "operator"},
        _pending_words_summary=[(41, 1)],
        _standalone_run_bytes={ord("c")},
        _lbg_disp_sum={41: torch.tensor([1.0, 2.0])},
        _lbg_disp_sum_sq={41: torch.tensor([1.0, 4.0])},
        _lbg_count={41: 3},
    )
    source = _model_with(cs, ws)
    path = tmp_path / "structure.ckpt"
    source.save_weights(path)

    saved = torch.load(path, map_location="cpu", weights_only=False)
    # §50 item 102: v3 explicitly requires creation-observation stamps.
    assert saved["structural_extras"]["version"] == 3
    # Count-based WS raising is deleted; even a stale source attribute must
    # not be saved beside the live concept-id and refinement state.
    assert "whole_spaces" not in saved["structural_extras"]
    assert "_mereology_raised" not in saved["structural_extras"]["whole_properties"][0]["attributes"]

    restored_alloc = _two_orders()
    restored_cs = types.SimpleNamespace(_concept_allocator=restored_alloc)
    restored_ws = types.SimpleNamespace()
    target = _model_with(restored_cs, restored_ws)
    assert target.load_weights(path)

    assert not hasattr(restored_alloc, "joint")
    # d2d446ceaf lists a concept's part records before its whole records.
    assert restored_alloc.records(kind) == alloc.records(kind) == [
        ("part", ("sym", obj)), ("whole", ("sym", word))]
    assert restored_alloc.layer()._tensor_rows == layer._tensor_rows
    assert restored_alloc.layer()._tensor_row_keys == layer._tensor_row_keys
    assert restored_alloc.layer()._row_next == layer._row_next
    assert restored_alloc.layer()._rows == [5]
    assert restored_alloc.layer()._cols == [column]
    assert restored_alloc.layer().column_rows(column) == (0,)
    torch.testing.assert_close(
        restored_alloc.layer().values.detach(), torch.tensor([0.625], device="cpu"))
    assert not hasattr(restored_cs, "_joint_concepts")
    assert not hasattr(restored_cs, "_percept_word_concept")
    assert restored_cs._recognized_words == {"cat": 7}
    assert restored_cs._concept_admission_drops == {"word/object": 2}

    for retired in ('_word_whole_ss', '_mereology_raised', '_property_class_whole',
                    '_anchored_pids', '_lbg_disp_sum'):
        assert not hasattr(restored_ws, retired)
    assert restored_ws._standalone_run_bytes == {ord('c')}

    # The monotonic allocator resumes above every restored id. A repeat lookup
    # therefore reuses the checkpoint's identity instead of colliding/reminting.
    assert restored_alloc.new_concept() > kind


def test_weights_path_environment_override_is_project_relative(monkeypatch):
    from Environment import Environment
    model = Models.BaseModel()
    environment = Environment()
    monkeypatch.setenv("BASIC_WEIGHTS_PATH", "output/isolated-15m.ckpt")
    expected = os.path.join(
        Models.ProjectPaths.PROJECT_DIR, "output", "isolated-15m.ckpt")
    assert environment.checkpoint_path(model) == os.path.abspath(expected)
    assert environment.checkpoint_path(model, suffix="emergency").endswith(
        "isolated-15m.emergency.ckpt")


def test_wall_clock_cap_returns_through_normal_trial_tail(monkeypatch):
    """A partial epoch still returns the fixed trial shape used by run()."""
    model = Models.BasicModel()
    model.name = "DeadlineTest"
    model.cfg = model.load_config(os.path.join(_ROOT, "data", "model.xml"))
    model.symbolSpace = None
    model.reversible = False

    model.getOptimizer = types.MethodType(
        lambda self, lr=0.01: object(), model)
    model.set_sigma = types.MethodType(lambda self, _sigma: None, model)

    def _one_partial_epoch(self, **_kwargs):
        assert self._training_deadline_monotonic == 115.0
        self._training_deadline_reached = True
        return torch.tensor(1.0), torch.tensor(2.0), [], []

    model.runEpoch = types.MethodType(_one_partial_epoch, model)
    monkeypatch.setattr(Models.time, "monotonic", lambda: 100.0)
    monkeypatch.setenv("BASIC_MAX_SECONDS", "15")
    monkeypatch.delenv("BASIC_RUN_TEST", raising=False)
    monkeypatch.setattr(Models.TheReport, "plotLoss", lambda *_a, **_k: None)
    monkeypatch.setattr(Models.TheReport, "mnistReport", lambda *_a, **_k: 0)

    accuracy = model.runTrial(numEpochs=3, batchSize=1, lr=0.01)
    assert accuracy == [0.0, 0.0, 0.0]
    assert model._training_deadline_reached is True


def test_verb_group_metadata_survives_native_weight_restore(tmp_path):
    from IndependentComponents import _unpack_state
    from MeaningKernels import MeaningAction
    source = _model_with(types.SimpleNamespace(_concept_allocator=_allocator()), types.SimpleNamespace())
    source.action = action_with_basis(8, capacity=2)
    for occurrence in range(3):
        source.action.groups.observe(7, occurrence, (.2, .3), .2)
    source.action.groups.observe(8, 4, (.2, .3), .2)
    path = tmp_path / 'verb-groups.ckpt'
    source.save_weights(path)
    target = _model_with(types.SimpleNamespace(_concept_allocator=_allocator()), types.SimpleNamespace())
    target.action = action_with_basis(8, capacity=2)
    assert target.load_weights(path, require_match=True)
    assert _unpack_state(target.action.groups.get_extra_state()) == _unpack_state(source.action.groups.get_extra_state())
    # The first swap freeze's dictionary is a supported input envelope.
    saved = torch.load(path, weights_only=False)
    saved['state_dict']['action.groups._extra_state'] = _unpack_state(saved['state_dict']['action.groups._extra_state'])
    torch.save(saved, path)
    assert target.load_weights(path, require_match=True)
    assert _unpack_state(target.action.groups.get_extra_state()) == _unpack_state(source.action.groups.get_extra_state())
