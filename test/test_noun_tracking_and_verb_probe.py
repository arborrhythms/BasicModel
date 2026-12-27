"""Diagnostic probes for noun tracking with distractors and 2-tick verb delay separation.

Measures two prerequisites for regular ``verb`` (1.80) learning on ``32x32x1`` scenes:
1. Whether a grounded noun (``Felix``) remains recognized when a distractor (``Ciao``)
   is present in the same frame and moves/stays across consecutive ticks.
2. Whether ``owner._delay_state('percept')`` separates moving vs. staying pixel places
   across a 2-tick scene transition via symmetric difference vs. intersection.
"""
from pathlib import Path
from unittest.mock import patch

import torch

from data import Data
import GroundedSequence
from Models import BaseModel
from pretrain_to_age import teach
from SyntheticMath import Example

ROOT = Path(__file__).resolve().parents[1]
CONFIG = str(ROOT / "data" / "MM_early.xml")


def _load_early():
    with patch.dict("os.environ", BASIC_AUTOLOAD="0"):
        model, _ = BaseModel.from_config(CONFIG, data=Data())
    return model


def _present_frame(model, frame):
    with torch.no_grad():
        model.understand(model.inputSpace.prepInput([frame]))
        cue = GroundedSequence.observed(model)
        objects = GroundedSequence.observed_objects(model)
        owner = model._concept_owner()
        carrier = model.conceptualSpace.subspace
        acts = getattr(carrier, "_concept_activations", None)
        ids = getattr(carrier, "_concept_ids", None)
        if (acts is None or ids is None) and getattr(model, "conceptualSpaces", None):
            last_cs = model.conceptualSpaces[-1]
            acts = getattr(last_cs, "_concept_activations", acts)
            ids = getattr(last_cs, "_concept_ids", ids)
        acts_snap = None if acts is None else acts.detach().cpu().clone()
        ids_snap = None if ids is None else ids.detach().cpu().clone()
        delay = owner._delay_state("percept")
        delay_snap = (
            None
            if delay is None
            else tuple(t.detach().cpu().clone() if t is not None else None for t in delay)
        )
        model.End()
        model.flush_word_buffers()
        model.dispatch_soft_reset()
        model.post_tick_compact()
    return cue, objects, acts_snap, ids_snap, delay_snap


def _active_concept_ids(ids_snap, acts_snap, target_ids):
    if ids_snap is None or acts_snap is None:
        return {}
    flat_ids = ids_snap.reshape(-1)
    if flat_ids.numel() == 0 or acts_snap.numel() == 0:
        out = {label: (None if not cids else 0.0) for label, cids in target_ids.items()}
        out["_field"] = (int(flat_ids.numel()), 0)
        return out
    # Collapse trailing evidence dimensions into per-concept magnitude.
    mag = acts_snap.reshape(flat_ids.shape[0], -1).abs().max(dim=1).values
    out = {}
    for label, cids in target_ids.items():
        if not cids:
            out[label] = None
            continue
        target_set = set(int(c) for c in cids)
        hits = [float(mag[i].item()) for i, cid in enumerate(flat_ids.tolist()) if int(cid) in target_set]
        out[label] = max(hits) if hits else 0.0
    n_present = int(sum(1 for c in flat_ids.tolist() if int(c) >= 0))
    n_nonzero = int((mag > 0).sum().item())
    out["_field"] = (n_present, n_nonzero)
    return out


def test_grounded_noun_recognized_alone_and_with_distractors_on_32x32x1():
    model = _load_early()
    try:
        assert tuple(model.inputSpace.scene_shape) == (32, 32, 1)
        assert model._concept_owner().percept_delay is True

        felix_val = 64 / 255.0
        ciao_val = 192 / 255.0
        lessons = [
            Example("paired word and feeling", dict(text="Felix", scalar=felix_val), None),
            Example("paired word and feeling", dict(text="Ciao", scalar=ciao_val), None),
        ]
        for _ in range(3):
            teach(model, lessons, None)

        owner = model._concept_owner()
        felix_wid = owner.interpret.word_for_form("Felix")
        ciao_wid = owner.interpret.word_for_form("Ciao")
        assert felix_wid is not None and ciao_wid is not None
        felix_objs = owner.definitions.objects(felix_wid)
        ciao_objs = owner.definitions.objects(ciao_wid)
        assert felix_objs and ciao_objs
        assert set(felix_objs).isdisjoint(set(ciao_objs))

        targets = {"Felix": felix_objs, "Ciao": ciao_objs}
        scalar_alone = dict(text="", scalar=felix_val)
        alone = dict(text="", scene=[[8, 10, 0, 64]])
        t0 = dict(text="", scene=[[8, 10, 0, 64], [24, 20, 0, 192]])
        t1 = dict(text="", scene=[[11, 10, 0, 64], [24, 20, 0, 192]])

        model.dispatch_per_row_reset([True])
        cue_scalar, objs_scalar, acts_scalar, ids_scalar, _ = _present_frame(model, scalar_alone)
        active_scalar = _active_concept_ids(ids_scalar, acts_scalar, targets)

        model.dispatch_per_row_reset([True])
        cue_alone, objs_alone, acts_alone, ids_alone, _ = _present_frame(model, alone)
        active_alone = _active_concept_ids(ids_alone, acts_alone, targets)

        model.dispatch_per_row_reset([True])
        cue_t0, objs_t0, acts_t0, ids_t0, _ = _present_frame(model, t0)
        active_t0 = _active_concept_ids(ids_t0, acts_t0, targets)
        cue_t1, objs_t1, acts_t1, ids_t1, _ = _present_frame(model, t1)
        active_t1 = _active_concept_ids(ids_t1, acts_t1, targets)

        print(
            f"\n[noun-tracking probe] Felix_objs={felix_objs} Ciao_objs={ciao_objs}"
            f"\n  scalar Felix alone: observed={cue_scalar} objects={objs_scalar} active={active_scalar}"
            f"\n  1-pixel Felix alone: observed={cue_alone} objects={objs_alone} active={active_alone}"
            f"\n  2-pixel t0 (Felix+Ciao): observed={cue_t0} objects={objs_t0} active={active_t0}"
            f"\n  2-pixel t1 (Felix moved+Ciao stayed): observed={cue_t1} objects={objs_t1} active={active_t1}"
        )
        # Measured, not asserted: what the published field reads of each
        # object at each thing's own reading (for less against). The
        # order-zero Sigma tells the two apart by place in most runs and
        # the published field in about half; see the implementation record
        # of doc/plans/2026-12-27-unify-scalar-scene-and-stm-percepts.md.
        def by_place(ids_snap, acts_snap, readings):
            flat = ids_snap.reshape(-1).tolist()
            lanes = acts_snap.reshape(len(flat), -1, 2)
            return {label: [round(float(lanes[flat.index(cids[0]), r, 0] - lanes[flat.index(cids[0]), r, 1]), 5)
                            for r in readings] for label, cids in targets.items() if cids[0] in flat}
        print(
            f"  by place, Felix's pixel alone (reading 1): {by_place(ids_alone, acts_alone, (1,))}"
            f"\n  by place, t0 (Felix at reading 1, Ciao at 2): {by_place(ids_t0, acts_t0, (1, 2))}"
            f"\n  by place, t1 (Felix at reading 1, Ciao at 2): {by_place(ids_t1, acts_t1, (1, 2))}"
        )
        felix, ciao = felix_objs[0], ciao_objs[0]
        # One intensity modality: Felix named beside the words (a scene of
        # one pixel at the box's first place) is Felix at another place.
        assert cue_scalar == (felix,) and cue_alone == (felix,)
        assert [obj for obj, _, _ in objs_scalar[0]] == [felix]
        assert [obj for obj, _, _ in objs_alone[0]] == [felix]
        assert objs_scalar[0][0][1] != objs_alone[0][0][1], "the same object at two places"
        # With a distractor both objects are given, each at its own place.
        # The row's cue is the one attention took, never a third thing: a
        # scene of two is not refused a cue for being two.
        for cue, objs in ((cue_t0, objs_t0), (cue_t1, objs_t1)):
            assert cue[0] in (felix, ciao)
            assert sorted(obj for obj, _, _ in objs[0]) == sorted((felix, ciao))
            assert len({where for _, where, _ in objs[0]}) == 2
        where = lambda objs, wanted: next(at for obj, at, _ in objs[0] if obj == wanted)
        assert where(objs_t0, ciao) == where(objs_t1, ciao), "Ciao stayed"
        assert where(objs_t0, felix) != where(objs_t1, felix), "Felix moved"
        assert where(objs_t0, felix) == where(objs_alone, felix)
        assert objs_t1[0][0][2] > objs_t0[0][0][2], "the second frame is a later moment"
        # The perceived concepts are published with no words to close a tree:
        # the field is no longer empty, and holds both objects.
        for label, active in (("scalar", active_scalar), ("alone", active_alone)):
            assert active["_field"][0] > 0 and active["Felix"] > 0, (label, active)
        for label, active in (("t0", active_t0), ("t1", active_t1)):
            assert active["_field"][0] > 0, (label, active)
            assert active["Felix"] > 0 and active["Ciao"] > 0, (label, active)
    finally:
        model.End()


def test_two_tick_percept_delay_separates_moving_vs_staying_pixel_places():
    model = _load_early()
    try:
        assert tuple(model.inputSpace.scene_shape) == (32, 32, 1)
        assert model._concept_owner().percept_delay is True

        t0 = dict(text="", scene=[[8, 10, 0, 64], [24, 20, 0, 192]])
        t1 = dict(text="", scene=[[11, 10, 0, 64], [24, 20, 0, 192]])

        model.dispatch_per_row_reset([True])
        _present_frame(model, t0)
        _, _, _, _, delay = _present_frame(model, t1)
        assert delay is not None, "Expected percept delay buffer after two ticks"
        current, previous = delay
        assert current is not None and previous is not None
        assert float(current.abs().sum().item()) > 0.0, "Expected non-zero current (t1) percept delay"
        assert float(previous.abs().sum().item()) > 0.0, "Expected non-zero previous (t0) percept delay"

        cur_active = (current[:, 0].abs().sum(dim=-1) > 0)
        prev_active = (previous[:, 0].abs().sum(dim=-1) > 0)
        shared = cur_active & prev_active
        changed = cur_active ^ prev_active

        n_cur = int(cur_active.sum().item())
        n_prev = int(prev_active.sum().item())
        n_shared = int(shared.sum().item())
        n_changed = int(changed.sum().item())

        print(
            f"\n[verb-delay probe] percept_delay shape={tuple(current.shape)}"
            f" t0_active={n_prev} t1_active={n_cur} shared(staying)={n_shared} changed(moving)={n_changed}"
        )
        assert n_shared > 0, "Expected non-empty intersection for staying pixel place"
        assert n_changed > 0, "Expected non-empty symmetric difference for moving pixel place"
    finally:
        model.End()
