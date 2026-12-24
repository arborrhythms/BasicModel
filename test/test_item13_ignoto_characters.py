"""Perception from the ignoto for characters (Item 1.3): no pre-seeded canonical byte classes."""

import pytest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin"
if str(BIN) not in sys.path:
    sys.path.insert(0, str(BIN))
if str(ROOT / "test") not in sys.path:
    sys.path.insert(0, str(ROOT / "test"))

from test_item17_places import model_for


@pytest.mark.usefixtures('property_wholes')
def test_characters_start_at_ignoto_and_divide_via_member_cut(tmp_path, monkeypatch):
    model = model_for(tmp_path, monkeypatch, architecture_overrides={"perceptsFromIgnoto": True})
    try:
        ws = model.wholeSpace
        ps = model.perceptualSpace
        cut = ws.member_cut
        basis = ws.subspace.what.primitive_properties

        # No 9 a-priori property rows when perceptsFromIgnoto=true.
        assert ws.well_known_atoms == {}
        assert set(ws._predicate_rows.keys()) == {0}
        assert not bool(cut.admitted.any())
        assert not bool(basis.observed[0].any())

        # Deliver a short text sample: only seen bytes become admitted.
        text_a, text_b = "cat", "dog"
        seen_bytes = sorted(set((text_a + text_b).encode("utf-8")))
        unseen_byte = ord("z")
        assert unseen_byte not in seen_bytes

        idx = torch.tensor([list(b"cat dog cat dog")], dtype=torch.long)
        spans = ws.stage_analysis_spans(idx, padded=model.word_brackets)
        assert spans is not None and spans.shape[0] == 1
        for b in seen_bytes:
            assert bool(cut.admitted[b])
            assert bool(basis.observed[0, b])
        assert not bool(cut.admitted[unseen_byte])
        assert not bool(basis.observed[0, unseen_byte])

        # PartSpace.seat_bytes admits only observed bytes into radix storage.
        ps.seat_bytes(("cat", "dog"))
        assert int(ps.byte_store_rows[ord("c")]) >= 0
        assert int(ps.byte_store_rows[unseen_byte]) < 0

        # Repeated observations drive MemberCut division on Reset(hard=True).
        with torch.no_grad():
            codes = ws.subspace.what.getW()[:len(seen_bytes)].detach().clone()
            # Give two distinct clusters of units so centroid separation exceeds lbgThreshold cleanly.
            unit_bytes = [b"cat", b"act", b"tac", b"dog", b"god", b"odg"]
            unit_rows = [[0] for _ in unit_bytes]
            unit_codes = torch.zeros(len(unit_bytes), ws.nDim)
            unit_codes[:3, 0] = 1.0
            unit_codes[3:, 1] = 1.0
            for _ in range(8):
                ws.observe_listed_units(unit_rows, unit_codes, unit_bytes)
        ws.Reset(hard=True)
        # MemberCut has admitted the observed bytes and tallied observations on universal property row 0.
        assert int(cut.samples[0]) >= 24
        assert bool(cut.admitted[seen_bytes].all())
    finally:
        model.End()
