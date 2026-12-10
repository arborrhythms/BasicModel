"""The named PartOf helpers must share the public query evidence domain."""
from Memory import Ideas
from types import SimpleNamespace

import torch
from test_reference_close import known_concept

from Memory import LTM0
from reasoning import TruthGroundedReasoner
from test_cs_symbol_table import _cs


def test_public_part_helpers_cannot_accept_geometric_or_world_row_evidence():
    a, b = torch.eye(8)[:2]
    store = Ideas(24, percept_width=0, capacity=1024, relation_capacity=8192, address_domain='stm-v1', working=True)
    from Meaning import ConceptualMeaning
    store.append_meaning(ConceptualMeaning.from_payload(torch.stack((a, torch.ones(8), b)).flatten()[None],
        depth=1, layout='infix'),  trust=1)
    reasoner = TruthGroundedReasoner(store=store)
    assert reasoner.is_part_direct(a, torch.ones(8)) is None
    assert reasoner.is_part(a, b) == []
    assert reasoner.wholes(a) == reasoner.parts(b) == []


def test_public_part_helpers_follow_typed_links_without_world_materialization():
    cs = _cs()
    a, b, c = (("sym", known_concept(cs, torch.ones(cs.nDim))) for _ in range(3))
    cs.add_whole(a[1], b)
    cs.add_whole(b[1], c)
    store = LTM0(cs.nDim)
    reasoner = TruthGroundedReasoner(SimpleNamespace(conceptualSpace=cs), store=store)
    assert reasoner.is_part_direct(a, b) == (1., "taxonomy")
    assert len(reasoner.is_part(a, c, materialize=True)[0]["path"]) == 2
    assert reasoner.wholes(a)[0]["reference"] == b
    assert reasoner.parts(c)[0]["reference"] == b
    assert len(store) == 0
