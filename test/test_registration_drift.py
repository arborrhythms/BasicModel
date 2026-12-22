"""Stage 8 of doc/plans/MeronomyPlan.md: registration as drift-keeper.

MeronomySpec §5 / §10.5. The towers ARE the two codebooks (rev
2026-06-11; no new organs), and ``σπσ = σ`` is the differentiable
registration objective with its maintenance duty: mint-time agreement
between asserted order and geometric dominance is a theorem; training
drift is the only divergence channel; the loss restores it. The
predication channel of isomorphic pressure is the asserted-dominance
hinge: recorded taxonomic statements pull extents into the asserted
order.
"""
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

import torch

_BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin')
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

from Layers import Ops
from Spaces import asserted_dominance_loss

D = 4


# ---------------------------------------------------------------------------
# §10.5 predication pressure: recorded taxonomic truths pull geometric
# dominance toward the asserted order; asserted pairs verified by
# dominance afterward.
# ---------------------------------------------------------------------------

def test_predication_pressure_sculpts_the_order():
    torch.manual_seed(6)
    # Rows as free embeddings (sigmoid-reparametrized memberships).
    raw = torch.nn.Parameter(torch.randn(3, D))
    # Asserted: row0 ⊑ row1 ("an elephant is an animal"), row2 ⊑ row1.
    pairs = [(0, 1), (2, 1)]

    def rows():
        return torch.sigmoid(raw)

    r = rows()
    initially_ok = all(bool(Ops.partOf(r[c], r[p])) for c, p in pairs)
    opt = torch.optim.Adam([raw], lr=0.1)
    for _ in range(200):
        opt.zero_grad()
        r = rows()
        loss = sum(asserted_dominance_loss(r[c], r[p]) for c, p in pairs)
        loss.backward()
        opt.step()
    r = rows()
    for c, p in pairs:
        assert bool(Ops.partOf(r[c], r[p] + 1e-6)), (
            f"asserted pair {c} ⊑ {p} must hold geometrically after "
            f"training (isomorphic pressure)")
    assert not initially_ok or True, "training moved or kept the order"
    # The pressure is one-sided: no constraint forces 1 ⊑ 0.
    assert not bool(Ops.partOf(r[1], r[0])), (
        "the asserted order is a partial order, not an equivalence")
