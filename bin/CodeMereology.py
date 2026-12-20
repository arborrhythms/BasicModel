"""Item 1.0 reference algebra on aligned codes. No tree, allocator or model state.

Callers supply a single legal comparison domain and a single published revision.
Structural coordinates are nonnegative and nonempty. All rows represent live
things. Missing evidence must be withheld before entering a structural query.
"""
import torch
from FieldLogic import reduce


def cross_order_codes(owner, rows, *, percept_rows=None):
    """Option A cross-order decoder: project concept rows from any order via
    monotone two-channel reverse flow (Salience.reverse_lanes) onto the single
    common Order-0 / basic-percept basis ``[len(rows), R0]``."""
    from Salience import reverse_lanes
    rows_t = torch.as_tensor(rows, dtype=torch.long)
    device = owner.similarity_codebook.W.device
    V = int(owner.nVectors)
    B = int(rows_t.shape[0])
    promoted = getattr(owner.basic_percepts, 'promoted_rows', None)
    if percept_rows is not None:
        target = torch.as_tensor(percept_rows, dtype=torch.long, device=device)
    elif promoted:
        target = torch.tensor(sorted(promoted), dtype=torch.long, device=device)
    else:
        idx_map = getattr(owner.basic_percepts, 'index', None)
        count = len(idx_map) if idx_map is not None else int(owner.basic_percepts.capacity)
        target = torch.arange(count, dtype=torch.long, device=device)
    if not B or not len(target):
        return owner.similarity_codebook.W.new_zeros((B, len(target)))
    concepts = owner.similarity_codebook.W.new_zeros((V, B, 1, 2))
    concepts[rows_t.to(device), torch.arange(B, device=device), 0, 0] = 1.0
    decoded = reverse_lanes(owner, concepts, target, charted=False)
    # Return the unsigned for-lane support [len(rows), R0] on the shared basis.
    return decoded[:, :, 0, 0].T


def part(a, b):
    return (a <= b).all(-1)


def whole(a, b):
    return part(b, a)


def proper_part(a, b):
    return part(a, b) & ~whole(a, b)


def equal(a, b):
    return part(a, b) & whole(a, b)


def degree(a, b):
    """Directed shared mass. Only meaningful on a common measured basis."""
    mass = a.sum(-1)
    return torch.minimum(a, b).sum(-1) / torch.where(mass > 0, mass, 1.)


def copart(a, b):
    return 1 - degree(b, a)


def parts(a, inventory):
    return part(inventory, a.unsqueeze(-2))


def wholes(a, inventory):
    return whole(inventory, a.unsqueeze(-2))


def overlap(a, b, inventory):
    return parts(a, inventory) & parts(b, inventory)


def underlap(a, b, inventory):
    return wholes(a, inventory) & wholes(b, inventory)


def boundary(i, j, direct):
    """Direct constituent bits [whole, constituent]. Return exact two-member wholes."""
    return direct[..., i] & direct[..., j] & (direct.sum(-1) == 2) & (i != j)


def faces(cells, spatial_domain):
    """Integer unit cells. Domain -1 excludes ungrounded and sub-2D readings."""
    same = spatial_domain[:, None] == spatial_domain[None, :]
    return same & (spatial_domain[:, None] >= 0) & (
        (cells[:, None] - cells[None, :]).abs().sum(-1) == 1)


def connected(a, b, inventory, contact):
    """Return participating constituent seats. Contact is symmetric face adjacency."""
    x, y = parts(a, inventory), parts(b, inventory)
    return ((x & y) | (x & (contact & y.unsqueeze(-2)).any(-1))
            | (y & (contact & x.unsqueeze(-2)).any(-1)))


def intersection(x, y):
    return reduce(torch.stack((x, y), -2), operation='intersection', dim=-2)


def union(x, y):
    return reduce(torch.stack((x, y), -2), operation='union', dim=-2)


def fusion(codes):
    """Ambient join. May have no representative in the inventory."""
    return codes.amax(-2)


def complement(x, y):
    """Remove x from y on aligned basic evidence [..., constituent, pole]."""
    xp, xn = x.unbind(-1)
    yp, yn = y.unbind(-1)
    outside = (xp > yp).any(-1)
    retained = torch.maximum((yp - xp).relu(), torch.minimum(yp, xn))
    opposed = torch.maximum(yn, torch.minimum(yp, xp))
    return torch.stack((retained, opposed), -1).masked_fill(outside[..., None, None], 0)


def identity(x, y):
    """Internal on lower profiles, external on upper, referential on resolved ones."""
    if x.shape[-2] == 0:
        return (x + y).sum(-2)
    known = x.ne(0).any((-2, -1)) & y.ne(0).any((-2, -1))
    difference = (x - y).abs().flatten(-2).amax(-1).clamp_max(1)
    return torch.stack((1 - difference, difference), -1) * known[..., None]


class CodeDomain:
    """Frozen structural comparison domain for one inventory revision.

    Native coordinates are comparable only inside an order. Decode once
    at publication, never while asking about a pair. No stored closure.
    """

    def __init__(self, ids, orders, native, decoded):
        self.ids = ids.detach().clone()
        self.orders = orders.detach().clone()
        self.native = native.detach().clone()
        self.decoded = decoded.detach().clone()
        if ids.ndim != 1 or not len(ids) or len(ids.unique()) != len(ids) or orders.shape != ids.shape:
            raise ValueError('one native seat per identity required')
        for codes in (native, decoded):
            if codes.ndim != 2 or len(codes) != len(ids) or not (
                    ((codes >= 0) & (codes <= 1)).all() and codes.any(-1).all()):
                raise ValueError('unlicensed or empty structural code')

    @classmethod
    @torch.no_grad()
    def snapshot(cls, owner, rows, *, percept_rows=None):
        from ConceptPlacement import positions
        native = positions(owner)[list(rows)]
        ids = torch.tensor([owner.concept_id_at_row(r) for r in rows], device=native.device)
        orders = ids.new_tensor([owner._row_order(r) for r in rows])
        decoded = (cross_order_codes(owner, rows, percept_rows=percept_rows)
                   if len(orders.unique()) > 1 else native)
        # A positive common change of units preserves every comparison.
        decoded = decoded / decoded.amax(0).clamp_min(1)
        return cls(ids, orders, native, decoded)

    def witnesses(self, indices, *, downward):
        """Query by inventory position. Preserve leading query dimensions."""
        compare = parts if downward else wholes
        same = self.orders[indices][..., None] == self.orders
        return torch.where(same, compare(self.native[indices], self.native),
                           compare(self.decoded[indices], self.decoded))


@torch.no_grad()
def inclusion_errors(codes, orders, included, *, tile=64):
    """Audit a proposed common embedding against an independent inclusion oracle.

    Both matrices use [part, whole]. Count lost and invented inclusions by
    source/target order, including reverse comparisons and distinct identities
    with equal coordinates. Never treat an empty code as the universal part.
    """
    n = len(orders)
    if (not n or codes.ndim != 2 or len(codes) != n or orders.shape != (n,)
            or included.shape != (n, n) or included.dtype != torch.bool or tile < 1):
        raise ValueError('expected aligned codes, orders and boolean inclusion matrix')
    if not ((codes >= 0) & (codes <= 1)).all() or not codes.any(-1).all() or (orders < 0).any():
        raise ValueError('expected nonempty cube codes and seated orders')
    levels = int(orders.max()) + 1
    totals = orders.new_zeros(2, levels * levels, dtype=torch.long)
    for start in range(0, n, tile):
        block = slice(start, start + tile)
        actual = part(codes[block, None], codes)
        group = orders[block, None].long() * levels + orders.long()
        expected = included[block]
        errors = torch.stack((expected & ~actual, actual & ~expected))
        totals.scatter_add_(1, group.flatten().expand(2, -1), errors.flatten(1).long())
    return totals.view(2, levels, levels)
