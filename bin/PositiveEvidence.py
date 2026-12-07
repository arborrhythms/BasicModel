"""Item 1.4, §10.3: the measure of positive evidence at order zero.

Before item 1.4 a basic percept's row had two lanes, for and against, the
Not of order zero made them one signed value, for less against, and a
concept of order zero was a Sigma over those values. Item 1.4 gives a row
its for lane alone and lets a concept be lowered by a weight below zero on
another percept's row. The two are the same where every row's
against lane is a fixed weighting of the rows' for lanes: with ``a = H f``
at every reading, a concept ``v (f - a)`` is ``v (I - H) f``, signed weights
on positive rows. That was measured before the removal (the plan's §11);
since it, a row's second lane is empty and this module certifies that.

This module measures it on a model: it records what the
order-zero Sigma is given (:func:`record`), and for each row whose against
lane is ever lit finds the weighting (:func:`transfer`). It changes nothing
in the model.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch


@dataclass
class Readings:
    """What the order-zero Sigma was given: each distinct reading once.

    ``lanes`` is ``[N, P, 2]`` over the percept rows ``rows`` (a row the
    reading did not hold reads nothing); ``count`` how often each was given.
    """
    rows: list = field(default_factory=list)
    seen: dict = field(default_factory=dict)
    calls: int = 0

    def add(self, lanes, inputs):
        """One call's ``lanes`` ``[P, B, E, 2]`` over the percepts ``inputs``."""
        self.calls += 1
        if not lanes.numel():
            return
        lanes = lanes.detach().to('cpu', torch.float64)
        flat = lanes.reshape(lanes.shape[0], -1, 2).transpose(0, 1)          # [B * E, P, 2]
        names = [int(row) for row in inputs]
        for reading in flat.unique(dim=0) if len(names) else flat[:0]:
            lit = reading.amax(-1) > 0
            key = tuple((names[p], *reading[p].tolist()) for p in lit.nonzero().flatten().tolist())
            if key:
                self.seen[key] = self.seen.get(key, 0) + 1
        for name in names:
            if name not in self.rows:
                self.rows.append(name)

    def table(self):
        """``[N, P, 2]`` over ``sorted(rows)``, and each reading's count."""
        rows = sorted(self.rows)
        at = {row: p for p, row in enumerate(rows)}
        lanes = torch.zeros(len(self.seen), len(rows), 2, dtype=torch.float64)
        for n, key in enumerate(self.seen):
            for row, positive, negative in key:
                lanes[n, at[row]] = torch.tensor((positive, negative), dtype=torch.float64)
        return rows, lanes, torch.tensor(list(self.seen.values()))


_NONE = object()


@contextmanager
def _hooked(owner, name, hook):
    """``owner``'s method ``name`` replaced by ``hook`` on the instance, and
    put back as it stood: an attribute the instance already had of that
    name (another recorder's, where two are nested) is restored, and
    removed only where there was none."""
    before = vars(owner).get(name, _NONE)
    object.__setattr__(owner, name, hook)
    try:
        yield
    finally:
        if before is _NONE:
            object.__delattr__(owner, name)
        else:
            object.__setattr__(owner, name, before)


@contextmanager
def record(owner):
    """Record every reading given to ``owner``'s order-zero Sigma."""
    readings = Readings()
    read = owner.order_zero_field

    def recorded(lanes, inputs, rows):
        readings.add(lanes, inputs)
        return read(lanes, inputs, rows)
    with _hooked(owner, 'order_zero_field', recorded):
        yield readings


@dataclass
class Carried:
    """How one row's against lane is carried by the for lanes."""
    row: int
    lit: int                 # readings where the against lane is above nothing
    carriers: tuple          # the rows whose for lanes never exceed it
    union: float             # the greatest error of their union
    weights: dict            # the fitted weighting, row -> weight
    fit: float               # its greatest error on every reading
    uncarried: int           # lit readings where no other row is lit for


def _fit(basis, target, *, naive: bool = False):
    if naive:
        return torch.linalg.lstsq(basis, target[:, None], driver='gelsd').solution[:, 0]
    from SigmaPi4 import cgls_solve_free
    basis_t = basis.T
    return cgls_solve_free(
        lambda w: w @ basis_t,
        lambda r: r @ basis,
        target,
        steps=max(64, 4 * min(basis.shape[0], basis.shape[1])),
    )


def transfer(readings, *, tolerance=1e-6):
    """Each row whose against lane is lit, as a weighting of the for lanes.

    Two measures for a row ``p``, each the greatest error over readings:

    - ``union``: the against lane as the union of the for lanes of its
      carriers, the other rows whose for lane never exceeds it (the form the
      first Pi joins against entries by);
    - ``fit``: as the best fixed weighting of every row's for lane (what a
      Sigma can hold), its own included, since a row is also told against
      where its own parts are found outside its whole. A fit through
      fewer distinct readings than rows shows only that those readings do
      not refute it.

    Returns ``(rows, H, report)`` with ``H`` ``[P, P]`` the fitted weighting
    (``a = H f``) and ``report`` a :class:`Carried` for each row.
    """
    rows, lanes, _count = readings.table() if isinstance(readings, Readings) else readings
    positive, negative = lanes[..., 0], lanes[..., 1]
    N, P = positive.shape
    H = torch.zeros(P, P, dtype=torch.float64)
    report = []
    for p in range(P):
        target = negative[:, p]
        if not bool((target > tolerance).any()):
            continue
        others = [q for q in range(P) if q != p]
        carriers = [q for q in others if bool((positive[:, q] <= target + tolerance).all())
                    and bool((positive[:, q] > tolerance).any())]
        union = 1 - (1 - positive[:, carriers]).prod(-1) if carriers else torch.zeros_like(target)
        weights = _fit(positive, target)
        H[p] = weights
        fit = (positive @ weights - target).abs().max()
        lit = target > tolerance
        alone = lit & ~(positive[:, others] > tolerance).any(-1)
        report.append(Carried(rows[p], int(lit.sum()), tuple(rows[q] for q in carriers),
                              float((union - target).abs().max()),
                              {rows[q]: round(float(w), 6) for q, w in enumerate(weights) if abs(float(w)) > tolerance},
                              float(fit), int(alone.sum())))
    return rows, H, report


def positive_weights(sigma, rows, H):
    """The order-zero Sigma's weights over positive rows: ``W (I - H)``,
    ``[concepts, P]`` over the percept rows ``rows``, from its entries as
    built (each ``v`` on a row's signed value)."""
    at = {row: p for p, row in enumerate(rows)}
    W = torch.zeros(sigma.nOutput, len(rows), dtype=torch.float64)
    concepts, inputs, weights = sigma.entries_read()
    for concept, percept, weight in zip(concepts.tolist(), inputs.tolist(),
                                        weights.detach().to('cpu', torch.float64).tolist()):
        if percept in at:
            W[concept, at[percept]] += weight
    return W, W @ (torch.eye(len(rows), dtype=torch.float64) - H)


def concept_error(sigma, readings, H=None):
    """The greatest difference, over every reading and concept, between a
    concept's sum as built (its entries on the rows' signed values) and its
    sum over positive rows alone by the weights of :func:`positive_weights`."""
    rows, lanes, _count = readings.table() if isinstance(readings, Readings) else readings
    if H is None:
        rows, H, _report = transfer((rows, lanes, _count))
    signed, positive = positive_weights(sigma, rows, H)
    built = (lanes[..., 0] - lanes[..., 1]).clamp(-1, 1) @ signed.t()
    return float((built - lanes[..., 0] @ positive.t()).abs().max()) if built.numel() else 0.


def summary(readings, sigma=None):
    """One model's measurement, as a dict that prints."""
    table = readings.table()
    rows, H, report = transfer(table)
    result = dict(calls=readings.calls, readings=len(table[1]), rows=len(rows),
                  against_rows=len(report),
                  union=max((c.union for c in report), default=0.),
                  fit=max((c.fit for c in report), default=0.),
                  uncarried=sum(c.uncarried for c in report))
    if sigma is not None:
        result['concepts'] = concept_error(sigma, table, H)
    return result, report
