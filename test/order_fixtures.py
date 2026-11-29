"""Declared fixture forcing until occupation and definition learning supply orders."""
from Spaces import _concept_alloc_of


def force_order(cs, word, order):
    """Record the fixture's order and check it against any structural parts."""
    alloc = _concept_alloc_of(cs)
    cs._declare_concept_row(int(order), int(word))
    alloc.settle(int(word))


def order_zero_reads(owner):
    """What the order-zero concepts read, ``{(row, percept, negated):
    weight}``: the order-zero Sigma's entries on basic percepts' rows."""
    return {(row, percept, negated): weight for row, percept, negated, weight in owner.order_zero_reads()}


def set_order_zero_weight(owner, row, percept, weight):
    """Write the size of ``row``'s entry on ``percept``, keeping its side of zero."""
    sigma = owner.order_zero
    entry = sigma.find(int(row), int(percept))
    sign = -1. if float(sigma.w().detach()[entry]) < 0 else 1.
    sigma.set_w(entry, sign * float(weight))


def sized_feature(owner, row, tower, value, size, *, negated=False):
    """A declared member (an edge, :meth:`add_concept_feature`) whose
    entries not yet held on ``row`` are first written at ``size``, below
    zero where ``negated``, placed as a written entry is (a diagonal where
    its slots allow): for a fixture that needs given sizes."""
    sigma, basic = owner.install_order_zero(), owner.basic_percepts
    row = int(row)
    frozen = getattr(owner, '_frozen_concepts', None) and row in owner._frozen_rows()
    if tower == 'bp':
        reached = (int(value),)
    else:
        reached = basic.carrying(tower, tuple(value) if isinstance(value, (list, tuple)) else (int(value),))
    fresh = [p for p in reached if sigma.find(row, p) is None]
    if not frozen:
        for percept in fresh:
            sigma.add(row, percept, float(size), negated=bool(negated))
    added = owner.add_concept_feature(row, tower, value, negated=negated)
    return added or bool(fresh and not frozen)
