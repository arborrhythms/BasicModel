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
    sign = -1. if float(sigma.w()[entry]) < 0 else 1.
    sigma.set_w(entry, sign * float(weight))
