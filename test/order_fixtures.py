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
    from symbol_fixtures import write_place
    sigma = owner.order_zero
    sign = -1. if float(sigma.entry([int(row)], [int(percept)])[0]) < 0 else 1.
    write_place(sigma, int(row), int(percept), sign * float(weight))


def sized_feature(owner, row, tower, value, size, *, negated=False):
    """A declared member (:meth:`add_concept_feature`) whose weights on
    ``row`` over the basic percepts it reaches are written by hand at
    ``size``, below zero where ``negated``: for a fixture that needs given
    sizes. The order-zero Sigma is full, so every such entry is there."""
    from symbol_fixtures import write_place
    sigma, basic = owner.install_order_zero(), owner.basic_percepts
    row = int(row)
    frozen = getattr(owner, '_frozen_concepts', None) and row in owner._frozen_rows()
    if tower == 'bp':
        reached = (int(value),)
    else:
        reached = basic.carrying(tower, tuple(value) if isinstance(value, (list, tuple)) else (int(value),))
    if not frozen:
        for percept in reached:
            write_place(sigma, row, percept, -float(size) if negated else float(size))
    added = owner.add_concept_feature(row, tower, value, negated=negated)
    return added or bool(reached and not frozen)
