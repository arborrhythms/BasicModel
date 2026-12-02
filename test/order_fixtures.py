"""Declared fixture forcing until occupation and definition learning supply orders."""
from Spaces import _concept_alloc_of


def force_order(cs, word, order):
    """Record the fixture's order and check it against any structural parts."""
    alloc = _concept_alloc_of(cs)
    cs._declare_concept_row(int(order), int(word))
    alloc.settle(int(word))


def order_zero_reads(owner):
    """What the order-zero concepts read, ``{(row, percept): weight}``:
    the order-zero Sigma's entries on basic percepts' rows."""
    return {(row, percept): weight for row, percept, weight in owner.order_zero_reads()}


def set_order_zero_weight(owner, row, percept, weight, *, negated=False):
    """Write ``row``'s entry on ``percept`` at ``weight``, at or above zero
    (``negated``: on the percept's not-value)."""
    from symbol_fixtures import write_place
    write_place(owner.order_zero, int(row), int(percept), float(weight), negated=negated)


def sized_feature(owner, row, tower, value, size, *, negated=False):
    """A declared member (:meth:`add_concept_feature`) whose weights on
    ``row`` over the basic percepts it reaches are written by hand at
    ``size``, on the percepts' not-values where ``negated``: for a fixture that needs given
    sizes. A literal on a basic percept is stated, so the row reads it; one
    over a boundary is wired into the row's list by hand where it is not
    read (:func:`symbol_fixtures.wire_more`)."""
    from symbol_fixtures import wire_more, write_place
    sigma, basic = owner.install_order_zero(), owner.basic_percepts
    row = int(row)
    frozen = getattr(owner, '_frozen_concepts', None) and row in owner._frozen_rows()
    if tower == 'bp':
        reached = (int(value),)
    else:
        reached = basic.carrying(tower, tuple(value) if isinstance(value, (list, tuple)) else (int(value),))
    added = owner.add_concept_feature(row, tower, value, negated=negated)
    if not frozen:
        wire_more(owner, row, *reached)
        for percept in reached:
            write_place(sigma, row, percept, float(size), negated=bool(negated))
    return added or bool(reached and not frozen)
