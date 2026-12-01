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


def set_order_zero_weight(owner, row, percept, weight):
    """Write ``row``'s entry on ``percept`` at ``weight`` (zero or above)."""
    from symbol_fixtures import write_place
    write_place(owner.order_zero, int(row), int(percept), float(weight))


def sized_feature(owner, row, tower, value, size, *, negated=False):
    """A declared member (:meth:`add_concept_feature`) whose weights on
    ``row`` over the basic percepts it reaches are written by hand at
    ``size``: for a fixture that needs given sizes. The order-zero Sigma is
    full, so every such entry is there. Nothing tells against a concept of
    order zero, so a member read against (``negated``) is refused."""
    from symbol_fixtures import write_place
    if negated:
        raise ValueError('nothing tells against a concept of order zero; read the denial at order one')
    sigma, basic = owner.install_order_zero(), owner.basic_percepts
    row = int(row)
    frozen = getattr(owner, '_frozen_concepts', None) and row in owner._frozen_rows()
    if tower == 'bp':
        reached = (int(value),)
    else:
        reached = basic.carrying(tower, tuple(value) if isinstance(value, (list, tuple)) else (int(value),))
    if not frozen:
        for percept in reached:
            write_place(sigma, row, percept, float(size))
    added = owner.add_concept_feature(row, tower, value)
    return added or bool(reached and not frozen)
