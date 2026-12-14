"""Admission of definition edges. Applications have separate grammar contracts."""


def ramsified():
    from util import TheXMLConfig
    return bool(TheXMLConfig.get('architecture.ramsifiedOrders', default=True))


def validate_dependency(target_order, source_order, *, ramsified=None):
    """Return whether the edge must read a previous tick, or reject it."""
    if source_order is None or target_order is None or source_order < 0 or target_order < 1:
        raise ValueError('a definition needs a seated member and a positive-order kind')
    recurrent = source_order >= target_order
    if ramsified is None:
        from util import TheXMLConfig
        ramsified = TheXMLConfig.get('architecture.ramsifiedOrders', default=True)
    if recurrent and ramsified:
        raise ValueError('a ramsified kind collects symbols of lower epistemic levels only')
    return recurrent


def validate_stated(store, stated):
    """Check delayed definition columns before mutating a checkpoint destination."""
    if not store.__dict__.get('_delayed_columns') or stated is None:
        return
    # Sparse host metadata, checked once on restore, never in the tensor loop.
    base = store._room + 1
    targets, cols = (stated >= base).nonzero(as_tuple=True)
    for target, source in zip(targets.tolist(), (stated[targets, cols] - base).tolist(), strict=True):
        validate_dependency(store.row_order(target), store.row_order(source), ramsified=store.ramsified_orders)
