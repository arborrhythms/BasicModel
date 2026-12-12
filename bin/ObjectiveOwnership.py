"""Cost routing: each trained term's owner and its R or A side."""
import torch


PRIMARY = ('reconstruction', 'expectation', 'output', 'attention')


def term_owner(name, category, objective):
    if category == 'grammar':
        return 'generate_lesson' if 'generate.' in name else 'compose_lesson'
    if objective in ('chooser', 'attention', 'compose_lesson', 'generate_lesson'):
        return objective
    if objective in ('expectation', 'intra', 'inter'):
        return 'expectation'
    if objective in ('output', 'prediction', 'policy'):
        return 'output'
    return 'reconstruction'


def default_side(owner):
    return 'A' if owner in ('output', 'generate_lesson', 'chooser') else 'R'


def registry_costs(registry, *, reader_rows=None, expectation_rows=None, definition_rows=None, reader_count=None):
    """Read trained terms from Error, retaining lesson and penalty boundaries."""
    result = {}
    for name, term in registry._terms.items():
        if (not term.get('trained', True) or term['weight'] == 0
                or term['category'] in registry._disabled):
            continue
        category = term['category']
        owner = term_owner(name, category, term.get('objective', category))
        owners = (tuple('penalty.' + owner for owner in PRIMARY) if category == 'reg'
                  else (owner,))
        side = term['side']
        raw = term['weight'] * term.get('multiplier', 1.) * registry._value(term)
        for owner in owners:
            value = raw
            rows = (reader_rows if owner in ('output', 'penalty.output') else
                    expectation_rows if owner in ('expectation', 'penalty.expectation') else None)
            if side != default_side(owner):
                rows = None
            if name == 'reconstruction.definition_fold':
                rows = definition_rows
            if rows is not None:
                # A discarded trial supplies no Adam step, including no
                # momentum-only update from a fabricated zero gradient.
                if torch.compiler.is_compiling():
                    if value.ndim:
                        value = value * rows.to(value)
                    else:
                        value = torch.where(rows.any(), value, value * 0)
                else:
                    if rows is reader_rows:
                        if reader_count is None:
                            reader_count = int(rows.count_nonzero())
                        count = reader_count
                    else:
                        count = int(rows.count_nonzero())
                    if count == 0:
                        continue
                    if value.ndim:
                        value = value * rows.to(value)
                    elif count != rows.numel():
                        raise ValueError('a trial reader cost must retain its batch rows')
            if value.ndim:
                active = registry.row_mask
                value = (value.mean() if active is None else
                         (value * active.to(value)).sum() / active.sum().clamp_min(1))
            key = owner if category == 'reg' or side == default_side(owner) else owner + '.' + side
            result[key] = result.get(key, 0) + value
    return result
