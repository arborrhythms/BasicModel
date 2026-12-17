"""Follow an observed pair through concept pooling, Pi, and the next Sigma."""
import argparse
import json
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from Assessment import _State, preserved
import IntuitionField
from SyntheticMath import word


def opening(model, state, stimulus):
    """Observe only the first shared field. Never present the expected answer."""
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    records = {}
    original = IntuitionField.observed
    columns = owner._field_pi_columns
    def inspect_columns(layer, field, addresses, delayed, target_order, bands=None, support=None, pools=None, **options):
        result = columns(layer, field, addresses, delayed, target_order, bands, support, pools, **options)
        # A refinement pass can intervene before observed(). It has no
        # timed reading. Keep the most recent timed composition instead,
        # including the scalar join when it supersedes the text opening.
        if not records.get('complete') and target_order == 1 and support is not None:
            records['pi'] = result[0][:store._blocks[0]].detach().clone()
        return result

    def observe(cs, field):
        result = original(cs, field)
        if not records.get('complete'):
            records['when'] = field.when[0].tolist()
            rows = result[1].reshape(-1)
            for order, name in enumerate(('readings', 'sigma')):
                start, end = cs.order_slice(order)
                active = (rows >= start) & (rows < end)
                slab = field.evidence.new_zeros(end - start, *field.evidence.shape[1:])
                slab.index_copy_(0, rows[active] - start, field.evidence[active].detach())
                records[name] = slab
            records['complete'] = True
        return result

    with preserved(model, state), patch.object(owner, '_field_pi_columns', inspect_columns), \
            patch.object(IntuitionField, 'observed', observe):
        model.dispatch_per_row_reset([True])
        model.understand(model.inputSpace.prepInput([stimulus]))
    if 'pi' not in records or 'sigma' not in records:
        raise ValueError('probe needs order zero and a higher Sigma')
    if records['pi'].shape[1:] != records['sigma'].shape[1:]:
        raise ValueError('Pi and Sigma must describe the same opening')
    if store.orders[0].negation.scale:
        # Compare in the same two-lane coordinates after the signed
        # reduction, before the upper Sigma's projection and bias.
        from Layers import signed_lanes
        pi = records['pi']
        records['reduced'] = signed_lanes(pi[..., 0] - pi[..., 1])
    return records


def compare(records):
    """Compare paired cues with every off-diagonal cue and a cyclic swap."""
    result = {}
    stages = ['readings', 'pi', 'sigma']
    if 'reduced' in records[0]['word']:
        stages.insert(2, 'reduced')
    for key in stages:
        def matrix(group):
            # All valid readings in these single-tick probes share an instant.
            return torch.stack([row[group][key].amax(2).flatten().detach().cpu().double() for row in records])
        # Word lengths can differ across cases. Compare each word to
        # itself with the other intensity before reducing across cases.
        change = torch.stack([
            (row['pair'][key] - row['swap'][key]).norm() / row['pair'][key].norm().clamp_min(1e-12)
            for row in records])
        summary = dict(median_relative_swap=float(change.median()))
        # An isolated word and scalar may have different numbers of readings.
        if key != 'readings':
            names, values = matrix('word'), matrix('scalar')
            similarities = normalize(names) @ normalize(values).T
            mask = torch.eye(len(records), dtype=torch.bool)
            summary.update(matched=float(similarities.diag().mean()),
                           mismatched=float(similarities[~mask].mean()),
                           mean_word_norm=float(names.norm(dim=1).mean()),
                           mean_scalar_norm=float(values.norm(dim=1).mean()))
        result[key] = summary
    result['paired_intervals'] = [row['pair']['when'] for row in records]
    return result


def probe(model):
    state = _State(model)
    rows = []
    for i in range(11):
        level = 25 * i / 255.
        rows.append(dict(word=opening(model, state, word(i)),
                         scalar=opening(model, state, dict(text='', scalar=level)),
                         pair=opening(model, state, dict(text=word(i), scalar=level)),
                         swap=opening(model, state, dict(text=word(i), scalar=25*((i+1) % 11)/255.))))
    return compare(rows)


if __name__ == '__main__':
    from Models import BaseModel
    from data import Data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', required=True)
    args = parser.parse_args()
    model, _ = BaseModel.from_config(args.model, data=Data())
    model._tensor_peer_while_eager = True
    try:
        if not model.load_weights(args.checkpoint, require_match=True):
            raise ValueError('could not restore student')
        print(json.dumps(probe(model)))
    finally:
        model.End()
