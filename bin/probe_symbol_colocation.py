"""Follow an observed pair through concept pooling, Pi, and the next Sigma."""
import argparse
import json
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from Assessment import _State, preserved
import CandidateField
from Symbols import FieldPi
from SyntheticMath import word


def opening(model, state, stimulus):
    """Observe only the first shared field. Never present the expected answer."""
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    records = {}
    pool, product, compose = FieldPi.field, FieldPi.product, CandidateField.compose

    def pooled(codes, lanes):
        result = pool(codes, lanes)
        if 'pooled' not in records:
            records['lanes'] = lanes[:owner.order_zero.n_candidates].detach().clone()

        return result

    sigma = store.orders[0]
    project = sigma.candidate_symbols

    def multiplied(field, exponents):
        result = product(field, exponents)
        if 'local_pi' not in records:
            records['pooled'] = field.detach().clone()
            records['local_pi'] = result.detach().clone()
        return result

    def projected(result, pi):
        raised = project(result, pi)
        if 'pi' not in records:
            records['pi'] = result.detach().clone()
            # Expand an explicit unit basis only for this diagnostic.
            # The production contraction should already have this meaning.
            basis = torch.eye(len(result), device=result.device, dtype=result.dtype)
            points = basis @ result.flatten(1)
            explicit = sigma.candidate_columns.to(points) @ points
            actual = raised.flatten(1)
            records['sigma'] = raised.detach().clone()
            records['basis_error'] = float((explicit - actual).abs().max())
        return raised

    def observe(cs, values, *, field=None, reading=None):
        if records or field is None:
            return compose(cs, values, field=field, reading=reading)
        records['when'] = field.when[0].tolist()
        records['named_activity'] = bool(field.evidence.any())
        # Keep the actual readings apart to measure the effect of pooling.
        records['readings'] = values.detach().clone()
        with patch.object(FieldPi, 'field', staticmethod(pooled)), \
                patch.object(FieldPi, 'product', staticmethod(multiplied)), \
                patch.object(sigma, 'candidate_symbols', projected):
            return compose(cs, values, field=field, reading=reading)

    with preserved(model, state), patch.object(CandidateField, 'compose', observe):
        model.dispatch_per_row_reset([True])
        model.understand(model.inputSpace.prepInput([stimulus]))
    if 'sigma' not in records:
        raise ValueError('probe needs an active order-zero candidate field and a higher Sigma')
    return records


def compare(records):
    """Compare paired cues with every off-diagonal cue and a cyclic swap."""
    result = {}
    for key in ('readings', 'lanes', 'pooled', 'local_pi', 'pi', 'sigma'):
        def matrix(group):
            # All valid readings in these single-tick probes share an instant.
            return torch.stack([row[group][key].amax(2).flatten().double().cpu() for row in records])
        # Word lengths can differ across cases. Compare each word to
        # itself with the other intensity before reducing across cases.
        change = torch.stack([
            (row['pair'][key] - row['swap'][key]).norm() / row['pair'][key].norm().clamp_min(1e-12)
            for row in records])
        summary = dict(median_relative_swap=float(change.median()))
        # An isolated word and scalar may have different numbers of readings.
        if key in ('pi', 'sigma'):
            names, values = matrix('word'), matrix('scalar')
            similarities = normalize(names) @ normalize(values).T
            mask = torch.eye(len(records), dtype=torch.bool)
            summary.update(matched=float(similarities.diag().mean()),
                           mismatched=float(similarities[~mask].mean()))
        result[key] = summary
    rows = [entry for group in records for entry in group.values()]
    result['max_basis_error'] = max(row['basis_error'] for row in rows)
    result['openings_with_named_activity'] = sum(row['named_activity'] for row in rows)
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
