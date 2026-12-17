"""CPU diagnostic for Sigma placement. Does not change the training rule.

Train eleven paired examples, replay their opening activations with alternative
rules, then compare the same isolated probes using the same learned weights.
"""
import argparse
import json
import secrets
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from Assessment import _State
from Models import BaseModel
from SyntheticMath import examples, word, ECHO_LEARNING_RATE
from data import Data
from pretrain_to_age import teach, save_checkpoint
from probe_symbol_colocation import opening


def interaction(activity, balanced=False):
    """One stream, one order, [instants, seats]. Center each seat in time."""
    excess = activity - activity.mean(0)
    c = excess.T @ excess / len(activity)
    c.fill_diagonal_(0)
    if not balanced:
        return c
    # Retain equal total attraction and repulsion at each head by reducing
    # only the stronger side. Never amplify a weak head to unit strength.
    positive, negative = c.relu(), (-c).relu()
    p, n = positive.sum(1, keepdim=True), negative.sum(1, keepdim=True)
    shared = torch.minimum(p, n)
    return positive * (shared / torch.where(p > 0, p, 1)) - negative * (shared / torch.where(n > 0, n, 1))


def move(initial, coefficients, rate, steps):
    """Simultaneous displacements in one space, preserving the existing radius."""
    radius = initial.norm(dim=1, keepdim=True)
    direction = normalize(initial)
    for _ in range(steps):
        delta = coefficients @ direction - coefficients.sum(1, keepdim=True) * direction
        direction = normalize(direction + rate * delta)
    return direction * radius


def student(config, checkpoint):
    model, _ = BaseModel.from_config(str(config), data=Data())
    model._tensor_peer_while_eager = True
    if checkpoint and not model.load_weights(str(checkpoint), require_match=True):
        raise ValueError('checkpoint does not match configuration')
    return model


def capture(model, path):
    owner = model._concept_owner()
    initial = owner.similarity_codebook.mereology.placement.clone()
    records = []
    from IntuitionField import observed
    columns = owner._field_pi_columns
    signals = {}

    def watch(layer, field, addresses, delayed, target_order, bands=None, support=None, pools=None, **options):
        result = columns(layer, field, addresses, delayed, target_order, bands, support, pools, **options)
        if support is not None and field.shape[2] == 2 and target_order:
            # The scalar join recomposes the opening before it is observed.
            # Save the principal symbol's scalar response in its source order.
            order = target_order - 1
            if order not in signals:
                lo, hi = owner.order_slice(order)
                signals[order] = result[0][lo:hi, 0, :, 0].detach().amax(-1)
        return result

    def record(space, field):
        knowing, rows = observed(space, field)
        evidence = field.evidence.detach()
        if space is owner and evidence.shape[1:3] == (1, 2):
            if not field.when[0, 0].equal(field.when[0, 1]):
                raise ValueError('expected a simultaneous word and scalar')
            records.append((rows.clone(), evidence.clone(), signals.copy()))
            signals.clear()
        return knowing, rows

    optimizer = model.getOptimizer()
    model._optimizer = optimizer
    for group in optimizer.param_groups:
        group['lr'] = min(group['lr'], ECHO_LEARNING_RATE)
    cases = [c for c in examples('number names', 'train', secrets.randbits(63), 11,
                                 model.inputSpace.scene_shape) if c.task == 'paired word and feeling']
    with patch('IntuitionField.observed', record), patch.object(owner, '_field_pi_columns', watch):
        teach(model, cases, optimizer)
    if len(records) != 11:
        raise ValueError('expected eleven opening observations')
    save_checkpoint(model, str(path))
    return initial, records


def cosine(x):
    x = normalize(x.detach().cpu().double())
    return float((x @ x.T)[~torch.eye(len(x), dtype=torch.bool, device=x.device)].mean())


@torch.no_grad()
def replay(model, initial, records):
    from util import TheXMLConfig
    owner = model._concept_owner()
    geometry = owner.similarity_codebook.mereology
    actual = geometry.placement.clone()
    store = owner._concept_allocator.layer(0)
    rate = float(TheXMLConfig.space('ConceptualSpace', 'placementRate'))
    frozen = owner._frozen_rows()
    # This experiment moves only the ordinary anonymous Sigma heads.
    # Both modalities share a tick. Use the for lane only.
    readings = initial.new_zeros(len(records), owner.nVectors, 2)
    for i, (rows, values, _) in enumerate(records):
        ids = rows.flatten()
        readings[i].index_copy_(0, ids[ids >= 0], values[ids >= 0, 0, :, 0].to(initial))
    variants = {'trained': actual, 'initial': actual.clone()}
    for name in ('centered', 'balanced', 'sigma_scaled', 'pi_centered', 'pi_scaled'):
        variants[name] = actual.clone()
    results = {name: [] for name in variants}
    for order, sigma in enumerate((owner.order_zero, *store.orders)):
        ids = sigma.candidate_seats
        if not len(ids):
            continue
        if any(int(row) in frozen for row in ids):
            raise ValueError('experiment requires writable full rows')
        variants['initial'][ids] = initial[ids]
        pair = readings[:, ids]

        def update(offset, balanced, scaled):
            evidence = torch.maximum(pair[..., 0], pair[..., 1].roll(offset, 0))
            c = interaction(evidence.detach().cpu().double(), balanced)
            if scaled:
                # A shared gain for this order preserves relative row strength.
                c = c / c.abs().sum(1).max().clamp_min(torch.finfo(c.dtype).tiny)
            return move(initial[ids].detach().cpu().double(), c, rate, len(records))

        for name, table in variants.items():
            info = {}
            if name.startswith('pi_'):
                if not store.field_pi[order].n_candidates:
                    results[name].append(None)
                    continue
                lo, _ = owner.order_slice(order)
                evidence = torch.stack([r[2][order][ids - lo] for r in records])
                c = interaction(evidence.detach().cpu().double(), balanced=name == 'pi_scaled')
                info.update(positive=int((c > 0).sum()), negative=int((c < 0).sum()))
                if name == 'pi_scaled':
                    c = c / c.abs().sum(1).max().clamp_min(torch.finfo(c.dtype).tiny)
                table[ids] = move(initial[ids].detach().cpu().double(), c, rate, len(records)).to(table)
            elif name in ('centered', 'balanced', 'sigma_scaled'):
                shifted = [update(k, name != 'centered', name == 'sigma_scaled') for k in range(len(records))]
                correct = shifted[0]
                table[ids] = correct.to(table)
                info['shift_distance'] = float(torch.stack([(x - correct).norm() for x in shifted[1:]]).mean())
            info.update(cosine=cosine(table[ids]), displacement=float((table[ids] - initial[ids]).norm()))
            results[name].append(info)
    print(json.dumps(dict(orders=results)), flush=True)
    for name, table in variants.items():
        geometry.placement.copy_(table)
        geometry.placement_dirty.fill_(True)
        for reader in (model.shared_encoding, model.inputSpace.look_network, model.outputSpace.motor_network):
            reader.clear_caches()
        state = _State(model)
        names = [opening(model, state, word(i)) for i in range(11)]
        values = [opening(model, state, dict(text='', scalar=25*i/255)) for i in range(11)]
        report = {}
        for key in ('pi', 'sigma'):
            a, b = [normalize(torch.stack([r[key].amax(2).flatten().detach().cpu().double() for r in group]))
                    for group in (names, values)]
            scores = a @ b.T
            mask = torch.eye(11, dtype=torch.bool, device=scores.device)
            report[key] = dict(gap=float(scores.diag().mean() - scores[~mask].mean()),
                               nearest=int((scores.argmax(1) == torch.arange(11, device=scores.device)).sum()))
        print(json.dumps({name: report}), flush=True)
    geometry.placement.copy_(actual)
    geometry.placement_dirty.fill_(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('data/MM_early.xml'))
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'paired.ckpt'
        model = student(args.model, args.resume)
        try:
            initial, records = capture(model, path)
        finally:
            model.End()
        model = student(args.model, path)
        try:
            replay(model, initial, records)
        finally:
            model.End()


if __name__ == '__main__':
    main()
