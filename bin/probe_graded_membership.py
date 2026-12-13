"""CPU ablation of full Sigma and Pi row budgets and graded sibling placement.

Each arm starts from the same saved student and sees the same lesson order.
All changes are scoped to disposable models. Sparse rows are unchanged.
"""
import argparse
import json
import secrets
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from ConceptEvidence import coincidence, simultaneous
from SyntheticMath import ECHO_LEARNING_RATE, examples
from pretrain_to_age import save_checkpoint, teach
from probe_concept_movement import cosine, student
from verify_number_naming import measure


def budget(weights, sparse=False):
    """L1 rescaling, optionally projecting overshoots onto the unit ball."""
    total = weights.abs().sum(1, keepdim=True)
    scaled = weights / torch.where(total > 0, total, 1.)
    if not sparse:
        return scaled
    # Euclidean projection of magnitudes onto the simplex. A row that
    # undershoots is rescaled to preserve its zeros.
    projected = weights.sign() * simplex(weights.abs())
    return torch.where(total > 1, projected, scaled)


def simplex(weights):
    """Closest nonnegative exponents of unit sum, even for a silent row."""
    ordered = weights.sort(dim=1, descending=True).values
    k = torch.arange(1, 1 + weights.shape[1], device=weights.device)
    threshold = ((ordered.cumsum(1) - 1) / k).amax(1, keepdim=True)
    return (weights - threshold).relu()


def layers(owner):
    return (owner.order_zero, *owner._concept_allocator.layer(0).orders)


def inputs(sigma):
    if not hasattr(sigma, 'source_range'):
        return slice(None)
    lo, hi = sigma.source_range
    # The bias and unit-delay columns are legal, other current orders are not.
    ids = torch.arange(sigma.nInput, device=sigma.candidate_weight.device)
    return ((ids >= lo) & (ids < hi)) | (ids >= sigma._bias_column)


@torch.no_grad()
def constrain(owner, sparse, *, products=None):
    if products not in (None, 'rescale', 'simplex'):
        raise ValueError('unknown Pi budget')
    for sigma in layers(owner):
        cols = inputs(sigma)
        weights = sigma.candidate_weight
        weights[:, cols] = budget(weights[:, cols], sparse)
    if products:
        for pi in owner._concept_allocator.layer(0).field_pi:
            if hasattr(pi, 'full_start'):
                w = pi.candidate_weight
                if products == 'simplex':
                    w.copy_(simplex(w))
                    continue
                # Only positive powers enter the product. Keep dormant
                # parameters intact and leave a silent product silent.
                w.copy_(torch.where(w > 0, budget(w.relu()), w))


def affinities(head, parent=None):
    """Shared positive inputs plus shared positive parents, no self edge."""
    associations = head.relu() @ head.relu().T
    if parent is not None:
        associations += parent.relu().T @ parent.relu()
    return associations.fill_diagonal_(0)


@torch.no_grad()
def graded_step(model):
    """Only the full heads move. No coordinates are carried between orders."""
    from util import TheXMLConfig
    owner = model._concept_owner()
    geometry = owner.similarity_codebook.mereology
    rate = float(TheXMLConfig.space('ConceptualSpace', 'placementRate'))
    sigmas = layers(owner)
    for rows, evidence in model._placement_openings:
        if evidence.shape[1] != 1:
            raise ValueError('this diagnostic requires single-stream lessons')
        observed = evidence.new_zeros(owner.nVectors + 1)
        observed.scatter_reduce_(0, rows.flatten().remainder(owner.nVectors + 1),
                                 evidence[..., 0].flatten(1).amax(1), 'amax')
        for order, sigma in enumerate(sigmas):
            ids = sigma.candidate_seats
            if any(int(row) in owner._frozen_rows() for row in ids):
                raise ValueError('the diagnostic needs writable full rows')
            lo, hi = sigma.source_range if order else (0, owner.basic_percepts.capacity)
            head = sigma.candidate_weight[:, lo:hi]
            parent = sigmas[order + 1].candidate_weight[:, ids] if order + 1 < len(sigmas) else None
            weights = affinities(head, parent)
            strength = observed[ids].float()
            weights *= strength[:, None] * strength[None, :]
            original = geometry.placement[ids]
            direction = normalize(original)
            delta = weights @ direction - weights.sum(1, keepdim=True) * direction
            moved = normalize(direction + rate * delta) * original.norm(dim=1, keepdim=True)
            changed = (moved != original).any(1) & (weights.sum(1) > 0)
            geometry.placement[ids] = torch.where(changed[:, None], moved, original)
            geometry.placement_dirty[ids] |= changed
            geometry.placement_witnesses[ids] += changed.to(geometry.placement_witnesses)
    model._placement_openings.clear()


@torch.no_grad()
def snapshot(owner, initial):
    table = owner.similarity_codebook.mereology.placement
    result = []
    for order, sigma in enumerate(layers(owner)):
        columns = torch.arange(sigma.nInput, device=table.device)[inputs(sigma)]
        w = sigma.candidate_weight[:, columns].double()
        ids = sigma.candidate_seats
        p = normalize(w.abs(), p=1)
        dominant = p.argmax(1).bincount()
        column = int(columns[dominant.argmax()])
        if order == 0:
            capacity = owner.basic_percepts.capacity
            kind = ('percept' if column < capacity else
                    'delay' if column < capacity * (1 + owner.percept_delay) else 'proprioception')
        else:
            kind = ('current' if column < sigma._bias_column else
                    'bias' if column == sigma._bias_column else 'delay')
        pi = owner._concept_allocator.layer(0).field_pi[order]
        powers = pi.candidate_weight.double().relu() if hasattr(pi, 'full_start') else None
        result.append(dict(dominant_column=column, dominant_kind=kind,
                           distinct_winners=int(dominant.count_nonzero()),
                           max_budget_error=float((w.abs().sum(1) - 1).abs().max()),
                           pi_max_budget_error=None if powers is None else float((powers.sum(1) - 1).abs().max()),
                           silent_products=None if powers is None else int((powers.sum(1) == 0).sum()),
                           pi_l1=None if powers is None else float(powers.sum(1).mean()),
                           cosine=cosine(table[ids]), movement=float((table[ids]-initial[ids]).norm()),
                           most_shared_input=int(dominant.max()),
                           l1=float(w.abs().sum(1).mean()), zero_fraction=float((w == 0).double().mean()),
                           effective_inputs=float(p.square().sum(1).reciprocal().median())))
    return result


def trial(config, start, path, arm, rounds):
    model = student(config, start)
    owner = model._concept_owner()
    initial = owner.similarity_codebook.mereology.placement.clone()
    report = dict(arm=arm, initial=snapshot(owner, initial))
    try:
        opt = model.getOptimizer()
        model._optimizer = opt
        for group in opt.param_groups:
            group['lr'] = min(group['lr'], ECHO_LEARNING_RATE)
        sparse = arm == 'projected'
        products = {'joint': 'rescale', 'simplex': 'simplex'}.get(arm)
        step = opt.step

        def update(*args, **kwargs):
            out = step(*args, **kwargs)
            if arm != 'baseline':
                constrain(owner, sparse, products=products)
            return out

        if arm != 'baseline':
            constrain(owner, sparse, products=products)
        geometry = owner.similarity_codebook.mereology
        seats = owner.order_zero.candidate_seats
        full = {int(row) for sigma in layers(owner) for row in sigma.candidate_seats}
        close = geometry.place_rows
        report['close_writes'] = []

        def place_rows(rows, context, key):
            before = geometry.placement[seats].clone()
            if arm == 'isolated':
                rows = [r for r in rows if int(r) not in full]
            close(rows, context, key)
            after = geometry.placement[seats]
            if not torch.equal(before, after):
                report['close_writes'].append([cosine(before), cosine(after)])

        with ExitStack() as stack:
            stack.enter_context(patch.object(opt, 'step', update))
            stack.enter_context(patch.object(geometry, 'place_rows', place_rows))
            if arm in ('graded', 'isolated'):
                def capture(owner, evidence, present, *, rows):
                    return [(rows, evidence)]
                stack.enter_context(patch('ConceptPlacement.opening_moves', capture))
                stack.enter_context(patch.object(model, '_place_observations', lambda: graded_step(model)))
            report['rounds'] = []
            for cases in rounds:
                summary = {}
                for label, lesson in [('paired', cases[::2]), ('isolated', cases[1::2])]:
                    teach(model, lesson, opt)
                    summary[label] = snapshot(owner, initial)
                report['rounds'].append(summary)
                print(json.dumps(dict(arm=arm, after_round=len(report['rounds']), **summary)), flush=True)
        save_checkpoint(model, str(path))
    finally:
        model.End()
    restored = student(config, path)
    try:
        report['restored'] = snapshot(restored._concept_owner(), initial)
        report['scores'] = {k: v['passed'] for k, v in measure(restored).items()}
        print(json.dumps(report), flush=True)
    finally:
        restored.End()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--model', type=Path, default=Path('data/MM_early.xml'))
    cli.add_argument('--resume', type=Path)
    cli.add_argument('--arms', nargs='+', choices=['baseline', 'l1', 'joint', 'simplex', 'projected', 'graded', 'isolated'],
                     default=['baseline', 'l1', 'projected', 'graded', 'isolated'],
                     help='Use baseline l1 joint to compare no constraint, unit Sigma L1, '
                          'and unit Sigma L1 with rescaled positive Pi powers. '
                          'Use simplex to project Pi powers onto the unit simplex.')
    cli.add_argument('--rounds', type=int, default=1)
    args = cli.parse_args()
    if args.rounds < 1:
        cli.error('rounds must be positive')
    with tempfile.TemporaryDirectory() as directory:
        start = args.resume or Path(directory) / 'initial.ckpt'
        model = student(args.model, args.resume)
        try:
            if not args.resume:
                save_checkpoint(model, str(start))
            rounds = [examples('number names', 'train', secrets.randbits(63), 11, model.inputSpace.scene_shape)
                      for _ in range(args.rounds)]
            print(json.dumps(dict(lessons=[[c.answer for c in cases[::2]] for cases in rounds])), flush=True)
        finally:
            model.End()
        for arm in args.arms:
            trial(args.model, start, Path(directory) / (arm + '.ckpt'), arm, rounds)


if __name__ == '__main__':
    main()
