"""Run one paired arm of the native identity measurement in a fresh process.

The inner critic fits link mass, not Q in units of cost. Estimate its
expected return from the current policy and the observed answer/dispute
cost of each routed link. An empty menu has only the realized return.
Only the caller target changes. No label enters training.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch


def expected_cost(inner, error, rebate, links):
    from IdentityCredit import outcome
    if links is None or not hasattr(links, '_scorer'):
        return inner
    n = error.shape[-1]
    labels = error.detach().float().clamp(0., 1.).reshape(-1, n)
    episode = links.link_episode[:n].clamp(0, len(labels) - 1)
    lane = torch.arange(n, device=error.device)[:, None, None]
    address = (episode * n + lane).flatten()
    mass = (links.sigma_weight[:n] * links.link_pending[:n]).float()
    costs = outcome(torch.maximum(labels[episode, lane], links.link_dispute[:n]), 0., rebate)
    def total(x):
        return inner.new_zeros(inner.shape).scatter_add_(0, address, x.flatten())
    weight = total(mass)
    return torch.where(weight > 0, total(costs * mass) / weight.clamp_min(1.e-12), inner)


def run(args):
    import pytest
    import GraphTree
    import IdentityCredit as credit
    from Memory import STMChunks as C
    from AttentionRF import Ports
    from SentenceAttends import Attends
    import identity_measurement
    counts = Counter()
    operands = hashlib.sha256()
    ports = hashlib.sha256()
    adoptions = hashlib.sha256()
    adopt = Ports.adopt
    original = credit.settle_bind
    attach = GraphTree._attach_tree
    compose = Attends._run_compose_loop

    def record_adoption(module, updates, shrink):
        result = adopt(module, updates, shrink)
        if module.rf_indices not in updates:
            return result
        changed = (updates[module.rf_indices] != module.rf_indices).nonzero()
        counts['port_updates'] += 1
        counts['changed_ports'] += len(changed)
        if len(changed):
            selected = updates[module.rf_indices][tuple(changed.T)]
            adoptions.update(repr((counts['port_updates'], changed.tolist(), selected.tolist())).encode())
        return result

    def settle(step, critic, witness, active, error, *, cost, rebate, links=None):
        def price(inner, one_round):
            counts['active_targets'] += int(active.sum())
            current = inner.detach().float() + one_round
            alternative = expected_cost(inner, error, rebate, links)
            counts['different_targets'] += int(((current != alternative) & active.flatten()).sum())
            return alternative if args.arm == 'expected' else current
        with pytest.MonkeyPatch.context() as local:
            local.setattr(credit, 'option_cost', price)
            return original(step, critic, witness, active, error, cost=cost, rebate=rebate, links=links)

    def observe(model, chooser, rule, column, before, lang, contracts):
        result = attach(model, chooser, rule, column, before, lang, contracts)
        if not model.training:
            tree, node, applied = result[0], result[2], result[5]
            children = C.gather(tree[C.CHILDREN], node.clamp_min(0))[applied]
            rows = C.gather(tree[C.ROWS], C.gather(tree[C.CHILDREN], node.clamp_min(0)).clamp_min(0))[applied]
            for r, slots, values in zip(rule[applied].tolist(), children.tolist(), rows.tolist()):
                chosen = [(slot, value) for slot, value in zip(slots, values) if slot >= 0]
                counts['operands'] += len(chosen)
                operands.update(repr((r, chosen)).encode())
        return result

    def rounds(reader):
        result = compose(reader)
        if not reader.model.training:
            if not counts['sentences']:
                for module in reader.model.modules():
                    if isinstance(module, Ports):
                        for x in (module.rf_indices, module.seats):
                            ports.update(x.detach().cpu().contiguous().numpy().tobytes())
                        counts['rf_ports'] += int((module.rf_indices >= 0).sum())
                        counts['nursery_seats'] += module.seats.numel()
            for live, row in zip(reader.present.tolist(), reader._compose_rounds.history.action.T.tolist()):
                if live:
                    counts['sentences'] += 1
                    for action in row:
                        if action < 0:
                            break
                        counts['rounds'] += 1
                        if action == 1:
                            counts['done'] += 1
                            break
        return result

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Ports, 'adopt', record_adoption)
        patch.setattr(credit, 'settle_bind', settle)
        patch.setattr(GraphTree, '_attach_tree', observe)
        patch.setattr(Attends, '_run_compose_loop', rounds)
        identity_measurement.run(args)
    result = json.loads((args.out / 'results.json').read_text())
    if result['failure'] or result['summary']['errors'] or not counts['active_targets']:
        raise RuntimeError(result['failure'] or counts)
    counts['done'] += 0
    report = dict(adoptions=adoptions.hexdigest(), seed=args.seed, arm=args.arm, counts=counts, operands=operands.hexdigest(),
                  ports=ports.hexdigest(), binding=result['summary']['groups']['all'])
    (args.out / 'comparison.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('current', 'expected'), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-limit', type=int)
    parser.set_defaults(stage5='bind', split='eval', train_split='train', limit=None, epochs=1,
                        batch_size=4, normalize_concepts=True, two_way_pump=True,
                        four_cortices=True, unexplained_mass=True, attention_heads=None)
    run(parser.parse_args())
