"""Counterfactual Stage 5 diagnostic only. Never use these choices as a learning receipt."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import torch

import ChunkJournal
import GraphTree
import IdentityCredit
import Language
from Memory import STMChunks
import identity_measurement as measurement


def probe(trial, mode):
    counts = Counter()
    pick = Language.OperationSelectionLayer.choose_look
    attach = GraphTree.attach
    reserve = IdentityCredit.bind_round
    requests = measurement.journal_requests
    apply = ChunkJournal.ChunkJournal.apply
    previous = None

    def choose(layer, *args, **kwargs):
        nonlocal previous
        result = pick(layer, *args, **kwargs)
        if layer.training:
            return result
        column = 2 + len(layer.fragment_kinds) + layer.bind_rules.index(True)
        counts['voluntary_bind'] += int((result['action'] == column).sum())
        if previous is not None:
            offered = previous & torch.isfinite(result['logits'][:, column])
            counts['offered_after_push'] += int(offered.sum())
            if mode == 'each' or (mode == 'first' and counts['ticks'] == 1):
                kwargs['replay_action'] = torch.where(offered, column, -1)
                result = pick(layer, *args, **kwargs)
        previous = result['push']
        counts['ticks'] += 1
        return result

    def attached(model, chooser, rule, *args):
        result = attach(model, chooser, rule, *args)
        if not model.training:
            binding = rule == chooser.bind_rules.index(True)
            node = result[2]
            tree = result[0][2][0]
            identity = STMChunks.gather(tree[STMChunks.IDENTITY], node.clamp_min(0))
            counts['attempted'] += int(binding.sum())
            counts['attached'] += int((binding & (node >= 0)).sum())
            counts['positive_node_id'] += int((binding & (node >= 0) & (identity > 0)).sum())
        return result

    def reserved(carry, scorer, gate, *args, **kwargs):
        result = reserve(carry, scorer, gate, *args, **kwargs)
        if previous is not None:
            counts['gated'] += int(gate.sum())
            counts['fresh_slots'] += int((result[4] & ~carry[4]).sum())
        return result

    def journal(*args, **kwargs):
        if previous is not None:
            counts['journal_calls'] += 1
        return apply(*args, **kwargs)

    def captured(language, program):
        result = requests(language, program)
        if previous is not None:
            counts['programs'] += 1
            counts['requested_leaves'] += len(result)
            counts['source_positions'] += int((program.source_positions >= 0).sum())
            counts['lexical_ids'] += int((program.word_ids >= 0).sum())
            counts['kept_binds'] += sum(kind == 1 and
                language._compose_binary_rules[op].method_name == 'bind'
                for kind, op, _ in program.actions.tolist())
            counts['programs_with_handles'] += int(program.identity_actions is not None
                and bool((program.identity_actions[:, 0] > 0).any()))
        return result

    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        for owner, name, replacement in (
                (Language.OperationSelectionLayer, 'choose_look', choose),
                (GraphTree, 'attach', attached), (IdentityCredit, 'bind_round', reserved),
                (ChunkJournal.ChunkJournal, 'apply', journal),
                (measurement, 'journal_requests', captured)):
            stack.enter_context(patch.object(owner, name, replacement))
        measurement.run(argparse.Namespace(out=Path(tmp), seed=trial, stage5='bind',
            split='eval', train_split='train', epochs=1, train_limit=64, limit=4,
            batch_size=4, normalize_concepts=True, unexplained_mass=True, two_way_pump=False,
            four_cortices=False, attention_heads=None))
        report = json.loads((Path(tmp)/'results.json').read_text())
        if report['failure']:
            raise RuntimeError(report['failure'])
    return dict(mode=mode, trial=trial, journal_calls=counts['journal_calls'], counts=dict(counts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial', type=int, required=True)
    parser.add_argument('--mode', choices=('free', 'first', 'each'), required=True)
    options = parser.parse_args()
    print(json.dumps(probe(options.trial, options.mode)))
