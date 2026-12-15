"""Compare isolated responses to words and objects, optionally after paired practice."""
import argparse
import json
import secrets
import tempfile
import xml.etree.ElementTree as ET
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.functional import normalize

from Assessment import _State, preserved
from math_chain_corpus import NUMBER_WORDS
from probe_concept_movement import student
from probe_graded_membership import snapshot
from pretrain_to_age import save_checkpoint, teach
from SyntheticMath import ECHO_LEARNING_RATE


def compare(words, objects):
    """Count strict matches only. Tied maxima provide no identification."""
    similarity = normalize(words.detach().cpu().double()) @ normalize(objects.detach().cpu().double()).T
    others = similarity.masked_fill(torch.eye(len(words), dtype=torch.bool, device=similarity.device), -torch.inf)
    paired = similarity.diag()
    return dict(distinct_words=len(words.unique(dim=0)), distinct_objects=len(objects.unique(dim=0)),
                word_to_object=int((paired > others.amax(1)).sum()),
                object_to_word=int((paired > others.amax(0)).sum()),
                matched=float(paired.mean()), unmatched=float(others[others.isfinite()].mean()))


def responses(model, *, pixel=False):
    """Each isolated cue starts at the same boundary, without any answer."""
    import IntuitionField
    owner = model._concept_owner()
    store = owner._concept_allocator.layer(0)
    layers = (owner.order_zero, *store.orders)
    state = _State(model)
    observe = IntuitionField.observed
    records = []

    def read(space, field):
        knowing, rows = observe(space, field)
        if space is owner:
            records.append([knowing[0, layer.candidate_seats].detach().flatten().cpu()
                            for layer in layers])
        return knowing, rows

    def cue(stimulus):
        records.clear()
        with preserved(model, state):
            model.dispatch_per_row_reset([True])
            model.understand(model.inputSpace.prepInput([stimulus]))
            if len(records) != 1:
                raise ValueError(f'expected one opening, got {len(records)}')
            return records[0]

    words, objects = [], []
    with patch.object(IntuitionField, 'observed', read):
        for n in range(11):
            words.append(cue(NUMBER_WORDS[n]))
            scene = [[0, 0, 0, 25 * n]] if n else torch.zeros(1, 1)
            obj = dict(text='', scene=scene) if pixel else dict(text='', scalar=25*n/255.)
            objects.append(cue(obj))
    return [compare(torch.stack(w), torch.stack(o))
            for w, o in zip(zip(*words), zip(*objects), strict=True)]


def candidate_state(owner):
    """Keep exact evidence for reload, including both poles and Pi powers."""
    store = owner._concept_allocator.layer(0)
    layers = (owner.order_zero, *store.orders, *store.field_pi)
    return tuple(t.detach().cpu().clone() for t in (
        owner.similarity_codebook.mereology.placement,
        *(getattr(layer, name, None) for layer in layers
          for name in ('candidate_weight', 'candidate_against', 'candidate_gain'))) if t is not None)


def paired_trial(config, checkpoint, directory, orders, *, norm, place):
    """One cell of the comparison. No cue is graded during practice."""
    tree = ET.parse(config)
    for section, key, value in (
        ('architecture', 'normalizeCandidates', 'true' if norm else 'false'),
        ('ConceptualSpace', 'placementRate', '0.1' if place else '0'),
    ):
        parent = tree.find(section)
        element = parent.find(key)
        if element is None:
            element = ET.SubElement(parent, key)
        element.text = value
    path = directory / 'trial.xml'
    tree.write(path)
    saved = directory / 'trial.ckpt'
    model = student(path, checkpoint)
    try:
        from util import TheXMLConfig
        if (model.normalize_candidates != norm or
                float(TheXMLConfig.space('ConceptualSpace', 'placementRate')) != (.1 if place else 0.)):
            raise RuntimeError('trial settings were not applied')
        owner = model._concept_owner()
        initial = owner.similarity_codebook.mereology.placement.clone()
        model._optimizer = model.getOptimizer(lr=ECHO_LEARNING_RATE)
        for order in orders:
            cases = []
            for n in order:
                scene = [[0, 0, 0, 25 * n]] if n else torch.zeros(1, 1)
                cue = dict(text=NUMBER_WORDS[n], scene=scene)
                cases.append(SimpleNamespace(text=cue, answer=None, context=()))
            teach(model, cases, model._optimizer)
        # Saving runs sleep, including the offline learning step.
        save_checkpoint(model, str(saved))
        stats = snapshot(owner, initial)
        saved_state = candidate_state(owner)
    finally:
        model.End()
    restored = student(path, saved)
    try:
        return dict(normalize=norm, placement=place, stats=stats,
                    restored=all(torch.equal(a, b) for a, b in zip(
                        saved_state, candidate_state(restored._concept_owner()), strict=True)),
                    pixel=responses(restored, pixel=True))
    finally:
        restored.End()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('data/MM_early.xml'))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--pixel', action='store_true')
    modes.add_argument('--paired-rounds', type=int, help='compare four conditions using paired word and pixel practice')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    if args.paired_rounds is not None:
        if args.paired_rounds < 1:
            parser.error('paired rounds must be positive')
        if not args.checkpoint.exists():
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            fresh = student(args.model, None)
            try:
                save_checkpoint(fresh, str(args.checkpoint))
            finally:
                fresh.End()
        rng = secrets.SystemRandom()
        orders = [rng.sample(range(11), 11) for _ in range(args.paired_rounds)]
        print(json.dumps(dict(orders=orders)), flush=True)
        for norm in (False, True):
            for place in (False, True):
                with tempfile.TemporaryDirectory() as directory:
                    result = paired_trial(args.model, args.checkpoint, Path(directory), orders,
                                          norm=norm, place=place)
                    print(json.dumps(result), flush=True)
        return
    model = student(args.model, args.checkpoint)
    try:
        print(json.dumps(responses(model, pixel=args.pixel)))
    finally:
        model.End()


if __name__ == '__main__':
    main()
