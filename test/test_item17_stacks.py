"""The fused Pi and Sigma pair, its stacks, and what they learn."""
import itertools
import json
import time
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.assessment_rung(1)


def _signed(*shape):
    x = torch.rand(*shape)*3 - 1.5
    x.view(-1)[:5] = torch.tensor([-1., 1., 0., 1.5, -1.5])
    return x


# Certificate 7: the stacks.


def _seconds(module, x, repeats=50):
    for _ in range(5):
        module(x).sum().backward()
    if x.device.type == 'mps':
        torch.mps.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        module(x).sum().backward()
    if x.device.type == 'mps':
        torch.mps.synchronize()
    return (time.perf_counter() - started)/repeats


_DEVICES = ['cpu'] + ([pytest.param('mps', marks=pytest.mark.intermittent(
    reason='a GPU hang (kIOGPUCommandBufferCallbackErrorHang) when the machine is loaded by a sweep'))]
    if torch.backends.mps.is_available() else [])


@pytest.mark.parametrize('device', _DEVICES)
def test_seconds_against_an_mlp_layer(device, lesson):
    stack = lesson['intuit_map']
    width, hidden = stack.inputs, stack.hidden
    import copy
    # A built model's stack is off the tape (local learning): the copy is
    # timed through a backward of its own, as the MLP beside it is.
    pair = copy.deepcopy(stack).to(device).requires_grad_(True)
    # The same weights: the Pi's two lanes by the hidden width, then the Sigma.
    mlp = torch.nn.Sequential(torch.nn.Flatten(-2), torch.nn.Linear(2*width, hidden),
                              torch.nn.ReLU(), torch.nn.Linear(hidden, width)).to(device)
    result = {}
    for batch in (1, 64):
        x = _signed(batch, width).to(device)
        x = torch.stack((x, -x), -2)
        result[batch] = dict(stack=_seconds(pair, x), mlp=_seconds(mlp, x))
    print(dict(device=device, width=width, hidden=hidden, seconds=result))


# The lesson's sixteen sentences, with the root ideas the read is taught.

@pytest.fixture(scope='module')
def lesson():
    from pytest import MonkeyPatch
    from reading_fixtures import use_eager_reading
    import IdeaRead
    import Language
    from Models import BaseModel
    from data import TheData
    from MathChainTraining import present
    from corpus_lessons import stage_documents
    from Corpus import admit_training_forms
    roots, predictions = [], []
    with MonkeyPatch.context() as patch:
        use_eager_reading(patch)
        complete = IdeaRead.complete
        def watched(model, record, present, registry):
            roots.append(record.meaning_root.detach().clone())
            owner = model._concept_owner()
            predictions.append(owner.idea_stack(
                model._idea_observation.transpose(-1, -2)).detach().clone())
            return complete(model, record, present, registry)
        patch.setattr(IdeaRead, 'complete', watched)
        TheData.processLM({split: dict(text=['.'] if split == 'train' else [], label=[])
                          for split in ('train', 'validation', 'test')})
        Language.TheGrammar._configured = False
        model = BaseModel.from_config('data/MM_corpus_lessons.xml', data=TheData)[0]
        model._tensor_peer_while_eager = True
        optimizer = model.getOptimizer(lr=.001)
        curriculum = json.loads(Path('data/corpus-lessons.json').read_text())
        texts, targets = stage_documents(TheData, curriculum['stages'][0])
        admit_training_forms(model, texts, targets)
        count = 0
        class Complete(Exception):
            pass
        def batch(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 16:
                raise Complete
        try:
            present(model, split='train', optimizer=optimizer, batch_size=1, after_batch=batch)
        except Complete:
            pass
        owner = model._concept_owner()
        result = dict(roots=roots, predictions=predictions, sentences=count,
                      intuit_map=owner.intuit_map, idea_stack=owner.idea_stack)
        yield result
        model.End()


def test_the_root_ideas_lie_within_what_the_read_can_give(lesson):
    roots = lesson['roots']
    assert lesson['sentences'] == 16 and roots
    least = min(float(root.min()) for root in roots)
    greatest = max(float(root.max()) for root in roots)
    readable = (-1., 1.)
    print(dict(sentences=lesson['sentences'], kept_roots=len(roots), least=least,
               greatest=greatest, read_range=readable,
               read_least=min(float(p.min()) for p in lesson['predictions']),
               read_greatest=max(float(p.max()) for p in lesson['predictions'])))
    assert readable[0] <= least and greatest <= readable[1]


# Certificate 22: and, or and not.
