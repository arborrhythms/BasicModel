"""The cut taught by a lesson of words first (plan §9.17.5.12).

A model with nothing learned reads each row of input as one whole. The
lesson presents single words, then rows of two words, then rows of two words
closed by a mark, through the ordinary
training entry point (an unlabeled ``runBatch`` with ``train=True``, then the
end of the batch and the reset of its rows, as ``train_reader`` reads), to the
small canonical model, until the cut separates the words of a row and then
the closing mark from the word it follows; no mark is named, the cut learns
each by its recurrence as it learns the space. It is paid
once per cache key. The taught cut is the learner's atom weights: a byte column is
the same column in every model, and a property column is matched by the bytes
its row holds, so the cut loads into a test's own model of any layout.
"""
from contextlib import contextmanager
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from functools import lru_cache
from importlib.metadata import version
from filelock import FileLock
from pathlib import Path

import pytest
import torch

WORDS = ("the", "cat", "dog", "saw", "a", "big", "red", "ball", "ran", "to", "old", "man")
# Each single word is read this often; in the rows of two words each word
# leads this many rows running, the learner's window; the rows are read at
# most this many times over before the lesson is said to have failed.
READINGS = 4
PASSES = 8
PROBE = b"the cat"
SEPARATED = [(0, 3), (3, 4), (4, 7)]
# The closing marks of the rows that close, and the probe of each.
MARKS = ".?"
MARKED = [(0, 3), (3, 4), (4, 7), (7, 8)]

_ROOT = Path(__file__).resolve().parents[1]


def lesson_rows():
    """The single words, rows of two words, and rows of two words closed by
    a mark, the marks taken in turn."""
    n = len(WORDS)
    singles = [word for word in WORDS for _ in range(READINGS)]
    pairs = [f"{word} {WORDS[(i + k + 1) % n]}" for i, word in enumerate(WORDS) for k in range(READINGS)]
    # Within each group every word occurs before a space and before a mark.
    # Cycle the marks across readings and hold out the marked probe "the cat".
    closed = []
    for turn in range(READINGS):
        for start in range(0, n, READINGS):
            group = WORDS[start:start + READINGS]
            mark = MARKS[(turn + start // READINGS) % len(MARKS)]
            for i, word in enumerate(group):
                closed.append(f"{word} {group[i - 1]}{mark}")
    return singles, pairs, closed


def separates(model):
    return model.wholeSpace.unit_spans_of_bytes(PROBE) == SEPARATED


def closes(model):
    """Whether the cut separates each closing mark from its word."""
    return all(model.wholeSpace.unit_spans_of_bytes(PROBE + mark.encode()) == MARKED for mark in MARKS)


def present(model, rows, optimizer):
    """Read each row once, as an unlabeled training batch is read."""
    from What import What
    data = model.inputSpace.data
    for text in rows:
        supervised = data.has_supervised_outputs
        try:
            with data.runtime_batch([text]):
                data.has_supervised_outputs = False
                source = model.inputSpace.prepInput([text])
                model.runBatch(train=True, optimizer=optimizer, batchSize=1, split='runtime',
                               questions=(What.present(0, split='runtime'),),
                               batch_override=(source, torch.empty(1, 0, device=source.device)))
        finally:
            data.has_supervised_outputs = supervised
            model.End()
            model.dispatch_per_row_reset([True])


def teach(model):
    """The lesson of words first, until the cut separates words, then of
    closed rows, read in runs of a mark's turn, until it separates the
    marks too."""
    singles, pairs, closed = lesson_rows()
    optimizer = model.getOptimizer(lr=1e-3)
    present(model, singles, optimizer)
    for _ in range(PASSES):
        present(model, pairs, optimizer)
        if separates(model):
            break
    else:
        raise AssertionError(f"the lesson did not teach the cut: {PROBE!r} -> "
                             f"{model.wholeSpace.unit_spans_of_bytes(PROBE)}")
    run = 8 * len(MARKS)
    for _ in range(PASSES):
        for at in range(0, len(closed), run):
            present(model, closed[at:at + run], optimizer)
            if closes(model) and separates(model):
                return model
    raise AssertionError(f"the lesson did not teach the closing marks: "
                         f"{[model.wholeSpace.unit_spans_of_bytes(PROBE + m.encode()) for m in MARKS]}")


def _members(ws):
    if not hasattr(ws.subspace, 'what') or not hasattr(ws.subspace.what, 'primitive_properties'):
        return torch.empty((0, 256), dtype=torch.bool)
    return (ws.subspace.what.primitive_properties.coefficients().detach().to('cpu') > .5)


def _cache_key(root):
    """Hash source names and contents, configuration and the numerical runtime."""
    digest = hashlib.sha256()
    prefixes = ('BASICMODEL_', 'BASIC_', 'WIKIORACLE_', 'MODEL_', 'TORCH_', 'OMP_', 'MKL_', 'VECLIB_')
    runtime = (sys.version, platform.system(), platform.release(), platform.machine(),
               torch.__version__, torch.__config__.show(), version('numpy'),
               str(torch.get_default_dtype()), torch.get_num_threads(), torch.get_num_interop_threads(),
               torch.are_deterministic_algorithms_enabled(),
               {k: v for k, v in os.environ.items() if k.startswith(prefixes)})
    digest.update(json.dumps(runtime, sort_keys=True).encode())
    # The model, schema, grammar and lesson manifests come from data/. The
    # lesson supplies its own texts. No training corpus or checkpoint is read.
    paths = [*root.joinpath('bin').rglob('*.py'), *root.joinpath('test').glob('*.py')]
    for pattern in ('*.xml', '*.xsd', '*.grammar', '*.json', 'lessons/**/*', 'assessment/**/*'):
        paths.extend(p for p in root.joinpath('data').glob(pattern) if p.is_file())
    for path in sorted(set(paths)):
        digest.update(path.relative_to(root).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _cached_cut(directory, key, build):
    """A worker publishes one complete cut under lock. Check its key before decoding."""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (key + '.pt')
    header = (key + '\n').encode('ascii')
    with FileLock(str(target) + '.lock'):
        if target.is_file():
            with target.open('rb') as source:
                if source.read(len(header)) == header:
                    checksum = source.read(32)
                    payload = source.read()
                    if hashlib.sha256(payload).digest() == checksum:
                        return torch.load(io.BytesIO(payload), weights_only=True, map_location='cpu')
        cut = build()
        buffer = io.BytesIO()
        torch.save(cut, buffer)
        payload = buffer.getvalue()
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
            name = Path(temp.name)
        try:
            with name.open('wb') as dest:
                dest.write(header)
                dest.write(hashlib.sha256(payload).digest())
                dest.write(payload)
            os.replace(name, target)
        finally:
            name.unlink(missing_ok=True)
        return cut


def taught_cut():
    """Share this checkout's cut across pytest processes, including xdist workers."""
    return _taught_for_key(_cache_key(_ROOT))


@lru_cache(maxsize=1)
def _taught_for_key(key):
    return _cached_cut(Path.home() / '.cache' / 'basicmodel' / 'taught-cut', key, _teach_cut)


def _teach_cut():
    import Language
    import util
    from copy import deepcopy
    from util import TheXMLConfig
    from reading_fixtures import use_eager_reading
    from test_item18_expect import lesson
    saved = {name: deepcopy(getattr(TheXMLConfig, name)) for name in ('_data', '_sources', '_requirements')}
    # The lesson's model is built on the host (``_tiny_canonical_model``);
    # the test that asked for the cut runs on the run's device.
    device = str(util.TheDevice.get())
    with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryDirectory() as tmp:
        use_eager_reading(patch)
        patch.setattr(util, 'TheCompileBackend', 'none')
        model = lesson(Path(tmp), patch)
        try:
            teach(model)
            ws = model.wholeSpace
            return dict(atom_level=ws.atom_level.detach().to('cpu').clone(), members=_members(ws))
        finally:
            model.End()
            for name, value in saved.items():
                setattr(TheXMLConfig, name, value)
            util.init_device(device)
            Language.TheGrammar._configured = False
            # The lesson's model is released before the test builds its own.
            ws = model = None
            import gc
            gc.collect()


def install(model, cut):
    """Load the taught cut into ``model``: each byte column's weight, and each
    property column's whose row holds the same bytes."""
    install_space(model.wholeSpace, cut)
    model._install_unit_span_fn()
    return model


def install_space(ws, cut):
    """Load the taught cut into the whole space ``ws`` alone."""
    atoms = ws._ATOMIC_COLUMNS
    taught, members = cut['atom_level'], cut['members']
    own = _members(ws)
    weights = ws.atom_level.detach().to('cpu').clone()
    weights[:atoms] = taught[:atoms]
    matched = torch.zeros(len(members), dtype=torch.bool)
    for row in range(min(len(members), len(own))):
        if torch.equal(members[row], own[row]):
            weights[atoms + row] = taught[atoms + row]
            matched[row] = True
    on = (taught[atoms:] > 0).nonzero().flatten()
    if not bool(matched[on].all()):
        raise ValueError('a taught property column has no row of the same bytes in this model')
    ws.load_state_dict({'atom_level': weights.to(ws.atom_level)}, strict=False)
    ws._prime_predicate_masks()
    return ws


def taught(build):
    """``build()`` with the taught cut; the teaching comes first, so that the
    test's model is the last one configured."""
    cut = taught_cut()
    return install(build(), cut)


@contextmanager
def every_model_taught():
    """Each model built by ``BaseModel.from_config`` meanwhile takes the cut."""
    from Models import BaseModel
    cut = taught_cut()
    built = BaseModel.from_config

    def from_config(*args, **kwargs):
        model, rest = built(*args, **kwargs)
        return install(model, cut), rest
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(BaseModel, 'from_config', staticmethod(from_config))
        yield
