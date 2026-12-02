"""No autograd graph is held past the end of a sentence.

Each sentence's backward and optimizer step run inside ``runBatch``; at its
end (``End``) everything the model, its spaces and their carriers keep of the
sentence keeps its value and drops its graph. ``BaseModel.held_graphs`` walks
the model for graph-carrying tensors; after every sentence boundary it finds
none, the process holds no more graph-carrying tensors than it did after the
second sentence, and a finished model is freed.
"""
import gc
import weakref
from pathlib import Path

import torch


def _graph_tensors():
    """The live tensors of the process that carry an autograd graph."""
    gc.collect()
    count = 0
    for value in gc.get_objects():
        # ``type`` and not ``isinstance``: a module's deprecated attributes
        # warn when their class is asked for.
        if issubclass(type(value), torch.Tensor) and value.grad_fn is not None:
            count += 1
    return count


def _check_boundary(model, sentence, counts):
    held = model.held_graphs()
    assert held == [], f'graphs held after sentence {sentence}: ' + ', '.join(
        f'{path} {tuple(tensor.shape)} {type(tensor.grad_fn).__name__}' for path, tensor in held)
    counts.append(_graph_tensors())
    if len(counts) > 2:
        assert counts[-1] == counts[1], f'graph-carrying tensors grew: {counts}'


def _assert_freed(reference):
    gc.collect()
    assert reference() is None, 'the finished model is still alive'


def test_lesson_sentences_hold_no_graph(tmp_path, monkeypatch, eager_reading):
    """The lesson of words first (the taught cut's lesson): intuition, parts
    of speech and the whole-space property dictionary all run."""
    import taught_cut
    from test_item18_expect import lesson
    model = lesson(tmp_path, monkeypatch)
    optimizer = model.getOptimizer(lr=1e-3)
    singles, pairs, _ = taught_cut.lesson_rows()
    counts = []
    for sentence, text in enumerate(singles[:6] + pairs[:6], 1):
        taught_cut.present(model, [text], optimizer)
        _check_boundary(model, sentence, counts)
    reference = weakref.ref(model)
    model.End()
    del model, optimizer
    _assert_freed(reference)


def test_xor_batches_hold_no_graph(monkeypatch):
    """Supervised XOR read through ``runBatch``: the answer and the teacher's
    batch costs, as well as the reading's."""
    import Models
    import util
    from test_mm_xor import _fresh_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    config = Path(Models.__file__).resolve().parents[1] / 'data/XOR_grammar.xml'
    model, _, data = _fresh_model(str(config))
    optimizer = model.getOptimizer(lr=.01)
    counts = []
    for sentence in range(1, 9):
        raw, target = next(iter(data.data_loader(split='train', num_streams=4)))
        model.runBatch(train=True, optimizer=optimizer, batchSize=4, split='train',
                       batch_override=(model.inputSpace.prepInput(raw),
                                       model.outputSpace.prepOutput(target)))
        model.End()
        model.dispatch_per_row_reset([True] * 4)
        _check_boundary(model, sentence, counts)
    reference = weakref.ref(model)
    del model, optimizer
    _assert_freed(reference)
