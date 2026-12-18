"""A wordless age-chart presentation on the existing numeric image interface."""
from dataclasses import dataclass

MEASURE = 'spatial construction'


@dataclass(frozen=True)
class Assembly:
    left: tuple
    right: tuple

    @property
    def answer(self):
        # The facing edges coincide at the joint.
        return tuple(a + b[1:] for a, b in zip(self.left, self.right))


def assemblies(split):
    """Hold out combinations. Each part has two partners in each split."""
    pieces = (
        ((1, 1, 1), (0, 0, 0)),
        ((0, 1, 1), (1, 1, 0)),
        ((1, 1, 1), (1, 0, 0)),
        ((0, 1, 1), (0, 1, 0)),
    )
    offsets = {'train': (0, 1), 'heldout': (2, 3)}[split]
    return tuple(Assembly(left, tuple(row[::-1] for row in right))
                 for i, left in enumerate(pieces) for j, right in enumerate(pieces)
                 if (j - i) % len(pieces) in offsets)


def compatible(model):
    return (model.inputSpace.model_type == 'numeric'
            and tuple(model.inputSpace.inputShape) == (28, 28)
            and tuple(model.outputSpace.outputShape) == (10, 1))


def present(model, cases, *, train, optimizer=None):
    import torch
    if not compatible(model):
        raise ValueError('spatial construction requires 28×28 images and ten numeric outputs')
    images = torch.zeros(len(cases), 28, 28)
    for x, parts in ((1, [c.left for c in cases]), (15, [c.right for c in cases])):
        tiles = torch.tensor(parts).repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
        images[:, 10:18, x:x+12] = tiles
    targets = torch.zeros(len(cases), 10, 1)
    if train:
        targets.copy_(torch.tensor([c.answer for c in cases]).reshape_as(targets))
    # Data.what is the authority for supervision. Scope the lesson so the
    # resident image corpus cannot supply an unrelated class label.
    from What import What
    data = model.inputSpace.data
    question = What.supervised if train else What.inference
    questions = tuple(question(i, split='runtime') for i in range(len(cases)))
    with data.runtime_batch(images, targets if train else None):
        previous = data.text_answers, data.has_supervised_outputs
        try:
            data.text_answers, data.has_supervised_outputs = None, train
            model.begin_presentation()
            batch, _ = model.runBatch(
                train=train, optimizer=optimizer, batchSize=len(cases),
                split='runtime', questions=questions,
                batch_override=(images.to(model.age.device), targets.to(model.age.device)))
            if not train and batch is not None and batch.outputPred is not None:
                return batch.outputPred.detach().clone()
        finally:
            data.text_answers, data.has_supervised_outputs = previous
            model.End()
            model.symbolSpace.soft_reset()
