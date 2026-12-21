"""Read the evidence for 'composed of ones' at the bracket of a binary image."""
import pytest
import torch

from reading_fixtures import use_eager_reading
from symbol_fixtures import wire_percepts, write_place
from test_cs_sparse_weights import _mint_row
from test_compiled_word_chunk import _tiny_canonical_model


@pytest.mark.parametrize("reduce", [False, True], ids=["both-lanes", "reduced"])
def test_composed_of_ones(reduce, tmp_path, monkeypatch):
    use_eager_reading(monkeypatch)
    model = _tiny_canonical_model(tmp_path, monkeypatch, batch_size=5, input_width=32,
        word_buckets="8", training_overrides={"reconstructionPlacement": "eager"},
        architecture_overrides={"sceneShape": "3 1 1", "collapseEveryOrder": "yes" if reduce else "no", "intensityPartSigma": 0,
                               # The verdicts are the predicate's written weights on each
                               # percept's presence: no order softmax divides them (the
                               # default since 208fc64bae, as test_cs_sparse_weights._cs).
                               "NormalizeConcepts": "false"})
    try:
        # Define one predicate. Its two readings come from the image itself.
        owner = model._concept_owner()
        # The percept field's values as read, not divided by their reading's sum
        # (the default since ca71a1bfbf).
        owner.normalize_percepts = False
        basic = owner.basic_percepts
        white, black = [basic.promote(basic.perceive_intensity(v)) for v in (1., 0.)]
        concept = 9001
        row = _mint_row(owner, 0, concept)
        sigma = wire_percepts(owner, row, white, black)
        write_place(sigma, row, white, 1.)
        write_place(sigma, row, black, 1., negated=True)

        # Leave the third place unobserved. It must supply no evidence for
        # black, including in the empty image at the end of the batch.
        scenes = [torch.tensor([pixels]) for pixels in ([1, 0], [0, 1], [1, 1], [0, 0])] + [[]]
        inputs = model.inputSpace.prepInput([dict(text='', scene=scene) for scene in scenes])
        with torch.no_grad():
            answer = model.understand(inputs)
        field = answer.reconstruction_carriers['image_field']
        box = field.where.new_tensor(model.where_registry.slices['scene'])
        expected = [[0, 0], [0, 0]] if reduce else [[1, 1], [1, 1]]
        expected += [[1, 0], [0, 1], [0, 0]]
        for stream, verdict in enumerate(expected):
            bracket, = torch.nonzero((field.where[stream] == box).all(-1)).flatten().unbind()
            ids = field.concept_ids if field.concept_ids.ndim == 1 else field.concept_ids[:, stream]
            addressed = ids == concept
            if stream < len(scenes) - 1:
                assert addressed.sum() == 1
            lanes = field.evidence[addressed, stream, bracket].sum(0)
            torch.testing.assert_close(lanes, lanes.new_tensor(verdict))
    finally:
        model.End()
