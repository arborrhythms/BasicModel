"""One supplied-answer reader trains the exposed whole paths."""
from types import MethodType, SimpleNamespace

import pytest
import torch


def _sentence(supplied):
    from Models import BasicModel
    from Layers import ModelLoss
    codes = torch.nn.Parameter(torch.tensor([[1., 2.], [2., 3.]]))
    chooser = torch.nn.Parameter(torch.tensor(2.))
    root = chooser * codes
    class Head:
        field_readout = True
        reads_field = True
        inputShape = (3, 2)
        def __init__(self):
            self.weight = torch.nn.Parameter(torch.ones(6))
            self.subspace = SimpleNamespace(set_event=lambda value: setattr(self, 'value', value),
                materialize=lambda: self.value)
        def read_field(self, field, owner):
            self.seen = field
            value = field.evidence.amax(2).permute(1, 0, 2).flatten(1)
            return (value @ self.weight)[:, None]
    head = Head()
    slots = torch.cat((root[:, None], root.new_zeros(2, 2, 2)), 1)
    lang = [None] * 12
    lang[6], lang[10], lang[11] = root[:, None], slots.flatten(1)[:, None], torch.ones(2, 1, dtype=torch.long)
    model = SimpleNamespace(word_brackets=True, outputSpace=head,
        loss=ModelLoss(reconstruction_scale=1., what_scale=1., where_scale=1., when_scale=1.),
        environment=SimpleNamespace(normalizer=SimpleNamespace(denormalize=lambda value, **kw: value)),
        inputSpace=SimpleNamespace(data=SimpleNamespace(has_supervised_outputs=supplied)),
        _sentence_supplied_answers=torch.zeros(2, 1) if supplied else None,
        _sentence_training=True, _sentence_answer_questions=(),
        _align_output_pred=lambda pred, target: pred,
        _publish_sentence_scratch=lambda state: None,
        _tensor_pushed_ideas=root[:, None], reconstruct_in_loop=False,
        _sentence_observation=lambda *a: {}, _reading_lesson_enabled=False,
        grammar_lesson_weight=0., symbolSpace=SimpleNamespace())
    from Understanding import ConceptualField
    model._numeric_field = ConceptualField(torch.arange(3), slots.permute(1, 0, 2)[:, :, None], None, None, None)
    model._concept_owner = lambda: None
    model._forward_head = MethodType(BasicModel._forward_head, model)
    # As a built model with data/model.xml's outputText and outputIntensity of 1.
    model.answers_text = model.answers_intensity = True
    return model, ((), lang, ()), (codes, chooser, head.weight)




def test_answer_cost_does_not_include_a_generate_lesson():
    from Models import BasicModel
    from Layers import Error
    model, state, _ = _sentence(True)
    active = torch.ones(2, dtype=torch.bool)
    registry = Error(row_mask=active)
    registry.add('grammar.generate', torch.tensor([7., 9.]), objective='output')
    answer = BasicModel._sentence_numeric_error(model, state, 0, active, {"record": None}, registry=registry)
    torch.testing.assert_close(answer, torch.tensor([36., 100.]))
    torch.testing.assert_close(registry.total(), torch.tensor([43., 109.]))




@pytest.mark.usefixtures('taught_models')
def test_real_supplied_paths_cost_before_updates_and_reach_understanding(monkeypatch):
    from test_mm_xor import _fresh_model
    import SentencePath
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _, data = _fresh_model('data/XOR_grammar.xml')
    # The new linear head starts at zero. A nonzero reader exposes its
    # cotangent into the field independently of a preceding optimizer step.
    with torch.no_grad(): model.outputSpace.field_readout.weight.fill_(.1)
    score = SentencePath.output
    measured, versions = [], []
    def observed(owner, state, observation, sid, active, registry, **kwargs):
        value = score(owner, state, observation, sid, active, registry, **kwargs)
        assert observation['answer_field'] is observation['record'].understanding_field
        # The whole read is off the tape (local learning, 4011121613): the
        # cost carries no derivative, and no weight has moved when it is scored.
        assert not value[0].requires_grad
        assert not hasattr(model, 'comparison_reader')
        measured.append(value[0].detach().clone())
        versions.append(tuple(p._version for p in model.parameters()))
        return value
    monkeypatch.setattr(SentencePath, 'output', observed)
    # Each sentence is read in source order and composed by a binary rule
    # where one is offered: the loop forces no enqueue and its rounds
    # choose the rules unmasked by legality (572b84e38b).
    from reading_fixtures import SourceOrder, take_binary_rules
    monkeypatch.setattr(model, '_attention_supplied_reading', SourceOrder(), raising=False)
    take_binary_rules(model, monkeypatch)
    try:
        batch = next(iter(data.data_loader(split='train', num_streams=4)))
        # Disjoint concepts may have an empty intersection. For this reader
        # credit, pair each of the same four words with itself: either
        # Boolean operator then leaves evidence. Keep the full grammar,
        # construction, four two-word sentences, and supplied labels.
        sentences = [model._bytes_to_text(row).replace('\0', ' ').split() for row in batch[0]]
        words = tuple(dict.fromkeys(word for sentence in sentences for word in sentence))
        assert len(sentences) == len(words) == 4 and all(len(row) == 2 for row in sentences)
        inputs = [' '.join((word, word)) for word in words]
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, inputs)
        optimizer = model.getOptimizer(lr=.01)
        # The answer's residual is proposed to the reader, and pulled through
        # the field the reader read toward the understanding beneath it.
        commit, target, proposed, pulled = optimizer.commit, optimizer.numeric_target, [], []
        def targeted(*args, **kwargs):
            pulled.append(target(*args, **kwargs))
            return pulled[-1]
        def committed(*args, **kwargs):
            proposed.append({p: {k: v.clone() for k, v in group.items()} for p, group in optimizer.changes.items()})
            return commit(*args, **kwargs)
        monkeypatch.setattr(optimizer, 'numeric_target', targeted)
        monkeypatch.setattr(optimizer, 'commit', committed)
        reader = model.outputSpace.field_readout
        before = reader.weight.detach().clone()
        model.runBatch(train=True, optimizer=optimizer, batchSize=4,
            batch_override=(model.inputSpace.prepInput(inputs), model.outputSpace.prepOutput(batch[1])))
        answers = [group['A'] for changes in proposed for p, group in changes.items()
                   if p is reader.weight and 'A' in group]
        assert answers and all(bool(change.abs().sum() > 0) for change in answers)
        assert pulled and all(dx is not None and bool(dx.abs().sum() > 0) for dx in pulled)
        assert not torch.equal(reader.weight, before)
        # The reading's output is scored, and every trial's with it, before
        # any parameter is updated.
        assert measured and len(set(versions)) == 1
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_output_reads_its_understanding_when_generation_publishes_a_different_field():
    from SentencePath import output
    from Layers import Error
    model, state, _ = _sentence(True)
    model.answer_synthesis = False
    model._sentence_numeric_error = lambda state, sid, active, observation, **kwargs: observation['answer_field']
    understood = model._numeric_field
    generated = SimpleNamespace(evidence=torch.zeros_like(understood.evidence))
    model.conceptualSpace = SimpleNamespace(subspace=SimpleNamespace(
        _concept_ids=understood.concept_ids, _concept_activations=generated.evidence,
        _concept_where=None, _concept_when=None))
    observation = dict(record=SimpleNamespace(understanding_field=understood),
                       order_zero_field=generated)
    result = output(model, state, observation, 0, torch.ones(2, dtype=torch.bool), Error())
    assert result[0] is understood


def test_numeric_path_reads_its_composed_state_with_live_gradient():
    from Models import BasicModel
    model, state, parameters = _sentence(True)
    error = BasicModel._sentence_numeric_error(model, state, 0, torch.ones(2, dtype=torch.bool), {'record': None})
    gradients = torch.autograd.grad(error.sum(), parameters, allow_unused=True)
    assert all(gradient is not None and bool(gradient.abs().any()) for gradient in gradients)


def test_unsupervised_data_does_not_start_an_output_path():
    from SentencePath import output
    from Layers import Error
    model, state, _ = _sentence(False)
    assert output(model, state, {}, 0, torch.ones(2, dtype=torch.bool), Error()) == (None, None, None)
