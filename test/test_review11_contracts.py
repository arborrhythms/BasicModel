"""Review §11: an affine numeric answer and support-governed decoding."""
from DecompositionChooser import DecompositionChooser
from types import MethodType, SimpleNamespace

import pytest
import torch


def test_numeric_head_does_not_call_learned_retrieval():
    from Models import BasicModel
    from Spaces import SubSpace
    shape = (3, 2)
    value = torch.tensor([[[1., 2.], [0., 0.], [0., 0.]]])
    sub = SubSpace.from_tensor(value, inputShape=shape, outputShape=shape,
                              nInputDim=2, nOutputDim=2)
    class Head:
        reads_field = False
        inputShape = shape
        def __call__(self, carrier):
            return carrier
    model = SimpleNamespace(outputSpace=Head(), word_brackets=True,
        answer_synthesis=False, answer_record_reader=None, perceptualSpace=SimpleNamespace(subspace=sub))
    state = (value[:, 0], value, torch.ones(1, dtype=torch.long))
    result = BasicModel._forward_head(model, sub, sentence_state=state)
    torch.testing.assert_close(result.materialize(), value)


def decoder():
    from Language import OperatorControl
    from generation_fixtures import FixedChoices
    from Models import BasicModel
    class Sum:
        inverse_kind = 'search'
        @staticmethod
        def compose(left, right):
            return left + right
    policy = FixedChoices(2, 2)
    with torch.no_grad():
        policy.weight.zero_()
        policy.bias.copy_(torch.tensor([0., 20.]))
    language = SimpleNamespace(_generate_binary_ops=(Sum(),), _generate_unary_ops=(),
        generate_policy=policy, inverse_scores=policy, _concept_width=2,
        decomposition_chooser=DecompositionChooser())
    from generation_fixtures import undeclared_arguments
    undeclared_arguments(language)
    for name in ('reverse_binary_step', '_reverse_of_binary_op'):
        setattr(language, name, MethodType(getattr(OperatorControl, name), language))
    language._bounded_binary_reconstruction = OperatorControl._bounded_binary_reconstruction
    from generation_fixtures import undeclared_arguments
    undeclared_arguments(language)
    model = SimpleNamespace(attention=SimpleNamespace(control=language))
    model._output_generate_walk = MethodType(BasicModel._output_generate_walk, model)
    return model, policy


@pytest.mark.parametrize('chunk_in_bank', [False, True])
@pytest.mark.parametrize('compiled', [False, True])
def test_supported_compound_cannot_stop_even_with_a_chunk_code(monkeypatch, chunk_in_bank, compiled):
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _ = decoder()
    event = torch.tensor([[[1., 1.], [0., 0.], [0., 0.]]])
    bank = torch.tensor([[[1., 0.], [0., 1.], [1., 1.]]])
    valid = torch.tensor([[True, True, chunk_in_bank]])
    if compiled:
        # This stand-alone decoder enters the private walk directly. Normal
        # model entry points prepare the loop's gradient anchors on the host.
        from Models import _ensure_grad_anchors
        _ensure_grad_anchors(event.device, (event.dtype,))
    fn = (torch.compile(model._output_generate_walk, backend='inductor', fullgraph=True)
          if compiled else model._output_generate_walk)
    out, count, truncated, _, actions, certified, residuals, frontier, features, tops = fn(
        event, 6, basis=bank, basis_valid=valid, return_trace=True)
    assert count.tolist() == [2]
    assert not truncated.any()
    assert actions.tolist() == [[0, 1, 1, -1, -1, -1]]
    torch.testing.assert_close(out[:, :2], bank[:, :2])


def test_single_symbol_cannot_be_split_by_a_large_undo_logit(monkeypatch):
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, policy = decoder()
    with torch.no_grad():
        policy.bias.copy_(torch.tensor([20., 0.]))
    event = torch.tensor([[[1., 0.], [0., 0.], [0., 0.]]])
    bank = torch.tensor([[[1., 0.], [0., 1.]]])
    out, count, truncated, _, actions, certified, residuals, frontier, features, tops = model._output_generate_walk(
        event, 6, basis=bank, basis_valid=torch.ones(1, 2, dtype=torch.bool), return_trace=True)
    assert count.tolist() == [1]
    assert not truncated.any()
    assert actions.tolist() == [[1, -1, -1, -1, -1, -1]]
    torch.testing.assert_close(out[:, 0], event[:, 0])


def test_no_shortlist_support_is_unavailable_not_a_pseudo_terminal(monkeypatch):
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _ = decoder()
    event = torch.tensor([[[1., 1.], [0., 0.]]], requires_grad=True)
    out, count, truncated, _, actions, certified, residuals, frontier, features, tops = model._output_generate_walk(
        event, 4, basis=event, basis_valid=torch.zeros(1, 2, dtype=torch.bool), return_trace=True)
    assert count.tolist() == [0]
    assert truncated.all()
    assert actions.tolist() == [[-1, -1, -1, -1]]
    assert torch.isfinite(out).all()


def test_capacity_does_not_make_stop_eligible_for_a_compound(monkeypatch):
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _ = decoder()
    event = torch.tensor([[[1., 1.]]])
    bank = torch.tensor([[[1., 0.], [0., 1.]]])
    out, count, truncated, _, actions, certified, residuals, frontier, features, tops = model._output_generate_walk(
        event, 4, basis=bank, basis_valid=torch.ones(1, 2, dtype=torch.bool), return_trace=True)
    assert count.tolist() == [0] and truncated.all()
    assert actions.tolist() == [[-1, -1, -1, -1]]
    assert torch.isfinite(out).all()


def test_free_policy_has_no_pathwise_credit_between_supported_operations(monkeypatch):
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _ = decoder()
    language = model.attention.control
    class Difference:
        inverse_kind = 'search'
        @staticmethod
        def compose(left, right):
            return left - right
    language._generate_binary_ops += (Difference(),)
    from generation_fixtures import fixed_choices
    fixed_choices(language, 2, 3)
    with torch.no_grad():
        language.generate_policy.weight.zero_()
        language.generate_policy.bias.copy_(torch.tensor([1., 0., 20.]))
    event = torch.tensor([[[.5, .5], [0., 0.], [0., 0.]]], requires_grad=True)
    bank = torch.tensor([[[.5, 0.], [0., .5], [.5, 1.]]])
    out, count, truncated, _, actions, alternatives, prefix, certified, residuals, frontier, features, tops = model._output_generate_walk(
        event, 6, basis=bank, basis_valid=torch.ones(1, 3, dtype=torch.bool), return_candidates=True)
    assert alternatives[0, 0] and actions[0, 0] == 0
    assert count.tolist() == [2] and not truncated.any()
    out[:, 0].sum().backward()
    gradient = language.generate_policy.bias.grad
    assert gradient is None or not gradient.any()  # CE is supplied only by the teacher


@pytest.mark.parametrize('configuration', ['XOR_grammar.xml', 'MM_xor.xml'])
def test_actual_numeric_routes_never_retrieve(monkeypatch, configuration):
    from test_mm_xor import _fresh_model
    model, _, data = _fresh_model('data/' + configuration)
    def forbidden(*args, **kwargs):
        raise AssertionError('nonlinear reader reached a numeric gate')
    import ThoughtFeatures
    monkeypatch.setattr(ThoughtFeatures, 'attend_meanings', forbidden)
    raw, _ = next(iter(data.data_loader(split='train', num_streams=4)))
    with torch.no_grad():
        result = model.forward(model.inputSpace.prepInput(raw))
    assert torch.isfinite(result[2]).all()
    model.End()


def test_thought_retrieval_keeps_the_query_live_and_does_not_write_keys():
    from Queries import ConceptualMeaning
    from ThoughtFeatures import attend_meanings
    asked = torch.tensor([1., .5], requires_grad=True)
    keys = [torch.tensor(value, requires_grad=True) for value in ([1., 0.], [0., 2.])]
    query = ConceptualMeaning.from_description(asked)
    records = tuple((ConceptualMeaning.from_description(key), trust) for key, trust in zip(keys, (1., .5)))
    read = attend_meanings(query, records)
    # The nearer record leads the read, and no record is copied whole.
    assert read[0] > read[1] / 2 > 0
    read.square().sum().backward()
    assert asked.grad.abs().sum() > 0
    assert all(key.grad is None for key in keys)
    # With no record the read is empty but for the incomplete flag.
    empty = attend_meanings(query, (), incomplete=True)
    assert empty[-1] == 1 and not empty[:-1].any()
