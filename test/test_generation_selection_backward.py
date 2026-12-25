"""Rejected inverse images and discarded walk residuals have no pullback."""
from types import SimpleNamespace

import pytest
import torch


def conditioned_root(dtype, *, form_value=.5, for_value=.5, against_value=0., symbolic=False):
    from Models import BasicModel

    class Reader(torch.nn.Module):
        _question_conditioner = BasicModel._question_conditioner
        _question_conditioner_modules = BasicModel._question_conditioner_modules
        _selected_thought_chooser_modules = BasicModel._selected_thought_chooser_modules
        _collect_fresh_synthesis_modules = BasicModel._collect_fresh_synthesis_modules

        def objective_parameter_groups(self, optimizer):
            return {'output': tuple(self.question_conditioners.parameters())}

        def condition(self, idea, context):
            return BasicModel._condition_answer_on_question(
                self, idea[:, None], context, identity=symbolic)[:, 0]

    model = Reader()
    model._question_conditioner(392, device=torch.device('cpu'), dtype=dtype)
    idea = torch.full((1, 392), form_value, dtype=dtype, device='cpu')
    idea[:, 328:360], idea[:, 360:] = for_value, against_value
    root = model.condition(idea, idea.new_ones(1, __import__("Language").MLPTransformChooser.WHAT_CONTEXT_DIM))
    return model.question_conditioners['392'].weight, root


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_rejected_inverse_cannot_write_one_conditioner_lane(dtype, monkeypatch):
    from Generative import InverseMenu
    from Models import BasicModel
    import Generative
    import util

    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    weight, root = conditioned_root(dtype)
    # The alternative has a finite image but a singular native derivative
    # on the empty against lane. STOP is the only admissible image.
    def menu(_language, parent, live, **options):
        rejected = torch.cat((parent[:, :360], parent[:, 360:].sqrt()), -1)
        left = torch.stack((rejected, parent), 1)
        legal = torch.stack((torch.zeros_like(live), live), 1)
        zero = parent.new_zeros(legal.shape)
        return InverseMenu(left, left, legal, legal, zero,
                           parent.new_zeros(*legal.shape, 2), zero)
    monkeypatch.setattr(Generative, 'inverse_menu', menu)
    op = SimpleNamespace(meaning_layout=(328, 392))
    language = SimpleNamespace(_generate_binary_ops=(), _generate_unary_ops=(op,),
        _concept_width=392,
        inverse_scores=lambda parent, features=None: parent.new_zeros(len(parent), 2))
    from generation_fixtures import undeclared_arguments
    undeclared_arguments(language)
    result = BasicModel._output_generate_walk(SimpleNamespace(attention=SimpleNamespace(control=language)),
        root[:, None], 1, return_trace=True)
    assert result[4].tolist() == [[1]]
    loss = result[0].sum() + result[3].sum()
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(weight.grad).all()
    torch.testing.assert_close(weight.grad, torch.ones_like(weight), rtol=0, atol=0)


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_unary_chosen_by_another_stream_does_not_differentiate_a_rejected_operand(dtype):
    from Generative import selected_inverse
    from Language import OperatorControl

    class OneUnary:
        _generate_binary_ops = ()
        _generate_unary_ops = (SimpleNamespace(generate=torch.sqrt),)
        generate_unary_step = OperatorControl.generate_unary_step

    parent = torch.tensor([[.25], [0.]], dtype=dtype, requires_grad=True)
    choice = torch.tensor([0, 1])
    child, _ = selected_inverse(OneUnary(), parent, choice, torch.ones(2, dtype=torch.bool),
                                basis=None, basis_valid=None, require_symbols=False)
    torch.testing.assert_close(child, parent.new_tensor([[.5], [0.]]))
    child.sum().backward()
    torch.testing.assert_close(parent.grad, torch.ones_like(parent))


@pytest.mark.parametrize('dtype', (torch.float32, torch.float64))
def test_native_sum_inverse_has_finite_pullback_on_nearly_collinear_codes(dtype):
    from Language import OperatorControl, SumLayer
    operator = SumLayer()
    operator.meaning_layout = (328, 392)
    weight, parent = conditioned_root(dtype, form_value=.25, for_value=0., against_value=.25, symbolic=True)
    # The same binary32 epsilon is used in both charts. The second recovery
    # selected by the native inverse has a squared support of 1.615587e-27.
    left, right = torch.full_like(parent, .1), torch.full_like(parent, .4)
    left[:, 328:], right[:, 328:] = 0., 0.
    left[:, 328:360], right[:, 328:360] = torch.finfo(torch.float32).eps, 1.
    valid = torch.ones(1, 1, dtype=torch.bool)
    flag = torch.zeros(1, dtype=torch.bool)
    a, b, available = OperatorControl._bounded_binary_reconstruction(
        operator, parent, torch.zeros_like(parent), flag, flag, left[:, None], valid, 1,
        left_basis=left[:, None], right_basis=right[:, None], left_valid=valid, right_valid=valid)
    assert available.all() and torch.isfinite(a).all() and torch.isfinite(b).all()
    chosen = parent[:, :328].mean()
    loss = chosen + (a.sum() + b.sum()) * 0.
    torch.testing.assert_close(loss, chosen, rtol=0, atol=0)
    for objective in (loss, a.sum() + b.sum()):
        gradient, = torch.autograd.grad(objective, weight, retain_graph=True)
        assert torch.isfinite(gradient).all()


@pytest.mark.parametrize('streams', [1, 2])
def test_report_keeps_the_whole_paths_realization_detached(streams):
    from Output import AnswerConstruction
    from SentencePath import keep_output
    values = torch.nn.Parameter(torch.arange(1., streams+1))
    def output(x):
        return AnswerConstruction(x[:,None], None, x[:,None], x[:,None], x[:,None], (), tuple(map(str,x.tolist())))
    path = SimpleNamespace(construction=output(values*2), output_trace=(torch.ones(streams,1,dtype=torch.long),))
    model = SimpleNamespace()
    keep_output(model, path, torch.ones(streams, dtype=torch.bool))
    torch.testing.assert_close(model._kept_path_output.actual[:,0], torch.tensor([2.,4.])[:streams])
    assert model._kept_path_output_actions[:,0].tolist() == [1,1][:streams]
    assert not model._kept_path_output.actual.requires_grad


