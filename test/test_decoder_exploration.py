"""The generate walk's greedy path and its recorded candidates."""
from types import SimpleNamespace, MethodType

import torch


def decoder(monkeypatch=None):
    # A walk captured by ``torch.while_loop`` runs without the default-device
    # mode: the stubs give their masks on the parent's device.
    from Language import OperatorControl
    from generation_fixtures import FixedChoices
    from Models import BasicModel
    if monkeypatch is not None:
        # This fixture tests the generic greedy/replay kernel. Its toy
        # arithmetic has an explicit all-actions eligibility oracle; the real
        # support mask is exercised in test_review11_contracts instead.
        from generation_fixtures import all_available
        import Generative
        monkeypatch.setattr(OperatorControl,'decoder_eligibility',staticmethod(all_available))
        monkeypatch.setattr(Generative,'selected_residual',lambda lang,parent,*a,**k:parent.new_zeros(len(parent),3))
    policy = FixedChoices(2, 3)
    with torch.no_grad():
        policy.weight.zero_()
        policy.bias.copy_(torch.tensor([0., -1., 2.]))
    language = SimpleNamespace(_tree_layer=lambda arity: SimpleNamespace(), _generate_binary_ops=(SimpleNamespace(meaning_layout=None),),
        _generate_unary_ops=(SimpleNamespace(meaning_layout=None),), generate_policy=policy, _concept_width=2,
        _generate_binary_rule_ids=torch.tensor([0]), _generate_binary_names=('toy_split',),
        _generate_unary_rule_ids=torch.tensor([1]), _generate_unary_names=('toy_negate',))
    from generation_fixtures import undeclared_arguments
    undeclared_arguments(language)
    language.inverse_scores = policy
    from generation_fixtures import undeclared_arguments
    undeclared_arguments(language)
    def binary(parent, *args, return_status=False, **kwargs):
        pair = (parent*.25, parent*.75)
        return (*pair, torch.zeros(parent.shape[0], dtype=torch.bool, device=parent.device)) if return_status else pair
    def unary(parent, *args, return_status=False, **kwargs):
        return (-parent, torch.zeros(parent.shape[0], dtype=torch.bool, device=parent.device)) if return_status else -parent
    language.reverse_binary_step = binary
    language.generate_unary_step = unary
    model = SimpleNamespace(attention=SimpleNamespace(control=language))
    model._output_generate_walk = MethodType(BasicModel._output_generate_walk, model)
    return model, policy


def test_single_legal_action_is_greedy_without_candidates(monkeypatch):
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model, _ = decoder(monkeypatch)
    model.attention.control._generate_unary_ops = ()
    model.attention.control.inverse_scores = lambda top,features=None: top.new_tensor([[3., 2.]]).expand(top.shape[0], -1)
    event = torch.tensor([[[1., 2.]]])
    result = model._output_generate_walk(event, 4, return_trace=True, return_candidates=True)
    assert result[1].tolist() == [1]
    assert result[4].tolist() == [[1, -1, -1, -1]]
    assert not result[5].any()
