"""Explicit exact-menu oracles for control-flow tests, outside native algebra."""
import torch
from Generative import InverseMenu


def exact_menu(left,right,legal,binary=0):
    left=torch.stack(left,1) if isinstance(left,(list,tuple)) else left
    right=torch.stack(right,1) if isinstance(right,(list,tuple)) else right
    zeros=left.new_zeros(legal.shape)
    effect=zeros.clone(); effect[:,:binary]=1; effect[:,-1]=-1
    return InverseMenu(left,right,legal,legal,zeros,left.new_zeros(*legal.shape,2),effect)


def all_available(parent,left,right,available,*args,**kwargs):
    if not kwargs.get('details',False):
        return available
    return exact_menu(left,right,available,len(args[0]) if args else 0)


def suffix(tops, pending, *, choices=1):
    B,T,D=tops.shape
    return (~pending,tops.new_zeros(B,T,3),tops.new_zeros(B,1,D),
            tops.new_zeros(B,T,choices,9),tops)


class FixedChoices(torch.nn.Linear):
    """The generate walk's choices scored by one fixed linear map of the
    walk's node, for tests of the walk itself; the model scores them by its
    rows of the one chooser (``OperationSelectionLayer.generate_logits``)."""
    def __init__(self, width, choices):
        super().__init__(width, choices)
        with torch.random.fork_rng(devices=[]):
            self.feature_projection = torch.nn.Linear(8, 1, bias=False)
        torch.nn.init.zeros_(self.feature_projection.weight)

    def forward(self, top, features=None):
        logits = super().forward(top.detach()[..., :self.in_features])
        if features is None:
            return logits
        return logits + self.feature_projection(features.detach()).squeeze(-1)


def fixed_choices(language, width, choices):
    """Give a toy language a :class:`FixedChoices` scorer of its walk."""
    policy = FixedChoices(width, choices)
    language.generate_policy = policy
    language.generate_policy_logits = policy
    language._generate_policy_width = width
    return policy


def prefer(language, choice, *, strength=5.):
    """The generate walk's choices scored to prefer one (a rule index, or the
    last, stop): a fixed score added to one choice of the chooser's rows
    (``LanguageSpace.generate_policy_logits``), which keep scoring and
    learning every choice, as a raised bias of one row would."""
    # A tensor, not a Python number, so a compiled walk lifts it as an input.
    fixed = torch.zeros(int(language._generate_choices))
    fixed[choice] = strength
    # The class's rows, so a later preference replaces an earlier one.
    from types import MethodType
    rows = MethodType(type(language).generate_policy_logits, language)
    def scores(top, features=None):
        return rows(top, features) + fixed.to(top)
    language.generate_policy_logits = scores
    return scores


def native_policy(language):
    """A stub language's generate choice, the one ``LanguageSpace`` makes."""
    from types import MethodType
    from Language import LanguageSpace
    language.choose_generate = MethodType(LanguageSpace.choose_generate, language)
    return language


def undeclared_arguments(language):
    """Toy algebra has no learned syntactic argument inventory."""
    from types import SimpleNamespace
    language.parts_of_speech = SimpleNamespace(index={},
        value_scores=lambda value: value.new_zeros(*value.shape[:-1], 0))
    language._generate_binary_rules = ()
    language._generate_unary_rules = ()
    return native_policy(language)


def standalone_answer(model, understanding, held, primed):
    """Supply a concluded root and its lexical bank to the standalone walk.

    A sentence record would route through the motor cortex. The root here
    already includes all conditioning and is the operand under test.
    """
    from dataclasses import replace
    from Generative import walk_bank
    from Output import PreparedGeneration
    source = replace(understanding, sentence_records=(), motor_cortex=None)
    assert held.conditioning_context is None
    materialized = model._materialize_answer_idea(source, held, held.questions)
    root = materialized[0]
    bank = walk_bank(model, root, primed)
    object.__setattr__(held, 'generation', PreparedGeneration(
        materialized, root, bank, None, torch.is_grad_enabled()))
    return model.reverseOutput(source, held)
