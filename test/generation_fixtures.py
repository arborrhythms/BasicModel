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


def native_policy(language, *, cost=0.):
    """Isolated inverse/credit fixtures omit application pressure explicitly."""
    from types import MethodType
    from Language import LanguageSpace
    language.operator_cost = cost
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
