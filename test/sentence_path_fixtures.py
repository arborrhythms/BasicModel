"""Loss-side fixtures for the single whole-path answer reader."""
from types import SimpleNamespace, MethodType
import torch


def answer(model, meanings, surface, *, registry=None):
    from Layers import Error
    from Models import BasicModel
    from SentencePath import answer_cost
    from ThoughtReferences import bindings
    from dataclasses import replace
    active = torch.ones(len(meanings), dtype=torch.bool)
    registry = Error(row_mask=active) if registry is None else registry
    model._set_answer_silence_mask = MethodType(BasicModel._set_answer_silence_mask, model)
    model._output_target_cost = lambda construction, targets: surface
    thoughts = tuple((row, SimpleNamespace(meaning=replace(meaning,
        bindings=dict(bindings(meaning), _evidence_kind='retrieval'))))
        for row, meaning in enumerate(meanings))
    return answer_cost(model, None, thoughts, model._sentence_answer_questions, active, registry)
