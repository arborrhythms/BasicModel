"""Selected thoughts resolve live occurrences from the one interaction owner."""

from types import SimpleNamespace
from dataclasses import replace

import pytest
import torch

from Language import Grammar
from Layers import WhatInteractionMemory
from Meaning import ConceptualMeaning
from Memory import LTM0
from Queries import GrammaticalThoughtRegistry
from test_cs_symbol_table import _cs
from test_query_vp_boundaries import _context


def _world():
    cs = _cs()
    grammar = Grammar()
    grammar.load_from_grammar_file("complete.grammar")
    registry = GrammaticalThoughtRegistry.install(cs, grammar)
    memory = WhatInteractionMemory(batch=2, capacity=32, detach_mode="episode")
    source = torch.randn(3, cs.nDim, requires_grad=True)
    question = ConceptualMeaning(
        source,
        torch.ones(3, dtype=torch.bool),

        scope={"place": "workshop"},
        bindings={"x": ("sym", 7)},
    )
    from meaning_fixtures import unsupported as open_question
    question = open_question(question, (('referent', 0),))
    entry = memory.begin_thought_episode(question, work_budget=8)
    model = SimpleNamespace(conceptualSpace=cs, symbolSpace=SimpleNamespace(what_memory=memory))
    context = _context(
        cs, model=model, memory=memory, store=LTM0(cs.nDim))
    return registry, memory, source, memory.thought_reference(entry), context


def test_recall_reads_live_complete_question_across_a_detached_boundary():
    registry, memory, source, reference, context = _world()
    outer = registry.form("recall", reference, context=context)
    assert outer.role_refs[0] == reference
    result = registry.execute(outer, context)
    read = result.evidence["requested_meaning"]
    torch.testing.assert_close(read.roles, source.detach())
    assert not read.roles.requires_grad
    assert source.grad is None
    assert memory.thought_state().level == 0
    assert result.evidence["resolution_records_scanned"] == 1


def test_reading_a_reference_or_forming_a_candidate_does_not_change_level_or_history():
    registry, memory, _, reference, context = _world()
    before = memory.thought_history()
    for _ in range(3):
        registry.form("recall", reference, context=context)
    assert memory.thought_history() == before
    assert memory.thought_state().level == 0


def test_thought_occurrences_cannot_read_another_batch_row():
    registry, memory, _, reference, context = _world()
    with pytest.raises(ValueError, match="row|unavailable"):
        registry.form("recall", reference, context=replace(context, row=1))


def test_thought_read_after_restore_retains_all_roles_binding_scope_and_mode():
    registry, memory, _, reference, context = _world()
    snapshot = memory.thought_extras()
    memory.load_thought_extras(snapshot)
    result = registry.execute(registry.form("recall", reference, context=context), context)
    read = result.evidence["requested_meaning"]
    held = memory.thought_history()[0].meaning
    assert read is not held
    from ThoughtReferences import evidence_pair, open_slots
    assert evidence_pair(read) == (0., 0.) and open_slots(read) == (("referent", 0),)
    assert read.scope == (("place", "workshop"),)
    assert dict(read.bindings)["x"] == ("sym", 7)
    torch.testing.assert_close(read.role_mask, held.role_mask)
    torch.testing.assert_close(read.roles, held.roles)
