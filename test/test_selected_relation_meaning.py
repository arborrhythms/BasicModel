"""Owned compose actions preserve semantic operands lost by their folded root."""
from order_fixtures import force_order
from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch

import Language
from Models import BasicModel
from Queries import GrammaticalThoughtRegistry
from Understanding import Reading
from test_query_vp_boundaries import _world


def _program_owner(monkeypatch, *, face="part", interrogative=False, order_limit=None):
    cs, grammar, _legacy_registry, a, b, _context = _world(
        capacity=160, order_limit=order_limit, reserve_grammar=True)
    with torch.no_grad():
        cs.similarity_codebook.W.copy_(cs.similarity_codebook.W.sigmoid())
    registry = GrammaticalThoughtRegistry.install(cs, grammar)
    selected = next(
        index for index, rule in enumerate(grammar.rules_upward)
        if rule.space_role == "CS" and rule.method_name == face
        and rule.arity == 2)
    binary = tuple(
        index for index, rule in enumerate(grammar.rules_upward)
        if rule.space_role == "CS" and rule.arity == 2)
    unary = tuple(
        index for index, rule in enumerate(grammar.rules_upward)
        if rule.space_role == "CS" and rule.arity == 1)

    def bank(ids):
        return SimpleNamespace(ops=tuple(
            Language.GRAMMAR_LAYER_CLASSES[grammar.rules_upward[index].method_name]()
            if grammar.rules_upward[index].method_name in (face, 'whole', 'ask') else None
            for index in ids))

    operations=SimpleNamespace(ops=bank(binary).ops,unary_ops=bank(unary).ops,
                               argument_inputs=torch.empty(0, 2, dtype=torch.long),
                               d_model=registry._payload(a).shape[-1])
    # This fixture recovers selected kernels without constructing a chooser,
    # but its argument metadata follows the same configuration contract.
    operations.configure_arguments=MethodType(Language.OperationSelectionLayer.configure_arguments,operations)
    layer = SimpleNamespace(
        _binary_rule_ids={"CS": binary}, _unary_rule_ids={"CS": unary},
        operation_layer=operations)
    monkeypatch.setattr(Language, "TheGrammar", grammar)
    owner = Language.LanguageSpace(SimpleNamespace(
        subspace=SimpleNamespace(languageLayer=layer, muxedSize=0)))
    local = binary.index(selected)
    what_local = (next(
        index for index, rule in enumerate(
            tuple(grammar.rules_upward[rule_id] for rule_id in unary))
        if rule.method_name == "ask") if interrogative else None)
    leaves = torch.stack((
        .25 * registry._payload(a), .75 * registry._payload(b)
    )).detach().requires_grad_()
    folded = layer.operation_layer.ops[local].compose(
        leaves[0].reshape(1, 1, -1),
        leaves[1].reshape(1, 1, -1)).reshape(-1)
    end = torch.cat((folded.unsqueeze(0), leaves.new_zeros(2, leaves.shape[-1])))

    def program(values=leaves, refs=(a, b)):
        actions = torch.tensor(
            [[0, -1, 0], [0, -1, 1], [1, local, -1]], dtype=torch.long)
        if what_local is not None:
            actions = torch.cat((actions, torch.tensor(
                [[2, what_local, -1]], dtype=actions.dtype)))
        return Reading(
            rows=torch.tensor([3, 5]), word_rows=torch.tensor([7, 9]),
            activations=torch.tensor([.25, .75]), leaves=values,
            actions=actions,
            targets=torch.tensor([local, -1]), end_state=end,
            concept_ids=torch.tensor([reference[1] for reference in refs]))

    return cs, grammar, registry, owner, leaves, program, a, b


@pytest.mark.parametrize(
    "face,order", [("part", (0, 1)), ("whole", (1, 0))])
@pytest.mark.parametrize("interrogative", [False, True])
def test_selected_binary_relation_preserves_signed_operands_middle_vp_and_mode(
        monkeypatch, face, order, interrogative):
    _cs, _grammar, registry, owner, leaves, program, a, b = _program_owner(
        monkeypatch, face=face, interrogative=interrogative)
    entry = program()
    before = entry.actions.clone()
    meaning = owner.program_meaning(entry, registry)
    canonical = registry.form(
        face, a, b)
    assert meaning.role_refs == canonical.role_refs
    assert meaning.metadata() == canonical.metadata() and meaning.polarity
    assert meaning.role_mask.tolist() == [True, True, True]
    torch.testing.assert_close(meaning.roles[1], canonical.roles[1])
    torch.testing.assert_close(meaning.roles[0], leaves[order[0]])
    torch.testing.assert_close(meaning.roles[2], leaves[order[1]])
    torch.testing.assert_close(entry.actions, before)
    (meaning.roles[0].sum() + 2 * meaning.roles[2].sum()).backward()
    expected = torch.empty_like(leaves)
    expected[order[0]] = 1
    expected[order[1]] = 2
    torch.testing.assert_close(leaves.grad, expected)


def test_changed_part_operand_remains_distinguishable_when_folded_root_is_identical(
        monkeypatch):
    _cs, _grammar, _registry, owner, leaves, program, _a, _b = _program_owner(
        monkeypatch)
    other = leaves.detach().clone()
    other[0] *= 3
    first, second = program(), program(other)
    torch.testing.assert_close(first.end_state, second.end_state)
    left, right = (owner.program_meaning(item, _registry) for item in (first, second))
    assert not torch.equal(left.roles[0], right.roles[0])
    torch.testing.assert_close(left.roles[1:], right.roles[1:])


@pytest.mark.parametrize("face", ["part"])
def test_unreduced_lexical_relation_keeps_signed_operands_and_native_vp(
        monkeypatch, face):
    """A three-slot lexical relation is still one selected meaning.

    The parser may retain a complete relative sentence in STM rather than
    folding it through a binary structural face.  Its middle leaf is already
    the registry-owned native VP, while the two noun leaves remain live,
    signed semantic operands.  Recovering it must not fall back to its
    physical end-state or reinterpret a native address as a value.
    """
    _cs, _grammar, registry, owner, leaves, _program, a, b = _program_owner(
        monkeypatch, face=face)
    canonical = registry.form(face, a, b)
    vp = canonical.role_refs[1]
    lexical = torch.stack((
        leaves[0], torch.randn_like(leaves[0]), leaves[1],
    )).detach().requires_grad_()
    entry = Reading(
        rows=torch.tensor([3, 4, 5]),
        word_rows=torch.tensor([7, 8, 9]),
        activations=torch.tensor([-.25, 1.0, .75]),
        leaves=lexical,
        actions=torch.tensor(
            [[0, -1, 0], [0, -1, 1], [0, -1, 2]], dtype=torch.long),
        targets=torch.tensor([-1]),
        end_state=torch.zeros(3, lexical.shape[-1]),
        concept_ids=torch.tensor([a[1], vp[1], b[1]]),
        lexical_forms=(None, face, None),
    )

    meaning = owner.program_meaning(entry, registry)

    assert meaning is not None
    assert not hasattr(meaning, "mode") and meaning.polarity
    assert meaning.role_refs == canonical.role_refs
    torch.testing.assert_close(meaning.roles[0], lexical[0])
    torch.testing.assert_close(meaning.roles[1], canonical.roles[1])
    torch.testing.assert_close(meaning.roles[2], lexical[2])
    (meaning.roles[0].sum() + 2 * meaning.roles[2].sum()).backward()
    expected = torch.zeros_like(lexical)
    expected[0] = 1
    expected[2] = 2
    torch.testing.assert_close(lexical.grad, expected)


def test_unreduced_lexical_converse_uses_its_anchored_grammar_form(
        monkeypatch):
    """A shared canonical VP must not erase a lexical converse's role order.

    ``part`` and ``whole`` deliberately share the canonical ``part`` VP and
    checked executor.  The retained middle anchor is grammar provenance, not
    a learned surface/row/ID feature: it tells recovery which declared form
    supplied the lexical infix so the form's canonical permutation can place
    the two signed leaves correctly.
    """
    _cs, _grammar, registry, owner, leaves, _program, whole, part = _program_owner(
        monkeypatch, face="whole")
    canonical = registry.form("whole", whole, part)
    vp = canonical.role_refs[1]
    lexical = torch.stack((
        leaves[0], torch.randn_like(leaves[0]), leaves[1],
    )).detach().requires_grad_()
    entry = Reading(
        rows=torch.tensor([3, 4, 5]),
        word_rows=torch.tensor([7, 8, 9]),
        activations=torch.tensor([-.25, 1.0, .75]),
        leaves=lexical,
        actions=torch.tensor(
            [[0, -1, 0], [0, -1, 1], [0, -1, 2]], dtype=torch.long),
        targets=torch.tensor([-1]),
        end_state=torch.zeros(3, lexical.shape[-1]),
        concept_ids=torch.tensor([whole[1], vp[1], part[1]]),
        lexical_forms=(None, "whole", None),
    )

    meaning = owner.program_meaning(entry, registry)

    assert meaning is not None
    assert meaning.role_refs == canonical.role_refs
    torch.testing.assert_close(meaning.roles[0], lexical[2])
    torch.testing.assert_close(meaning.roles[2], lexical[0])
    (meaning.roles[0].sum() + 2 * meaning.roles[2].sum()).backward()
    expected = torch.zeros_like(lexical)
    expected[2] = 1
    expected[0] = 2
    torch.testing.assert_close(lexical.grad, expected)

    # A checkpoint made before form provenance existed must decline this
    # ambiguous shared-VP lexical relation rather than inventing the first
    # declaration's orientation.
    legacy = replace(entry, lexical_forms=None)
    assert owner.program_meaning(legacy, registry) is None


def test_selected_unary_thought_keeps_its_live_leaf_and_question_mode(monkeypatch):
    """A thought-only unary has its own native VP without a compose no-op."""
    _cs, _grammar, registry, owner, leaves, _program, _a, _b = _program_owner(monkeypatch)
    assert all(rule.method_name != 'quantize' for rule in owner._compose_unary_rules)
    leaf = leaves[:1].detach().clone().requires_grad_()
    meaning = registry.form('exist', leaf[0])
    canonical = registry.form('exist', leaf[0])
    assert not hasattr(meaning, 'mode') and meaning.polarity
    assert meaning.role_refs == canonical.role_refs
    assert meaning.role_mask.tolist() == [True, True, False]
    torch.testing.assert_close(meaning.roles[0], leaf[0])
    torch.testing.assert_close(meaning.roles[1], canonical.roles[1])
    meaning.roles[0].sum().backward()
    torch.testing.assert_close(leaf.grad, torch.ones_like(leaf))


def test_selected_unary_description_does_not_invent_an_occurrence(monkeypatch):
    """A word ID is never reinterpreted as an LTM or thought occurrence."""
    from test_query_vp_boundaries import _context
    cs, _grammar, registry, owner, leaves, _program, _a, _b = _program_owner(monkeypatch)
    assert all(rule.method_name != 'arma' for rule in owner._compose_unary_rules)
    with pytest.raises((TypeError, ValueError), match='occurrence|reference'):
        registry.form('query', ('sym', 917), context=_context(cs))


def test_capture_reads_anchored_form_from_retained_word_rows():
    """WORD rows dispatch the forward's decision, even for a shared OBJECT."""
    owner = SimpleNamespace(
        inputSpace=SimpleNamespace(
            _ar_word_concept_rows=torch.tensor([[7, 11, -1], [11, 7, -1]]),
            _ar_word_object_rows=torch.tensor([[19, 19, -1], [19, 19, -1]]),
            _ar_word_lexical_forms={7: "whole", 11: "part"}),
    )

    forms = BasicModel._word_lexical_forms(owner, 2, 3)

    assert forms == (("whole", "part", None), ("part", "whole", None))
    owner.inputSpace._ar_word_lexical_forms[7] = "equal"
    assert forms[0][0] == "whole"


def test_capture_does_not_invent_anchoring_for_an_unresolved_word():
    owner = SimpleNamespace(
        inputSpace=SimpleNamespace(
            _ar_word_concept_rows=torch.tensor([[-1, 7]])),
        perceptualSpace=SimpleNamespace(
            _forward_input={"word_texts": [["wholeOf", "wholeOf"]]}),
        languageSpace=SimpleNamespace(_surface_anchors={"wholeof": "whole"}),
    )

    assert BasicModel._word_lexical_forms(owner, 1, 2) == ((None, None),)


@pytest.mark.usefixtures('taught_models')
@pytest.mark.usefixtures('eager_reading')
def test_forward_anchor_capture_survives_text_and_grammar_changes(
        tmp_path, monkeypatch):
    """Real staging freezes the form before any observation writer captures it."""
    from test_compiled_word_chunk import (
        _stage_fullgraph_tensor_peer, _tiny_canonical_model,
    )

    # The paired rows repeated attend and done, leaving one reading empty.
    # Both anchored forms must arrive before their readings are compared.
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets="16",
                                  language_overrides={'rulesAvailable': 'attend enqueue symbolize interpret'})
    model.eval()
    model._tensor_peer_while_eager = True
    model._chart_compose_per_word = lambda: None
    try:
        from reading_fixtures import capture_readings, read_in_source_order
        read_in_source_order(model, monkeypatch)
        # Learned legality (item 1.2) leaves the untaught chooser free to take an
        # operator that cannot run, round after round, and never look: the
        # supplied reading names only the look and the enqueue after it.
        monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
        model._install_unit_span_fn()
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, ["wholeOf", "partOf"])
        with torch.no_grad(), capture_readings(model) as sentences:
            inputs = model.inputSpace.prepInput(["wholeOf", "partOf"])
            model(inputs)
        current = tuple(next((sentences[sid][row] for sid in sorted(sentences, reverse=True)
                              if sentences[sid][row] is not None), None) for row in range(2))
        # A caller-owned temporary probe survives changes to staging/grammar.
        model.perceptualSpace._forward_input.pop("word_texts", None)
        monkeypatch.setattr(model.languageSpace, "_surface_anchors", {})
        monkeypatch.setattr(Language.TheGrammar, "surface_anchors", {})

        assert sentences[0][0].lexical_forms == ("whole",)
        assert sentences[0][1].lexical_forms == ("part",)
        assert current[0] is sentences[0][0]
        assert current[1] is sentences[0][1]
        held = sentences[0][0].detached()
        nominated_forms(model, ["other", "words"])
        with torch.no_grad():
            _stage_fullgraph_tensor_peer(model, ["other", "words"])
        assert all(form is None for row in model._word_lexical_forms(
            2, model.inputSpace._word_active_mask.shape[1]) for form in row)
        assert not set(held.word_rows.tolist()).intersection(
            model.inputSpace._ar_word_lexical_forms)
        staged = model.inputSpace._ar_word_lexical_forms
        assert staged
        model.inputSpace.Reset(hard=False)
        assert model.inputSpace._ar_word_lexical_forms is staged
        model.inputSpace.Reset(hard=True)
        assert model.inputSpace._ar_word_lexical_forms == {}
        assert held.lexical_forms == ("whole",)
    finally:
        model.End()
        model.symbolSpace.soft_reset()


def test_native_addresses_do_not_become_semantic_operand_values(monkeypatch):
    cs, _grammar, _registry, owner, _leaves, program, a, b = _program_owner(
        monkeypatch)
    aliases = []
    for original in (a, b):
        reference = ("sym", cs.new_concept())
        force_order(cs, reference[1], 0)
        row = cs._csw_concept_row(0, reference[1])
        with torch.no_grad():
            cs.similarity_codebook.getW()[row].copy_(_registry._payload(original))
        aliases.append(reference)
    first = owner.program_meaning(program(), _registry)
    renamed = owner.program_meaning(program(refs=tuple(aliases)), _registry)
    torch.testing.assert_close(first.roles, renamed.roles)
    assert renamed.role_refs[0] == aliases[0]
    assert renamed.role_refs[2] == aliases[1]


def test_owned_local_rule_meaning_survives_global_grammar_reconfiguration(
        monkeypatch):
    _cs, grammar, registry, owner, leaves, program, a, b = _program_owner(
        monkeypatch, interrogative=True)
    entry = program()
    grammar.configure({"compose": {"S": ["sum(S,S)"]}})
    meaning = owner.program_meaning(entry, registry)
    assert not hasattr(meaning, "mode")
    assert meaning.role_refs == registry.form("part", a, b).role_refs
    torch.testing.assert_close(meaning.roles[0], leaves[0])


@pytest.mark.parametrize("wrapper, expected", [("not", False), ("non", None)])
def test_selected_relation_preserves_declared_outer_polarity(
        monkeypatch, wrapper, expected):
    """Negation flips polarity; exclusion belongs to the closing evidence."""
    _cs, _grammar, registry, owner, leaves, program, a, b = _program_owner(
        monkeypatch, interrogative=True)
    unary = next(
        index for index, rule in enumerate(owner._compose_unary_rules)
        if rule.method_name == wrapper)
    entry = program()
    actions = torch.cat((entry.actions, torch.tensor(
        [[2, unary, -1]], dtype=entry.actions.dtype)), dim=0)
    meaning = owner.program_meaning(replace(entry, actions=actions), registry)
    if expected is None:
        assert meaning is None
        return
    assert not hasattr(meaning, "mode")
    assert meaning.polarity is expected
    assert meaning.role_refs == registry.form("part", a, b).role_refs
    torch.testing.assert_close(meaning.roles[0], leaves[0])
    torch.testing.assert_close(meaning.roles[2], leaves[1])


@pytest.mark.parametrize("path", ["forward", "packed"])
def test_observation_boundary_uses_selected_relation_before_prediction_and_ltm(
        monkeypatch, path):
    from Layers import SymbolExpectation
    from Memory import LTM0
    from reading_fixtures import commit_reading

    cs, _grammar, registry, owner, leaves, program, _a, _b = _program_owner(
        monkeypatch, interrogative=False)
    entry = program()
    calls = []
    discourse = SymbolExpectation(n_symbols=8, max_depth=8, n_dim=cs.nDim,
        concept_dim=cs.nDim)
    discourse.set_symbol_bank(torch.eye(discourse.concept_dim))
    store = LTM0(cs.nDim, capacity=16)
    monkeypatch.setattr(
        registry, "execute",
        lambda *args, **kwargs: pytest.fail("query executed during observation"))
    # This observation starts without the catalogue fixture's asserted pair.
    cs._concept_allocator.parts.remove(_a[1], _b[1])
    before_parts = set(cs._concept_allocator.parts.indices().tolist())
    model, _, _ = commit_reading(owner, registry, entry, store, discourse=discourse, document='doc')
    # The first operand is order one. Native comprehension keeps its idea
    # occurrence, whose referent is the same selected concept; the old
    # helper silently treated both operands as order zero.
    assert len(store) == 1
    assert store.meaning_of(0).role_refs[0] == _a
    field = model._sentence_fields[0][0]
    row = store.location(field.row_id)
    assert set(store.parts.indices().tolist()) == before_parts | {row[1]}
    stored = store.meaning_of(row)
    assert "mode" not in stored.metadata()
    assert stored.role_refs[:2] == (store.occurrence_of(0), _b)
    assert stored.role_mask.tolist() == [True, True, False]
    assert store.row(row)["evidence"] == (0., 0.)
    assert not stored.roles.requires_grad
    assert discourse.situation_references()[0].occurrence == ('sym', row[1])


@pytest.mark.parametrize('word_available', [True, False])
def test_program_concepts_do_not_mistake_an_unpromoted_handle_for_a_concept(monkeypatch, word_available):
    cs, grammar, registry, language, leaves, program, a, b = _program_owner(monkeypatch)
    transient = int(cs.mtm.transient_ids[0])
    entry = program()
    actual_refs = torch.tensor([[[a[1], transient]]])
    journal = SimpleNamespace(_choice_refs=actual_refs,
        _choice_values=torch.stack((leaves[0], leaves[1], entry.end_state[0]))[None,None])
    host = SimpleNamespace(_concept_owner=lambda:cs, languageSpace=language,
        symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(names_issued=torch.tensor(7))), _reconstruction_stack=lambda:journal,
        inputSpace=SimpleNamespace(_ar_word_concept_ids=torch.tensor([[a[1],b[1] if word_available else -1]])),
        conceptualSpace=SimpleNamespace(stm=SimpleNamespace(strata=SimpleNamespace(capture=lambda *args, **kwargs:None))))
    positions=torch.tensor([[0,1]])
    captured,=BasicModel._program_entries(host,
        (positions,entry.actions[None],entry.targets[None],torch.tensor([[-1,-1,0]])),
        leaves[None],entry.rows[None],entry.word_rows[None],entry.activations[None],entry.end_state[None],
        concept_ids=torch.tensor([[a[1],transient]]))
    assert captured.concept_ids.tolist() == [a[1],b[1] if word_available else -1]
    assert captured.operation_refs[-1].tolist() == [a[1],transient]
    torch.testing.assert_close(captured.leaves,leaves)
    meaning=language.program_meaning(captured,registry)
    if word_available:
        assert meaning.role_refs == registry.form('part',a,b).role_refs
    else:
        assert meaning is None
    assert transient not in cs._concept_allocator.concepts
