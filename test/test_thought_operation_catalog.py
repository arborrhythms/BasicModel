from definition_fixtures import class_over
from Queries import ConceptualSpaceCapability
from AccessibleMind import Subsystem as Mind
"""Reviewer probes for item 0's single structural thought-operation catalog."""

from types import SimpleNamespace

import pytest
import torch

from Language import Grammar
from test_cs_symbol_table import _cs, _D
from order_fixtures import force_order


def _family(*, compose=True, generate=True, thought=True,
            reverse_inputs=("argin1", "argin2")):
    """Return one minimal structural family, optionally selected for thought."""
    config = {}
    if compose:
        config["compose"] = {
            "rule": ["part_argout1 = part.forward(part_argin1, part_argin2)"]}
    if thought:
        config["thought"] = {
            "rule": ["part_argout1 = part.thought(part_argin1, part_argin2)"]}
    if generate:
        lhs = ", ".join("part_" + role for role in reverse_inputs)
        config["generate"] = {
            "rule": [lhs + " = part.reverse(part_argout1)"]}
    return config


def _only_operation(grammar):
    operations = grammar.thought_operations
    assert isinstance(operations, tuple)
    assert len(operations) == 1
    return operations[0]


def test_structural_pair_derives_one_immutable_thought_operation_without_queries():
    """Forward/reverse structural declarations, not <Queries>, own the contract."""
    grammar = Grammar()
    grammar.configure(_family())

    operation = _only_operation(grammar)
    assert operation.semantic_id == "part"
    assert operation.operand_roles == ("argin1", "argin2")
    assert operation.result_role == "argout1"
    assert operation.forward_rule_ids
    assert operation.reverse_rule_ids


@pytest.mark.parametrize(
    ("compose", "generate", "forward", "reverse"),
    [(True, False, True, False), (False, True, False, True)],
)
def test_a_structural_face_in_either_section_enters_the_same_boundary_catalog(
        compose, generate, forward, reverse):
    """A thought-capable family is not restricted to the input parse path."""
    grammar = Grammar()
    grammar.configure(_family(compose=compose, generate=generate))

    operation = _only_operation(grammar)
    assert operation.semantic_id == "part"
    assert bool(operation.forward_rule_ids) is forward
    assert bool(operation.reverse_rule_ids) is reverse


def test_paired_structural_faces_with_inconsistent_roles_fail_at_configuration():
    grammar = Grammar()
    with pytest.raises(ValueError, match="part|role|contract"):
        grammar.configure(_family(reverse_inputs=("argin1",)))


def test_thought_section_selects_the_boundary_catalogue_not_all_structural_rules():
    """A model may compose two operators while authorizing only one to think."""
    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": [
            "part_argout1 = part.forward(part_argin1, part_argin2)",
            "equal_argout1 = equal.forward(equal_argin1, equal_argin2)",
        ]},
        "thought": {"rule": [
            "equal_argout1 = equal.thought(equal_argin1, equal_argin2)",
        ]},
        "generate": {"rule": [
            "part_argin1, part_argin2 = part.reverse(part_argout1)",
            "equal_argin1, equal_argin2 = equal.reverse(equal_argout1)",
        ]},
    })

    assert tuple(operation.semantic_id for operation in grammar.thought_operations) == (
        "equal",)


def test_structural_operator_without_thought_declaration_is_not_a_boundary_action():
    """Speech/understanding availability must not imply thought permission."""
    grammar = Grammar()
    grammar.configure(_family(thought=False))

    assert grammar.thought_operations == ()


def test_thought_role_contract_must_match_its_structural_operator():
    grammar = Grammar()
    with pytest.raises(ValueError, match="part|role|contract"):
        grammar.configure({
            "compose": {"rule": [
                "part_argout1 = part.forward(part_argin1, part_argin2)",
            ]},
            "thought": {"rule": [
                "part_argout1 = part.thought(part_argin2, part_argin1)",
            ]},
        })


def test_thought_only_operator_is_available_without_speech_or_understanding_faces():
    """Each grammar section has its own allowed operators and context."""
    from Queries import GrammaticalThoughtRegistry

    grammar = Grammar()
    grammar.configure({
        "thought": {"rule": [
            "part_argout1 = part.thought(part_argin1, part_argin2)",
        ]},
    })

    assert tuple(item.semantic_id for item in grammar.thought_operations) == (
        "part",)
    operation = grammar.thought_operations[0]
    assert operation.forward_rule_ids == operation.reverse_rule_ids == ()
    assert operation.forms[0].forward_rule_ids == operation.forms[0].reverse_rule_ids == ()
    registry = GrammaticalThoughtRegistry.install(_cs(), grammar)
    assert registry.executable_operation_ids == ("part",)


def test_ispart_can_have_structural_and_thought_faces_under_one_exact_name():
    """The model may use `isPart` in compose and thought without aliases."""
    from Queries import GrammaticalThoughtRegistry

    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": [
            "isPart_argout1 = isPart.forward(isPart_argin1, isPart_argin2)",
        ]},
        "thought": {"rule": [
            "isPart_argout1 = isPart.thought(isPart_argin1, isPart_argin2)",
        ]},
    })

    assert tuple(item.semantic_id for item in grammar.thought_operations) == (
        "isPart",)
    registry = GrammaticalThoughtRegistry.install(_cs(), grammar)
    assert registry.executable_operation_ids == ("isPart",)


def test_thought_selection_requires_a_checked_executor_at_registry_install():
    """A model cannot turn a structural-only fold into a thought action."""
    from Queries import GrammaticalThoughtRegistry

    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": [
            "union_argout1 = union.forward(union_argin1, union_argin2)",
        ]},
        "thought": {"rule": [
            "union_argout1 = union.thought(union_argin1, union_argin2)",
        ]},
    })

    with pytest.raises(ValueError, match="union|executor|thought"):
        GrammaticalThoughtRegistry.install(_cs(), grammar)


@pytest.mark.parametrize(
    "config",
    [
        {"Queries": {"query": ["isPart(X, Y)"]}},
        {"Symbolic": {"Queries": {"query": ["isPart(X, Y)"]}}},
    ],
)
def test_queries_block_is_not_a_second_thought_catalogue(config):
    """Retirement applies to top-level and sectioned grammar syntax."""
    grammar = Grammar()
    with pytest.raises(ValueError, match="Queries|thought|catalogue"):
        grammar.configure(config)


def test_canonical_thought_executor_joins_only_a_declared_thought_form():
    """Table entries still require an exact model thought declaration."""
    from Queries import GrammaticalThoughtRegistry, THOUGHT_EXECUTORS

    grammar = Grammar()
    grammar.configure(_family())
    registry = GrammaticalThoughtRegistry.install(_cs(), grammar)

    assert registry.executable_operation_ids == ("part",)
    assert registry.operation_spec("part").semantic_id == "part"
    assert "part" in THOUGHT_EXECUTORS
    assert THOUGHT_EXECUTORS["isPart"].semantic_id == "isPart"
    with pytest.raises(ValueError, match="not registered|structural"):
        registry.operation_spec("equal")


def test_tiny_concept_inventory_keeps_thought_families_structural_not_partial():
    """Inventory VP setup stays all-or-nothing beside the row-free relation predicates."""
    from Queries import GrammaticalThoughtRegistry

    space = _cs()
    # IDs start at one, so quantize and what do not fit a two-row inventory.
    # Part and the equality formula are grammar predicates, not inventory rows.
    # The underlying fixture basis stays intact; this owns only the allocator's
    # physical-capacity boundary used by setup preflight. The concept store
    # is built over the constructed inventory before the boundary shrinks.
    space._concept_allocator.layer(0)
    space.nVectors = 2
    grammar = Grammar()
    grammar.configure({"compose": {"rule": [
        "part_argout1 = part.forward(part_argin1, part_argin2)",
        "equal_argout1 = equal.forward(equal_argin1, equal_argin2)",

    ]}, "thought": {"rule": [
        "part_argout1 = part.thought(part_argin1, part_argin2)",
        "equal_argout1 = equal.thought(equal_argin1, equal_argin2)",
        "exist_argout1 = exist.thought(exist_argin1)",
        "ask_argout1 = ask.thought(ask_argin1)",
    ]}})

    registry = GrammaticalThoughtRegistry.install(space, grammar)

    assert tuple(item.semantic_id for item in registry.operations) == (
        "part", "equal", "exist", "ask")
    assert registry.executable_operation_ids == ("part", "equal")
    assert registry.unavailable_operation_ids == ("exist", "ask")
    assert not any(name.startswith("grammatical-vp:")
                   for name in getattr(space, "_frozen_named", {}))
    point = torch.zeros(space.outputShape[-1])
    question = registry.form("part", point, point)
    assert space._concept_row_of(question.role_refs[1][1]) is None
    equality = registry.form("equal", point, point)
    assert space._concept_row_of(equality.role_refs[1][1]) is None
    for name in ("exist", "ask"):
        with pytest.raises(RuntimeError, match="concept inventory exhausted"):
            registry.form(name, point, point)


def test_canonical_form_derives_closed_and_open_roles_without_alias_methods():
    """`part` owns both closed and open-role forms through its grammar roles."""
    from Queries import GrammaticalThoughtRegistry

    space = _cs()
    grammar = Grammar()
    grammar.configure({'thought': {'rule': ['isPart_argout1 = isPart.thought(isPart_argin1, isPart_argin2)']}})
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    base = space.new_concept()
    force_order(space, base, 0)
    part = ("sym", class_over(space, [("sym", base)]))
    whole = ("sym", space.new_concept())
    for reference in (part, whole):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])

    closed = registry.form("isPart", part, whole)
    open_part = registry.form("isPart", whole, open_roles=("argin1",))
    assert not __import__("ThoughtReferences").open_slots(closed)
    assert closed.role_mask.tolist() == [True, True, True]
    assert closed.role_refs[0] == part and closed.role_refs[2] == whole
    assert open_part.role_mask.tolist() == [False, True, True]
    assert open_part.role_refs[0] is None and open_part.role_refs[2] == whole
    with pytest.raises(ValueError, match="not registered|canonical|alias"):
        registry.form("parts", whole)




def test_open_part_form_executes_a_taxonomy_set_without_an_alias():
    """A grammar-open role selects the old neighbor result through ``part``."""
    from Queries import (
        GrammaticalThoughtRegistry, ThoughtConceptualCapability,
        ThoughtGrammarContext, ThoughtTaxonomyCapability,
    )
    from QueryWork import QueryWorkBudget

    space = _cs()
    grammar = Grammar()
    grammar.configure({'thought': {'rule': ['isPart_argout1 = isPart.thought(isPart_argin1, isPart_argin2)']}})
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    part, whole = ("sym", space.new_concept()), ("sym", space.new_concept())
    for reference in (part, whole):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])
    space.add_whole(part[1], whole)
    # argin1 is the unknown part; argin2 carries the known whole.
    request = registry.form("isPart", whole, open_roles=("argin1",))
    context = ThoughtGrammarContext(
        word_stream=(), conceptual_space=ThoughtConceptualCapability(
            space, lambda left, right: float(torch.allclose(left, right))),
        primed_symbols=(), ltm=object(), taxonomy=ThoughtTaxonomyCapability(space),
        work=QueryWorkBudget(16), continuation=None, boundary=lambda _row: None)

    result = registry.execute(request, context)
    assert result.result_kind == "set"
    assert result.evidence_kind == "taxonomy"
    assert any(item["reference"] == part for item in result.value)




def test_catalog_forms_unparsed_executable_candidates_without_a_reader_call():
    """The boundary menu comes from grammar, not the last parse face."""
    from Queries import GrammaticalThoughtRegistry

    space = _cs()
    grammar = Grammar()
    grammar.configure({"compose": {"rule": [
        "part_argout1 = part.forward(part_argin1, part_argin2)",
        "equal_argout1 = equal.forward(equal_argin1, equal_argin2)",
    ]}, "thought": {"rule": [
        "part_argout1 = part.thought(part_argin1, part_argin2)",
        "equal_argout1 = equal.thought(equal_argin1, equal_argin2)",
    ]}})
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    part, whole = ("sym", space.new_concept()), ("sym", space.new_concept())
    for reference in (part, whole):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])
    parsed = registry.form("part", part, whole)

    candidates = registry.controller_candidates(parsed, parsed, parsed)
    assert tuple(candidate.semantic_id for candidate in candidates[:2]) == (
        "part", "equal")
    assert {candidate.open_roles for candidate in candidates
            if candidate.semantic_id == "part"} == {()}
    equal = next(candidate for candidate in candidates
                 if candidate.semantic_id == "equal")
    assert equal.request.role_refs[1] == registry._reference(
        ("conceptual-identity", "equal"))
    assert equal.request.role_refs[0] == part
    assert equal.request.role_refs[2] == whole
    assert __import__("ThoughtReferences").evidence_pair(equal.request) == (0., 0.)


def test_thought_execution_receives_the_common_context_and_only_capability_views():
    """A boundary executor has no generic model/reasoner escape hatch."""
    from Queries import (
        GrammaticalThoughtRegistry, ThoughtGrammarContext, ThoughtResult,
    )
    from QueryWork import QueryWorkBudget

    class TaxonomyRead:
        def __init__(self):
            self.calls = []

        def evidence(self, left, right, **limits):
            self.calls.append((left, right, limits))
            return {"support_true": 1.0, "support_false": 0.0,
                    "candidates": ()}

    space = _cs()
    grammar = Grammar()
    grammar.configure({"thought": {"rule": ["isPart_argout1 = isPart.thought(isPart_argin1, isPart_argin2)"]}})
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    base = space.new_concept()
    force_order(space, base, 0)
    part = ("sym", class_over(space, [("sym", base)]))
    whole = ("sym", space.new_concept())
    for reference in (part, whole):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])
    request = registry.form("isPart", part, whole)
    taxonomy = TaxonomyRead()
    boundary_rows = []
    from Queries import ThoughtConceptualCapability
    from reasoning import TruthGroundedReasoner
    context = ThoughtGrammarContext(
        word_stream=("the", "part"), conceptual_space=ThoughtConceptualCapability(space, TruthGroundedReasoner.equal),
        primed_symbols=("recent",), ltm=SimpleNamespace(relation_evidence=lambda *args, **kwargs: {"support_true": 0., "support_false": 0.}), taxonomy=taxonomy,
        work=QueryWorkBudget(8), continuation=None,
        boundary=lambda row: boundary_rows.append(row), row=0,
    )

    result = registry.execute(request, context)
    assert isinstance(result, ThoughtResult)
    assert result.semantic_id == "isPart" and result.support_true == 1.0
    assert taxonomy.calls[0][0:2] == (part, whole)
    assert boundary_rows == [0]
    assert context.word_stream == ("the", "part")
    assert context.conceptual_space.matches(space)
    assert context.primed_symbols == ("recent",)
    assert not hasattr(context, "reasoner")


def test_thought_boundary_detaches_executor_operands_and_recorded_request():
    """The common thought signature crosses a real hard data boundary."""
    from Queries import (
        GrammaticalThoughtRegistry, ThoughtConceptualCapability,
        ThoughtExecutorDescriptor,
        ThoughtGrammarContext, ThoughtSignature,
    )
    from QueryWork import QueryWorkBudget

    captured = []

    def execute(_context, arguments):
        captured.append(arguments["argin1"])
        return {"support_true": 1.0, "support_false": 0.0}

    descriptor = ThoughtExecutorDescriptor(
        "probe", "probe-domain", ("concept",), Mind.SERIAL,
        (Mind.KNOWING,), (Mind.SERIAL,), "probe", execute)
    operation = SimpleNamespace(semantic_id="probe", operand_roles=("argin1",))
    signature = ThoughtSignature(operation, descriptor, ("argin1",))
    value = torch.ones(_D, requires_grad=True)
    stream = torch.ones(1, 8, requires_grad=True)
    primed = torch.ones(1, requires_grad=True)
    context = ThoughtGrammarContext(
        word_stream=stream, conceptual_space=object(), primed_symbols=primed, ltm=object(),
        taxonomy=object(), work=QueryWorkBudget(8), continuation=None,
        boundary=lambda _row: None)

    assert not context.word_stream.requires_grad
    assert not context.primed_symbols.requires_grad
    assert context.word_stream.data_ptr() != stream.data_ptr()
    assert context.primed_symbols.data_ptr() != primed.data_ptr()
    signature.invoke(context, value)
    assert captured and not captured[0].requires_grad
    assert captured[0] is not value

    space = _cs()
    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": [
            "equal_argout1 = equal.forward(equal_argin1, equal_argin2)"]},
        "thought": {"rule": [
            "equal_argout1 = equal.thought(equal_argin1, equal_argin2)"]},
    })
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    request = registry.form("equal", value, value)
    result = registry.execute(request, ThoughtGrammarContext(
        word_stream=value, conceptual_space=ThoughtConceptualCapability(
            space, lambda left, right: float(torch.allclose(left, right))),
        primed_symbols=(), ltm=object(), taxonomy=object(),
        work=QueryWorkBudget(8), continuation=None, boundary=lambda _row: None))
    assert not result.request.roles.requires_grad
    assert result.request.roles.data_ptr() != request.roles.data_ptr()


@pytest.mark.parametrize(
    ("filename", "required"),
    [
        ("complete.grammar", {"part", "define"}),
        ("default.grammar", {"part", "equal"}),
        ("ladder.grammar", {"part", "equal"}),
    ],
)
def test_production_grammars_load_from_structural_thought_faces(filename, required):
    grammar = Grammar()
    grammar.load_from_grammar_file(filename)
    assert required.issubset({item.semantic_id for item in grammar.thought_operations})
    if filename in {"complete.grammar", "ladder.grammar"}:
        part = next(item for item in grammar.thought_operations
                    if item.semantic_id == "part")
        whole = next(form for form in part.forms
                     if form.structural_id == "whole")
        assert whole.permutation == ("argin2", "argin1")


def test_thought_only_operators_have_no_structural_noop_faces():
    from Language import GRAMMAR_LAYER_CLASSES
    assert {"quantize", "arma", "lookup", "exist", "true"}.isdisjoint(GRAMMAR_LAYER_CLASSES)
    for name in ("quantize", "arma"):
        with pytest.raises(ValueError, match="retired"):
            Grammar().configure({"compose": {"rule": f"{name}_argout1 = {name}.forward({name}_argin1)"}})


def test_structural_dispatch_receives_only_the_common_owned_context():
    """Every structural face has the same capability-limited call shape."""
    import torch
    from Language import invoke_structural_face
    from Queries import StructuralGrammarContext

    class Capture:
        arity = 2

        def __init__(self):
            self.calls = []

        def compose_from_grammar_context(self, operands, *, context):
            self.calls.append(("compose", tuple(operands), context))
            return operands[0] + operands[1]

        def generate_from_grammar_context(self, result, *, context):
            self.calls.append(("generate", result, context))
            return result, result

    space = _cs()
    context = StructuralGrammarContext(
        word_stream=("older", "newer"), conceptual_space=ConceptualSpaceCapability(4),
        primed_symbols=("recent",), phase="compose")
    layer = Capture()
    left, right = torch.ones(4), torch.full((4,), 2.0)

    torch.testing.assert_close(
        invoke_structural_face(layer, (left, right), context=context),
        torch.full((4,), 3.0))
    assert len(layer.calls) == 1
    phase, operands, received = layer.calls[0]
    assert phase == "compose" and operands[0] is left and operands[1] is right
    assert received is context
    assert not hasattr(context, "ltm") and not hasattr(context, "taxonomy")
    with pytest.raises(ValueError, match="phase|generate"):
        invoke_structural_face(layer, (left,), context=context, phase="generate")


def test_structural_dispatch_adapts_legacy_forward_reverse_behind_the_contract():
    """A legacy unary fold cannot bypass the public context signature."""
    import torch
    from Language import invoke_structural_face
    from Queries import StructuralGrammarContext

    class LegacyFold:
        arity = 1

        def __init__(self):
            self.calls = []

        def forward(self, value):
            self.calls.append("forward")
            return value + 1.0

        def reverse(self, value):
            self.calls.append("reverse")
            return value - 1.0

    space = _cs()
    value = torch.ones(4)
    layer = LegacyFold()
    compose = StructuralGrammarContext(
        word_stream=("word",), conceptual_space=ConceptualSpaceCapability(4),
        primed_symbols=(), phase="compose")
    generate = StructuralGrammarContext(
        word_stream=("emitted",), conceptual_space=ConceptualSpaceCapability(4),
        primed_symbols=None, phase="generate")

    torch.testing.assert_close(
        invoke_structural_face(layer, (value,), context=compose), value + 1.0)
    generated = invoke_structural_face(layer, (value,), context=generate)
    assert len(generated) == 1
    torch.testing.assert_close(generated[0], value - 1.0)
    assert layer.calls == ["forward", "reverse"]


def test_complete_grammar_exposes_its_declared_canonical_thought_operations():
    from Queries import GrammaticalThoughtRegistry

    grammar = Grammar()
    grammar.load_from_grammar_file("complete.grammar")
    registry = GrammaticalThoughtRegistry.install(_cs(), grammar)
    # whole and inferBackward declare reversed arguments in the part and infer families.
    assert set(registry.executable_operation_ids) == {
        "ask", "query", "part", "not", "non", "bind", "exist",
        "define", "infer", "intuit", "implies", "act", "measure",
    }
    assert {"true", "arma", "quantize", "lookup"}.isdisjoint(registry.executable_operation_ids)


def test_owner_built_structural_context_freezes_only_owned_stream():
    """Compose snapshots its input; generate never inherits a target teacher."""
    from types import SimpleNamespace
    import torch
    from Language import SymbolSubSpace

    input_stream = torch.arange(8.0, requires_grad=True).reshape(1, 2, 4)
    output_prefix = torch.full((1, 1, 4), 7.0)
    owner = SimpleNamespace(
        conceptualSpace=SimpleNamespace(
            subspace=SimpleNamespace(muxedSize=4)),
        _generated_word_stream=output_prefix,
    )

    compose = SymbolSubSpace._structural_grammar_context(
        owner, phase="compose", input_stream=input_stream)
    assert compose.phase == "compose"
    assert compose.word_stream is not input_stream
    assert compose.word_stream.requires_grad
    torch.testing.assert_close(compose.word_stream, input_stream.detach())
    assert compose.primed_symbols is None
    assert compose.conceptual_space.width == 4
    assert not hasattr(compose.conceptual_space, "symbolSpace")
    assert not hasattr(compose, "taxonomy") and not hasattr(compose, "ltm")

    with torch.no_grad():
        input_stream.add_(100.0)
    torch.testing.assert_close(
        compose.word_stream, torch.arange(8.0).reshape(1, 2, 4))

    # The passed target is deliberately ignored for the structural generate
    # context; only output-owner state may be exposed to a generate face.
    target_teacher = torch.full((1, 9, 4), -3.0)
    generate = SymbolSubSpace._structural_grammar_context(
        owner, phase="generate", input_stream=target_teacher)
    assert generate.phase == "generate"
    assert generate.word_stream is not output_prefix
    torch.testing.assert_close(generate.word_stream, output_prefix)
    assert generate.word_stream.shape[1] == 1


def test_live_router_adapters_receive_the_owner_built_structural_context():
    """The real unary/binary router invokes structural faces through one API."""
    import torch
    import torch.nn as nn
    from Language import (
        LanguageLayer, _BinaryGrammarOpAdapter, _UnaryGrammarOpAdapter,
    )
    from Queries import StructuralGrammarContext

    class Unary(nn.Module):
        arity = 1
        nInput = 0

        def __init__(self):
            super().__init__()
            self.contexts = []

        def compose(self, value):
            return 1.0 - value

        def compose_from_grammar_context(self, operands, *, context):
            self.contexts.append(context)
            return self.compose(*operands)

    class Binary(nn.Module):
        arity = 2

        def __init__(self):
            super().__init__()
            self.contexts = []

        def compose(self, left, right):
            return (left + right) / 2

        def compose_from_grammar_context(self, operands, *, context):
            self.contexts.append(context)
            return self.compose(*operands)

    space = _cs()
    context = StructuralGrammarContext(
        word_stream=("older", "newer"), conceptual_space=ConceptualSpaceCapability(4),
        primed_symbols=("recent",), phase="compose")
    unary, binary = Unary(), Binary()
    router = LanguageLayer(
        n_input=4, n_output=4, hidden_dim=8, feature_dim=4,
        max_depth=2, temperature=1.0)
    router.attach_unary_ops(
        ops=[_UnaryGrammarOpAdapter(unary)], rule_ids=[0], space_role="CS")
    router.attach_layer_ops(
        ops=[_BinaryGrammarOpAdapter(binary)], rule_ids=[1], space_role="CS")
    router.compose(torch.rand(1, 2, 4), word_space=None,
                   grammar_context=context)

    assert unary.contexts and all(value is context for value in unary.contexts)
    assert binary.contexts and all(value is context for value in binary.contexts)


def test_syntactic_executor_uses_the_same_structural_context_dispatcher():
    """The non-router executor cannot bypass the common face signature."""
    import torch
    import torch.nn as nn
    from Language import Grammar, SyntacticLayer, TheGrammar
    from Queries import StructuralGrammarContext

    class WordSpace:
        def register_host_layer(self, *_args):
            pass

    class Capture(nn.Module):
        arity = 1

        def __init__(self):
            super().__init__()
            self.contexts = []

        def compose(self, value):
            return value + 2.0

        def compose_from_grammar_context(self, operands, *, context):
            self.contexts.append(context)
            return self.compose(*operands)

    saved = (list(TheGrammar.rules), list(TheGrammar.rules_upward),
             list(TheGrammar.rules_downward), list(TheGrammar.reverse_rules),
             TheGrammar._configured)
    try:
        TheGrammar.rules = []
        TheGrammar.rules_upward = []
        TheGrammar.rules_downward = []
        TheGrammar.reverse_rules = []
        TheGrammar._configured = False
        TheGrammar.configure({"compose": {"symbols": {"rule": ["S = not(S)"]}}})
        capture = Capture()
        layer = SyntacticLayer("SS", WordSpace(), {"not": capture})
        context = StructuralGrammarContext(
            word_stream=("word",), conceptual_space=ConceptualSpaceCapability(4),
            primed_symbols=(), phase="compose")
        value = torch.ones(1, 4)
        torch.testing.assert_close(
            layer.execute(0, value, context=context), torch.full((1, 4), 3.0))
        assert capture.contexts == [context]
    finally:
        (TheGrammar.rules, TheGrammar.rules_upward, TheGrammar.rules_downward,
         TheGrammar.reverse_rules, TheGrammar._configured) = saved


def test_recorded_compose_step_keeps_the_same_structural_context_contract():
    """A forced/replayed compose rule cannot bypass the router face API."""
    from types import SimpleNamespace
    import torch
    import torch.nn as nn
    from Language import LanguageSpace, _BinaryGrammarOpAdapter
    from Queries import StructuralGrammarContext

    class Capture(nn.Module):
        arity = 2

        def __init__(self):
            super().__init__()
            self.contexts = []

        def compose(self, left, right):
            return (left + right) / 2

        def compose_from_grammar_context(self, operands, *, context):
            self.contexts.append(context)
            return self.compose(*operands)

    capture = Capture()
    owner = SimpleNamespace(
        _last_structural_compose_context=StructuralGrammarContext(
            word_stream=("older", "newer"), conceptual_space=ConceptualSpaceCapability(4),
            primed_symbols=(), phase="compose"))
    binary = SimpleNamespace(ops=[_BinaryGrammarOpAdapter(capture)])
    language = LanguageSpace.__new__(LanguageSpace)
    nn.Module.__init__(language)
    model = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(when_start=None)))
    object.__setattr__(language, "_symbol_space", SimpleNamespace(subspace=owner,
        conceptualSpace=SimpleNamespace(_model=model)))
    object.__setattr__(
        language, "_language_layer_ref", SimpleNamespace(operation_layer=binary))

    parent = language.forward_binary_step(
        torch.full((1, 4), .2), torch.full((1, 4), .4),
        torch.zeros(1, dtype=torch.long), torch.ones(1, dtype=torch.bool))
    torch.testing.assert_close(parent, torch.full((1, 4), .3))
    assert capture.contexts and all(c is owner._last_structural_compose_context for c in capture.contexts)


def test_live_tree_choice_keeps_the_same_structural_context_contract():
    """The normal in-STM chooser is a structural caller too."""
    from types import SimpleNamespace
    import torch
    import torch.nn as nn
    from Language import (
        OperationSelectionLayer, LanguageSpace, _BinaryGrammarOpAdapter,
    )
    from Queries import StructuralGrammarContext

    class Capture(nn.Module):
        arity = 2

        def __init__(self):
            super().__init__()
            self.contexts = []

        def compose(self, left, right):
            return (left + right) / 2

        def compose_from_grammar_context(self, operands, *, context):
            self.contexts.append(context)
            return self.compose(*operands)

    capture = Capture()
    context = StructuralGrammarContext(
        word_stream=("older", "newer"), conceptual_space=ConceptualSpaceCapability(4),
        primed_symbols=(), phase="compose")
    owner = SimpleNamespace(_last_structural_compose_context=context)
    reducer = OperationSelectionLayer(
        d_model=4, ops=[_BinaryGrammarOpAdapter(capture)],)
    language = LanguageSpace.__new__(LanguageSpace)
    nn.Module.__init__(language)
    model = SimpleNamespace(symbolSpace=SimpleNamespace(ltm_store=SimpleNamespace(when_start=None)))
    object.__setattr__(language, "_symbol_space", SimpleNamespace(subspace=owner,
        conceptualSpace=SimpleNamespace(_model=model)))
    object.__setattr__(
        language, "_language_layer_ref", SimpleNamespace(operation_layer=reducer))
    language._compose_binary_rules = (SimpleNamespace(head_role=1, method_name='verb'),)
    language._compose_unary_rules = ()
    from ChunkJournal import ChunkJournal
    language.chunk_journal = ChunkJournal(language._compose_binary_rules, language._compose_unary_rules)
    buffer = torch.rand(1, 2, 4)
    from Memory import STMChunks as chunks
    state = chunks.empty(1,8,4)
    for value in buffer.unbind(1):
        state,_ = chunks.deposit(state,value,torch.tensor([True]))
    choice = language.choose_operation(
        state, torch.ones(1, dtype=torch.bool), slots=1)
    assert choice.candidate.shape == (1, 4)
    assert capture.contexts == [context]


def test_canonical_thought_executors_use_only_their_named_capability_views():
    from Meaning import ConceptualMeaning
    from Queries import THOUGHT_EXECUTORS, ThoughtGrammarContext
    from QueryWork import QueryWorkBudget
    class ConceptualRead:
        def payload(self, reference, **limits): return torch.ones(4)
        def equal(self, left, right): return float(torch.equal(left, right))
        def extent(self, value): return dict(value=value, support_true=1., support_false=0.)
        def negate(self, value): return value
        def intuition(self, *, row, work):
            value = ConceptualMeaning.from_description(torch.ones(4))
            assert row == 0
            assert isinstance(work, QueryWorkBudget)
            return None
    class LTMRead:
        def implication_rules(self, **limits): return ('selected-rule',)
        def bind_reference(self, meaning, role, **limits):
            return dict(value=meaning, meaning=meaning, binding_role=role,
                        support_true=0., support_false=0.)
        def query(self, meaning, **limits):
            return dict(value=None, frames=(), witnesses=(), support_true=0., support_false=0.)
        def best_match(self, meaning, **limits):
            return dict(value=None, frames=(), witnesses=(), support_true=0., support_false=0.)
        def truth_evidence(self, meaning, **limits):
            return dict(support_true=.7, support_false=.2, witnesses=('truth-row',))
        def relation_evidence(self, relation, left, right, **limits):
            return dict(support_true=.8, support_false=.1, witnesses=('relation-row',))
        def premise_evidence(self, reference, **limits):
            return dict(support_true=.6, support_false=.2, witnesses=('premise-row',))
    meaning = ConceptualMeaning.from_description(torch.ones(4))
    context = ThoughtGrammarContext(word_stream=(), conceptual_space=ConceptualRead(),
        primed_symbols=(), ltm=LTMRead(), taxonomy=object(), work=QueryWorkBudget(64),
        continuation=None, boundary=lambda row:None, row=0)
    value = torch.ones(4)
    arguments = {name: {'argin1': ('sym',1), 'argin2': ('sym',2)} for name in ('isPart','isEqual')}
    arguments.update({name: {'argin1':value, 'argin2':value} for name in ('part','equal','implies','define')})
    arguments.update({name: {'argin1':meaning} for name in ('isTrue','ask','query','not','non','act','measure')})
    arguments.update({name: {'argin1':value} for name in ('exist','gain')})
    from dataclasses import replace
    arguments['bind'] = {'argin1': replace(meaning, bindings={'_bind_role': 0})}
    from Memory import ShortTermMemory
    from ThoughtChunks import put
    from ThoughtReferences import bindings, with_slots
    stm = ShortTermMemory(concept_dim=4)
    from clock_fixtures import for_stm
    for_stm(stm)
    premise = with_slots(replace(meaning, role_refs=(('sym', 1), None, None)), (), pair=(.6, .2))
    rule = ConceptualMeaning(torch.ones(3, 4), torch.ones(3, dtype=torch.bool),
        role_refs=(('sym', 1), ('sym', 3), ('sym', 2)), bindings={
            '_rule_row': ('sym', 4), '_evidence_pair': (.8, .1)})
    premise = put(stm, premise, row=0)
    rule = put(stm, rule, row=0)
    context = replace(context, stm=stm)
    arguments['infer'] = {'argin1': ('chunk', bindings(premise)['_chunk_when']), 'argin2': ('chunk', bindings(rule)['_chunk_when'])}
    arguments['intuit'] = {'argin1': meaning}
    assert set(arguments) == set(THOUGHT_EXECUTORS)
    assert {'what','lookup','quantize','arma','expect','true'}.isdisjoint(THOUGHT_EXECUTORS)
    results = {name:THOUGHT_EXECUTORS[name].executor(context,args) for name,args in arguments.items()}
    for result in results.values():
        assert 0 <= result['support_true'] <= 1 and 0 <= result['support_false'] <= 1
    assert results['isPart']['witnesses'] == ('relation-row',)
    assert results['infer']['support_true'] == pytest.approx(.6)
    assert results['equal']['support_true'] == 1.
    assert results['intuit']['support_true'] == 0.
    assert results['intuit']['value'] is None
    assert results['intuit']['knowing_written']
    assert results['act']['emission'] is meaning
    assert not hasattr(context, 'reasoner')


def test_descriptor_scopes_hide_undeclared_capability_methods_at_execution():
    """A descriptor's declared reads, not the raw owner, define its surface."""
    from types import SimpleNamespace
    import torch
    from Queries import (
        ThoughtExecutorDescriptor, ThoughtGrammarContext, ThoughtSignature,
    )
    from QueryWork import QueryWorkBudget

    seen = {}

    def execute(context, _arguments):
        seen["frames"] = hasattr(context.ltm, "retrieve")
        seen["lookup"] = hasattr(context.ltm, "lookup")
        seen["equal"] = hasattr(context.conceptual_space, "equal")
        return {"value": None, "incomplete": ()}

    descriptor = ThoughtExecutorDescriptor(
        "probe", "ltm-frames", ("concept",), Mind.SERIAL,
        (Mind.LTM,), (Mind.SERIAL,), "probe", execute)
    operation = SimpleNamespace(
        semantic_id="probe", operand_roles=("argin1",), result_role="argout1")
    signature = ThoughtSignature(operation, descriptor, ("argin1",))

    class LTM:
        def retrieve(self, *_args, **_kwargs):
            return {}

        def lookup(self, *_args, **_kwargs):
            return {}

    class Conceptual:
        def equal(self, *_args):
            return 1.0

    context = ThoughtGrammarContext(
        word_stream=(), conceptual_space=Conceptual(), primed_symbols=(),
        ltm=LTM(), taxonomy=object(), work=QueryWorkBudget(2),
        continuation=None, boundary=lambda _row: None)
    signature.invoke(context, torch.ones(4))
    assert seen == {"frames": True, "lookup": False, "equal": False}


def test_description_thought_preparation_uses_only_its_declared_ltm_view():
    """A description operand has no reasoner fallback before an what call."""
    import torch
    from Meaning import ConceptualMeaning
    from Queries import GrammaticalThoughtRegistry, ThoughtGrammarContext
    from QueryWork import QueryWorkBudget

    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": ["ask_argout1 = ask.forward(ask_argin1)"]},
        "thought": {"rule": ["ask_argout1 = ask.thought(ask_argin1)"]},
    })
    space = _cs()
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    description = ConceptualMeaning(
        torch.ones(3, _D), torch.tensor([True, True, True]))
    occurrence = ("ltm", "fixture", 1)

    class LTMRead:
        def __init__(self):
            self.calls = []

        def resolve_description(self, reference, **limits):
            self.calls.append(("description", reference, limits))
            assert reference == occurrence
            return description, 1

        def query(self, value, **limits):
            self.calls.append(("ask", value, limits))
            assert value is not description
            assert not value.roles.requires_grad
            torch.testing.assert_close(value.roles, description.roles)
            return {"value": value, "frames": (value,), "support_true": 1.0,
                    "support_false": 0.0, "incomplete": ()}

        def lookup(self, *_args, **_kwargs):
            raise AssertionError("undeclared lookup capability escaped")

    ltm = LTMRead()
    context = ThoughtGrammarContext(
        word_stream=("finished",), conceptual_space=space, primed_symbols=(),
        ltm=ltm, taxonomy=object(), work=QueryWorkBudget(32),
        continuation=None, boundary=lambda _row: None)
    request = registry.form("ask", occurrence, context=context)
    result = registry.execute(request, context)

    assert result.support_true == 1.0
    assert [call[0] for call in ltm.calls] == ["description", "description", "ask"]


def test_grammar_declares_whole_as_one_part_family_with_a_role_permutation():
    """The converse is grammar metadata, not an executor alias table entry."""
    import torch
    from Queries import GrammaticalThoughtRegistry

    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": [
            "part_argout1 = part.forward(part_argin1, part_argin2)",
            {"_": "whole_argout1 = whole.forward(whole_argin1, whole_argin2)",
             "family": "part", "permutation": "argin2,argin1"},
        ]},
        "thought": {"rule": [
            "part_argout1 = part.thought(part_argin1, part_argin2)",
            {"_": "whole_argout1 = whole.thought(whole_argin1, whole_argin2)",
             "family": "part", "permutation": "argin2,argin1"},
        ]},
        "generate": {"rule": [
            "part_argin1, part_argin2 = part.reverse(part_argout1)",
            {"_": "whole_argin1, whole_argin2 = whole.reverse(whole_argout1)",
             "family": "part", "permutation": "argin2,argin1"},
        ]},
    })
    assert tuple(item.semantic_id for item in grammar.thought_operations) == ("part",)

    space = _cs()
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    whole, part = (("sym", space.new_concept()), ("sym", space.new_concept()))
    for reference in (whole, part):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])
    forward = registry.form("part", part, whole)
    converse = registry.form("whole", whole, part)
    assert registry.operation_spec("whole").semantic_id == "part"
    assert registry.executable_operation_ids == ("part",)
    assert registry.identities == (("conceptual-containment", "part"),)
    assert converse.role_refs == forward.role_refs
    torch.testing.assert_close(converse.roles, forward.roles)


def test_model_boundary_builds_the_common_thought_context_without_a_reasoner(monkeypatch):
    """The production caller supplies capabilities, never its model graph."""
    from types import SimpleNamespace
    import torch
    from Meaning import ConceptualMeaning
    from Models import BasicModel
    from Queries import ThoughtGrammarContext
    from QueryWork import QueryWorkBudget

    space = _cs()
    model = BasicModel()
    model.spaces = []
    object.__setattr__(model, "conceptualSpace", space)
    primed = torch.tensor([[1.0, 1.5]])
    monkeypatch.setattr(space, 'priming_weights', lambda **kwargs: primed)
    object.__setattr__(model, "symbolSpace", SimpleNamespace(
        discourse=None, what_memory=None))
    meaning = ConceptualMeaning(
        torch.ones(3, _D, requires_grad=True), torch.tensor([True, True, True]))
    with model._query_boundary_scope((0,)):
        context = model._thought_grammar_context(
            meaning, row=0, work=QueryWorkBudget(8), continuation=None)

    assert isinstance(context, ThoughtGrammarContext)
    assert context.conceptual_space.matches(space)
    assert context.conceptual_space.width == _D
    assert not context.word_stream.requires_grad
    assert context.primed_symbols is not primed
    torch.testing.assert_close(context.primed_symbols, primed[0])
    assert not hasattr(context, "reasoner")
    assert not hasattr(context.ltm, "reasoner")
    assert not hasattr(context.taxonomy, "reasoner")


def test_normal_boundary_execution_uses_the_thought_registry_and_common_context():
    """The production controller cannot retain the legacy QueryContext bridge."""
    from types import SimpleNamespace
    from Layers import WhatInteractionMemory
    from Models import BasicModel
    from Queries import GrammaticalThoughtRegistry

    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": ["part_argout1 = part.forward(part_argin1, part_argin2)"]},
        "thought": {"rule": ["isPart_argout1 = isPart.thought(isPart_argin1, isPart_argin2)"]},
    })
    space = _cs()
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    part, whole = (("sym", space.new_concept()), ("sym", space.new_concept()))
    for reference in (part, whole):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])
    space.add_whole(part[1], whole)
    model = BasicModel()
    model.spaces = []
    memory = WhatInteractionMemory(batch=1, capacity=32, detach_mode="episode")
    object.__setattr__(model, "conceptualSpace", space)
    object.__setattr__(model, "symbolSpace", SimpleNamespace(
        what_memory=memory, taxonomy=None, discourse=None,
        grammatical_thoughts=registry, ltm_store=None))
    object.__setattr__(model, "grammatical_thoughts", registry)
    from clock_fixtures import install
    install(model)
    model.what_thinking_detach = "episode"
    from Language import OperationSelectionLayer
    model.shared_grammar = OperationSelectionLayer(d_model=space.outputShape[-1])
    object.__setattr__(model, 'languageSpace', SimpleNamespace(
        language_layer=SimpleNamespace(operation_layer=model.shared_grammar)))
    with torch.no_grad():
        model.shared_grammar.chooser.mlp[-1].weight.zero_()
        model.shared_grammar.chooser.mlp[-1].bias.zero_()
    model.eval()

    request = registry.form("isPart", part, whole)
    with model._query_boundary_scope((0,)):
        result = model.run_selected_thought(
            request, row=0, work_budget=32, registry=registry)

    assert result.evidence["support_true"] == 1.0
    assert [record.kind for record in memory.thought_history() if record.kind != "cutoff"] == [
        "begin", "thought", "thought", "finish"]


def test_completed_structural_whole_and_what_program_forms_one_canonical_request():
    """Program recovery uses grammar forms, not `query` flags or alias tables."""
    import torch
    from Language import LanguageSpace
    from Queries import GrammaticalThoughtRegistry
    from Understanding import Reading

    grammar = Grammar()
    grammar.configure({
        "compose": {"rule": [
            "part_argout1 = part.forward(part_argin1, part_argin2)",
            {"_": "whole_argout1 = whole.forward(whole_argin1, whole_argin2)",
             "family": "part", "permutation": "argin2,argin1"},
            "ask_argout1 = ask.forward(ask_argin1)",
        ]},
        "thought": {"rule": [
            "part_argout1 = part.thought(part_argin1, part_argin2)",
            {"_": "whole_argout1 = whole.thought(whole_argin1, whole_argin2)",
             "family": "part", "permutation": "argin2,argin1"},
            "ask_argout1 = ask.thought(ask_argin1)",
        ]},
    })
    space = _cs()
    registry = GrammaticalThoughtRegistry.install(space, grammar)
    whole, part = (("sym", space.new_concept()), ("sym", space.new_concept()))
    for reference in (whole, part):
        if space._concept_source_order(reference[1]) < 0:
            force_order(space, reference[1], 0)
        space._csw_concept_row(space._concept_source_order(reference[1]), reference[1])
    whole_rule = next(rule for rule in grammar.rules_upward
                      if rule.method_name == "whole")
    what_rule = next(rule for rule in grammar.rules_upward
                     if rule.method_name == "ask")
    owner = LanguageSpace.__new__(LanguageSpace)
    object.__setattr__(owner, "_compose_binary_rules", (whole_rule,))
    object.__setattr__(owner, "_compose_unary_rules", (what_rule,))
    leaves = torch.stack((torch.full((_D,), -0.25), torch.full((_D,), 0.75)))
    program = Reading(
        rows=torch.tensor([3, 5]), word_rows=torch.tensor([7, 9]),
        activations=torch.tensor([-0.25, 0.75]), leaves=leaves,
        actions=torch.tensor([[0, -1, 0], [0, -1, 1], [1, 0, -1], [2, 0, -1]]),
        targets=torch.tensor([0, -1]), end_state=torch.zeros(3, _D),
        concept_ids=torch.tensor([whole[1], part[1]]))

    meaning = owner.program_meaning(program, registry)
    expected = registry.form("part", part, whole)
    assert meaning is not None and not hasattr(meaning, "mode")
    assert meaning.role_refs == expected.role_refs
    torch.testing.assert_close(meaning.roles[0], leaves[1])
    torch.testing.assert_close(meaning.roles[2], leaves[0])
