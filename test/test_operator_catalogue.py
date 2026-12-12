"""Decided operator semantics; fixed examples are not training seeds."""
import torch
import pytest


def test_intersection_is_idempotent_symmetric_and_silence_preserving():
    from Language import IntersectionLayer
    op = IntersectionLayer()
    noun = torch.tensor([[.7, -.6, .4, 0., -.5]], requires_grad=True)
    adjective = torch.tensor([[.5, -.8, 0., -.3, .4]], requires_grad=True)
    expected = torch.tensor([[.5, -.8, .4, -.3, -.5]])
    value = op.compose(noun, adjective)
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
    torch.testing.assert_close(op.compose(adjective, noun), value, rtol=0, atol=0)
    torch.testing.assert_close(op.compose(noun, noun), noun, rtol=0, atol=0)
    torch.testing.assert_close(op.compose(value, value), value, rtol=0, atol=0)
    torch.testing.assert_close(op.compose(value, adjective), value, rtol=0, atol=0)
    torch.testing.assert_close(op.compose(noun, torch.ones_like(noun)),
                               torch.where(noun == 0, 1., noun), rtol=0, atol=0)
    value.sum().backward()
    assert noun.grad.isfinite().all() and adjective.grad.isfinite().all()
    assert noun.grad.norm() > 0 and adjective.grad.norm() > 0


def test_non_excludes_without_affirming_or_claiming_an_inverse():
    from Language import NonLayer
    poles = torch.tensor([[.7, .2, 19.], [0., .8, 3.]])
    op = NonLayer(representation='poles')
    torch.testing.assert_close(op(poles), torch.tensor([[0., 0., 19.], [0., 0., 3.]]))
    assert not op.invertible
    with pytest.raises((RuntimeError, NotImplementedError)):
        op.reverse(poles)
    code = NonLayer()
    torch.testing.assert_close(code(torch.tensor([[.5, -.4]])), torch.tensor([[.5, -.4]]))


def test_sum_is_a_mean_and_witness_inverse_is_exact():
    from Language import SumLayer, LanguageSpace
    from types import SimpleNamespace, MethodType
    op = SumLayer()
    left, right = torch.tensor([[.2, .8]]), torch.tensor([[.6, .4]])
    parent = op.compose(left, right)
    torch.testing.assert_close(parent, (left+right)/2)
    owner = SimpleNamespace()
    for name in ('_reverse_of_binary_op', '_finish_binary_inverse', 'reverse_binary_step'):
        setattr(owner, name, MethodType(getattr(LanguageSpace, name), owner))
    a,b,bad = owner.reverse_binary_step(parent, torch.tensor([0]), torch.tensor([True]),
        right, ops=[op], inverses=[None], return_status=True)
    assert not bad.any()
    torch.testing.assert_close(a,left)
    torch.testing.assert_close(b,right)


def test_modifier_is_a_repeatable_gain_with_an_exact_witness_inverse():
    from Language import ModifierLayer
    from Layers import cube_chart, cube_unchart
    op = ModifierLayer(nInput=4, nOutput=4)
    with torch.no_grad():
        op._modifier_edit.weight.copy_(torch.eye(4)*.5)
        op._modifier_edit.bias.zero_()
    verb = torch.tensor([[.6, .35, .5, .7]], requires_grad=True)
    modifier = torch.ones(1,4)
    once = op.compose(verb,modifier)
    twice = op.compose(once,modifier)
    # Gains compose multiplicatively in the verb's existing chart.
    chart = cube_chart(verb)
    gain = cube_chart(once)/torch.where(chart==0, 1., chart)
    expected = cube_unchart(chart*gain.square())
    torch.testing.assert_close(twice, expected)
    assert ((twice-.5).abs()[verb!=.5] > (once-.5).abs()[verb!=.5]).all()
    recovered, witness = op.reverse(once, modifier_what=modifier)
    torch.testing.assert_close(recovered, verb)
    torch.testing.assert_close(witness, modifier)
    once.sum().backward()
    assert op._modifier_edit.weight.grad.norm() > 0


def test_declared_implementation_and_predicate_survive_rule_rename():
    from Language import Grammar
    from ClauseScope import ClauseScope
    grammar = Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': {'_': 'O1 = r(I1, I2)',
        'implementation': 'verb', 'clause': 'VP', 'head': 'I1',
        'predicate': 'activity'}}}})
    rules = grammar.rules_upward
    rule = rules[0]
    assert rule.method_name == 'verb'
    assert rule.surface_name == 'r'
    assert rule.predicate_identity == 'activity'
    assert grammar._thought_contract_from_rule(rule,'forward') == ('verb', ('argin1','argin2'), 'argout1')
    table = ClauseScope(rules, []).binary
    assert table[0, :4].tolist() == [0, 0, 1, 1]


def test_explicit_effects_and_operand_kinds_are_checked_at_load():
    from Language import Grammar
    grammar = Grammar()
    base = dict(_='O1 = x(I1, I2)', implementation='verb')
    with pytest.raises(ValueError, match='field'):
        grammar.configure({'Symbolic': {'compose': {'rule': base | {'operands': 'field,field'}}}})
    with pytest.raises(ValueError, match='writes'):
        grammar.configure({'Symbolic': {'compose': {'rule': base | {'writes': 'ltm'}}}})


def test_inverse_dispatch_uses_declared_computation_not_operator_name():
    from Language import SumLayer, LanguageSpace, NotLayer, NonLayer
    from types import SimpleNamespace, MethodType
    owner = SimpleNamespace()
    for method in ('_reverse_of_binary_op', '_finish_binary_inverse',
                   'reverse_binary_step', 'reverse_unary_step'):
        setattr(owner, method, MethodType(getattr(LanguageSpace, method), owner))
    left, right = torch.tensor([[.2, .8]]), torch.tensor([[.6, .4]])
    mean = SumLayer()
    mean.rule_name = 'renamed_mean'
    a, b, unavailable = owner.reverse_binary_step(
        mean.compose(left, right), torch.tensor([0]), torch.tensor([True]),
        right, ops=[mean], inverses=[None], return_status=True)
    assert not unavailable.any()
    torch.testing.assert_close(a, left)
    torch.testing.assert_close(b, right)
    negate = NotLayer()
    negate.rule_name = 'renamed_negation'
    value, unavailable = owner.reverse_unary_step(
        negate(left), torch.tensor([0]), torch.tensor([True]),
        ops=[negate], return_status=True)
    assert not unavailable.any()
    torch.testing.assert_close(value, left)
    _, unavailable = owner.reverse_unary_step(
        left, torch.tensor([0]), torch.tensor([True]),
        ops=[NonLayer()], return_status=True)
    assert unavailable.all()


def test_clause_scope_uses_declared_roles_after_names_are_removed():
    from Language import Grammar
    from ClauseScope import ClauseScope
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    binary = [r for r in grammar.rules_upward if r.arity == 2 and r.space_role == 'CS']
    unary = [r for r in grammar.rules_upward if r.arity == 1]
    expected = ClauseScope(binary, unary)
    renamed = ClauseScope([r._replace(method_name='x') for r in binary],
                          [r._replace(method_name='x') for r in unary])
    torch.testing.assert_close(renamed.binary, expected.binary)
    torch.testing.assert_close(renamed.unary, expected.unary)
    torch.testing.assert_close(renamed.binary_same_reference, expected.binary_same_reference)


@pytest.mark.parametrize('filename', ['complete.grammar', 'ladder.grammar',
                                      'tied_reconstruction_output_benchmark.grammar'])
def test_retired_operators_are_absent_from_shipped_grammars(filename):
    from Language import Grammar, GRAMMAR_LAYER_CLASSES
    from Queries import THOUGHT_EXECUTORS
    grammar = Grammar()
    grammar.load_from_grammar_file(filename)
    retired = {'what', 'true', 'lookup', 'quantize', 'arma', 'expect', 'chunk'}
    assert retired.isdisjoint(THOUGHT_EXECUTORS)
    assert retired.isdisjoint(GRAMMAR_LAYER_CLASSES)
    structural = {r.method_name for r in grammar.rules_upward + grammar.rules_downward}
    assert (retired | {'quantize', 'arma'}).isdisjoint(structural)
    assert all('exist' not in start for start in grammar.ws_absolute_starts)


@pytest.mark.parametrize('name', ['what', 'true', 'lookup', 'quantize', 'arma', 'expect', 'chunk'])
def test_retired_operator_declarations_fail_loudly(name):
    from Language import Grammar
    with pytest.raises(ValueError, match='retired'):
        Grammar().configure({'Symbolic': {'thought': {'rule': f'O1 = {name}(I1)'}}})


def test_equality_returns_conceptual_content_with_its_evidence():
    from test_query_vp_boundaries import _context, _signature
    from test_cs_symbol_table import _cs
    cs = _cs()
    idea = torch.arange(cs.nDim, dtype=torch.float32) / 10
    result = _signature('equal', 'argin1', 'argin2').invoke(_context(cs), idea, idea)
    assert result['result_kind'] == 'concept'
    torch.testing.assert_close(result['value'], idea)
    assert result['support_true'] == pytest.approx(1.)


def test_output_operand_preserves_live_slots_after_exclusion():
    from types import SimpleNamespace
    from Models import BasicModel
    owner=SimpleNamespace(conceptualSpace=SimpleNamespace(stm=SimpleNamespace(capacity=4)))
    idea=torch.tensor([[[0.,0.],[1.,0.],[0.,2.]], [[3.,0.],[0.,0.],[0.,4.]]])
    stacked=BasicModel._walk_operand(owner,idea)
    torch.testing.assert_close(stacked[:,:2], torch.tensor([[[0.,2.],[1.,0.]],[[0.,4.],[3.,0.]]]))
    assert torch.equal(stacked[:,2:],torch.zeros_like(stacked[:,2:]))
    infix=BasicModel._walk_operand(owner,idea,infix_rows=(True,True))
    torch.testing.assert_close(infix[:,:2], torch.tensor([[[1.,0.],[0.,2.]],[[3.,0.],[0.,4.]]]))


def test_relative_detection_reads_rule_declarations_after_renaming():
    from Language import Grammar
    grammar=Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    grammar.ws_relative_starts=frozenset()
    grammar.rules=[r._replace(method_name='opaque') for r in grammar.rules]
    grammar._relative_rule_ids_cache=None
    expected={i for i,r in enumerate(grammar.rules) if r.relation_kind in ('equal','part','whole','implies')}
    assert expected
    assert grammar._relative_rule_id_set()==expected


def test_retired_rules_have_no_active_face_in_complete_grammar():
    from Language import Grammar
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    retired = {'verb', 'change', 'modifier', 'preposition', 'isTrue', 'isPart', 'isWhole', 'isEqual'}
    assert retired.isdisjoint(rule.method_name for rule in grammar.rules)
    assert retired.isdisjoint(op.semantic_id for op in grammar.thought_operations)


def test_verb_head_does_not_erase_its_object_in_the_clause_journal(monkeypatch):
    from Language import Grammar
    import Language
    from ClauseJournal import finish_clause
    from Understanding import Reading
    from types import SimpleNamespace
    grammar = Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': [
        {'_': 'S = change(NP, VP)', 'clause': 'S'},
        {'_': 'VP = verb(V, NP)', 'clause': 'VP', 'head': 'I1'}]}}})
    monkeypatch.setattr(Language, 'TheGrammar', grammar)
    by_name={rule.method_name:rule for rule in grammar.rules_upward}
    verb = by_name['verb']
    assert verb.head_role == 1 and verb.clause_form == 'VP'
    owner=SimpleNamespace(_compose_binary_rules=(verb, by_name['change']), _compose_unary_rules=())
    leaves=torch.eye(4)[:3]
    vp=leaves[1] + .25*leaves[2]
    point=.5*(leaves[0]+vp)
    frames=torch.zeros(5,3,4)
    frames[3]=torch.stack((leaves[1],leaves[2],vp))
    frames[4]=torch.stack((leaves[0],vp,point))
    entry=Reading(rows=torch.arange(3),word_rows=torch.arange(3),
        activations=torch.ones(3),leaves=leaves,
        actions=torch.tensor([[0,-1,0],[0,-1,1],[0,-1,2],[1,0,-1],[1,1,-1]]),
        targets=torch.tensor([1,-1]),end_state=point[None],
        concept_ids=torch.tensor([101,102,103]), operation_values=frames)
    result=finish_clause(owner,entry)
    assert result.factored_refs == (101,102,103)
    torch.testing.assert_close(result.meaning.roles,leaves)
    torch.testing.assert_close(result.point,point)


def test_selected_exclusion_cannot_be_recovered_as_negation(monkeypatch):
    from test_selected_relation_meaning import _program_owner
    from dataclasses import replace
    _cs,_grammar,registry,owner,_leaves,program,_a,_b=_program_owner(monkeypatch)
    local=next(i for i,rule in enumerate(owner._compose_unary_rules) if rule.polarity_effect == 'exclude')
    entry=program()
    entry=replace(entry,actions=torch.cat((entry.actions,torch.tensor([[2,local,-1]]))))
    # Exclusion lives on the clause's evidence. This request adapter has no
    # evidence carrier and must leave it to closing, never invent opposite truth.
    assert owner.program_meaning(entry,registry) is None


def test_definition_question_uses_a_declared_formula_identity_without_an_inventory_row():
    from test_grammatical_query_vps import _world
    from ClauseRow import predicate_identity, predicate_point
    cs,registry,a,b,_context=_world()
    question=registry.form('define',a,b)
    descriptor=registry.descriptors['define']
    assert descriptor.predicate_name == 'operation:define'
    assert descriptor.relation_directions == ((0,2),(2,0))
    assert question.role_refs[1] == ('sym',predicate_identity(descriptor.predicate_name))
    assert cs._concept_row_of(question.role_refs[1][1]) is None
    torch.testing.assert_close(question.roles[1],predicate_point(descriptor.predicate_name,question.roles))
    assert registry.clause_reference('define') == registry.clause_reference('part')
    assert registry.signature_for(question).operation.semantic_id == 'define'
    assert not any('conceptual-definition:define' in name for name in cs._frozen_named)


def test_model_loop_sentence_productions_follow_complete_grammar():
    import re
    from pathlib import Path
    from xml.etree import ElementTree

    root = Path(__file__).resolve().parents[1]
    symbolic = ElementTree.parse(root / 'data/complete.grammar').find('Symbolic')
    expected = {}
    for rule in symbolic.findall('compose/rule'):
        name = rule.text.partition('=')[2].strip().partition('(')[0]
        if name == 'swap':
            continue  # A permutation has two outputs.
        args, result = rule.attrib['sentence'].split(':')
        inputs = args.split()
        if result in ('I1', 'I2'):
            inputs[int(result[1]) - 1] = 'X'
            result = 'X'
        expected[name] = (inputs, result)

    doc = (root / 'doc/ModelLoop.md').read_text().split('#### Sentence syntax', 1)[1]
    productions = doc.split('```text', 1)[1].split('```', 1)[0].strip().splitlines()
    starts = productions[0].split('→')[1].strip().split(' | ')
    assert starts == [node.text for node in symbolic.findall('start')]
    actual = {}
    for line in productions[1:]:
        if '→' in line:
            result, line = (part.strip() for part in line.split('→'))
        for name, args in re.findall(r'(\w+)\(([^)]+)\)', line):
            assert name not in actual
            actual[name] = (args.split(', '), result)
    assert actual == expected


def test_model_loop_inventory_matches_complete_grammar_and_chooser():
    import re
    from pathlib import Path
    from xml.etree import ElementTree
    from Language import LanguageSpace

    root = Path(__file__).resolve().parents[1]
    grammar = ElementTree.parse(root / 'data/complete.grammar')
    doc = (root / 'doc/OperatorCatalogue.md').read_text()
    table = {}
    for line in doc.splitlines():
        if line.startswith('| '):
            label, operators = line.strip('|').split('|')[:2]
            table[label.strip()] = set(re.findall(r'`([^`]+)`', operators))

    def rules(phase):
        return {rule.text.partition('=')[2].strip().partition('(')[0]
                for rule in grammar.findall(f'.//{phase}/rule')}

    shared = table['Compose and generate']
    assert rules('Synthesize') == rules('Analyze') == table['Percept synthesis and analysis']
    accepted_generate = set(("conjunction disjunction symbolize interpret part whole implies ask not non "
                             "lift lower add subtract multiply divide compound surface swap marker").split())
    accepted_compose = accepted_generate | set("overlap underlap complement connected internalIdentity externalIdentity referentialIdentity sign bind measure pending".split())
    assert rules('compose') == accepted_compose
    assert rules('generate') == accepted_generate == shared
    assert rules('compose') == shared | table['Additional compose rules']
    accepted_thought = set(("ask recall part whole not non bind exist define is-a has-a infer "
                            "inferBackward intuit implies act measure boundary internalIdentity externalIdentity "
                            "referentialIdentity").split())
    assert rules('thought') == accepted_thought == table['Thought at a completed boundary']
    controls = set(LanguageSpace.TREE_OPERATORS + LanguageSpace.LOOK_OPERATORS) | {LanguageSpace.ENQUEUE_OPERATOR}
    delimiters = {f'Delimiter{i}' for i in range(1, 17)}
    assert table['Loop controls'] == controls | {'Delimiter1', 'Delimiter16'}
    listed = [op.text for op in grammar.findall('.//compose/operator')]
    listed += [op.text for op in grammar.findall('.//thought/operator')]
    assert sorted(listed) == sorted(controls | delimiters)
    assert not grammar.findall('.//thought/operator')
    assert 'parts' in [op.text for op in grammar.findall('.//compose/operator')]
    assert [op.text for op in grammar.findall('.//generate/operator')] == ['act']


@pytest.mark.parametrize('name,arity', [('boundary', 2)])
def test_percept_cover_rule_has_directional_operands(name, arity):
    from Language import Grammar
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    synthesis, = [rule for rule in grammar.ps_rules_upward if rule.method_name == name]
    analysis, = [rule for rule in grammar.ps_rules_downward if rule.method_name == name]
    assert synthesis.arity == arity and synthesis.lhs == 'U'
    assert analysis.arity == 1 and analysis.lhs.split(',') == ['U'] * arity


def test_synthesis_analysis_recomposes_the_percept():
    from Language import SynthesizeLayer
    layer = SynthesizeLayer()
    first, second = torch.tensor([[.2, .4]]), torch.tensor([[.3, .1]])
    whole = layer(first, second)
    torch.testing.assert_close(whole, first + second)
    torch.testing.assert_close(layer(*layer.analyze(whole)), whole)


def test_sign_keeps_the_lexical_carrier():
    from Interpret import SignLayer
    word = torch.tensor([[.2, .8, .4]])
    assert SignLayer()(word) is word


def test_measure_cancels_shared_evidence_in_scope():
    from Language import MeasureLayer
    pairs = torch.tensor([[.8, .5], [.5, .8], [1., 1.]])
    torch.testing.assert_close(MeasureLayer(representation='poles')(pairs),
                               torch.tensor([[.5, 0.], [0., .5], [0., 0.]]))


def test_pending_preserves_the_operator_cue():
    from Language import PendingLayer
    cue = torch.rand(2, 8, requires_grad=True)
    result = PendingLayer().compose(cue)
    torch.testing.assert_close(result, cue)
    torch.testing.assert_close(torch.autograd.grad(result.sum(), cue)[0], torch.ones_like(cue))


LINKED_BEHAVIOR = {
    'boundary': 'test_boundary_thought_finds_contiguous_whole_and_rejects_intruder',
    'synthesize': 'test_synthesis_analysis_recomposes_the_percept',
    'symbolize interpret': 'test_the_same_two_take_a_word_to_its_object_and_an_object_to_its_word',
    'conjunction disjunction not non': 'test_35_operator_sets_use_the_common_two_lane_logic',
    'part whole': 'test_geometric_part_and_whole_restrict_the_first_operands_domain',
    'internalIdentity': 'test_internal_identity_compares_all_represented_parts_in_both_directions',
    'externalIdentity referentialIdentity': 'test_identity_equations_compare_external_isomorphic_and_referential_identity',
    'overlap underlap complement connected': 'test_book_relations_return_their_witness_fields',
    'implies': 'test_closing_part_and_implies_never_ask_thought_authorization',
    'ask': 'test_ask_preserves_the_complete_open_question_and_schedules_same_controller',
    'lift lower': 'test_72_lift_and_lower_have_opposite_orders_and_kernels',
    'add subtract multiply divide': 'test_71_arithmetic_is_in_the_chart_on_each_lane',
    'compound': 'test_compound_inverse_search_is_bounded_by_the_supplied_primed_symbols',
    'surface': 'test_surface_content_chart_and_witness_inverse',
    'swap': 'test_swap_exchanges_the_pair_record_of_the_binary_node_it_swaps',
    'marker': 'test_86_marker_preserves_form_and_has_an_exact_selected_inverse',
    'sign': 'test_sign_keeps_the_lexical_carrier',
    'bind': 'test_bind_menu_excludes_unknown_result_order_and_preserves_legal_referents',
    'measure': 'test_measure_cancels_shared_evidence_in_scope',
    'pending': 'test_pending_preserves_the_operator_cue',
    'recall': 'test_content_query_keeps_all_roles_and_conflicting_fact_sources',
    'exist': 'test_40_signed_existence_is_maximum_and_analogy_is_separate',
    'define': 'test_74_define_writes_two_parts_and_counts_their_witnesses',
    'infer inferBackward': 'test_backward_writes_unknown_question_then_forward_uses_filled_premise',
    'intuit': 'test_intuit_deposits_its_intuited_basic_block_then_closes',
    'look': 'test_each_look_records_its_request_and_the_where_and_code_of_its_word',
    'enqueue': 'test_i_a_look_alone_keeps_nothing_in_stm_and_an_enqueue_keeps_its_percepts',
    'dequeue': 'test_live_basic_model_loop_dequeue_compile_decay_and_bind_tail',
    'apply': 'test_apply_presents_the_oldest_entry_and_removes_it',
    'conceptualize visualize': 'test_conceptualize_then_visualize_uses_one_sigma_and_preserves_other_rows',
    'parts wholes cognize': 'test_field_directions_and_one_pump_delay',
    'extend intend': 'test_extend_illuminates_parts_and_wholes_without_sibling_bleed',
    'intersection union': 'test_graph_intersection_union_and_overlap_with_visualize',
    'nothing everything': 'test_nothing_and_everything_darken_and_illuminate_field',
    'is-a has-a': 'test_directed_definition_queues_one_bridge',
    'act': 'test_act_reads_live_symbols_without_popping_stm',
    'imagine': 'test_imagine_falls_through_every_order_and_fills_the_sensory_buffer',
    'noun verb': 'test_concept_temporal_arity_identifies_one_time_nouns_and_two_time_verbs',
    'remember': 'test_remember_writes_directly_to_ltm_with_recon_loss',
    'done': 'test_done_without_act_leaves_motor_output_empty',
    'Delimiter1–Delimiter16': 'test_positional_checkpoints_restore_the_flags_of_the_named_operators',
}


def linked_operator_cases():
    import ast
    import re
    from pathlib import Path
    from xml.etree import ElementTree

    root = Path(__file__).resolve().parents[1]
    grammar = ElementTree.parse(root / 'data/complete.grammar')
    expected = {r.text.partition('=')[2].strip().partition('(')[0] for r in grammar.iter('rule')}
    expected.update(op.text for op in grammar.iter('operator'))
    document = (root / 'doc/OperatorCatalogue.md').read_text()
    contract = document.split('| Accepted spelling |', 1)[1].split('\n\n', 1)[0]
    covered = []
    cases = []
    for row in contract.splitlines()[2:]:
        names, definition, link = row.strip('|').split('|')
        names = re.findall(r'`([^`]+)`', names)
        group = ' '.join(names)
        if names == ['Delimiter1–Delimiter16']:
            names = [f'Delimiter{i}' for i in range(1, 17)]
        covered.extend(names)
        assert definition.strip(), names
        match = re.fullmatch(r'\s*\[(test_\w+)\]\(\.\./(test/test_\w+\.py)\)\s*', link)
        assert match, names
        function, filename = match.groups()
        assert function == LINKED_BEHAVIOR[group], (group, function)
        cases.append(f"{filename}::{function}")
        assert function in {node.name for node in ast.parse((root / filename).read_text()).body
                            if isinstance(node, ast.FunctionDef)}, link
    assert sorted(covered) == sorted(expected)
    return cases


def test_model_loop_contracts_cover_every_active_name_and_link_a_test():
    linked_operator_cases()


def test_part_and_converse_keep_the_encompassing_chart_operand():
    from Language import PartLayer, WholeLayer
    part, whole = torch.eye(2).unbind()
    torch.testing.assert_close(PartLayer()(part, whole), whole)
    torch.testing.assert_close(WholeLayer()(whole, part), whole)


def test_has_a_reads_the_member_in_the_whole():
    from ThoughtFaces import has_a, part
    member = torch.tensor([.2, .1])
    whole = torch.tensor([.9, .7])
    forward = has_a(None, dict(argin1=whole, argin2=member))
    expected = part(None, dict(argin1=member, argin2=whole))
    converse = has_a(None, dict(argin1=member, argin2=whole))
    torch.testing.assert_close(forward['value'], expected['value'])
    assert forward['support_true'] == expected['support_true']
    assert forward['support_true'] != converse['support_true']


if __name__ == '__main__':
    # Run the documented cases through pytest's normal fixture and parameter machinery.
    raise SystemExit(pytest.main(['-q', '--tb=short', *linked_operator_cases()]))
