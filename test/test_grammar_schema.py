"""The grammar file format: one parent of three sibling lists, rules written
without a face suffix, formal arguments I1, I2, ... and O1, O2, ..., and
data/grammar.xsd enforced on every load (doc/Language.md, "Grammar files").
"""

import json
from pathlib import Path

import pytest
from lxml import etree

from Language import Grammar, compile_grammar, load_grammar

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = etree.XMLSchema(etree.parse(str(ROOT / 'data/grammar.xsd')))
GRAMMAR_FILES = sorted((ROOT / 'data').glob('*.grammar')) + sorted((ROOT / 'test/fixtures').rglob('*.grammar'))
LISTS = ('compose', 'thought', 'generate')


@pytest.mark.parametrize('path', GRAMMAR_FILES, ids=lambda path: path.name)
def test_every_grammar_file_validates_against_the_schema_and_loads(path):
    assert SCHEMA.validate(etree.parse(str(path))), SCHEMA.error_log
    grammar = Grammar()
    grammar.load_from_grammar_file(str(path))
    assert grammar.rules_upward


@pytest.mark.parametrize('path', GRAMMAR_FILES, ids=lambda path: path.name)
def test_every_grammar_file_lists_its_families_under_one_parent(path):
    root = etree.parse(str(path)).getroot()
    found = [element for element in root.iter(*LISTS)]
    assert found
    assert {element.getparent().tag for element in found} == {'Symbolic'}
    assert len(root.findall('Symbolic')) == 1


@pytest.mark.parametrize('path', GRAMMAR_FILES, ids=lambda path: path.name)
def test_no_grammar_file_writes_a_face_or_a_renamed_formal(path):
    for rule in etree.parse(str(path)).getroot().iter('rule', 'start'):
        text = rule.text or ''
        for face in ('.forward', '.reverse', '.thought', '.analyze', '_argin', '_argout'):
            assert face not in text, (path.name, text)
        for attribute in ('head', 'reference', 'permutation'):
            assert 'argin' not in rule.get(attribute, ''), (path.name, text)


def _grammar(tmp_path, symbolic, partspace=''):
    path = tmp_path / 'probe.grammar'
    path.write_text(f'<?xml version="1.0"?>\n<grammar name="probe">{partspace}{symbolic}</grammar>\n')
    return str(path)


@pytest.mark.parametrize('symbolic', [
    # a face suffix
    '<Symbolic><compose><rule>O1 = part.forward(I1, I2)</rule></compose></Symbolic>',
    '<Symbolic><generate><rule>I1, I2 = part.reverse(O1)</rule></generate></Symbolic>',
    # a reverse-shaped rule in compose, a forward-shaped one in generate
    '<Symbolic><compose><rule>I1, I2 = part(O1)</rule></compose></Symbolic>',
    '<Symbolic><generate><rule>O1 = part(I1, I2)</rule></generate></Symbolic>',
    # two results from a thought
    '<Symbolic><thought><rule>O1, O2 = part(I1, I2)</rule></thought></Symbolic>',
    # formals mixed with a category
    '<Symbolic><compose><rule>O1 = part(I1, NP)</rule></compose></Symbolic>',
    # a list nested in another list, or outside the one parent
    '<Symbolic><thought><generate><rule>I1 = not(O1)</rule></generate></thought></Symbolic>',
    '<Symbolic><compose><thought><rule>O1 = not(I1)</rule></thought></compose></Symbolic>',
    '<compose><rule>O1 = not(I1)</rule></compose>',
    '<Symbolic><generate/><compose><rule>O1 = not(I1)</rule></compose></Symbolic>',
    # a retired attribute spelling
    '<Symbolic><compose><rule head="argin1">O1 = symbolize(I1)</rule></compose></Symbolic>',
])
def test_the_schema_refuses_a_malformed_grammar_file(tmp_path, symbolic):
    with pytest.raises(ValueError, match='grammar schema validation failed'):
        load_grammar(_grammar(tmp_path, symbolic))


def test_a_grammar_file_out_of_order_is_named_by_the_compiler():
    """What the schema checks, the compiler checks again with a named error,
    so a file still fails clearly where no schema validator is installed."""
    cases = {
        r'is nested in <thought>': {'Symbolic': {'thought': {'generate': {'rule': 'I1 = not(O1)'}}}},
        r'under <Symbolic>': {'compose': {'rule': 'O1 = not(I1)'}},
        r'not a child of <grammar>': {'Symbolic': {}, 'start': 'S'},
        r'operator name alone': {'Symbolic': {'compose': {'rule': 'O1 = part.forward(I1, I2)'}}},
        r'mixes formal arguments and categories': {'Symbolic': {'compose': {'rule': 'O1 = part(I1, NP)'}}},
        r'need an operator call': {'Symbolic': {'compose': {'rule': 'O1 = I1'}}},
        r'names the compiler gives': {'Symbolic': {'compose': {
            'rule': 'part_argout1 = part(part_argin1, part_argin2)'}}},
        r'one result category': {'PartSpace': {'Synthesize': {'rule': 'U, U = boundary(U, U)'}}, 'Symbolic': {}},
        r'reads one category': {'PartSpace': {'Analyze': {'rule': 'U = boundary(U, U)'}}, 'Symbolic': {}},
    }
    for message, cfg in cases.items():
        with pytest.raises(ValueError, match=message):
            compile_grammar(cfg)


@pytest.mark.parametrize('section,rule,message', [
    # numbered 1, 2, ... in order, on the side the list says
    ('compose', 'O1 = part(I1, I3)', 'inputs as I1, I2'),
    ('compose', 'O1 = part(I2, I1)', 'inputs as I1, I2'),
    ('compose', 'O2 = not(I1)', 'outputs as O1'),
    ('compose', 'I1, I2 = part(O1)', 'outputs as O1, O2'),
    ('generate', 'O1 = part(I1, I2)', 'outputs as O1, O2'),
    ('thought', 'I1 = not(O1)', 'outputs as O1'),
    # as many as the operator takes
    ('compose', 'O1 = part(I1)', 'part takes 2 inputs'),
    ('generate', 'I1 = part(O1)', 'part takes 2 inputs'),
    ('compose', 'O1 = not(I1, I2)', 'not takes 1 inputs'),
    ('compose', 'O1, O2 = part(I1, I2)', 'part gives 1 outputs'),
    ('compose', 'O1 = swap(I1, I2)', 'swap gives 2 outputs'),
    ('thought', 'O1, O2 = bind(I1, I2)', 'gives one output'),
])
def test_the_compiler_checks_what_the_schema_cannot(section, rule, message):
    with pytest.raises(ValueError, match=message):
        compile_grammar({'Symbolic': {section: {'rule': rule}}})


def test_formals_are_renamed_per_operator_and_the_list_names_the_face():
    compiled = compile_grammar({
        'PartSpace': {'Synthesize': {'rule': 'U = synthesize(U, U)'},
                      'Analyze': {'rule': ['U, U = synthesize(U)', 'U, U = boundary(U)']}},
        'Symbolic': {
            'start': [{'_': 'part.O1', 'name': 'relative_truth'}, 'S'],
            'compose': {'operator': 'look',
                        'rule': ['O1 = part(I1, I2)', 'F = union(F)', 'O1, O2 = swap(I1, I2)',
                                 {'_': 'O1 = whole(I1, I2)', 'family': 'part', 'permutation': 'I2,I1'},
                                 {'_': 'O1 = symbolize(I1)', 'head': 'I1'}]},
            'thought': {'operator': 'parts', 'rule': ['O1 = bind(I1)', 'O1 = is-a(I1, I2)']},
            'generate': {'rule': ['I1, I2 = part(O1)', 'I1, I2 = swap(O1, O2)']}}})
    symbolic = compiled['Symbolic']
    assert compiled['PartSpace'] == {
        'Synthesize': {'rule': ['U = synthesize.forward(U, U)']},
        'Analyze': {'rule': ['U, U = synthesize.analyze(U)', 'U, U = boundary.reverse(U)']}}
    assert symbolic['start'] == [{'_': 'part_argout1', 'name': 'relative_truth'}, 'S']
    assert symbolic['compose'] == {'operator': 'look', 'rule': [
        'part_argout1 = part.forward(part_argin1, part_argin2)',
        'F = union.forward(F)',
        'swap_argout1, swap_argout2 = swap.forward(swap_argin1, swap_argin2)',
        {'_': 'whole_argout1 = whole.forward(whole_argin1, whole_argin2)',
         'family': 'part', 'permutation': 'argin2,argin1'},
        {'_': 'symbolize_argout1 = symbolize.forward(symbolize_argin1)', 'head': 'argin1'}]}
    assert symbolic['thought'] == {'operator': 'parts', 'rule': [
        'bind_argout1 = bind.thought(bind_argin1)',
        'is-a_argout1 = is-a.thought(is-a_argin1, is-a_argin2)']}
    assert symbolic['generate'] == {'rule': [
        'part_argin1, part_argin2 = part.reverse(part_argout1)',
        'swap_argin1, swap_argin2 = swap.reverse(swap_argout1, swap_argout2)']}


def test_a_loop_operator_listed_in_thought_is_read_as_a_listing(tmp_path):
    grammar = Grammar()
    grammar.load_from_grammar_file(_grammar(tmp_path, (
        '<Symbolic><compose><operator>look</operator><rule>O1 = not(I1)</rule></compose>'
        '<thought><operator>parts</operator><rule>O1 = not(I1)</rule></thought></Symbolic>')))
    assert grammar.compose_operators == ('look',)
    assert grammar.thought_operators == ('parts',)
    with pytest.raises(ValueError, match='<thought> declares operators the loop does not have'):
        Grammar().load_from_grammar_file(_grammar(tmp_path, (
            '<Symbolic><thought><operator>boundary</operator></thought></Symbolic>')))


PINNED = json.loads((ROOT / 'test/fixtures/compiled_grammar_rules.json').read_text())
MODEL_GRAMMARS = sorted(path.name for path in (ROOT / 'data').glob('*.xml')
                        if etree.parse(str(path)).find('SymbolSpace/language/grammar/Symbolic') is not None)


def _model_grammar(name):
    """The grammar a model XML writes inside it, as the model reads it."""
    from util import XMLConfig
    return XMLConfig(path=str(ROOT / 'data' / name),
                     defaults_path=str(ROOT / 'data/model.xml')).get('SymbolSpace.language.grammar')


def test_every_grammar_written_in_a_model_is_pinned():
    assert MODEL_GRAMMARS and set(MODEL_GRAMMARS) <= set(PINNED)


@pytest.mark.parametrize('name', sorted(PINNED))
def test_each_data_grammar_compiles_to_its_pinned_rule_tables(name):
    """The rule names, operands, order and grammar attributes each data
    grammar compiles to, pinned from the tables it compiled to before rules
    were written without faces (2026-12-08). The percept cover lost only
    stop and uniform; parts moved from the compose to the thought list.
    The grammars have since dropped ``ask`` (87574bc9d5) and ``compound``
    (094e60edb8; complete.grammar writes ``modifier`` in its place), and the
    pins dropped those rows with them.

    A model XML (``*.xml``) is a grammar written inside the model, read by
    ``Grammar.configure``; its pin adds each rule's space_role, which its
    <percepts>, <concepts> and <symbols> lists give, and has no starts of
    its own (the model's <language><start> gives them). Its tables are
    those it compiled to before (2026-12-08) but for the spelling of the
    compose calls it wrote without a face: ``S -> not(S)`` is now
    ``S -> not.forward(S)``, as every grammar file compiles it."""
    pinned = PINNED[name]
    grammar = Grammar()
    if name.endswith('.xml'):
        grammar.configure(_model_grammar(name))
    else:
        grammar.load_from_grammar_file(name)
    fields = pinned['grammar_attributes']

    def attributes(rules):
        return [json.loads(json.dumps([getattr(rule, field) for field in fields])) for rule in rules]
    assert [grammar.rule_table[index] for index in range(len(grammar.rules))] == pinned['rules']
    assert attributes(grammar.rules) == pinned['rule_grammar_attributes']
    assert [rule.canonical for rule in grammar.thought_rules] == pinned['thought_rules']
    assert attributes(grammar.thought_rules) == pinned['thought_grammar_attributes']
    assert [op.semantic_id for op in grammar.thought_operations] == pinned['thought_operations']
    assert [rule.canonical for rule in grammar.ps_rules_upward] == pinned['synthesize']
    assert [rule.canonical for rule in grammar.ps_rules_downward] == pinned['analyze']
    assert list(grammar.compose_operators) == pinned['compose_operators']
    assert list(grammar.generate_operators) == pinned['generate_operators']
    assert [repr(rule) for rule in grammar.reverse_rules] == pinned['reverse_rules']
    assert grammar.surface_anchors == pinned['anchors']
    if name.endswith('.xml'):
        return
    assert [list(pattern) for pattern in grammar.start_patterns] == pinned['start_patterns']
    assert [list(pattern) for pattern in grammar.ps_start_patterns] == pinned['ps_start_patterns']
    assert sorted(grammar.ws_relative_starts) == pinned['relative_starts']
    assert sorted(grammar.ws_absolute_starts) == pinned['absolute_starts']


def test_stop_and_uniform_are_no_operations():
    for path in GRAMMAR_FILES:
        grammar = Grammar()
        grammar.load_from_grammar_file(str(path))
        names = {rule.method_name for rule in grammar.ps_rules + grammar.rules + grammar.thought_rules}
        assert not names & {'stop', 'uniform'}, path.name


@pytest.mark.parametrize("signature", ["S:REL", "S S:I3", "S1 S:REL", "S S:0"])
def test_sentence_signature_requires_categories_and_existing_operands(signature):
    with pytest.raises(ValueError, match="invalid sentence signature"):
        Grammar().configure({"Symbolic": {"compose": {"rule": [
            {"_": "O1 = part(I1, I2)", "sentence": signature}]}}})


def test_parts_and_wholes_are_graph_controls():
    grammar = Grammar()
    grammar.load_from_grammar_file('complete.grammar')
    assert 'parts' not in grammar.thought_operators
    assert {'parts', 'wholes'} <= set(grammar.compose_operators)


# A grammar written inside a model XML is a grammar as a file is: the same
# schema types (data/model.xsd includes data/grammar.xsd) and the same
# compiler (Grammar.configure -> compile_grammar).
def _model_with_grammar(tmp_path, grammar):
    path = tmp_path / 'probe.xml'
    path.write_text('<?xml version="1.0"?>\n<model><SymbolSpace><language>'
                    f'<grammar>{grammar}</grammar></language></SymbolSpace></model>\n')
    return str(path)


@pytest.mark.parametrize('grammar', [
    '<Symbolic><compose><rule>S = not.forward(S)</rule></compose></Symbolic>',
    '<Symbolic><generate><rule>S = sigma.reverse(S)</rule></generate></Symbolic>',
    '<Symbolic><thought><rule>O1 = bind.thought(I1)</rule></thought></Symbolic>',
    '<Symbolic><compose><rule head="argin1">O1 = symbolize(I1)</rule></compose></Symbolic>',
    # the lists outside the one parent, a rule written as an element
    '<compose><rule>S = not(S)</rule></compose>',
    '<Symbolic><compose><S>not(S)</S></compose></Symbolic>',
    '<Symbolic><compose><symbols><thought/></symbols></compose></Symbolic>',
])
def test_the_model_schema_refuses_a_grammar_in_the_retired_spelling(tmp_path, grammar):
    from util import XMLConfig
    with pytest.raises(ValueError, match='XML schema validation failed'):
        XMLConfig(path=_model_with_grammar(tmp_path, grammar))


def test_a_grammar_in_a_model_validates_and_compiles_as_a_file_does(tmp_path):
    from util import XMLConfig
    grammar = ('<Symbolic><compose><rule operands="field">F = not(F)</rule>'
               '<percepts><rule>P = sigma(P)</rule></percepts></compose>'
               '<generate><operator>act</operator><rule>I1 = interpret(O1)</rule>'
               '<concepts><rule>C = pi(C)</rule></concepts></generate></Symbolic>')
    loaded = Grammar()
    loaded.configure(XMLConfig(path=_model_with_grammar(tmp_path, grammar)).get('SymbolSpace.language.grammar'))
    assert [(rule.space_role, rule.canonical) for rule in loaded.rules] == [
        ('subsymbolic', 'P -> sigma.forward(P)'), ('SS', 'F -> not.forward(F)'),
        ('CS', 'C -> pi.reverse(C)'), ('SS', 'interpret_argin1 -> interpret.reverse(interpret_argout1)')]
    assert loaded.generate_operators == ('act',)
    # what the schema cannot check, the compiler refuses in a model as in a
    # file: the number of formals, and a compiler name read by the schema as
    # a category
    for rule, message in (('<compose><rule>O1 = part(I1)</rule></compose>', 'part takes 2 inputs'),
                          ('<generate><rule>interpret_argin1 = interpret(interpret_argout1)</rule></generate>',
                           'names the compiler gives')):
        with pytest.raises(ValueError, match=message):
            Grammar().configure(XMLConfig(path=_model_with_grammar(
                tmp_path, f'<Symbolic>{rule}</Symbolic>')).get('SymbolSpace.language.grammar'))


def test_each_model_grammar_is_the_grammar_the_model_reads():
    """The pinned tables are those Grammar._ensure_configured builds for the
    model, not a second reading of its XML."""
    import util
    config = util.TheXMLConfig
    saved = config._data, list(config._sources), list(config._requirements)
    try:
        for name in MODEL_GRAMMARS:
            util.init_config(str(ROOT / 'data' / name), defaults_path=str(ROOT / 'data/model.xml'))
            grammar = Grammar()
            grammar._ensure_configured()
            assert [grammar.rule_table[index] for index in range(len(grammar.rules))] == PINNED[name]['rules'], name
    finally:
        config._data, config._sources, config._requirements = saved


@pytest.mark.parametrize('cfg,message', [
    # a face written in a rule built as a string
    ({'Symbolic': {'compose': {'rule': 'S = not.forward(S)'}}}, 'operator name alone'),
    ({'Symbolic': {'generate': {'rule': 'S = sigma.reverse(S)'}}}, 'operator name alone'),
    ({'Symbolic': {'thought': {'rule': 'O1 = bind.thought(I1)'}}}, 'operator name alone'),
    ({'Symbolic': {'compose': {'symbols': {'rule': 'S = not.forward(S)'}}}}, 'operator name alone'),
    # the formal names the compiler gives
    ({'Symbolic': {'thought': {'rule': 'bind_argout1 = bind(bind_argin1)'}}}, 'names the compiler gives'),
    ({'Symbolic': {'compose': {'rule': {'_': 'O1 = symbolize(I1)', 'head': 'argin1'}}}},
     'head names input formals'),
    # the retired shapes: no <Symbolic>, a flat rule table, a rule as an element
    ({'compose': {'rule': 'S = not(S)'}}, 'under <Symbolic>'),
    ({'S': 'not(S)'}, 'under <Symbolic>'),
    ({'Symbolic': {'compose': {'S': 'not(S)'}}}, 'is not a child of <compose>'),
    ({'Symbolic': {'thought': {'symbols': {'rule': 'O1 = bind(I1)'}}}}, 'is not a child of <thought>'),
])
def test_a_grammar_built_as_a_string_is_compiled_as_a_file_is(cfg, message):
    with pytest.raises(ValueError, match=message):
        Grammar().configure(cfg)
