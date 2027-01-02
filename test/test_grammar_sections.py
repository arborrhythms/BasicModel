"""The grammar's canonical section vocabulary (single name per concept -- no
aliases / no namespace pollution):

  <PartSpace> { <Synthesize>, <Analyze> }             -- mereological parts<->whole
  <Symbolic>  { <compose>, <thought>, <generate> }    -- the one parent of the lists

Every .grammar file uses these names (data/grammar.xsd; test_grammar_schema.py
pins the file format), and so does a grammar written inside a model XML: it is
read by Grammar.configure, which compiles it as a grammar file is compiled.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'bin'))

import pytest

import Language as L


def _fresh(grammar_file):
    g = L.Grammar()
    g.configure(L.load_grammar(grammar_file))
    return g


def test_complete_grammar_canonical_sections():
    d = L.load_grammar('complete.grammar')
    assert 'Symbolic' in d and 'WholeSpace' not in d
    assert {'Synthesize', 'Analyze'} <= set(d['PartSpace'].keys())
    assert {'compose', 'generate'} <= set(d['Symbolic'].keys())
    assert 'Queries' not in d


def test_all_shipped_grammars_load_with_rules():
    for g in ['complete.grammar', 'default.grammar',
              'shamatha.grammar', 'xor.grammar']:
        G = _fresh(g)
        assert len(G.rules_upward) > 0, g
        assert len(G.rules_downward) > 0, g
        # the boundary structural cover; complete.grammar adds the additive
        # synthesize (the ex-"union" PartSpace sum).
        expected = 2 if g == 'complete.grammar' else 1
        assert len(G.ps_rules_upward) == expected, g
        assert len(G.ps_rules_downward) == expected, g


def test_thought_ops_derive_from_structural_families():
    G = _fresh('complete.grammar')
    ids = {operation.semantic_id for operation in G.thought_operations}
    assert {'part', 'define', 'equals', 'comprises', 'remember', 'measure', 'intuit', 'implies', 'not', 'non'} <= ids
    assert {'exist', 'conclude'}.isdisjoint(ids)
    part = next(operation for operation in G.thought_operations
                if operation.semantic_id == 'part')
    whole = next(form for form in part.forms if form.structural_id == 'whole')
    assert whole.permutation == ('argin2', 'argin1')


def test_symbolic_is_the_canonical_section_name():
    G = L.Grammar()
    G.configure({'Symbolic': {'compose': {'rule': ['S = not(S)']}}})
    assert any(getattr(r, 'method_name', None) == 'not'
               for r in G.rules_upward)


def test_old_wholespace_section_is_refused():
    # <WholeSpace> is no longer a grammar section (the aliases were removed).
    with pytest.raises(ValueError, match='under <Symbolic>'):
        L.Grammar().configure({'WholeSpace': {'compose': {'rule': ['S = not(S)']}}})


def test_lists_outside_symbolic_are_refused():
    # A grammar inside a model XML is written as a grammar file is: the
    # flat top-level <compose>/<generate> of before 2026-12-08 is refused.
    with pytest.raises(ValueError, match='under <Symbolic>'):
        L.Grammar().configure({'compose': {'rule': ['S = not(S)']}})


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

def test_binary_field_rules_opt_in_to_the_stm_menu_per_grammar():
    complete = _fresh('complete.grammar')
    assert {r.method_name for r in complete.rules_upward if r.stm_field} == {
        'not', 'overlap', 'underlap', 'complement', 'connected',
        'internalIdentity', 'externalIdentity', 'referentialIdentity',
        'is', 'is_not', 'measure_rel', 'measure_lp', 'collapse'}
    grammar = L.Grammar()
    grammar.configure({'Symbolic': {'compose': {'rule': 'F = union(F, F)'}}})
    assert not next(r for r in grammar.rules_upward if r.method_name == 'union').stm_field
