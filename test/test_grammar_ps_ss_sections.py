"""Loader support for <PartSpace>/<Symbolic> grammar sections.

doc/plans/2026-05-30-subsymbolic-analyzer-terminal-emitter.md
(Phase 8b / execution-manifest step 3): ``Grammar.load_from_grammar_file``
parses the two sections into separate PS/SS rule tables.
"""

import os
import sys
import textwrap

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")

_BIN = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)


_PS_SS_GRAMMAR = textwrap.dedent("""\
    <?xml version="1.0"?>
    <grammar name="ps_ws_probe">
      <PartSpace>
        <Synthesize>
          <rule>WORD = boundary(WORD, WORD)</rule>
        </Synthesize>
        <Analyze>
          <rule>WORD, WORD = boundary(WORD)</rule>
        </Analyze>
      </PartSpace>
      <Symbolic>
        <start>S</start>
        <compose>
          <rule>S = conjunction(CONJ_L, CONJ_R)</rule>
        </compose>
        <generate>
          <rule>CONJ_L, CONJ_R = conjunction(S)</rule>
        </generate>
      </Symbolic>
    </grammar>
""")

def _load_grammar_text(text, monkeypatch, tmp_path):
    """Write ``text`` to a temp ``.grammar`` file and load it through the
    public ``load_from_grammar_file`` path (monkeypatching ``_GRAMMAR_DIR``)."""
    import Language
    path = tmp_path / "probe.grammar"
    path.write_text(text)
    monkeypatch.setattr(Language, "_GRAMMAR_DIR", tmp_path)
    g = Language.Grammar()
    g.load_from_grammar_file("probe.grammar")
    return g


def test_grammar_loads_ps_and_ws_sections(monkeypatch, tmp_path):
    """PS and SS sections parse into separate, disjoint rule tables."""
    g = _load_grammar_text(_PS_SS_GRAMMAR, monkeypatch, tmp_path)

    # SS section -> the parser's rule table (g.rules / g.ws_rules).
    ws_methods = {r.method_name for r in g.ws_rules if r.method_name}
    assert "conjunction" in ws_methods

    # PS section -> a separate ps_rules table, tagged space_role 'subsymbolic'.
    assert len(g.ps_rules) > 0
    ps_methods = {r.method_name for r in g.ps_rules if r.method_name}
    assert "boundary" in ps_methods
    assert all(r.space_role == 'subsymbolic' for r in g.ps_rules), (
        [(r.method_name, r.space_role) for r in g.ps_rules])

    # The two tables are disjoint: no PS rule leaks into the SS table.
    assert "boundary" not in ws_methods
    assert all(r.method_name != "boundary" for r in g.rules)

    # Both directions of the PS section land (compose + generate).
    assert len(g.ps_rules_upward) > 0
    assert len(g.ps_rules_downward) > 0
