"""A mixing grammar reads objects; a delimiter the cut learned is perceived, pushed as a leaf, and said again."""
import inspect
from pathlib import Path

import pytest
import torch


def _learned(*values):
    """A whole space whose cut turned on the columns of ``values``."""
    from types import SimpleNamespace
    stands = torch.zeros(256, dtype=torch.bool)
    stands[list(values)] = True
    return SimpleNamespace(delimiter_values=lambda: stands)


@pytest.mark.parametrize('carrier', ['tokens', 'word_texts', 'part_spans'])
def test_only_the_learned_delimiters_leave_the_grammar_leaves(carrier):
    from types import SimpleNamespace
    from Models import BasicModel
    forms = ['newword', ' ', '\t', '\n', ',', '\u00a0', '']
    active = torch.ones(1, len(forms), dtype=torch.bool)
    raw = ''.join(forms).encode('utf-8')
    percepts = {carrier: [forms]}
    if carrier == 'part_spans':
        spans, lo = [], 0
        for form in forms:
            hi = lo + len(form.encode('utf-8'))
            spans.append((lo, hi))
            lo = hi
        percepts = dict(part_spans=torch.tensor([spans]))
    # Which unit is a delimiter is what the cut learned, and nothing else:
    # with nothing learned every unit is a leaf; with the comma's column
    # turned on, the comma alone leaves.
    for whole_space, expected in ((_learned(), [True] * 7),
                                  (_learned(ord(',')), [True, True, True, True, False, True, True])):
        isp = SimpleNamespace(_word_active_mask=active,
                              _ar_grammar_object_rows=torch.full_like(active, -1, dtype=torch.long))
        model = SimpleNamespace(inputSpace=isp, perceptualSpace=SimpleNamespace(_forward_input=percepts),
                                _staged_concepts_in=torch.tensor([list(raw)]), wholeSpace=whole_space)
        BasicModel._stage_mixing_grammar_leaf_mask(model)
        assert isp._ar_grammar_leaf_mask.tolist() == [expected]
        assert bool(isp._word_active_mask.all())


def test_missing_word_text_row_uses_observed_bytes():
    from types import SimpleNamespace
    from Models import BasicModel
    active=torch.ones(1,3,dtype=torch.bool)
    raw=b'x y'
    model=SimpleNamespace(inputSpace=SimpleNamespace(_word_active_mask=active),
        perceptualSpace=SimpleNamespace(_forward_input=dict(word_texts=[None],
            part_spans=torch.tensor([[[0,1],[1,2],[2,3]]]))),
        _staged_concepts_in=torch.tensor([list(raw)]), wholeSpace=_learned(raw[1]))
    BasicModel._stage_mixing_grammar_leaf_mask(model)
    assert model.inputSpace._ar_grammar_leaf_mask.tolist()==[[True,False,True]]
    assert model.inputSpace._word_active_mask.all()


def test_native_grammar_leaves_are_the_units_that_are_no_delimiter():
    from WordSurfaces import grammar_leaves
    surface = torch.arange(256)[None]
    start = torch.arange(256)
    spans = torch.stack((start, start + 1), dim=-1)
    spans = torch.cat((spans, torch.tensor([[28, 33], [0, 0], [9, 20]])))[None]
    active = torch.ones_like(spans[..., 0], dtype=torch.bool)
    present = torch.tensor([[hi > lo for lo, hi in spans[0].tolist()]])
    compiled = torch.compile(grammar_leaves, backend='eager', fullgraph=True)
    # With nothing learned every present unit is a leaf.
    torch.testing.assert_close(compiled(surface, spans, active), present)
    # A delimiter is no leaf, whatever its bytes.
    delimiters = torch.zeros_like(present)
    delimiters[0, ::3] = True
    torch.testing.assert_close(compiled(surface, spans, active, delimiters), present & ~delimiters)


def test_a_run_of_delimiters_is_held_in_order_and_the_rest_counted():
    from WordSurfaces import delimiter_runs
    surface = torch.tensor([list(b'a , b  c')])
    stands = _learned(*b' ,').delimiter_values()
    rows = torch.arange(256) + 1000
    compiled = torch.compile(delimiter_runs, backend='eager', fullgraph=True)
    # Before a, between a and b, between b and c, with one place held.
    lo, hi = torch.tensor([[0, 1, 5]]), torch.tensor([[0, 4, 7]])
    held, beyond = compiled(surface, stands, rows, lo, hi, 2)
    assert held.tolist() == [[[-1, -1], [1000 + 32, 1000 + 44], [1000 + 32, 1000 + 32]]]
    assert beyond.tolist() == [[0, 1, 0]]


def test_short_term_pairs_hold_the_run_between_their_children():
    from Memory import Relations, OCCURRENCE
    parts = Relations(8)
    head = None
    for name, between in ((1, None), (2, (7,)), (3, (7, 9))):
        head = parts.append_occurrence(head, (OCCURRENCE, name), between)
    parts.hold_edges((5,), (6,))
    assert [name for _, name in parts.leaves(head)] == [1, 2, 3]
    assert parts.runs_after(head) == ((5,), [(7,), (7, 9), ()], (6,))
    parts.expire()
    assert parts.runs_after(None) == ((), [], ())
