"""Item 1.7, round 6d, seventh pass, step 1: the sparse LDU (rule 78,
§19.122). Each start is drawn afresh and printed."""
import os
import time

import pytest
import torch

from Layers import InvertibleLinearLayer
from sparse_ldu import unit_apply, unit_solve, longest_chain, ldu_up, ldu_back


def _start():
    seed = int.from_bytes(os.urandom(4), 'little')
    print('start', seed)
    return torch.Generator().manual_seed(seed)


def _triangle(n, count, lower, g):
    """``count`` drawn entries of a strict triangle of ``n``, distinct."""
    i = torch.randint(1, n, (count,), generator=g)
    j = (torch.rand(count, generator=g) * i).long()
    pair = torch.unique(torch.stack((i, j) if lower else (j, i)), dim=1)
    value = (torch.rand(pair.shape[1], generator=g, dtype=torch.float64) - .5) * .6
    return pair[0], pair[1], value


def _dense(n, entries):
    m = torch.eye(n, dtype=torch.float64)
    m[entries[0], entries[1]] += entries[2]
    return m


@pytest.mark.parametrize('n_input,n_output', [(12, 12), (9, 14), (14, 9)])
def test_a_the_way_up_and_back_equal_the_full_layers(n_input, n_output):
    """(a) On the same entries, the way up and the way back equal
    InvertibleLinearLayer's, square and not square (D padded)."""
    g = _start()
    rank = min(n_input, n_output)
    lower, upper = _triangle(n_input, 2 * n_input, True, g), _triangle(n_output, 2 * n_output, False, g)
    d = torch.rand(rank, generator=g, dtype=torch.float64) + .5
    full = InvertibleLinearLayer(n_input, n_output, hasBias=False).double()
    with torch.no_grad():
        full.raw_L.copy_(_dense(n_input, lower) - torch.eye(n_input, dtype=torch.float64))
        full.raw_U.copy_(_dense(n_output, upper) - torch.eye(n_output, dtype=torch.float64))
        full.d.copy_(d)
    x = torch.randn(5, n_input, generator=g, dtype=torch.float64)
    up = ldu_up(x.t(), d, lower, upper, n_output).t()
    torch.testing.assert_close(up, full.forward(x), atol=1e-12, rtol=0)
    y = torch.randn(5, n_output, generator=g, dtype=torch.float64)
    back = ldu_back(y.t(), d, lower, upper, n_input,
                    longest_chain(*lower[:2]), longest_chain(*upper[:2])).t()
    torch.testing.assert_close(back, full.reverse(y), atol=1e-12, rtol=0)
    # Where W has as many outputs as inputs or more, the way back returns the input.
    if n_output >= n_input:
        torch.testing.assert_close(ldu_back(up.t(), d, lower, upper, n_input, longest_chain(*lower[:2]),
                                            longest_chain(*upper[:2])).t(), x, atol=1e-12, rtol=0)


def test_b_the_way_back_is_exact_after_as_many_steps_as_the_longest_chain():
    """(b) ``x <- y - x @ N``, as many times as the longest chain, returns
    the input exactly; one step fewer does not, where there is a chain."""
    g = _start()
    n = 64
    source, target, value = _triangle(n, 3 * n, False, g)
    # Values of size about one, so that the longest chain's term is not lost
    # in rounding, and not all of one size, so that no two chains cancel.
    size = .75 + .5 * torch.rand(len(value), generator=g, dtype=value.dtype)
    entries = (source, target, torch.where(value < 0, -size, size))
    chain = longest_chain(source, target)
    x = torch.randn(n, 4, generator=g, dtype=torch.float64)
    y = unit_apply(x, entries)
    back = unit_solve(y, entries, chain)
    error = float((back - x).abs().max())
    short = float((unit_solve(y, entries, chain - 1) - x).abs().max())
    print(dict(entries=len(entries[0]), chain=chain, error=error, one_step_short=short))
    assert error < 1e-12 and chain >= 2 and short > 1e-9


def test_c_an_entry_added_or_removed_leaves_it_invertible_with_nothing_factored_again():
    """(c) An entry appended to, or dropped from, either triangle's list
    leaves the way back exact; nothing is factored again (the lists are the
    factors)."""
    g = _start()
    n = 32
    lower, upper = _triangle(n, 2 * n, True, g), _triangle(n, 2 * n, False, g)
    d = torch.rand(n, generator=g, dtype=torch.float64) + .5
    x = torch.randn(n, 3, generator=g, dtype=torch.float64)

    def round_trip(lower, upper):
        y = ldu_up(x, d, lower, upper, n)
        back = ldu_back(y, d, lower, upper, n, longest_chain(*lower[:2]), longest_chain(*upper[:2]))
        return float((back - x).abs().max())

    errors = {'as drawn': round_trip(lower, upper)}
    added = tuple(torch.cat((t, extra)) for t, extra in zip(upper, (torch.tensor([0]), torch.tensor([n - 1]),
                                                                   torch.tensor([.4], dtype=torch.float64))))
    if not bool(((upper[0] == 0) & (upper[1] == n - 1)).any()):
        errors['an entry added to U'] = round_trip(lower, added)
    keep = torch.arange(len(lower[0])) != int(torch.randint(len(lower[0]), (1,), generator=g))
    errors['an entry removed from L'] = round_trip(tuple(t[keep] for t in lower), upper)
    print(errors)
    assert max(errors.values()) < 1e-12


@pytest.fixture(scope='module')
def lesson():
    from test_item17_order_zero import _read_lesson
    model, patch = _read_lesson(16)
    yield model._concept_owner()
    model.End()
    patch.undo()


def test_the_first_pis_way_back_is_the_percept_each_row_keeps(lesson):
    """Step 3 (rule 79; §19.121, 1): a row's way back is the percept it
    keeps, its ``.what`` code on two lanes and its ``.where`` and ``.when``
    entries. Read as an occurrence of its own, each nominated row holds
    itself wholly: its read there (``held_at`` and ``place_factor``) is one,
    to within the grading of its code."""
    from types import SimpleNamespace
    from BasicPercepts import held_at, field_factor, muxed, where_of, when_of, WHERE_WIRES, WHEN_WIRES
    basic = lesson.basic_percepts
    # The basic percepts' rows that brought a concept, and the places: a
    # place is nominated with no concept of its own, which only a declared
    # word brings (b6ee83f84e).
    rows = sorted(set(lesson._concept_allocator.brought) | set(basic.place_rows))
    what, where, when = basic.kept_percept(rows)
    R, width = len(rows), basic.width
    assert what.shape == (R, width) and where.shape == (R, WHERE_WIRES, 2) and when.shape == (R, WHEN_WIRES, 2)
    read_codes = basic.bank_codes(rows).to(what)
    place_rows = torch.tensor([row in basic.place_rows for row in rows], device=what.device)
    torch.testing.assert_close(what[~place_rows], read_codes[~place_rows])
    # §19.133: a place can recognise content on the way up. On the way
    # back it gives only its coordinates and cannot introduce letters.
    assert place_rows.any()
    assert torch.count_nonzero(what[place_rows]) == 0
    # Each kept percept as an occurrence of a table: the what on one lane,
    # then the where and the when wires on theirs.
    table = muxed(read_codes, torch.cat((where, when), 1))[None]                          # [1, R, columns]
    bank = SimpleNamespace(codes=read_codes, identity_width=basic.identity_width, width=width)
    part, whole = held_at(bank, table)
    place = field_factor(where_of(table, width), where) * field_factor(when_of(table, width), when)
    own = (part * whole * place)[torch.arange(R), 0, torch.arange(R)]
    print(dict(rows=R, own_read=own.tolist()))
    # A code is graded, so its own read is one to within its grading.
    torch.testing.assert_close(own, torch.ones(R).to(own), atol=1e-3, rtol=0)


def test_the_symbols_pi_is_a_sparse_ldu_with_a_way_back():
    """Step 2 of the eighth pass: the symbols' Pi on the sparse LDU, in the
    log domain under PiLayer2's law. On drawn symbols (each a row's, its
    concept the principal, covering others besides at one) the way up is
    the product of the members' memberships on each lane, as SparsePositivePi
    reads it; a member absent reads the symbol at nothing; and the way back
    returns each principal, exactly."""
    from OrderZero import SparsePositivePi
    from Symbols import SymbolTable
    g = _start()
    C, N = 12, 10
    table, old = SymbolTable(C), SparsePositivePi(N, 8 * N)
    for concept in range(C):
        table.principal(concept, concept)
    for symbol in range(N):
        others = torch.randperm(C, generator=g)[:int(torch.randint(0, 3, (1,), generator=g))].tolist()
        concepts = tuple(dict.fromkeys([symbol] + [c for c in others if c < symbol]))
        for other in concepts[1:]:
            table.admit(symbol, other, 1.)
        old.append(tuple(('concept', c) for c in concepts))
    assert table.pi.lower_entries == 0
    lanes = .2 + .8 * torch.rand(C, 3, 2, generator=g, dtype=torch.float64)
    table.pi.double()
    up = table.read(lanes, range(C))
    want = old(lanes, list(range(N)), [('concept', c) for c in range(C)])
    torch.testing.assert_close(up[:N], want, atol=1e-12, rtol=0)
    # A member absent: every symbol that reads it reads nothing.
    gone = table.read(lanes[1:], range(1, C))
    readers = set(table.reading(0))
    assert all(float(gone[s].abs().max()) == 0 for s in readers)
    assert all(torch.equal(gone[s], up[s]) for s in range(N) if s not in readers)
    back = table.back(up, range(N))
    error = float((back - lanes[:N]).abs().max())
    print(dict(symbols=N, entries=table.pi.nnz, chain=table.pi.longest_chain, way_back_error=error))
    assert error < 1e-10


def test_sigma_reads_each_streams_own_output_rows():
    """A Sigma read with each stream's own output rows, compiled whole,
    gives what each stream read apart gives, and the same gradients."""
    from Layers import SelectedSigma
    sigma = SelectedSigma(4, 5, 2)
    sigma.select([0, 2, 4], torch.tensor([[0, -1], [2, 0], [3, 1]]))
    inputs = torch.tensor([0, 2, 0])
    rows = torch.tensor([[2, 0, -1], [4, 2, 8]])
    values = torch.linspace(-.5, .5, 18).reshape(3, 3, 2).requires_grad_()
    expected = torch.stack([sigma(values[:, b], inputs, rows[:, b]) for b in range(3)], 1)
    read = torch.compile(sigma, backend='eager', fullgraph=True)
    actual = read(values, inputs, rows, stream_rows=True)
    torch.testing.assert_close(actual, expected)
    for got, want in zip(torch.autograd.grad(actual.sum(), (values, sigma.value)),
                         torch.autograd.grad(expected.sum(), (values, sigma.value)), strict=True):
        torch.testing.assert_close(got, want)
