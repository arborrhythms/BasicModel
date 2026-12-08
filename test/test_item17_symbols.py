"""Item 1.7, round 4: symbols and the orders above.

Certificates 51 and 54 of the sigma-pi specification, §21, at order zero:
Pi, Not, Sigma. The Not makes each row's two values one signed value and
holds the sign of every entry; every weight of the Sigma is at zero or
above (Alec, 2026-11-19, in place of rule 59's two channels); a Not entry is
made by the gradient; and the Sigma reads the basic
percepts' rows and never a percept's code (rule 62). Every weight begins
at a small random value; a test that reads given weights writes them by
hand. The certificates
of the round's other steps join this file.
"""
import json
import math
from pathlib import Path

import pytest
import torch

from Layers import SelectedSigma, NotLayer
from OrderZero import read_word
from symbol_fixtures import only_stated, store_parameters, weigh, write_entry, write_place


def _sigma(inputs, outputs, entries):
    """Order zero's Sigma whose lists are the inputs of ``entries``
    ``[(output, input, weight)]``, each weight written by hand: at or above
    zero on the input's value, below zero its size on its not-value."""
    lists = {}
    for output, input, weight in entries:
        lists.setdefault(output, []).append(input + (inputs if weight < 0 else 0))
    K = max([1] + [len(held) for held in lists.values()])
    sigma = SelectedSigma(inputs, outputs, K)
    if lists:
        table = torch.full((len(lists), K), -1)
        for k, held in enumerate(lists.values()):
            table[k, :len(held)] = torch.tensor(held)
        sigma.select(list(lists), table)
    for output, input, weight in entries:
        write_place(sigma, output, input, abs(weight), negated=weight < 0)
    return sigma


def _read_lesson_at_start(sentences, cut=None):
    """The lesson's model after ``sentences`` sentences read with a learning
    rate of zero: every entry of the order-zero Sigma is as its writers
    made it, at its start. Returns the model, the patch to undo and every
    percept field the order-zero Sigma read. ``cut``, a cut taught by the
    lesson of words first (``taught_cut``), is installed before reading."""
    from pytest import MonkeyPatch
    from reading_fixtures import use_eager_reading
    from Spaces import ConceptualSpace
    patch = MonkeyPatch()
    use_eager_reading(patch)
    fields = []
    original = ConceptualSpace.cs_read_percept_field

    def kept(self, perception, **kwargs):
        fields.append(perception)
        return original(self, perception, **kwargs)
    patch.setattr(ConceptualSpace, 'cs_read_percept_field', kept)
    import Language
    from Models import BaseModel
    from data import TheData
    from MathChainTraining import present
    from corpus_lessons import stage_documents
    from Corpus import admit_training_forms
    TheData.processLM({split: dict(text=['.'] if split == 'train' else [], label=[])
                      for split in ('train', 'validation', 'test')})
    Language.TheGrammar._configured = False
    model = BaseModel.from_config('data/MM_corpus_lessons.xml', data=TheData)[0]
    if cut is not None:
        from taught_cut import install
        install(model, cut)
    model._tensor_peer_while_eager = True
    # The lesson's words go on the tree: the loop forces no enqueue
    # (572b84e38b), so the reading supplies it, chosen among the legal
    # operators (learned legality, item 1.2, would let the untaught chooser
    # close a sentence unread).
    from reading_fixtures import push_where_offered
    patch.setattr(model.languageSpace, 'learned_legality', False)
    push_where_offered(model, patch)
    optimizer = model.getOptimizer(lr=0.)
    curriculum = json.loads(Path('data/corpus-lessons.json').read_text())
    texts, targets = stage_documents(TheData, curriculum['stages'][0])
    admit_training_forms(model, texts, targets)
    count = 0

    class Complete(Exception):
        pass

    def batch(*args, **kwargs):
        nonlocal count
        count += 1
        if count == sentences:
            raise Complete
    try:
        present(model, split='train', optimizer=optimizer, batch_size=1, after_batch=batch)
    except Complete:
        pass
    return model, patch, fields


@pytest.fixture(scope='module')
def lesson_at_start():
    from taught_cut import taught_cut
    model, patch, fields = _read_lesson_at_start(16, cut=taught_cut())
    yield model._concept_owner(), fields
    model.End()
    patch.undo()


# Certificate 51, in place of the two channels: Pi, Not, Sigma.

def test_51a_no_weight_of_the_order_zero_sigma_is_below_zero(lesson_at_start):
    """(a) No weight of the order-zero Sigma is below zero: in the lesson's
    model at its start, and after training on the three learning cases of
    certificate 23. The least weight each case ends with is printed."""
    from test_item17_order_zero import _taught, _with_rows
    owner, fields = lesson_at_start
    sigma = owner.order_zero
    n = sigma.nnz
    assert n and bool((sigma.weight[:n] >= 0).all())
    rows = _with_rows(((0, 1, 2), (3, 4, 5), (6, 7, 8)), ((0, 1), (0, 2)))
    words = _with_rows(((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11)), ((0, 2), (0, 3), (1, 2), (1, 3)))
    report = {}
    for name, cases, rs in (
            ('patterning', {(0,): 1., (1,): 1., (0, 1, 3): 0.}, rows),
            ('inhibition', {(0,): 1., (0, 2, 4): 0., (1,): 1.}, rows),
            ('xor', {(0, 2, 4): 0., (0, 3, 5): 1., (1, 2, 6): 1., (1, 3, 7): 0.}, words)):
        order, _ = _taught(cases, rows=rs, seed=0)
        weight = order.sigma.weight.detach()[:order.sigma.nnz]
        assert bool((weight >= 0).all())
        report[name] = dict(least_weight=float(weight.min()))
    print(dict(lesson_entries=n, lesson_least=float(sigma.weight[:n].min()), taught=report))


def _signed(lanes):
    """Each row's one signed value, for less against."""
    return lanes[..., 0] - lanes[..., 1]


def test_51b_with_no_weight_below_zero_raising_a_row_never_lowers_a_concept():
    """(b) With no weight below zero, raising any row's signed value never
    lowers any concept: drawn weights at zero or above, drawn readings,
    each row raised in turn."""
    torch.manual_seed(int.from_bytes(__import__('os').urandom(4), 'little'))
    rows, concepts = 6, 4
    sigma = SelectedSigma(rows, concepts, 3)
    sigma.select(range(concepts), torch.stack([torch.randperm(rows)[:3] for _ in range(concepts)]))
    with torch.no_grad():
        # Drawn numbers at or above zero (a diagonal at or above one).
        sigma.value.copy_(sigma.floor() + torch.rand_like(sigma.value) * (sigma.table.reshape(-1) >= 0))
    assert bool((sigma.w() >= 0).all())
    lanes = torch.rand(rows, 20, 2)
    y = sigma(_signed(lanes), range(rows), range(concepts))
    for r in range(rows):
        raised = lanes.clone()
        raised[r, :, 0] = (raised[r, :, 0] + .3).clamp(max=1.)
        raised[r, :, 1] = (raised[r, :, 1] - .3).clamp(min=0.)
        assert bool((sigma(_signed(raised), range(rows), range(concepts)) >= y - 1e-7).all())


def _floating(owners, nOutput, lists):
    """A Sigma above order zero over floating symbols pointing at
    ``owners`` (one for each symbol), each output's list the symbols of
    ``lists`` ``[[symbol, ...]]``."""
    K = max(len(held) for held in lists)
    owners = torch.tensor(owners)
    sigma = SelectedSigma(int(owners.max()) + 1, nOutput, K, symbols=len(owners))
    sigma.owners = lambda: owners
    table = torch.full((len(lists), K), -1)
    for k, held in enumerate(lists):
        table[k, :len(held)] = torch.tensor(held)
    sigma.select(list(range(len(lists))), table)
    return sigma


def test_51c_a_concept_of_presence_and_one_of_absence_over_one_concept():
    """Two concepts of order one over one concept of order zero: one reads
    it by a weight of one on its value, one by a weight of one on its
    not-value (a second floating symbol of the same owner, read through the
    Not; the weights written by hand), and both stand; a third reads it and
    another, each at one. A present thing denies a concept at order one."""
    sigma = _floating([0, 0, 1], 3, [[0], [1 + 3], [0, 2]])
    for output, owner, weight in ((0, 0, 1.), (1, 0, -1.), (2, 0, 1.), (2, 1, 1.)):
        write_place(sigma, output, owner, abs(weight), negated=weight < 0)
    values = torch.tensor([[1.], [1.]])                                 # the two owners' values
    y = sigma(values, [0, 1], [0, 1, 2])[:, 0]
    t = float(torch.tanh(torch.tensor(1.)))
    assert y[0].item() == pytest.approx(t) and y[1].item() == pytest.approx(-t)
    assert y[2].item() == pytest.approx(float(torch.tanh(torch.tensor(2.))))
    assert sigma.rows_reading(0) == [0, 1, 2]


def test_51d_the_gradient_brings_in_the_not_value():
    """(d), one order up: a concept on its own symbol (input 1, its slot's
    diagonal, never present here) and on a symbol 0, its weight begun at
    the random start on a side drawn, taught to be present where 0 is read
    against and absent where it is read for, its list selected again every
    32 steps (the boundary): a read of 0's value falls to zero, is let go
    and proposed again on a side drawn anew
    (:meth:`Layers.SelectedSigma.release_zeros`), until 0's not-value is
    read, whose weight grows; every number stays at or above zero. A pair read
    for and read against are each other's opposite, so it settles between,
    the two readings each other's opposite."""
    from Layers import OrderZeroWiring
    sigma = SelectedSigma(2, 1, 2)
    wiring = OrderZeroWiring(sigma, lambda: torch.ones(2, dtype=torch.bool), lambda: [0])
    wiring.state(0, 1, own=True)
    wiring.state(0, 0)
    lanes = torch.tensor([[[1., 0.], [0., 1.]], [[0., 0.], [0., 0.]]])  # 0 read for, read against
    target = torch.tensor([0., 1.])
    read = lambda: sigma(_signed(lanes), [0, 1], [0])[0]
    entry = lambda: dict(entry=float(sigma.entry([0], [0])[0]), reads=read().detach().tolist(),
                         negated=bool(sigma.place_negated[sigma.find(0, 0)]))
    before = entry()
    assert before['entry'] != 0.
    optimizer = torch.optim.Adam([sigma.value], lr=.05)
    for step in range(1000):
        optimizer.zero_grad()
        ((read() - target) ** 2).mean().backward()
        optimizer.step()
        if step % 32 == 31:
            wiring.select(optimizer=optimizer)
    after = entry()
    print(dict(before=before, after=after))
    assert after['entry'] < 0 and after['negated'] and bool((sigma.value >= 0).all())
    assert after['reads'][1] > 0 > after['reads'][0]


def test_a_checkpoint_of_the_dense_sigma_is_refused_with_the_reason():
    """A Sigma of order zero saved as a dense matrix over the percept code,
    or as a sparse LDU, is refused, with the reason."""
    sigma = SelectedSigma(4, 2, 2)
    saved = {'weight': torch.rand(6, 2), 'against': torch.rand(6, 2)}
    with pytest.raises(ValueError, match='teach the model again'):
        sigma.load_state_dict(saved, strict=False)


# Certificate 54: the Sigma of order zero reads rows (rule 62).

ORDER_ZERO_READERS = {
    'Layers.py': ('NotLayer', 'SparseLDULayer', 'SelectedSigma'),
    'OrderZero.py': ('read_word',),
    'NumericPercepts.py': ('read',),
    'Spaces.py': ('order_zero_reading', 'install_order_zero', 'order_zero_field',
                  'cs_read_percept_field', 'add_concept_feature'),
}
#: What reads or makes a percept's code (attributes of the basic percepts
#: and their code), or joins codes for a Sigma (functions).
CODE_ATTRIBUTES = {'codes', 'against_codes', 'code', 'read_codes', 'read_pair', 'lanes', 'column',
                   'member_column', 'value_code', 'collection_code', 'part_codes', 'whole_codes',
                   'content_width', 'order_zero_input', 'follow_members', 'combine'}
CODE_FUNCTIONS = {'combine', 'member_column', 'follow_members', 'order_zero_input'}


def test_54a_no_function_that_computes_a_concept_of_order_zero_takes_a_percepts_code():
    """(a) Every function (or class) through which a concept of order zero is
    computed or written names nothing that reads or makes a percept's code,
    or joins codes; and the dense Sigma, its joined vector and its columns
    are named nowhere in the source."""
    import ast
    root = Path(__file__).resolve().parents[1] / 'bin'
    found = {}
    for file, names in ORDER_ZERO_READERS.items():
        text = (root / file).read_text()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
                used = ({n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute)} & CODE_ATTRIBUTES
                        | {n.id for n in ast.walk(node) if isinstance(n, ast.Name)} & CODE_FUNCTIONS)
                found[(file, node.name)] = sorted(used)
    print(found)
    assert {(f, n) for f, names in ORDER_ZERO_READERS.items() for n in names} <= set(found)
    assert not any(found.values()), found
    gone = ('OrderZeroSigma', 'member_column', 'follow_members', 'order_zero_input', 'read_pair',
            'read_codes', '_follow_moved')
    import re
    named = {path.name: [g for g in gone if re.search(rf'\b{g}\b', path.read_text())]
             for path in root.glob('*.py')}
    assert not any(named.values()), {k: v for k, v in named.items() if v}


def test_54c_where_a_forms_holder_stands_in_its_place_the_concept_reads_zero():
    """(c) The concept of ``archer`` reads its own row at tanh(1) and reads
    zero on ``archery``, whose row of ``archer`` reads for 1 and against 1,
    which the Not makes one signed value, 0. ``is`` on ``this`` likewise.
    On ``reach``, which does not hold the part of its own that ``archer``
    has as a stored form, it reads zero.
    Read through the first Pi and the Sigma of order zero's classes (each
    row one signed value), one concept on each row, at its start."""
    from test_item17_code import coded, _read_form
    words = (b'archer', b'archery', b'is', b'this', b'reach')
    identity, basic, book, rows = coded(words)
    concept = {w: k for k, w in enumerate(words)}
    holders = {b'archer': b'archery', b'is': b'this'}
    # Each concept's own row at one, and a held word's holder at nothing.
    sigma = _sigma(basic.capacity, len(words),
                   [(concept[w], rows[w], 1.) for w in words]
                   + [(concept[held], rows[holder], 0.) for held, holder in holders.items()])
    inputs = [rows[w] for w in words]
    def reads(c, form):
        lanes = _read_form(basic, book, form, inputs)
        return float(sigma(_signed(lanes[:, None]), inputs, [concept[c]])[0, 0].detach())
    table = {f'{c.decode()} on {f.decode()}': reads(c, f)
             for c, f in ((b'archer', b'archer'), (b'archer', b'archery'), (b'archer', b'reach'),
                          (b'is', b'is'), (b'is', b'this'))}
    print(table)
    one = float(torch.tanh(torch.tensor(1.)))
    assert table['archer on archer'] == pytest.approx(one, abs=1e-6)
    assert table['is on is'] == pytest.approx(one, abs=1e-6)
    assert table['archer on reach'] == 0.
    # Item 1.4, §12.1: nothing is read against at the first Pi, so until a
    # link is learned a word's concept reads its row inside its holder too.
    assert table['archer on archery'] == pytest.approx(one, abs=1e-6)
    assert table['is on this'] == pytest.approx(one, abs=1e-6)
    # A concept's entry on its holder's row at nothing: at order zero the
    # holder found cannot tell against the held (nothing is below zero);
    # that is read one order up, through the Not.
    for held, holder in holders.items():
        assert reads(held, holder) == pytest.approx(one, abs=1e-6)
        assert reads(held, held) == pytest.approx(one, abs=1e-6)


@pytest.mark.usefixtures('taught_models')
def test_54bd_a_words_concept_reads_its_row_and_the_teacher_tells_the_sentences_apart(tmp_path, monkeypatch):
    """(b) In the model of the expectation's test, with ``alpha gamma`` and
    ``beta delta`` read until their words are nominated, each word's concept
    reads one before the squash where its row is present and zero on every
    reading of the other sentence, whose letters it shares (the concept of
    ``alpha`` reads zero on "beta delta"). (d) With the second word omitted,
    what arrives at a look, which the concepts' stage of expectation is
    compared with (``ConceptSpread.look_cost``), gives the words of the
    sentence read, to the degree of the look's request, and zero to the
    words of the other."""
    import ConceptSpread
    from Spaces import ConceptualSpace
    from test_item18_expect import lesson, read
    from Omission import Draw
    from nomination_fixtures import readings_before_nomination
    from PrependedSymbols import word_view
    model = lesson(tmp_path, monkeypatch)
    # The words go on the tree (the loop forces no enqueue, 572b84e38b), chosen
    # among the legal operators (learned legality, item 1.2, off here).
    from reading_fixtures import push_where_offered
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    push_where_offered(model, monkeypatch)
    try:
        examples = ('alpha gamma', 'beta delta')
        concepts = []
        for text in examples:
            readings_before_nomination(model, lambda: read(model, text))
            read(model, text)
            # The two words are units 0 and 2: the delimiter read between
            # them has its own unit.
            concepts.extend(int(c) for c in word_view(model.inputSpace, 'concept_rows')[0, 0:3:2])
        owner = model._concept_owner()
        assert all(c >= 0 for c in concepts)
        # Exact numbers: each word's concept reads its centre alone, its
        # other weights (begun at random) written at nothing by hand.
        from symbol_fixtures import centre_only
        centre_only(owner, *concepts)
        seen = {}
        original = ConceptualSpace.cs_read_percept_field

        def kept(self, perception, **kwargs):
            if len(perception.keys):
                inputs = [key[1] for key in perception.keys]
                field = self.order_zero_field(perception.values.detach(), inputs, concepts).detach()
                seen.setdefault(model._reading_text, []).append(field[..., 0] - field[..., 1])
            return original(self, perception, **kwargs)
        monkeypatch.setattr(ConceptualSpace, 'cs_read_percept_field', kept)
        for text in examples:
            model._reading_text = text
            read(model, text)
        one = float(torch.tanh(torch.tensor(1.)))
        table = {}
        for k, text in enumerate(examples):
            y = torch.cat([v.flatten(1) for v in seen[text]], 1)  # [concept, readings]
            mine, other = (slice(0, 2), slice(2, 4)) if k == 0 else (slice(2, 4), slice(0, 2))
            table[text] = dict(own=y[mine].amax(1).tolist(), other_greatest=float(y[other].abs().max()))
            assert all(v == pytest.approx(one, abs=1e-5) for v in y[mine].amax(1).tolist())
            assert float(y[other].abs().max()) == 0.
        monkeypatch.setattr(ConceptualSpace, 'cs_read_percept_field', original)
        taught = {}
        cost = ConceptSpread.look_cost

        def kept_cost(owner, before, arrived, **kwargs):
            taught.setdefault(model._reading_text, []).append(arrived[0, concepts, 0].tolist())
            return cost(owner, before, arrived, **kwargs)
        monkeypatch.setattr(ConceptSpread, 'look_cost', kept_cost)
        def draw(valid, *, training):
            # The second word, unit 2, is omitted.
            hidden = torch.zeros_like(valid)
            hidden[:, 2] = valid[:, 2]
            return Draw(hidden.any(-1), hidden, torch.zeros(len(valid), dtype=torch.long))
        monkeypatch.setattr(model.omission, 'draw', draw)
        optimizer = model.getOptimizer(lr=.01)
        for text in examples:
            model._reading_text = text
            read(model, text, training=True, optimizer=optimizer)
        print(dict(concepts=concepts, readings=table, teacher=taught))
        assert set(taught) == set(examples)
        for k, text in enumerate(examples):
            values = torch.tensor(taught[text]).amax(0).tolist()
            mine, other = (values[:2], values[2:]) if k == 0 else (values[2:], values[:2])
            # The request of a look is the read of one shared network
            # (RequestRead, ae4cb97486), not the word's concept at one, so
            # what arrives is above nothing by the degree of an untaught
            # request and no longer above a half; the other sentence's
            # words still take exactly nothing.
            assert max(mine) > 0. and max(other) == 0.
    finally:
        model.End(); model.symbolSpace.soft_reset()


# The Sigma's read costs the entries it reads (rule 19): the same values
# and gradients as the read over dense matrices of its factors.

def _present_forward(sigma, signed, inputs, rows):
    """The read over dense matrices of the Sigma's factors over its slots
    (``[nSlots, nSlots]`` each), differentiable in the numbers: each
    symbol's value (its input's) at its slot, then
    ``x @ (I + L) @ D @ (I + U)``, ``tanh`` of each concept's slot."""
    inputs = torch.as_tensor(inputs, dtype=torch.long).reshape(-1)
    rows = torch.as_tensor(rows, dtype=torch.long).reshape(-1)
    S, nS = sigma.nSlots, sigma.nSymbols
    v = sigma._factors().to(signed)
    kind, source, target = sigma.place_kind, sigma.place_source, sigma.place_target
    eye = torch.eye(S, dtype=signed.dtype)
    lower = eye.index_put((source, target), torch.where(kind == sigma.LOWER, v, 0.), accumulate=True)
    upper = eye.index_put((source, target), torch.where(kind == sigma.UPPER, v, 0.), accumulate=True)
    diagonal = torch.ones(S, dtype=signed.dtype)
    at = sigma.slot_diagonal
    diagonal = diagonal.index_put((nS + torch.arange(sigma.nOutput)[at >= 0],), v[at[at >= 0]])
    known = (inputs >= 0) & (inputs < sigma.nInput)
    x = signed.new_zeros(sigma.nInput, *signed.shape[1:]).index_add(0, inputs[known], signed[known])
    slots = x.new_zeros(S, *x.shape[1:]).index_add(0, sigma.symbol_slot, x)
    W = (lower * diagonal[None]) @ upper
    y = torch.tanh(torch.einsum('s...,sc->c...', slots, W))[nS:]
    valid = (rows >= 0) & (rows < sigma.nOutput)
    y = y.index_select(0, rows.clamp(0, sigma.nOutput - 1))
    return y * valid.reshape(-1, *([1] * (y.ndim - 1))).to(y)


@pytest.mark.parametrize('denied', (0, .4))
def test_the_sparse_sigma_reads_and_learns_as_the_read_it_replaced(denied):
    """Random lists (with a share ``denied`` of reads on not-values), random
    rows read and asked: the read by the lists (scatters over
    the slots) gives the values and the gradients, in the numbers and in
    the rows' values, of the read over dense matrices of the LDU's
    factors; numbers at zero included."""
    torch.manual_seed(int.from_bytes(__import__('os').urandom(4), 'little'))
    P, C, K = 40, 30, 8
    sigma = SelectedSigma(P, C, K)
    table = torch.stack([torch.randperm(P)[:K] for _ in range(C)])
    table = torch.where(torch.rand(C, K) < denied, table + P, table)
    table[torch.rand(C, K) < .2] = -1
    sigma.select(range(C), table)
    with torch.no_grad():
        sigma.value.copy_(torch.rand(C * K) * (torch.rand(C * K) > .1))
    sigma.double()
    for _ in range(5):
        inputs = torch.randperm(P)[:int(torch.randint(1, P, ()))]
        rows = torch.cat((torch.randint(-1, C, (12,)), torch.randperm(C)[:5]))
        lanes = torch.rand(len(inputs), 3, 2, dtype=torch.float64, requires_grad=True)
        y = sigma(NotLayer.difference(lanes), inputs, rows)
        g = torch.randn_like(y)
        got = torch.autograd.grad(y, (sigma.value, lanes), g)
        y0 = _present_forward(sigma, NotLayer.difference(lanes), inputs, rows)
        want = torch.autograd.grad(y0, (sigma.value, lanes), g)
        torch.testing.assert_close(y, y0, atol=1e-6, rtol=0)
        for a, b in zip(got, want):
            torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    print(dict(entries=sigma.nnz, denied=int(sigma.place_negated.sum())))


# Rule 9, in part (certificate 6's first clause is not yet met: the store's
# columns are still the two lanes of each concept row, read as its symbol).

def test_a_concept_row_is_the_concepts_alone_and_the_symbol_has_a_distinct_address(lesson_at_start):
    owner, _ = lesson_at_start
    model = owner._model
    store = owner._concept_allocator.layer(0)
    keys = list(store._tensor_rows)
    # A row is a named concept's, a rung of a ladder, or a tied concept.
    assert keys and all(isinstance(key, tuple) and key[0] in ('concept', store.LADDER, store.TIED)
                        for key in keys)
    assert not hasattr(owner, '_csw_row_of') and not hasattr(owner, '_csw_rows_of')
    assert model.where_registry.slices['symbols'] != model.where_registry.slices['concepts']


def test_the_concept_a_row_brought_is_recorded_at_its_nomination(lesson_at_start):
    owner, _ = lesson_at_start
    brought = owner._concept_allocator.brought
    assert brought
    for percept, row in brought.items():
        assert owner.concept_of_basic_percept(percept) == row
        assert percept in owner.concept_percepts(row)


# The memberships of bytes in the properties are read by order zero and
# taught by a concept's error: declared classes are not fixed.

def test_the_order_zero_word_read_passes_its_gradient_to_the_wholes_content():
    """The word step's order-zero evidence reads the wholes' content (the
    memberships read through the properties' codes) and gives it its
    gradient, as it gives the part event its own."""
    from types import SimpleNamespace
    from Spaces import ConceptualSpace
    owner = SimpleNamespace(outputShape=(3,), matched_code_evidence=ConceptualSpace.matched_code_evidence)
    parts = torch.rand(1, 3, 6, requires_grad=True)
    wholes = torch.rand(1, 3, 6, requires_grad=True)
    references = torch.rand(1, 2, 6)
    roles = torch.tensor([[0, 1]])
    evidence, mask = ConceptualSpace.percept_code_evidence(
        owner, parts, wholes, references, references, roles, torch.tensor([True]),
        part_n_what=4, whole_n_what=4)
    assert bool(mask[..., 1].any()) and bool(mask[..., 0].any())
    evidence.sum().backward()
    assert wholes.grad is not None and bool(wholes.grad.abs().gt(0).any())
    assert parts.grad is not None and bool(parts.grad.abs().gt(0).any())


# Certificate 4, on the making of symbols: every row of the store has its
# symbol, symbol r for row r, made when the row is made, a pass-through of
# that row at one, named by the row's concept where it has one. A ladder's
# rung and a tied concept have theirs, named by none. Its two lanes are a
# row of the symbols' Pi.

def test_4_every_row_has_its_symbol_from_its_making():
    from test_cs_sparse_weights import _cs
    cs = _cs(nS=16, order=2)
    store = cs._concept_allocator.layer(0)
    table = cs._concept_allocator.symbol_table()
    assert table.made() == []
    unseated = cs.new_concept()
    # A concept with no row has no symbol; one is made with each row.
    assert cs._concept_row_of(unseated) is None and table.of(unseated) is None and table.made() == []
    made = [cs.new_concept(order=1), cs.new_concept(order=2), cs.new_concept(order=0)]
    rows = [cs._concept_row_of(cid) for cid in made]
    assert len(set(made)) == 3 and None not in rows
    # Each row's symbol is made with the row: symbol r, its principal the
    # row, named by the row's concept, and nothing else.
    assert table.made() == sorted(rows)
    for cid, row in zip(made, rows):
        assert table.brought[row] == cid and table.of(cid) == row and table.members(row) == [cid]
        assert table.member_rows(row) == [row] and table.entries_on(row, [row]) != [-1]
    assert not table.covered
    # A ladder's rung is made with its symbol: a pass-through of the rung
    # alone, naming no concept (its concept is its first row's symbol's).
    rung = store.raise_ladder(rows[2], 1)
    assert rung not in rows and store.continuation(rung)
    assert table.is_made(rung) and table.brought[rung] == -1 and table.of(made[2]) == rows[2]
    assert table.member_rows(rung) == [rung] and table.members(rung) == []
    assert store.thing_rows(('sym', rung)) == (rung,) and store.column_row(store.column_of_row(rung)) == rung
    assert table.made() == sorted(store.symbol_rows()) == sorted(rows + [rung])
    assert not table.covered


def test_4_every_row_of_the_lesson_has_its_symbol_and_there_are_no_others(lesson_at_start):
    owner, _ = lesson_at_start
    alloc = owner._concept_allocator
    table, store = alloc.symbol_table(), alloc.layer(0)
    rows = {row: key[1] for key, row in store._tensor_rows.items() if key[0] == 'concept'}
    print(f'\nconcept rows in the lesson: {len(rows)}; rows held: {len(store._tensor_row_keys)}; '
          f'symbols made: {len(table.made())}')
    assert rows and table.made() == sorted(store._tensor_row_keys)
    for row, concept in rows.items():
        assert table.brought[row] == concept and table.members(row) == [concept]
    # A ladder's rung and a tied concept: a pass-through of its row alone.
    for row in set(store._tensor_row_keys) - set(rows):
        assert store.continuation(row) and table.brought[row] == -1 and table.member_rows(row) == [row]
    # No symbol's Pi covers another concept yet: every weight is one.
    assert not table.covered
    # The Pi gives each symbol of a named concept its concept's two lanes:
    # one member at one.
    symbols = sorted(rows)
    lanes = torch.rand(len(symbols), 3, 2)
    torch.testing.assert_close(table.read(lanes, [table.brought[s] for s in symbols], symbols),
                               lanes, rtol=0, atol=1e-6)


def test_6_a_symbol_has_no_vector_and_nothing_is_one_to_one():
    """No tensor of the symbol table holds a concept: its Pi's rows are
    symbols, one for each concept row, and their inputs are the concepts'
    own symbols; a symbol holds two lanes and no code. A symbol may cover
    several concepts and a concept may be covered by several symbols."""
    from Symbols import SymbolTable
    table = SymbolTable(8)
    for row, concept in ((0, 40), (1, 41), (2, 42)):
        table.principal(row, concept)
    assert table.principal(0, 40) == 0
    with pytest.raises(ValueError, match='one symbol'):
        table.principal(3, 40)
    table.admit(0, 41, .5)
    table.admit(2, 41, 1.)
    # An entry at zero is kept: what a symbol covers is its Pi row's
    # entries, whatever their weights.
    entry = table.admit(2, 40, 0.)
    assert table.pi.find(2, 0) == entry and float(table.weights()[entry]) == 0.
    assert table.reading(41) == [0, 1, 2] and table.reading(40) == [0, 2]
    assert table.members(2) == [42, 41, 40] and table.member_rows(2) == [2, 1, 0]
    # Read by the weights: (.8)^.5 on symbol 0, .5 * .8 * (.5)^0 on symbol 2.
    lanes = torch.tensor([[[.5, .25]], [[.8, .1]], [[.5, .5]]])
    read = table.read(lanes, [40, 41, 42])
    print(dict(read=read[:, 0].tolist()))
    torch.testing.assert_close(read[0, 0], torch.tensor([.5 * .8 ** .5, .25 * .1 ** .5]), rtol=0, atol=1e-6)
    torch.testing.assert_close(read[2, 0], torch.tensor([.4, .05]), rtol=0, atol=1e-6)
    # The record holds the entries of coverage and their weights; the
    # principals are made again from the rows.
    restored = SymbolTable(8)
    restored.restore(table.state(), {0: 40, 1: 41, 2: 42})
    assert restored.made() == [0, 1, 2] and restored.members(2) == [42, 41, 40]
    torch.testing.assert_close(restored.read(lanes, [40, 41, 42]), read, rtol=0, atol=1e-6)
    assert restored.pi.nOutput == 8 and restored.pi.nInput == 8
    # The way back (rule 78): each concept from its own symbol.
    back = restored.back(F_pad(read, 8), [40, 41, 42])
    print(dict(back=back.tolist()))


def F_pad(lanes, room):
    full = lanes.new_ones(room, *lanes.shape[1:])
    full[:len(lanes)] = lanes
    return full


# Rule 71, reversed (item 1.4, plan 9.17.7): a symbol for every row and no
# other symbol. The symbol of row r is made with the row; a kind reads
# its member's own symbol, MTM makes none, and a stated identity is two
# entries one step back.

def _calls_in_bin(name):
    """Every call of ``name`` (as a function or a method) in bin/, as
    (file, enclosing function)."""
    import ast
    found = []
    for path in sorted(Path('bin').glob('*.py')):
        tree = ast.parse(path.read_text(), filename=str(path))
        for scope in ast.walk(tree):
            if not isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                continue
            for node in ast.walk(scope):
                if isinstance(node, ast.Call):
                    func = node.func
                    called = func.attr if isinstance(func, ast.Attribute) else getattr(func, 'id', None)
                    if called == name and scope is not tree:
                        found.append((path.name, scope.name))
    return sorted(set(found))


def test_71_a_symbol_for_every_row_and_no_other(lesson_at_start):
    import ast
    defined = set()
    for path in sorted(Path('bin').glob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                defined.add(node.name)
    # No maker of a symbol on demand is left.
    assert not defined & {'nominate_symbol', 'symbol_for', 'symbols_from_records', '_symbols_nominated_by_mtm'}
    # A symbol is made with its row, when the store holds it (a concept's
    # row, a ladder's rung, a tied concept: each by ``_hold_row``), and when the
    # table is made again from the rows.
    assert _calls_in_bin('principal') == [('Layers.py', '_hold_row'), ('Symbols.py', 'restore')]
    assert _calls_in_bin('_hold_row') == [('Layers.py', '_allocate'), ('Layers.py', 'assign_row')]
    # After the lesson's sixteen sentences, the symbols are the rows'.
    owner, _ = lesson_at_start
    table = owner._concept_allocator.symbol_table()
    store = owner._concept_allocator.layer(0)
    print(f'\nsymbols after the lesson: {len(table.made())}')
    assert table.made() == sorted(store._tensor_row_keys)
    # Every entry on a symbol is on a row's own symbol: a named concept's,
    # named by it; a ladder's rung's or a tied concept's, a pass-through of
    # that row alone, naming none.
    for row, column in store._index:
        thing = store.thing_of_column(column)
        if thing is not None and thing[0] == 'sym':
            symbol = thing[1]
            assert table.is_made(symbol) and store.thing_rows(thing)[0] == symbol
            if store.continuation(symbol):
                assert table.brought[symbol] == -1 and table.member_rows(symbol) == [symbol]
            else:
                assert table.brought[symbol] == owner.concept_id_at_row(symbol)


def test_71_a_checkpoint_keeps_the_coverage_and_makes_the_principals_from_the_rows():
    """A checkpoint's record of the table is its entries of coverage, each
    at its weight; the principals are the store's rows, made again from
    them. A record of the symbols made on demand is refused."""
    from Symbols import SymbolTable
    saved = SymbolTable(8)
    for row, concept in ((3, 40), (5, 41), (6, 42)):
        saved.principal(row, concept)
    saved.admit(3, 41, .25)
    saved.admit(5, 42, 0.)
    state = saved.state()
    assert state == dict(version=2, coverage=[(3, 41, .25), (5, 42, 0.)])
    table = SymbolTable(8)
    table.restore(state, {3: 40, 5: 41, 6: 42})
    assert table.made() == [3, 5, 6] and table.members(3) == [40, 41] and table.members(5) == [41, 42]
    torch.testing.assert_close(table.weights()[:table.pi.nnz], saved.weights()[:saved.pi.nnz])
    # A row that names no concept (a ladder's rung, a tied concept) is made
    # again as a pass-through of itself.
    table.restore(state, {3: 40, 5: 41, 6: 42, 7: -1})
    assert table.made() == [3, 5, 6, 7] and table.member_rows(7) == [7] and table.brought[7] == -1
    assert table.member_rows(3) == [3, 5] and table.members(3) == [40, 41]
    with pytest.raises(ValueError, match='unsupported symbol table checkpoint'):
        table.restore(dict(version=1, symbols=[(('name', 40), 40, (40,))]), {3: 40})


def test_71_an_ltm_reference_reads_back_the_named_concepts_own_row_never_a_tied_one():
    """LTM names a concept by its id (a reference of kind SYMBOL), read back
    as the row of ``('concept', id)``. A tied concept names none, so no
    reference reaches its row: a reference to the concept it extends reads
    back that concept's own row and symbol, not the row tied to it; a
    ladder's rung carries its ladder's concept, whose reference reads back
    the first row."""
    from test_cs_sparse_weights import _cs, _mint_row
    from Memory import LTM1, SYMBOL
    cs = _cs(nS=64, order=3)
    alloc = cs._concept_allocator
    store, table = alloc.layer(0), alloc.symbol_table()
    members = [_mint_row(cs, 0, 9000 + k) for k in range(9)]
    A = _mint_row(cs, 1, 9100)
    for member in members:
        store.state(A, store.column_of_row(member))
    B, = store.tied(A)
    rungs = [row for row in store._tensor_row_keys if store.continuation(row) and row != B]
    assert rungs and table.is_made(B) and all(table.is_made(row) for row in rungs)
    # The tied row names no concept: no name reads back to it.
    assert cs.concept_id_at_row(B) is None and table.brought[B] == -1
    assert B not in table.symbol_of.values()
    assert all(cs._concept_row_of(concept) not in [B, *rungs] for concept in alloc.concepts)
    with pytest.raises(ValueError, match='invalid tagged relation reference'):
        LTM1.reference((SYMBOL, table.brought[B]))
    # An LTM relation on A's concept reads back A's own row, the row whose
    # symbol it names.
    ltm = LTM1(16)
    ltm.add(9000, 9100)
    (level,) = ltm._effective_read_levels(cs)
    seats = ltm._effective_levels[1]
    print(dict(A=A, B=B, rungs=rungs, seats=seats))
    assert seats == {9000: members[0], 9100: A} and level.tolist() == [[1, members[0], A]]
    assert all(table.of(concept) == row and table.member_rows(row)[0] == row for concept, row in seats.items())
    # A rung's concept is its ladder's: its reference reads back the first
    # row. The rung of the tied row's ladder carries no concept.
    for row in rungs:
        concept = cs.concept_id_at_row(row)
        if store.ladder_origin(row) == B:
            assert concept is None
        else:
            assert concept is not None and cs._concept_row_of(concept) == store.ladder_origin(row)


def test_71_a_restore_makes_the_symbols_of_the_rungs_and_tied_concepts_from_the_store():
    """The store's table is made again from the store's rows: given the rows
    of its named concepts alone, it makes each rung's and each tied
    concept's symbol too, a pass-through of that row, and the columns read
    as they did."""
    from test_item14_wiring import _square, _concept, _full_class, _read_up
    store = _square()
    members = [_concept(store, 0, 100 + k) for k in range(9)]
    A = _full_class(store, members)
    B, = store.tied(A)
    table = store.symbol_table
    made, state = table.made(), table.state()
    assert made == sorted(store._tensor_row_keys) and B in made
    assert all(table.member_rows(row) == [row] for row in store._tensor_row_keys if store.continuation(row))
    before = _read_up(store, members, (1, 2))
    table.restore(state, store.symbol_rows())
    assert table.made() == made and table.brought[B] == -1 and table.member_rows(B) == [B]
    assert torch.equal(_read_up(store, members, (1, 2)), before)


# Rule 71: what a kind reads is a row of a Pi, a thing: above order zero, a
# symbol. The store's columns are the symbols' rows, with the bias and,
# with the unit delay, each concept one step back.

def _store_things(owner):
    """Every entry of the store as (reader row, thing, the sign of its
    weight: one at or above zero, minus one below)."""
    store = owner._concept_allocator.layer(0)
    signs = [] if store.values is None else [-1. if w < 0 else 1. for w in store.values.tolist()]
    return [(row, store.thing_of_column(column), signs[position])
            for position, (row, column) in enumerate(zip(store._rows, store._cols))]


def _stated_things(owner, row):
    """What ``row`` states. With one symbol for each column
    (``architecture.floatingSymbolsPerColumn``) its list also selects the
    symbols nearest it, which it does not state."""
    store = owner._concept_allocator.layer(0)
    return [store.thing_of_column(column) for column in store.stated_columns(row)]


def test_cert_a_a_column_of_the_store_is_a_symbol_the_bias_or_a_concept_one_step_back(lesson_at_start):
    """(a) The store's columns are a symbol for each concept row (symbol r
    for row r), then the bias, then, with the unit delay
    (``architecture.perceptDelay``), each symbol one step back, one for
    each row. No reader in bin/ decodes a column as a concept's row by
    arithmetic over the store's row count. Every row has its symbol from
    its making. After the lesson every entry of the store reads a symbol of
    a row, the bias, or a symbol one step back; none a basic percept."""
    import re
    pattern = re.compile(r'nOutput\s*\+\s*1|\(\s*n\s*\+\s*1\s*\)|_bias\s*\+\s*1')
    readers = ('Layers.py', 'Spaces.py', 'FieldProjection.py', 'CaseSelection.py', 'DefinitionFold.py')
    found = [(name, number, line.strip()) for name in readers
             for number, line in enumerate(Path('bin', name).read_text().splitlines(), 1)
             if pattern.search(line)]
    assert not found, found
    owner, _ = lesson_at_start
    store = owner._concept_allocator.layer(0)
    table = store.symbol_table
    delayed = bool(store.__dict__.get('_delayed_columns'))
    assert delayed == owner.percept_delay
    rows = store.nOutput if delayed else 0
    assert store.nInput == table.capacity + 1 + rows
    columns = [store.thing_of_column(column) for column in range(store.nInput)]
    assert columns == ([('sym', s) for s in range(table.capacity)] + [None]
                       + [('delayed', r) for r in range(rows)])
    assert table.capacity == store.nOutput
    concept_rows = {row: key[1] for key, row in store._tensor_rows.items() if key[0] == 'concept'}
    assert table.made() == sorted(store._tensor_row_keys)
    assert all(table.brought[row] == concept for row, concept in concept_rows.items())
    assert store.bias_column() == table.capacity
    assert all(store.column_of_thing(thing) == column for column, thing in enumerate(columns))
    entries = _store_things(owner)
    on_symbols = [thing for _, thing, _ in entries if thing is not None and thing[0] == 'sym']
    on_delayed = [thing for _, thing, _ in entries if thing is not None and thing[0] == 'delayed']
    on_bias = [thing for _, thing, _ in entries if thing is None]
    assert len(on_symbols) + len(on_delayed) + len(on_bias) == len(entries)
    assert all(table.is_made(thing[1]) for thing in on_symbols)
    assert all(0 <= thing[1] < rows for thing in on_delayed)
    print(f'\nthe lesson store: {len(entries)} entries, {len(on_symbols)} on symbols, '
          f'{len(on_delayed)} on concepts one step back, {len(on_bias)} on the bias; '
          f'symbols made {len(table.made())}')
    assert on_symbols


def test_cert_c_an_operator_class_reads_its_arguments_through_symbols(lesson_at_start):
    """(c) What an operator class states at its making reads its formal
    arguments, each through its own symbol, and the table holds a symbol
    for each row and no other. The formal arguments are the operator's
    signature, which bounds what it changes; it reads the conceptual
    activation, so the class may grow entries on other symbols
    (candidate growth, :func:`CandidateGrowth.sigma_step`). Those are
    counted and allowed.

    An entry stated at the making is one the class's own path stated: the
    seat's observation (:func:`ConceptHierarchy.observe_member`) records
    the argument as a ``('part', ('sym', argument))`` constituent of the
    class; candidate growth (:meth:`Spaces.ConceptualSpace.kind_entry`)
    states the pair alone and records none."""
    owner, _ = lesson_at_start
    alloc = owner._concept_allocator
    table = alloc.symbol_table()
    arguments = set(alloc.formal_arguments.values())
    operators = set(alloc.operator_concepts.values())
    entries = _store_things(owner)
    read_symbols = {thing[1] for _, thing, _ in entries if thing is not None}
    # What each class states (its other places are the nearest symbols).
    store = alloc.layer(0)
    by_class = [(concept, store.thing_of_column(column)) for concept in operators
                for column in store.stated_columns(owner._concept_row_of(concept))
                if store.thing_of_column(column) is not None]
    assert by_class
    made, grown = [], []
    for concept, thing in by_class:
        # Every entry, made or grown, is on its row's own symbol: a
        # pass-through of that row, whose concept (a rung's, its ladder's)
        # is the concept read.
        assert table.member_rows(thing[1]) == [thing[1]]
        members = [store.concept_of_row(member) for member in table.member_rows(thing[1])]
        assert members == [owner.concept_id_at_row(thing[1])]
        stated = ('part', ('sym', members[0])) in store.constituents(concept)
        (made if stated else grown).append((concept, thing, members[0]))
    # What a class states at its making reads its formal arguments alone.
    assert made
    for concept, thing, member in made:
        assert member in arguments, (concept, thing, member, store._tensor_row_keys.get(thing[1]),
                                     store._tensor_row_keys.get(store.ladder_origin(thing[1])))
    assert table.made() == sorted(alloc.layer(0)._tensor_row_keys)
    print(f'\noperator classes state {len(made)} entries at their making, on symbols over arguments; '
          f'{len(grown)} grown, on {sorted({m for _, _, m in grown})} '
          f'({sum(m in arguments for _, _, m in grown)} of them on arguments); '
          f'symbols {len(table.made())}, read by a kind {len(read_symbols)}')


def _small_space():
    """A space with concepts at orders zero, one, one, two and two."""
    from test_cs_sparse_weights import _cs, _mint_row
    cs = _cs(nS=16, order=3)
    store = cs._concept_allocator.layer(0)
    ids = [cs.new_concept() for _ in range(5)]
    rows = [_mint_row(cs, order, cid) for order, cid in zip((0, 1, 1, 2, 2), ids)]
    return cs, store, ids, rows


def test_cert_d_green_things_collect_from_the_order_below():
    """(d) One kind of order two states the symbol of an order-zero concept
    (Felix) and that of an order-one concept (cats); either evidenced is
    enough. Each order reads the order just below: Felix's column is raised
    to order one, a row whose slot's diagonal is Felix's symbol, and the
    kind reads that row. A symbol whose Pi covers concepts of two orders is
    refused; a concept of the kind's own order is read one step back."""
    cs, store, ids, rows = _small_space()
    felix, cats, _, green, other = rows
    weigh(cs, cs.add_concept_edge(green, felix), 1.)
    weigh(cs, cs.add_concept_edge(green, cats), 1.)
    table = store.symbol_table
    raised = store.ladder_rows_of(felix)[1]
    assert store.concept_of_row(raised) == ids[0] and cs.concept_id_at_row(raised) == ids[0]
    _, sigma, local = store.sigma_of(raised)
    assert sigma.inputs_read(local) == [felix] and sigma.diagonal(local) is not None
    assert set(_stated_things(cs, green)) == {('sym', raised), ('sym', cats)}
    assert (table.of(ids[0]), table.of(ids[1])) == (felix, cats)
    inventory = torch.tensor([raised, cats, green])

    def read(f, c):
        seats = torch.tensor([[[[f, 0.]]], [[[c, 0.]]], [[[0., 0.]]]])
        return float(cs._concept_rung_presence(seats, 2, 3, inventory_rows=inventory)[0, 0, 0, 0])
    assert read(.8, 0.) > .5 and read(0., .8) > .5 and read(0., 0.) == 0.
    # A list: the two members' values are summed.
    assert read(.8, .8) == pytest.approx(math.tanh(1.6))
    # A concept of the kind's own order: its symbol one step back.
    weigh(cs, cs.add_concept_edge(green, other), 1.)
    assert (green, store.delayed_column(other)) in store._index
    assert ('sym', other) not in {thing for row, thing, _ in _store_things(cs) if row == green}
    table.admit(felix, ids[1], 1.)
    with pytest.raises(ValueError, match='concepts of one order'):
        weigh(cs, cs.add_thing_edge(green, ('sym', felix)), 1.)
    # Felix's rung at order one has its symbol with the rows.
    assert table.made() == sorted(rows + [raised])


def test_cert_e_a_symbol_of_two_constituents_reads_their_product_once():
    """(e) A symbol whose Pi covers a second concept at one reads their
    product on each lane, by the Pi's fold, the product (the symbols' Pi is
    a SparsePiLDU, the basic percepts' class); a kind that reads the
    symbol reads it once."""
    from Layers import SparsePiLDU, thing_lanes
    cs, store, ids, rows = _small_space()
    table = store.symbol_table
    assert isinstance(table.pi, SparsePiLDU)
    symbol = rows[1]
    table.admit(symbol, ids[2], 1.)
    kind = rows[3]
    weigh(cs, cs.add_thing_edge(kind, ('sym', symbol)), 1.)
    assert _stated_things(cs, kind) == [('sym', symbol)]
    assert [thing for row, thing, _ in _store_things(cs) if row == kind].count(('sym', symbol)) == 1
    lanes = torch.tensor([[[.5, .2]], [[.8, .5]]])
    torch.testing.assert_close(table.read(lanes, ids[1:3], [symbol])[0, 0], torch.tensor([.4, .1]))
    view = store.bind(torch.tensor(rows[1:4]))
    seats = torch.tensor([[[.5, .2]], [[.8, .5]], [[0., 0.]]])
    torch.testing.assert_close(thing_lanes(view, seats)[0, 0], torch.tensor([.4, .1]))
    assert view._things.count(('sym', symbol)) == 1


def test_cert_f_nothing_is_one_to_one():
    """(f) A symbol read by two kinds, a kind reading many symbols, a
    concept in two symbols."""
    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, small = rows
    for kind in (green, small):
        weigh(cs, cs.add_concept_edge(kind, cats), 1.)
    weigh(cs, cs.add_concept_edge(green, dogs), 1.)
    weigh(cs, cs.add_concept_edge(green, word), 1.)
    entries = _store_things(cs)
    symbol = store.symbol_table.of(ids[1])
    assert {row for row, thing, _ in entries if thing == ('sym', symbol)} == {green, small}
    assert len({thing for row, thing, _ in entries if row == green}) == 3
    # A concept's symbol is its row's; a concept is in a second symbol
    # whose Pi covers it.
    assert symbol == cats
    store.symbol_table.admit(dogs, ids[1], .5)
    assert set(store.symbol_table.reading(ids[1])) == {symbol, dogs}


def test_cert_8_an_old_store_is_refused_with_the_reason():
    """A checkpoint whose store is not one Sigma for each order (here one
    that joined its inputs by the least and the greatest) is refused, and
    the refusal says why."""
    from types import SimpleNamespace
    from Models import BaseModel
    cs, store, ids, rows = _small_space()
    old = {'next_id': 100, 'layers': {0: {
        'nInput': 2 * (store._room + 1), 'nOutput': store.nOutput, 'constituents': {},
        'tensor_rows': {}, 'row_next': {}, 'rows': [rows[3]], 'cols': [0], 'columns': 'symbols',
        'symbols': store._room, 'init_vals': [.5], 'values': torch.tensor([.5])}}}
    with pytest.raises(ValueError, match='teach the model again'):
        BaseModel._restore_allocator_extras(SimpleNamespace(), cs, old)


# Certificates 4, 13 and 23 (d) above order zero: the symbols' Pi gives
# each symbol two lanes, the Not its value and not-value, and the store's
# Sigma reads one option for each entry, with weights at zero or above.

def _member_lanes(cs, rows, member, lanes):
    seats = torch.zeros(len(rows), 1, 1, 2)
    seats[rows.index(member), 0, 0] = torch.tensor(lanes)
    return seats


def test_cert_4_the_next_sigma_reads_one_combined_input_for_each_symbol():
    """Certificate 4: the kind reads one input for its symbol, for less
    against (.7 - .2), by its weight, through tanh; the bound view has one
    column for each symbol and the bias."""
    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, _ = rows
    weigh(cs, cs.add_concept_edge(cats, word), 2.)
    inventory = [word, cats]
    view = store.bind(torch.tensor(inventory))
    assert view.nInput == len(view._things) + 1 == 2
    value = cs._concept_rung_presence(_member_lanes(cs, inventory, word, (.7, .2)), 1, 2,
                                      inventory_rows=torch.tensor(inventory))[0, 0, 0]
    print(f'\ncertificate 4: member (.7, .2), weight 2: kind {value.tolist()}')
    torch.testing.assert_close(value, torch.tensor([math.tanh(2 * .5), 0.]))
    assert all(store.symbol_table.members(t[1]) for t in view._things)


def test_batched_sigma_preserves_the_bound_field_and_its_gradients():
    """Each order's own Sigma (:meth:`Layers.SelectedSigma.forward`) reads
    every page from its own seats as the bound store of that page reads it,
    with the same gradients on the field and the entries."""
    from Layers import signed_lanes, sigma_read, thing_values

    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, other = rows
    weigh(cs, cs.add_concept_edge(cats, word), .5, negated=True)
    # The symbol of cats covers dogs at one: the product of the two.
    store.symbol_table.admit(cats, ids[2], 1.)
    write_entry(store, green, cats, .7)
    write_entry(store, other, store.bias_column(), .4)
    for pages in ([[word, cats, dogs, green, other], [cats, word, word, green, -1]],
                  [[other, -1]], [[word, -1]]):
        addresses = torch.tensor(pages).T.contiguous()
        size, batch = addresses.shape
        field = torch.linspace(.1, .9, size * batch * 4).reshape(size, batch, 2, 2).requires_grad_()
        read = cs._concept_rung_presence(field, 0, size, inventory_rows=addresses)
        reference = []
        for b, row in enumerate(pages):
            bound = store.bind(row)
            values = thing_values(bound, field[:, b])
            reference.append(signed_lanes(sigma_read(bound, values)))
        expected = torch.stack(reference, dim=1)
        torch.testing.assert_close(read, expected)
        inputs = (field, *store_parameters(store))
        def gradients(result):
            if not result.requires_grad:
                return (None,) * len(inputs)
            return torch.autograd.grad(result.sum(), inputs, allow_unused=True)
        if read.requires_grad or expected.requires_grad:
            before, after = gradients(expected), gradients(read)
            for left, right in zip(before, after, strict=True):
                if left is None and right is None:
                    continue
                if left is None:
                    left = torch.zeros_like(right)
                if right is None:
                    right = torch.zeros_like(left)
                torch.testing.assert_close(left, right)


def test_the_read_above_order_zero_goes_through_each_orders_sigma(monkeypatch):
    """The way up above order zero is each order's own Sigma, called once
    on every read for each order that holds an entry; an order with none
    is not called."""
    cs, store, _, (word, cats, dogs, _, _) = _small_space()
    weigh(cs, cs.add_concept_edge(cats, word), .5)
    seen = []
    forward = SelectedSigma.forward
    def observe(self, *args, **kwargs):
        seen.append(self)
        return forward(self, *args, **kwargs)
    monkeypatch.setattr(SelectedSigma, 'forward', observe)
    inventory = [word, cats]
    cs._concept_rung_presence(_member_lanes(cs, inventory, word, (.7, .2)), 1, 2,
                              inventory_rows=torch.tensor(inventory))
    assert seen == [sigma for sigma in store.orders if sigma.nnz] and len(seen) >= 1


def test_cert_23d_above_order_zero_a_symbol_read_by_a_weight_below_zero_reads_its_pair_denied(monkeypatch):
    """Certificate 23 (d): above order zero a kind reads a symbol's pair as
    one signed value, for less against, by a signed weight: at -1 (written
    by hand) it is denied, and a kind of presence and one of absence over
    one owner (each through a floating symbol of its own) are each other's
    opposite. The floating-owner scheme
    (``architecture.floatingSymbolsPerColumn`` above one) gives each kind
    its own symbol; at one, the default, the two kinds would read one
    symbol, whose slot one of them holds."""
    import test_cs_sparse_weights
    populate = test_cs_sparse_weights._populate_test_config

    def floating(*args, **kwargs):
        from util import TheXMLConfig
        result = populate(*args, **kwargs)
        TheXMLConfig.set('architecture.floatingSymbolsPerColumn', 4)
        return result
    monkeypatch.setattr(test_cs_sparse_weights, '_populate_test_config', floating)
    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, _ = rows
    weigh(cs, cs.add_concept_edge(cats, word), 1., negated=True)
    weigh(cs, cs.add_concept_edge(dogs, word), 1.)
    # Each reads only what it states.
    only_stated(store, cats, dogs)
    assert cs.concept_weights(cats) == [(word, -1.)] and cs.concept_weights(dogs) == [(word, 1.)]
    denied = {(concept, input) for _, concept, input, _ in store.denials()}
    assert all((store._rows[at], store._cols[at]) in denied for at in cs.concept_entries(cats, word))
    assert not any((store._rows[at], store._cols[at]) in denied for at in cs.concept_entries(dogs, word))
    inventory = [word, cats, dogs]
    read = cs._concept_rung_presence(_member_lanes(cs, inventory, word, (.7, .2)), 1, 3,
                                     inventory_rows=torch.tensor(inventory))[:, 0, 0]
    print(f'\ncertificate 23 (d): member (.7, .2): absence {read[0].tolist()}, presence {read[1].tolist()}')
    torch.testing.assert_close(read[0], torch.tensor([0., math.tanh(.5)]))
    torch.testing.assert_close(read[0], read[1].flip(-1))


def test_cert_6_the_symbols_leg_carries_each_symbols_two_lanes_and_no_code():
    """Certificate 6, its first clause over the leg: the symbolic leg is
    the two lanes of each seated concept's own symbol, read by a concept
    above it or not (:meth:`Layers.ConceptStore.seated_symbols`), the
    product of its members' (here one member at (.7, .2)), and nothing
    else: no code, place or time of a concept, and no concept's identity.
    The gradient reaches the concept field."""
    from types import SimpleNamespace
    import Language
    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, _ = rows
    weigh(cs, cs.add_concept_edge(cats, word), 2.)
    inventory = torch.tensor([word, cats])
    field = _member_lanes(cs, [word, cats], word, (.7, .2)).requires_grad_()
    carrier = SimpleNamespace(_concept_activations=field, _concept_inventory_rows=inventory)
    ss = SimpleNamespace(conceptualSpace=cs,
                         _publish_symbol_snapshot=lambda event, **_kw: SimpleNamespace(event=event))
    leg = Language.SymbolSpace.forward_concept_to_symbol(ss, carrier)
    view = store.seated_symbols(inventory)
    print(f'\ncertificate 6: leg {tuple(leg.event.shape)}, lanes {leg.event[0].tolist()}, '
          f'symbols {leg._symbol_ids.tolist()}')
    assert leg.event.shape == (1, len(view._things), 2) == (1, 2, 2)
    assert leg._symbol_ids.tolist() == [[thing[1] for thing in view._things]]
    # The word's symbol (symbol r is row r's) carries its member's lanes.
    at = [thing[1] for thing in view._things].index(word)
    torch.testing.assert_close(leg.event[0, at], torch.tensor([.7, .2]))
    assert set(vars(leg)) == {'event', '_symbol_ids'}
    leg.event[..., 0].sum().backward()
    assert float(field.grad[0, 0, 0, 0]) == 1.


# Certificate 18: a word and its object read each other (rule 20; Alec,
# 2026-11-30 and 2026-12-01): no blank object and no meta concept.

def _word_space():
    from test_cs_sparse_weights import _cs
    from nomination_fixtures import recurrent_word
    cs = _cs(nS=64, order=3)
    word = recurrent_word(cs.interpret, [7], [1], form='felix')
    return cs, word


def test_cert_18_a_word_with_no_object_reads_none_and_reading_makes_nothing():
    cs, word = _word_space()
    alloc = cs._concept_allocator
    assert cs.interpret.no_object(word) and not cs.definitions.objects(word)
    concepts, rows, relations = set(alloc.concepts), dict(alloc.layer()._tensor_rows), len(alloc.parts)
    assert cs.interpret.reading(word) == (None, None, None)
    assert cs.interpret.forward(word) is None and cs.interpret.referent(word) is None
    objects, seats, orders = cs.interpret.sentence_objects(torch.tensor([[word, -1]]))
    assert objects.tolist() == seats.tolist() == orders.tolist() == [[-1, -1]]
    assert (set(alloc.concepts), dict(alloc.layer()._tensor_rows), len(alloc.parts)) == (concepts, rows, relations)
    assert cs.interpret.no_object(word)
    # interpret reads words only.
    other = cs.new_concept(order=0)
    cs._csw_concept_row(0, other)
    with pytest.raises(ValueError, match='words only'):
        cs.interpret.forward(other)


def test_cert_18_a_word_and_its_object_read_each_other_through_their_columns():
    cs, word = _word_space()
    alloc = cs._concept_allocator
    store = alloc.layer(0)
    obj = cs.new_concept(order=0)
    cs._csw_concept_row(0, obj)
    rows = cs._concept_row_of(word), cs._concept_row_of(obj)
    assert store.mutual(rows[0]) == () and cs.interpret.forward(word) is None
    concepts = set(alloc.concepts)
    assert cs.interpret.define(word, obj)
    # Each column is raised one order, and its row there reads its own row
    # (its slot's diagonal) and the other's: from the word to the object and
    # back. No concept is made over the two, and each keeps order zero.
    raised = [store.ladders()[row][1] for row in rows]
    assert [store.row_order(row) for row in raised] == [1, 1]
    for row in raised:
        assert sorted(store.pass_through_row(col) for col in store.stated_columns(row)) == sorted(rows)
    assert store.mutual(rows[0]) == (rows[1],) and store.mutual(rows[1]) == (rows[0],)
    assert set(alloc.concepts) == concepts
    assert [cs._concept_source_order(cid) for cid in (word, obj)] == [0, 0]
    # interpret finds the one from the other.
    assert cs.interpret.forward(word) == obj and cs.interpret.referent(word) == obj
    assert cs.interpret.reading(word) == (obj, rows[1], 0)
    assert cs.definitions.words(obj) == (word,) and cs.interpret.reverse(obj) == word
    objects, seats, _ = cs.interpret.sentence_objects(torch.tensor([[word]]))
    assert objects.tolist() == [[obj]] and seats.tolist() == [[rows[1]]]
    # Stating it again makes nothing new.
    entries, held = store.nnz, dict(store._tensor_rows)
    assert cs.interpret.define(word, obj)
    assert (store.nnz, dict(store._tensor_rows)) == (entries, held)


# Step 12: how MTM makes a symbol and a concept from a statement (rule 10).

def test_the_symbol_of_a_concept_is_its_rows():
    cs, store, ids, rows = _small_space()
    table = cs._concept_allocator.symbol_table()
    felix, cats = ids[1], ids[2]                     # two concepts of order one
    assert table.of(felix) == rows[1] and table.members(rows[1]) == [felix]
    assert table.of(cats) == rows[2] and table.reading(felix) == [rows[1]]


def test_same_thing_is_two_entries_one_step_back_and_each_keeps_its_order():
    """"Felix is my cat": each concept contains the other, the row of each
    on the other's symbol one step back; neither entry gives an order, so
    the pair is no cycle. Two of different orders, or of order zero, make
    nothing."""
    from ConceptSpread import definition_depth
    cs, store, ids, rows = _small_space()
    alloc = cs._concept_allocator
    felix, cat = ids[1], ids[2]
    orders = alloc.order_of(felix), alloc.order_of(cat)
    entries = cs.same_thing(felix, cat)
    assert entries is not None and len(entries) == 2
    assert (rows[1], store.delayed_column(rows[2])) in store._index
    assert (rows[2], store.delayed_column(rows[1])) in store._index
    # Stating it again, either way round, makes nothing new.
    count = len(store._index)
    assert sorted(cs.same_thing(cat, felix)) == sorted(entries) and len(store._index) == count
    assert cs.same_thing(ids[0], felix) is None
    assert (alloc.order_of(felix), alloc.order_of(cat)) == orders
    assert (cs._row_order(rows[1]), cs._row_order(rows[2])) == (1, 1)
    depth = definition_depth(store, store.nOutput, store.inventory_indices(store.nOutput, torch.device('cpu')))
    print(dict(depth=depth))
    # Each is seated from the other's activity at the look before.
    assert cs.reads_concept(rows[1], rows[2]) and cs.reads_concept(rows[2], rows[1])


def test_kind_entry_and_the_fit_of_a_concept():
    cs, store, ids, rows = _small_space()
    table = cs._concept_allocator.symbol_table()
    felix, ciao, kind, other = ids[1], ids[2], ids[3], ids[4]
    # "Felix is a cat", "Ciao is a cat": the kind's entries on its members'
    # own symbols.
    assert cs.kind_entry(kind, felix) == rows[3] and cs.kind_entry(kind, ciao) == rows[3]
    count = len(store._index)
    assert cs.kind_entry(kind, felix) == rows[3] and len(store._index) == count
    assert cs.reads_concept(rows[3], rows[1]) and cs.reads_concept(rows[3], rows[2])
    assert cs.kind_entry(felix, kind) is None        # not of a lower level
    # A concept fits when its entries read the same symbols: the kind over
    # Felix and Ciao fits them, and nothing fits Felix alone.
    assert cs.concept_fit([felix, ciao], 2) == kind and cs.concept_fit([ciao, felix], 2) == kind
    assert cs.concept_fit([felix], 2) is None and cs.concept_fit([felix, ciao], 1) is None
    cs.kind_entry(other, felix)
    assert cs.concept_fit([felix], 2) == other
    # A member no concept reads has no fit.
    assert cs.concept_fit([ids[0]], 1) is None


# Item 1.4, plan 9.17.7: the Pi read by its weights; containment within an
# order read one step back; a concept of order zero over two modalities.

def _covered_read(cs, store, rows, weight):
    """Green's value through the symbol of cats, which covers dogs at
    ``weight``, and the field it read (with its gradient)."""
    word, cats, dogs, green, _ = rows
    inventory = [cats, dogs, green]
    field = torch.zeros(3, 1, 1, 2)
    field[0, 0, 0] = torch.tensor([.8, .1])
    field[1, 0, 0] = torch.tensor([.5, .2])
    field.requires_grad_()
    table = store.symbol_table
    entry = table.pi.find(cats, dogs)
    with torch.no_grad():
        table.pi.set_w(entry, weight)
    value = cs._concept_rung_presence(field, 2, 3, inventory_rows=torch.tensor(inventory))[0, 0, 0]
    return value, field, entry


def test_the_weighted_read_is_the_plain_product_at_weights_of_one_and_learns_another():
    """A symbol's lanes are the product of its members' lanes, each raised
    to its weight in the Pi: at one, the plain product (.8 * .5, .1 * .2);
    at a half, the covered concept's lanes to the power of a half. The
    weight of an entry of coverage has a gradient; the principal's is one
    and is not learned."""
    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, _ = rows
    table = store.symbol_table
    table.admit(cats, ids[2], 1.)
    weigh(cs, cs.add_concept_edge(green, cats), 1.)
    # Green reads only what it states.
    only_stated(store, green)
    plain = NotLayer.difference(torch.tensor([.8 * .5, .1 * .2]))
    at_one, _, entry = _covered_read(cs, store, rows, 1.)
    torch.testing.assert_close(at_one[0], torch.tanh(plain), rtol=0, atol=1e-6)
    at_zero, _, _ = _covered_read(cs, store, rows, 0.)
    torch.testing.assert_close(at_zero[0], torch.tanh(NotLayer.difference(torch.tensor([.8, .1]))), rtol=0, atol=1e-6)
    at_half, field, _ = _covered_read(cs, store, rows, .5)
    half = NotLayer.difference(torch.tensor([.8 * .5 ** .5, .1 * .2 ** .5]))
    torch.testing.assert_close(at_half[0], torch.tanh(half), rtol=0, atol=1e-6)
    assert float(at_half[0]) != pytest.approx(float(at_one[0]))
    table.pi.value.grad = None
    at_half[0].backward()
    grad = table.pi.value.grad
    principal = table.pi.find(cats, cats)
    print(dict(one=at_one.tolist(), zero=at_zero.tolist(), half=at_half.tolist(),
               coverage_grad=float(grad[entry]), principal_grad=float(grad[principal])))
    assert float(grad[entry]) != 0. and float(grad[principal]) == 0.
    assert float(field.grad[1, 0, 0].abs().sum()) > 0
    # The Pi is a module of the store: its weights are parameters, saved.
    assert any(p is table.pi.value for p in store.parameters())


def test_a_kind_reads_its_members_own_symbol_to_the_field_it_read_before():
    """The kind on green reads cats through the symbol of cats' row: one
    member at one, whose lanes are cats' own, so the field is the Sigma of
    cats' lanes, as it was through a symbol made for the kind."""
    cs, store, ids, rows = _small_space()
    word, cats, dogs, green, _ = rows
    weigh(cs, cs.add_concept_edge(green, cats), 2.)
    assert (green, store.column_of_thing(('sym', cats))) in store._index
    inventory = [cats, green]
    value = cs._concept_rung_presence(_member_lanes(cs, inventory, cats, (.7, .2)), 1, 2,
                                      inventory_rows=torch.tensor(inventory))[0, 0, 0]
    torch.testing.assert_close(value, torch.tensor([math.tanh(2 * .5), 0.]))


def test_two_concepts_of_one_order_contain_each_other_one_step_back(monkeypatch):
    """``a`` and ``b``, of order one, each hold an entry on the other one
    step back; ``a`` reads ``x`` now. Both keep their order, and the pair is
    no cycle of the definitions. Three openings, ``x``, ``y``, ``y``: at the
    first ``a`` is found from ``x``; at the second ``b`` is seated from
    ``a``'s activity at the opening before; at the third ``a`` is seated
    from ``b``'s."""
    from basic_fixtures import feature, with_own_codes
    from order_fixtures import force_order
    from test_cs_sparse_weights import _cs
    from test_item14_unit_delay import _keyed
    from ConceptSpread import definition_depth
    _keyed(monkeypatch)
    cs = with_own_codes(_cs(nS=64, order=2), (100, 101))
    concepts, rows = {}, {}
    for name, order, code in (('x', 0, 100), ('y', 0, 101), ('a', 1, None), ('b', 1, None)):
        cid = cs.new_concept()
        force_order(cs, cid, order)
        concepts[name], rows[name] = cid, cs._csw_concept_row(order, cid)
        if code is not None:
            feature(cs, rows[name], 'ps', code, size=1.0)
    store = cs._concept_allocator.layer(0)
    weigh(cs, cs.add_concept_edge(rows['a'], rows['x']), 1.)
    # Containment within an order: each on the other one step back.
    assert cs.things_reading(rows['a'], rows['b']) == (('delayed', rows['b']),)
    weigh(cs, cs.add_concept_edge(rows['a'], rows['b']), 1.)
    weigh(cs, cs.add_concept_edge(rows['b'], rows['a']), 1.)
    # The wiring fills each list past its stated inputs with the nearest
    # admitted ones at the random start (b reads x so); these read the
    # stated entries alone.
    only_stated(store, rows['a'], rows['b'])
    assert (rows['a'], store.delayed_column(rows['b'])) in store._index
    assert (rows['b'], store.delayed_column(rows['a'])) in store._index
    alloc = cs._concept_allocator
    assert (alloc.order_of(concepts['a']), alloc.order_of(concepts['b'])) == (1, 1)
    assert (cs._row_order(rows['a']), cs._row_order(rows['b'])) == (1, 1)
    definition_depth(store, store.nOutput, store.inventory_indices(store.nOutput, torch.device('cpu')))
    extent = torch.tensor([[[0, 1]]])

    def opening(code):
        a0 = cs.cs_read_memberships((torch.tensor([[code]]), extent, None, torch.tensor([[65]]), extent), extent)
        field = cs.cs_forward_content(a0, publish=True)
        read = {}
        for name in ('a', 'b'):
            seat = (cs._cs_field_concept_ids == concepts[name]).nonzero().flatten().tolist()
            read[name] = round(float(field[seat[0], 0, 0, 0].detach()), 4) if seat else None
        return read
    cs.clear_delay()
    steps = [opening(code) for code in (100, 101, 101)]
    print(dict(rows=rows, steps=steps))
    assert steps[0]['a'] > 0 and not steps[0]['b']
    assert steps[1]['b'] > 0 and not steps[1]['a']
    assert steps[2]['a'] > 0


def test_a_concept_of_order_zero_holds_a_words_percept_and_an_intensitys(tmp_path, monkeypatch):
    """A concept of order zero may combine basic percepts of two
    modalities: the word ``two``'s concept is given the intensity 2's
    basic percept too, one row of the order-zero Sigma over both; it stays
    of order zero, and either percept alone gives it evidence."""
    from test_item16_naming import naming_model, word_of, value_of
    from test_item16_scene_field import known
    model = naming_model(tmp_path, monkeypatch)
    try:
        known(model, [dict(text='two', scene=None)])
        known(model, [dict(text='', scene=[[3, 2, 0, 50]])])
        owner = model._concept_owner()
        basic = owner.basic_percepts
        word, intensity = word_of(model, 'two'), value_of(model, 50)
        assert None not in (word, intensity)
        row = owner._concept_row_of(word)
        held = owner.concept_percepts(owner._concept_row_of(intensity))
        value = next(p for p in held if basic.is_value(p))
        text = [p for p in owner.concept_percepts(row) if not basic.is_value(p)]
        assert text
        # The concept reads every row (the order-zero Sigma is full); the
        # sizes on its two rows are given by hand: each begins at random.
        from order_fixtures import sized_feature
        sized_feature(owner, row, 'bp', value, 1.)
        sized_feature(owner, row, 'bp', text[0], 1.)
        # This fixture specifies a unit effective weight on each positive
        # read. Training may also have put weight on its common lane, which
        # the pivotless signed read subtracts from the stated positive size.
        sigma = owner.order_zero
        with torch.no_grad():
            for percept in (value, text[0]):
                sigma.common[sigma.find(row, percept), 0] = 0.
        print(dict(word=word, intensity=intensity, row=row, text=text, value=value))
        assert owner.order_zero.entry([row, row], [value, text[0]]).tolist() == [1., 1.]
        assert owner._row_order(row) == 0 and owner._concept_allocator.order_of(word) == 0
        sigma = owner.order_zero
        inputs = [text[0], value]
        assert all(sigma.find(row, percept) is not None for percept in inputs)
        for lit in inputs:
            # Order zero reads each basic percept's presence, with no Not.
            presence = torch.tensor([1. if percept == lit else 0. for percept in inputs])
            read = sigma(presence, inputs, [row])
            assert float(read[0]) > 0, (lit, read)
    finally:
        model.End()
