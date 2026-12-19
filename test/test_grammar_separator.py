"""A mixing grammar reads objects; a delimiter the cut learned is perceived, pushed as a leaf, and said again."""
import inspect
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize('unadmitted', [False, True])
@pytest.mark.parametrize('trailing', [False, True])
@pytest.mark.usefixtures('serial_loop')
def test_mixing_delimiter_is_perceived_pushed_and_said_again(monkeypatch, unadmitted, trailing):
    import Models
    import util
    from Memory import ShortTermMemory
    from test_mm_xor import _fresh_model
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    def eager_while(condition, body, values):
        while bool(condition(*values)):
            values = body(*values)
        return values
    monkeypatch.setattr(torch, 'while_loop', eager_while)
    from taught_cut import install, taught_cut
    cut = taught_cut()
    model, _, data = _fresh_model(str(Path(Models.__file__).resolve().parents[1] / 'data/XOR_grammar.xml'))
    install(model, cut)
    # The loop of looks lets attention choose the order of the units; the
    # pushes below are checked in source order, so that order is supplied,
    # the delimiters named in it as the words are. A delimiter read is said
    # again after the unit it follows where the tree's constituents stand
    # in source order (``ParseForest._joined``).
    from reading_fixtures import UnitOrder, push_where_offered
    monkeypatch.setattr(model, '_attention_supplied_reading', UnitOrder(), raising=False)
    push_where_offered(model, monkeypatch)
    # Learned legality (item 1.2) leaves the untaught chooser free to take an
    # operator that cannot run, round after round: no look is made.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    # This separator fixture supplies the same binary form operation to
    # composition and its fixed inverse below. An arbitrary fresh unary
    # can erase a word before the separator boundary is exercised.
    layer = model.languageSpace._tree_layer(2)
    binary_scores = layer.chooser.score_binary
    unary_scores = layer.chooser.score_unary
    compose_names = [rule.method_name for rule in model.languageSpace._compose_binary_rules]
    def compose_binary(*args, **kwargs):
        stop, scores = binary_scores(*args, **kwargs)
        bias = scores.new_full((layer.r_reduce,), -1e6)
        bias[compose_names.index('conjunction')] = 1e6
        return stop, scores + bias
    def compose_unary(*args, **kwargs):
        stop, scores = unary_scores(*args, **kwargs)
        if kwargs.get('op_offset') == layer.r_reduce + layer.r_apply:
            return stop, scores  # attention keeps its own policy
        return stop, scores - 1e6
    monkeypatch.setattr(layer.chooser, 'score_binary', compose_binary)
    monkeypatch.setattr(layer.chooser, 'score_unary', compose_unary)
    if unadmitted:
        stage = model._stage_reading_grammar_references
        def without_first_identity(*args):
            stage(*args)
            model.inputSpace._ar_grammar_object_rows[:, 0] = -1
        monkeypatch.setattr(model, '_stage_reading_grammar_references', without_first_identity)
    # Independent generation has no compose stamp to replay. Fix one legal
    # inverse then STOP so this separator proof still checks two emitted words.
    walk = model._output_generate_walk
    def two_words(*args, **kwargs):
        language = model.languageSpace
        policy = language.generate_policy_logits
        count = [0]
        choice = list(language._generate_binary_names).index('conjunction')
        def logits(top,features=None):
            value = top.new_full((top.shape[0], language._generate_choices), -1000.)
            value[:, choice if count[0] == 0 else -1] = 0.
            count[0] += 1
            return value
        language.generate_policy_logits = logits
        try:
            return walk(*args, **kwargs)
        finally:
            language.generate_policy_logits = policy
    monkeypatch.setattr(model, '_output_generate_walk', two_words)
    pushes, readings, targets = [], [], []
    push = ShortTermMemory.functional_push_step_masked
    def observed_push(*args):
        frame = inspect.currentframe().f_back
        # A word is pushed by the round's lexical_leaf (45ba7fd9b8); the
        # round's own locals are its caller's.
        index = frame.f_locals.get('index') if frame.f_code.co_name == 'lexical_leaf' else None
        frame = frame.f_back if frame.f_code.co_name == 'lexical_leaf' else frame
        # The loop calls its arrival at every round, its gate naming the
        # rows a word arrives in (no host read decides whether to call it):
        # a call whose gate opens no row is a round at which nothing
        # arrived, not a position reaching the word brick. A rule's round
        # (a column given) deposits no word and is not the close. An
        # arrival names its word in each row.
        # Rows close at their own rounds, so the close is a flag for each row.
        gate = args[2].detach().reshape(-1).clone()
        closing = frame.f_locals.get('at_close')
        closing = torch.as_tensor(False if closing is None else closing).detach().reshape(-1).bool().expand_as(gate).clone()
        if (frame.f_code.co_name == 'stage_cs_lang' and frame.f_locals.get('round_column') is None
                and bool((closing | gate).any())):
            pushes.append(((frame.f_locals['index'] if index is None else index).detach().reshape(-1).expand_as(gate).clone(), gate, closing))
        return push(*args)
    monkeypatch.setattr(ShortTermMemory, 'functional_push_step_masked', staticmethod(observed_push))
    commit = model._commit_sentence
    def observed_commit(state, sid, active, *rest):
        readings.append(model.reconstruct_grammar_sentence(state, sid, active))
        return commit(state, sid, active, *rest)
    monkeypatch.setattr(model, '_commit_sentence', observed_commit)
    import SentenceField
    charge = SentenceField.charge
    def observed_charge(model, errors, name, carrier, field, active, **kw):
        wanted = charge(model, errors, name, carrier, field, active, **kw)
        targets.append((field.where.detach().clone(), wanted.detach().ne(0).any(-1)))
        return wanted
    monkeypatch.setattr(SentenceField, 'charge', observed_charge)
    try:
        texts = ['hello world', 'hello there', 'loving world', 'loving there']
        if trailing:
            texts = [text + ' ' for text in texts]
        # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
        from nomination_fixtures import nominated_forms
        nominated_forms(model, texts)
        with torch.no_grad():
            model(model.inputSpace.prepInput(texts))
        isp = model.inputSpace
        assert isp._word_active_mask[:, :3].tolist() == [[True, True, True]] * 4
        assert isp._word_active_mask.sum(-1).tolist() == [4 if trailing else 3] * 4
        assert model.where_registry.slices['text'][1] == (
            max(model.inputSpace.data.inputLength,
                int(model.perceptualSpace.outputShape[0]) * model.serial_residual_part_capacity))
        assert torch.equal(isp._ar_embedded[:, 1], isp._ar_embedded_N[:, 1])
        assert bool(isp._ar_embedded[:, 1].abs().any())
        assert targets
        stem = model.perceptualSpace._forward_input
        # The delimiters are the units the cut stands alone: here the unit
        # between the two words, and a trailing one where it was read.
        delimiters = stem['unit_delimiters']
        assert delimiters[:, :3].tolist() == [[False, True, False]] * 4
        assert delimiters.sum(-1).tolist() == [2 if trailing else 1] * 4
        for b in range(4):
            source = texts[b].encode()
            units = stem['unit_spans'][b]
            lo, hi = units[1].tolist()
            assert bytes(isp._ar_target_word_bytes[b, 1][isp._ar_target_word_mask[b, 1]].tolist()) == source[lo:hi]
            brackets, native = targets[-1]
            extents = brackets[b][brackets[b, :, 1] > brackets[b, :, 0]]
            # A delimiter is read with its place, so the opening's error
            # reads it as it reads the words: every unit read is charged.
            read = [source[int(lo):int(hi)] for lo, hi in units.tolist() if hi > lo]
            assert [source[int(lo):int(hi)] for lo, hi in extents] == read
            for (lo, hi), stands in zip(units.tolist(), delimiters[b].tolist()):
                if stands:
                    assert native[b, int(lo):int(hi)].any()
        # A position reaches the word brick when it is looked at, and
        # every unit is: in each row the delimiter is pushed as a leaf
        # between the two words, and a trailing one after them, each row at
        # its own round (a rule's round stands between two of a row's
        # arrivals where the row took one). The sentence then closes with
        # its own step, which deposits nothing.
        count = 4 if trailing else 3
        arrivals = [[] for _ in texts]
        for index, gate, closing in pushes:
            for b in (gate & ~closing).nonzero().flatten().tolist():
                arrivals[b].append(int(index[b]))
        assert arrivals == [list(range(count))] * 4
        assert torch.stack([closing for *_, closing in pushes]).any(0).tolist() == [True]*4
        assert not any(bool((gate & closing).any()) for _, gate, closing in pushes)
        reading = model._attention_words
        assert reading.accepted[:, :count].all()
        assert isp._ar_grammar_leaf_mask[:, :count].all()
        assert len(readings) == 1
        decoded, unavailable = readings[0]
        # The two words come back in order, the delimiter read between them
        # said again between them, and one read after the last after it.
        for b, text in enumerate(decoded):
            assert text == texts[b], (text, texts[b])
        assert not bool(unavailable.any())
        from PrependedSymbols import word_view
        torch.testing.assert_close(model._word_symbol_concept_ids(), word_view(isp, 'concept_ids'))
        assert (model._word_symbol_concept_ids()[:, :3] >= 0).tolist() == [[True, False, True]] * 4
    finally:
        model.End()
        model.symbolSpace.soft_reset()
        torch._dynamo.reset()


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
