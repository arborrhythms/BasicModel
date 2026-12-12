"""Item 1.4: ``attend`` reads the state of the parse, the whole STM stack
(plan §9.6, 1: "just pass the whole stack"). The request at a look reads
the stack as the last look's shift and reduces left it, through its own
weight, which starts at zero."""
import torch

from Memory import STMChunks


def recorded(model, monkeypatch):
    """Each look's read in the sentences read after this: the inputs of
    ``RequestRead.units`` and its result, the stack each arrival left, the
    stack each round's choice read, and the open looks. The open look
    (``Attends.begin``, look zero) is no round of the loop: it runs no read
    and consults no chooser, so it is in ``opened`` and not in ``reads``."""
    import SentenceAttends
    from RequestRead import RequestRead
    from SentenceAttends import Attends
    reads, arrivals, choices, opened = [], [], [], []
    units, run, choose, mapped_look = RequestRead.units, Attends.run, Attends._choose_round, SentenceAttends.mapped_look

    def chosen(self, state, rounds, inputs, held_stack, *slots, **kwargs):
        read_idx = len(reads)
        result = choose(self, state, rounds, inputs, held_stack, *slots, **kwargs)
        choices.append(dict(reads=read_idx, arrivals=len(arrivals), rows=result[3].detach().clone(),
                            rule=result[4].detach().clone(), push=result[5].detach().clone(),
                            stack=None if held_stack is None else tuple(v.detach().clone() for v in held_stack)))
        return result

    def open_looked(model, bank, request, own, field=None, *, lit=None, **options):
        if lit is not None:
            # The open look takes no request: it reads what everything() lit.
            assert request is None
            opened.append(dict(reads=len(reads), choices=len(choices)))
        return mapped_look(model, bank, request, own, field, lit=lit, **options)

    def read_units(self, x, state=None, stack=None, tail=None, proprio=None, percepts=None):
        result = units(self, x, state, stack, tail=tail, proprio=proprio, percepts=percepts)
        reads.append(dict(x=x.detach().clone(), state=None if state is None else state.detach().clone(),
                          stack=None if stack is None else tuple(v.detach().clone() for v in stack),
                          tail=None if tail is None else tail.detach().clone(), units=result.detach().clone(),
                          amp=torch.is_autocast_enabled(x.device.type), dtype=torch.get_autocast_dtype(x.device.type)))
        return result

    def looked(self, stack=None, **kwargs):
        if stack is None or self.compose_state is None:
            return run(self, stack=stack, **kwargs)
        # Each round of the loop hands its word to the grammar
        # (``Attends.compose_state``); the STM it returns is the stack that
        # arrival left.
        opened, packed, closed, record, take, *rounds = self.compose_state
        def arrived(*args):
            advanced, receipt = packed(*args)
            arrivals.append((len(reads), tuple(v.detach().clone() for v in advanced[2][0])))
            return advanced, receipt
        def taken(*args):
            # A round that took a rule leaves the stack as an arrival does.
            advanced = take(*args)
            arrivals.append((len(reads), tuple(v.detach().clone() for v in advanced[2][0])))
            return advanced
        self.compose_state = opened, arrived, closed, record, taken, *rounds
        arrivals.append((0, tuple(v.detach().clone() for v in stack())))
        return run(self, stack=stack, **kwargs)

    monkeypatch.setattr(RequestRead, 'units', read_units)
    monkeypatch.setattr(Attends, 'run', looked)
    monkeypatch.setattr(Attends, '_choose_round', chosen)
    monkeypatch.setattr(SentenceAttends, 'mapped_look', open_looked)
    return reads, arrivals, choices, opened


def same(a, b):
    return all(torch.equal(u, v) for u, v in zip(a, b))


def request(model, x, state, stack, tail=None):
    from SentenceAttends import attend
    read = model.request_read
    return attend(model, read.units(x, state, stack, tail=tail))


def test_a_the_request_at_the_next_look_reads_the_stack_the_last_look_left(tmp_path, monkeypatch):
    """(a) The stack each look's request reads is the STM stack as the
    arrivals before it left it (as the sentence begins at the first look);
    the slots the looks keep are off the stack. So is the stack each
    round's choice reads. The open look is no round: it runs no read and no
    choice, and the round that takes ``done`` makes no read. The model reads
    with the taught cut (an untaught model reads a row as one word, one
    look). Two sentences that differ in the word reduced at the first look
    leave different stacks; read with the same field, place and flag, they
    give the same request while the stack's weight is zero and different
    requests once it is not."""
    from taught_cut import taught_cut
    from test_item17_looks import nominated_lesson
    from test_item18_expect import read
    model = nominated_lesson(tmp_path, monkeypatch, cut=taught_cut())
    try:
        reader = model.request_read
        stm = model.conceptualSpace.stm
        assert reader.stack == (stm.capacity, stm.concept_dim)
        # The read takes the stack as its flat view (``STMChunks.flat_view``):
        # each node of the tree through ``stm_node``, and the nodes and the
        # depth through ``stm_proj``, the stack's weight, which starts at zero.
        stack_weight = reader.stm_proj.weight
        assert stack_weight.shape[1] == STMChunks.nodes(reader.stack[0]) * reader.stm_node.out_features + 1
        assert not stack_weight.any()
        reads, arrivals, choices, opened = recorded(model, monkeypatch)
        # Supply attention and pushes and request done at the close. The
        # grammar can still require a reduction before done becomes legal.
        from reading_fixtures import take_no_rule
        take_no_rule(model, monkeypatch)
        stacks = {}
        for text in ('alpha gamma', 'beta gamma'):
            for kept in (reads, arrivals, choices, opened):
                kept.clear()
            read(model, text)
            # One open look, before any round: no read and no choice yet.
            assert opened == [dict(reads=0, choices=0)], opened
            # The eager loop skips request evaluation on non-look rounds
            # (push or compose rule); every look round reads a request once.
            looks = [c for c in choices if bool(c['rows'].any())]
            executed = [c for c in choices if bool((c['rows'] | c['push'] | (c['rule'] >= 0)).any())]
            assert len(looks) >= 2
            if getattr(model, 'attention_network', None) is not None:
                assert [c['reads'] for c in choices] == list(range(len(reads)))
                assert len(reads) == len(choices)
            else:
                assert [c['reads'] for c in looks] == list(range(len(reads)))
                assert len(reads) == len(looks)
            assert len(choices) == len(executed) + 1
            assert all(entry['stack'] is not None for entry in reads)
            # The stack read at each look is the last one an arrival or a
            # round's rule left before it (at the first, the sentence's
            # beginning). A
            # look's own slot is off the stack, so the stack as the request
            # reads it (request_view) is the arrivals'.
            for k, entry in enumerate(reads):
                last = [held for at, held in arrivals if at <= k][-1]
                assert torch.equal(STMChunks.request_view(entry['stack']), STMChunks.request_view(last)), (text, k)
            # So is the stack each round's choice reads: the last an
            # arrival or a rule left before the choice (a push is the first
            # thing of the round after its choice).
            for c in choices:
                last = arrivals[c['arrivals'] - 1][1]
                assert torch.equal(STMChunks.request_view(c['stack']), STMChunks.request_view(last)), (text, c['reads'])
            depths = [int(entry['stack'][STMChunks.DEPTH][0]) for entry in reads]
            print(text, 'depth read at each look', depths)
            # The first look reads the empty stack. A look that lands on a
            # delimiter hands the grammar nothing, so the stack is read with
            # an entry at the first look after a word's arrival.
            assert depths[0] == 0
            after = [k for k, depth in enumerate(depths) if depth >= 1]
            assert after, (text, depths)
            stacks[text] = reads[after[0]]
        a, b = stacks['alpha gamma'], stacks['beta gamma']
        views = [STMChunks.request_view(s['stack']) for s in (a, b)]
        print('stack read after the first arrival differs by', float((views[0] - views[1]).abs().max()))
        assert not torch.equal(*views)
        x, state = a['x'], a['state']
        with torch.no_grad():
            at_zero = [request(model, x, state, s['stack']) for s in (a, b)]
            assert torch.equal(*at_zero)
            # The read's tops start at zero (the request is its start on
            # every concept whatever it reads); they are drawn here as
            # training would move them, and the stack's weight with them.
            kept = {name: value.clone() for name, value in reader.state_dict().items()}
            torch.manual_seed(0)
            reader.ask.weight.normal_(0., 1.)
            at_zero = [request(model, x, state, s['stack']) for s in (a, b)]
            stack_weight.normal_(0., 1.)
            try:
                moved = [request(model, x, state, s['stack']) for s in (a, b)]
            finally:
                reader.load_state_dict(kept)
        assert torch.equal(*at_zero)
        change = float((moved[0] - moved[1]).abs().max())
        print('request after the first arrival, stack weight zero: equal; stack weight drawn: differs by', change)
        assert change > 0
    finally:
        model.End()


def built_stack(values, orders):
    """A stack of one stream built by shifts, the first value deepest."""
    width = values.shape[-1]
    state = STMChunks.empty(1, 8, width)
    for value, order in zip(values, orders):
        state, _ = STMChunks.deposit(state, value[None], torch.ones(1, dtype=torch.bool),
                                     order=order, grammar_order=order, activation=1.)
    return state


def test_b_the_read_is_the_whole_stack(tmp_path, monkeypatch):
    """(b) An entry below the top changes the request: a stack of three that
    differs from another only in its bottom entry's value, or only in the
    order of the entry under the top, gives a different request once the
    stack's weight is not zero. The view puts each entry at its stack
    position, the top first."""
    from RequestRead import RequestRead
    torch.manual_seed(0)
    read = RequestRead(6, 16, stack=(8, 5))
    values = torch.rand(3, 5)
    base = built_stack(values, (0, 0, 0))
    bottom = built_stack(torch.cat((values[:1] + 1., values[1:])), (0, 0, 0))
    under = built_stack(values, (0, 1, 0))
    view = STMChunks.request_view(base)
    assert view.shape == (1, STMChunks.request_width(8, 5))
    entries = view[0, :-1].reshape(8, 5 + 6)
    assert torch.equal(entries[0, :5], values[2]) and torch.equal(entries[2, :5], values[0])
    assert entries[:3, 5].tolist() == [1., 1., 1.] and not entries[3:].any() and view[0, -1] == 3
    x = torch.rand(1, read.first.in_features)
    with torch.no_grad():
        read.stack_weight.normal_(0., 1.)
        first = read.units(x, None, base)
        for name, other, position in (('bottom value', bottom, 2), ('order under the top', under, 1)):
            moved = STMChunks.request_view(other)[0, :-1].reshape(8, 11)
            assert torch.equal(moved[0], entries[0]) and not torch.equal(moved[position], entries[position])
            change = float((read.units(x, None, other) - first).abs().max())
            print(name, 'at stack position', position, 'changes the units by', change)
            assert change > 0


def test_c_at_its_start_the_request_is_as_without_the_stack(tmp_path, monkeypatch):
    """(c) With the stack's weight at zero the read is exactly the read
    without the stack: at each look of a sentence, the stack the look read
    being the one the parse held, the units with it equal the units without
    it, bit for bit."""
    from test_item17_looks import nominated_lesson
    from test_item18_expect import read
    model = nominated_lesson(tmp_path, monkeypatch)
    # The looks are chosen among the legal operators: with learned legality
    # (item 1.2, on by default) the untaught chooser takes no look.
    monkeypatch.setattr(model.languageSpace, 'learned_legality', False)
    try:
        reader = model.request_read
        reads, *_ = recorded(model, monkeypatch)
        for text in ('alpha delta beta', 'delta gamma beta alpha'):
            reads.clear()
            read(model, text)
            looks = list(reads)
            assert looks and all(entry['stack'] is not None for entry in looks)
            with torch.no_grad():
                for entry in looks:
                    with torch.autocast(entry['x'].device.type, dtype=entry['dtype'], enabled=entry['amp']):
                        without = reader.units(entry['x'], entry['state'], tail=entry['tail'])
                        assert torch.equal(entry['units'], without)
                        assert torch.equal(request(model, entry['x'], entry['state'], entry['stack'], entry['tail']),
                                           request(model, entry['x'], entry['state'], None, entry['tail']))
            print(text, 'looks', len(looks), 'depths', [int(e['stack'][STMChunks.DEPTH][0]) for e in looks],
                  'units with the stack equal the units without it')
    finally:
        model.End()


def test_an_older_checkpoint_without_the_stack_weight_loads_it_at_zero():
    """A reader saved before it read the stack loads, its stack weight zero."""
    from RequestRead import RequestRead
    read = RequestRead(6, 16, stack=(8, 5))
    old = {key: value for key, value in read.state_dict().items() if key != 'stack_weight'}
    with torch.no_grad():
        read.stack_weight.fill_(1.)
    read.load_state_dict(old)
    assert read.stack_weight.shape == (16, STMChunks.request_width(8, 5)) and not read.stack_weight.any()
