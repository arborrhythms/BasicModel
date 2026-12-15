"""A small world of parthood questions over the real lesson model, and a
readout learned from the answers alone (item 1.4; Alec, 2026-12-07: "build
imagine() as the top-down reverse() call ... and then the model should be
able to learn parthood without a boolean by having that projection at
input. But again, test even without it").

What is production and what is the test's own:

- The model is the lesson model (:func:`test_item18_expect.lesson`) with the
  taught cut, and the world's words are read until each is nominated
  (:func:`test_item17_places.nominate`): each word is a basic percept of its
  own (a row of the first Pi), learned by reading.
- A concept of the world is a set of those words. It stands as an STM entry
  holds it (:meth:`Memory.STMChunks.act`): one column of its words' rows at
  full activity, as a look whose aperture spans several words leaves them.
- Its imagined field is what the production ``imagine`` makes of that entry:
  :meth:`SentenceAttends.Attends._imagine` (the way back, :meth:`Attends._way_back`,
  through :func:`Salience.reverse`), the attended buffer's rows and activity,
  spread over the basic percepts. No line of ``bin/`` is replaced.
- The answer is the test's own: a small network (:class:`Readout`) that reads
  the two entries and gives one logit, "A is part of B", trained only by the
  answer's loss. Without ``imagine`` it reads each entry as the chooser reads
  a tree node, a code of its own (here a learned embedding, the most a
  network could make of the entry without its percepts); with ``imagine`` it
  reads the two attended fields as well. The model's own weights are not
  trained: the fields are made once, under ``no_grad``.
"""
import itertools
import random
import types

import torch
from torch import nn

#: The world's words; each becomes a basic percept of its own.
WORDS = ('ab', 'cd', 'ef', 'gh', 'ij', 'kl', 'mn', 'op')
#: Words read in place of a word whose entry ``imagine`` lights nothing.
SPARES = ('qr', 'st', 'uv', 'wx')
#: The most words a concept holds.
LARGEST = 4


def world_model(tmp_path, monkeypatch):
    """The lesson model with every word of :data:`WORDS` nominated, and
    ``(model, rows, dark)``: the basic-percept rows of eight words each of
    whose entries ``imagine`` lights, and the words whose entries it lit
    nothing for. A nominated word's entry now and then imagines to nothing
    (its concept reads up at about 1e-4 where the others read at about
    1e-2, and the way back gives no percept a presence; about one build in
    four, one word, and reading the word again does not change it): such a
    word is left out of the world and a spare is read in its place."""
    from taught_cut import install, taught_cut
    from test_item18_expect import lesson
    from test_item17_places import nominate
    model = install(lesson(tmp_path, monkeypatch, 'look done enqueue act dequeue visualize'), taught_cut())
    nominate(model, WORDS)
    read, spares = list(WORDS), list(SPARES)
    while True:
        rows = word_rows(model)
        assert len(rows) == len(read), (read, model._concept_owner().basic_percepts.index)
        lit = [row for row in rows if float(imagined(model, [row]).max()) > .5]
        if len(lit) >= len(WORDS) or not spares:
            break
        word = spares.pop(0)
        nominate(model, (word,))
        read.append(word)
    dark = [word for word, row in zip(read, rows) if row not in lit]
    assert len(lit) >= len(WORDS), dark
    return model, lit[:len(WORDS)], dark


def word_rows(model):
    """The basic-percept row of each word read, in the order read: the rows
    nominated as words (excluding single-byte leaves and place rows)."""
    basic = model._concept_owner().basic_percepts
    words = set(basic.words.values())
    return [row for key, row in sorted(basic.index.items(), key=lambda kv: kv[1])
            if key[0] != 'place' and (row in words if words else len(key[0]) > 1)]


def entry(rows, width):
    """An STM entry holding ``rows``: one column, ``(percepts [1, 1, A],
    activity [1, 1, A], where [1, 1, wires])`` as :meth:`STMChunks.act`
    gives it."""
    from architecture import WHERE_WIRES
    percepts = torch.full((1, 1, width), -1, dtype=torch.long)
    activity = torch.zeros(1, 1, width)
    percepts[0, 0, :len(rows)] = torch.tensor(rows)
    activity[0, 0, :len(rows)] = 1.
    return percepts, activity, torch.zeros(1, 1, WHERE_WIRES)


def looks_of(model):
    """What :meth:`Attends._imagine` reads of the look that runs it: the model
    and the concept owner of its walk."""
    from SentenceAttends import Attends
    owner = model._concept_owner()
    looks = types.SimpleNamespace(model=model, _walk_state=types.SimpleNamespace(owner=owner))
    looks._way_back = lambda readings: Attends._way_back(looks, readings)
    return looks


def imagined(model, held):
    """The attended field ``imagine`` lights for an entry holding the word
    rows ``held``: each basic percept's activity, ``[R]``."""
    from BasicPercepts import attended_capacity
    from SentenceAttends import Attends
    R = len(model._concept_owner().basic_percepts.index)
    with torch.no_grad():
        rows, activity = Attends._visualize_entry(looks_of(model), entry(held, attended_capacity()))
    field = torch.zeros(R + 1).scatter_reduce(0, torch.where(rows[0] >= 0, rows[0], R), activity[0].float(), 'amax')
    return field[:R]


def concepts():
    """Every set of one to :data:`LARGEST` of the words, as index tuples."""
    return [c for k in range(1, LARGEST + 1) for c in itertools.combinations(range(len(WORDS)), k)]


class World:
    """The concepts, their imagined fields and the parthood questions."""

    def __init__(self, model, rows):
        self.rows = rows
        self.concepts = concepts()
        self.fields = torch.stack([imagined(model, [rows[w] for w in c]) for c in self.concepts])
        sets = [set(c) for c in self.concepts]
        true, reverse, partial, disjoint = [], [], [], []
        for a, b in itertools.permutations(range(len(sets)), 2):
            A, B = sets[a], sets[b]
            if A < B:
                true.append((a, b))
            elif B < A:
                reverse.append((a, b))
            elif A & B:
                partial.append((a, b))
            else:
                disjoint.append((a, b))
        self.kinds = dict(true=true, reverse=reverse, partial=partial, disjoint=disjoint)

    def questions(self):
        """A balanced question set: every true pair, and as many false ones,
        a third each a reverse pair (B inside A asked as A inside B), a
        partial overlap and a disjoint pair, the false ones drawn afresh.
        ``{kind: [(a, b), ...]}``."""
        n = len(self.kinds['true'])
        chosen = dict(true=list(self.kinds['true']))
        for i, kind in enumerate(('reverse', 'partial', 'disjoint')):
            chosen[kind] = random.sample(self.kinds[kind], n // 3 + (i < n % 3))
        return chosen

    @staticmethod
    def tensors(rows):
        """Questions as ``(a, b, label, kind)`` tensors, kind the index of
        true, reverse, partial, disjoint."""
        a, b, label, kind = zip(*rows)
        return torch.tensor(a), torch.tensor(b), torch.tensor(label), torch.tensor(kind)

    def split(self, held_out=.25):
        """:meth:`questions` with a quarter of each kind of pair held out:
        no held-out pair is asked in training. ``(train, test)``."""
        train, test = [], []
        for code, (kind, pairs) in enumerate(self.questions().items()):
            random.shuffle(pairs)
            cut = round(len(pairs) * held_out)
            for part, into in ((pairs[:cut], test), (pairs[cut:], train)):
                into += [(a, b, float(kind == 'true'), code) for a, b in part]
        return self.tensors(train), self.tensors(test)

    def unseen_split(self, held_out=.25):
        """:meth:`questions` split by concept: a quarter of the concepts are
        in no training question; the test is every question holding one."""
        concepts = list(range(len(self.concepts)))
        random.shuffle(concepts)
        unseen = set(concepts[:round(len(concepts) * held_out)])
        train, test = [], []
        for code, (kind, pairs) in enumerate(self.questions().items()):
            for a, b in pairs:
                (test if a in unseen or b in unseen else train).append((a, b, float(kind == 'true'), code))
        return self.tensors(train), self.tensors(test)

    def graded(self, a, b):
        """``Ops.part`` of A's field under B's, the scalar reading."""
        from Layers import Ops
        return Ops.part(self.fields[a], self.fields[b], scalar=True)


class Readout(nn.Module):
    """The answer: one logit for "A is part of B" from each entry's code (a
    learned embedding) and, while ``imagining``, the two attended fields."""

    def __init__(self, concepts, width, code=16, hidden=64, coded=True):
        super().__init__()
        self.coded = coded
        self.code = nn.Embedding(concepts, code)
        self.held = nn.Linear(2 * code, hidden)
        self.lit = nn.Linear(2 * width, hidden, bias=False)
        nn.init.zeros_(self.lit.weight)
        self.out = nn.Sequential(nn.ReLU(), nn.Linear(hidden, 1))
        self.imagining = False

    def forward(self, a, b, fields):
        hidden = self.held(torch.cat((self.code(a), self.code(b)), -1) * self.coded)
        if self.imagining:
            hidden = hidden + self.lit(torch.cat((fields[a], fields[b]), -1))
        return self.out(hidden)[:, 0]


def train(readout, world, data, steps, optimizer=None, lr=1e-2):
    """Train ``readout`` on ``data`` by the answer's loss alone."""
    a, b, label, _ = data
    if optimizer is None:
        optimizer = torch.optim.Adam(readout.parameters(), lr=lr)
    for _ in range(steps):
        loss = nn.functional.binary_cross_entropy_with_logits(readout(a, b, world.fields), label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return optimizer


def measured(readout, world, data):
    """``(accuracy, graded error)`` on ``data``: the share of answers right
    at one half, and the mean distance of the answer's probability from
    ``Ops.part`` of the two fields."""
    a, b, label, _ = data
    with torch.no_grad():
        p = torch.sigmoid(readout(a, b, world.fields))
    accuracy = float(((p > .5).float() == label).float().mean())
    return accuracy, float((p - world.graded(a, b)).abs().mean())


def by_kind(readout, world, data):
    """The share right of each kind of question, ``{kind: accuracy}``."""
    a, b, label, kind = data
    with torch.no_grad():
        right = ((torch.sigmoid(readout(a, b, world.fields)) > .5).float() == label).float()
    names = ('true', 'reverse', 'partial', 'disjoint')
    return {names[k]: float(right[kind == k].mean()) for k in range(4) if bool((kind == k).any())}
