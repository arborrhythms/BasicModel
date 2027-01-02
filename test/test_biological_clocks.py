import math
import torch
import pytest
from Valuation import Ledger, standardize, value, bits
from data import read_conversations


def test_judged_omission(tmp_path):
    path = tmp_path/'a.xml'
    path.write_text('<conversations><conversation><turn/><turn valence="0"/></conversation></conversations>')
    a, b = read_conversations(path, validity=True)[0]
    assert not a['observed'] and b['observed']
    assert a['valence'] == b['valence'] == 0


def test_conservation():
    assert bits([.25, .5, .25]) == [-1, 1]
    assert sum(bits([.5]*11)) == 0
    assert bits([.75, .25])[0] > 0
    assert value(-2, 1) == (1, .5, -.5)
    assert value(2, -1) == (.5, 1, .5)
    assert value(None, 1) == (0, .5, .5)
    assert standardize([1.]*100, -1, .01)[0] == 0
    for a in (1, 10):
        z, mean, scale, factor = standardize([0., 2*a]*32, 5*a, .01*a)
        assert z == 2
        assert (5*a-mean)*factor/scale == z


def test_clocks_resume_and_assignment():
    events = []
    book = Ledger('blend')
    book.emit = events.append
    book.history['U'] = [-1., 1.]*32
    def turn(lane, x, u=None, n=1):
        for k in range(n):
            book.tick([(lane, x, u, None, k, 1, torch.ones(2), k == n-1, {})], True)
    turn(0, 'A', None, 11)
    state = book.save()
    book = Ledger('blend')
    book.load(state, True)
    book.emit = events.append
    turn(0, 'B', -1, 10)
    actions = [e for e in events if e['event']=='action']
    assert [(e['w'], e['k']) for e in actions][8:12] == [(1,9),(1,10),(1,11),(2,1)]
    assert all(e['previous']=='A' for e in actions[11:])
    assert len(book.history['U']) == 65
    assert len(book.targets) == 1 and book.targets[0][-1] == -.5
    book.reset([True])
    turn(0, 'B', 0)
    assert events[-1]['previous'] is None and len(book.targets)==1
