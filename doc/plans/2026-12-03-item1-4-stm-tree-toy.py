"""STM as one tree, on paper (step 0 of 2026-12-03-item1-4-single-stage-grammar.md, section 3.3).

Every row holds one rooted tree of at most N = 8 nodes, in tensors only:

    used [B, N]          the node is held
    kind [B, N]          WORD, UNARY or BINARY: what made it
    left, right [B, N]   a rule node's children (-1: none); a unary node has a left alone
    link [B, N]          the vine: the entry made after it; the end's link is the head (-1: off the vine)
    token [B, N]         a word's token (-1 for a rule node)
    head, end [B]        the root (the first entry) and the newest entry (-1: an empty tree)
    place [B]            where the row reads from, moved by ``next`` (-1: nowhere yet)
    told [B]             the discourse a hard reset clears (here: the sentences closed)
    last [B]             the operator taken last (for the inverse of a unary rule)

The vine is the right side of the tree: the head, then each entry's link to the
entry after it, the end linked back to the head (the circle). A push puts a new
word at the end; with N nodes held in all it is dropped. A binary rule reads the
last two entries of the vine and leaves one node in their place whose left and
right are the two it read; a unary rule replaces the last entry by one over it.
So what a rule makes hangs to the left of the vine, and inorder reading (each
vine entry's subtree in the vine's order) gives the words in the order read.
Swap exchanges the two sides of one binary node, chosen by content. Every
operator is gated per row by its need (section 3.2), a comparison on the
state, and acts by ``torch.where``: there is no host read in an operator.

Run: python doc/plans/2026-12-03-item1-4-stm-tree-toy.py   (prints each check; exits nonzero on a failure)
"""
import torch

N, B = 8, 2
WORD, UNARY, BINARY = 0, 1, 2
# The operators of the toy, and the inverse of each unary rule.
OPS = ('attend', 'binary', 'unary', 'unary_inverse', 'swap', 'interpret', 'thought_unary',
       'thought_binary', 'query', 'generate', 'output', 'name', 'next', 'done')
INVERSE = {'unary': 'unary_inverse', 'unary_inverse': 'unary'}
NONE = -1


def empty():
    """Every row's empty tree."""
    full = lambda value: torch.full((B, N), value, dtype=torch.long)
    return dict(used=torch.zeros(B, N, dtype=torch.bool), kind=full(WORD), left=full(NONE), right=full(NONE),
                link=full(NONE), token=full(NONE), head=torch.full((B,), NONE), end=torch.full((B,), NONE),
                place=torch.full((B,), NONE), told=torch.zeros(B, dtype=torch.long),
                last=torch.full((B,), NONE))


ROWS = torch.arange(B)


def at(t, index):
    """``t [B, N]`` at each row's ``index [B]`` (-1 reads -1)."""
    return torch.where(index >= 0, t[ROWS, index.clamp_min(0)], NONE)


def put(t, index, value, gate):
    """``t [B, N]`` with each gated row's ``index`` written to ``value``."""
    hit = gate[:, None] & (torch.arange(N)[None] == index[:, None])
    return torch.where(hit, value[:, None] if torch.is_tensor(value) else value, t)


def held(s):
    return s['used'].sum(1)


def vine_length(s):
    return (s['used'] & (s['link'] >= 0)).sum(1)


def before(s, node):
    """The vine entry whose link is ``node`` [B] (the end, where ``node`` is the head)."""
    on = s['used'] & (s['link'] == node[:, None]) & (node[:, None] >= 0)
    return torch.where(on.any(1), on.to(torch.uint8).argmax(1), NONE)


def free(s):
    """The first free node of each row, and whether there is one."""
    room = ~s['used']
    return room.to(torch.uint8).argmax(1), room.any(1)


def needs(s, words_left):
    """Each operator's need, ``{op: [B] bool}`` (section 3.2): a comparison on the row's state."""
    length, count = vine_length(s), held(s)
    binaries = (s['used'] & (s['kind'] == BINARY)).any(1)
    one, two, some = length >= 1, length >= 2, count >= 1
    out = dict(attend=words_left > 0, binary=two, unary=one, unary_inverse=one, swap=binaries,
               interpret=one, thought_unary=one, thought_binary=two, query=one,
               generate=some, output=some, name=some, next=some,
               done=torch.ones(B, dtype=torch.bool))
    # A unary rule is not taken straight after its own inverse.
    for op, inverse in INVERSE.items():
        out[op] = out[op] & (s['last'] != OPS.index(inverse))
    return out


def taken(s, op, gate):
    s['last'] = torch.where(gate, OPS.index(op), s['last'])
    return s


def push(s, token, gate):
    """A word put at the end of the vine; with N held it is dropped and the round spent."""
    node, room = free(s)
    gate = gate & room
    first = s['head'] < 0
    s['used'] = put(s['used'], node, True, gate)
    s['kind'] = put(s['kind'], node, WORD, gate)
    s['token'] = put(s['token'], node, token, gate)
    s['left'] = put(s['left'], node, NONE, gate)
    s['right'] = put(s['right'], node, NONE, gate)
    s['link'] = put(s['link'], s['end'], node, gate & ~first)          # the old end now leads to the new node
    s['head'] = torch.where(gate & first, node, s['head'])
    s['link'] = put(s['link'], node, s['head'], gate)                    # the new end leads to the head
    s['end'] = torch.where(gate, node, s['end'])
    return taken(s, 'attend', gate)


def replace_end(s, kind, gate, two):
    """A rule node in place of the last ``two`` (2: a binary rule) or one entry of the vine."""
    node, room = free(s)
    gate = gate & room
    b = s['end']
    a = torch.where(two, before(s, b), b)                                # the first of what it reads
    previous = before(s, a)                                              # the entry before it (the end, at the head)
    at_head = a == s['head']
    s['used'] = put(s['used'], node, True, gate)
    s['kind'] = put(s['kind'], node, kind, gate)
    s['token'] = put(s['token'], node, NONE, gate)
    s['left'] = put(s['left'], node, a, gate)
    s['right'] = put(s['right'], node, torch.where(two, b, NONE), gate)
    s['link'] = put(s['link'], a, NONE, gate)                            # what it read leaves the vine
    s['link'] = put(s['link'], b, NONE, gate)
    s['head'] = torch.where(gate & at_head, node, s['head'])
    s['link'] = put(s['link'], previous, node, gate & ~at_head)
    s['link'] = put(s['link'], node, s['head'], gate)
    s['end'] = torch.where(gate, node, s['end'])
    s['place'] = torch.where(gate & ((s['place'] == a) | (s['place'] == b)), node, s['place'])
    return s


def binary(s, gate):
    gate = gate & needs(s, torch.zeros(B))['binary']
    return taken(replace_end(s, BINARY, gate, torch.ones(B, dtype=torch.bool)), 'binary', gate)


def unary(s, gate, op='unary'):
    gate = gate & needs(s, torch.zeros(B))[op]
    return taken(replace_end(s, UNARY, gate, torch.zeros(B, dtype=torch.bool)), op, gate)


def content(s, dim):
    """Each node's content ``[B, N, dim]``: a word's token one-hot, a rule node the sum of its children's."""
    value = torch.nn.functional.one_hot(s['token'].clamp_min(0), dim).float() * (s['token'] >= 0)[..., None]
    for _ in range(N):
        left = torch.where(s['left'][..., None] >= 0, value.gather(1, s['left'].clamp_min(0)[..., None].expand(-1, -1, dim)), 0.)
        right = torch.where(s['right'][..., None] >= 0, value.gather(1, s['right'].clamp_min(0)[..., None].expand(-1, -1, dim)), 0.)
        value = torch.where((s['kind'] != WORD)[..., None], left + right, value)
    return value


def swap(s, state, gate):
    """The two sides of the binary node whose content best matches ``state [B, dim]`` exchanged."""
    gate = gate & needs(s, torch.zeros(B))['swap']
    score = (content(s, state.shape[1]) * state[:, None]).sum(-1)
    score = torch.where(s['used'] & (s['kind'] == BINARY), score, -torch.inf)
    node = score.argmax(1)
    left, right = at(s['left'], node), at(s['right'], node)
    s['left'] = put(s['left'], node, right, gate)
    s['right'] = put(s['right'], node, left, gate)
    return taken(s, 'swap', gate)


def of(t, index):
    """``t [B, N]`` at ``index [B, N]``, nothing (0) where ``index`` is -1."""
    return torch.where(index >= 0, t.gather(1, index.clamp_min(0)), 0)


def inorder(s):
    """Each row's words read inorder ``[B, N]`` (-1 after them): every vine
    entry's subtree in the vine's order. Each node's count of words, then the
    position of its first word, by rounds of relaxation over the links; a write
    that lands nowhere goes to a spare column N."""
    words = (s['used'] & (s['kind'] == WORD)).long()
    size = words.clone()
    for _ in range(N):
        size = torch.where(s['used'] & (s['kind'] != WORD), of(size, s['left']) + of(size, s['right']), words)
    start = torch.full((B, N + 1), NONE)
    start[ROWS, torch.where(s['head'] >= 0, s['head'], N)] = 0
    onward = torch.where(s['link'] != s['head'][:, None], s['link'], NONE)   # not round the circle
    for _ in range(2 * N):
        mine = start[:, :N]
        known = mine >= 0
        # The left child starts with its parent, the right after the left's
        # words, the next vine entry after this entry's words.
        for child, first in ((s['left'], mine), (s['right'], mine + of(size, s['left'])), (onward, mine + size)):
            hit = known & (child >= 0)
            start = start.scatter(1, torch.where(hit, child, N), torch.where(hit, first, NONE))
    start = start[:, :N]
    leaf = s['used'] & (s['kind'] == WORD) & (start >= 0)
    out = torch.full((B, N + 1), NONE)
    return out.scatter(1, torch.where(leaf, start, N), torch.where(leaf, s['token'], NONE))[:, :N]


def next_(s, gate):
    """The row's place one link on (the head where it has none); round the circle from the end."""
    gate = gate & needs(s, torch.zeros(B))['next']
    s['place'] = torch.where(gate, torch.where(s['place'] >= 0, at(s['link'], s['place']), s['head']), s['place'])
    return taken(s, 'next', gate)


def soft_reset(s, gate):
    """A sentence's end: the tree cleared."""
    keep = {k: v for k, v in empty().items() if k != 'told'}
    for k, v in keep.items():
        s[k] = torch.where(gate.reshape(-1, *([1] * (v.ndim - 1))), v, s[k])
    s['told'] = torch.where(gate, s['told'] + 1, s['told'])
    return s


def hard_reset(s, gate):
    """A document's end: the tree and the discourse cleared."""
    for k, v in empty().items():
        s[k] = torch.where(gate.reshape(-1, *([1] * (v.ndim - 1))), v, s[k])
    return s


def check(name, ok):
    print(('ok   ' if ok else 'FAIL ') + name)
    assert ok, name


def row(t, b):
    return [int(x) for x in t[b] if int(x) != NONE]


both, first_only = torch.ones(B, dtype=torch.bool), torch.tensor([True, False])
s = empty()
words_left = torch.tensor([3, 1])

# The needs of an empty tree: attend where a word is left, done always; nothing that reads a node.
n = needs(s, words_left)
check('1. an empty tree: attend and done, no rule, next or output',
      bool(n['attend'].all() and n['done'].all()) and not any(bool(n[k].any()) for k in
      ('binary', 'unary', 'swap', 'interpret', 'thought_unary', 'thought_binary', 'query', 'generate', 'output', 'name', 'next')))

# Row 0 reads "10 11 12"; row 1 reads "20".
for token in (10, 11, 12):
    gate = needs(s, words_left)['attend']
    s = push(s, torch.tensor([token, 20]), gate)
    words_left = words_left - gate.long()
check('2. the vine is counted from the head; the newest at the end',
      row(inorder(s), 0) == [10, 11, 12] and row(inorder(s), 1) == [20]
      and int(at(s['token'], s['head'])[0]) == 10 and int(at(s['token'], s['end'])[0]) == 12)
check('3. the end links to the head (the circle), in each row',
      bool((at(s['link'], s['end']) == s['head']).all()))
n = needs(s, words_left)
check('4. needs: a binary rule where two are on the vine, a unary where one is',
      n['binary'].tolist() == [True, False] and n['unary'].tolist() == [True, True]
      and n['attend'].tolist() == [False, False] and n['next'].tolist() == [True, True])

# A binary rule at the end of the vine: (11 12) in their place.
s = binary(s, both)
check('5. a binary rule leaves one node in place of the last two; row 1 has one and is not changed',
      int(vine_length(s)[0]) == 2 and int(held(s)[0]) == 4 and int(held(s)[1]) == 1
      and int(at(s['kind'], s['end'])[0]) == BINARY)
check('6. inorder still gives the order read', row(inorder(s), 0) == [10, 11, 12])
check('7. the new end links to the head', bool((at(s['link'], s['end']) == s['head']).all()))

# A unary rule over the end, then its inverse is held back, then a binary rule over the whole vine.
s = unary(s, first_only)
n = needs(s, words_left)
check('8. a unary rule replaces the last entry; its inverse is not on the next menu',
      int(at(s['kind'], s['end'])[0]) == UNARY and int(vine_length(s)[0]) == 2
      and not bool(n['unary_inverse'][0]) and bool(n['unary'][0]))
s = binary(s, first_only)
check('9. a sentence wholly reduced is one node at the root, its idea',
      int(vine_length(s)[0]) == 1 and int(s['head'][0]) == int(s['end'][0]) and row(inorder(s), 0) == [10, 11, 12])

# Swap by content: the state matches the binary node over (11 12) best.
state = torch.zeros(B, 32)
state[0, 11] = state[0, 12] = 1.
state[0, 10] = -1.
s = swap(s, state, first_only)
check('10. swap exchanges the two sides of the binary node chosen by content', row(inorder(s), 0) == [10, 12, 11])
s = swap(s, state, first_only)
check('11. a second swap restores the order', row(inorder(s), 0) == [10, 11, 12])

# The push and its drop: row 1 fills to eight nodes; the ninth word is dropped.
for token in range(21, 29):
    s = push(s, torch.tensor([0, token]), torch.tensor([False, True]))
check('12. eight nodes in all; a push past them is dropped and the tree is unchanged',
      int(held(s)[1]) == 8 and row(inorder(s), 1) == [20, 21, 22, 23, 24, 25, 26, 27])
before_rule = {k: v.clone() for k, v in s.items()}
s = binary(s, torch.tensor([False, True]))
check('13. a rule with eight held places nothing either',
      all(torch.equal(before_rule[k][1], s[k][1]) for k in ('used', 'left', 'right', 'link', 'head', 'end')))

# Next round the circle: from nowhere to the head, along the links, back to the head.
seen = []
for _ in range(9):
    s = next_(s, torch.tensor([False, True]))
    seen.append(int(at(s['token'], s['place'])[1]))
check('14. next walks the vine from the head and comes round to it after the end',
      seen == [20, 21, 22, 23, 24, 25, 26, 27, 20])

# The resets.
s = soft_reset(s, first_only)
check('15. a soft reset clears the row\'s tree and keeps its discourse',
      int(held(s)[0]) == 0 and int(s['head'][0]) == NONE and int(s['told'][0]) == 1 and int(held(s)[1]) == 8)
s = hard_reset(s, both)
check('16. a hard reset clears the trees and the discourse',
      int(held(s).sum()) == 0 and int(s['told'].sum()) == 0 and bool((s['place'] == NONE).all()))
n = needs(s, torch.zeros(B))
check('17. after the resets only done is on the menu', [k for k in OPS if bool(n[k].any())] == ['done'])
