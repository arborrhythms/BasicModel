"""Where an operator reads and writes (item 1.4; Alec, 2026-12-04).

"The operator should be reading from conceptual activation and writing to
conceptual activation. That doesn't require an argument at all." An operator
called with no operands (``GrammarLayer.__call__``) reads the end of the vine
where it is and writes its node there, in place: nothing is handed to it and
nothing is handed back. What it may touch is declared in
``Language.STORES`` and kept by ``test/test_item14_operator_writes.py``.

The stores an operator is bound to are held here. A round of the loop opens
them on the row's tree (:meth:`open`), the operator writes, and the round
takes the tree back (:meth:`close`). The tree is the tensors the loop
carries, so a write is a new tensor held in the same place: the operator
sees one place written, and the loop's capture sees no tensor mutated.
"""
from types import SimpleNamespace

import torch

from Memory import ParseFrontier

BINARY, UNARY, SWAP = 1, 2, 3


class OperatorStores:
    """A row's STM tree, open for the operators of one round."""

    def __init__(self, language=None):
        import weakref
        self.tree = None
        self.rows = None
        # The language space that names each operator's concept.
        self._language = None if language is None else weakref.ref(language)

    def concept(self, kind, local):
        """``[B]``: the concept of the rule of ``kind`` at place ``local``
        among its kind's rules (``-1`` where the grammar names none)."""
        like = self._held()[ParseFrontier.DEPTH]
        language = None if self._language is None else self._language()
        if language is None or local is None:
            return torch.full_like(like, -1)
        return language.operator_concept(torch.full_like(like, int(kind)), torch.full_like(like, int(local)))

    @property
    def is_open(self):
        return self.tree is not None

    def open(self, tree, rows=None):
        """Open the stores on ``tree`` (the fields of ``ParseFrontier``) for the
        rows ``rows`` ``[B]`` (every row where not given)."""
        if self.tree is not None:
            raise RuntimeError('the stores are open already: a round closes them before another opens them')
        self.tree = tuple(tree)
        depth = self.tree[ParseFrontier.DEPTH]
        self.rows = torch.ones_like(depth, dtype=torch.bool) if rows is None else rows.to(depth.device).bool()
        return self

    def close(self):
        """Give the tree back as the operators left it."""
        tree, self.tree, self.rows = self.tree, None, None
        if tree is None:
            raise RuntimeError('the stores are not open')
        return tree

    def _held(self):
        if self.tree is None:
            raise RuntimeError('an operator with no operands reads the stores a round has opened')
        return self.tree

    def _value(self, back):
        tree = self._held()
        node = ParseFrontier.at(tree, back)
        from Intensions import Intension
        value = ParseFrontier.gather(tree[ParseFrontier.INTENSION], node.clamp_min(0)[:, None])[:, 0]
        return Intension.from_packed(torch.where((node >= 0)[:, None, None], value, 0.)), node >= 0

    def end(self):
        """``[B, D]``: the value at the end of the vine (zeros where the vine
        is empty), and ``[B]`` where there is one."""
        return self._value(0)

    def pair(self):
        """The last two entries of the vine, the older then the newest, each
        ``[B, D]``, and ``[B]`` where both stand."""
        (newest, has_newest), (older, has_older) = self._value(0), self._value(1)
        return older, newest, has_newest & has_older

    def binary_node(self):
        """``[B]``: a node a binary rule made stands in the tree."""
        tree = self._held()
        return (ParseFrontier.held(tree) & (tree[ParseFrontier.CHILDREN][..., 1] >= 0)).any(-1)

    def write(self, value, kind, *, present, head_role=None, arity=2, operator=None, truth_action=None):
        """Write a rule's node at the end of the vine in the open rows where
        what it read stands (``present``): a binary rule's node takes the
        place of the two entries it read, a unary rule rewrites the entry it
        read, swap exchanges the sides of the binary node its value matches
        (:meth:`ParseFrontier.apply_choice`)."""
        from Intensions import positive, collapse_edge
        pair = positive(value)
        value = collapse_edge(pair)
        tree = self._held()
        rows = self.rows & present
        like = tree[ParseFrontier.DEPTH]
        choice = SimpleNamespace(
            applied=rows, kind=torch.full_like(like, int(kind)), position=torch.zeros_like(like),
            candidate=value, candidate_intension=pair.packed(), order=None,
            head_role=None if head_role is None else torch.full_like(like, int(head_role)),
            stack_arity=torch.full_like(like, int(arity)), identity=None, chunk=None, operator=operator)
        if truth_action is not None:
            choice.truth_action = torch.full_like(like, truth_action)
        self.tree = ParseFrontier.apply_choice(tree, choice)
        return rows
