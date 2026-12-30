"""Value provenance for the fixed-schedule parse frontier.

Each pole is a ray: a located leaf (positive one-based address), an
incoming checkpoint pole (negative address), or zero. Attachment selects
a head, negation exchanges poles, and restriction scales a ray or selects
the test. No concept-sized mutable slot is needed for any of these edits.
"""
import torch
from Memory import ParseFrontier as C
from Intensions import Intension, collapse_edge


def replace(tree, sources, gains):
    return (sources, *tree[1:C.INTENSION], gains, *tree[C.INTENSION + 1:])


def with_tree(grammar, tree):
    return (*grammar[:2], (tree, *grammar[2][1:]), *grammar[3:])


class FrontierValues:
    def __init__(self, model, tree):
        self.book = model._concept_owner().similarity_codebook
        self.when_start = model.symbolSpace.ltm_store.when_start
        self.width = tree[C.BUFFER].size(-1)
        self.count = tree[C.ROWS].size(1)
        # A restored frontier is immutable for the brick. Its two poles
        # may be independent and need not have any seated concept.
        self.opening = torch.cat(tree[C.INTENSION].unbind(-1), 1)

    def compact(self, tree):
        slots = torch.arange(self.count, device=self.opening.device)
        addresses = -torch.stack((slots + 1, slots + 1 + self.count), -1)
        refs = torch.where(C.held(tree)[..., None], addresses, 0)
        return replace(tree, refs, (refs != 0).to(self.opening))

    def resolve(self, refs, gains, rows, where, when, lanes=None):
        from GraphPump import located_value
        # Resolve the two poles separately, including mixed checkpoint and leaf sources.
        index = (refs - 1).clamp_min(0)
        def gather(bank, at):
            if lanes is None:
                return C.gather(bank, at)
            return bank[lanes[..., None], at]
        ids = gather(rows, index).clamp_min(0)
        codes = self.book.lookup_rows(ids.flatten(), streams=True)
        places = gather(where, index).reshape(ids.numel(), -1)
        dates = gather(when, index).reshape(ids.numel(), -1)
        values = located_value(codes, places, dates, self.when_start, self.width)
        values = values.reshape(*ids.shape, self.width)
        saved = gather(self.opening, (-refs - 1).clamp_min(0))
        rays = torch.where((refs < 0)[..., None], saved, values.to(saved))
        return (rays * gains[..., None]).transpose(-1, -2)

    def read(self, tree, index=None):
        refs, gains = tree[C.SOURCES], tree[C.GAINS]
        if index is not None:
            refs, gains = C.gather(refs, index), C.gather(gains, index)
        poles = self.resolve(refs, gains, tree[C.ROWS], tree[C.WHERE], tree[C.WHEN])
        return collapse_edge(Intension.from_packed(poles)), poles

    def presentations(self, tree, lane, slots):
        """Read only the K selected source and destination pairs for nap."""
        lanes = lane[:, None].expand_as(slots)
        refs = tree[C.SOURCES][lanes, slots]
        gains = tree[C.GAINS][lanes, slots]
        poles = self.resolve(refs, gains, tree[C.ROWS], tree[C.WHERE], tree[C.WHEN], lanes)
        return collapse_edge(Intension.from_packed(poles)).detach().unbind(1)

    def dense(self, tree):
        return replace(tree, *self.read(tree))

    def records(self, records, fields):
        """Resolve each frozen clause against its own pre-rollover metadata."""
        refs, gains, roots = records[1]
        _, count, nodes = refs.shape[:3]
        # Addresses are local to each record, independent of the live vine.
        offset = torch.arange(count, device=refs.device)[None, :, None, None] * nodes
        refs = torch.where(refs > 0, refs + offset, refs)
        clause = dict(zip(fields, records[1:]))
        poles = self.resolve(refs, gains, *(clause[key].flatten(1, 2) for key in ('rows', 'where', 'when')))
        values = collapse_edge(Intension.from_packed(poles))
        root = clause['root']
        at = torch.arange(nodes, device=root.device) == root[..., None]
        values = torch.where(at[..., None], roots[:, :, None], values)
        return (records[0], values, *records[2:])
