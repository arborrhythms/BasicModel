"""Ephemeral shared query cost, charged before selected reads or execution.

A boundary controller supplies the remaining episode allowance.  This object
has no semantic state, reset, child allowance, or checkpoint owner; committed
thought history records any durable account of the work actually spent.
"""
from collections import Counter
from types import MappingProxyType


class QueryWorkExhausted(RuntimeError):
    """A selected query has no remaining shared work allowance."""


class QueryWorkBudget:
    """One mutable, non-renewable allowance shared by a selected query tree."""

    def __init__(self, limit):
        if type(limit) is not int or limit < 0:
            raise ValueError("query work limit must be a non-negative integer")
        self._limit = limit
        self._spent = 0
        self._counts = None

    def size_for_presentation(self, per_sentence, sentences):
        """Set the one presentation limit when the packed sentence counts arrive."""
        limit = per_sentence * sentences
        if self._spent > limit:
            raise QueryWorkExhausted("work already spent exceeds the presentation allowance")
        self._limit = limit

    @classmethod
    def from_brackets(cls, table, *, row):
        """Transfer the input's spent allowance to the same symbolic meter."""
        result = cls(int(table.spent[row] + table.remaining[row]))
        result.require('bracket', int(table.spent[row]))
        return result

    @property
    def remaining(self):
        return self._limit - self._spent

    @property
    def spent(self):
        return self._spent

    @property
    def counts(self):
        return MappingProxyType({} if self._counts is None else dict(self._counts))

    def consume(self, kind, units=1):
        """Atomically spend a named amount, returning false on overdraw."""
        if not isinstance(kind, str) or not kind:
            raise ValueError("query work requires a named cost")
        if type(units) is not int or units < 0:
            raise ValueError("query cost must be a non-negative integer")
        if units > self.remaining:
            return False
        self._spent += units
        if units:
            if self._counts is None:
                self._counts = Counter()
            self._counts[kind] += units
        return True

    def require(self, kind, units=1):
        """Spend or raise without partially changing the allowance."""
        if not self.consume(kind, units):
            raise QueryWorkExhausted("shared query work_budget exhausted")


def capture_limits(work, max_nodes, max_records):
    """Tighten capture limits to leave shared work for a structural proof.

    These are local caps only: capture, traversal, and nested calls still
    charge the same meter.  Standalone readers retain their explicit limits.
    """
    if work is None:
        return max_nodes, max_records
    share = max(1, work.remaining // 3)
    return min(max_nodes, share), min(max_records, share)


class AttentionWork:
    """Device charges of one trial against its original per-stream meters.

    Only the retained trial publishes. Iteration is a cold inspection of
    the provisional charges and never modifies the source meters.
    """
    def __init__(self, meters, present, looks):
        import torch
        from Meaning import require_sentence_tensor
        self.meters = meters
        self.present = present
        self.looks = torch.where(present, looks.detach().long(), 0)
        self.reads = torch.zeros_like(self.looks)
        remaining = [meter.remaining for meter in meters]
        if remaining and min(remaining) == max(remaining):
            limits = torch.full_like(self.looks, remaining[0])
        else:
            limits = torch.tensor(remaining, dtype=torch.long, device='cpu').to(
                self.looks.device, non_blocking=True)
        self.available = limits - self.looks
        require_sentence_tensor((self.looks >= 0) & (self.available >= 0),
                                'invalid attention work allowance', QueryWorkExhausted, streams=True)

    def __len__(self):
        return len(self.meters)

    def __iter__(self):
        import torch
        from copy import copy
        counts = torch.stack((self.looks, self.reads), 1).tolist()
        for original, (looks, reads) in zip(self.meters, counts, strict=True):
            view = copy(original)
            view._counts = None if original._counts is None else original._counts.copy()
            view.require('look', looks)
            view.require('space-read', reads)
            yield view

    def allowed(self):
        return self.present & (self.available > self.reads)

    def charge_read(self, active):
        # Functional update keeps a speculative copy independent.
        self.reads = self.reads + active.long()

    def publish(self, packet):
        from Meaning import require_sentence_tensor
        require_sentence_tensor(self.reads <= self.available,
                                'attention read exceeds allowance', QueryWorkExhausted, streams=True)
        def charge(kind, counts):
            for meter, count in zip(self.meters, counts, strict=True):
                meter.require(kind, count)
        packet.report_counts(self.looks, lambda counts: charge('look', counts))
        packet.report_counts(self.reads, lambda counts: charge('space-read', counts))
