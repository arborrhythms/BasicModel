"""Terminal reference codes for ConceptAllocator's (part, whole) ties.

The checkpoint stores only the ties. Its ordinary clear/update rebuilds
the codes before publication. Keys are stable concept IDs, never seats.
"""
import torch


def _target(cid, pair):
    # Same precedence as the historical symbolic/LTM reference read.
    if pair is None:
        return cid
    for ref in pair:
        if isinstance(ref, int):
            return ref
    return cid


class ReferentCodes(dict):
    """Dict-compatible identity records with an eager terminal ID per source.

    A single write affects only its incoming references. Bulk load resolves
    each chain once. A cycle of distinct references has no terminal witness.
    """

    def __init__(self, pairs=()):
        super().__init__()
        self._sources = {}
        self._resolved = {}
        self._tables = {}
        self.update(pairs)

    def __reduce__(self):
        return type(self), (dict(self),)

    def _publish(self, changed):
        self._tables.clear()
        pending = list(changed)
        affected = set(pending)
        while pending:
            cid = pending.pop()
            self._resolved.pop(cid, None)
            for source in self._sources.get(cid, ()):
                if source not in affected:
                    pending.append(source)
                    affected.add(source)
        for cid in affected:
            path = set()
            while cid in self and cid not in self._resolved:
                target = _target(cid, self[cid])
                if target == cid:
                    self._resolved[cid] = cid
                    break
                if cid in path:
                    cid = -1
                    break
                path.add(cid)
                cid = target
            terminal = self._resolved.get(cid, cid)
            for source in path:
                self._resolved[source] = terminal

    def _unlink(self, cid):
        old = _target(cid, self[cid])
        sources = self._sources[old]
        sources.remove(cid)
        if not sources:
            del self._sources[old]

    def update(self, *args, **kwargs):
        incoming = dict(*args, **kwargs)
        for cid, pair in incoming.items():
            if cid in self:
                self._unlink(cid)
            super().__setitem__(cid, pair)
            self._sources.setdefault(_target(cid, pair), set()).add(cid)
        self._publish(incoming)

    def __setitem__(self, cid, pair):
        self.update({cid: pair})

    def __ior__(self, other):
        self.update(other)
        return self

    def setdefault(self, cid, default=None):
        if cid not in self:
            self[cid] = default
        return self[cid]

    def __delitem__(self, cid):
        self._unlink(cid)
        super().__delitem__(cid)
        self._publish((cid,))

    def pop(self, cid, *default):
        if cid not in self:
            return super().pop(cid, *default)
        pair = self[cid]
        del self[cid]
        return pair

    def popitem(self):
        if not self:
            raise KeyError('empty reference table')
        cid = next(reversed(self))
        return cid, self.pop(cid)

    def clear(self):
        super().clear()
        self._sources.clear()
        self._resolved.clear()
        self._tables.clear()

    def resolve(self, ids):
        """Map to terminals in one batched lookup without following links."""
        if not self._resolved:
            return ids
        key = ids.device, ids.dtype
        if key not in self._tables:
            self._tables[key] = ids.new_tensor(sorted(self._resolved.items())).T.contiguous()
        names, targets = self._tables[key]
        at = torch.searchsorted(names, ids.contiguous()).clamp_max(len(names) - 1)
        return torch.where(names[at] == ids, targets[at], ids)
