"""Per-stream FIFO of prepared basic-percept patterns for the compose loop."""
from typing import NamedTuple

import torch


class MotorBuffer(NamedTuple):
    prepared: tuple
    queued: tuple
    count: torch.Tensor

    @classmethod
    def empty(cls, columns):
        # A count, whatever the type of the rows it counts: it is carried by
        # the loop and must leave a round with the type it entered with.
        count = columns[0].new_zeros(columns[0].shape[0], dtype=torch.long)
        return cls(tuple(value[:, 0] for value in columns), columns, count)

    def available(self):
        ready = (self.prepared[0] >= 0).any(-1)
        return ready, ready & (self.count < self.queued[0].shape[1]), self.count > 0

    def prepare(self, pattern, rows):
        return self._replace(prepared=tuple(torch.where(rows[:, None], new.to(old), old)
                                            for old, new in zip(self.prepared, pattern)))

    def step(self, enqueue, dequeue, *, drop=None):
        """One operation per stream. Copy before reuse and consume in arrival order."""
        capacity = self.queued[0].shape[1]
        put = enqueue & (self.count < capacity) & (self.prepared[0] >= 0).any(-1)
        take = dequeue & (self.count > 0)
        remove = take if drop is None else take | (drop & (self.count > 0))
        slots = torch.arange(capacity, device=self.count.device)
        insert = put[:, None] & (slots == self.count[:, None])
        queued = tuple(torch.where(remove[:, None, None], old.roll(-1, 1),
                                   torch.where(insert[..., None], item[:, None], old))
                       for old, item in zip(self.queued, self.prepared))
        ready = self.prepare(tuple(col[:, 0] for col in self.queued), take)
        return ready._replace(queued=queued, count=self.count + put.long() - remove.long())

    def emission(self, rows):
        ids, activity, where = self.prepared
        return (torch.where(rows[:, None], ids, -1)[:, None], activity[:, None], where[:, None])
