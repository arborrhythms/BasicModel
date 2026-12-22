"""Offline suffix oracle for comparing local updates on supplied trajectories."""
import torch
from ViterbiCredit import DecisionBatch


class Trajectory(DecisionBatch):
    @classmethod
    def empty(cls, like, capacity, lanes, width):
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(capacity, lanes, *shape, dtype=dtype, device=like.device)
        return cls(zeros(width), zeros(dtype=torch.long)-1, zeros(),
                   zeros(dtype=torch.long), zeros(dtype=torch.bool), zeros(dtype=torch.long)-1)

    def parallel(self, roots):
        # Extra actions are intake, understand and one unary per root.
        shape = (*self.active.shape, roots + 2)
        return self._replace(concurrent=self.action.new_full(shape, -1),
                             nodes=self.action.new_full((*shape[:2], roots + 4), -1))

    def record(self, turn, features, action, cost, episode, active, motor, concurrent=None, nodes=None, *, write_if=None):
        """Seat each lane in its own sentence page, including asynchronous closes."""
        cap, width = self.active.shape
        batch = action.size(0)
        lane = torch.arange(batch, device=action.device)
        page = episode.clamp(0, width // batch - 1)
        # The stream limit forces close before cap. Park inactive writes
        # outside the live prefix so padding cannot overwrite the last action.
        slot = torch.where(active, turn, cap - 1) * width + page * batch + lane

        def put(bank, value):
            flat = bank.flatten(0, 1)
            return flat.index_copy(0, slot, value.detach().to(bank)).view_as(bank)

        if write_if is None:
            state = put(self.state, features)
        else:
            # Only the ordinary no-grad loop owns a private journal. Preserve
            # even the padding slots on a frozen tick, with a lane-sized read.
            state = self.state
            flat = state.flatten(0, 1)
            rows = torch.where(write_if, features.detach().to(state), flat.index_select(0, slot))
            flat.index_copy_(0, slot, rows)
        return Trajectory(state, put(self.action, torch.where(active, action, -1)),
                        put(self.cost, cost), put(self.episode, episode), put(self.active, active),
                        put(self.motor, torch.where(active, motor, -1)), self.chain,
                        None if concurrent is None else put(self.concurrent, concurrent),
                        None if nodes is None else put(self.nodes, nodes))
