"""A reservoir snapshot, joined independently by each batch row."""
import torch
from SentenceCompose import select_paths, select_rows


def snapshot(value, *, live=False):
    if torch.is_tensor(value):
        return value.clone() if live else value.detach().clone()
    if isinstance(value, tuple):
        return tuple(snapshot(item, live=live) for item in value)
    if isinstance(value, dict):
        return {key: snapshot(item, live=live) for key, item in value.items()}
    raise TypeError(f'unsupported fork value: {type(value).__name__}')


def detached(value):
    return snapshot(value)


class SentenceFork:
    """Reservoir sampling costs no prefix replay.

    The single-backward route retains its prefix graph until the sentence's
    update; the separate route snapshots detached values.

    The greedy walk replaces a row's saved state with probability 1/k at its
    kth eligible decision. The explore walk joins that state at exactly that
    word and round. Before joining, a row performs no composition or deposit.
    Other rows may already be completing their suffix in the same batch.
    """
    def __init__(self, active, *, live=False, capacity=1):
        self.live = bool(live)
        self.count = torch.zeros_like(active, dtype=torch.long)
        self.word = torch.full_like(self.count, -1)
        self.slot = torch.full_like(self.count, -1)
        self.action = torch.full_like(self.count, -1)
        self.state = self.latches = None
        self.inverse_candidates = self.inverse_prefix = None
        self.explore = False
        self.selected = torch.zeros_like(active)
        self.joined = torch.zeros_like(active)
        self.taken = torch.zeros_like(active)
        self.current_rows = active.clone()
        self.phase = None
        self.reservoir = [None] * max(1, int(capacity))

    def loop_state(self, stm, lang, latches, compounds, closing_budget):
        """Reserve the same grammar prefix saved at an eligible operation inside a word."""
        if self.explore:
            return self.joined, self.taken
        if all(item is not None for item in self.reservoir):
            return self.count, tuple(self.reservoir)
        from torch.utils._pytree import tree_map
        # Only the operation values, relation flags, and case journal are local
        # to a word's three choices and its bounded closing.
        width = 3 + closing_budget
        case = lang[31:]
        if case:
            case = (*case[:3], case[3][:, :width], case[4][:, :width], case[5])
        row = self.selected
        state = (lang, stm, row, lang[7], lang[8], lang[9], lang[1:6],
                 *lang[12:19], lang[19][:, :width], lang[20], lang[21][:, :width],
                 lang[22], lang[23], lang[24], self.word, self.word, row, row,
                 lang[0], row[:, None], row[:, None], row, lang[25], case)
        empty = tree_map(torch.zeros_like, dict(state=state, latches=latches, inverse_prefix=compounds,
                                               word=self.word, slot=self.slot, action=self.action, valid=row))
        return self.count, tuple(empty if item is None else item for item in self.reservoir)

    def use_loop_state(self, packed):
        if self.explore:
            self.joined, self.taken = packed
        else:
            self.count, reservoir = packed
            self.reservoir = list(reservoir)

    def at_round(self, packed, compounds):
        """A local view. Changes to its reservoir become the next round's operands."""
        current = object.__new__(SentenceFork)
        current.__dict__.update(self.__dict__)
        current.inverse_candidates = compounds
        current.use_loop_state(packed)
        return current

    def record(self, choice, slot, state, *, word, latches):
        if self.explore:
            at = self.selected & self.current_rows & (self.slot == slot)
            self.taken |= at & choice.valid & (choice.action != self.action)
            return
        # A round no row records is a masked write: nothing is read back to
        # the host to skip it.
        eligible = self.current_rows & choice.valid & (choice.alternative_count > 0)
        self.count += eligible.long()
        # Algorithm R retains K distinct rounds. A later whole-path draw can
        # choose any remaining member uniformly without replaying a prefix.
        rank = (torch.rand_like(self.count, dtype=torch.float32) * self.count).long()
        if len(self.reservoir) == 1:
            take = (eligible & ((self.count <= 1) | (rank == 0)))[:, None]
        else:
            rank = torch.where(self.count <= len(self.reservoir), self.count - 1, rank)
            places = torch.arange(len(self.reservoir), device=rank.device)
            take = eligible[:, None] & (rank[:, None] == places)
        def _detach_only(value):
            if torch.is_tensor(value):
                return value if self.live else value.detach()
            if isinstance(value, tuple):
                return tuple(_detach_only(item) for item in value)
            if isinstance(value, dict):
                return {key: _detach_only(item) for key, item in value.items()}
            return value
        has_all_prior = all(item is not None for item in self.reservoir)
        if has_all_prior:
            state, latches = _detach_only(state), _detach_only(tuple(latches))
        else:
            state, latches = snapshot(state, live=self.live), snapshot(tuple(latches), live=self.live)
        prefix = None if self.inverse_candidates is None else self.inverse_candidates.snapshot()
        for i, prior in enumerate(self.reservoir):
            selected = take[:, i]
            saved = dict(state=state, latches=latches, inverse_prefix=prefix,
                word=torch.where(selected, torch.zeros_like(self.word) + word, -1),
                slot=torch.where(selected, torch.zeros_like(self.slot) + slot, -1), action=choice.action,
                valid=selected)
            if prior is not None:
                saved = {key: (None if value is None else select_rows(prior[key], value, selected))
                         for key, value in saved.items()}
                saved['valid'] = prior['valid'] | selected
            self.reservoir[i] = saved
        # Only a row whose reservoir took this round draws its departure
        # again; every other row keeps the departure it had.
        changed = take.any(-1)
        before = {key: getattr(self, key) for key in ('slot', 'state', 'latches', 'inverse_prefix', 'word', 'action')}
        self.choose(())
        for key, old in before.items():
            if old is not None:
                setattr(self, key, select_rows(old, getattr(self, key), changed))

    def choose(self, used):
        """Select an unused saved round; its marginal proposal is uniform."""
        from WalkTrials import departure_at
        slots = torch.stack([torch.full_like(self.slot, -1) if item is None else item['slot']
                             for item in self.reservoir], -1)
        eligible = torch.stack([torch.zeros_like(self.selected) if item is None else item['valid']
                                for item in self.reservoir], -1)
        if used:
            previous = torch.stack([draw['compose_round'] for draw in used], -1)
            eligible &= (slots[:, :, None] != previous[:, None, :]).all(-1)
        chosen = departure_at(eligible)
        self.slot = torch.where(chosen >= 0, slots.gather(1, chosen.clamp_min(0)[:, None])[:, 0], -1)
        occupied = [i for i, item in enumerate(self.reservoir) if item is not None]
        if not occupied:
            return self.slot
        for key in ('state', 'latches', 'inverse_prefix', 'word', 'action'):
            old = getattr(self, key)
            available = [i for i in occupied if self.reservoir[i][key] is not None]
            if not available:
                continue
            first = self.reservoir[available[0]][key]
            if len(available) == 1:
                value = first if old is None else select_rows(old, first, chosen == available[0])
            else:
                baseline = first if old is None else old
                values = [baseline] + [baseline if item is None or item[key] is None else item[key]
                                       for item in self.reservoir]
                value = select_paths(values, chosen + 1)
            setattr(self, key, value)
        return self.slot

    def start(self, draw):
        self.explore = True
        self.selected = draw['compose_round'] >= 0
        self.joined = draw['narrowing'].clone()
        self.taken.zero_()

    def begin_word(self, word, latches):
        if not self.explore:
            return latches
        take = self.selected & self.current_rows & (self.word == word)
        return (latches if self.latches is None else
                select_rows(tuple(latches), self.latches, take))

    def round_visits(self, word, slots, *, closing, width):
        """Read the retained departures for one phase in one transfer.

        A stream joins at its first matching round. Subsequent rounds no
        longer wait for it, even when two streams have different close slots.
        A policy graph belongs to every round containing a selected slot.
        """
        selected = self.selected[:, None] & (self.slot[:, None] == slots)
        waiting = self.selected & self.current_rows & ~self.joined
        joins = selected & waiting[:, None]
        if self.state is None:
            joins = torch.zeros_like(joins)
        visited = joins.long().cumsum(-1) > 0
        before = torch.nn.functional.pad(visited, (1, 0))[:, :-1]
        joins = joins & ~before
        pending = waiting & (self.word == word) & ((self.slot >= 3 * width) == closing)
        if self.phase is not None and closing != (self.phase == 'closing'):
            pending = torch.zeros_like(pending)
        waiting_here = (pending[:, None] & ~before).any(0)
        return torch.stack((waiting_here, joins.any(0), selected.any(0)), -1)

    def resume(self, slot, state, *, joining=True):
        if not self.explore or self.state is None:
            return state
        take = (self.selected & self.current_rows & ~self.joined & (self.slot == slot)
                & torch.as_tensor(joining, device=self.selected.device))
        self.joined |= take
        return select_rows(state, self.state, take)

    def mask(self, slot):
        if not self.explore:
            return None
        return torch.where(self.selected & (self.slot == slot), self.action, -1)

    def pending(self, word, *, closing, width):
        if not self.explore:
            return False
        if self.phase is not None and closing != (self.phase == 'closing'):
            return False
        return bool((self.selected & self.current_rows & ~self.joined & (self.word == word)
                     & ((self.slot >= 3 * width) == closing)).any())
