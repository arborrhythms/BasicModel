"""The first layer: basic percepts as rows of a positive sparse Pi, concepts as a sparse Sigma.

A basic percept is one row of the first Pi over its parts and wholes. Its
value for a reading is the product of its members' memberships, each to the
power of its weight. Evidence at order zero is positive (item 1.4): a row is
read for, to a degree, and nothing is read against it. A sensory row can
participate before any concept names it. The Pi alone reads the percepts'
codes.

The concepts of order zero are a positive sparse Sigma over the rows' values,
each weight at or above zero, begun at the size of a small random value and
learned, as at every order.
"""
import torch
from torch import nn

from Layers import EPS_LOG, SparsePositiveSVDLayer, membership_log


class SparsePositivePi(SparsePositiveSVDLayer):
    """The first Pi: the sparse positive Pi of basic percepts on ``SparsePositiveSVDLayer``.

    Row ``r`` is a basic percept and its members are keys of the percept
    tower (a part run or a whole), joined by the monotone log-domain product.
    Every row is allocated upfront in ``[nOutput, max_k]`` (with tied extension
    headroom via ``tied_next``), rebuilt from ``BasicPercepts`` on load, and
    indexed by member key for O(1) column lookup.
    """

    def __init__(self, rows, entries):
        rows, entries = int(rows), int(entries)
        if rows < 1 or entries < 1:
            raise ValueError('the sparse Pi needs room for rows and entries')
        max_k = max(1, (entries + rows - 1) // rows)
        headroom = max(4, rows // 4)
        n_in = max(1, min(entries, max(rows, 4096)))
        super().__init__(
            n_in,
            rows,
            max_k=max_k,
            n_candidates=0,
            max_svd_rank=512,
            tied_headroom=headroom,
            compact_svd=True,
        )
        # Sensory conjunctions are observed wholes, never dense candidates.
        self.register_buffer('row_owner', torch.arange(self.max_out, dtype=torch.long), persistent=False)
        self.entry_capacity = entries
        self.n_rows = 0
        self._fresh_tail = True
        self._nnz = 0
        self.members = {}
        self.keys = []
        self._row_member_keys = []
        self._col_rows = {}
        self._columns_stale = True

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # The parent BasicPercepts serializes the actual members.
        pass

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        self._row_member_keys = []
        # Discard legacy sensory feedback. The conceptual layers still own theirs.
        for name in ("candidate_weight", "candidate_gain"):
            state_dict.pop(prefix + name, None)

    @property
    def nnz(self):
        return self._nnz

    def member(self, key):
        """The id of a key of the percept tower, made on first use."""
        found = self.members.get(key)
        if found is None:
            found = self.members[key] = len(self.keys)
            self.keys.append(key)
            if found >= self.nInput:
                self.nInput = found + 1
        return found

    @staticmethod
    def _row_ids(member, keys):
        return list(dict.fromkeys(map(member, keys)))

    def append(self, keys, weight=1.0, weights=None):
        """Write the next row over its members at ``weight`` (or ``weights``)."""
        uniq = list(dict.fromkeys(keys))
        row = self.n_rows
        if row >= self.nOutput:
            raise OverflowError('the first Pi has no room for another row')
        if self._nnz + len(uniq) > self.entry_capacity:
            raise OverflowError('the first Pi has no room for another entry')
        ids = [self.member(k) for k in uniq]
        vals = [float(weight)] * len(ids) if weights is None else [float(w) for w in weights][:len(ids)]
        # Append owns the unused base rows. A short, deduplicated row
        # needs neither a device read to find free slots nor a scatter.
        # Out-of-order writes and tied extensions use the general writer.
        if self._fresh_tail and len(ids) <= self.max_k and len(vals) == len(ids):
            if ids:
                at = (row, slice(len(ids)))
                self.indices[at].copy_(torch.tensor(ids, dtype=self.indices.dtype, device='cpu'), non_blocking=True)
                self.mask[at].fill_(True)
                target = self.raw_values.data[at]
                if weights is None:
                    target.fill_(max(0., vals[0]))
                else:
                    target.copy_(torch.tensor([max(0., v) for v in vals], dtype=target.dtype,
                                              device='cpu'), non_blocking=True)
        else:
            for dest_row, _ in super().admit_all(row, ids, vals):
                if dest_row != row:
                    self.row_owner[dest_row] = row
        self.n_rows = row + 1
        self._nnz += len(ids)
        self._row_member_keys.append(uniq)
        self._columns_stale = True
        return row

    def refresh_members(self, rows):
        """Refresh a changed membership topology in the existing preallocated storage."""
        deduped = [list(dict.fromkeys(ks)) for ks in rows]
        if len(deduped) == self.n_rows:
            for row, ks in enumerate(deduped):
                if self.row_members(row) != ks:
                    break
            else:
                return
        total = sum(len(ks) for ks in deduped)
        if len(deduped) > self.nOutput or total > self.entry_capacity:
            raise OverflowError('the first Pi has no room for the refreshed topology')
        self.clear()
        # Publish the whole topology at once, as appending each row would.
        extensions, bases = self.write_rows([[(self.member(k), 1.0) for k in ks] for ks in deduped])
        if bases:
            owner = torch.arange(self.max_out, dtype=torch.long)
            owner[list(extensions)] = torch.tensor(bases, dtype=torch.long)
            self.row_owner.copy_(owner)
        self.n_rows = len(deduped)
        self._nnz = total
        self._row_member_keys = deduped
        self._columns_stale = True

    def row_members(self, row):
        """A row's entries across its base and tied extension rows."""
        idx = int(row)
        cached = self.__dict__.get('_row_member_keys')
        if cached is not None and len(cached) == self.n_rows and 0 <= idx < len(cached):
            return list(cached[idx])
        out = []
        for r in self.tied_chain(idx):
            for s in range(self.max_k):
                if bool(self.mask[r, s]):
                    out.append(self.keys[int(self.indices[r, s])])
        return out

    def _index_columns(self):
        self._columns_stale = False
        col_rows = {}
        for row in range(self.n_rows):
            for r in self.tied_chain(row):
                for s in range(self.max_k):
                    if bool(self.mask[r, s]):
                        col_rows.setdefault(int(self.indices[r, s]), []).append(row)
        self._col_rows = col_rows

    def entries(self, device=None):
        """Return ``(row_of, col, weight)`` for every live entry across base and tied rows."""
        dev = self.indices.device if device is None else device
        n = int(self.active_out)
        mask = self.mask[:n].to(dev)
        rows = self.row_owner[:n].to(dev)[:, None].expand_as(mask)
        cols = self.indices[:n].to(dev)
        vals = self.weights()[:n].to(dev)
        if torch.compiler.is_compiling():
            flat_mask = mask.reshape(-1)
            return (
                rows.reshape(-1),
                torch.where(flat_mask, cols.reshape(-1), -1),
                torch.where(flat_mask, vals.reshape(-1), 0.),
            )
        return rows[mask], cols[mask], vals[mask]

    def rows_reading(self, key):
        """The rows that have ``key`` as an entry, by the column index."""
        member = self.members.get(key)
        if member is None:
            return []
        if self._columns_stale:
            self._index_columns()
        return list(self._col_rows.get(member, ()))

    def forward(self, memberships, rows=None, keys=None, *, mode='pi'):
        """The monotone log-domain product of ``rows``, or full layer forward when unkeyed."""
        if rows is None and keys is None:
            return super().forward(memberships, mode=mode)
        position = {key: index for index, key in enumerate(keys)}
        w_mat = self.weights()
        local, member, weights = [], [], []
        missing = set()
        for slot, row in enumerate(rows):
            has_entries = False
            for r in self.tied_chain(int(row)):
                for s in range(self.max_k):
                    if not bool(self.mask[r, s]):
                        continue
                    has_entries = True
                    key = self.keys[int(self.indices[r, s])]
                    if key not in position:
                        missing.add(slot)
                        continue
                    local.append(slot)
                    member.append(position[key])
                    weights.append(w_mat[r, s])
            if not has_entries:
                missing.add(slot)
        shape = (len(rows), *memberships.shape[1:])
        if not local:
            return memberships.new_zeros(shape)
        device = memberships.device
        local_t = torch.tensor(local, dtype=torch.long, device=device)
        member_t = torch.tensor(member, dtype=torch.long, device=device)
        weight_t = torch.stack(weights).to(memberships).reshape(-1, *([1] * (memberships.ndim - 1)))
        gathered = memberships.index_select(0, member_t)
        logs = membership_log(gathered) * weight_t
        summed = memberships.new_zeros(shape).index_add(0, local_t, logs)
        floor = (gathered <= EPS_LOG).to(memberships.dtype)
        absent = memberships.new_zeros(shape).index_add(0, local_t, floor) > 0
        value = torch.where(absent, torch.zeros_like(summed), torch.exp(summed))
        if missing:
            keep = torch.ones(len(rows), dtype=torch.bool, device=device)
            keep[list(missing)] = False
            value = value * keep.reshape(-1, *([1] * (value.ndim - 1)))
        return value

    @torch.no_grad()
    def admit_all(self, row, inputs, weights):
        """Force invalidation of host member-key cache when an entry is mutated directly."""
        dest = super().admit_all(row, inputs, weights)
        if row >= self.n_rows:
            self._fresh_tail = False
        self._row_member_keys = []
        return dest

    @torch.no_grad()
    def forget_zeroed(self, *, min_weight=2.0 ** -10):
        """Remove dormant entries below ``min_weight`` and keep ``nnz`` and column index in sync."""
        removed = super().forget_zeroed(min_weight=min_weight)
        if removed:
            self._nnz = max(0, self._nnz - removed)
            self._row_member_keys = []
            self._columns_stale = True
        return removed

    @torch.no_grad()
    def clear(self):
        self.indices.fill_(-1)
        self.mask.zero_()
        self.tied_next.fill_(-1)
        self.raw_values.data.zero_()
        self.row_owner.copy_(torch.arange(self.max_out, dtype=torch.long, device=self.row_owner.device))
        self.active_out = self.nOutput
        self._active_out_buf.fill_(self.nOutput)
        self._compact_svd_factors = None
        self._svd_active_buf.fill_(False)
        self._svd_active = False
        self.n_rows, self.members, self.keys = 0, {}, []
        self._fresh_tail = True
        self._row_member_keys = []
        self._nnz = 0
        self._col_rows = {}
        self._columns_stale = False


def read_word(evidence, mask, value, *, nonlinear=True):
    """The order-zero concept of a word at each of its locations: the Pi of
    its row, then the Sigma.

    ``evidence`` ``[B, N, K]`` holds the signed match of each of the word's
    basic percept's members (its run of parts and its wholes) at each
    location, and ``mask`` which are its members there. The Pi: the basic
    percept's presence is the product of its members' memberships, each
    read at zero or above, zero where one is at or below the floor. A basic
    percept has nothing against, and there is no Not at order zero. The
    Sigma: ``value`` ``[B, 1, 1]`` is the signed weight of one concept's
    entry on the row, the concept the row brought (the word's own concept),
    times the row's presence, -1 to 1, charted as the order-zero Sigma's own
    read is (``nonlinear``: through ``tanh``). Other concepts that read the row are read by
    the order-zero field, not here.
    """
    lanes = evidence.clamp(0, 1)
    held = mask
    logs = torch.where(held, membership_log(lanes), 0.).sum(-1)
    absent = (held & (lanes <= EPS_LOG)).any(-1) | ~held.any(-1)
    presence = torch.where(absent, 0., torch.exp(logs))
    read = value[..., 0].to(presence) * presence
    return torch.tanh(read) if nonlinear else read.clamp(-1., 1.)
