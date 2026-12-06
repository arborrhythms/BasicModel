"""Device indices for deriving concept forms from the basic percepts they
read (the order-zero Sigma's entries)."""
import torch


class FeatureTable:
    def __init__(self):
        self.revision = None
        self.inventory_revision = None

    def inventory(self, alloc, basic, like):
        # Callers can type an existing symbol or attach a word to an existing
        # percept in place. Include the memberships themselves in the key.
        retained_ids = ({cid for cid, kinds in alloc.symbol_types.items() if 'concept' in kinds}
                        | set(alloc.individuals) | set(alloc.form_regions.values())) - alloc.retired
        records = tuple((row, key) for layer in alloc._layers.values()
                        for row, key in layer._tensor_row_keys.items())
        revision = (records, retained_ids, tuple(basic.words.items()), like.device)
        if revision != self.inventory_revision:
            retained, words = {}, {}
            for row, key in records:
                cid = key[1] if isinstance(key, tuple) else key
                retained[row] = cid in retained_ids
                words[row] = basic.words.get(cid, -1)
            self.retained = torch.zeros_like(like)
            self.fallback = torch.full_like(like, -1, dtype=torch.long)
            if records:
                rows = torch.tensor(list(retained), device=like.device)
                self.retained[rows] = like.new_tensor(list(retained.values()))
                self.fallback[rows] = rows.new_tensor(list(words.values()))
            self.inventory_revision = revision
        return self.retained, self.fallback

    def refresh(self, owner, basic, device):
        sigma = getattr(owner, 'order_zero', None)
        reads = None if sigma is None else (id(sigma.value), sigma.value._version, sigma.nnz)
        revision = (reads, id(basic), basic.revision, device)
        if revision == self.revision:
            return
        pairs = {(row, percept): weight for row, percept, weight in owner.order_zero_reads()}
        keys = sorted(pairs)
        def indices(items):
            return torch.tensor(items, dtype=torch.long, device=device)
        self.rows = indices([row for row, _ in keys])
        self.percepts = indices([percept for _, percept in keys])
        self.weights = torch.tensor([pairs[key] for key in keys], device=device).reshape(-1)
        self.towers = []
        self._tower_kinds = []
        id_w = basic.identity_width
        for side in (0, 1):
            percepts, members = [], []
            for percept, pair in enumerate(basic.occurrences[:len(basic.index)]):
                for member in pair[side]:
                    percepts.append(percept)
                    members.append(member)
            self.towers.append((indices(percepts), indices(members)))
            has_val = any(m < -id_w for m in members)
            has_nat = any(m >= -id_w for m in members)
            self._tower_kinds.append((has_val, has_nat))
        # Percept IDs are issued in increasing order. Their positions in
        # this index are the physical seats in the owning place table.
        self.place_ids = indices(list(basic.place_rows))
        self.revision = revision

    def codes(self, basic, percepts, band=0):
        """Max of each percept's parts and min of its wholes, including empty
        wholes; with ``basicFullMatrices`` the row's weights on the what
        columns (``BasicPercepts.what_weights``); a place's, the what its row
        keeps (nothing where it keeps none). With ``band``, each row's where and when entries appended
        (``BasicPercepts.place_code``)."""
        if not len(percepts):
            return basic.value_codes.new_empty(0, basic.width + int(band))
        from Meaning import require_sentence_tensor
        require_sentence_tensor(((percepts >= 0) & (percepts < len(basic.index))).all(),
                                'unavailable basic percept reference')
        if basic.full:
            result = basic.what_weights(percepts).to(basic.value_codes)
        else:
            lookup = percepts.new_full((len(basic.occurrences),), -1)
            lookup[percepts] = torch.arange(len(percepts), device=percepts.device)
            blocks = []
            sentinel = len(percepts)
            for side, ((parents, members), width, kind_hint) in enumerate(zip(
                    self.towers, (basic.identity_width, basic.property_width), self._tower_kinds)):
                if not width:
                    blocks.append(basic.value_codes.new_empty((len(percepts), 0)))
                    continue
                block = basic.value_codes.new_full((len(percepts) + 1, width), float(side))
                if parents.numel():
                    target = lookup[parents]
                    selected = target >= 0
                    if side and basic.whole is None and kind_hint[1]:
                        require_sentence_tensor(~(selected & (members >= -basic.identity_width)).any(),
                                                'basic percept property read requires its WholeSpace')
                    dummy = 0 if kind_hint[1] else -basic.identity_width - 1
                    safe_refs = torch.where(selected, members, dummy)
                    codes = (basic.whole_codes(safe_refs, kind_hint=kind_hint) if side
                             else basic.part_codes(safe_refs, kind_hint=kind_hint))
                    dest = torch.where(selected, target, sentinel)
                    block.scatter_reduce_(0, dest[:, None].expand_as(codes), codes,
                                          reduce='amin' if side else 'amax', include_self=False)
                blocks.append(block[:len(percepts)])
            result = torch.cat(blocks, -1)
        # A place's row has no parts and no wholes to be read from, and
        # keeps no what (:meth:`BasicPercepts.code`).
        if len(self.place_ids):
            seats = torch.searchsorted(self.place_ids, percepts.contiguous()).clamp_max(len(self.place_ids) - 1)
            result = torch.where((self.place_ids[seats] == percepts)[:, None], 0., result)
        if band:
            result = torch.cat((result, basic.place_code(percepts, band).to(result)), -1)
        return result

    def forms(self, owner, rows, fallback, band=0):
        basic = owner.basic_percepts
        self.refresh(owner, basic, rows.device)
        lookup = rows.new_full((owner.nVectors,), -1)
        lookup[rows] = torch.arange(len(rows), device=rows.device)
        target = lookup[self.rows]
        present = target >= 0
        # A member's weight, then the percept chart.
        weights = self.weights[present].to(torch.promote_types(torch.float32, basic.value_codes.dtype))
        positive = weights > 0
        target, weights = target[present][positive], weights[positive].to(basic.value_codes)
        percepts = self.percepts[present][positive]
        counts = torch.bincount(target, minlength=len(rows))
        fallback = torch.where(counts == 0, fallback, -1)
        selected = fallback >= 0
        requested, inverse = torch.unique(torch.cat((percepts, fallback[selected])), return_inverse=True)
        codes = self.codes(basic, requested, band)
        forms = basic.value_codes.new_zeros(len(rows), basic.width + int(band))
        forms[selected] = codes[inverse[len(percepts):]]
        # Match the native sum's reduction length and order exactly. Padding
        # unequal lists or accumulating one float at a time can change the last bit.
        counts_list = counts.tolist()
        start = 0
        by_count = {}
        row_starts = []
        for idx, c in enumerate(counts_list):
            row_starts.append(start)
            if c > 0:
                by_count.setdefault(c, []).append(idx)
            start += c
        for count, group_rows in by_count.items():
            group = rows.new_tensor(group_rows)
            starts = rows.new_tensor([row_starts[i] for i in group_rows])
            take = starts[:, None] + torch.arange(count, device=rows.device)
            weight = weights[take]
            forms[group] = ((codes[inverse[take]] * weight[..., None]).sum(1) / weight.sum(1, keepdim=True)).clamp(0, 1)
        return forms
