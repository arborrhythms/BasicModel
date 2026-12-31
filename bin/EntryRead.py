"""Bounded reads of explicitly addressed or extension-recalled records."""
import math
import torch
from architecture import WHERE_WIRES


class EntryRead:
    @property
    def time(self):
        """Reconstruct the source times at the same boundary as entry_time."""
        return self.slots[:, :0] if self.when_start is None else self.slots[:, self.when_start:self.when_start+4]

    def place_match(self, where, batch):
        """Encode a perceptual cue once and compare complete stored ideas."""
        from GraphPump import located_value
        w = torch.as_tensor(where, device=self.slots.device, dtype=self.slots.dtype)
        if w.ndim == 1:
            w = w[None]
        if w.ndim != 2 or w.size(1) != WHERE_WIRES or len(w) not in (1, batch):
            raise ValueError(f'query address band requires {WHERE_WIRES} native coordinates')
        cue = located_value(w.new_zeros(len(w), 0), w, w.new_zeros(len(w), 4),
                            self.when_start, self.slots.size(1))
        mass = cue.square().sum(1, keepdim=True)
        overlap = cue @ self.slots[:len(self)].T
        return torch.where(mass > 0, (overlap / mass.clamp_min(1.e-12)).clamp(0., 1.), 1.)

    def entry_time(self, index):
        """The four time wires of a row as the idea holds them, for a
        seat's own time column in STM. They are no stamp of the write and
        no age is made of them."""
        if isinstance(index, tuple) or self.when_start is None:
            return self.slots.new_zeros(4)
        return self.time[int(index)]

    @torch.no_grad()
    def cued_rows(self, cue, *, references=(), retrieved=(), max_candidates=None,
                  max_records=32, work=None, stream=None, role_mask=None, episodic_frames=()):
        """Read explicitly addressed and recalled rows, preserving their relevance."""
        max_candidates = self.ltm_window if max_candidates is None else max_candidates
        for name, value in (('candidate', max_candidates), ('record', max_records)):
            if type(value) is not int or value < 0:
                raise ValueError(name + ' limit must be a nonnegative integer')
        if max_candidates > self.ltm_window:
            raise OverflowError('candidate limit exceeds constructed ltmWindow')
        from Memory import SYMBOL
        explicit = [self.location(ref) for ref in (*references, *retrieved)]
        for ref in cue.role_refs:
            if ref is not None and ref[0] == 'sym' and type(ref[1]) is int and ref[1] > 0:
                explicit.extend(('sym', row) for row in self.parts.rows_referencing(SYMBOL, ref[1]))
        recalled = {frame['index']: frame for frame in episodic_frames}
        candidates = list(dict.fromkeys(row for row in (*explicit, *recalled) if row is not None))
        incomplete = ['ltm_window'] if len(candidates) > max_candidates else []
        candidates = candidates[:max_candidates]
        scanned = len(candidates)
        if not scanned:
            return dict(value=(), records_scanned=0, incomplete=tuple(incomplete))
        found, read = [], 0
        for index in candidates:
            if len(found) >= max_records:
                break
            if index not in recalled and work is not None and not work.consume('record'):
                incomplete.append('work_budget')
                break
            record = recalled[index] if index in recalled else self.row(index)
            read += int(index not in recalled)
            if index not in recalled and isinstance(index, int):
                from MemoryActivity import accessed
                accessed(self, index)
            meaning = record['meaning']
            if meaning is None:
                continue
            # Content relevance belongs to the question's operator result.
            # An address permits a read; it supplies no resemblance score.
            found.append(dict(record,index=index,match=record.get('match',0.)))
        found.sort(key=lambda record:record['match'],reverse=True)
        return dict(value=tuple(found),records_scanned=read,
                    incomplete=tuple(dict.fromkeys(incomplete)))

    def recall_identities(self, frames, *, work, stream=0):
        """Re-enter chain identities in MTM; the returned head is the STM read."""
        owner_ref = getattr(self, '_concept_owner', None)
        if not callable(owner_ref):
            return ()
        owner = owner_ref()
        from Memory import OCCURRENCE, RELATION
        from ChainRead import envelope
        from RowTime import present_tick
        missing = []
        # The identity re-enters MTM at this recall: no tick is decoded
        # from the idea.
        tick = present_tick(self)
        for frame in frames:
            pending, seen = [frame['occurrence']], set()
            while pending:
                reference = pending.pop()
                if reference in seen:
                    continue
                seen.add(reference)
                if not work.consume('record'):
                    missing.append('identity_recall_limit'); break
                if reference[0] == 'sym':
                    pair = self.parts.reference_if_present(reference[1])
                    if pair is not None:
                        pending.extend(envelope(self, item) for item in pair)
                    continue
                if reference[0] != 'ltm':
                    continue
                row = self.location(reference)
                if row is None:
                    missing.append('unavailable_identity'); continue
                data = dict(self.raw_meaning_of(row).bindings)
                identity = self.referent_of(row)
                if identity is not None and identity[0] == 'ltm':
                    pending.append(identity)
                row_order = self.order_of_row(row)
                existing_tok = owner.mtm.token_of(reference)
                if existing_tok is None:
                    kind = identity[1] if identity is not None and identity[0] == 'sym' else None
                    where = self.slots[row,self.when_start-WHERE_WIRES:self.when_start] if self.when_start is not None and self.when_start >= WHERE_WIRES else None
                    native = kind if kind in owner.components.individual_ids else None
                    pool = owner.mtm
                    existing = pool.token_of(identity) if identity is not None and identity[0] == 'ltm' else None
                    if existing is None and native is not None:
                        existing = next((key for key, entry in pool.entries.items()
                                         if entry.native == native
                                         and entry.refinement.get('member_kind', 'reference') == 'reference'
                                         and entry.refinement.get('member_order', row_order) == row_order), None)
                    if existing is None:
                        existing = pool.open(reference, kind=kind, when=tick, where=where,
                            native=native, value=self.slots[row], reading=kind,
                            pending=kind is None and bool(data.get('_open_references') or data.get('_forward_references')))
                    else:
                        pool.bind(existing, reference, kind=kind, when=tick, where=where,
                            value=self.slots[row], reading=kind)
                    owner.mtm.record_link(reference, reference, stream, kind='reference', order=row_order)
                else:
                    entry_ref = owner.mtm.entries[existing_tok].refinement
                    owner.mtm.record_link(
                        reference, reference, stream,
                        kind=None if 'member_kind' in entry_ref else 'reference',
                        order=None if 'member_order' in entry_ref else row_order)
        return tuple(dict.fromkeys(missing))

    def push_recalled(self, frame, *, work, stream=0, cache=True):
        """Push one returned row at the end of the STM tree's vine, retaining
        its time. A row a node of the tree holds is not pushed again."""
        missing = []
        owner_ref = getattr(self,'_concept_owner',None)
        owner = owner_ref() if callable(owner_ref) else None
        stm = getattr(owner,'stm',None)
        if stm is None:
            return tuple(missing)
        from Memory import ParseFrontier as chunks
        from ChainRead import head_idea
        state = stm.state
        if not 0 <= stream < state[0].shape[0]:
            raise ValueError('query stream exceeds the constructed STM batch')
        gate = torch.arange(state[0].shape[0],device=state[0].device) == stream
        occurrence = frame['occurrence']
        location = self.location(occurrence)
        if location is None:
            raise ValueError('unavailable recalled occurrence')
        relation = isinstance(location,tuple)
        if not relation and getattr(self, '_has_trees', False) and int(self.tree_links[location, 0]):
            # Normal query ranking has selected a stored syntax tree. Install
            # the occurrence and ordered children together before exposing a
            # thought. A refused reservation does not consume identities.
            previous = chunks.vine(state)[stream].clone()
            recalled = stm.recall(self, owner.mtm, stream=stream, occurrences=(occurrence,), owner=owner)
            root = int(chunks.at(recalled)[stream])
            if root < 0 or recalled[chunks.REFS][stream, root, 0].tolist() != [chunks.OCCURRENCE, occurrence[-1]]:
                return ('stm_tree_full',)
            if torch.equal(previous, chunks.vine(recalled)[stream]):
                return ('held_in_stm',)
            if cache:
                missing.extend(self.recall_identities((frame,), work=work, stream=stream))
            from dataclasses import replace
            from ThoughtChunks import retain
            meaning = frame['meaning']
            data = dict(meaning.bindings)
            data.update(_rule_row=occurrence, _thought_witnesses=(occurrence, *frame.get('temporal_witnesses', ())),
                        _evidence_kind='retrieval')
            retain(stm, replace(meaning, bindings=data), tuple(recalled[chunks.WHEN][stream, root].tolist()),
                   stream, root, pair=frame['evidence'])
            return tuple(dict.fromkeys(missing))
        point = head_idea(self,location[1]) if relation else frame['point']
        if point is None:
            point = frame['meaning'].roles[0]
        point = point.detach().to(state[0]).clone()
        refs = state[chunks.REFS].new_zeros(state[0].shape[0],2,2)
        refs[:,0,0], refs[:,0,1] = (chunks.RELATION if relation else chunks.OCCURRENCE),occurrence[-1]
        already = ((state[chunks.REFS][stream,:,0] == refs[stream,0]).all(-1)
                   & chunks.held(state)[stream]).nonzero().flatten()
        if len(already):
            missing.append('held_in_stm')
            return tuple(dict.fromkeys(missing))
        if not bool(chunks.room(state)[stream]):
            return ('stm_tree_full',)
        from ThoughtChunks import _next_when
        # An idea keeps the time wires of its source. Its STM address can
        # reuse those wires only while they identify a single occupied node.
        # Different occurrences can have the same sensory time.
        read = (state[chunks.READ][stream] > 0).tolist()
        whens = state[chunks.WHEN][stream].tolist()
        occupied = {tuple(stamp) for live, stamp in zip(read, whens) if live}
        source_when = None if relation else frame['time'].to(state[chunks.WHEN])
        when = source_when
        while when is None or tuple(when.tolist()) in occupied:
            when = state[chunks.WHEN].new_tensor(_next_when(stm, stream))
        if self.when_start is not None:
            point[self.when_start:self.when_start+4] = when if relation else source_when
        if cache:
            missing.extend(self.recall_identities((frame,), work=work, stream=stream))
        token = owner.mtm.token_of(occurrence)
        entry = None if token is None else owner.mtm.entries[token]
        identity = -1 if entry is None else entry.symbol if entry.symbol is not None else entry.transient
        where = point.new_zeros(WHERE_WIRES) if self.when_start is None or self.when_start < WHERE_WIRES else point[self.when_start-WHERE_WIRES:self.when_start]
        state,index = chunks.deposit(state,point.expand(state[0].shape[0],-1),gate,
            refs=refs,order=frame['order'],identity=identity,where=where,when=when,
            perception=frame['evidence'])
        if int(index[stream]) < 0:
            missing.append('stm_tree_full')
            return tuple(dict.fromkeys(missing))
        from dataclasses import replace
        from ThoughtChunks import retain
        meaning = frame['meaning']
        data = dict(meaning.bindings)
        data.update(_rule_row=occurrence, _thought_witnesses=(occurrence, *frame.get('temporal_witnesses', ())),
                    _evidence_kind='retrieval')
        if relation:
            readings = frame.get('readings', ())
            data.update(_rule_row=occurrence, _rule_kind=('equal' if 'equality' in readings
                else 'implies' if 'conditional' in readings else 'part'))
        meaning = replace(meaning, bindings=data)
        if not relation and isinstance(location, int):
            from Extension import Node
            from EpisodicMemory import entry_set
            meaning = replace(meaning, extension=(Node(entry_set(self, location)),))
        when_vals = tuple(when.tolist())
        idx_val = int(index[stream])
        retain(stm, meaning, when_vals, stream,
               idx_val, pair=frame['evidence'])
        stm.set_state(state)
        return tuple(dict.fromkeys(missing))
