"""Ordered CPU byte encoding and bounded asynchronous host deliveries."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import torch


class StructuralOpening:
    """CPU-only cut evidence for one pending fixed-slot delivery.

    No learned table is read here. The owner verifies both masks again after
    publication. Split only the current runs containing the candidate byte.
    """
    def __init__(self, lanes, depth, width, masks, trace=None, index=None):
        from collections import Counter
        import re
        if trace is not None:
            trace.mark('next_prep_begin')
        from BasicPercepts import delivery_counts
        self.surfaces = [text.encode('ascii', 'replace').decode('ascii') for lane in lanes for text in lane]
        self.prefixes = delivery_counts(self.surfaces)
        self.masks = masks
        self.tokens = {}
        rows = []
        for lane in lanes:
            for text in lane:
                raw = text.encode('ascii', 'replace')[:width]
                self.tokens[text] = raw
                rows.append(raw)
            rows.extend([b''] * (depth - len(lane)))
        # Keep loss-side encodings private until Data.what resolves the
        # actual answers. Missing texts still go through the data encoder.
        self.tokens[''] = b''
        self.width = width
        self.tokens = {text: raw.ljust(width, b'\0') for text, raw in self.tokens.items()}
        self.longest = max(map(len, rows), default=0)
        self.presentations = len(rows)
        atoms, discard = masks
        split = re.compile(b'([' + re.escape(bytes(i for i in range(256)
                                                   if atoms[i] or discard[i])) + b'])')
        columns = sorted({x for row in rows for x in row if not (atoms[x] or discard[x])})
        self.counts = {('current',): Counter()}
        self.counts.update({('atom', x): Counter() for x in columns})
        self.entries = {}
        for row in rows:
            units = [x for x in split.split(row) if x and not discard[x[0]]]
            base = Counter(units)
            entry = {}
            present = set(row)
            for key, total in self.counts.items():
                if len(key) == 1 or key[1] not in present:
                    counts = base
                else:
                    byte = bytes([key[1]])
                    counts = Counter()
                    for unit in units:
                        parts = unit.split(byte)
                        if parts[0]:
                            counts[parts[0]] += 1
                        for part in parts[1:]:
                            counts[byte] += 1
                            if part:
                                counts[part] += 1
                total.update(counts)
                entry[key] = counts, sum(counts.values())
            address = row.replace(b'\0', b'')
            if address:
                self.entries.pop(address, None)
                self.entries[address] = entry
        self.cover = None
        if index is not None and max(map(len, self.surfaces), default=0) <= width:
            self.cover = index.activate(rows, depth)
        if trace is not None:
            trace.mark('next_prep_end')

    def answers(self, texts, data, device):
        from concurrent.futures import Future
        from data import Data
        if (data.inputLength != self.width or getattr(data.stringTensor, '__func__', None) is not Data.stringTensor
                or not texts or not all(text in self.tokens for text in texts)):
            return list(texts)
        packed = bytearray().join(self.tokens[text] for text in texts)
        host = torch.frombuffer(packed, dtype=torch.int8).view(len(texts), 1, self.width)
        delivery = Future()
        delivery.set_result((host, host.to(device), None))
        return EncodedRows(texts, delivery)


class EncodedRows(list):
    """A cursor tick owns its delivery, so provenance cannot drift on read-ahead."""
    def __init__(self, rows, delivery):
        super().__init__(rows)
        self._snapshot = tuple(rows)
        self.delivery = delivery

    def receive(self):
        if tuple(self) != self._snapshot:
            raise ValueError('input changed after submission')
        host, page, ready = self.delivery.result()
        if isinstance(page, torch.device):
            # Model-thread submission uses the same ordered stream as
            # the pump. No cross-thread event or host wait is necessary.
            return host, host.to(page, non_blocking=True)
        if ready is not None:
            # A stream dependency only. Reclaim host storage separately.
            ready.wait()
            if page.is_cuda:
                page.record_stream(torch.cuda.current_stream(page.device))
        return host, page


class InputWorkers:
    """A single FIFO transfer stream joins independent lane shards in order.

    Only the cursor owner submits. The bounded cursor queue limits pending
    jobs. A second bound keeps the DMA source alive through completion even
    if the caller drops an unread page or unwinds after a rejected brick.
    """
    def __init__(self, encode, workers, device='cpu', *, model_transfer=False):
        self.encode = encode
        self.workers = workers
        self.device = torch.device(device)
        self.model_transfer = model_transfer
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix='InputRows')
        self.transfer = ThreadPoolExecutor(1, thread_name_prefix='InputDelivery')
        self.pending = deque()
        self.stream = (torch.cuda.Stream(device=self.device) if self.device.type == 'cuda'
                       else None)

    def _encode(self, rows):
        return torch.stack([self.encode(item) for item in rows])

    def _retire(self):
        host, page, ready = self.pending[0]
        ready.synchronize()
        self.pending.popleft()

    def _deliver(self, jobs):
        host = torch.cat([job.result() for job in jobs], 0).unsqueeze(1)
        if self.device.type == 'cpu':
            return host, host, None
        if self.model_transfer and self.device.type == 'mps':
            # Recording a Metal event here can hold the GIL while the
            # model's stream is waiting to acquire it in index_select.
            return host, self.device, None
        if len(self.pending) >= self.workers:
            self._retire()
        if self.stream is not None:
            host = host.pin_memory()
            with torch.cuda.stream(self.stream):
                page = host.to(self.device, non_blocking=True)
                ready = self.stream.record_event()
        elif self.device.type == 'mps':
            ready = torch.mps.event.Event()
            page = host.to(self.device, non_blocking=True)
            ready.record()
        else:
            return host, host.to(self.device), None
        delivery = host, page, ready
        self.pending.append(delivery)
        return delivery

    def submit(self, rows):
        if not rows or not all(isinstance(row, str) for row in rows):
            return rows
        width = (len(rows) + self.workers - 1) // self.workers
        jobs = tuple(self.executor.submit(self._encode, tuple(rows[i:i+width]))
                     for i in range(0, len(rows), width))
        return EncodedRows(rows, self.transfer.submit(self._deliver, jobs))

    def close(self):
        self.executor.shutdown(wait=True)
        self.transfer.shutdown(wait=True)
        while self.pending:
            self._retire()


class SentenceProducer:
    """One bounded read-ahead delivery, with a private monotonic source cursor.

    Only receipt publication moves the checkpoint cursor. Prefetched CPU rows
    can be discarded on failure or restart without touching a live dataset.
    """
    def __init__(self, dataset, depth, workers, encode, **bounds):
        from copy import copy
        self.dataset = dataset
        self.cursor = copy(dataset)
        if dataset._stream_steps is not None:
            self.cursor._stream_steps = list(dataset._stream_steps)
        self.depth = depth
        self.workers = workers
        self.encode = encode
        self.bounds = bounds
        self.pending = None

    def fill(self):
        if self.pending is not None:
            return
        brick = self.cursor.sentence_stream_brick(self.depth, **self.bounds)
        if brick is None:
            return
        texts = [text for lane in brick.lane_texts for text in lane + ['']*(self.depth-len(lane))]
        delivery = self.workers.submit(texts) if self.workers else texts
        self.pending = brick, delivery, self.cursor.cursor_state()

    def take(self, device):
        self.fill()
        if self.pending is None:
            return None
        brick, delivery, cursor = self.pending
        self.pending = None
        # Never encode the next stage against the previous vocabulary.
        if not self.cursor._brick_boundary():
            self.fill()
        if self.workers:
            host, page = delivery.receive()
        else:
            host = torch.stack([self.encode(row) for row in delivery])[:, None]
            page = host.to(device)
        shape = len(brick.lane_texts), self.depth, -1
        return brick, host.view(*shape), page.view(*shape), cursor

    def publish(self, cursor, brick, completed=None):
        self.dataset.restore_cursor(cursor)
        self.dataset.last_source_indices = brick.all_sources


class SentenceRows(EncodedRows):
    """Physical slots with independent NUL termination, in FIFO order."""
    def __init__(self, host, page, brick):
        from concurrent.futures import Future
        self.sentences = brick.lane_texts
        delivery = Future()
        delivery.set_result((host, page, None))
        super().__init__([row[0] if row else '' for row in self.sentences], delivery)


class RefillProducer(SentenceProducer):
    """Prefetch vacant slots on a private cursor, across learning boundaries.

    The host mirror is needed for lexical staging. Device copies of unconsumed
    rows stay in SentenceReplay. Only the admitted prefix reaches the model.
    """
    def __init__(self, dataset, depth, workers, encode, *, commit_every=0, drain_on_first=False,
                 batch_rounds=0, rounds_per_commit=0, **bounds):
        super().__init__(dataset, depth, workers, encode, **bounds)
        self.drain_on_first = drain_on_first
        if batch_rounds < 0 or (batch_rounds and drain_on_first):
            raise ValueError('dynamic batching requires a positive round window without first-finisher drain')
        if rounds_per_commit and (batch_rounds or drain_on_first or rounds_per_commit < 0):
            raise ValueError('roundsPerCommit owns admission and drain')
        self.rounds_per_commit = rounds_per_commit
        self.batch_rounds = batch_rounds
        self.partial = drain_on_first or bool(batch_rounds or rounds_per_commit)
        self.group = depth * commit_every
        if rounds_per_commit and not self.group:
            # Four staged entries per lane plus a second delivery in flight.
            # The round window controls commits even when S is left at one.
            self.group = 4
        if batch_rounds and not self.group:
            self.group = min(16, 2 * depth)
        if not 0 <= self.group <= 16:
            raise ValueError('refillCommitEvery times sentencesPerBrick must be between 0 and 16')
        self.capacity = 2 * self.group if self.group else min(16, 2 * depth)
        self.queues = [[] for _ in range(dataset.num_streams)]
        self.inflight = None

    @property
    def retained(self):
        return [len(q) for q in self.queues]

    def fill(self):
        if self.pending is not None or (self.cursor._brick_boundary() and any(self.queues)):
            return
        free = [self.capacity - n for n in self.retained]
        if self.partial and self.inflight is not None:
            # Reserve space even if the entire offered prefix stays unread.
            free = [n-len(g) for n, g in zip(free, self.groups, strict=True)]
        if self.group:
            # One group in flight, one group being encoded by InputWorkers.
            free = [min(n, self.group) for n in free]
        if not any(free):
            return
        brick = self.cursor.sentence_stream_brick(self.group or self.capacity, refill_limits=free, **self.bounds)
        if brick is None:
            return
        # Transfer only arrivals. The next page can have a different
        # number of vacancies on every lane.
        rows = [text for lane in brick.lane_texts for text in lane]
        self.pending = brick, self.workers.submit(rows) if self.workers else rows

    def _prefix(self, queue):
        from StreamBrick import refill_deadline
        budget = self.bounds['attention_budget']
        target = refill_deadline(self.depth, budget) + budget // 8
        words = cost = count = 0
        for row in queue:
            width = self.bounds['word_counter'](row[0])
            limit = self.bounds.get('max_words')
            if limit is not None and words + width > limit:
                break
            if self.group:
                count += 1
                words += width
                if count == self.group:
                    break
                continue
            after = cost + min(budget, self.bounds.get('rounds_per_unit', 4) * width + 8)
            if count and abs(after - target) > abs(cost - target):
                break
            cost, words, count = after, words + width, count + 1
        if queue and not count:
            raise ValueError('first queued sentence exceeds occurrence capacity')
        if self.group and count < len(queue) and count >= self.depth:
            # Prefer page boundaries on capacity pressure. A single
            # oversized page can still drain by whole sentences.
            return count - count % self.depth
        return count

    def take(self, device):
        from ContinuousBrick import Arrivals
        from StreamBrick import StreamBrickBatch
        if self.inflight is not None:
            # Retry a rejected transaction with exactly its original page.
            return self.inflight
        self.fill()
        if self.pending is None and not any(self.queues):
            return None
        retained = self.retained
        batch = len(retained)
        if self.pending is not None:
            brick, delivery = self.pending
            self.pending = None
            if self.workers:
                host, page = delivery.receive()
                host, page = host[:, 0], page[:, 0]
            else:
                host = torch.stack([self.encode(row) for row in delivery])
                page = host.to(device)
            at = 0
            for lane, q in enumerate(self.queues):
                for entry in zip(brick.lane_texts[lane], brick.lane_sources[lane],
                                 brick.lane_hard_eos[lane], brick.steps_after[lane], strict=True):
                    q.append((*entry, host[at].clone()))
                    at += 1
            self.width = host.size(1)
            self.prototype = host[0].new_empty(0)
            self.stage = brick.start_stage
            self.starts = [old if prior else new for prior, old, new in zip(
                retained, getattr(self, 'starts', brick.start_steps), brick.start_steps, strict=True)]
        else:
            page = self.prototype.new_empty((0, self.width), device=device)
        new = [q[n:] for q, n in zip(self.queues, retained, strict=True)]
        arrivals = Arrivals(page, self.capacity, retained,
                             [[(len(x[0]), 1+int(x[2])) for x in q] for q in new])
        groups = []
        for q in self.queues:
            n = self._prefix(q)
            groups.append(q[:n])
            del q[:n]
        def column(i):
            return [[entry[i] for entry in group] for group in groups]
        bound = max(map(len, groups))
        if not bound:
            raise RuntimeError('no complete sentence fits the reading window')
        self.groups = groups
        stops = [self.drain_on_first and bool(group) for group in groups]
        packed = StreamBrickBatch([], column(0), column(1), column(2), column(3),
                                   self.starts, self.stage, stops, self.depth,
                                   continuous=True, batch_rounds=self.batch_rounds, rounds_per_commit=self.rounds_per_commit)
        self.starts = [g[-1][3] if g else old for g, old in zip(groups, self.starts, strict=True)]
        cursor = self.cursor.cursor_state()
        cursor['steps'] = self.starts.copy()
        host = self.prototype.new_zeros(batch, bound, self.width)
        for lane, group in enumerate(groups):
            if group:
                host[lane, :len(group)] = torch.stack([entry[4] for entry in group])
        self.inflight = packed, host, arrivals, cursor
        if not self.cursor._brick_boundary():
            self.fill()
        return self.inflight

    def publish(self, cursor, brick, completed=None):
        if self.inflight is None or self.inflight[0] is not brick or self.inflight[3] is not cursor:
            raise ValueError('stale continuous sentence receipt')
        if self.partial:
            if completed is None:
                raise ValueError('drain requires confirmed counts')
            for b, (n, group) in enumerate(zip(completed, self.groups, strict=True)):
                self.queues[b][:0] = group[n:]
                self.starts[b] = group[n-1][3] if n else brick.start_steps[b]
            cursor['steps'] = self.starts.copy()
        super().publish(cursor, brick)
        if self.partial:
            self.dataset.last_source_indices = [lane[:n] for lane, n in
                                                zip(brick.all_sources, completed, strict=True)]
        self.groups = self.inflight = None
