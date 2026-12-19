"""Ordered CPU byte encoding and bounded asynchronous host deliveries."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import torch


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
    def __init__(self, encode, workers, device='cpu'):
        self.encode = encode
        self.workers = workers
        self.device = torch.device(device)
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

    def publish(self, cursor, brick):
        self.dataset.restore_cursor(cursor)
        self.dataset.last_source_indices = brick.all_sources


def sentence_view(host, page, brick):
    """Keep the host lexer mirror aligned without reading the device."""
    from concurrent.futures import Future
    b, _, width = host.shape
    mirror = host.new_zeros(b, 1, width)
    for lane, row in enumerate(brick.lane_texts):
        offset = 0
        for slot, text in enumerate(row):
            if slot:
                mirror[lane, 0, offset] = ord(brick.separator)
                offset += 1
            mirror[lane, 0, offset:offset+len(text)] = host[lane, slot, :len(text)]
            offset += len(text)
    future = Future()
    future.set_result((mirror, page, None))
    return EncodedRows(brick.joined_texts, future)
