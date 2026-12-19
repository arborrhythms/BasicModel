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
