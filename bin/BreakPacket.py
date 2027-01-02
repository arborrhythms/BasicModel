"""What a brick found wrong, held on the device and read once at its break.

Inside a brick a failed check does not stop the program. It sets one bit of
the stream it concerns (:meth:`BreakPacket.require`), and that stream is left
out of what the brick commits (:meth:`BreakPacket.sound`). The environment
consumes the whole packet once before publishing updates. Local training
queues its device snapshot and overlaps the copy with sentence cleanup.
Failures are raised on the model thread before any queued writes. A check made after that read waits for the next brick's packet, or for
:meth:`BreakPacket.settle`, which the environment calls before it ends an epoch
or writes a checkpoint. With ``eager`` a check raises where it stands.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

_BITS = 62
_open = ContextVar('open_break_packet', default=None)

# Each distinct check has one bit, given at its first use in this process.
_codes = {}


def current():
    """The packet of the brick that is running, or ``None`` outside one."""
    return _open.get()


@contextmanager
def replay(packet, transaction):
    """Forward saved checks from an autograd worker to the originating brick."""
    if packet is None or transaction is None or packet._transaction is not transaction or current() is not None:
        yield
        return
    token = _open.set(packet)
    try:
        yield
    finally:
        _open.reset(token)


def _code(message, error):
    return _codes.setdefault((message, error), len(_codes))


@dataclass
class _Delivery:
    """One immutable device snapshot, owned until its transfer completes."""
    payload: torch.Tensor
    streams: int
    width: int
    flags: list
    identities: list
    reports: list
    publications: list = field(default_factory=list)
    host: torch.Tensor | None = None
    ready: object = None
    blocks: list = field(default_factory=list)
    rollback: tuple = ()

    def tensor_reports(self):
        from BrickBreak import unpack
        data = self.payload if self.host is None else self.host
        start = data.numel() - sum(size for size, _, _ in self.blocks)
        for size, layout, publish in self.blocks:
            publish(unpack(data[start:start+size], layout))
            start += size

    def prefetch(self):
        """Order one asynchronous copy after the producer on its own stream."""
        device = self.payload.device
        if device.type == 'mps':
            ready = torch.mps.event.Event()
            host = self.payload.to('cpu', non_blocking=True)
            ready.record()
        elif device.type == 'cuda':
            ready = torch.cuda.Event()
            host = torch.empty_like(self.payload, device='cpu', pin_memory=True)
            host.copy_(self.payload, non_blocking=True)
            ready.record(torch.cuda.current_stream(device))
        else:
            return
        self.host, self.ready = host, ready

    def values(self):
        if self.ready is not None:
            self.ready.synchronize()
        if self.host is None:
            self.host = self.payload.cpu()
        size = self.host.numel() - sum(size for size, _, _ in self.blocks)
        return self.host[:size].tolist()


class BreakPacket:
    def __init__(self, *, eager=False):
        self.eager = eager
        self._transaction = None
        self.reads = self.enqueued = 0
        # Completion counts and new addresses are inputs to the next
        # brick. One slot gives backpressure at that dependency.
        self._delivery = None
        self._queue_on_close = False
        self.streams, self.device = 0, None
        self._pending, self._flags, self._failed = [], [], None
        self._late, self._was_read = [], False
        self._reports = []
        self._blocks = []
        self._identities = []
        self._rollback = {}

    @contextmanager
    def training_brick(self, streams, device, *, queued=False):
        """End the training transaction before the optimizer mutates parameters."""
        if self.eager or self.device is not None:
            yield self
            return
        try:
            with ExitStack() as stack:
                stack.enter_context(self.brick(streams, device))
                self._training_scope = stack
                self._queue_on_close = queued
                try:
                    yield self
                finally:
                    self._training_scope = None
        except Exception as exc:
            try:
                self.drain(abort=True)
            except Exception as recorded:
                raise recorded from exc
            raise
        else:
            self.drain()
        finally:
            self._queue_on_close = False

    def on_rejection(self, owner, snapshot):
        """Keep one device undo operation per mutable graph, not per edge."""
        if owner not in self._rollback:
            self._rollback[owner] = snapshot()

    def before_step(self, *, wait_for_answer=False):
        scope = getattr(self, '_training_scope', None)
        if scope is not None:
            self._training_scope = None
            scope.close()
            if (self._delivery is not None and not wait_for_answer
                    and getattr(self, 'mlx_page', None) is None):
                self._delivery.prefetch()

    def final_ids(self, ids):
        """Read post-step answer ids with the sealed packet, leaving publication to drain."""
        delivery = self._delivery
        if delivery is None or delivery.host is not None or delivery.payload.device != ids.device:
            return ids.cpu()
        from BrickBreak import pack, unpack
        slab, layout = pack([ids])
        cut = delivery.payload.numel()
        host = torch.cat((delivery.payload, slab)).cpu()
        delivery.host = host[:cut]
        return unpack(host[cut:], layout)[0]

    def after_checks(self, publish):
        """Keep reports and writes in program order on the model thread."""
        if self._delivery is None:
            publish()
        else:
            self._delivery.publications.append(publish)

    def drain(self, *, abort=False):
        delivery, self._delivery = self._delivery, None
        if delivery is None:
            return
        self.reads += 1
        try:
            self._decode(delivery, delivery.values(), abort=abort)
        except BaseException:
            for undo in reversed(delivery.rollback):
                undo()
            raise
        if abort:
            for undo in reversed(delivery.rollback):
                undo()
        if not abort:
            for publish in delivery.publications:
                publish()

    @contextmanager
    def brick(self, streams, device):
        """Hold back the checks of one brick; what is left unread is read at its end."""
        if self.eager or self.device is not None:
            yield self
            return
        self.drain()
        self.streams, self.device = int(streams), torch.device(device)
        self._pending, self._late, self._was_read = self._late, [], False
        self._transaction = object()
        token = _open.set(self)
        try:
            try:
                yield self
            except Exception as exc:
                # What failed first may be why the brick could not go on.
                try:
                    if not self._was_read:
                        self.read(abort=True)
                except Exception as recorded:
                    raise recorded from exc
                raise
            if not self._was_read:
                if self._queue_on_close:
                    self._queue_on_close = False
                    self._delivery = self._pack()
                    if self._delivery is not None:
                        self._delivery.rollback = tuple(self._rollback.values())
                        self.enqueued += 1
                else:
                    self.read()
            self._late = [(code, condition.all()) for code, condition in self._pending]
        except BaseException:
            for undo in reversed(self._rollback.values()):
                undo()
            raise
        finally:
            self._rollback.clear()
            _open.reset(token)
            self._transaction = None
            self._pending, self._flags, self._failed = [], [], None
            self._reports.clear()
            self._blocks.clear()
            self._identities.clear()
            self.device = None

    def settle(self):
        """Read what was recorded after the last brick's break."""
        self.drain()
        if self.device is None and self._late:
            with self.brick(1, self._late[0][1].device):
                pass

    def require(self, condition, message, error=ValueError, *, streams=False):
        """Record ``condition``. It concerns every stream, or with ``streams``
        each row of its first dimension concerns the stream of that row."""
        condition = condition.detach()
        if streams and condition.ndim and condition.shape[0] == self.streams:
            condition = condition.reshape(self.streams, -1).all(1)
        elif condition.ndim:
            condition = condition.all()
        self._pending.append((_code(message, error), condition))

    def flag(self, failed, raises):
        """Record one device flag; ``raises()`` reports it if it is set."""
        self._flags.append((failed.detach().reshape(()), raises))

    def on_success(self, publish):
        """Defer a device-only update to successful delivery without extra payload."""
        if self._was_read or self.device is None:
            raise RuntimeError('publication requires an unread brick packet')
        self._reports.append((torch.empty(0, device=self.device, dtype=torch.long),
                              lambda _: publish()))

    def report_identity(self, identity, publish):
        """Decode one newly assigned transient for the cold token view."""
        if self._was_read or self.device is None:
            raise RuntimeError('identity requires an unread brick packet')
        self._identities.append((identity.detach().to(self.device).reshape(()), publish))

    def report_place_keys(self, keys, publish):
        """Publish the bounded first-Pi address keys at a successful break."""
        if self._was_read or self.device is None:
            raise RuntimeError('place keys require an unread brick packet')
        if keys.ndim != 2 or keys.dtype != torch.long:
            raise ValueError('expected integer rows of place keys')
        self._reports.append((keys.detach().to(self.device).flatten(), publish))

    def report_tensors(self, columns, publish):
        """Deliver typed columns through the same validated read as counts."""
        if self._was_read or self.device is None:
            raise RuntimeError('tensor reports require an unread brick packet')
        if not columns or any(x.device.type != self.device.type or (
                self.device.index is not None and x.device.index != self.device.index) for x in columns):
            raise ValueError('tensor reports require columns on the packet device')
        self._blocks.append((tuple(columns), publish))

    def report_counts(self, counts, publish):
        """Publish one integer count per stream alongside the checks at break."""
        if self._was_read or self.device is None:
            raise RuntimeError('counts require an unread brick packet')
        if counts.shape != (self.streams,) or counts.is_floating_point():
            raise ValueError('expected one integer count per stream')
        self._reports.append((counts.detach().to(device=self.device, dtype=torch.long), publish))

    def report_bit(self, bit, publish):
        """One decision for the next brick, delivered with this break."""
        if self._was_read or self.device is None:
            raise RuntimeError('a decision requires an unread brick packet')
        if bit.ndim or bit.dtype != torch.bool:
            raise ValueError('expected one boolean decision')
        self._reports.append((bit.detach().to(device=self.device, dtype=torch.long).reshape(1),
                              lambda values: publish(bool(values[0]))))

    def _fold(self):
        if not self._pending:
            return self._failed
        words = max(code for code, _ in self._pending) // _BITS + 1
        failed = self._failed
        if failed is None or failed.shape[1] < words:
            grown = torch.zeros(self.streams, words, dtype=torch.long, device=self.device)
            if failed is not None:
                grown[:, :failed.shape[1]] = failed
            failed = grown
        codes = {}
        for code, condition in self._pending:
            codes.setdefault(code, []).append(condition.to(self.device).expand(self.streams))
        columns = list(failed.unbind(1))
        for code, conditions in codes.items():
            # No journal-sized concatenation at the peak of publication.
            # A check is already reduced to one Boolean per lane at require().
            bad = ~conditions[0].bool()
            for start in range(1, len(conditions), 64):
                bad = bad | ~torch.stack(conditions[start:start + 64]).all(0)
            columns[code // _BITS] = columns[code // _BITS] | (bad.long() << (code % _BITS))
        self._failed, self._pending = torch.stack(columns, 1), []
        return self._failed

    def sound(self):
        """``[streams]``: the streams none of whose checks has failed."""
        failed = self._fold()
        if failed is None:
            return torch.ones(self.streams, dtype=torch.bool, device=self.device)
        return (failed == 0).all(1)

    def read(self, *, abort=False):
        """The one host read of the packet. Raises the first recorded failure."""
        self.drain()
        delivery = self._pack()
        if delivery is not None:
            self.reads += 1
            self._decode(delivery, delivery.values(), abort=abort)

    def _pack(self):
        failed, flags = self._fold(), self._flags
        width = 0 if failed is None else failed.numel()
        parts = [] if failed is None else [failed.reshape(-1)]
        if flags:
            parts.append(torch.stack([value.to(self.device) != 0 for value, _ in flags]).long())
        identities, self._identities = self._identities, []
        if identities:
            parts.append(torch.stack([identity for identity, _ in identities]))
        reports, self._reports = self._reports, []
        parts.extend(counts for counts, _ in reports)
        blocks = []
        if self._blocks:
            from BrickBreak import pack
            for columns, publish in self._blocks:
                slab, layout = pack(columns)
                parts.append(slab)
                blocks.append((slab.numel(), layout, publish))
            self._blocks.clear()
        self._failed, self._flags, self._was_read = None, [], True
        if not parts:
            return
        return _Delivery(torch.cat(parts), self.streams, width,
                         [raises for _, raises in flags],
                         [decode for _, decode in identities],
                         [(report.numel(), publish) for report, publish in reports], blocks=blocks)

    @staticmethod
    def _decode(delivery, values, *, abort=False):
        width, flags = delivery.width, delivery.flags
        identities, reports = delivery.identities, delivery.reports
        # Normalize already assigned handles for either rollback or success.
        # No entry is created here. Only successful bricks publish reports.
        offset = width + len(flags)
        for decode in identities:
            decode(values[offset])
            offset += 1
        for raises, value in zip(flags, values[width:width + len(flags)], strict=True):
            if value:
                raises()
        if not any(values[:width]):
            if abort:
                return
            for size, publish in reports:
                stop = offset + size
                publish(values[offset:stop])
                offset = stop
            if delivery.blocks:
                delivery.tensor_reports()
            return
        words = width // delivery.streams
        checks = {code: key for key, code in _codes.items()}
        found = {}
        for at, value in enumerate(values[:width]):
            for bit in range(_BITS):
                if value >> bit & 1:
                    found.setdefault(at % words * _BITS + bit, []).append(at // words)
        code, streams = min(found.items())
        message, error = checks[code]
        raise error(message if len(streams) == delivery.streams else f'{message} (streams {streams})')
