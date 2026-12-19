"""What a brick found wrong, held on the device and read once at its break.

Inside a brick a failed check does not stop the program. It sets one bit of
the stream it concerns (:meth:`BreakPacket.require`), and that stream is left
out of what the brick commits (:meth:`BreakPacket.sound`). The environment
reads the whole packet once, before the parameters move, and raises the first
failure. A check made after that read waits for the next brick's packet, or for
:meth:`BreakPacket.settle`, which the environment calls before it ends an epoch
or writes a checkpoint. With ``eager`` a check raises where it stands.
"""
from contextlib import contextmanager, ExitStack
from contextvars import ContextVar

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


class BreakPacket:
    def __init__(self, *, eager=False):
        self.eager = eager
        self._transaction = None
        self.reads = 0
        self.streams, self.device = 0, None
        self._pending, self._flags, self._failed = [], [], None
        self._late, self._was_read = [], False
        self._reports = []
        self._identities = []
        self._rollback = {}

    @contextmanager
    def training_brick(self, streams, device):
        """End the training transaction before the optimizer mutates parameters."""
        if self.eager or self.device is not None:
            yield self
            return
        with ExitStack() as stack:
            stack.enter_context(self.brick(streams, device))
            self._training_scope = stack
            try:
                yield self
            finally:
                self._training_scope = None

    def on_rejection(self, owner, snapshot):
        """Keep one device undo operation per mutable graph, not per edge."""
        if owner not in self._rollback:
            self._rollback[owner] = snapshot()

    def before_step(self):
        scope = getattr(self, '_training_scope', None)
        if scope is not None:
            scope.close()

    @contextmanager
    def brick(self, streams, device):
        """Hold back the checks of one brick; what is left unread is read at its end."""
        if self.eager or self.device is not None:
            yield self
            return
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
                        self.read()
                except Exception as recorded:
                    raise recorded from exc
                raise
            if not self._was_read:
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
            self._identities.clear()
            self.device = None

    def settle(self):
        """Read what was recorded after the last brick's break."""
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
            bad = ~torch.stack(conditions).all(0)
            columns[code // _BITS] = columns[code // _BITS] | (bad.long() << (code % _BITS))
        self._failed, self._pending = torch.stack(columns, 1), []
        return self._failed

    def sound(self):
        """``[streams]``: the streams none of whose checks has failed."""
        failed = self._fold()
        if failed is None:
            return torch.ones(self.streams, dtype=torch.bool, device=self.device)
        return (failed == 0).all(1)

    def read(self):
        """The one host read of the packet. Raises the first recorded failure."""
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
        self._failed, self._flags, self._was_read = None, [], True
        if not parts:
            return
        self.reads += 1
        values = torch.cat(parts).tolist()
        # Normalize already assigned handles for either rollback or success.
        # No entry is created here. Only successful bricks publish reports.
        offset = width + len(flags)
        for _, decode in identities:
            decode(values[offset])
            offset += 1
        for (_, raises), value in zip(flags, values[width:width + len(flags)], strict=True):
            if value:
                raises()
        if not any(values[:width]):
            for report, publish in reports:
                stop = offset + report.numel()
                publish(values[offset:stop])
                offset = stop
            return
        words = width // self.streams
        checks = {code: key for key, code in _codes.items()}
        found = {}
        for at, value in enumerate(values[:width]):
            for bit in range(_BITS):
                if value >> bit & 1:
                    found.setdefault(at % words * _BITS + bit, []).append(at // words)
        code, streams = min(found.items())
        message, error = checks[code]
        raise error(message if len(streams) == self.streams else f'{message} (streams {streams})')
