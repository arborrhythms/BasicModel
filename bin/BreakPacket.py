"""What a brick found wrong, held on the device and read once at its break.

Inside a brick a failed check does not stop the program. It sets one bit of
the stream it concerns (:meth:`BreakPacket.require`), and that stream is left
out of what the brick commits (:meth:`BreakPacket.sound`). The environment
reads the whole packet once, before the parameters move, and raises the first
failure. A check made after that read waits for the next brick's packet, or for
:meth:`BreakPacket.settle`, which the environment calls before it ends an epoch
or writes a checkpoint. With ``eager`` a check raises where it stands.
"""
from contextlib import contextmanager
from contextvars import ContextVar

import torch

_BITS = 62
_open = ContextVar('open_break_packet', default=None)

# Each distinct check has one bit, given at its first use in this process.
_codes = {}


def current():
    """The packet of the brick that is running, or ``None`` outside one."""
    return _open.get()


def _code(message, error):
    return _codes.setdefault((message, error), len(_codes))


class BreakPacket:
    def __init__(self, *, eager=False):
        self.eager = eager
        self.reads = 0
        self._growth = []
        self._rollback = {}
        self.streams, self.device = 0, None
        self._pending, self._flags, self._failed = [], [], None
        self._late, self._was_read = [], False

    @contextmanager
    def brick(self, streams, device):
        """Hold back the checks of one brick; what is left unread is read at its end."""
        if self.eager or self.device is not None:
            yield self
            return
        self.streams, self.device = int(streams), torch.device(device)
        self._pending, self._late, self._was_read = self._late, [], False
        token = _open.set(self)
        try:
            try:
                yield self
            except Exception as exc:
                # What failed first may be why the brick could not go on.
                try:
                    self.read()
                except Exception as recorded:
                    raise recorded from exc
                raise
            if not self._was_read:
                self.read()
            self._late = [(code, condition.all()) for code, condition in self._pending]
            growth = self._growth
        except BaseException:
            for discard in reversed(self._rollback.values()):
                discard()
            raise
        finally:
            _open.reset(token)
            self._pending, self._flags, self._failed = [], [], None
            self.device = None
            self._growth = []
            self._rollback.clear()
        # Only a successful outer brick reaches here. Publish outside the
        # packet so nested admissions cannot requeue themselves.
        for publish in growth:
            publish()

    def watch_counts(self, counts):
        """Discard this brick's contributions to a scratch counter on failure."""
        key = id(counts)
        if key not in self._rollback:
            previous = counts.copy()

            def discard():
                counts.clear()
                counts.update(previous)

            self._rollback[key] = discard

    def at_break(self, publish):
        """Schedule a structural change after validation, in discovery order."""
        self._growth.append(publish)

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
        self._failed, self._flags, self._was_read = None, [], True
        if not parts:
            return
        self.reads += 1
        values = torch.cat(parts).tolist()
        for (_, raises), value in zip(flags, values[width:], strict=True):
            if value:
                raises()
        if not any(values[:width]):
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
