"""Which reads inside a brick would wait for an accelerator.

On a CPU-only run every tensor says ``cpu``, so a device cannot tell a read of
the model's own data from a read of plain host data. This mode follows the
data instead. A tensor is host data when it was made with no device or with
the literal device ``'cpu'`` while the default device is suspended, when it
was copied to ``'cpu'`` by name, or when it was computed from host data alone.
Everything else (parameters, buffers and what is computed from them) stands
for accelerator data. Reading that as a Python value, or copying it to the
host, is one read.
"""
import collections
import inspect
import linecache
import os
import weakref
from contextlib import contextmanager, nullcontext

import torch
from torch.overrides import TorchFunctionMode, resolve_name
from torch.utils._pytree import tree_flatten

_VALUES = {'__bool__', '__int__', '__float__', '__index__', '__len_value__', 'item', 'tolist', 'numpy',
           '__contains__', 'equal', 'allclose', 'is_nonzero'}
_FACTORIES = {'tensor', 'zeros', 'ones', 'full', 'empty', 'arange', 'eye', 'rand', 'randn', 'randint', 'as_tensor',
              'from_numpy', 'linspace', 'randperm', 'frombuffer', 'scalar_tensor', 'tril_indices', 'triu_indices'}
_SIZED = {'nonzero', 'unique', 'masked_select', 'argwhere', 'unique_consecutive'}

_accelerator_rules = False


def free(value):
    """Whether reading ``value`` in Python costs no wait, so that a shortcut
    decided by its values may be taken: eager code on the CPU. The census
    skips a read whose line names this rule, in its code or in a ``# free(x)``
    note inside the branch the rule opened."""
    return (not torch.compiler.is_compiling() and not _accelerator_rules
            and value.device.type == 'cpu')


@contextmanager
def accelerator_rules():
    """Run CPU code by the rules of an accelerator: no such shortcut is taken."""
    global _accelerator_rules
    before, _accelerator_rules = _accelerator_rules, True
    try:
        yield
    finally:
        _accelerator_rules = before


class _ReplayRules:
    """A checkpoint can be replayed by several gradient requests."""

    def __init__(self):
        from BreakPacket import current
        self.packet = current()
        self.transaction = getattr(self.packet, '_transaction', None)
        self.rules = _accelerator_rules
        self.previous = []

    def __enter__(self):
        global _accelerator_rules
        from BreakPacket import replay
        scope = replay(self.packet, self.transaction)
        scope.__enter__()
        self.previous.append((_accelerator_rules, scope))
        _accelerator_rules = self.rules

    def __exit__(self, *exc):
        global _accelerator_rules
        _accelerator_rules, scope = self.previous.pop()
        scope.__exit__(*exc)


def checkpoint_context():
    """Replay under the schedule used at save time, even after a probe exits."""
    return nullcontext(), _ReplayRules()


class HostReads(TorchFunctionMode):
    """Count accelerator reads by ``(phase, site, how)``."""

    def __init__(self, host=()):
        super().__init__()
        self.reads = collections.Counter()
        self.stacks = collections.Counter()
        self.phase = 'brick'
        # Observing host provenance must not keep temporary graphs alive.
        self._host = weakref.WeakValueDictionary()
        for value in host:
            self.mark(value)

    def mark(self, value):
        """``value`` is kept on the host by design."""
        self._host[id(value)] = value
        return value

    def is_host(self, value):
        return id(value) in self._host

    def _read(self, how):
        frame = inspect.currentframe().f_back.f_back
        while frame is not None and ('/torch/' in frame.f_code.co_filename
                                     or frame.f_code.co_filename == __file__):
            frame = frame.f_back
        if frame is not None and 'free(' in linecache.getline(frame.f_code.co_filename, frame.f_lineno):
            return
        site = '?' if frame is None else (
            f'{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}:{frame.f_code.co_name}')
        self.reads[self.phase, site, how] += 1
        calls = []
        while frame is not None:
            if '/torch/' not in frame.f_code.co_filename:
                calls.append(f'{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno}:{frame.f_code.co_name}')
            frame = frame.f_back
        self.stacks[self.phase, tuple(calls)] += 1

    def count(self, phase='brick'):
        return sum(n for (where, *_), n in self.reads.items() if where == phase)

    def assert_boundary(self):
        """Fail with call sites for any device read outside the packet."""
        if self.count() or self.count('after') or self.count('packet') > 1:
            offenders = [f'{n} {phase} {site} {how}' for (phase, site, how), n
                         in self.reads.most_common()]
            raise AssertionError('Host reads at brick boundary:\n' + '\n'.join(offenders))

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        name = getattr(func, '__name__', '')
        if name == '__get__':
            # An attribute: a view keeps its source; sizes and dtypes are host facts.
            out = func(*args, **kwargs)
            if isinstance(out, torch.Tensor) and self.is_host(args[0]):
                self.mark(out)
            return out
        inputs = [v for v in tree_flatten((args, kwargs))[0] if isinstance(v, torch.Tensor)]
        live = [v for v in inputs if not self.is_host(v)]
        if live and name in _VALUES:
            self._read(name)
        elif live and name in _SIZED:
            # The size of the result is decided by values.
            self._read(name)
        device = kwargs.get('device', next((a for a in args if isinstance(a, str) and a == 'cpu'), None))
        copied = name in ('cpu', 'to') and (name == 'cpu' or device == 'cpu' and isinstance(device, str))
        if copied and live:
            self._read('copy')
        if name in ('copy_', 'fill_', 'index_copy_', 'masked_fill_') and live and self.is_host(args[0]):
            self._read('copy')
        out = func(*args, **kwargs)
        made = name in _FACTORIES and not inputs and (device is None or isinstance(device, str))
        if copied or made or (inputs and not live and (device is None or isinstance(device, str))):
            for value in tree_flatten(out)[0]:
                if isinstance(value, torch.Tensor):
                    self.mark(value)
        return out
