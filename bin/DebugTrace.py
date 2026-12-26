"""Debug hooks: one file, named by the model file, of what the model did.

``<architecture><debugTrace>path</debugTrace>`` names the file. With none
the hooks do nothing. A hook only reports: it supplies no choice and changes
no value. Each one is written

    if DebugTrace.on():
        DebugTrace.write('choice', action=action)

and each ``write`` is one JSON line, ``{"event": ..., ...}``, flushed as it
is written. A test reads the file with :func:`read`.

``on()`` is false whenever the code is being traced rather than run:
``torch.compile``, ``torch.export`` and ``torch.cond`` / ``torch.while_loop``
bodies (``torch.compiler.is_compiling``), and the ``make_fx`` capture of an
MLX page or scan (a proxy mode is active). The tracer is asked first, so in
a compiled graph the branch is a constant ``False``: no operation is
captured, no guard is placed on this module's state and no graph breaks.
Values become plain Python only inside ``write``, so a hook site computes
nothing when the hooks are off.
"""
import json

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

# Timing-only diagnostics never enable the tensor-reporting hooks below.
# The benchmark owns the buffer and drains it once, after all workers join.
timing = None
_sink = None
_path = None


def configure(path):
    """Name the file, or pass nothing to turn the hooks off. A new name
    starts a new file; the same name keeps the one that is open."""
    global _sink, _path
    path = str(path).strip() if path is not None else ''
    if path == (_path or ''):
        return
    close()
    if path:
        _sink, _path = open(path, 'w'), path


def close():
    global _sink, _path
    if _sink is not None:
        _sink.close()
    _sink = _path = None


def on():
    if torch.compiler.is_compiling() or _sink is None:
        return False
    return get_proxy_mode() is None


def _plain(value):
    if torch.is_tensor(value):
        return value.detach().to('cpu').tolist()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def write(event, **fields):
    """One line for one thing the model did. Call it only under :func:`on`."""
    _sink.write(json.dumps({'event': event, **{key: _plain(value) for key, value in fields.items()}}) + '\n')
    _sink.flush()


def read(path, event=None):
    """The lines of a debug file, each a dict, in the order written;
    those of one ``event`` where it is named."""
    with open(path) as source:
        lines = [json.loads(line) for line in source if line.strip()]
    return lines if event is None else [line for line in lines if line['event'] == event]
