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
import csv
import json
from pathlib import Path
import atexit
from collections import Counter

import torch
from torch.fx.experimental.proxy_tensor import get_proxy_mode

# Timing-only diagnostics never enable the tensor-reporting hooks below.
# The benchmark owns the buffer and drains it once, after all workers join.
timing = None
_sink = None
_path = None

ROUND_CSV_FIELDS = ('sentence', 'lane', 'step', 'operator', 'push', 'motor', 'rule', 'tree', 'reverse', 'done')
_csv_sink = None
_csv_path = None
_csv_buffer = []
_csv_sentence = 0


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


def configure_round_csv(path):
    """Open the always-on buffered inter-sentence CSV operator log.
    A new path truncates and writes the header; the same path keeps the open log."""
    global _csv_sink, _csv_path, _csv_buffer, _csv_sentence
    path = str(path).strip() if path is not None else ''
    if not path:
        from util import ProjectPaths
        path = str(Path(ProjectPaths.OUTPUT_DIR) / 'rounds.csv')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if path == (_csv_path or ''):
        return
    close_round_csv()
    if path:
        _csv_sink = open(path, 'w', newline='')
        _csv_path = path
        _csv_buffer = []
        _csv_sentence = 0
        csv.writer(_csv_sink).writerow(ROUND_CSV_FIELDS)
        _csv_sink.flush()


def round_csv_on():
    if torch.compiler.is_compiling() or _csv_sink is None:
        return False
    return get_proxy_mode() is None


def next_round_sentence():
    """Return the 0-based sentence index for the next buffered block and advance it."""
    global _csv_sentence
    index = _csv_sentence
    _csv_sentence += 1
    return index


def buffer_round_rows(rows):
    """Append per-timestep round tuples to the in-memory inter-sentence buffer."""
    _csv_buffer.extend(rows)


def flush_round_csv():
    """Write all buffered per-timestep rows once at the inter-sentence boundary."""
    if _csv_sink is None or not _csv_buffer:
        return
    csv.writer(_csv_sink).writerows(_csv_buffer)
    _csv_buffer.clear()
    _csv_sink.flush()


def close_round_csv():
    """Flush pending rows, close the CSV sink, and reset buffer state."""
    global _csv_sink, _csv_path, _csv_buffer, _csv_sentence
    if _csv_sink is not None:
        flush_round_csv()
        _csv_sink.close()
    _csv_sink = _csv_path = None
    _csv_buffer = []
    _csv_sentence = 0


def read_round_csv(path):
    """Read all rows from a round CSV file as dicts."""
    with open(path, newline='') as source:
        return list(csv.DictReader(source))


def operators_used(path, *, sentence=None):
    """Count operator occurrences logged in a round CSV file (optionally for one sentence)."""
    counts = Counter()
    for row in read_round_csv(path):
        if sentence is not None and int(row['sentence']) != int(sentence):
            continue
        counts[row['operator']] += 1
    return counts


atexit.register(close_round_csv)
