import torch
from brick_timing import summarize, Transfers


def test_two_intervals_include_different_work():
    events = []
    for b in range(2):
        for n, name in enumerate(('brick_begin', 'record_begin', 'record_end', 'scan_begin',
                                  'eval_end', 'commit_begin', 'commit_end', 'brick_end')):
            tick = b * 12 + n
            events.append(dict(brick=b, event=name, time_ns=tick*2000000, cpu_ns=tick*1000000))
        events.append(dict(brick=b, event='transfers', time_ns=(12*b+3)*2000000,
                           readbacks=2, uploads=3, readback_bytes=40, upload_bytes=24))
    _, row = summarize(events)
    assert (row['between_batches_ms'], row['between_batches_cpu_ms']) == (10, 5)
    assert (row['between_scans_ms'], row['between_scans_cpu_ms']) == (22, 11)
    assert row['commit_cpu_ms'] == 1 and row['opening_cpu_ms'] == 1
    assert (row['readbacks'], row['readback_bytes'], row['uploads'], row['upload_bytes']) == (2, 40, 3, 24)


def test_transfer_meter_counts_only_device_boundaries():
    meter = Transfers()
    meter.add('cpu', 'mps', 32)
    meter.add('mps', 'cpu', 16)
    meter.add('mps', 'mps', 8)
    meter.add('cpu', 'cpu', 4)
    assert meter.take() == dict(readbacks=1, uploads=1, readback_bytes=16, upload_bytes=32)
    assert not any(meter.take().values())
