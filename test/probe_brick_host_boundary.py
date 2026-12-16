"""Fail on a host read during a measured training brick.

Forward benchmark arguments to bench_sentence_speed.py. Use --cpu-shortcuts
only for the separate CPU schedule diagnostic. The default follows accelerator
rules on CPU. No parameters or optimizer choices are changed by this probe.
"""
from contextlib import contextmanager, nullcontext
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from BreakPacket import BreakPacket
from HostReads import HostReads, accelerator_rules
import bench_sentence_speed


def main():
    cpu = '--cpu-shortcuts' in sys.argv
    if cpu:
        sys.argv.remove('--cpu-shortcuts')
    original, read = BreakPacket.brick, BreakPacket.read
    counts = []
    warm = True

    @contextmanager
    def measured(self, streams, device):
        nonlocal warm
        if self.device is not None or self.eager:
            with original(self, streams, device):
                yield self
            return
        if warm:
            warm = False
            with original(self, streams, device):
                yield self
            return
        census = HostReads()

        def transfer():
            census.phase = 'packet'
            try:
                return read(self)
            finally:
                census.phase = 'after'

        with patch.object(self, 'read', transfer), (nullcontext() if cpu else accelerator_rules()), census:
            with original(self, streams, device):
                yield self
        counts.append(census)
        print('Reads before / at / after packet', *(census.count(p) for p in ('brick', 'packet', 'after')))
        for site, n in census.reads.most_common():
            print(n, *site)

    with TemporaryDirectory() as output, patch.object(BreakPacket, 'brick', measured):
        args = list(sys.argv)
        for key, value in (('--output', output), ('--mode', 'steady')):
            if not any(arg == key or arg.startswith(key + '=') for arg in args):
                args.extend((key, value))
        with patch.object(sys, 'argv', args):
            bench_sentence_speed.main()
    if not counts:
        raise AssertionError('No training brick measured after warmup')
    for census in counts:
        census.assert_boundary()


if __name__ == '__main__':
    main()
