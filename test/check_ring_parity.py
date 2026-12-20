"""Compare the recorded ring schedule to ordinary sequential ticks on the same pages.

Run in separate processes to isolate global registries. This is a correctness
audit. Do not use the digesting runs to estimate throughput.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys


def execute(args, sequential):
    import torch
    import bench_tree_pump
    import PumpPrograms
    from MemberCut import MemberCut
    from Models import BasicModel
    from SentenceAttends import Attends
    from unittest.mock import patch

    def digest(x):
        data = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return hashlib.sha256(data.numpy()).hexdigest()

    def ticks(step, state, budget, session, packet):
        for _ in range(budget):
            state = step(state)
        return state

    # Replay the member learner's independent entropy stream. No constant
    # initialization and no training draw is shared between different runs.
    new_generator = MemberCut._generator
    draws = []

    def generator(self, device):
        fresh = str(device) not in self._generators
        rng = new_generator(self, device)
        if fresh:
            path = args.out / ('initial-%d.bin' % len(draws))
            if sequential:
                path.write_bytes(rng.get_state().numpy().tobytes())
            else:
                rng.set_state(torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.uint8))
            draws.append(path)
        return rng

    run, attend = BasicModel.runBatch, Attends.run
    canvases, records = [], []

    def observed(self, *a, **kw):
        result = attend(self, *a, **kw)
        canvases.append(self._painted)
        return result

    def capture(self, *a, **kw):
        result = run(self, *a, **kw)
        ring = self._packed_replay.committed
        ledger = self._concept_owner().mtm.reference_ledger
        record = dict(source=digest(kw['batch_override'][0]),
                      counts=list(self._last_stream_completed),
                      reconstruction=float(self.primary_costs()['input_reconstruction']),
                      strokes=[[digest(x) for x in page] for page in canvases],
                      ring=[digest(x) for x in (ring.read, ring.written, ring.reset, ring.commits)],
                      mtm={name:digest(getattr(ledger,name+'_rows')[getattr(ledger,name+'_live')])
                           for name in ('name','entry','pending','event')},
                      parameters={name:digest(x) for name,x in self.named_parameters()})
        if not canvases:
            raise RuntimeError('no stroke receipt')
        records.append(record)
        canvases.clear()
        return result

    argv = ['bench_tree_pump','--batch-size',str(args.batch_size),'--sentences-per-brick',
            str(args.depth),'--rounds-per-commit',str(args.rounds),'--bricks',str(args.bricks),
            '--seed',str(args.trial),'--no-backprop','--sigma-pi-cost-critic']
    with patch.object(sys,'argv',argv), patch.object(Attends,'run',observed), \
            patch.object(MemberCut,'_generator',generator), patch.object(BasicModel,'runBatch',capture), \
            patch.object(PumpPrograms,'run',ticks if sequential else PumpPrograms.run):
        bench_tree_pump.main()
    if len(records) != args.bricks:
        raise RuntimeError('incomplete brick accounting')
    (args.out/(args.mode+'.json')).write_text(json.dumps(records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-size',type=int,default=2)
    p.add_argument('--depth',type=int,default=2)
    p.add_argument('--rounds',type=int,default=120)
    p.add_argument('--bricks',type=int,default=2)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trial',type=int)
    p.add_argument('--mode',choices=('sequential','replay'))
    args = p.parse_args()
    if args.mode:
        return execute(args, args.mode=='sequential')
    args.out.mkdir(exist_ok=False, parents=True)
    trial = args.trial if args.trial is not None else secrets.randbits(32)
    print('trial',trial,flush=True)
    pages = []
    for mode in ('sequential','replay'):
        with (args.out/(mode+'.log')).open('w') as log:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--trial', str(trial), '--mode',mode],
                           env=dict(os.environ,PYTHONHASHSEED=str(trial)), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        pages.append(json.loads((args.out/(mode+'.json')).read_text()))
    differences = [(i,key) for i,(left,right) in enumerate(zip(*pages,strict=True))
                   for key in left if left[key] != right[key]]
    if differences:
        raise SystemExit(f'Ring divergence {differences}')
    print('Exact sequential tick parity',len(pages[0]),'bricks')


if __name__ == '__main__':
    main()
