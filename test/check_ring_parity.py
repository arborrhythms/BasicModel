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

    compiled = not sequential and args.engine != 'recorded'

    if compiled and args.engine == 'resident-cpu':
        # Exercise the real directory on an integrated checkout. The CPU
        # executor uses private copies for in-place ATen and returns the
        # extra validity lane expected at the MLX publication boundary.
        import NativeScan
        import ResidentMLX
        if not hasattr(ResidentMLX.Directory, 'run'):
            raise RuntimeError('resident tensor directory required')
        def cpu_page(graph, inputs, **kwargs):
            def execute_page(*xs, ticks):
                graph.rounds_0.count = ticks
                return (*graph(*(x.clone() for x in xs)), torch.tensor(True))
            execute_page.timings = {}
            return execute_page
        NativeScan.compile_page = cpu_page

    def unexpected_vm(*args):
        raise RuntimeError('compiled replay fell back to the recorded VM')

    def capture(self, *a, **kw):
        if compiled and args.engine in ('reference', 'reference-brick') and not records:
            from MLXTraining import ReferenceScan
            self._mlx_runtime = ReferenceScan()
            if args.engine == 'reference-brick':
                self._mlx_runtime.backend = 'inductor-brick'
        result = run(self, *a, **kw)
        if compiled:
            print('Scan receipt', self._mlx_runtime.last_call, flush=True)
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
        if args.parallel_wff:
            record['wff'] = digest(self._wff_statistics)
        if not canvases:
            raise RuntimeError('no stroke receipt')
        records.append(record)
        canvases.clear()
        return result

    dynamic = args.dynamic or (args.compare_admission and not sequential)
    argv = ['bench_tree_pump','--batch-size',str(args.batch_size),'--sentences-per-brick',
            str(args.depth),'--dynamic-batch-rounds' if dynamic else '--rounds-per-commit',
            str(args.rounds),'--bricks',str(args.bricks),
            '--seed',str(args.trial),'--no-backprop','--sigma-pi-cost-critic']
    if args.unexplained_mass:
        argv.append('--unexplained-mass')
    if args.parallel_wff:
        argv.append('--parallel-wff')
    with patch.object(sys,'argv',argv), patch.object(Attends,'run',observed), \
            patch.object(MemberCut,'_generator',generator), patch.object(BasicModel,'runBatch',capture), \
            patch.object(PumpPrograms,'run',ticks if sequential else unexpected_vm if compiled else PumpPrograms.run):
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
    p.add_argument('--compare-admission', action='store_true',
                   help='compare the cutoff schedule to dynamic refill, reject unequal prefixes')
    p.add_argument('--parallel-wff', action='store_true')
    p.add_argument('--unexplained-mass', action='store_true')
    p.add_argument('--dynamic', action='store_true', help='use dynamic admission for both runs')
    p.add_argument('--engine', default='recorded', choices=(
        'recorded', 'reference', 'reference-brick', 'resident-cpu', 'mlx-native', 'mlx-brick', 'inductor-round', 'inductor-brick'))
    p.add_argument('--trial',type=int)
    p.add_argument('--mode',choices=('sequential','replay'))
    args = p.parse_args()
    if args.dynamic and args.compare_admission:
        p.error('choose one policy comparison')
    if (args.dynamic or args.compare_admission) and args.engine == 'recorded':
        p.error('dynamic admission has no recorded VM, select a scan engine')
    if args.mode:
        return execute(args, args.mode=='sequential')
    args.out.mkdir(exist_ok=False, parents=True)
    trial = args.trial if args.trial is not None else secrets.randbits(32)
    print('trial',trial,flush=True)
    pages = []
    for mode in ('sequential','replay'):
        backend = 'none' if mode == 'sequential' or args.engine == 'recorded' else (
            'mlx' if args.engine.startswith('reference') else args.engine)
        if backend == 'resident-cpu':
            backend = 'mlx-brick'
        with (args.out/(mode+'.log')).open('w') as log:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--trial', str(trial), '--mode',mode],
                           env=dict(os.environ,PYTHONHASHSEED=str(trial),MODEL_COMPILE=backend), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        pages.append(json.loads((args.out/(mode+'.json')).read_text()))
    differences = [(i,key) for i,(left,right) in enumerate(zip(*pages,strict=True))
                   for key in left if left[key] != right[key]]
    if any(key in ('source', 'counts', 'ring') for _, key in differences):
        raise SystemExit(f'Unmatched admission prefixes {differences}')
    if differences:
        raise SystemExit(f'Ring divergence {differences}')
    print('Exact sequential tick parity',len(pages[0]),'bricks')


if __name__ == '__main__':
    main()
