"""Standalone space-cut training benchmark for single-pump graph execution."""
from collections import Counter
import os
from pathlib import Path
import argparse
import json
import sys
import tempfile
import time

import pytest
import torch

from bench_sentence_speed import _build_model_and_data, _memory_snapshot, _sync
from HostReads import accelerator_rules
from Models import BasicModel
from SentenceAttends import Attends
from test_item10_sentence_bricks import _install_space_cut


def audit_critic(model, previous):
    """Boundary-only measurements. Match identities across compaction by durable name."""
    critic = model.attention.network.critic
    counts = critic.coverage.detach().cpu()
    store = model.ltm
    names = frozenset(store.row_names[:len(store)].tolist())
    prior_counts, prior_names = previous
    delta = counts - prior_counts
    coverage = {name: int(count) for name, count in zip(critic.names, delta.tolist(), strict=True)
                if count}
    return (counts.clone(), names), dict(device=str(critic.coverage.device), coverage=coverage,
        unobserved=[name for name, count in zip(critic.names, counts.tolist(), strict=True) if not count],
        occupied=len(names), retained=len(names & prior_names), admitted=len(names - prior_names),
        departed=len(prior_names - names))


def retention(device):
    """Boundary-only diagnostic. Count each Python-visible backing store once."""
    import gc
    def census():
        seen = {}
        for tensor in gc.get_objects():
            if type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.device.type != device.type:
                continue
            if tensor.layout == torch.strided:
                storage = tensor.untyped_storage()
                seen[storage._cdata] = storage.nbytes()
        return sum(seen.values()) / 2**20
    before = census()
    objects = gc.collect()
    return dict(before_mib=before, after_mib=census(), collected=objects)


def host_shares(trace, outside):
    """Inclusive caller wall times. Nested rows overlap and must not be summed."""
    import pstats
    sections = {
        'attends_begin': ('SentenceAttends.py', ('begin',)),
        'attends_close': ('SentenceAttends.py', ('end',)),
        'contact_and_record': ('SentenceAttends.py', ('advance',)),
        'record_dispatch': ('MLXTraining.py', ('__torch_dispatch__',)),
        'frontier_dense': ('FrontierValues.py', ('dense',)),
        'frontier_records': ('FrontierValues.py', ('records',)),
        'settle': ('LocalLearning.py', ('commit',)),
        'optimizer': ('Optimizer.py', ('step',)),
        'symbols': ('Models.py', ('_word_symbol_rows', '_word_symbol_concept_ids')),
        'pos': ('PartsOfSpeech.py', ('prepare_values',)),
        'present': ('Models.py', ('present',)),
        'draws': ('MLXTraining.py', ('_scan_draws',)),
        'strokes': ('LocalLearning.py', ('flush_strokes',)),
        'checks': ('BreakPacket.py', ('_fold', '_pack', '_decode')),
        'stem': ('Models.py', ('_lex_embed_stem',)),
        'reverse': ('FieldReverse.py', ('_reverse_core',)),
        'reading': ('Models.py', ('charge_reading',)),
        'rung': ('Spaces.py', ('_concept_rung_presence',)),
    }
    stats = pstats.Stats(trace).stats
    result = {}
    for key, (file, names) in sections.items():
        entries = [v for (path, _, name), v in stats.items()
                   if Path(path).name == file and name in names]
        seconds = sum(v[3] for v in entries)
        result[key] = dict(calls=sum(v[1] for v in entries), ms=round(seconds*1000, 3),
                           pct=round(100*seconds/outside, 3) if outside > 0 else None)
    # Attribute allocator waits at the Python call site, outside timed work.
    for operation in ('new_tensor', 'to'):
        uploads = []
        for (_, _, name), stat in stats.items():
            if not name.startswith(f"<method '{operation}' of 'torch."):
                continue
            for (path, line, caller), (calls, _, _, duration) in stat[4].items():
                uploads.append(dict(site=f'{Path(path).name}:{line}:{caller}',
                                    calls=calls, ms=round(duration * 1000, 3)))
        result[operation] = sorted(uploads, key=lambda row: -row['ms'])[:16]
    return result


def member_streams(states, warming):
    """Match admission entropy across rehearsal and measurement, fresh per trial."""
    from MemberCut import MemberCut
    from unittest.mock import patch
    original = MemberCut._generator
    index = 0

    def generator(self, device):
        nonlocal index
        fresh = str(torch.device(device)) not in self._generators
        rng = original(self, device)
        if fresh:
            if warming:
                states.append(rng.get_state())
            else:
                if index >= len(states):
                    raise RuntimeError('extra member generator after rehearsal')
                rng.set_state(states[index])
            index += 1
        return rng

    return patch.object(MemberCut, '_generator', generator)


def property_config(config, enabled):
    """Keep the production XML unchanged unless a paired arm is requested."""
    if enabled is None:
        return config
    import re
    tag = f'<propertySpace>{str(enabled).lower()}</propertySpace>'
    xml, count = re.subn(r'<propertySpace>.*?</propertySpace>', tag, config)
    return xml if count else config.replace('<architecture>', '<architecture>' + tag, 1)


def main(native=None, warming=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, required=True)
    parser.add_argument('--attention-budget', type=int,
                        help='Override the sentence budget for compiler scaling probes')
    parser.add_argument('--logical-streams', type=int,
                        help='split the same corpus windows across serial physical batches; bricks per group')
    parser.add_argument('--sentences-per-brick', type=int, default=1)
    parser.add_argument('--occurrence-capacity', type=int,
                        help='Override the packing capacity in the temporary benchmark XML')
    parser.add_argument('--sensory-cortex', type=int, help='Maximum attended occurrences per lane')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--commit-every', type=int, default=0,
                        help='group N pages per lane per commit (--bricks counts commits)')
    parser.add_argument('--rounds-per-commit', type=int, default=0)
    parser.add_argument('--check-drain', action='store_true',
                        help='compare .where against smaller tiles on identical wires outside the speed gate')
    parser.add_argument('--drain-elements', type=int,
                        help='force .where tile size in elements, zero for full scratch on small batches')
    parser.add_argument('--prewarm', action='store_true',
                        help='rehearse the full sequence on a throwaway model before measurement')
    parser.add_argument('--require-warm', action='store_true',
                        help='fail if a measured interval compiles a new Dynamo graph or native round')
    parser.add_argument('--dynamic-batch-rounds', type=int, default=0,
                        help='GPU lane refill window; commit-every bounds the available pages')
    parser.add_argument('--continuous-refill', action='store_true')
    parser.add_argument('--dynamic-cutoff', action='store_true',
                        help='treat dynamic rounds as a last-start deadline with a drain allowance')
    parser.add_argument('--pack-drain', action='store_true',
                        help='pick an admission horizon from complete sentence endpoints')
    parser.add_argument('--drain-first', action='store_true')
    parser.add_argument('--property-space', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--four-cortices', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--min-words-s', type=float, default=None,
                        help='Fail if STEADY words/s is below this floor')
    parser.add_argument('--attention-heads', type=int, default=None,
                        help='Number of idea/order heads emitted by Summit Attention (sets architecture.attentionHeads)')
    parser.add_argument('--two-way-pump', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--parallel-wff', action='store_true')
    parser.add_argument('--sigma-pi-cost-critic', action='store_true')
    parser.add_argument('--no-backprop', action='store_true', default=True)
    parser.add_argument('--no-branch-on-choice', action='store_true',
                        help='Compatibility spelling. Dispatch always stays on device.')
    parser.add_argument('--assess-every', type=int, help='Check fixed held-out two-form reading every N packed bricks')
    parser.add_argument('--bricks', type=int, default=2)
    parser.add_argument('--audit-critic', action='store_true',
                        help='report operator coverage and retained LTM names across brick boundaries')
    parser.add_argument('--audit-retention', action='store_true',
                        help='inventory live tensor storage before/after GC at the brick break')
    parser.add_argument('--gap-profile', type=Path,
                        help='profile owner-thread work between runBatch calls, excluding benchmark reporting')
    parser.add_argument('--host-profile', type=Path,
                        help='write per-brick cProfile files for attribution only (adds overhead)')
    parser.add_argument('--submit-every', type=int, default=None,
                        help='Record a nonblocking Metal event every N pumps (0 disables)')
    parser.add_argument('--timeline', action='store_true',
                        help='Measure dispatch, tail synchronization and synchronized host gap')
    parser.add_argument('--profile', action='store_true')
    parser.add_argument('--profile-submit', action='store_true',
                        help='Time exclusive host thread work without per-region synchronization')
    parser.add_argument('--profile-graph', action='store_true',
                        help='Time compiled graph regions and their enclosing pump phases separately')
    parser.add_argument('--profile-occupancy', action='store_true',
                        help='Add device reductions to --profile-graph to count nonzero work')
    parser.add_argument('--profile-rounds', action='store_true',
                        help='Synchronize at each round region and report exclusive times')
    parser.add_argument('--viterbi', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--local', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--predictors', action=argparse.BooleanOptionalAction, default=True, help='Use Sigma/Pi prediction heads')
    parser.add_argument('--bind-target-critic', action='store_true')
    parser.add_argument('--normalize-percepts', '--column-normalized-sigma-pi', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--normalize-concepts', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--normalization-bias', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--unexplained-mass', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--attention-downward', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--activation-placement', action='store_true')
    parser.add_argument('--sensory-field', action='store_true')
    parser.add_argument('--inverse-chain-weight', type=float, default=0.)
    parser.add_argument('--mlx-admit', choices=('fx', 'delegate'),
                        help='lower the recurrent round only, with eager admission and commit')
    parser.add_argument('--prewarm-native', action='store_true',
                        help='admit the scan layouts on a disposable student before timing a fresh run')
    parser.add_argument('--timing-debug', type=Path,
                        help='Buffer CPU events and Metal command-buffer samples until the replay ends')
    parser.add_argument('--parity-receipt', type=Path,
                        help='Write post-commit RNG and FIFO receipts outside the timed region')
    parser.add_argument('--member-streams', type=Path, help='Record or replay independent member RNG states for paired trials')
    args = parser.parse_args()
    if args.timing_debug and (args.assess_every is not None or os.getenv("MODEL_COMPILE") != "mlx-native"):
        parser.error("--timing-debug requires an uninterrupted mlx-native training run")
    # Patch exactly once per actual run. With native prewarming, the
    # rehearsal records the paired streams and measurement reopens them.
    if args.member_streams is not None and (not args.prewarm_native or native is not None):
        if args.prewarm or args.mlx_admit:
            parser.error('member replay requires a single benchmark process')
        first = not args.member_streams.exists()
        states = [] if first else torch.load(args.member_streams, weights_only=True)
        with member_streams(states, first):
            result = run(args, parser, native, warming)
        if first:
            torch.save(states, args.member_streams)
        return result
    return run(args, parser, native, warming)


def run(args, parser, native, warming):
    if args.dynamic_cutoff and (not args.dynamic_batch_rounds or args.rounds_per_commit):
        parser.error('--dynamic-cutoff requires a dynamic window only')
    if args.pack_drain and not (args.rounds_per_commit or args.dynamic_batch_rounds):
        parser.error('--pack-drain needs a cutoff or dynamic window')
    if args.attention_budget is not None and args.attention_budget < 1:
        parser.error('--attention-budget must be positive')
    if args.prewarm_native and native is None:
        compiler = os.getenv('MODEL_COMPILE', '').lower()
        if args.mlx_admit or args.prewarm:
            parser.error('--prewarm-native requires a single compilation schedule')
        import gc
        if compiler == 'mlx-native':
            from NativeScan import NativeRuntime
            # Rehearse every brick once. A shorter LRU would evict the
            # first layout immediately before replay of a long admission.
            native = NativeRuntime()
            if 'BASICMODEL_MLX_LAYOUT_CAPACITY' not in os.environ:
                native.capacity = max(native.capacity, args.bricks)
        elif compiler in ('inductor-round', 'inductor-brick', 'mlx-brick'):
            from CompiledBrick import Engine
            native = Engine(compiler)
        else:
            parser.error('--prewarm-native requires a native scan, complete round or brick runtime')
        from contextlib import nullcontext
        streams = []
        def replay(record):
            return nullcontext() if args.member_streams is not None else member_streams(streams, record)
        with replay(True):
            main(native, warming=True)
        gc.collect()
        if os.getenv("BASICMODEL_DEVICE") != "cpu" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        print('MEASURE admitted layouts', len(native.methods), flush=True)
        with replay(False):
            return main(native)
    catalog = os.getenv('BASICMODEL_ADMISSION_REHEARSAL')
    admission = None
    if args.mlx_admit:
        if (args.bricks != 2 or args.logical_streams or args.prewarm
                or os.getenv('MODEL_COMPILE') != 'mlx'):
            parser.error('--mlx-admit needs MODEL_COMPILE=mlx and two consecutive bricks')
        from MLXTraining import ScanCatalog
        if catalog:
            admission = ScanCatalog()
        else:
            import subprocess
            with tempfile.TemporaryDirectory() as directory:
                plan = str(Path(directory) / 'admission.json')
                subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]], check=True,
                               env=dict(os.environ, BASICMODEL_ADMISSION_REHEARSAL=plan))
                started = time.perf_counter()
                admission = ScanCatalog.load(plan, reference=args.mlx_admit == 'fx')
            print('MEASURE independent scans', len(admission.methods), 'prepare seconds',
                  time.perf_counter()-started, flush=True)
    if args.require_warm and args.bricks < 2:
        parser.error('warm measurement requires at least two bricks per group')
    if args.min_words_s is not None and (args.min_words_s <= 0 or args.bricks < 2):
        parser.error('--min-words-s requires a positive floor and at least two bricks per group')
    rehearsal = os.getenv('BASICMODEL_ROUND_REHEARSAL')
    reference = []
    if args.prewarm:
        # Use a throwaway process so the measurement starts with fresh
        # weights, RNG, compiler guards and Metal allocator. Compare receipts only.
        import subprocess
        if not args.rounds_per_commit:
            parser.error('--prewarm needs --rounds-per-commit')
        with tempfile.TemporaryDirectory() as directory:
            flags = [x for x in sys.argv[1:] if x not in ('--prewarm', '--require-warm')]
            print('PREWARM', flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *flags], check=True,
                           env=dict(os.environ, BASICMODEL_ROUND_REHEARSAL=directory))
            reference = [json.loads(line) for line in
                         (Path(directory) / 'drain.jsonl').read_text().splitlines()]
        print('MEASURE', flush=True)
    streams = args.batch_size if args.logical_streams is None else args.logical_streams
    if args.batch_size < 1 or streams < 1 or streams % args.batch_size:
        parser.error('logical streams must be a positive multiple of batch size')
    groups = streams // args.batch_size
    if groups > 1 and (not (args.dynamic_batch_rounds or args.rounds_per_commit) or args.assess_every):
        parser.error('multiple groups require dynamic batching without held-out assessments')
    args.profile_graph |= args.profile_occupancy
    args.profile |= args.profile_rounds or args.profile_submit or args.profile_graph
    args.profile_rounds |= args.profile_submit
    if args.profile_graph and (args.profile_rounds or args.rounds_per_commit):
        parser.error('graph attribution requires the original pump and separate round timing')
    clock = time.thread_time if args.profile_submit else time.perf_counter
    base = Path(__file__).resolve().parents[1] / 'data' / 'BasicModel_dev4096.xml'
    config = property_config(base.read_text(), args.property_space)
    flags = {'sensoryField':args.sensory_field, 'twoWayPump':args.two_way_pump or args.four_cortices,
             'fourCortices':args.four_cortices}
    for key, enabled in flags.items():
        if key in ('twoWayPump', 'fourCortices') and not enabled:
            tag = f'<{key}>false</{key}>'
            if f'<{key}>' in config:
                config = config.replace(f'<{key}>true</{key}>', tag)
            else:
                config = config.replace('<architecture>', '<architecture>' + tag)
        elif enabled and f'<{key}>true</{key}>' not in config:
            if f'<{key}>false</{key}>' in config:
                config = config.replace(f'<{key}>false</{key}>', f'<{key}>true</{key}>')
            else:
                config = config.replace('<architecture>', f'<architecture><{key}>true</{key}>')
    if args.attention_heads is not None:
        if args.attention_heads < 1:
            parser.error('--attention-heads must be positive')
        import re
        if re.search(r'<attentionHeads>\d+</attentionHeads>', config):
            config = re.sub(r'<attentionHeads>\d+</attentionHeads>', f'<attentionHeads>{args.attention_heads}</attentionHeads>', config)
        else:
            config = config.replace('<architecture>', f'<architecture><attentionHeads>{args.attention_heads}</attentionHeads>')
    if args.rounds_per_commit:
        if args.rounds_per_commit < 0 or args.dynamic_batch_rounds or args.drain_first:
            parser.error('rounds-per-commit needs its own positive admission window')
        args.continuous_refill = True
        config = config.replace('<training>', f'<training><roundsPerCommit>{args.rounds_per_commit}</roundsPerCommit>')
    if args.dynamic_batch_rounds:
        if args.dynamic_batch_rounds < 0 or args.drain_first:
            parser.error('dynamic batching needs a positive window without --drain-first')
        args.continuous_refill = True
        config = config.replace('<training>', f'<training><dynamicBatchRounds>{args.dynamic_batch_rounds}</dynamicBatchRounds>')
    if args.drain_first:
        args.continuous_refill = True
        config = config.replace('<training>', '<training><refillDrainFirst>true</refillDrainFirst>')
    if args.commit_every:
        if not 1 <= args.commit_every * args.sentences_per_brick <= 16:
            parser.error('require 1 <= commit-every * sentences-per-brick <= 16')
        args.continuous_refill = True
        config = config.replace('<training>', f'<training><refillCommitEvery>{args.commit_every}</refillCommitEvery>')
    if args.continuous_refill:
        if args.sentences_per_brick < 2 and not args.rounds_per_commit:
            parser.error('--continuous-refill needs --sentences-per-brick >= 2')
        config = config.replace('<training>', '<training><continuousRefill>true</continuousRefill>')
    if args.parallel_wff:
        config = config.replace('<architecture>', '<architecture><parallelWff>true</parallelWff>')
    if args.sensory_cortex is not None:
        if args.sensory_cortex < 1:
            parser.error('--sensory-cortex must be positive')
        config = config.replace('<architecture>', f'<architecture><sensoryCortex>{args.sensory_cortex}</sensoryCortex>')
    if args.occurrence_capacity is not None:
        config = config.replace('<occurrenceCapacity>64</occurrenceCapacity>',
                                f'<occurrenceCapacity>{args.occurrence_capacity}</occurrenceCapacity>')
    if args.bind_target_critic:
        config = config.replace('<architecture>', '<architecture><bindTargetCritic>true</bindTargetCritic>')
    for name, value in (('NormalizeConcepts', args.normalize_concepts),
                        ('normalizationBias', args.normalization_bias),
                        ('normalizationUnexplainedMass', args.unexplained_mass)):
        if value is not None:
            config = config.replace('<architecture>', f'<architecture><{name}>{str(value).lower()}</{name}>')
    if args.activation_placement:
        config = config.replace('<architecture>', '<architecture><activationPlacement>true</activationPlacement>')
    if not args.normalize_percepts:
        config = config.replace('<architecture>', '<architecture><NormalizePercepts>false</NormalizePercepts>')
    if args.inverse_chain_weight:
        config = config.replace('<architecture>', f'<architecture><inverseChainWeight>{args.inverse_chain_weight}</inverseChainWeight>')
    if args.sigma_pi_cost_critic:
        config = config.replace('<training>', '<training><sigmaPiCostCritic>true</sigmaPiCostCritic>')
    if not args.viterbi:
        config = config.replace('<architecture>', '<architecture><viterbiCredit>false</viterbiCredit>')
    if not args.predictors:
        config = config.replace('<architecture>', '<architecture><sigmaPiPredictors>false</sigmaPiPredictors>')
    if not args.local:
        config = config.replace('<training>', '<training><localBoundaryCut>false</localBoundaryCut>')
    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        drain_errors = []
        if args.drain_elements is not None or args.check_drain:
            import FieldReverse
            original_match = FieldReverse.where_match
            if args.drain_elements is not None and args.drain_elements < 0:
                parser.error('negative tile size')

            def controlled_match(*inputs, tiled=False, distance_maps=None, text_range=None):
                size = args.drain_elements
                result = original_match(*inputs, tiled=tiled if size is None else bool(size),
                                        tile_elements=size, distance_maps=distance_maps,
                                        text_range=None if size == 0 else text_range)

                def text_only(full):
                    if text_range is None:
                        return full
                    lo, hi = text_range
                    nearest = full.argmax(-1)
                    keep = inputs[0].ne(0).any(-1) & (nearest >= lo) & (nearest < hi)
                    return full[..., lo:hi] * keep[..., None]

                if size == 0:
                    result = text_only(result)
                if args.check_drain:
                    with torch.no_grad():
                        # Independent full-address oracle, including repeated coordinates.
                        other = original_match(*inputs, tiled=True,
                                               tile_elements=max(1, (size or (1 << 23)) // 4))
                        other = text_only(other)
                        drain_errors.append((result.detach() - other).abs().amax())
                return result
            patch.setattr(FieldReverse, 'where_match', controlled_match)
        if args.submit_every is not None:
            if args.submit_every < 0:
                parser.error("--submit-every must be nonnegative")
            patch.setenv("BASICMODEL_MPS_SUBMIT_EVERY", str(args.submit_every))
        xml = Path(folder) / 'bench.xml'
        xml.write_text(config)
        model, opt, device = _build_model_and_data(xml, 'math_chain', args.seed)
        try:
            if args.property_space is not None:
                if (model.propertySpace is not None) != args.property_space:
                    raise RuntimeError('PropertySpace benchmark arm was not applied')
                print('PROPERTY_SPACE', args.property_space, flush=True)
            if args.attention_budget is not None:
                model.attention_budget = args.attention_budget
            if native is not None:
                model._mlx_runtime = native
            if admission is not None:
                model._mlx_runtime = admission
            assert model.no_backprop == args.no_backprop
            assert model.continuous_refill == args.continuous_refill
            assert model.local_boundary_cut == args.local
            from AttentionNetwork import AttentionNetwork
            attention = next(m for m in model.modules() if isinstance(m, AttentionNetwork))
            assert model.sensory_field_enabled == args.sensory_field
            assert attention.sigma_pi_critic == args.sigma_pi_cost_critic
            assert attention.viterbi_credit == args.viterbi
            assert attention.use_sigma_pi == args.predictors
            print('CONFIG', type(attention.critic if attention.sigma_pi_critic else attention.encoder if args.predictors else attention.first).__name__,
                  'viterbi', attention.viterbi_credit, 'noBackprop', model.no_backprop, 'critic', attention.sigma_pi_critic,
                  'cut', model.local_boundary_cut, flush=True)
            critic_history = []
            if args.audit_critic:
                critic_history.append(audit_critic(model, (0, frozenset()))[0])
            if args.batch_size > model._concept_owner().nStreams:
                model.resize_streams(args.batch_size)
            model._batch_size_calibrated = True
            _install_space_cut(patch, model)
            model.sentences_per_brick = args.sentences_per_brick
            model.pack_drain = args.pack_drain
            model.dynamic_cutoff = args.dynamic_cutoff
            model._report_stream_rounds = True
            counters = Counter()
            occupancy = {}
            stack = []
            regions = []
            def count_active(name, mask):
                # Keep small counts on device until the timing window closes.
                calls[name + '_capacity'] += mask.numel()
                occupancy.setdefault(name, []).append(mask.sum())

            def timed(fn, *, rounds_only=False, label=None):
                def measure(*a, **kw):
                    if torch.compiler.is_compiling():
                        return fn(*a, **kw)
                    if rounds_only and 'run' not in regions:
                        return fn(*a, **kw)
                    if not args.profile_submit:
                        _sync(device)
                    if not args.profile_submit and device.type == 'mps' and fn.__name__ in ('run', '_gradients', '_sentence_path_cost'):
                        print('PHASE', fn.__name__, torch.mps.current_allocated_memory() // 2**20,
                              torch.mps.driver_allocated_memory() // 2**20, flush=True)
                    name = fn.__name__
                    key = "matrix_preparation" if name == "__init__" else name
                    if label is not None:
                        key = label
                        calls[key] += 1
                        if key == 'activation_products':
                            calls['activation_factors'] += a[0].numel() * len(a[2])
                            if args.profile_occupancy:
                                live = a[0][:, :, :-1] != 0
                                count_active('nonzero_concepts', live)
                                count_active('live_readings', live.any(0).any(-1))
                        elif key == 'field_pool_up':
                            calls['pool_factors'] += a[0].size(-1) * a[1].numel()
                        elif key == 'sparse_window':
                            # Two polarities, each with a signed pair of projections.
                            calls['sigma_current_macs'] += 4 * a[4].numel() * a[0].size(1) * a[0].size(2)
                    elif args.profile_rounds:
                        if name in ('_field_pi_columns', 'occupied_products', '_field_codes',
                                    'order_field_pi_sparse', 'order_field_pi_dense', 'field', 'order_fields'):
                            key = ('down.' if 'descend' in regions else 'up.') + name
                        if name == 'field' and 'descend' not in regions:
                            calls['pool_elements'] += a[0].shape[-1] * a[1].numel()
                        if name == 'read_bank':
                            bank = a[1]
                            look = a[3] if len(a) > 3 else kw.get('look')
                            calls['basis_hit' if bank.read_basis is not None and look is None else 'basis_miss'] += 1
                        calls[key] += 1
                    start = clock()
                    stack.append(0.)
                    regions.append(name)
                    try:
                        return fn(*a, **kw)
                    finally:
                        regions.pop()
                        if not args.profile_submit:
                            _sync(device)
                        duration = clock() - start
                        counters[key] += duration - stack.pop()
                        if stack:
                            stack[-1] += duration
                return measure
            if args.profile:
                from SparseGraph import Operator, Sigma
                # Matrix construction counts include cold predictor
                # caches. Count actual graph work independently.
                window = Sigma.window
                def count_window(bank, *a, **kw):
                    if torch.compiler.is_compiling():
                        return window(bank, *a, **kw)
                    calls['window_reads'] += 1
                    calls['window_columns'] += len(bank.ids)
                    source = a[1]
                    calls['window_readings'] += source.shape[2]
                    calls['window_sources'] += source.shape[0]
                    calls['window_products'] += source.numel() * len(bank.replace)
                    return window(bank, *a, **kw)
                patch.setattr(Sigma, 'window', count_window)
                # Operator.__init__ is also instantiated in the captured
                # predictor. Count only the published graph banks.
                import SparseGraph
                prepare = timed(SparseGraph._bank)
                def matrix(*a, **kw):
                    op = prepare(*a, **kw)
                    calls['matrices'] += 1
                    calls['narrow_rows'] += op.narrow
                    calls['wide_rows'] += len(op.weight) - op.narrow
                    return op
                patch.setattr(SparseGraph, '_bank', matrix)
                from LocalLearning import LocalLearningSession
                from ViterbiCredit import OnlineCredit
                import GradientProjection
                import SentenceTraining
                from InverseLearning import InverseSession, InverseConceptualOrderTrainer
                for cls, names in [(GradientProjection, ('_gradients', '_disjoint_writers', 'backward')),
                    (OnlineCredit, ('bootstrap', 'close')), (LocalLearningSession, ('attention', 'cost_credit', 'commit')), (InverseSession, ('commit',)), (InverseConceptualOrderTrainer, ('apply_brick',)),
                    (SentenceTraining, ('measure',)), (BasicModel, ('_run_sentence_word_bricks', '_sentence_path_cost',
                    '_commit_sentence', '_sentence_observation', '_sentence_reference_bank',
                    '_run_tensor_peer_word_pipeline', '_forward_per_stage', '_sentence_train_step', '_stage_host_surface', '_prime_sentence_symbols')),
                    (Attends, ('run',))]:
                    for name in names:
                        if hasattr(cls, name):
                            patch.setattr(cls, name, timed(getattr(cls, name)))
            # On CPU separate actual placement cost from whole-brick
            # timing variance without instrumenting the rest of the pump.
            if args.activation_placement and device.type == 'cpu' and not (
                    args.profile or args.rounds_per_commit or os.getenv('MODEL_COMPILE') != 'none'):
                from ConceptPlacement import PumpPlacement
                def placement_clock(fn):
                    def measured(*a, **kw):
                        start = time.thread_time()
                        result = fn(*a, **kw)
                        counters['placement.' + fn.__name__] += time.thread_time() - start
                        return result
                    return measured
                for name in ('observe', 'stage'):
                    patch.setattr(PumpPlacement, name, placement_clock(getattr(PumpPlacement, name)))
            if args.profile_graph:
                import ConceptEvidence, GraphPump, GraphTree, Salience
                from ConceptPlacement import PumpPlacement
                for name in ('observe', 'stage'):
                    patch.setattr(PumpPlacement, name,
                                  timed(getattr(PumpPlacement, name), label='placement.' + name))
                from Attention import ComposeRounds
                from BasicPercepts import BasicPercepts
                from SigmaPi4 import SparseSigma4, SparsePi4
                from Spaces import ConceptualSpace
                for obj, names in (
                    (Attends, ('_pump_up', '_ascend', '_choose_round', '_round_view',
                               '_reset_lane_grammar')),
                    (GraphTree, ('attach', 'finish')),
                    (ComposeRounds, ('choose',)),
                    (AttentionNetwork, ('decide', 'percepts')),
                    (GraphPump, ('manifest', 'act', 'enqueue', 'cognize', 'register')),
                    (BasicPercepts, ('read_bank',)),
                    (ConceptEvidence, ('simultaneous', 'mux')),
                    (ConceptualSpace, ('descend', '_field_codes', '_field_pi_columns',
                                       '_bind_attended_concepts', '_read_percept_rows',
                                       '_compose_at_rows', '_concept_rung_presence')),
                    (Salience, ('imagine',)),
                    (SparseSigma4, ('back_targets', 'back_lanes')),
                    (SparsePi4, ('back_logs_at',)),
                    (LocalLearningSession, ('append', 'coordinates')),
                ):
                    for name in names:
                        if hasattr(obj, name):
                            patch.setattr(obj, name, timed(getattr(obj, name), rounds_only=True, label=name))
                for obj, name in ((attention, '_compiled_units'),
                                  (getattr(attention, 'critic', None), '_compiled_cost')):
                    kernel = getattr(obj, name, None)
                    if kernel is not None:
                        patch.setattr(obj, name, timed(kernel, rounds_only=True, label=name))
                owner = model._concept_owner()
                for name in ('field_pool_up', 'field_pool_down', 'sparse_pi_down',
                             'activation_products',
                             'principal', 'sparse_window', 'inverse_logs', 'updated_lanes'):
                    attr = '_compiled_' + name
                    kernel = getattr(owner, attr, None)
                    if kernel is not None:
                        patch.setattr(owner, attr, timed(kernel, rounds_only=True, label=name))
            if args.profile_rounds:
                import SparseGraph
                import GraphPump
                import SigmaPiOperator
                import GraphTree
                import Salience
                from BasicPercepts import BasicPercepts
                from Spaces import ConceptualSpace
                from Layers import SparsePiLDU
                from Symbols import FieldPi
                from Attention import ComposeRounds
                from AttentionNetwork import AttentionNetwork, OperatorCritic
                from LocalLearning import LocalTrainingStep
                from LookNetwork import SharedEncoding
                from ViterbiCredit import OnlineCredit
                for cls, names in (
                    (Attends, ('_pump_up', '_choose_round', '_round_view', '_field_step')),
                    (SharedEncoding, ('stm', 'given')),
                    (AttentionNetwork, ('units', 'scores', 'percepts', 'predict_value')),
                    (OperatorCritic, ('corrections',)),
                    (ComposeRounds, ('choose',)),
                    (SparseGraph.Pi, ('evaluate', 'adjust')),
                    (SparseGraph.Sigma, ('forward', 'window')),
                    (GraphPump, ('manifest', 'enqueue', 'register', 'output', 'act')),
                    (LocalLearningSession, ('append', 'coordinates', 'record_stroke', 'flush_strokes')),
                    (LocalTrainingStep, ('_online_credit', 'begin_online', 'finish_online')),
                    (OnlineCredit, ('bootstrap', 'record')),
                    (SigmaPiOperator, ('factors', 'cost_pi_inverse')),
                    (Salience, ('imagine', 'visualize')),
                    (BasicPercepts, ('read_bank',)),
                    (ConceptualSpace, ('descend', '_field_codes', '_active_order_zero_rows',
                                       '_bind_attended_concepts',
                                       '_read_percept_rows', '_compose_at_rows',
                                       '_concept_rung_presence', '_field_pi_columns')),
                    (SparsePiLDU, ('occupied_products',)),
                    (GraphTree, ('attach', 'finish')),
                ):
                    for name in names:
                        if hasattr(cls, name):
                            patch.setattr(cls, name, timed(getattr(cls, name), rounds_only=True))
                patch.setattr(ConceptualSpace, 'strongest_concept',
                              staticmethod(timed(ConceptualSpace.strongest_concept, rounds_only=True)))
                for name in ('field', 'order_fields'):
                    patch.setattr(FieldPi, name, staticmethod(timed(getattr(FieldPi, name), rounds_only=True)))
            trace = None
            if args.timing_debug and not warming:
                import DebugTrace
                from brick_timing import Timing
                trace = Timing(args.timing_debug)
                patch.setattr(DebugTrace, 'timing', trace)
                # Count actual calls on the measured revision. A single
                # question-bearing brick need not represent all nine.
                import MemberCut
                import FieldReverse
                import SentenceField
                from functools import wraps

                def measured(fn):
                    @wraps(fn)
                    def wrapper(*a, **kw):
                        trace.mark(fn.__name__ + '_begin')
                        try:
                            return fn(*a, **kw)
                        finally:
                            trace.mark(fn.__name__ + '_end')
                    return wrapper

                for owner, names in (
                        (BasicModel, ('_prime_sentence_symbols', '_embed_answer_texts',
                                      '_stage_host_surface', '_output_target_cost')),
                        (FieldReverse, ('_reverse_core',)),
                        (MemberCut, ('observe_ordered',)),
                        (SentenceField, ('answer_charges',))):
                    for name in names:
                        patch.setattr(owner, name, measured(getattr(owner, name)))
            if (args.parity_receipt or trace is not None) and not warming:
                import hashlib
                from LocalLearning import LocalLearningSession
                commits = []
                commit = LocalLearningSession.commit

                def checked_commit(session, *a, **kw):
                    if trace is not None:
                        trace.mark("commit_begin")
                    value = commit(session, *a, **kw)
                    if trace is not None:
                        trace.mark("commit_end")
                    commits.append(len(results))
                    return value
                patch.setattr(LocalLearningSession, 'commit', checked_commit)
                if args.parity_receipt:
                    args.parity_receipt.write_text('')
            orig = BasicModel.runBatch
            results = []
            previous = last_event = None
            gap = None
            gap_dir = args.gap_profile if not (warming or rehearsal) else None
            if gap_dir is not None:
                gap_dir.mkdir(parents=True, exist_ok=True)
            jobs = []
            if args.timeline:
                from InputWorkers import InputWorkers, EncodedRows
                deliveries = []
                receive = EncodedRows.receive
                def timed_receive(rows):
                    staged = rows.delivery.done()
                    start = time.perf_counter()
                    answer = receive(rows)
                    deliveries.append((staged, time.perf_counter() - start))
                    return answer
                patch.setattr(EncodedRows, 'receive', timed_receive)
                from threading import current_thread
                encode = InputWorkers._encode
                def traced(pool, rows):
                    start = time.perf_counter()
                    slab = encode(pool, rows)
                    jobs.append((current_thread().name, start, time.perf_counter(), len(rows)))
                    return slab
                patch.setattr(InputWorkers, '_encode', traced)
            if args.profile:
                import SentenceAttends
                import Salience
                # Replay is included in autograd time. Count it separately.
                for module, name in ((SentenceAttends, 'narrow'), (Salience, 'descend_orders')):
                    def count(fn):
                        def counted(*a, **kw):
                            if torch.compiler.is_compiling():
                                return fn(*a, **kw)
                            calls[fn.__name__ + ('_replay' if getattr(model, '_sentence_backward', False) else '_forward')] += 1
                            return fn(*a, **kw)
                        return counted
                    patch.setattr(module, name, count(getattr(module, name)))
            calls = Counter()
            stages = Counter()
            if args.host_profile:
                # The dispatcher can suspend cProfile around a nested
                # capture. Time the enclosing boundary without a GPU fence.
                def track_stage(owner, name, key):
                    fn = getattr(owner, name)
                    def measure(*a, **kw):
                        begin = time.perf_counter()
                        try:
                            return fn(*a, **kw)
                        finally:
                            stages[key] += time.perf_counter() - begin
                    patch.setattr(owner, name, measure)
                track_stage(Attends, '_run_compose_loop', 'compose')
                if hasattr(opt, 'step'):
                    track_stage(opt, 'step', 'optimizer')
            def batch(owner, *a, **kw):
                nonlocal previous, last_event, gap
                entered = time.perf_counter()
                if gap is not None:
                    gap.disable()
                    gap.dump_stats(str(gap_dir / f'before-{len(results)}.prof'))
                    gap = None
                context = sys._getframe(1).f_locals
                stream = getattr(owner, '_active_stream_plan', None) is not None
                texts = context['brick'].lane_texts if stream else [[t] for t in context['inp_items']]
                assert len(texts) == args.batch_size, (len(texts), args.batch_size)
                if args.profile_rounds and len(results) == 1:
                    # Dynamo enumerates registered operators during warmup.
                    # Only wrap dispatch after it has built the operator table.
                    for name in ('order_field_pi_sparse', 'order_field_pi_dense'):
                        ops = torch.ops.basicmodel
                        patch.setattr(ops, name, timed(getattr(ops, name), rounds_only=True))
                counters.clear()
                stages.clear()
                calls.clear()
                occupancy.clear()
                drain_errors.clear()
                _sync(device)
                from torch._dynamo.utils import counters as graph_counts
                before_graphs = graph_counts['stats']['unique_graphs']
                events = args.timeline and device.type == 'mps'
                if events:
                    begin, end = (torch.mps.event.Event(enable_timing=True) for _ in range(2))
                    begin.record()
                load = os.getloadavg() if hasattr(os, 'getloadavg') else None
                process_start = time.process_time()
                thread_start = time.thread_time()
                start = time.perf_counter()
                if trace is not None:
                    trace.brick = len(results)
                    trace.mark("brick_begin")
                packets = owner.environment.packet.enqueued
                if args.host_profile:
                    import cProfile
                    profile = cProfile.Profile()
                    with profile:
                        result = orig(owner, *a, **kw)
                else:
                    result = orig(owner, *a, **kw)
                submitted = time.perf_counter()
                if events:
                    end.record()
                _sync(device)
                finished = time.perf_counter()
                if trace is not None:
                    trace.mark("brick_end")
                    trace.collect()
                wall = finished - start
                thread_cpu = time.thread_time() - thread_start
                process_cpu = time.process_time() - process_start
                counts = owner._last_stream_completed if stream else [int(bool(t[0])) for t in texts]
                words = sum(len(text.split()) for lane, n in zip(texts, counts, strict=True) for text in lane[:n])
                mem = _memory_snapshot(device)
                loss = (owner.primary_costs() or {}).get("input_reconstruction")
                if args.profile:
                    counters['runBatch'] = (thread_cpu if args.profile_submit else wall) - sum(counters.values())
                for name, counts_on_device in occupancy.items():
                    calls[name] = int(torch.stack(counts_on_device).sum())
                report = dict(brick=len(results), words_s=words/wall, words=words,
                    submit_every=int(os.getenv('BASICMODEL_MPS_SUBMIT_EVERY', '0')),
                    device=str(device), B=args.batch_size, S=args.sentences_per_brick,
                    graphs=graph_counts['stats']['unique_graphs'] - before_graphs,
                    sensory_cortex=owner.sensory_cortex, capacity=owner.occurrence_capacity, scheduled=owner._active_stream_budget if stream else None,
                    lane_rounds=owner._last_stream_rounds if stream else None, lane_counts=counts,
                    packed=list(map(len, texts)), seconds=wall, completed=sum(counts), sent_s=sum(counts)/wall,
                    process_cpu_s=process_cpu, caller_cpu_s=thread_cpu,
                    cpu_core_equivalents=process_cpu/wall,
                    sentences_per_cpu_second=sum(counts)/process_cpu if process_cpu else None,
                    load_avg=load, logical_cpus=os.cpu_count(),
                    input_reconstruction=None if loss is None else float(loss),
                    alloc=mem.get('mps_alloc_bytes', 0)/2**20, driver=mem.get('mps_driver_bytes', 0)/2**20,
                    calls=dict(calls), exclusive_ms={k:round(v*1000,2) for k,v in counters.items()})
                if args.host_profile:
                    args.host_profile.mkdir(parents=True, exist_ok=True)
                    profile.dump_stats(str(args.host_profile / f'brick-{len(results)}.prof'))
                if args.audit_critic:
                    critic_history[0], report['critic'] = audit_critic(model, critic_history[0])
                if args.audit_retention:
                    report['retention'] = retention(device)
                report['active_inventory'] = getattr(owner, '_active_inventory_rows', None)
                if args.check_drain:
                    if not drain_errors:
                        raise RuntimeError('no .where drain observed')
                    report['where_max_error'] = float(torch.stack(drain_errors).amax())
                if args.parallel_wff and getattr(owner, '_wff_statistics', None) is not None:
                    attempts, published, reads, cached = owner._wff_statistics.sum(0).tolist()
                    report.update(wff_attempts=attempts, wff_published=published,
                                  wff_reads=reads,
                                  wff_ready_reads=cached)
                runtime = getattr(owner, '_mlx_runtime', None)
                if runtime is not None and hasattr(runtime, 'last_call'):
                    kind = 'compiled' if 'unit' in runtime.last_call else 'mlx'
                    report[kind] = runtime.last_call
                    if 'execute_s' in runtime.last_call:
                        report['outside_execute_s'] = wall - runtime.last_call['execute_s']
                        report['out_noprep'] = report['outside_execute_s'] - runtime.last_call.get('prepare_s', 0.)
                if args.host_profile:
                    outside = report.get('out_noprep', wall)
                    report['host_inclusive'] = host_shares(profile, outside)
                    report['compose_outside_scan_s'] = stages['compose'] - (wall - outside)
                    report['optimizer_step_s'] = stages['optimizer']
                if args.profile_submit:
                    report['exclusive_thread_ms'] = report.pop('exclusive_ms')
                if stream and (owner._active_stream_plan.refill_until or args.continuous_refill):
                    plan = owner._active_stream_plan
                    report.update(active_words=plan.max_words, refill_until=plan.refill_until,
                                  input_workers=owner._num_workers,
                                  prefetched=context['producer'].pending is not None,
                                  backing_words=owner.inputSpace._occurrence_width,
                                  rewound=sum(map(len, texts))-sum(counts),
                                  drain_rounds=max(0,max(owner._last_stream_rounds)-plan.refill_until)
                                  if plan.refill_until else 0)
                    if args.continuous_refill:
                        rounds = owner._last_stream_rounds
                        report.update(commit_every=args.commit_every, drain_first=args.drain_first,
                                      dynamic_rounds=args.dynamic_batch_rounds, dynamic_cutoff=args.dynamic_cutoff, pack_drain=args.pack_drain, active_lane_rounds=sum(rounds),
                                      rounds_per_commit=args.rounds_per_commit,
                                      retained_unstarted=report['rewound'], rewound=0,
                                      packets=owner.environment.packet.enqueued - packets,
                                      pages=[-(-n // args.sentences_per_brick) for n in counts],
                                      waiting_for_peers=sum(max(rounds)-n for n in rounds),
                                      all_done_tail=len(rounds)*(plan.round_bound-max(rounds)),
                                      queued_after=[left+len(lane)-n for left, lane, n in
                                                    zip(context['producer'].retained, texts, counts, strict=True)],
                                      input_capacity=context['producer'].capacity)
                if args.timeline:
                    # Wall markers include internal waits. Use Metal System
                    # Trace for kernel boundaries and actual GPU residency.
                    report.update(start_clock=start, end_clock=finished,
                                  dispatch_s=submitted-start, tail_sync_s=finished-submitted,
                                  inter_batch_s=None if previous is None else entered-previous,
                                  setup_s=start-entered)
                if events:
                    report['event_gap_ms'] = None if last_event is None else last_event.elapsed_time(begin)
                    last_event = end
                previous = finished
                if args.logical_streams is not None:
                    report.update(group=group, streams=streams, group_brick=len(results) % args.bricks)
                    stride = len(context['ds'].inputs) // streams
                    for b, ids in enumerate(context['brick'].all_sources):
                        slot = group * args.batch_size + b
                        assert all(i // stride == slot for i in ids)
                if args.rounds_per_commit:
                    metrics = {k: report[k] for k in ('words', 'lane_counts', 'lane_rounds',
                                                      'input_reconstruction')}
                    if rehearsal:
                        with (Path(rehearsal) / 'drain.jsonl').open('a') as fh:
                            print(json.dumps(metrics), file=fh)
                    elif reference:
                        prior = reference[len(results)]
                        report['replay_differences'] = {k: prior[k] for k in metrics if prior[k] != metrics[k]}
                if args.parity_receipt and not warming:
                    def digest(state):
                        return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()
                    receipt = {k: report[k] for k in ('brick', 'words', 'input_reconstruction', 'lane_counts')}
                    receipt.update(commits=list(commits), cpu=digest(torch.get_rng_state()),
                                   mps=digest(torch.mps.get_rng_state()) if device.type == 'mps' else None,
                                   sources=context['brick'].all_sources if stream else None)
                    with args.parity_receipt.open('a') as out:
                        print(json.dumps(receipt), file=out)
                results.append(report)
                print("TREE", json.dumps(report), flush=True)
                if gap_dir is not None and len(results) % args.bricks:
                    import cProfile
                    gap = cProfile.Profile()
                    gap.enable()
                return result
            patch.setattr(BasicModel, 'runBatch', batch)
            model.train()
            group = 0
            if groups > 1:
                # Compare physical widths on identical logical source windows.
                # Each group runs its complete sequence on the shared model.
                # No overlapping optimizers or independent model replicas.
                data = model.inputSpace.data
                loader = data.data_loader
                def grouped_loader(**kwargs):
                    result = loader(**kwargs)
                    if kwargs['split'] == 'train':
                        ds = result.dataset
                        stride = len(ds.inputs) // streams
                        if not stride:
                            raise ValueError('more streams than source sentences')
                        offset = group * args.batch_size
                        ds.stream_length = stride
                        ds._stream_window = lambda b: ((offset+b)*stride, (offset+b+1)*stride)
                    return result
                patch.setattr(data, 'data_loader', grouped_loader)
            def train():
                nonlocal group
                with accelerator_rules():
                    for group in range(groups):
                        if group:
                            model.environment.begin_epoch()
                        try:
                            model.runEpoch(optimizer=opt, batchSize=args.batch_size, split='train', max_batches=args.bricks)
                        finally:
                            if gap is not None:
                                gap.disable()
            if args.assess_every is None:
                try:
                    if trace is None:
                        train()
                    else:
                        with trace.transfers:
                            train()
                finally:
                    if trace is not None:
                        trace.close()
            else:
                from Teacher import Teacher
                Teacher.track_reading(model, train, results, every=args.assess_every, size=args.batch_size,
                                       emit=lambda row: print('READING', json.dumps(row), flush=True))
            assert len(results) == groups * args.bricks
            if catalog and admission is not None:
                admission.save(catalog)
            elif args.mlx_admit and any(r['mlx']['rebuilt'] for r in results):
                raise RuntimeError('MLX method changed between scans')
            steady = [r for i, r in enumerate(results) if i % args.bricks]
            if not rehearsal and not warming and args.require_warm and any(
                    r['graphs'] or r.get('mlx', {}).get('rebuilt', False)
                    or r.get('compiled', {}).get('rebuilt', False)
                    for r in (results if args.prewarm_native else steady)):
                raise RuntimeError('measurement rejected: compilation after warmup')
            if steady:
                total = sum(r['words'] for r in steady)
                elapsed = sum(r['seconds'] for r in steady)
                print("REHEARSAL" if rehearsal or warming else "STEADY", json.dumps(dict(words_s=total/elapsed, words=total,
                    seconds=elapsed, bricks=len(steady), graphs=sum(r['graphs'] for r in steady),
                    program_rebuilds=sum(r.get('compiled', {}).get('rebuilt', False) for r in steady),
                    mlx_rebuilds=sum(r.get('mlx', {}).get('rebuilt', False) for r in steady))),
                    flush=True)
                if not rehearsal and not warming and args.min_words_s is not None and (total / elapsed) < args.min_words_s:
                    raise RuntimeError(
                        f'measurement rejected: STEADY {total / elapsed:.2f} words/s < --min-words-s {args.min_words_s:.2f}'
                    )
            if args.timeline:
                print("INPUT", json.dumps(dict(delivered=len(deliveries),
                    already_submitted=sum(int(done) for done, _ in deliveries),
                    receive_ms=[round(ms*1000, 3) for _, ms in deliveries], workers=sorted({j[0] for j in jobs}),
                    rows=sum(j[3] for j in jobs), overlap_rows=sum(n for _, a, b, n in jobs
                        if any(a < r['end_clock'] and b > r['start_clock'] for r in results)))))
        finally:
            model.End()


if __name__ == '__main__':
    main()
