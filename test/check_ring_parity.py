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


def parameter_errors(reference, actual, names):
    """Compare on CPU after publication, preserving strict byte-level verdicts."""
    import torch
    errors = {}
    for name in sorted(names):
        if name not in reference or name not in actual:
            errors[name] = {'missing': 'reference' if name not in reference else 'replay'}
            continue
        left, right = reference[name].detach().cpu(), actual[name].detach().cpu()
        if left.shape != right.shape:
            errors[name] = {'shapes': [list(left.shape), list(right.shape)]}
            continue
        difference = (left.double() - right.double()).abs()
        errors[name] = dict(max_abs=difference.max().item() if difference.numel() else 0.,
                            changed=int((left != right).sum()), dtypes=[str(left.dtype), str(right.dtype)])
        if name.startswith('precommit.pi.') and errors[name]['changed']:
            if name.endswith('_steps'):
                errors[name]['first_change'] = (left != right).nonzero()[0].tolist()
            elif name + '_steps' in reference and name + '_steps' in actual:
                # At the peak accumulated discrepancy distinguish the incoming
                # sample differences from arithmetic in the running sum.
                index = tuple(int(i) for i in torch.unravel_index(difference.argmax(), left.shape))
                def summed(run):
                    return run[name + '_steps'][(slice(None), *index)].detach().cpu().double().sum().item()
                delta = summed(actual) - summed(reference)
                errors[name].update(peak_index=list(index), sum_of_sample_deltas=delta,
                                    accumulation_delta=right[index].item() - left[index].item() - delta)
        if name.startswith('precommit.pump.') and name.endswith('.actions') and errors[name]['changed']:
            prefix = name.removesuffix('actions')
            tick, lane = (left != right).nonzero()[0].tolist()
            choice = dict(tick=tick, lane=lane, sequential=int(left[tick, lane]),
                          replay=int(right[tick, lane]))
            for field in ('scores', 'legal', 'draws'):
                k = prefix + field
                if all(k in run and len(run[k]) > tick for run in (reference, actual)):
                    a, b = (run[k][tick, lane].detach().cpu() for run in (reference, actual))
                    if field == 'scores':
                        choice['score_delta'] = float((a.double() - b.double()).abs().max())
                    elif field == 'legal':
                        choice['same_legal'] = torch.equal(a, b)
                    else:
                        choice['same_draw'] = torch.equal(a, b)
                        if not choice['same_draw']:
                            seq, replay = reference[k].cpu(), actual[k].cpu()
                            overlap = min(len(seq), len(replay))
                            choice['first_draw_change'] = int(
                                (seq[:overlap] != replay[:overlap]).nonzero()[0, 0])
                            matches = (seq == replay[tick]).flatten(1).all(1).nonzero().flatten()
                            choice['replay_draw_at_sequential_ticks'] = matches.tolist()
            errors[name]['first_choice'] = choice
        if left.numel() == 1:
            errors[name].update(sequential=left.item(), replay=right.item())
        if name.startswith('precommit.frame.') and left.is_floating_point():
            errors[name]['support_flips'] = int((left.ne(0) != right.ne(0)).sum())
            errors[name]['pole_changes'] = int((left.sign() != right.sign()).sum())
        if name.endswith('_owned_bases.what.W') and left.ndim == 2:
            rows = (left != right).any(-1).nonzero().flatten()
            error = errors[name]
            error['row_count'] = len(rows)
            error['first_rows'] = rows[:16].tolist()
            if len(rows):
                peak = int(difference.amax(-1).argmax())
                error.update(peak_row=peak, support_changes=int(
                    ((left[peak] != 0) != (right[peak] != 0)).sum()))
        if left.dtype == right.dtype == torch.float32 and not name.startswith(('place_trace.', 'places.')):
            # Triage only. This never changes the digest or success criterion.
            errors[name]['small_fp32_same_support'] = bool(
                errors[name]['max_abs'] <= 4 * torch.finfo(torch.float32).eps
                and torch.equal(left.sign(), right.sign()))
    # Trace names sort by visit and execution order. Report a scalar witness
    # for every differing operation, including upstream address selection.
    for name, error in errors.items():
        if name.startswith('place_trace.') and error.get('changed'):
            a, b = reference[name].detach().cpu(), actual[name].detach().cpu()
            index = tuple((a != b).nonzero()[0].tolist())
            error.update(index=index, sequential=a[index].item(), replay=b[index].item())
    key = 'precommit.sigma.0.' if 'precommit.sigma.0.steps' in reference else 'precommit.sigma.1.'
    if key + 'steps' in reference and key + 'steps' in actual:
        left = reference[key + 'steps'].detach().cpu().double()
        right = actual[key + 'steps'].detach().cpu().double()
        if left.shape[1:] == right.shape[1:] and key + 'steps' in errors:
            # Even an extra live tick must not hide the first difference
            # within the common prefix. Keep the strict shape error above.
            overlap = min(len(left), len(right))
            left_prefix, right_prefix = left[:overlap], right[:overlap]
            # The largest accumulated row can hide an earlier branch change
            # on another input. Preserve the first differing sample and the
            # first support flip independently, including cancellations.
            flips = (left_prefix == 0) ^ (right_prefix == 0)
            for label, mask in (('first_change', left_prefix != right_prefix), ('first_flip', flips)):
                if mask.any():
                    index = tuple(mask.nonzero()[0].tolist())
                    errors[key + 'steps'][label] = dict(index=index, sequential=float(left[index]),
                                                        replay=float(right[index]))
            # x.support_flips counts one peak row. Diagnose the earliest
            # discontinuity independently of that row and of cancellations.
            audit = errors[key + 'steps']
            audit['total_support_flips'] = int(flips.sum())
            if 'first_flip' in audit:
                tick, row, pole = audit['first_flip']['index']
                delta = (left_prefix[:tick] - right_prefix[:tick]).abs()
                audit['first_flip'].update(
                    prior_peak=float(delta.max()) if tick else 0.,
                    prior_same_lane_peak=float(delta[:, row, pole].max()) if tick else 0.,
                    flips_at_tick=int(flips[tick].sum()))
        if left.shape == right.shape and key + 'x' in errors:
            # Follow the exact row and evidence lane of the precommit outlier.
            sums = actual[key + 'x'].detach().cpu().double() - reference[key + 'x'].detach().cpu().double()
            row, pole = divmod(int(sums.abs().argmax()), 2)
            a, b = left[:, row, pole], right[:, row, pole]
            trace = b - a
            tick = int(trace.abs().argmax())
            bias = int(reference[key + 'bias_column'])
            errors[key + 'x'].update(row=row, pole=pole, peak_sample=tick,
                                     source='percept' if bias < 0 else 'current' if row < bias else 'bias' if row == bias else 'delay',
                                     peak_pair=[float(a[tick]), float(b[tick])],
                                     support_flips=int(((a == 0) ^ (b == 0)).sum()),
                                     changed_samples=int(trace.count_nonzero()),
                                     summed_delta=float(trace.sum()),
                                     accumulation_delta=float(sums[row, pole] - trace.sum()))
            capacity = int(reference.get(key + 'delay_base', 0))
            if capacity and capacity <= row < 2 * capacity:
                # The delay broadcasts a previous extent maximum. The current
                # sample is a mean, so compare support, not magnitudes.
                src = row - capacity
                flips = ((a == 0) ^ (b == 0)).nonzero().flatten().tolist()
                errors[key + 'x'].update(
                    source='delayed_percept', percept=src, flip_samples=flips,
                    prior_current_pairs=[
                        [float(t[i-1, src, pole]) for t in (left, right)] if i else None
                        for i in flips])
    for gate in ('illuminate', 'consume'):
        name = key + gate
        if name in errors and errors[name].get('changed'):
            a, b = reference[name].detach().cpu(), actual[name].detach().cpu()
            tick, lane, column = (a != b).nonzero()[0].tolist()
            errors[name].update(sample=tick, lane=lane, column=column,
                                sequential=a[tick, lane].tolist(), replay=b[tick, lane].tolist())
    return errors


def execute(args, sequential):
    import torch
    import bench_tree_pump
    import ContinuousBrick
    from MemberCut import MemberCut
    from Models import BasicModel
    from SentenceAttends import Attends
    from unittest.mock import patch

    trace = {}
    if args.audit_places:
        import Places
        from functools import partial
        def snapshot(**ports):
            # Keep the actual graph outputs live through Page.flush. No
            # CPU read until the same boundary as the parameter digest.
            for label, value in ports.items():
                trace[f'place_trace.{len(trace):05}.{label}'] = value.detach().clone()
        from WhereRegistry import WhereRegistry
        from BasicPercepts import WHERE_WIRES
        import BasicPercepts
        encode = WhereRegistry.encode_span
        def locate(registry, name, spans):
            if name != 'text' or trace:
                return encode(registry, name, spans)
            start, stop = registry.slices[name]
            snapshot(text_offsets=spans, text_grid=registry.grid[start:stop])
            with patch.object(registry, 'point_band', partial(registry.point_band, audit=snapshot)):
                result = encode(registry, name, spans)
            snapshot(span_band=result)
            return result
        WhereRegistry.encode_span = locate

        def trace_mux(fn):
            def traced(what, wires, *rest):
                # Only the first text bank feeds the observed opening. A
                # recurrent body is traced once versus N eager invocations.
                if not trace or not next(reversed(trace)).endswith('.span_band'):
                    return fn(what, wires, *rest)
                snapshot(stack_lanes=wires[..., :WHERE_WIRES, :])
                out = fn(what, wires, *rest)
                snapshot(cat_wires=out[..., what.shape[-1]:what.shape[-1]+2*WHERE_WIRES])
                return out
            return traced
        BasicPercepts.muxed = trace_mux(BasicPercepts.muxed)
        Places.readings = partial(Places.readings, audit=snapshot)
        Places._meet_tensor = partial(Places._meet_tensor, audit=snapshot)

    def digest(x):
        data = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        return hashlib.sha256(data.numpy()).hexdigest()

    def ticks(step, state, budget):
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
    pump_trace = []

    class Exploration(torch.utils._python_dispatch.TorchDispatchMode):
        """Observe actual draws below Page, including its repeated scan inputs."""
        def __init__(self):
            super().__init__()
            self.samples = []

        def __torch_dispatch__(self, op, types, args=(), kwargs=None):
            result = op(*args, **(kwargs or {}))
            if op is torch.ops.aten.exponential_.default and result.ndim == 2:
                self.samples.append(result.clone())
            return result

    def observed(self, *a, **kw):
        result = attend(self, *a, **kw)
        canvases.append(self._painted)
        if args.audit_sigma_steps:
            # Retain the existing history until publication. No extra
            # mutable journal inside the scan or per-tick host reads.
            rounds = self._compose_rounds
            pump_trace.append((rounds.turn, rounds.history))
        return result

    compiled = not sequential or args.native_reference or args.compare_attention
    if compiled and args.unfused_mlx:
        # This worker is disposable. Keep the same page, Metal device,
        # lowering, draw order and superstep, changing only mx.compile.
        import mlx.core as mx
        mx.disable_compile()

    clocks = []
    if compiled and args.audit_sigma_steps:
        import SigmaPiOperator
        counted = SigmaPiOperator.counted_scan

        def inspect_scan(page, banks, advance, initial, count, session, **kwargs):
            # Mass at entry is immutable during the scan. Retain the actual
            # tensors until after publication, without any per-tick host read.
            tracked = [bank for bank in banks if bank.sample_mass is not None]
            opening = [bank.sample_mass.clone() for bank in tracked]
            result = counted(page, banks, advance, initial, count, session, **kwargs)
            clocks.append((count, opening, [bank.sample_mass.clone() for bank in tracked]))
            return result

        SigmaPiOperator.counted_scan = inspect_scan

    if compiled and args.engine == 'scan-cpu':
        from reference_scan import CPUScan
        import NativeScan
        NativeScan.NativeRuntime = CPUScan

    if compiled and args.engine == 'stages-cpu':
        import NativeScan
        from reference_scan import staged_page
        NativeScan.compile_page = staged_page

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

    journal = f'sigma.{args.sigma_order}.'
    learning = {}
    first_order = pi_layer = None
    pi_key = f'pi.{args.audit_pi_order}.'
    if args.audit_sigma_steps:
        from SigmaPiOperator import Operator
        record = Operator.record_sample

        def sample(op, x, y):
            if (pi_layer is not None and pi_key + 'count' not in learning
                    and op is getattr(getattr(pi_layer, '_graph_matrix', None), 'op', None)):
                if pi_key + 'cursor' not in learning or not op.samples:
                    learning[pi_key + 'cursor'] = x.new_zeros(1, dtype=torch.long)
                    for label, value in (('x_steps', x), ('y_steps', y)):
                        learning[pi_key + label] = value.new_zeros((args.audit_sigma_steps, *value.shape))
                pos = learning[pi_key + 'cursor']
                live = getattr(op, 'sample_live', None)
                for label, value in (('x_steps', x), ('y_steps', y)):
                    if live is not None:
                        value = torch.where(live, value, 0.)
                    learning[pi_key + label].index_copy_(
                        0, pos.clamp_max(args.audit_sigma_steps - 1), value.unsqueeze(0))
                if live is None:
                    pos.add_(1)
                else:
                    pos.copy_(torch.where(live, pos + 1, pos))
            # Post-commit publication may open an independent, fresh bank.
            # Stop at the same pre-adoption cut as the aggregate snapshot.
            if journal + 'count' not in learning and op is getattr(getattr(first_order, '_graph_matrix', None), 'op', None):
                # The opening sample precedes the recorded loop. The cursor
                # and journal subsequently travel as ordinary written ports.
                if journal + 'steps' not in learning or not op.samples:
                    learning[journal + 'steps'] = x.new_zeros((args.audit_sigma_steps, *x.shape))
                    learning[journal + 'cursor'] = x.new_zeros(1, dtype=torch.long)
                pos = learning[journal + 'cursor']
                live = getattr(op, 'sample_live', None)
                if live is not None:
                    # The aggregate excludes masked drain ticks. Do not
                    # advance the audit cursor on those ticks either.
                    x = torch.where(live, x, 0.)
                learning[journal + 'steps'].index_copy_(0, pos.clamp_max(args.audit_sigma_steps - 1),
                                                       x.unsqueeze(0))
                if live is None:
                    pos.add_(1)
                else:
                    pos.copy_(torch.where(live, pos + 1, pos))
            return record(op, x, y)

        Operator.record_sample = sample

        if args.audit_coverage:
            # Follow the activity before/after the two destructive masks.
            # Carry these pages the same way as the learning journal. No
            # per-tick CPU reads and no evidence returned into execution.
            import BasicPercepts
            from Articulation import Temporal
            illuminate, consume = Temporal.illuminate, BasicPercepts.consume

            def note(label, columns, offset):
                if journal + 'cursor' not in learning or journal + 'count' in learning:
                    return
                row = torch.stack(columns, 1)
                row = row.float() if label in ('competition', 'order_zero') else row.long()
                key = journal + label
                if key not in learning:
                    learning[key] = row.new_full((args.audit_sigma_steps, *row.shape), -1)
                pos = (learning[journal + 'cursor'] + offset).clamp(0, args.audit_sigma_steps - 1)
                history = learning[key]
                old = history.index_select(0, pos)
                live = getattr(first_order._graph_matrix.op, 'sample_live', None)
                update = row[None] if live is None else torch.where(live, row[None], old)
                history.index_copy_(0, pos, update)

            def lit(self, span, activity, last=None):
                out = illuminate(self, span, activity, last)
                note('illuminate', (self.current_drive(), (activity > 0).sum(1),
                                    (out > 0).sum(1), (out > 0).long().argmax(1)), 0)
                return out

            def consumed(bank, own, index, pushed):
                out, covered = consume(bank, own, index, pushed)
                note('consume', (index, pushed, covered, (own > 0).sum(1), (out > 0).sum(1)), -1)
                return out, covered

            # Observe the requested contenders without changing the decision.
            # Keep raw scores out of the decision path and the digest.
            from Spaces import ConceptualSpace
            strongest = ConceptualSpace.strongest_concept

            def competition(evidence, rows, ids, live, capacity, *, support=None):
                peak = strongest(evidence, rows, ids, live, capacity, support=support)
                first, second = args.audit_contenders
                if support is not None and evidence.size(0) and evidence.size(2) > max(first, second):
                    valid = (rows >= 0) & (rows < capacity)
                    if valid.ndim == 1:
                        valid = valid[:, None]
                    pair = torch.stack((evidence[:, :, first], evidence[:, :, second]), 2)
                    score = pair.detach().clamp_min(0).sum(-1)
                    power = score.masked_fill(~valid[..., None], 0.).amax(0)
                    note('competition', (live[:, first].float(), live[:, second].float(),
                                         *power.unbind(1), support[:, first], support[:, second],
                                         peak.place.float()), -1)
                return peak

            compose = ConceptualSpace._compose_at_rows

            def order_zero(self, zero, caps, inventory, **kwargs):
                result = compose(self, zero, caps, inventory, **kwargs)
                first, second = args.audit_contenders
                if len(zero) and zero.size(2) > max(first, second):
                    # Preserve both poles of every input row, before and after
                    # normalization and top-down combination. No host reads.
                    columns = []
                    for field in (zero, result[0][:len(zero)]):
                        for place in (first, second):
                            columns.append(field[:, :, place].detach().transpose(0, 1).flatten(1))
                    note('order_zero', torch.cat(columns, 1).unbind(1), -1)
                return result

            ConceptualSpace._compose_at_rows = order_zero
            ConceptualSpace.strongest_concept = staticmethod(competition)
            Temporal.illuminate = lit
            BasicPercepts.consume = consumed

    if args.audit_frames:
        import SparseGraph
        stage_pool = SparseGraph.stage_pool
        watched = None

        def trace_frame(layer, updates, samples=None):
            if layer is not watched:
                return stage_pool(layer, updates, samples)

            def save(key, value):
                # Before narrow_pool changes support, retain the page output,
                # not a reference to a mutable destination.
                learning['frame.' + key] = value.detach().clone()

            if samples is not None:
                save('0.x', samples[0])
                save('0.y', samples[1])
            poles = (layer.candidate_weight, layer.candidate_against)
            for key, param in zip(('weight', 'against'), poles):
                save('1.proposed.' + key, updates.get(param, param))
            result = stage_pool(layer, updates, samples)
            save('2.gain', updates[layer._local_s])
            for key, param in zip(('weight', 'against'), poles):
                save('3.decoded.' + key, updates[param])
            return result

        SparseGraph.stage_pool = trace_frame

    if args.audit_learning:
        from LocalLearning import LocalLearningSession
        commit = LocalLearningSession.commit

        def inspect_commit(session, *a, **kw):
            # Snapshot before adoption clears the bounded accumulators. Only
            # compare on the host after runBatch has closed the transaction.
            owner = session.model._concept_owner()
            store = owner._concept_allocator.layer(0)
            for bank, layers in (('sigma', (owner.order_zero, *store.orders)),
                                 ('pi', store.field_pi)):
                for i, layer in enumerate(layers):
                    op = getattr(getattr(layer, '_graph_matrix', None), 'op', None)
                    if op is None:
                        continue
                    key = f'{bank}.{i}'
                    if getattr(op, 'unassigned', None) is not None:
                        learning[key + '.unused'] = op.unassigned.detach().clone()
                    if getattr(op, 'samples', None):
                        x, y = op.samples[0]
                        learning[key + '.x'] = x.detach().clone()
                        learning[key + '.y'] = y.detach().clone()
                        mass = getattr(op, 'sample_mass', None)
                        learning[key + '.count'] = (mass.long() if mass is not None else
                                                     x.new_full((), op.sample_count, dtype=torch.long))
            for name, param in session.model.named_parameters():
                for objective, delta in session.changes.get(param, {}).items():
                    if objective == 'Q':
                        learning[f'Q.{name}'] = delta.detach().clone()
            return commit(session, *a, **kw)

        LocalLearningSession.commit = inspect_commit

    def unexpected_vm(*args):
        raise RuntimeError('compiled replay fell back to sequential ticks')

    def capture(self, *a, **kw):
        nonlocal first_order, watched, pi_layer
        if args.audit_frames:
            watched = self._concept_owner()._concept_allocator.layer(0).orders[0]
        if args.audit_sigma_steps:
            owner = self._concept_owner()
            if args.audit_pi_order is not None:
                pi_layer = owner._concept_allocator.layer(0).field_pi[args.audit_pi_order]
            first_order = owner.order_zero if args.sigma_order == 0 else owner._concept_allocator.layer(0).orders[0]
        if compiled and args.engine in ('reference', 'reference-brick') and not records:
            from MLXTraining import ReferenceScan
            self._mlx_runtime = ReferenceScan()
            if args.engine == 'reference-brick':
                self._mlx_runtime.backend = 'inductor-brick'
        if args.audit_places:
            registry = self.where_registry
            lo, hi = registry.slices['text']
            # Independent of deferred page operations and their publication.
            entry_grid = registry.grid[lo:hi].detach().clone()
            radix = self.perceptualSpace.percept_store
            first_new = radix._size
        if args.audit_sigma_steps:
            # At brick boundaries only. A shifted stream can precede
            # both the first non-idle decision and the first Sigma flip.
            rng = torch.mps.get_rng_state if next(self.parameters()).device.type == 'mps' else torch.get_rng_state
            learning['pump.entry_rng'] = rng()
            with Exploration() as exploration:
                result = run(self, *a, **kw)
            learning['pump.exit_rng'] = rng()
        else:
            result = run(self, *a, **kw)
        if compiled:
            print('Scan receipt', self._mlx_runtime.last_call, flush=True)
            for ticks, initial, final in clocks:
                start = [int(v.item()) for v in initial]
                increments = [int(v.item()) - n for v, n in zip(final, start, strict=True)]
                print('Scan clocks', dict(ticks=ticks, opening=start, increments=increments,
                      superstep=os.getenv('BASICMODEL_MLX_SUPERSTEP', '4'),
                      fuse_distance=os.getenv('MLX_MAX_FUSE_DISTANCE', 'default'),
                      unfused=args.unfused_mlx), flush=True)
            clocks.clear()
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
        if args.audit_sigma_steps:
            count = int(learning[journal + 'cursor'].item())
            if not 0 < count <= args.audit_sigma_steps or count != int(learning[journal + 'count'].item()):
                raise RuntimeError(f'incomplete {journal} journal ({count} vs {learning[journal + "count"]})')
            if pi_layer is not None:
                n = int(learning[pi_key + 'cursor'].item())
                if not 0 < n <= args.audit_sigma_steps or n != int(learning[pi_key + 'count'].item()):
                    raise RuntimeError(f'incomplete {pi_key} journal ({n})')
                for label in ('x_steps', 'y_steps'):
                    learning[pi_key + label] = learning[pi_key + label][:n]
            record['receipts'] = {k: int(v.item()) for k, v in learning.items()
                                  if k.endswith(('.count', '.cursor'))}
            for index, (turn, history) in enumerate(pump_trace):
                actions, pushed = history.action, history.push
                key = f'pump.{index}.'
                learning[key + 'scores'] = history.scores
                learning[key + 'legal'] = history.logits.isfinite()
                # Associate draws only for a single unambiguous grammar stream.
                shape = (*actions.shape[1:], history.scores.size(-1) + 1)
                samples = [x for x in exploration.samples if x.shape == shape]
                if len(pump_trace) == 1 and len(samples) >= int(turn) > 0:
                    learning[key + 'draws'] = torch.stack(samples[:int(turn)])
                print('Pump draws', len(samples), shape, flush=True)
                learning[key + 'turn'] = turn
                learning[key + 'actions'] = actions
                learning[key + 'pushes'] = pushed
                print('Pump clocks', dict(turn=int(turn), samples=count,
                                          actions=actions[:int(turn)].tolist()), flush=True)
            pump_trace.clear()
            steps = learning[journal + 'steps'][:count]
            record['sample_shape'] = list(steps.shape)
            learning[journal + 'steps'] = steps
            if args.audit_coverage:
                gates = {name: learning[journal + name][:count].cpu().tolist()
                         for name in ('consume', 'illuminate') if journal + name in learning}
                if not gates:
                    raise RuntimeError('no coverage gates observed')
                competition = learning.pop(journal + 'competition', None)
                if competition is not None:
                    gates['contenders'] = args.audit_contenders
                    gates['competition'] = competition[:count].cpu().tolist()
                zero = learning.pop(journal + 'order_zero', None)
                if zero is not None:
                    gates['order_zero'] = zero[:count].reshape(count, zero.size(1), 2, 2, -1, 2).cpu().tolist()
                phase = 'sequential' if sequential else 'replay'
                (args.out / f'{phase}-coverage-{len(records)}.json').write_text(json.dumps(gates))
            total = learning[journal + 'x'].cpu()
            learning[journal + 'bias_column'] = total.new_tensor(getattr(first_order, '_bias_column', -1), dtype=torch.long)
            if args.sigma_order == 0 and owner.percept_delay:
                learning[journal + 'delay_base'] = total.new_tensor(owner.basic_percepts.capacity, dtype=torch.long)
            gap = (steps.cpu().double().sum(0) - total.double()).abs().max()
            print('Sigma', args.sigma_order, 'samples', count, 'max accumulation error', float(gap), flush=True)
        values = dict(self.named_parameters())
        if args.audit_places:
            # Inspect published addresses and code state at the same cut as
            # parameter digests. Do not insert observations inside the scan.
            basic = self._concept_owner().basic_percepts
            ports = {'places.used': basic._place_cone_used,
                     'places.keys': basic._place_cone_keys,
                     'places.wires': basic._place_cone_bits.view(torch.float32)}
            for name, module in self.named_modules():
                if isinstance(module, MemberCut):
                    for field in ('codes', 'mean', 'centroid', 'samples', 'uses'):
                        ports[f'members.{name}.{field}'] = getattr(module, field)
            ports['places.entry_grid'] = entry_grid
            ports['places.exit_grid'] = registry.grid[lo:hi]
            ports.update(trace)
            trace.clear()
            values.update(ports)
            record['parameters'].update((k, digest(x)) for k, x in ports.items())
        if args.audit_frames and 'frame.2.gain' not in learning:
            raise RuntimeError('orders.0 did not stage a frame')
        if args.audit_learning or args.audit_frames:
            if not learning:
                raise RuntimeError('no local learning receipts captured')
            values.update({'precommit.' + k: v for k, v in learning.items()})
            learning.clear()
            record['parameters'].update((k, digest(x)) for k, x in values.items()
                                        if k.startswith('precommit.'))
        snapshot = args.out / f'weights-{len(records)}.pt'
        if sequential:
            torch.save({name: x.detach().cpu().contiguous().clone()
                        for name,x in values.items()}, snapshot)
        else:
            original = baseline[len(records)]['parameters']
            actual = record['parameters']
            names = {name for name in original.keys() | actual.keys()
                     if original.get(name) != actual.get(name)}
            if names:
                errors = parameter_errors(torch.load(snapshot, mmap=True, weights_only=True),
                                          values, names)
                if args.audit_places:
                    what = errors.get('perceptualSpace._owned_bases.what.W', {})
                    if 'peak_row' in what:
                        row = what['peak_row']
                        what.update(entry_size=first_new, exit_size=radix._size,
                                    new_seat=first_new <= row < radix._size,
                                    spelling_hex=radix.bytes_for(row).hex() if row < radix._size else None)
                first = next((k for k in errors if k.startswith("place_trace.")), None)
                if first:
                    print("First differing place operation", first, errors[first], flush=True)
                path = args.out / f'parameter-errors-{len(records)}.json'
                path.write_text(json.dumps(errors, indent=2))
                print('Parameter errors', len(records), errors, flush=True)
        if args.parallel_wff:
            record['wff'] = digest(self._wff_statistics)
        if not canvases:
            raise RuntimeError('no stroke receipt')
        records.append(record)
        canvases.clear()
        return result

    if not sequential:
        baseline = json.loads((args.out/'sequential.json').read_text())
    dynamic = args.dynamic or (args.compare_admission and not sequential)
    argv = ['bench_tree_pump','--batch-size',str(args.batch_size),'--sentences-per-brick',
            str(args.depth),'--dynamic-batch-rounds' if dynamic else '--rounds-per-commit',
            str(args.rounds),'--bricks',str(args.bricks),
            '--seed',str(args.trial),'--sigma-pi-cost-critic',
            '--two-way-pump' if args.two_way_pump else '--no-two-way-pump']
    argv.append('--four-cortices' if args.four_cortices else '--no-four-cortices')
    if args.attention_heads is not None:
        argv.extend(['--attention-heads', str(args.attention_heads)])
    if args.dynamic_cutoff and dynamic:
        argv.append('--dynamic-cutoff')
    if args.pack_drain or (args.compare_drain and not sequential):
        argv.append('--pack-drain')
    if args.unexplained_mass:
        argv.append('--unexplained-mass')
    if args.parallel_wff:
        argv.append('--parallel-wff')
    from contextlib import nullcontext
    attention_probe = nullcontext()
    if args.compare_attention:
        from AttentionRF import Cortex
        method = 'forward' if sequential else 'ascend'
        original_read = getattr(Cortex, method)
        observed_read = False

        def mark_read(*a, **kw):
            nonlocal observed_read
            observed_read = True
            return original_read(*a, **kw)

        attention_probe = patch.object(Cortex, method, mark_read)
    with attention_probe, patch.object(sys,'argv',argv), patch.object(Attends,'run',observed), \
            patch.object(MemberCut,'_generator',generator), patch.object(BasicModel,'runBatch',capture), \
            patch.object(ContinuousBrick,'run',unexpected_vm if compiled else ticks):
        if args.cpu_bf16:
            if os.environ.get('BASICMODEL_DEVICE') != 'cpu':
                raise ValueError('--cpu-bf16 requires BASICMODEL_DEVICE=cpu')
            def context(*, scaler=True):
                return torch.autocast('cpu', dtype=torch.bfloat16), None
            with patch('Models.amp_context', context):
                bench_tree_pump.main()
        else:
            bench_tree_pump.main()
    if args.compare_attention and not observed_read:
        raise RuntimeError(f'Attention comparison never exercised Cortex.{method}')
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
    p.add_argument('--dynamic-cutoff', action='store_true',
                   help='use the same last-start deadline for the dynamic dispatcher')
    p.add_argument('--compare-admission', action='store_true',
                   help='compare the cutoff schedule to dynamic refill, reject unequal prefixes')
    drain = p.add_mutually_exclusive_group()
    drain.add_argument('--pack-drain', action='store_true')
    drain.add_argument('--compare-drain', action='store_true',
                       help='compare ordinary sequential admission to the packed replay with identical RNG streams')
    p.add_argument('--four-cortices', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--attention-heads', type=int, default=None)
    p.add_argument('--two-way-pump', action=argparse.BooleanOptionalAction, default=False)
    p.add_argument('--parallel-wff', action='store_true')
    p.add_argument('--unexplained-mass', action='store_true')
    p.add_argument('--dynamic', action='store_true', help='use dynamic admission for both runs')
    p.add_argument('--engine', default='reference', choices=(
        'recorded', 'reference', 'reference-brick', 'resident-cpu', 'stages-cpu', 'scan-cpu', 'mlx-native', 'mlx-brick', 'inductor-round', 'inductor-brick'))
    p.add_argument('--audit-coverage', action='store_true',
                   help='journal per-lane illumination and overlap decisions alongside order-zero samples')
    p.add_argument('--audit-contenders', type=int, nargs=2, metavar=('FIRST', 'SECOND'),
                   help='two zero-based candidate places to inspect with --audit-coverage')
    p.add_argument('--audit-frames', action='store_true',
                   help='compare orders.0 samples, proposals, gains and signed banks before support selection')
    p.add_argument('--audit-learning', action='store_true',
                   help='also compare pre-adoption sample sums, counts, unused mass and Q proposals')
    p.add_argument('--audit-places', action='store_true',
                   help='trace prepublication place selection, keys, wires and member state')
    p.add_argument('--sigma-order', type=int, choices=(0, 1), default=1)
    p.add_argument('--unfused-mlx', action='store_true',
                   help='isolate mx.compile in a separate native replay worker')
    p.add_argument('--cpu-bf16', action='store_true', help='explicitly autocast CPU batches for numerical replay')
    p.add_argument('--audit-pi-order', type=int, choices=range(4),
                   help='also record the selected Pi inputs and outputs at each live sample')
    p.add_argument('--audit-sigma-steps', type=int, default=0, metavar='CAPACITY',
                   help='record each selected Sigma input before accumulation, including opening')
    p.add_argument('--trial',type=int)
    p.add_argument('--native-reference', action='store_true',
                   help='compare mlx-brick directly to mlx-native instead of eager ticks')
    p.add_argument('--compare-attention', action='store_true',
                   help='compare whole-field and order-wise Attention on the same engine')
    p.add_argument('--mode',choices=('sequential','replay'))
    args = p.parse_args()
    if args.audit_contenders is not None:
        if not args.audit_coverage or min(args.audit_contenders) < 0 or len(set(args.audit_contenders)) != 2:
            p.error('--audit-contenders needs two distinct nonnegative places and --audit-coverage')
    else:
        args.audit_contenders = [0, 1]
    if args.audit_pi_order is not None and not args.audit_sigma_steps:
        p.error('--audit-pi-order requires --audit-sigma-steps')
    if args.compare_attention and (not args.four_cortices or args.native_reference or
                                   args.engine not in ('mlx-native', 'mlx-brick', 'resident-cpu')):
        p.error('--compare-attention needs --four-cortices and a single native or resident engine')
    if args.native_reference and args.engine != 'mlx-brick':
        p.error('--native-reference requires --engine mlx-brick')
    if args.unfused_mlx and args.engine not in ('mlx-native', 'mlx-brick'):
        p.error('--unfused-mlx requires a native MLX engine')
    if args.audit_sigma_steps:
        if args.audit_sigma_steps < 1:
            p.error('positive Sigma journal capacity required')
        args.audit_learning = True
    if args.audit_learning and args.engine not in ('scan-cpu', 'mlx-native', 'resident-cpu', 'stages-cpu', 'mlx-brick'):
        p.error('--audit-learning requires a native scan or resident brick')
    if args.dynamic_cutoff and not (args.dynamic or args.compare_admission):
        p.error('a dynamic execution is required for --dynamic-cutoff')
    if args.compare_drain and args.compare_admission:
        p.error('compare one scheduling change at a time')
    if args.dynamic and args.compare_admission:
        p.error('choose one policy comparison')
    if args.engine == 'recorded':
        args.engine = 'reference'  # old CLI spelling for the portable scan
    if args.audit_coverage and (not args.audit_sigma_steps or args.sigma_order != 0):
        p.error('--audit-coverage needs --sigma-order 0 and --audit-sigma-steps')
    if args.mode:
        return execute(args, args.mode=='sequential')
    args.out.mkdir(exist_ok=False, parents=True)
    trial = args.trial if args.trial is not None else secrets.randbits(32)
    print('trial',trial,flush=True)
    pages = []
    for mode in ('sequential','replay'):
        reference = 'mlx-native' if args.native_reference else 'none'
        backend = reference if mode == 'sequential' else (
            'mlx' if args.engine.startswith('reference') else args.engine)
        extra = {}
        if args.compare_attention:
            backend = args.engine
            extra['BASICMODEL_INCREMENTAL_AC'] = str(int(mode == 'replay'))
        if backend == 'scan-cpu':
            backend = 'mlx-native'
        if backend in ('resident-cpu', 'stages-cpu'):
            backend = 'mlx-brick'
        with (args.out/(mode+'.log')).open('w') as log:
            subprocess.run([sys.executable, __file__, *sys.argv[1:], '--trial', str(trial), '--mode',mode],
                           env=dict(os.environ,PYTHONHASHSEED=str(trial),MODEL_COMPILE=backend, **extra), check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        pages.append(json.loads((args.out/(mode+'.json')).read_text()))
    for i in range(len(pages[0])):
        (args.out / f'weights-{i}.pt').unlink()
    differences = [(i,key) for i,(left,right) in enumerate(zip(*pages,strict=True))
                   for key in left if left[key] != right[key]]
    for i, key in differences:
        if key == 'parameters':
            errors = json.loads((args.out/f'parameter-errors-{i}.json').read_text())
            for name, diff in errors.items():
                print(f'Brick {i} {name} {diff}', flush=True)
    if any(key in ('source', 'counts', 'ring') for _, key in differences):
        raise SystemExit(f'Unmatched admission prefixes {differences}')
    if differences:
        raise SystemExit(f'Ring divergence {differences}')
    label = 'mlx-native' if args.native_reference else 'sequential tick'
    if args.compare_attention:
        label = f'{args.engine} whole-field vs incremental Attention'
    print(f'Exact {label} parity',len(pages[0]),'bricks')


if __name__ == '__main__':
    main()
