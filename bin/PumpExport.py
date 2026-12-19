"""Capture the actual fixed-schedule Attention loop on an admitted CPU batch.

The loop reads model tables through closures. Expose these as tensor arguments
so a published version can change without editing the exported graph.
"""
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from RoundTensors import choose_each


def gather(x, dim, index, *, sparse_grad=False):
    """Device take with a flat row index. Keep the trailing block when possible."""
    dim %= x.ndim
    if sparse_grad:
        raise ValueError("pump export requires noBackprop")
    if not index.numel():
        return x.new_empty(index.shape)
    stop = dim + 1
    while stop < x.ndim and index.shape[stop] == x.shape[stop] and index.stride(stop) == 0:
        stop += 1
    if stop != x.ndim:
        stop = x.ndim
    ids = index[(slice(None),) * stop + (0,) * (x.ndim - stop)]
    flat = 0
    for axis in range(stop):
        if axis == dim:
            at = ids
        else:
            at = torch.arange(index.size(axis), device=x.device)
            at = at.view(-1, *([1] * (stop-axis-1)))
        flat = flat * x.size(axis) + at
    return x.flatten(0, stop - 1).index_select(0, flat.flatten()).reshape(index.shape)


def explicit_inputs(module, carry):
    """Lift shared reads once. Keep a positional map for the original carry."""
    graph = module.graph
    first = next(n for n in graph.nodes if n.op != "placeholder")
    reads = {}
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in (
                torch.ops.aten.rand.generator, torch.ops.aten.randn.generator,
                torch.ops.aten.rand.default, torch.ops.aten.randn.default,
                torch.ops.aten.exponential_.default):
            # Give each draw its own input. MLX does not carry PyTorch
            # generator objects and a constant draw would freeze exploration.
            meta = node.meta['val']
            sample = torch.empty(meta.shape, device='cpu', dtype=meta.dtype)
            if node.target == torch.ops.aten.exponential_.default:
                sample.exponential_(*node.args[1:])
                kind = 'exponential'
            elif node.target in (torch.ops.aten.randn.default, torch.ops.aten.randn.generator):
                sample.normal_()
                kind = 'normal'
            else:
                sample.uniform_()
                kind = 'uniform'
            with graph.inserting_before(first):
                arg = graph.placeholder('draw_' + kind + '_' + node.name)
            reads[id(sample)] = arg, sample
            if kind == 'exponential':
                node.target = torch.ops.aten.copy_.default
                node.args, node.kwargs = (node.args[0], arg), {}
            else:
                node.replace_all_uses_with(arg)
                graph.erase_node(node)
            continue
        if node.op != "get_attr":
            continue
        value = getattr(module, node.target)
        if isinstance(value, torch.Generator):
            continue
        if not value.numel():
            # Empty STM reservations have shape but no external state.
            with graph.inserting_before(node):
                empty = graph.call_function(torch.ops.aten.full.default, (list(value.shape), 0),
                                            {'dtype': value.dtype, 'device': value.device})
            node.replace_all_uses_with(empty)
            continue
        if id(value) not in reads:
            with graph.inserting_before(first):
                arg = graph.placeholder("read_" + node.target)
            reads[id(value)] = arg, value
        node.replace_all_uses_with(reads[id(value)][0])
    graph.eliminate_dead_code()
    args = (*carry, *(x for _, x in reads.values()))
    used = []
    for i, node in enumerate([n for n in graph.nodes if n.op == "placeholder"]):
        if node.users:
            used.append(i)
        else:
            graph.erase_node(node)
    inputs = tuple(args[i].detach().clone(memory_format=torch.contiguous_format) for i in used)
    return torch.fx.GraphModule({}, graph), inputs, tuple(used)


def capture(carry, body, condition, rounds):
    """Capture sensory ascent, selection, grammar, motor, descent and turnover."""
    if rounds < 1:
        raise ValueError("positive pump length required")

    def walk(*args):
        for _ in range(rounds):
            live = condition(*args)
            args = choose_each(live, body(*args), args)
        return args

    traced = make_fx(walk, decomposition_table=decompositions())(*carry)
    return explicit_inputs(traced, carry)


def stable_sort(x, *, stable, dim=-1, descending=False):
    """Sort equal keys in input order without arithmetic on IDs or values."""
    values, indices = torch.sort(x, dim=dim, descending=descending)
    if not stable or not x.numel() or x.ndim == 0:
        return values, indices
    v, i = values.movedim(dim, -1), indices.movedim(dim, -1)
    left, right = v[..., :-1], v[..., 1:]
    same = left == right
    if x.is_floating_point():
        same = same | (left.isnan() & right.isnan())
    groups = torch.nn.functional.pad((~same).long(), (1,0)).cumsum(-1)
    permutation = (groups * i.size(-1) + i).argsort()
    order = gather(i, -1, permutation).movedim(-1, dim)
    return gather(x, dim, order), order


def searchsorted(sorted_sequence, values, *, out_int32=False, right=False, side=None, sorter=None):
    """Bounded binary search by native MLX takes. Keep duplicate endpoints exact."""
    if sorter is not None:
        sorted_sequence = gather(sorted_sequence, -1, sorter)
    right = right or side == "right"
    size = sorted_sequence.shape[-1]
    lo = torch.zeros_like(values, dtype=torch.long)
    hi = lo + size
    for _ in range(size.bit_length()):
        mid = (lo + hi) // 2
        indices = mid.clamp_max(size - 1)
        if sorted_sequence.ndim == 1:
            x = sorted_sequence.index_select(0, indices.flatten()).reshape_as(values)
        else:
            x = gather(sorted_sequence, -1, indices)
        goes_right = x <= values if right else x < values
        lo = torch.where((lo < hi) & goes_right, mid + 1, lo)
        hi = torch.where(goes_right, hi, mid)
    return lo.int() if out_int32 else lo


def power_of_two(x):
    # An exp/log round-trip would perturb the exact binary scale of a row.
    return torch.full_like(x, 2.).pow(x)


def decompositions():
    return {torch.ops.aten.exp2.default: power_of_two,
            torch.ops.aten.gather.default: gather,
            torch.ops.aten.sort.stable: stable_sort,
            torch.ops.aten.searchsorted.Tensor: searchsorted}


def export(module, inputs, path):
    """Serialize a functional CPU program or require a single MLX partition."""
    from pathlib import Path
    path = Path(path)
    if path.suffix not in ('.pt2', '.pte'):
        raise ValueError('pump export expects a .pt2 or .pte destination')
    program = torch.export.export(module, inputs, strict=False)
    functional = program.run_decompositions({})
    if path.suffix == '.pt2':
        torch.export.save(functional, path)
    else:
        from BrickEngine import write_delegate
        from MLXWrites import rules
        write_delegate(functional.run_decompositions(rules()), path)
    return functional


def lower_saved(source, path):
    """Check all outputs and input mutations before spending memory on lowering."""
    import gc
    from BrickEngine import write_delegate
    from MLXWrites import rules
    program = torch.export.load(source)
    inputs, kwargs = program.example_inputs
    if kwargs or not all(torch.is_tensor(t) for t in inputs):
        raise ValueError('pump inputs must be a flat tensor tuple')
    rewritten = program.run_decompositions(rules())
    with torch.no_grad():
        reference = tuple(x.clone() for x in inputs)
        expected = program.module()(*reference)
        actual = rewritten.module()(*inputs)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(inputs, reference)
    print('CPU replay matched outputs and state changes', flush=True)
    del program, reference, expected, actual, inputs
    gc.collect()
    write_delegate(rewritten, path)


class Captured(Exception):
    """End the disposable export epoch before publishing any host receipts."""


class _AtBarrier(Exception):
    pass


class TrainingCapture:
    """Trace one admitted transaction, through the queued publication barrier.

    Used only on the exporter's private model. Input shapes and the admitted
    topology are specialized. The ordinary dataset, checkpoint, and CPU
    delivery callbacks stay outside the graph.
    """
    def __init__(self):
        self.strokes = self.next_ring = self.previous_ring = None

    def barrier(self, delivery, updates):
        if self.strokes is None or not updates or self.next_ring is None:
            raise RuntimeError("missing pump strokes, local updates or ring receipt")
        payload = delivery.payload
        # The host decoder checks the failure words and flag prefix before
        # it authorizes any report. Preserve that exact contract on device.
        sound = (payload[:delivery.width + len(delivery.flags)] == 0).all()
        ring = tuple(torch.where(sound, new, old)
                     for old, new in zip(self.previous_ring, self.next_ring, strict=True))
        weights = tuple(torch.where(sound, new, old) for old, new in updates.items())
        ids, strength, where, count = self.strokes
        canvas = (torch.where(sound, ids, -1), torch.where(sound, strength, 0.),
                  torch.where(sound, where, 0), torch.where(sound, count, 0))
        raise _AtBarrier((*canvas, payload, *ring, *weights))

    def trace(self, model, call):
        packet = model.environment.packet
        page, target = call['batch_override']

        def run(inputs):
            try:
                model._run_batch_once(**dict(call, batch_override=(inputs, target)))
            except _AtBarrier as result:
                return result.args[0]
            raise RuntimeError('the training brick did not reach its publication barrier')

        packet.capture = self
        try:
            traced = make_fx(run, decomposition_table=decompositions())(page)
        finally:
            packet.capture = None
        graph, tensors, used = explicit_inputs(traced, (page,))
        if not used or used[0] != 0:
            raise RuntimeError('export lost its sensory input')
        raise Captured(graph, tensors)


def training_program(xml, dataset, batch, depth, budget, path):
    """Export a fresh, shape-specialized training page on the CPU."""
    import Language
    from Models import BaseModel
    from data import TheData
    from HostReads import accelerator_rules
    from util import init_config, TheDevice
    from pathlib import Path
    Language.TheGrammar._configured = False
    defaults = Path(__file__).resolve().parents[1] / 'data' / 'model.xml'
    init_config(path=xml, defaults_path=str(defaults))
    if torch.device(TheDevice.get()).type != 'cpu':
        raise ValueError('capture the training program on CPU')
    TheData.load(dataset)
    if dataset == "math_chain":
        TheData.refresh_math_chain(answer_line=False)
    model, _ = BaseModel.from_config(xml, data=TheData)
    try:
        if not (model.no_backprop and model.single_pump and model.sparse_graph
                and model.attention_network.sigma_pi_critic and depth >= 1 and batch >= 1):
            raise ValueError('training export requires a sparse local pump with critic and a positive ring depth and batch size')
        model.train()
        if batch > model._concept_owner().nStreams:
            model.resize_streams(batch)
        model._batch_size_calibrated = True
        model.sentences_per_brick = depth
        if budget is not None:
            if budget < 1:
                raise ValueError('expected a positive sentence budget')
            model.attention_budget = budget
        model._pump_capture = TrainingCapture()
        optimizer = model.getOptimizer()
        model._optimizer = optimizer
        try:
            with accelerator_rules():
                model.runEpoch(optimizer=optimizer, batchSize=batch, split='train', max_batches=1)
        except Captured as result:
            graph, inputs = result.args
        else:
            raise RuntimeError('no training page was captured')
    finally:
        model.End()
    print('Training graph', len(list(graph.graph.nodes)), 'nodes,', len(inputs), 'inputs', flush=True)
    return export(graph, inputs, path)
