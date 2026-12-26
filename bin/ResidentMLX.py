"""Admission slots for a three-stage MLX training transaction.

Never keep live model inputs, views, or weights in the program cache. Only
the cold path materializes FX. Graph addresses and literal arguments are
checked before reusing an executable, independently of Python object IDs.
"""
import hashlib

import torch


@torch.library.custom_op("basicmodel::bias_pair", mutates_args=())
def bias_pair(bias: torch.Tensor, mass: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two live fp32 outputs. The original bias remains a separate reverse port."""
    denominator = bias + mass
    inv = torch.ones_like(denominator) / denominator
    return inv, bias * inv


@bias_pair.register_fake
def _bias_meta(bias, mass):
    common = torch.empty_like(bias + mass)
    return common, torch.empty_like(common)


class Slot(int):
    def __repr__(self):
        return f'@{int(self)}'


def resolve(value, env):
    if type(value) is Slot:
        return env[value]
    if isinstance(value, (list, tuple)):
        return type(value)(resolve(v, env) for v in value)
    if isinstance(value, dict):
        return {k: resolve(v, env) for k, v in value.items()}
    return value


class Directory:
    def __init__(self):
        self.slots = []
        self.sources = []
        self.rounds = None
        self.programs = {}

    def source(self):
        slot = Slot(len(self.slots))
        self.slots.append(None)
        self.sources.append(slot)
        return slot

    def call_function(self, op, args, kwargs=None):
        slot = Slot(len(self.slots))
        self.slots.append((op, args, kwargs))
        return slot

    def call_module(self, name, args):
        # Remove unused fixed ports before the outer page is pruned. A dead
        # round input must not keep its opening computation alive for commit.
        if name not in self.programs:
            self.rounds, args = self.scan_ports(args)
        return self.call_function(name, args)

    def output(self, slots):
        self.results = slots

    def prune(self, required=()):
        """Drop dead temporary expressions before hashing, keeping write order.

        Two admissions can create different numbers of temporary Python
        views. Reuse only if every live dependency and mutation agrees.
        """
        live = set(required)
        def visit(x):
            if type(x) is Slot:
                live.add(x)
            elif isinstance(x, (tuple, list)):
                for y in x:
                    visit(y)
            elif isinstance(x, dict):
                for y in x.values():
                    visit(y)
        visit(self.results)
        for i in reversed(range(len(self.slots))):
            item = self.slots[i]
            if item is None:
                continue
            op, args, kw = item
            schema = getattr(op, '_schema', None)
            if (i in live or isinstance(op, str) or (schema is not None and schema.is_mutable)
                    or op in (torch.ops.aten._assert_async.default, torch.ops.aten._assert_async.msg)):
                live.add(i)
                visit(args)
                visit(kw)
        if len(live) == len(self.slots):
            return self, None
        compact = Directory()
        compact.rounds = self.rounds
        compact.programs = self.programs
        indices, env = [], {}
        for i, item in enumerate(self.slots):
            if i not in live:
                continue
            if item is None:
                indices.append(Slot(i))
                env[i] = compact.source()
            else:
                op, args, kw = item
                env[i] = compact.call_function(op, resolve(args, env), resolve(kw, env))
        compact.output(resolve(self.results, env))
        return compact, indices

    def signature(self):
        # Slotted arguments contain only ATen literals and numbered
        # references. A changed alias layout must force a new program.
        h = hashlib.sha256()
        for item in (self.slots, self.results):
            h.update(repr(item).encode())
        for name, (child, order, count, width, limit) in self.programs.items():
            h.update(repr((name, order, count, width, limit)).encode())
            h.update(child.signature())
        return h.digest()

    def module(self, order=None, draws=(), cursor=None):
        from MLXScan import Rounds
        graph = torch.fx.Graph()
        env = {}
        children = {}
        order = self.sources if order is None else order
        for i, slot in enumerate(order):
            env[slot] = graph.placeholder('p' + str(i))
        if cursor is not None:
            for slot in draws:
                row = graph.call_function(torch.ops.aten.index_select.default, (env[slot], 0, env[cursor]))
                env[slot] = graph.call_function(torch.ops.aten.squeeze.dim, (row, 0))
            graph.call_function(torch.ops.aten.add_.Scalar, (env[cursor], 1))
        for i, item in enumerate(self.slots):
            if item is None:
                continue
            op, args, kwargs = item
            args = resolve(args, env)
            if isinstance(op, str):
                if op in self.programs:
                    child, places, count, width, limit = self.programs[op]
                    children[op] = Rounds(child.module(places), count, width, runtime_limit=limit)
                else:
                    child, places, samples, clock, count, width = self.rounds
                    children[op] = Rounds(child.module(places, samples, clock), count, width)
                env[i] = graph.call_module(op, args)
            else:
                env[i] = graph.call_function(op, args, resolve(kwargs, env) if kwargs else {})
        graph.output(resolve(self.results, env))
        graph.eliminate_dead_code(lambda node: node.op == 'call_module' or node.is_impure())
        return torch.fx.GraphModule(children, graph)

    def bind_loop(self, child, inputs, ports, fixed, arrays, count):
        carried = tuple(inputs[id(x)] for x in ports)
        cursor = None
        if arrays:
            cursor = child.source()
            child.output((*child.results, cursor))
            carried += (cursor,)
        order = carried + tuple(inputs[id(x)] for x in fixed)
        self.rounds = child, order, tuple(arrays), cursor, count, len(carried)

    def scan_ports(self, args):
        """Canonicalize only unused pure work. Preserve writable and random ports."""
        child, order, draws, cursor, count, width = self.rounds
        compact, sources = child.prune((*order[:width], *draws))
        if sources is None:
            return self.rounds, args
        mapping = dict(zip(sources, compact.sources, strict=True))
        kept = [(mapping[s], x) for s, x in zip(order, args, strict=True) if s in mapping]
        places, values = zip(*kept)
        return (compact, places, tuple(mapping[s] for s in draws), mapping.get(cursor),
                count, width), values

    def run(self, engine, inputs):
        import time
        from NativeScan import compile_page, _layout_limit
        page, ports = self.prune()
        if ports is not None:
            by_slot = dict(zip(self.sources, inputs, strict=True))
            inputs = tuple(by_slot[i] for i in ports)
        child, order, draws, cursor, count, width = self.rounds
        key = (page.signature(), child.signature(), order, draws, cursor, width,
               tuple((x.device, x.dtype, x.shape) for x in inputs))
        rebuilt = key not in engine.methods
        start = time.perf_counter()
        if rebuilt:
            if len(engine.methods) >= _layout_limit():
                del engine.methods[next(iter(engine.methods))]
            engine.methods[key] = compile_page(page.module(), inputs, round_methods=engine.round_methods)
        execute = engine.methods[key]
        prepared = time.perf_counter()
        out = execute(*inputs, ticks=count)
        engine.last_call = dict(unit=engine.backend, rebuilt=rebuilt, ticks=count,
                                nodes=len(page.slots), admitted=len(self.slots), prepare_s=prepared-start,
                                execute_s=time.perf_counter()-prepared, **execute.timings)
        if execute.timings.get('synchronized'):
            # Identify which part of the resident key missed across rehearsal
            # and measurement without logging values or retaining examples.
            engine.last_call.update(page_id=key[0].hex()[:16], round_id=key[1].hex()[:16],
                                    binding_id=hashlib.sha256(repr(key[2:]).encode()).hexdigest()[:16])
        return out
