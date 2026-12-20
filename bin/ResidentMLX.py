"""Admission slots for a three-stage MLX training transaction.

Never keep live model inputs, views, or weights in the program cache. Only
the cold path materializes FX. Graph addresses and literal arguments are
checked before reusing an executable, independently of Python object IDs.
"""
import hashlib

import torch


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
        return self.call_function(name, args)

    def output(self, slots):
        self.results = slots

    def signature(self):
        # Slotted arguments contain only ATen literals and numbered
        # references. A changed alias layout must force a new program.
        h = hashlib.sha256()
        for item in (self.slots, self.results):
            h.update(repr(item).encode())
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

    def run(self, engine, inputs):
        import time
        from NativeScan import compile_page
        child, order, draws, cursor, count, width = self.rounds
        key = (self.signature(), child.signature(), order, draws, cursor, width,
               tuple((x.device, x.dtype, x.shape) for x in inputs))
        rebuilt = key not in engine.methods
        start = time.perf_counter()
        if rebuilt:
            if len(engine.methods) >= 8:
                del engine.methods[next(iter(engine.methods))]
            engine.methods[key] = compile_page(self.module(), inputs)
        execute = engine.methods[key]
        prepared = time.perf_counter()
        out = execute(*inputs, ticks=count)
        engine.last_call = dict(unit=engine.backend, rebuilt=rebuilt, ticks=count,
                                nodes=len(self.slots), prepare_s=prepared-start,
                                execute_s=time.perf_counter()-prepared, **execute.timings)
        return out
