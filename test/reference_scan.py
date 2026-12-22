"""Exercise native admission and functionalized round carry on CPU, before MLX lowering."""
import os
import time
import torch
import NativeScan


class CPUScan(NativeScan.NativeRuntime):
    def _compile(self, body, args):
        from torch.fx.experimental.proxy_tensor import make_fx
        body = make_fx(torch.func.functionalize(body),
                       tracing_mode='fake', _allow_non_fake_inputs=True)(*args)

        NativeScan._prune_overwrites(body)
        body.recompile()
        NativeScan.audit_lowering(body)
        return body

    def _run(self, key, build, args, live, width, count, start):
        if any(x.device.type != 'cpu' for x in args):
            raise ValueError('CPU reference requires CPU ports')
        method, rebuilt = self._method(key, build, args)
        self.last_call = dict(rebuilt=rebuilt, ticks=count)
        begin = time.perf_counter()
        carry = args[:width]
        for _ in range(count):
            carry = method(*carry, *args[width:])
        self.last_call['execute_s'] = time.perf_counter() - begin
        return [carry[j] for j in live]


def staged_page(graph, inputs, **kwargs):
    """Exercise the native stage boundaries on CPU, including tiled member learning."""
    from types import SimpleNamespace
    from torch.fx.experimental.proxy_tensor import make_fx
    from NativeScan import ResidentStages, _Marker, split_members

    def trace(fn, xs):
        body = make_fx(torch.func.functionalize(fn), tracing_mode='fake',
                       _allow_non_fake_inputs=True)(*xs)
        NativeScan._prune_overwrites(body)
        # Like MLX, return new arrays rather than mutating the input ports.
        for n in body.graph.nodes:
            if n.target == torch.ops.aten.copy_.default:
                n.target = torch.ops.aten.copy.default
        body.recompile()
        return body

    mx = SimpleNamespace(concatenate=torch.cat, async_eval=lambda *_: None,
                         eval=lambda *_: None, get_peak_memory=lambda: 0)

    def region(module):
        for n in module.graph.nodes:
            if n.target == torch.ops.basicmodel.member_scan.default:
                return split_members(module, n, region, lambda fn, xs: region(trace(fn, xs)), mx)
        return lambda *xs: (*module(*xs), torch.tensor(True))

    loop = graph.rounds_0
    graph.rounds_0 = _Marker(loop.width)
    try:
        body = trace(graph, inputs)
    finally:
        graph.rounds_0 = loop
    marker, = [n for n in body.graph.nodes if n.target == torch.ops.basicmodel.native_rounds.default]
    examples = [torch.empty_strided(n.meta['val'].shape, n.meta['val'].stride(),
                                    dtype=n.meta['val'].dtype, device='cpu') for n in marker.args[0]]
    step = region(trace(loop.step, examples))
    stages = ResidentStages(body, marker, region, step, loop.width)

    def execute(*xs, ticks):
        return stages.execute(mx, xs, ticks, False)
    execute.timings = {}
    return execute


if __name__ == '__main__':
    from unittest.mock import patch
    import bench_tree_pump
    if os.getenv('BASICMODEL_DEVICE') != 'cpu' or os.getenv('MODEL_COMPILE') != 'mlx-native':
        raise SystemExit('Set BASICMODEL_DEVICE=cpu MODEL_COMPILE=mlx-native')
    with patch.object(NativeScan, 'NativeRuntime', CPUScan):
        bench_tree_pump.main()
