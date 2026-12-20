"""Exercise native admission and functionalized round carry on CPU, before MLX lowering."""
import os
import torch
import NativeScan


class CPUScan(NativeScan.NativeRuntime):
    def _run(self, key, build, args, live, width, count, start):
        if any(x.device.type != 'cpu' for x in args):
            raise ValueError('CPU reference requires CPU ports')
        self.last_call = dict(rebuilt=key not in self.methods, ticks=count)
        if key not in self.methods:
            from torch.fx.experimental.proxy_tensor import make_fx
            self.methods[key] = make_fx(torch.func.functionalize(build()),
                                        tracing_mode='fake', _allow_non_fake_inputs=True)(*args)
        carry = args[:width]
        for _ in range(count):
            carry = self.methods[key](*carry, *args[width:])
        return [carry[j] for j in live]


if __name__ == '__main__':
    from unittest.mock import patch
    import bench_tree_pump
    if os.getenv('BASICMODEL_DEVICE') != 'cpu' or os.getenv('MODEL_COMPILE') != 'mlx-native':
        raise SystemExit('Set BASICMODEL_DEVICE=cpu MODEL_COMPILE=mlx-native')
    with patch.object(NativeScan, 'NativeRuntime', CPUScan):
        bench_tree_pump.main()
