"""Normalize an already-unlifted, unused AOT effect interface for Inductor.

Some AOT builds remove an effect token from the call metadata but leave an
unused placeholder and empty output when no top-level effects survive.
Only that stale interface is removed; live effects and their checks stay.
"""
from functools import lru_cache

import torch


def unlift_dead_tokens(graph, inputs):
    from torch._functorch._aot_autograd.descriptors import ForwardTokenAOTInput

    placeholders = list(graph.graph.find_nodes(op='placeholder'))
    extra = len(placeholders) - len(inputs)
    if extra <= 0:
        return
    tokens = placeholders[:extra]
    if not all(isinstance(node.meta.get('desc'), ForwardTokenAOTInput)
               and not node.users for node in tokens):
        return
    output = next(iter(graph.graph.find_nodes(op='output')))
    values = output.args[0]
    if not isinstance(values, (tuple, list)) or len(values) < extra:
        return
    if not all(isinstance(node, torch.fx.Node) and node.op == 'get_attr'
               and isinstance(node.meta.get('val'), torch.Tensor)
               and tuple(node.meta['val'].shape) == (0,)
               and set(node.users) == {output} for node in values[:extra]):
        return
    output.args = (values[extra:],)
    if 'original_output_strides' in output.meta:
        output.meta['original_output_strides'] = output.meta['original_output_strides'][extra:]
    if 'user_visible_output_idxs' in output.meta:
        output.meta['user_visible_output_idxs'] = [
            index-extra for index in output.meta['user_visible_output_idxs'] if index >= extra]
    for token in tokens:
        graph.graph.erase_node(token)
    graph.graph.lint()
    graph.recompile()


def compile_inductor(graph, inputs, *, mode=None, metal=None):
    from torch._inductor.compile_fx import compile_fx, compile_fx_inner
    import torch.utils._sympy.functions as _tsf

    if not getattr(_tsf.Identity._eval_evalf, "_basicmodel_identity_evalf_patch", False):
        def _identity_eval_evalf(self, prec):
            return self.args[0]._eval_evalf(prec)
        _identity_eval_evalf._basicmodel_identity_evalf_patch = True
        _tsf.Identity._eval_evalf = _identity_eval_evalf

    def inner(module, arguments, *args, **kwargs):
        unlift_dead_tokens(module, arguments)
        return compile_fx_inner(module, arguments, *args, **kwargs)

    from torch._inductor import list_mode_options
    options = dict(list_mode_options(mode)) if mode else {}
    if metal:
        import os
        io, realize = metal
        options.update(max_fusion_unique_io_buffers=io,
                       max_fusion_size=int(os.getenv("BASICMODEL_MPS_FUSE", "64")),
                       realize_acc_reads_threshold=realize, realize_reads_threshold=realize,
                       realize_acc_reads_size_threshold=0)
    return compile_fx(graph, inputs, inner_compile=inner, config_patches=options)


def retained_backward_compiler(compiler):
    """Allow repeated differentiation of the same saved forward values."""
    from torch._functorch import config as aot_config

    def compile_graph(graph, inputs):
        with aot_config.patch(donated_buffer=False):
            compiled = compiler(graph, inputs)
            # This torch build leaves disabled donation as None, but
            # its retained-backward check requires the explicit empty
            # list once the caller's global setting is restored.
            # Normalize only the disabled sentinel: no compiled buffer
            # donation is being hidden or retroactively disabled here.
            from torch._guards import TracingContext
            context = TracingContext.try_get()
            metadata = getattr(context, "fw_metadata", None)
            if metadata is not None and metadata.bw_donated_idxs is None:
                metadata.bw_donated_idxs = []
            return compiled

    return compile_graph


@lru_cache(maxsize=None)
def retained_backend(name):
    """The named backend for a region that training may differentiate twice:
    the projected backward takes the answer's gradient and then the
    reconstruction's through one graph. One object for each name: a second
    would read to Dynamo as another backend, and recompile shared code."""
    if name not in ('inductor', 'aot_eager'):
        return name
    from torch._dynamo.backends.registry import lookup_backend
    compiler = retained_backward_compiler(compile_inductor if name == 'inductor' else lookup_backend(name))
    compiler.backend_name = name
    return compiler
