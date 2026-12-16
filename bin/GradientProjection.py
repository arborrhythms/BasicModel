"""Two objective gradients, projected in each optimizer unit's metric."""
import contextlib
import torch
from GradientDiagnostics import _sum_gradients


def sides(costs, strength):
    """R owns reconstruction and lessons; A owns answers and choice rewards."""
    result = dict(R=[], A=[])
    penalty = False
    for name, value in costs.items():
        if not torch.is_tensor(value) or not value.requires_grad:
            continue
        if name.startswith('penalty.'):
            if penalty:
                continue
            penalty = True
        side = 'A' if (name in ('output', 'generate_lesson', 'chooser') or name.endswith('.A')) else 'R'
        result[side].append(value * strength if name == 'reconstruction' else value)
    return {key: sum(values) if values else None for key, values in result.items()}


def units(model):
    """Stable concept rows and durable definition edges, otherwise tensors."""
    names = {p: (name, 'tensor', None) for name, p in model.named_parameters()}
    for name, module in model.named_modules():
        book = getattr(module, 'similarity_codebook', None)
        if book is not None and isinstance(getattr(book, 'W', None), torch.nn.Parameter):
            names[book.W] = (name + '.similarity_codebook.W', 'row', None)
    for i, space in enumerate(model.conceptualSpaces):
        allocator = getattr(space, '_concept_allocator', None)
        if allocator is not None:
            matrix = allocator.layer(0)
            if isinstance(getattr(matrix, 'values', None), torch.nn.Parameter):
                names[matrix.values] = (f'definitions.{i}.values', 'edge', matrix._parameter_edge_ids)
    return names


def metric(optimizer, parameter, like, rows=None):
    """Read Adam's bias-corrected second moment without creating state."""
    group = next(g for g in optimizer.param_groups if any(p is parameter for p in g['params']))
    state = optimizer.state.get(parameter, {})
    step = state.get('step', 0)
    if 'betas' not in group or 'exp_avg_sq' not in state:
        return torch.ones_like(like)
    if torch.is_tensor(step):
        if step.device.type == 'cpu':
            step_val = float(step)  # free(step)
            if not step_val:
                return torch.ones_like(like)
            denom = 1 - group['betas'][1] ** step_val
            step_active = None
        else:
            step_active = step > 0
            beta2 = like.new_tensor(group['betas'][1])
            denom = (1 - beta2.pow(step.to(like))).clamp_min(torch.finfo(like.dtype).tiny)
    else:
        if not step:
            return torch.ones_like(like)
        denom = 1 - group['betas'][1] ** float(step)
        step_active = None
    variance = state['exp_avg_sq']
    if rows is not None:
        if variance.shape[0]:
            live = rows < variance.shape[0]
            selected = variance[torch.where(live, rows, 0)].to(like)
            variance = torch.where(live.view(*live.shape, *([1] * (selected.ndim - live.ndim))), selected, 0.)
        else:
            variance = torch.zeros_like(like)
    elif variance.shape != like.shape:
        selected = torch.zeros_like(like)
        selected[:variance.shape[0]] = variance.to(selected)
        variance = selected
    result = ((variance.to(like) / denom).sqrt() + group['eps']).reciprocal()
    return result if step_active is None else torch.where(step_active, result, 1.0)


def project(reconstruction, answer, weight, *, per_row=False):
    """Leave R intact and remove only A's opposing component."""
    shape = reconstruction.shape
    r = reconstruction.reshape(shape[0] if per_row else 1, -1)
    a = answer.reshape_as(r)
    w = weight.reshape_as(r)
    dot = (r * a * w).sum(-1)
    rr = (r.square() * w).sum(-1)
    aa = (a.square() * w).sum(-1)
    fraction = torch.where((dot < 0) & (rr > 0), dot / rr.clamp_min(torch.finfo(rr.dtype).tiny), 0.)
    removed = fraction[:, None] * r
    adjusted = a - removed
    cosine = torch.where(rr * aa > 0, dot / (rr * aa).sqrt().clamp_min(torch.finfo(rr.dtype).tiny), 0.)
    removed_norm = (removed.square() * w).sum(-1).sqrt()
    fraction_removed = torch.where(aa > 0, removed_norm / aa.sqrt().clamp_min(torch.finfo(aa.dtype).tiny), 0.)
    return adjusted.reshape(shape), torch.stack((cosine, dot.lt(0).to(dot), fraction_removed), -1)


def _aligned(gradient, rows, parameter):
    if gradient is None:
        return parameter.new_zeros((len(rows), *parameter.shape[1:]))
    if not gradient.is_sparse:
        return gradient[rows]
    gradient = gradient.coalesce()
    result = gradient.new_zeros((len(rows), *parameter.shape[1:]), layout=torch.strided)
    return result.index_add_(0, torch.searchsorted(rows, gradient.indices()[0]), gradient.values())


def _disjoint_writers(parameters, reconstruction, answer):
    """Prove disjointness on this step's graph without reading tensor data.

    Optimizer groups describe who steps each tensor. They do not determine
    which objectives can reach it through a shared encoder. Follow the live
    edges to optimizer leaves, keeping the node wrappers alive while visiting
    them. A custom backward can decline to supply a gradient on a reachable
    edge, so this proof is conservative and reports no writers itself.
    """
    if not all(p.is_leaf for p in parameters):
        return None
    leaves = {id(p) for p in parameters}
    owners = {}
    for side, cost in (('A', answer), ('R', reconstruction)):
        pending = [torch.autograd.graph.get_gradient_edge(cost).node]
        seen = set()
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            seen.add(node)
            parameter = getattr(node, 'variable', None)
            if id(parameter) in leaves:
                key = id(parameter)
                if key in owners and owners[key] != side:
                    return None
                owners[key] = side
            for parent, _ in node.next_functions:
                if parent is not None and parent not in seen:
                    pending.append(parent)
    return owners


def _without_autocast(*tensors):
    """Disable outer autocast around backward so fp32 ops keep fp32 metadata."""
    for item in tensors:
        if torch.is_tensor(item) and item.device.type in ('mps', 'cuda', 'cpu'):
            return torch.amp.autocast(device_type=item.device.type, enabled=False)
    return contextlib.nullcontext()


def _gradients(parameters, reconstruction, answer):
    with _without_autocast(reconstruction, answer, *parameters):
        if reconstruction is not None and answer is not None:
            owners = _disjoint_writers(parameters, reconstruction, answer)
            if owners is not None:
                # Both roots seed the same engine run. Keep the original sparse
                # gradients and allow unused leaves to remain inactive.
                combined = torch.autograd.grad((answer, reconstruction), parameters, allow_unused=True)
                return ((g, None) if g is None or owners[id(p)] == 'R' else (None, g)
                        for p, g in zip(parameters, combined, strict=True))

        def gradients(value, retain):
            return ((None,) * len(parameters) if value is None else
                    torch.autograd.grad(value, parameters, retain_graph=retain, allow_unused=True))
        a = gradients(answer, reconstruction is not None)
        r = gradients(reconstruction, False)
        return zip(r, a, strict=True)


def backward(model, costs, optimizer, strength, *, scale=1.):
    """One backward for disjoint writers, separate gradients for projection otherwise."""
    parameters = tuple(dict.fromkeys(p for group in optimizer.param_groups for p in group['params'] if p.requires_grad))
    # autograd.grad visits only the explicitly requested leaves. Boundary
    # receipts are activation statistics, never parameter projection units.
    n_weights = len(parameters)
    local = getattr(model, '_inverse_session', None)
    if local is not None:
        parameters += tuple(t.stack._inverse_receipt for t in local.dense if t.stack._inverse_receipt.requires_grad)
    objectives = sides(costs, strength)
    # Release each pair of engine outputs as its optimizer unit is recorded.
    # A zip over the autograd tuples retains both complete gradient banks.
    gradients = list(_gradients(parameters, objectives['R'], objectives['A']))
    gradients.reverse()
    metadata = units(model)
    receipt = model.__dict__.setdefault('_projection_epoch', {})
    writers = model.__dict__.setdefault('_projection_writers', {})
    for index, p in enumerate(parameters):
        r, a = gradients.pop()
        if r is None and a is None:
            continue
        if index >= n_weights:
            for signal in (r, a):
                if signal is not None:
                    p.grad = _sum_gradients(p.grad, signal.detach())
            continue
        writers.setdefault(id(p), set()).update(name for name, gradient in (('R', r), ('A', a)) if gradient is not None)
        name, kind, ids = metadata.get(p, (f'parameter.{index}', 'tensor', None))
        if r is None or a is None:
            # With one writer there is no opposing component. Preserve its
            # original gradient and count the same units in the epoch report.
            gradient = r if a is None else a
            rows = None
            if gradient.is_sparse:
                if gradient.sparse_dim() != 1:
                    raise RuntimeError('projection requires sparse row gradients')
                rows = gradient.coalesce().indices()[0]
            count = 1 if kind == 'tensor' else (len(rows) if rows is not None else len(p))
            stats = p.new_zeros(count, 3)
            p.grad = _sum_gradients(p.grad, gradient.detach() * scale)
            _record(receipt, name, kind, ids, p, rows, stats)
            continue
        sparse = [g.coalesce() for g in (r, a) if g.is_sparse]
        rows = None
        if sparse:
            if any(g.sparse_dim() != 1 for g in sparse):
                raise RuntimeError('projection requires sparse row gradients')
            # Dense partners have support on the whole table; ordinary sparse
            # readers need only the union of the two touched row sets.
            rows = (torch.arange(p.shape[0], device=p.device) if not r.is_sparse or not a.is_sparse
                    else torch.unique(torch.cat([g.indices()[0] for g in sparse]), sorted=True))
            rv, av = _aligned(r, rows, p), _aligned(a, rows, p)
        else:
            rv, av = r, a
        adjusted, stats = project(rv, av, metric(optimizer, p, rv, rows), per_row=kind != 'tensor')
        if rows is not None:
            adjusted = torch.sparse_coo_tensor(rows[None], adjusted, p.shape, device=p.device).coalesce()
            if not a.is_sparse:
                adjusted = adjusted.to_dense()
        combined = _sum_gradients(r, adjusted)
        p.grad = _sum_gradients(p.grad, combined.detach() * scale)
        # The statistics describe this epoch. Keep their sums on the same
        # device and materialize the public labels only when a report is read.
        _record(receipt, name, kind, ids, p, rows, stats.detach())


def _record(receipt, name, kind, ids, parameter, rows, stats):
    entry = receipt.get(name)
    if entry is None:
        dtype = torch.float32 if stats.device.type == 'mps' else torch.float64
        entry = receipt[name] = dict(
            kind=kind, sums=stats.new_zeros((0, 3), dtype=dtype),
            counts=stats.new_zeros(0, dtype=torch.long), labels={})
    width = 1 if kind == 'tensor' else parameter.shape[0]
    if kind == 'tensor':
        rows = None
    if ids is not None:
        # Edge parameters compact and grow. Their allocation names are stable.
        if entry.get('ids') is not ids:
            labels = entry['labels']
            mapping = [labels.setdefault(edge, len(labels)) for edge in ids]
            entry.update(ids=ids, mapping=stats.new_tensor(mapping, dtype=torch.long))
        width = len(entry['labels'])
        rows = entry['mapping'] if rows is None else entry['mapping'][rows]
    extra = width - entry['counts'].numel()
    if extra > 0:
        entry['sums'] = torch.nn.functional.pad(entry['sums'], (0, 0, 0, extra))
        entry['counts'] = torch.nn.functional.pad(entry['counts'], (0, extra))
    sums, counts = entry['sums'], entry['counts']
    if rows is None:
        sums[:len(stats)].add_(stats)
        counts[:len(stats)].add_(1)
    else:
        sums.index_add_(0, rows, stats.to(sums))
        counts.index_add_(0, rows, torch.ones_like(rows))


def receipt(model):
    result = {}
    for name, entry in getattr(model, '_projection_epoch', {}).items():
        kind, counts = entry['kind'], entry['counts'].tolist()
        labels = list(entry['labels']) if kind == 'edge' else range(len(counts))
        for label, n, (cosine, projected, removed) in zip(labels, counts, entry['sums'].tolist(), strict=True):
            if n:
                key = name if kind == 'tensor' else f'{name}.{kind}.{label}'
                result[key] = dict(cosine_before=cosine/n, fraction_projected=projected/n,
                                   fraction_answer_removed=removed/n, steps=n)
    return result
