"""Equal Euclidean L1-ball input budgets for full candidates and ordinary indexed rows."""
import torch


def simplex(weights, radius=1.0):
    """Euclidean projection onto nonnegative powers summing to ``radius`` per row."""
    # Translation leaves the projection unchanged. Center before subtracting
    # the threshold so a large shared offset cannot erase the allowance.
    centered = weights - weights.amax(1, keepdim=True)
    ordered = centered.sort(dim=1, descending=True).values
    k = torch.arange(1, 1 + weights.shape[1], device=weights.device)
    threshold = ((ordered.cumsum(1) - float(radius)) / k).amax(1, keepdim=True)
    return (centered - threshold).relu()


def l1_ball(weights, radius=1.0, *, nonneg=False):
    """Exact Euclidean projection onto the L1 ball ``||w||_1 <= radius``.

    Rows already inside the ball keep their exact entries and radial gradients;
    rows outside are soft-thresholded onto the simplex boundary so wide full
    receptive fields sparsify organically toward active children.
    """
    r = float(radius)
    if nonneg:
        v = weights.clamp_min(0.)
        mass = v.sum(1, keepdim=True)
        return torch.where(mass > r, simplex(v, radius=r), v)
    v = weights.abs()
    mass = v.sum(1, keepdim=True)
    projected = weights.sign() * simplex(v, radius=r)
    return torch.where(mass > r, projected, weights)


def _untouched(updated, *parameters):
    """Whether a step that changed the parameters ``updated`` (their ids;
    None, every parameter) changed none of these."""
    return updated is not None and not any(id(p) in updated for p in parameters if p is not None)


def _restore_frozen(block, result, row_offset, count, frozen):
    if frozen:
        held = [i for i in range(count) if row_offset + i in frozen]
        if held:
            result[held] = block[held]
    block.copy_(result)


def _project_sigma_full(sigma, frozen, *, updated=None):
    w = sigma.candidate_weight
    neg = getattr(sigma, 'candidate_against', None)
    if _untouched(updated, w, neg):
        return
    # Other current orders are inaccessible. Do not charge for their
    # reserved storage. Both the bias and delayed inputs are legal.
    if hasattr(sigma, 'source_range'):
        lo, hi = sigma.source_range
        pos_parts = (w[:, lo:hi], w[:, sigma._bias_column:])
        neg_parts = None if neg is None else (neg[:, lo:hi], neg[:, sigma._bias_column:])
    else:
        pos_parts = (w,)
        neg_parts = None if neg is None else (neg,)
    if neg_parts is not None:
        blocks = (*pos_parts, *neg_parts)
        widths = [b.shape[1] for b in blocks]
        projected = l1_ball(torch.cat(blocks, dim=1), nonneg=True).split(widths, dim=1)
    else:
        blocks = pos_parts
        widths = [b.shape[1] for b in blocks]
        projected = l1_ball(torch.cat(blocks, dim=1), nonneg=False).split(widths, dim=1)
    for block, res in zip(blocks, projected, strict=True):
        _restore_frozen(block, res, sigma.candidate_start, sigma.n_candidates, frozen)


def _project_sigma_indexed(sigma, row_offset, frozen, *, updated=None):
    if not hasattr(sigma, 'table') or not getattr(sigma, 'nOutput', 0):
        return
    n_out, K = sigma.table.shape
    active = sigma.table >= 0
    if not active.numel():
        return
    if getattr(sigma, 'four_routes', None) is not None:
        param = sigma.four_routes
        if _untouched(updated, param):
            return
        flat = param.view(n_out, K, 4)
        masked = torch.where(active[..., None], flat.clamp_min(0.), 0.).reshape(n_out, K * 4)
        projected = l1_ball(masked, nonneg=True).reshape(n_out, K, 4)
        result = torch.where(active[..., None], projected, flat)
        _restore_frozen(flat, result, row_offset, n_out, frozen)
        return
    param = getattr(sigma, 'value', None)
    if param is None or _untouched(updated, param):
        return
    # Preserve fixed LDU diagonal pivots while bounding free sparse weights.
    kind = sigma.place_kind.view(n_out, K)
    free = active & (kind != sigma.DIAGONAL)
    if not free.numel():
        return
    flat = param.view(n_out, K)
    masked = torch.where(free, flat.clamp_min(0.), 0.)
    projected = l1_ball(masked, nonneg=True)
    result = torch.where(free, projected, flat)
    _restore_frozen(flat, result, row_offset, n_out, frozen)


def _project_pi_indexed(pi, row_offset, frozen, *, updated=None):
    if not hasattr(pi, 'exponents') or not hasattr(pi, 'coordinates'):
        return
    param = pi.exponents
    if _untouched(updated, param):
        return
    active = pi.coordinates >= 0
    if not active.numel():
        return
    masked = torch.where(active, param.clamp_min(0.), 0.)
    projected = l1_ball(masked, nonneg=True)
    result = torch.where(active, projected, param)
    _restore_frozen(param, result, row_offset, len(param), frozen)


def _project_symbol_pi(store, frozen, *, updated=None):
    table = getattr(store, 'symbol_table', None)
    pi = getattr(table, 'pi', None)
    if pi is None or not getattr(pi, 'nnz', 0):
        return
    param = pi.value
    if _untouched(updated, param):
        return
    n = int(pi.nnz)
    rows = pi.entry_row[:n]
    free = (rows >= 0) & (pi.entry_kind[:n] != pi.DIAGONAL)
    if not free.numel():
        return
    free_idx = free.nonzero().flatten()
    unique_rows = torch.unique(rows[free_idx]).tolist()
    for row in unique_rows:
        if int(row) in frozen:
            continue
        slots = free_idx[rows[free_idx] == row]
        vals = param.index_select(0, slots).unsqueeze(0)
        projected = l1_ball(vals, nonneg=True).squeeze(0)
        param.index_copy_(0, slots, projected)


@torch.no_grad()
def project(owner, *, updated=None):
    """Apply the same Euclidean L1-ball budget (<= 1) to full candidates and
    ordinary indexed Sigma and Pi rows, preserving frozen rows and optimizer state.
    ``updated``: the ids of the parameters a step changed; only theirs are read."""
    first = getattr(owner, 'order_zero', None)
    if first is None:
        return
    store = owner._concept_allocator.layer(0)
    frozen = owner._frozen_rows()
    starts = getattr(store, '_starts', None)

    if hasattr(first, 'full_start'):
        _project_sigma_full(first, frozen, updated=updated)
    _project_sigma_indexed(first, 0, frozen, updated=updated)

    for idx, sigma in enumerate(getattr(store, 'orders', ())):
        if hasattr(sigma, 'full_start'):
            _project_sigma_full(sigma, frozen, updated=updated)
        row_offset = int(starts[idx]) if starts is not None and idx < len(starts) else 0
        _project_sigma_indexed(sigma, row_offset, frozen, updated=updated)

    order_offset = 0
    for pi in getattr(store, 'field_pi', ()):
        if hasattr(pi, 'full_start'):
            w = pi.candidate_weight
            if not _untouched(updated, w):
                _restore_frozen(w, l1_ball(w, nonneg=True), pi.candidate_start, pi.n_candidates, frozen)
        _project_pi_indexed(pi, order_offset, frozen, updated=updated)
        order_offset += int(getattr(pi, 'nOutput', 0))

    _project_symbol_pi(store, frozen, updated=updated)
