"""Inter-pass hippocampal consolidation and parthood replay (item 1.35)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import torch
import torch.nn.functional as F

from util import TheXMLConfig


@dataclass
class PendingRelation:
    """Candidate ``has-a`` (Sigma) or ``is-a`` (Pi) parthood relation queued for consolidation."""

    antecedent: int
    consequent: int
    row_handle: int
    kind: str = "has-a"
    trust: float = 1.0


def _matching_slots(layer, consequent_row: int, antecedent_idx: int) -> list[tuple[int, int]]:
    """Return ``(row, slot)`` pairs across ``tied_chain(consequent_row)`` bound to ``antecedent_idx``."""
    slots: list[tuple[int, int]] = []
    for row in layer.tied_chain(int(consequent_row)):
        row_mask = layer.mask[row]
        row_idx = layer.indices[row]
        hits = (row_mask & (row_idx == int(antecedent_idx))).nonzero(as_tuple=False).flatten()
        for slot in hits.tolist():
            slots.append((row, int(slot)))
    return slots


def parthood_activity_ratio(layer, antecedent_idx: int, consequent_row: int, *, mode: str = "sigma") -> torch.Tensor:
    """Compute ``||part(a, b)||_1 / ||a||_1`` summed across ``tied_chain(consequent_row)``.

    For ``mode == 'sigma'``, presents one-hot ``a[antecedent_idx] = 1.0`` (``||a||_1 = 1.0``).
    For ``mode == 'pi'``, presents conjunctive probe ``m[antecedent_idx] = 0.5`` with
    ``1.0`` on unrelated inputs (``||a||_1 = 0.5`` over the tested part); rows in
    ``tied_chain(consequent_row)`` without an active slot for ``antecedent_idx``
    contribute ``0.0``.
    """
    ref = layer.raw_values
    ant = int(antecedent_idx)
    if mode == "sigma":
        probe = torch.zeros((1, layer.nInput), device=ref.device, dtype=ref.dtype)
        probe[0, ant] = 1.0
        denom = 1.0
        out = layer.forward_linear(probe)
        contrib = out[0, layer.tied_chain(int(consequent_row))].sum()
        return contrib / denom
    if mode == "pi":
        probe = torch.ones((1, layer.nInput), device=ref.device, dtype=ref.dtype)
        probe[0, ant] = 0.5
        denom = 0.5
        out = layer.forward_pi(probe)
        total = out.new_zeros(())
        for row in layer.tied_chain(int(consequent_row)):
            if bool((layer.mask[row] & (layer.indices[row] == ant)).any()):
                total = total + out[0, row]
        return total / denom
    raise ValueError(f"unknown parthood_activity_ratio mode {mode!r}")


class Consolidation:
    """Replay queued parthood relations, admit concentrated candidates, and refresh SVD buffers."""

    _PI_INIT_WEIGHT = 4.0
    _MIN_WEIGHT = 2.0 ** -10
    _CANDIDATE_LR = 2.0 ** -2
    _SIGMA_LR = 2.0 ** -3
    _PI_LR = 4.0

    def __init__(self, repeats: Optional[int] = None) -> None:
        if repeats is None:
            repeats = int(TheXMLConfig.get("architecture.consolidationRepeats", default=16))
        self.repeats = max(1, int(repeats))

    def verified(self, row_handle: int) -> bool:
        """Truth-maintenance / luminosity check for a queued concept handle.

        Stub until luminosity verification in ``doc/FutureWork.md`` is connected;
        currently admits every handle unless an explicit ``evidence_fn`` overrides it.
        """
        _ = row_handle
        return True

    def _forget_and_refresh(self, layer, dirty: bool) -> int:
        if layer is None:
            return 0
        has_zeroed = bool(
            (layer.mask[:layer.active_out] & (layer.weights().detach()[:layer.active_out] < self._MIN_WEIGHT)).any()
        )
        removed = layer.forget_zeroed(min_weight=self._MIN_WEIGHT) if has_zeroed else 0
        if dirty or removed > 0:
            layer.consolidate()
        return removed

    def run(
        self,
        pending: Iterable[PendingRelation],
        *,
        sigma_layer=None,
        pi_layer=None,
        evidence_fn: Optional[Callable[[int], bool]] = None,
        optimizer=None,
        max_repeats: Optional[int] = None,
    ) -> dict[str, int]:
        """Replay pending ``has-a`` / ``is-a`` relations against positive sparse Sigma/Pi layers."""
        limit = self.repeats if max_repeats is None else max(1, int(max_repeats))
        stats = {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
        dirty_sigma = False
        dirty_pi = False
        check_fn = self.verified if evidence_fn is None else evidence_fn
        touched_sigmas = set()
        touched_pi = None

        for rel in pending:
            if not bool(check_fn(rel.row_handle)):
                stats["rejected"] += 1
                continue
            if rel.kind == "has-a":
                layer, mode = sigma_layer, "sigma"
            elif rel.kind == "is-a":
                layer, mode = pi_layer, "pi"
            else:
                raise ValueError(f"unknown PendingRelation kind {rel.kind!r}")
            if layer is None:
                continue

            trust = float(rel.trust)
            if float(parthood_activity_ratio(layer, rel.antecedent, rel.consequent, mode=mode).detach()) >= trust:
                continue

            slots = _matching_slots(layer, rel.consequent, rel.antecedent)
            steps = 0

            # Admit through the competing candidate pool before tuning sparse weights.
            while not slots and steps < limit:
                if not layer.n_candidates or layer.candidate_weight is None:
                    break
                steps += 1
                stats["replayed"] += 1
                cand_probe = torch.zeros((1, layer.nInput), device=layer.raw_values.device, dtype=layer.raw_values.dtype)
                cand_probe[0, int(rel.antecedent)] = 1.0
                cand_out = layer.forward_candidates(cand_probe, competitive=True)
                win_idx = int(F.linear(cand_probe.detach(), layer.candidate_weight.detach()).argmax(dim=-1).item())
                target = max(trust, 1.0)
                off_target = (1.0 - cand_probe[0]) * layer.candidate_weight[win_idx]
                loss = F.relu(target - cand_out.sum()) + (2.0 ** -1) * off_target.abs().sum()
                if float(loss.detach()) > 0.0:
                    (grad_cand,) = torch.autograd.grad(loss, [layer.candidate_weight])
                    with torch.no_grad():
                        layer.candidate_weight.data.sub_(self._CANDIDATE_LR * grad_cand)
                promoted = layer.promote_candidates(
                    [rel.consequent],
                    optimizer=optimizer,
                    top_k=1,
                    min_concentration=0.5,
                    min_weight=2.0 ** -3,
                )
                if promoted:
                    slots = _matching_slots(layer, rel.consequent, rel.antecedent)
                    if slots:
                        if mode == "pi":
                            with torch.no_grad():
                                for row, slot in slots:
                                    layer.raw_values.data[row, slot] = self._PI_INIT_WEIGHT
                        stats["admitted"] += len(slots)
                        if mode == "sigma":
                            dirty_sigma = True
                        else:
                            dirty_pi = True
                        break

            # Tune only the admitted slot(s) for (consequent, antecedent) until ratio >= trust.
            while slots and steps < limit:
                ratio = parthood_activity_ratio(layer, rel.antecedent, rel.consequent, mode=mode)
                if float(ratio.detach()) >= trust:
                    break
                steps += 1
                stats["replayed"] += 1
                loss = F.relu(trust - ratio)
                (grad_raw,) = torch.autograd.grad(loss, [layer.raw_values])
                lr = self._SIGMA_LR if mode == "sigma" else self._PI_LR
                with torch.no_grad():
                    for row, slot in slots:
                        layer.raw_values.data[row, slot].sub_(lr * grad_raw[row, slot])
                        if mode == "pi":
                            layer.raw_values.data[row, slot].clamp_(min=1.0)
                        else:
                            layer.raw_values.data[row, slot].clamp_(min=0.0)
                if mode == "sigma":
                    dirty_sigma = True
                else:
                    dirty_pi = True

        stats["forgotten"] += self._forget_and_refresh(sigma_layer, dirty_sigma)
        stats["forgotten"] += self._forget_and_refresh(pi_layer, dirty_pi)
        return stats

    @staticmethod
    def _find_store_entry(store, ant_row: int, cons_row: int):
        ant_cols = {store.column_of_row(r) for r in store.ladder_rows_of(ant_row).values()}
        for rung in store.ladder_rows_of(cons_row).values():
            for cand_row in (rung, *store.tied(rung)):
                found = store.sigma_of(cand_row)
                if found is None:
                    continue
                _, sigma, local = found
                for col in ant_cols:
                    place = sigma.find(local, col)
                    if place is not None:
                        return sigma, local, col, int(place)
        return None

    def run_on_space(
        self,
        cs,
        *,
        optimizer=None,
        evidence_fn: Optional[Callable[[int], bool]] = None,
        max_repeats: Optional[int] = None,
    ) -> dict[str, int]:
        """Drain and replay ``cs.pending_relations()`` against LTM1 evidence and concept stores."""
        pending = cs.clear_pending_relations()
        stats = {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
        if getattr(cs, "_online_learning_frozen", False):
            return stats

        alloc = getattr(cs, "_concept_allocator", None)
        if alloc is None:
            return stats
        store = alloc.layer(0)
        bpi = getattr(getattr(cs, "basic_percepts", None), "pi", None)
        pi = getattr(store, "symbol_table", None)
        pi_layer = None if pi is None else getattr(pi, "pi", None)

        def _has_zeroed() -> bool:
            for sigma in getattr(store, "orders", ()):
                if hasattr(sigma, "forget_zeroed") and sigma.nnz:
                    _, live = sigma._host_view()[:2]
                    if live:
                        w = sigma.w(occupied_only=True).detach().cpu().tolist()
                        pk = sigma._cpu_buf("place_kind")
                        if any((p % sigma.K) > 0 and int(pk[p]) != sigma.DIAGONAL and abs(val) < self._MIN_WEIGHT
                               for p, val in zip(live, w)):
                            return True
            if pi_layer is not None and hasattr(pi_layer, "forget_zeroed") and pi_layer._n:
                w = pi_layer.w(occupied_only=True).detach().cpu().tolist()
                if any(r != inp and abs(w[e]) < self._MIN_WEIGHT for (r, inp), e in pi_layer._entry_of.items()):
                    return True
            if bpi is not None and hasattr(bpi, "forget_zeroed") and bpi.active_out:
                if bool((bpi.mask[:bpi.active_out] & (bpi.weights().detach()[:bpi.active_out] < self._MIN_WEIGHT)).any()):
                    return True
            return False

        if not pending and not _has_zeroed():
            return stats

        limit = self.repeats if max_repeats is None else max(1, int(max_repeats))
        from Spaces import ConceptRowCapacityError
        ltm1 = getattr(alloc, "parts", None)
        check_fn = self.verified if evidence_fn is None else evidence_fn
        touched_sigmas = set()
        touched_pi = None

        for rel in pending:
            if not bool(check_fn(rel.row_handle)):
                stats["rejected"] += 1
                continue
            if ltm1 is not None and rel.row_handle > 0 and ltm1.contains(rel.row_handle):
                plus, minus = ltm1.evidence(rel.row_handle)
                trust = max(float(plus), float(minus))
            else:
                trust = float(rel.trust)
            if trust <= 0.0:
                stats["rejected"] += 1
                continue

            ant_row, cons_row = cs._relation_rows(rel.antecedent, rel.consequent)
            if ant_row is None or cons_row is None or ant_row == cons_row:
                stats["rejected"] += 1
                continue

            if rel.kind == "has-a":
                entry = self._find_store_entry(store, ant_row, cons_row)
                if entry is None:
                    try:
                        admitted = cs.implies(rel.antecedent, rel.consequent)
                    except ConceptRowCapacityError:
                        admitted = False
                    if not admitted:
                        stats["rejected"] += 1
                        continue
                    stats["admitted"] += 1
                    entry = self._find_store_entry(store, ant_row, cons_row)
                    if entry is None:
                        continue
                sigma, _local, _col, place = entry
                touched_sigmas.add(sigma)
                if bool(sigma.place_negated[place]):
                    sigma.twin(place, optimizer)
                if not getattr(sigma.value, "requires_grad", False):
                    continue
                floor = 1.0 if int(sigma.place_kind[place]) == sigma.DIAGONAL else 0.0
                with torch.enable_grad():
                    for _ in range(limit):
                        ratio = sigma.w()[place]
                        if float(ratio.detach()) >= trust:
                            break
                        stats["replayed"] += 1
                        loss = F.relu(trust - ratio)
                        (grad_val,) = torch.autograd.grad(loss, [sigma.value])
                        with torch.no_grad():
                            sigma.value.data[place].sub_(self._SIGMA_LR * grad_val[place])
                            sigma.value.data[place].clamp_(min=floor)
                            if sigma.four_routes is not None:
                                sigma.four_routes.data[place, 0, 0] = sigma.value.data[place]
            elif rel.kind == "is-a":
                table = store.symbol_table
                member = table.symbol_of.get(int(rel.antecedent))
                if member is None or not table.is_made(cons_row) or member == cons_row:
                    stats["rejected"] += 1
                    continue
                entry = table.pi.find(cons_row, member)
                if entry is None:
                    try:
                        entry = table.admit(cons_row, rel.antecedent, weight=self._PI_INIT_WEIGHT)
                    except OverflowError:
                        stats["rejected"] += 1
                        continue
                    stats["admitted"] += 1
                    touched_pi = table.pi
                if not getattr(table.pi.value, "requires_grad", False):
                    continue
                with torch.enable_grad():
                    for _ in range(limit):
                        w_entry = table.pi.w(occupied_only=True)[entry]
                        ratio = 2.0 * torch.pow(w_entry.new_tensor(0.5), w_entry)
                        if float(ratio.detach()) >= trust - 1e-5:
                            break
                        stats["replayed"] += 1
                        loss = F.relu(trust - ratio)
                        (grad_val,) = torch.autograd.grad(loss, [table.pi.value])
                        with torch.no_grad():
                            table.pi.value.data[entry].sub_(self._PI_LR * grad_val[entry])
                            table.pi.value.data[entry].clamp_(min=1.0)
                        touched_pi = table.pi
            else:
                raise ValueError(f"unknown PendingRelation kind {rel.kind!r}")

        for sigma in getattr(store, "orders", ()):
            if hasattr(sigma, "forget_zeroed"):
                removed = sigma.forget_zeroed(min_weight=self._MIN_WEIGHT)
                if removed:
                    stats["forgotten"] += removed
                    touched_sigmas.add(sigma)
        if pi_layer is not None and hasattr(pi_layer, "forget_zeroed"):
            removed = pi_layer.forget_zeroed(min_weight=self._MIN_WEIGHT)
            if removed:
                stats["forgotten"] += removed
                touched_pi = pi_layer
        if bpi is not None and hasattr(bpi, "forget_zeroed"):
            removed = bpi.forget_zeroed(min_weight=self._MIN_WEIGHT)
            if removed:
                stats["forgotten"] += removed
                bpi.consolidate()

        for sigma in touched_sigmas:
            if hasattr(sigma, "consolidate_svd"):
                sigma.consolidate_svd()
        if touched_pi is not None and hasattr(touched_pi, "consolidate_svd"):
            touched_pi.consolidate_svd()

        return stats
