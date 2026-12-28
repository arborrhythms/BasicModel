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

    def __init__(
        self,
        repeats: Optional[int] = None,
        *,
        truth_layer=None,
        ltm_store=None,
        basis=None,
        conflict_threshold: float = 0.5,
    ) -> None:
        if repeats is None:
            repeats = int(TheXMLConfig.get("architecture.consolidationRepeats", default=16))
        self.repeats = max(1, int(repeats))
        self._truth_layer = truth_layer
        self._ltm_store = ltm_store
        self._basis = basis
        self.conflict_threshold = float(conflict_threshold)
        self.last_clarifications: list[str] = []

    def set_verification_context(self, truth_layer=None, ltm_store=None, basis=None) -> None:
        """Bind optional ``TruthLayer`` / ``LTM0`` / codebook context for luminosity checks."""
        self._truth_layer = truth_layer
        self._ltm_store = ltm_store
        self._basis = basis

    def verified(self, row_handle: int) -> bool:
        """Truth-maintenance / luminosity check for a queued concept handle.

        When no ``truth_layer`` or ``ltm_store`` is attached, admits every handle
        (unless an explicit ``evidence_fn`` overrides it). When attached, enforces
        positive net trust and rejects candidates involved in contradictory
        ``TruthLayer`` evidence or violating ``admissible()``.
        """
        handle = int(row_handle)
        ltm = self._ltm_store
        truth_layer = self._truth_layer
        if ltm is None and truth_layer is None:
            return True

        trust_val = None
        idea_vec = None
        if ltm is not None:
            row_idx = None
            n_ltm = len(ltm)
            if hasattr(ltm, "row_names"):
                hits = (ltm.row_names[:n_ltm] == handle).nonzero(as_tuple=False).flatten()
                if hits.numel():
                    row_idx = int(hits[0].item())
            if row_idx is None and hasattr(ltm, "location"):
                try:
                    found = ltm.location(handle)
                    if found is not None:
                        row_idx = int(found)
                except (KeyError, ValueError, TypeError):
                    row_idx = None
            if row_idx is None and 0 <= handle < n_ltm:
                row_idx = handle
            if row_idx is not None and 0 <= int(row_idx) < n_ltm and hasattr(ltm, "trust"):
                trust_val = float(ltm.trust[int(row_idx)].item())
                if trust_val <= 0.0:
                    msg = f"Clarification: LTM row {int(row_idx)} (handle {handle}) rejected due to non-positive trust ({trust_val:.2f})."
                    if msg not in self.last_clarifications:
                        self.last_clarifications.append(msg)
                    return False
                if hasattr(ltm, "slots"):
                    idea_vec = ltm.slots[int(row_idx)].detach()
                    n_dim = getattr(truth_layer, "nDim", None)
                    if n_dim is not None and idea_vec.shape[-1] >= int(n_dim):
                        idea_vec = idea_vec[: int(n_dim)]
            parts = getattr(ltm, "parts", None)
            if parts is not None and handle > 0 and parts.contains(handle):
                plus, minus = parts.evidence(handle)
                if float(minus) > float(plus) or max(float(plus), float(minus)) <= 0.0:
                    msg = f"Clarification: LTM1 handle {handle} rejected by evidence (+{float(plus):.2f}/-{float(minus):.2f})."
                    if msg not in self.last_clarifications:
                        self.last_clarifications.append(msg)
                    return False

        if truth_layer is not None:
            _score, contradictions = truth_layer.consistency(basis=self._basis, return_report=True)
            clarifications = (
                truth_layer.suggest_clarifications(basis=self._basis)
                if getattr(self, "_clarify", True) and contradictions
                else []
            )
            if contradictions:
                sources = list(getattr(truth_layer, "_sources", ()))
                trusts = list(getattr(truth_layer, "_trusts", ()))
                for c_idx, (i, j, desc) in enumerate(contradictions):
                    src_i = sources[i] if i < len(sources) else None
                    src_j = sources[j] if j < len(sources) else None
                    t_i = float(trusts[i]) if i < len(trusts) else 1.0
                    t_j = float(trusts[j]) if j < len(trusts) else 1.0
                    involved = (handle in (src_i, src_j)) or (
                        trust_val is not None and min(t_i, t_j) <= 0.0 and handle < 0
                    )
                    matches_low_trust = (
                        (src_i == handle and (t_i <= 0.0 or abs(t_i) < abs(t_j)))
                        or (src_j == handle and (t_j <= 0.0 or abs(t_j) < abs(t_i)))
                    )
                    if involved and matches_low_trust:
                        note = clarifications[c_idx] if c_idx < len(clarifications) else f"Clarification: contradiction ({desc}) on handle {handle}."
                        if note not in self.last_clarifications:
                            self.last_clarifications.append(note)
                        return False
            if idea_vec is not None and trust_val is not None:
                signed_cand = idea_vec * trust_val
                if not truth_layer.admissible(signed_cand, threshold=self.conflict_threshold):
                    msg = f"Clarification: handle {handle} exceeds conflict mass threshold ({self.conflict_threshold:.2f})."
                    if msg not in self.last_clarifications:
                        self.last_clarifications.append(msg)
                    return False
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

            # This maintenance API records verified structural edges. They
            # are independent of the graph's learned receptive fields.
            if not slots:
                initial = self._PI_INIT_WEIGHT if mode == "pi" else self._MIN_WEIGHT
                layer.admit(rel.consequent, rel.antecedent, initial)
                slots = _matching_slots(layer, rel.consequent, rel.antecedent)
                stats["admitted"] += len(slots)
                dirty_sigma |= mode == "sigma"
                dirty_pi |= mode == "pi"

            # Tune only the admitted slot(s) for (consequent, antecedent) until ratio >= trust.
            while slots and steps < limit:
                ratio = parthood_activity_ratio(layer, rel.antecedent, rel.consequent, mode=mode)
                if float(ratio.detach()) >= trust:
                    break
                steps += 1
                stats["replayed"] += 1
                loss = F.relu(trust - ratio)
                if not layer.raw_values.requires_grad:
                    grad_raw = torch.ones_like(layer.raw_values) * loss * (1 if mode == 'pi' else -1)
                else:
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
        if store.__dict__.get('_delayed_columns') and store.row_order(ant_row) == store.row_order(cons_row):
            ant_cols.add(store.delayed_column(ant_row))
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

    @staticmethod
    def _remembered(cs, ltm, start_row=None):
        """Read surviving M1 handles, including positioned WFF operands.

        Handles in the two stores are separate namespaces. Never apply the
        trust of an unrelated M0 at the same integer to a symbolic relation.
        """
        from Memory import SYMBOL, OCCURRENCE
        from FieldProjection import inventory, _point_seed

        parts = ltm.parts
        handles = (None if start_row is None else parts.occurrence_edges(
            ltm.row_name(i) for i in range(start_row, len(ltm))))
        parts.refresh_effective(handles=handles)
        concepts = {}
        rows = None

        def symbol(ref):
            nonlocal rows
            kind, name = ref
            if kind == SYMBOL:
                return name
            if kind != OCCURRENCE:
                return None
            if name in concepts:
                return concepts[name]
            index = ltm.index_of_row(name)
            if index is None:
                return None
            reference = ltm.referent_of(index)
            result = None
            if reference is not None and reference[0] == 'sym':
                result = reference[1]
            elif reference is None:
                # Unseated WFF nodes have only their point. Use the same
                # order-restricted match as wholes and decline ambiguous ties.
                if rows is None:
                    rows = inventory(cs)
                point = ltm.slots[index]
                if rows and point.numel() == cs.similarity_codebook.W.shape[-1]:
                    order = ltm.order_of_row(index)
                    if order < 0:
                        # A legacy point-only clause can replay a uniquely
                        # identified seat. Never infer syntax or certify an
                        # unresolved typed tree from a similar point.
                        from RecalledTrees import PRESENT, RULE, OPERATOR, CONCEPT
                        record = ltm.tree_links[index]
                        if (not int(record[PRESENT]) or int(record[RULE]) >= 0
                                or int(record[OPERATOR]) >= 0 or int(record[CONCEPT]) >= 0):
                            return None
                        codes = cs.similarity_codebook.lookup_rows(rows)
                        support = (codes == point.to(codes)).all(-1).to(codes.dtype)
                    else:
                        direct, _, _ = _point_seed(cs, rows, point, order)
                        support = direct[:, 0, 0, 0]
                    winners = ((support > 0) & (support == support.max())).nonzero().flatten()
                    if len(winners) == 1:
                        result = cs.concept_id_at_row(rows[int(winners[0])])
            concepts[name] = result
            return result

        for handle in (parts.indices().tolist() if handles is None else handles):
            left, right = parts.references(handle)
            plus = float(parts.effective_plus[handle])
            minus = float(parts.effective_minus[handle])
            if right[0] == OCCURRENCE and left[0] == OCCURRENCE:
                first = ltm.index_of_row(left[1])
                whole = ltm.index_of_row(right[1])
                if first is None or whole is None:
                    continue
                if int(parts.position[handle]):
                    # The link records operand position. Its parent's
                    # evidence supplies polarity, including the paired row.
                    plus, minus = ltm.evidence_of(whole)
                    siblings = ([(None, other) for other in parts.parts(right)] if handles is None
                        else [(h, parts.references(h)[0]) for h in handles
                              if parts.references(h)[1] == right])
                    for sibling_handle, other in siblings:
                        positioned = (ltm.places_of(other, right) if sibling_handle is None
                                      else int(parts.position[sibling_handle]))
                        if other[0] != OCCURRENCE or positioned:
                            continue
                        sibling = ltm.index_of_row(other[1])
                        if sibling is not None and torch.equal(ltm.slots[sibling], ltm.slots[whole]):
                            minus = max(minus, ltm.evidence_of(sibling)[1])
                elif minus and torch.equal(ltm.slots[first], ltm.slots[whole]):
                    continue
            if max(plus, minus) <= 0:
                continue
            a, b = symbol(left), symbol(right)
            if a is not None and b is not None and a != b:
                yield handle, a, b, plus, minus

    @torch.no_grad()
    def _replay_memory(self, cs, store, ltm, stats, optimizer, limit, evidence_fn, start_row=None):
        """Train existing and new ladder reads from both retained lanes."""
        from Spaces import ConceptRowCapacityError
        targets = {}
        for handle, a, b, plus, minus in self._remembered(cs, ltm, start_row):
            if evidence_fn is not None and not evidence_fn(handle):
                stats['rejected'] += 1
                continue
            # Join repeated testimony before replay so physical row order
            # cannot decide which side of a contradiction survives.
            prior = targets.get((a, b), (0., 0.))
            targets[a, b] = max(plus, prior[0]), max(minus, prior[1])
        for (a, b), (plus, minus) in targets.items():
            source, target = cs._relation_rows(a, b)
            if source is None or target is None or source == target:
                stats['rejected'] += 1
                continue
            entry = self._find_store_entry(store, source, target)
            if entry is None:
                try:
                    if ((b, a) in targets and store.__dict__.get('_delayed_columns')
                            and store.row_order(source) == store.row_order(target) > 0):
                        admitted = cs.add_thing_edge(target, ('delayed', source)) is not None
                    else:
                        admitted = cs.implies(a, b)
                except ConceptRowCapacityError:
                    admitted = False
                entry = self._find_store_entry(store, source, target) if admitted else None
                if entry is None:
                    stats['rejected'] += 1
                    continue
                stats['admitted'] += 1
            sigma, row, col, place = entry
            if not sigma.value.requires_grad and not getattr(getattr(optimizer, 'model', None), 'no_backprop', False):
                continue
            # A diagonal is a positive pivot. Preserve it and compensate
            # on the independent not-value read when evidence is negative.
            reads = sigma.table[row].tolist()
            pos = row * sigma.K + reads.index(col) if col in reads else None
            neg_col = col + sigma.nSymbols
            neg = row * sigma.K + reads.index(neg_col) if neg_col in reads else None
            floor = 1. if pos is not None and int(sigma.place_kind[pos]) == sigma.DIAGONAL else 0.
            if (minus and neg is None) or (plus and pos is None):
                if -1 not in reads:
                    stats['rejected'] += 1
                    continue
                if neg is None:
                    neg = sigma.add_read(row, neg_col, optimizer)
                else:
                    pos = sigma.add_read(row, col, optimizer)
            offset = max(0., floor - plus) if minus else 0.
            for at, goal in ((pos, max(floor, plus)), (neg, minus + offset)):
                if at is None:
                    continue
                for _ in range(limit):
                    weight = float(sigma.w(unsigned=True)[at])
                    if abs(goal - weight) < self._MIN_WEIGHT:
                        break
                    # Bounded steps on the effective coefficient, preserving
                    # the other entries that share its LDU scale.
                    new = weight + max(-self._SIGMA_LR, min(self._SIGMA_LR, goal - weight))
                    before = float(sigma.value[at])
                    sigma.set_w(at, new, bounded=True)
                    if float(sigma.value[at]) == before:
                        break
                    stats['replayed'] += 1
                if sigma.four_routes is not None:
                    sigma.four_routes[at, 0].zero_()
            if sigma.four_routes is not None:
                sigma.four_routes[place, 0, 0] = plus
                sigma.four_routes[place, 0, 1] = minus

    @staticmethod
    def _presentation_loss(cs, source, destination, lanes, layers, step=None, *, credit_mask=None):
        """Present held coordinates through the seated Pi/Sigma ladder.

        An LTM point is already a conceptual code. Start at field Pi zero,
        without inventing sensory observations or using live delay columns.
        Compare the responses at each order with the held target's code.
        """
        from Symbols import FieldPi
        def affinity(codes, points):
            if credit_mask is None:
                return F.cosine_similarity(codes[:, None], points[None], dim=-1).clamp(0, 1)
            # Online replay contains all bounded STM slots in every lane.
            # Do not materialize [concepts, lanes * nodes, coordinates].
            with torch.autocast(points.device.type, enabled=False):
                left = F.normalize(codes.float(), dim=-1, eps=1.e-8)
                right = F.normalize(points.float(), dim=-1, eps=1.e-8)
                return (left @ right.T).to(points).clamp(0, 1)
        points = source.clamp(0, 1)
        field = torch.stack((points, torch.zeros_like(points)), 1)
        loss = source.new_zeros(())
        previous = None
        for sigma, pi in layers:
            seats = sigma.candidate_seats
            with torch.no_grad():
                codes = cs.similarity_codebook.lookup_rows(seats).to(source)
                if pi.activations:
                    # A recalled point names the order's actual concepts,
                    # not only the seats still open in it.
                    first = seats[0] - sigma.candidate_indices()[0] - sigma.full_start
                    held = cs.similarity_codebook.lookup_rows(
                        first + torch.arange(pi.nOutput, device=seats.device)).to(source)
                    recalled = affinity(held, source)
                    if previous is not None:
                        # An unplaced concept stands where the symbols it reads stand.
                        read = sigma.candidate_weight.index_select(1, previous[0]).to(source) @ previous_codes
                        codes = torch.where(codes.any(-1, keepdim=True), codes, read)
                        held = held.index_copy(0, sigma.candidate_indices() + sigma.full_start, codes)
                # Before placement, a symbol has no coordinate code yet.
                # Use its own Pi receptive field until it has one.
                if pi.n_candidates:
                    read = pi.receptive_weights().to(source).clamp(0, 1)
                    if pi.activations:
                        read = read @ held  # the concepts it reads, as coordinates
                    codes = torch.where(codes.any(-1, keepdim=True), codes, read)
                    previous_codes = codes
                similarity = affinity(codes, destination)
                desired = similarity[..., None] * lanes
            if previous is not None:
                columns, values = previous
                rows = sigma.candidate_indices() + sigma.full_start
                response = sigma(values[:, :, None], columns, rows, paired=True).squeeze(2)
                if not pi.n_candidates:
                    # At the forest top there is no outgoing Pi. Its
                    # predecessor's representation is the teaching signal.
                    desired = torch.where(codes.any(-1)[:, None, None], desired, previous_target)
                loss = loss + F.mse_loss(response, desired)
                if step is not None:
                    from LocalLearning import delta
                    for w, evidence in ((sigma.candidate_weight, values),
                                        (sigma.candidate_against, values.flip(-1))):
                        if w is not None:
                            error = desired - response
                            if credit_mask is not None:
                                error = error * credit_mask[None, :, None]
                            correction = delta(evidence.flatten(1).T, error.flatten(1).T)
                            step.expectation(w, torch.zeros_like(w).index_add(1, columns, correction.to(w)))
                if not pi.n_candidates:
                    break
                if not pi.activations:
                    field = FieldPi.field(codes, response)
            if pi.activations:
                # Carry actual concept activations up the ladder with the
                # same order-local IDs.
                stated = torch.stack((recalled, torch.zeros_like(recalled)), -1)
                if previous is not None:
                    stated = stated.index_copy(0, pi.candidate_indices() + pi.full_start, response.to(stated))
                field = stated.movedim(0, -1)
            else:
                stated = field.new_zeros(pi.nOutput, *field.shape[:-1])
            symbols, _ = pi(field, stated)
            values = symbols.index_select(0, pi.candidate_indices() + pi.full_start)
            loss = loss + F.mse_loss(values, desired)
            if step is not None:
                from LocalLearning import delta
                from Layers import membership_log
                error = desired - values
                if credit_mask is not None:
                    error = error * credit_mask[None, :, None]
                step.expectation(pi.candidate_weight, delta(membership_log(field),
                    error.movedim(0, -1)))
            previous = seats, values
            previous_target = desired
        return loss

    @staticmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def present_ltm(cs, ltm, batch_size, *, normalize_candidates=False, start_row=None):
        """One offline pass over primitive ideas and ordered relation pairs.

        Present a point as context and ask for its own activation (S0) or
        that of its recorded consequent (S1). Train the expectation reader
        and seated conceptual layers. No access, reward, new name or write to the evidence store.
        """
        from Memory import OCCURRENCE, SYMBOL
        counts = {'s0': 0, 's1': 0}
        if start_row is not None and (ltm is None or not 0 <= start_row <= len(ltm)):
            raise ValueError('start_row must be inside the current LTM')
        reader = getattr(cs, 'concept_expectation', None)
        if (reader is None or ltm is None or getattr(cs, '_online_learning_frozen', False)
                or reader.width != ltm.slots.shape[-1]):
            return counts
        params = [p for p in reader.parameters() if p.requires_grad]
        # A trainable base rate says nothing about ownership of the
        # seated candidate banks. Replay the Sigma/Pi stack locally even
        # when a legacy optimizer still owns the predictor's bias.
        local = reader.predictor.use_sigma_pi
        if local:
            params = list(reader.parameters())
        if not params:
            return counts
        if batch_size < 1:
            raise ValueError('replay requires a positive batch size')

        store = cs._concept_allocator.layer(0) if hasattr(cs, '_concept_allocator') else None
        layers = []
        if store is not None and hasattr(store, 'field_pi') and hasattr(cs, 'order_zero'):
            for sigma, pi in zip((cs.order_zero, *store.orders), store.field_pi):
                # A zero-order-only space has neither an outgoing field
                # Pi nor a higher Sigma. It can still train expectation.
                if not layers and not pi.n_candidates:
                    break
                if not hasattr(sigma, 'full_start') or (pi.n_candidates and not hasattr(pi, 'full_start')):
                    break
                if layers:
                    params.extend(p for p in (sigma.candidate_weight, sigma.candidate_against)
                                  if p is not None and p.requires_grad)
                layers.append((sigma, pi))
                if pi.n_candidates and pi.candidate_weight.requires_grad:
                    params.append(pi.candidate_weight)

        def endpoint(ref):
            tag, name = ref
            if tag == OCCURRENCE:
                index = ltm.index_of_row(name)
                if index is not None:
                    return ltm.slots[index]
            elif tag == SYMBOL:
                seat = cs.symbol_seat(name)
                if seat is not None:
                    return cs.similarity_codebook.lookup_rows(seat)

        def presentations():
            for index in range(0 if start_row is None else start_row, len(ltm)):
                if ltm.order_of_row(index) == 0:
                    point = ltm.slots[index]
                    yield 's0', point, point, (1., 0.)
            parts = ltm.parts
            handles = (None if start_row is None else parts.occurrence_edges(
                ltm.row_name(i) for i in range(start_row, len(ltm))))
            parts.refresh_effective(handles=handles)
            for handle in (parts.indices().tolist() if handles is None else handles):
                source, target = map(endpoint, parts.references(handle))
                pair = float(parts.effective_plus[handle]), float(parts.effective_minus[handle])
                if source is not None and target is not None and max(pair) > 0:
                    yield 's1', source, target, pair

        from itertools import islice
        stream = presentations()
        while batch := list(islice(stream, batch_size)):
            kinds, sources, targets, lanes = zip(*batch)
            x = torch.stack(sources).to(params[0])
            keys = torch.stack(targets).to(x)[:, None]
            # The context for one held idea has identical mean and last.
            # The queried key is withheld, so its value cannot answer itself.
            context = torch.cat((x, x), -1)
            target = x.new_tensor(lanes)[:, None]
            if local:
                from LocalLearning import LocalTrainingStep
                step = LocalTrainingStep(.01)
                reader.score_concepts(keys, torch.zeros_like(target), context=context,
                                      credit=(target, step.expectation))
                if layers:
                    Consolidation._presentation_loss(cs, x, keys[:, 0], target[:, 0], layers, step)
                step.publish_offline(getattr(reader.predictor, '_local_session', None))
            else:
                with torch.enable_grad():
                    loss = reader.loss_concepts(keys, torch.zeros_like(target), target, context=context).mean()
                    if layers:
                        loss = loss + Consolidation._presentation_loss(cs, x, keys[:, 0], target[:, 0], layers)
                    gradients = torch.autograd.grad(loss, params)
                if not bool(torch.isfinite(loss)) or not all(bool(g.isfinite().all()) for g in gradients):
                    raise FloatingPointError('non-finite offline idea replay')
                # A local SGD step keeps the live optimizer and its gradients intact.
                for parameter, gradient in zip(params, gradients, strict=True):
                    parameter.add_(gradient, alpha=-.01)
            import CandidateBudget
            for sigma, pi in layers:
                if pi.n_candidates and getattr(pi, 'candidate_weight', None) is not None:
                    pi.candidate_weight.clamp_min_(0)
                if sigma is not layers[0][0]:
                    sigma.candidate_weight.clamp_min_(0)
                    if getattr(sigma, 'candidate_against', None) is not None:
                        sigma.candidate_against.clamp_min_(0)
            if normalize_candidates:
                CandidateBudget.project(cs)
            for kind in kinds:
                counts[kind] += 1
        return counts

    def run_on_space(
        self,
        cs,
        *,
        optimizer=None,
        evidence_fn: Optional[Callable[[int], bool]] = None,
        max_repeats: Optional[int] = None,
        truth_layer=None,
        ltm_store=None,
        basis=None,
        clarify: bool = True,
        start_row: Optional[int] = None,
    ) -> dict[str, int]:
        """Replay durable sentence relations during Sleep, or explicit maintenance requests without LTM."""
        self.last_clarifications = []
        prev_clarify = getattr(self, "_clarify", True)
        self._clarify = bool(clarify)
        prev_ctx = (self._truth_layer, self._ltm_store, self._basis)
        if truth_layer is not None or ltm_store is not None or basis is not None:
            self.set_verification_context(
                self._truth_layer if truth_layer is None else truth_layer,
                self._ltm_store if ltm_store is None else ltm_store,
                self._basis if basis is None else basis,
            )
        try:
            return self._run_on_space_body(cs, optimizer=optimizer, evidence_fn=evidence_fn, max_repeats=max_repeats, start_row=start_row)
        finally:
            self._clarify = prev_clarify
            if truth_layer is not None or ltm_store is not None or basis is not None:
                self.set_verification_context(*prev_ctx)

    def _run_on_space_body(
        self,
        cs,
        *,
        optimizer=None,
        evidence_fn: Optional[Callable[[int], bool]] = None,
        max_repeats: Optional[int] = None,
        start_row: Optional[int] = None,
    ) -> dict[str, int]:
        pending = () if self._ltm_store is not None else cs.clear_pending_relations()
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
                    if sigma.zeroed_mask(self._MIN_WEIGHT).any():
                        return True
            if pi_layer is not None and hasattr(pi_layer, "forget_zeroed") and pi_layer._n:
                w = pi_layer.w(occupied_only=True).detach().cpu().tolist()
                if any(r != inp and abs(w[e]) < self._MIN_WEIGHT for (r, inp), e in pi_layer._entry_of.items()):
                    return True
            if bpi is not None and hasattr(bpi, "forget_zeroed") and bpi.active_out:
                if bool((bpi.mask[:bpi.active_out] & (bpi.weights().detach()[:bpi.active_out] < self._MIN_WEIGHT)).any()):
                    return True
            return False

        if self._ltm_store is None and not pending and not _has_zeroed():
            return stats

        limit = self.repeats if max_repeats is None else max(1, int(max_repeats))
        from Spaces import ConceptRowCapacityError
        ltm1 = getattr(alloc, "parts", None)
        check_fn = self.verified if evidence_fn is None else evidence_fn

        if getattr(self._ltm_store, 'parts', None) is not None:
            self._replay_memory(cs, store, self._ltm_store, stats, optimizer, limit, evidence_fn, start_row)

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
                if bool(sigma.place_negated[place]):
                    sigma.twin(place, optimizer)
                if not sigma.value.requires_grad:
                    with torch.no_grad():
                        current = float(sigma.w()[place])
                        if current < trust and limit:
                            sigma.set_w(place, min(trust, current + self._SIGMA_LR * limit), bounded=True)
                            stats["replayed"] += 1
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
                            sigma.value[place].sub_(self._SIGMA_LR * grad_val[place])
                            sigma.value[place].clamp_(min=floor)
                            if sigma.four_routes is not None:
                                sigma.four_routes[place, 0, 0] = sigma.value[place]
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
                if not table.pi.value.requires_grad:
                    with torch.no_grad():
                        import math
                        exponent = table.pi.w(occupied_only=True)[entry]
                        gap = (exponent - (1 - math.log2(max(trust, 1.e-12)))).clamp_min(0.)
                        table.pi.value[entry].sub_(gap.clamp_max(limit * self._PI_LR)).clamp_(min=1.)
                        stats["replayed"] += int(gap > 0 and limit > 0)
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
                            table.pi.value[entry].sub_(self._PI_LR * grad_val[entry])
                            table.pi.value[entry].clamp_(min=1.0)
            else:
                raise ValueError(f"unknown PendingRelation kind {rel.kind!r}")

        if start_row is not None:
            return stats

        for sigma in getattr(store, "orders", ()):
            if hasattr(sigma, "forget_zeroed"):
                removed = sigma.forget_zeroed(min_weight=self._MIN_WEIGHT)
                if removed:
                    stats["forgotten"] += removed
        if pi_layer is not None and hasattr(pi_layer, "forget_zeroed"):
            removed = pi_layer.forget_zeroed(min_weight=self._MIN_WEIGHT)
            if removed:
                stats["forgotten"] += removed
        if bpi is not None and hasattr(bpi, "forget_zeroed"):
            removed = bpi.forget_zeroed(min_weight=self._MIN_WEIGHT)
            if removed:
                stats["forgotten"] += removed
                bpi.consolidate()

        return stats
