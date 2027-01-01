"""Offline sleep consolidation, luminosity truth check, explicit rehearsal, and forgetting."""

from __future__ import annotations

from typing import Optional

import torch


def _rehearse_transitions(predictor, ltm, steps: int, batch_size: int, optimizer=None) -> int:
    """Replay explicit LTM1 transitions without mutating stored LTM trust."""
    from SymbolField import replay_transitions

    if predictor is None or ltm is None or steps <= 0:
        return 0
    parts = getattr(ltm, "parts", None)
    if parts is None or not hasattr(parts, "transition_rows") or not parts.transition_rows():
        return 0
    if not getattr(predictor, "expectation_enabled", True) or not len(getattr(predictor, "_bank_keys", ())):
        return 0

    if (getattr(getattr(predictor, 'word_predictor', None), '_local_session', None) is not None
            or getattr(getattr(optimizer, 'model', None), 'no_backprop', False)):
        from LocalLearning import LocalTrainingStep
        with torch.no_grad():
            for i in range(int(steps)):
                step = LocalTrainingStep(.01)
                if replay_transitions(predictor, ltm, int(batch_size), step=step) is None:
                    return i
                step.publish_offline(getattr(getattr(predictor, 'word_predictor', None),
                                             '_local_session', optimizer))
        return int(steps)

    own_opt = optimizer is None
    if own_opt:
        params = [p for p in predictor.parameters() if p.requires_grad]
        if not params:
            return 0
        optimizer = torch.optim.Adam(params, lr=0.01)

    replayed = 0
    for _ in range(int(steps)):
        with torch.enable_grad():
            loss = replay_transitions(predictor, ltm, int(batch_size))
            if loss is None:
                break
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            replayed += 1
    return replayed


def _rehearse_temporal_verbs(model, cs, steps: int, optimizer=None) -> int:
    """Replay explicitly recorded ``(before, after, verb)`` temporal pairs if present."""
    from VerbLearning import observe_temporal_verb

    if steps <= 0:
        return 0
    ls = getattr(getattr(model, 'attention', None), 'control', None)
    verb_model = getattr(model, "temporal_verb_model", None) or (
        None if ls is None else getattr(ls, "_temporal_verb_model", None)
    )
    records = getattr(model, "_recorded_temporal_verbs", None) or getattr(
        cs, "_recorded_temporal_verbs", ()
    )
    if verb_model is None or not records:
        return 0

    replayed = 0
    for _ in range(int(steps)):
        for rec in records:
            before, after = rec[0], rec[1]
            verb = rec[2] if len(rec) > 2 else None
            mask = rec[3] if len(rec) > 3 else None
            if getattr(model, 'no_backprop', False):
                from LocalLearning import LocalTrainingStep, affine_target
                with torch.no_grad():
                    step = LocalTrainingStep(.01)
                    x = verb_model._apply_q(before, verb_model.v_in, transpose=True, mask=mask)
                    target = verb_model._apply_q(after, verb_model.v_out, transpose=True, mask=mask)
                    residual = target - x * verb_model.diagonal(verb=verb, mask=mask)
                    direction = residual * x / (1.e-6 + x.square())
                    step.expectation(verb_model.gains, direction.reshape(-1, verb_model.dim).mean(0))
                    if verb is not None and verb_model.verb_readout is not None:
                        affine_target(verb_model.verb_readout, verb, direction, step.expectation)
                    step.publish_offline()
            else:
                with torch.enable_grad():
                    observe_temporal_verb(verb_model, before, after, verb=verb, mask=mask, optimizer=optimizer)
            replayed += 1
    return replayed


CONSOLIDATION_MIN_AGE = 1.0


def sleep(
    model,
    *,
    max_repeats: Optional[int] = None,
    naming_cues=(),
    transition_steps: int = 0,
    verb_steps: int = 0,
    batch_size: int = 256,
    optimizer=None,
    conflict_threshold: float = 0.5,
    basis=None,
    clarify: bool = True,
    consolidate: Optional[bool] = None,
) -> dict:
    """Run offline Sleep consolidation, luminosity truth verification, and rehearsal.

    Preserves ``LTM0.trust`` read-only across repeated invocations, updates
    ``model._last_truth_score``, ``model._last_clarifications``, and
    ``model._last_truth_assessment`` for ``serve.py``, and never mutates live perception.
    """
    if getattr(model, '_open_sentence_slot', None) is not None:
        raise RuntimeError("Sleep requires a closed sentence")
    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        cs = model._concept_owner() if hasattr(model, "_concept_owner") else getattr(model, "conceptualSpace", None)
        ss = getattr(model, "symbolSpace", None)
        ltm = None if ss is None else getattr(ss, "ltm_store", None)
        truth_layer = None if ss is None else getattr(ss, "truth_layer", None)
        if basis is None:
            basis = getattr(getattr(getattr(model, "wholeSpace", None), "subspace", None), "basis", None)

        if getattr(getattr(cs, 'mtm', None), 'entries', None) and hasattr(cs, 'basic_percepts'):
            from PerceptCollections import consolidate
            consolidate(cs)
        if naming_cues:
            from GroundedSequence import consolidate_naming
            consolidate_naming(model, cues=naming_cues)
        contradictions = []
        clarifications: list[str] = []
        consistency = 1.0
        luminosity = 0.0
        truth_assessment = None

        if truth_layer is not None:
            if ltm is not None and hasattr(truth_layer, "sync_from_ltm"):
                truth_layer.sync_from_ltm()
            if callable(getattr(cs, 'luminosity', None)):
                report = cs.luminosity(basis=basis)
                luminosity = report['luminosity']
                consistency = report['consistency']
                contradictions = report['contradictions']
            else:
                luminosity = float(truth_layer.luminosity())
                score, contradictions = truth_layer.consistency(basis=basis, return_report=True)
                consistency = float(score)
            if contradictions and clarify:
                for note in truth_layer.suggest_clarifications(basis=basis):
                    if note not in clarifications:
                        clarifications.append(note)
            if hasattr(truth_layer, "assess"):
                truth_assessment = truth_layer.assess(basis=basis)

        if consolidate is None:
            age = getattr(model, "age", None)
            if age is None:
                consolidate = True
            else:
                age_val = float(age.item() if torch.is_tensor(age) else age)
                consolidate = age_val >= CONSOLIDATION_MIN_AGE
        presented = 0
        cons_stats = {"replayed": 0, "rejected": 0, "admitted": 0, "forgotten": 0}
        if consolidate:
            from Consolidation import Consolidation
            presented = Consolidation.present_ltm(
                cs, ltm, batch_size, normalize_candidates=getattr(model, 'normalize_candidates', False))
            if cs is not None and hasattr(cs, "consolidation"):
                cons = cs.consolidation
                cons.conflict_threshold = float(conflict_threshold)
                cons.set_verification_context(truth_layer=truth_layer, ltm_store=ltm, basis=basis)
                cons_stats = cons.run_on_space(
                    cs,
                    optimizer=optimizer,
                    max_repeats=max_repeats, truth_layer=truth_layer, ltm_store=ltm, basis=basis,
                    clarify=clarify,
                )
                for note in getattr(cons, "last_clarifications", ()):
                    if note not in clarifications:
                        clarifications.append(note)

        predictor = None if ss is None else getattr(ss, "expectation", None)
        transitions_replayed = _rehearse_transitions(
            predictor, ltm, transition_steps, batch_size, optimizer=optimizer
        )
        verbs_replayed = _rehearse_temporal_verbs(model, cs, verb_steps, optimizer=optimizer)

        # Sleep is the one place LTM forgets.
        from Forgetting import sleep_pass
        forgetting = sleep_pass(model)

        model._last_truth_score = consistency
        model._last_clarifications = list(clarifications)
        model._last_truth_assessment = truth_assessment

        return {
            "consolidation": cons_stats,
            "presented": presented,
            "luminosity": luminosity,
            "consistency": consistency,
            "contradictions": contradictions,
            "clarifications": clarifications,
            "truth_assessment": truth_assessment,
            "transitions_replayed": transitions_replayed,
            "verbs_replayed": verbs_replayed,
            "forgetting": forgetting,
        }
    finally:
        if was_training and hasattr(model, "train"):
            model.train()


@torch.no_grad()
def nap(model, *, row_start=None, optimizer=None, clarify=False):
    """Consolidate the newly published suffix, with no historical sleep pass.

    O(new rows + their relation closure); sentence and MTM capacities bound
    the online work independently of the number of previously stored ideas.
    An omitted start resumes after the last successful nap.
    """
    if getattr(model, '_open_sentence_slot', None) is not None:
        raise RuntimeError('nap requires a closed sentence')
    cs = model._concept_owner()
    ltm = model.symbolSpace.ltm_store
    start = getattr(model, '_nap_row_end', 0) if row_start is None else int(row_start)
    if not 0 <= start <= len(ltm):
        raise ValueError('nap row_start must be inside the current LTM')
    from PerceptCollections import consolidate
    if getattr(getattr(cs, 'mtm', None), 'entries', None) and hasattr(cs, 'basic_percepts'):
        previous = getattr(model, '_nap_mtm_versions', {})
        versions, fresh = {}, []
        for key, entry in cs.mtm.entries.items():
            version = repr(entry.refinement.get('joint_units'))
            versions[key] = version
            if previous.get(key) != version:
                fresh.append(entry)
        consolidate(cs, entries=fresh)
        model._nap_mtm_versions = versions
    from Consolidation import Consolidation
    presented = Consolidation.present_ltm(cs, ltm, max(1, len(ltm)-start), start_row=start,
        normalize_candidates=getattr(model, 'normalize_candidates', False))
    stats = cs.consolidation.run_on_space(cs, optimizer=optimizer, max_repeats=1,
        ltm_store=ltm, clarify=clarify, start_row=start)
    model._nap_row_end = len(ltm)
    return dict(presented=presented, consolidation=stats)


class WithinBrickNap:
    """Sentence-local S0/S1 replay through the ordinary conceptual ladder.

    This is the tensor learning part of consolidation. The live STM supplies
    bounded points and ordered operand links, before rollover erases them.
    Admissions and durable evidence retain their normal checked publication;
    no LTM enumeration, dictionary walk or optimizer step occurs in the scan.
    Proposals join the brick's existing local-learning transaction.
    """

    MAX_PRESENTATIONS = 256

    def __init__(self, owner, session, receipt):
        self.receipt = receipt
        self.owner, self.session = owner, session
        self.reader = owner.concept_expectation
        store = owner._concept_allocator.layer(0)
        self.layers = []
        for sigma, pi in zip((owner.order_zero, *store.orders), store.field_pi):
            if not self.layers and not pi.n_candidates:
                break
            if not hasattr(sigma, 'full_start') or (pi.n_candidates and not hasattr(pi, 'full_start')):
                break
            self.layers.append((sigma, pi))

    def close(self, tree, finished, trust, frontier=None):
        from Memory import ParseFrontier
        from Consolidation import Consolidation
        self.receipt.add_(torch.stack((finished.to(trust), finished * trust), -1))
        # Every held primitive is an S0 presentation. Every ordered child
        # of a held parent is an S1 presentation. No padded node is evidence.
        # Select a static top-K budget so OrderFieldPi never materializes
        # [B * (1 + C) * S, 2, n_concepts] for empty or inactive slots.
        held = ParseFrontier.held(tree)
        points = tree[ParseFrontier.BUFFER]
        orders = ParseFrontier.orders(tree)
        poles = tree[ParseFrontier.TRUTH]
        children = tree[ParseFrontier.CHILDREN]
        B, S, D = points.shape
        C = children.shape[-1]
        valid_parts = [held & (orders == 0)]
        for child in children.unbind(-1):
            valid_parts.append(held & (child >= 0) & ParseFrontier.gather(held, child.clamp_min(0)))
        valid = torch.stack(valid_parts, 1)
        weight_all = (valid * finished[:, None, None] * trust[:, None, None]).reshape(-1).to(tree[ParseFrontier.INTENSION])
        K = min(weight_all.numel(), self.MAX_PRESENTATIONS)
        weight, flat = weight_all.topk(K, sorted=False)
        slot = flat % S
        rem = flat // S
        kind = rem % (1 + C)
        lane = rem // (1 + C)
        dest_flat = lane * S + slot
        child_row = children.reshape(B * S, C).index_select(0, dest_flat)
        child_idx = child_row.gather(1, (kind - 1).clamp_min(0)[:, None])[:, 0].clamp_min(0)
        src_slot = torch.where(kind == 0, slot, child_idx)
        if frontier is None:
            points_flat = points.reshape(B * S, D)
            y = points_flat.index_select(0, dest_flat).detach()
            x = points_flat.index_select(0, lane * S + src_slot).detach()
        else:
            x, y = frontier.presentations(tree, lane, torch.stack((src_slot, slot), 1))
        pole_s1 = poles.reshape(B * S, 2).index_select(0, dest_flat)
        pole_s0 = torch.stack((torch.ones_like(pole_s1[..., 0]), torch.zeros_like(pole_s1[..., 0])), -1)
        target = torch.where((kind == 0)[:, None], pole_s0, pole_s1).detach()
        self.reader.score_concepts(y[:, None], torch.zeros_like(target[:, None]),
            context=torch.cat((x, x), -1), credit=(target[:, None], self.session.expectation, weight))
        if self.layers:
            Consolidation._presentation_loss(self.owner, x, y, target, self.layers,
                                            self.session, credit_mask=weight)
