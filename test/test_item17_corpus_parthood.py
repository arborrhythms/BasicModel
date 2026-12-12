"""Exercise the reference ledger on the concepts of the live corpus lesson."""
import pytest
from types import SimpleNamespace


@pytest.mark.usefixtures('taught_models')
def test_corpus_candidate_matches_follow_the_two_coverages(monkeypatch):
    import FamiliarTier
    from ReferenceLedger import ReferenceLedger
    import weakref
    import torch
    from attention_thinking_certificate import lesson
    from reading_fixtures import use_eager_reading

    use_eager_reading(monkeypatch)
    candidate, shared_part = ReferenceLedger.match_candidate, FamiliarTier.shared_part
    comparisons, refused, exact = 0, 0, 0
    scores = []

    def observe_part(*args, **kwargs):
        score = shared_part(*args, **kwargs)
        scores.append(score)
        return score

    def observe_candidate(pool, *args, **kwargs):
        nonlocal comparisons, refused, exact
        scores.clear()
        selected = candidate(pool, *args, **kwargs)
        if scores:
            comparisons += len(scores)
            best = max(scores)
            if best < pool.match_part or scores.count(best) > 1:
                assert selected is None
                refused += 1
            else:
                assert selected is not None
                # Unequal member proportions reached .9999976 on the
                # corpus. A fallback must cover both operands in full.
                assert best == 1.
        elif selected is not None:
            exact += 1
        return selected

    monkeypatch.setattr(FamiliarTier, 'shared_part', observe_part)
    monkeypatch.setattr(ReferenceLedger, 'match_candidate', observe_candidate)
    presentations = []

    @torch.no_grad()
    def after_batch(model, *, label, **kwargs):
        presentations.append(label['texts'])
        # The device loop no longer calls the reference ledger. Replay
        # candidate lookups on the current corpus vocabulary in isolation,
        # without adding any references to the training model.
        owner = model._concept_owner()
        rows = sorted(row for row in owner._witnessed_rows() if owner._row_order(row) == 0)
        pool = ReferenceLedger(n_vectors=owner.nVectors, match_part=owner.concept_match_part)
        pool._owner = weakref.ref(owner)
        for left, right in zip(rows, rows[1:]):
            support = {left: 1., right: 1.}
            value = FamiliarTier.centroid(owner, support)
            found = pool.match_candidate(1, value, value_order=0, support=support)
            if found is None:
                found = pool.open_candidate(order=1, when=len(presentations), value=value, support=support)
            assert pool.match_candidate(1, value, value_order=0, support=support) == found

    lesson(SimpleNamespace(batch=after_batch, records=presentations))
    assert len(presentations) == 16
    assert comparisons > 45 and refused and exact, (comparisons, refused, exact)
