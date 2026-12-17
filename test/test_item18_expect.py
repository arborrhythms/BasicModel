"""Expectation restores an omitted word from the word that came (sigma-pi §21, certificate 57 (b))."""
from pathlib import Path
import pytest
import torch

pytestmark = pytest.mark.assessment_rung(1)


#: Operators named as a unit and not in the order they are learned
#: (``Assessment.operator_order``): every one but ``done`` and the unary
#: rules. A model that has learned no grammar, offered a unary, takes it
#: round after round until its turns are spent (Alec, 2026-12-05: "Babies
#: babble."); nothing but the budget and learning bounds that. A test of
#: reading on such a model names these.
READING = '* -done -ask -non -pending -lift -lower_unary -sign -measure'
#: ``READING`` less what an untaught row of the canonical model was also seen
#: to take round after round over one word: ``bind`` (one operand off the
#: stack, the other an identity the situation holds) and ``swap`` (alone, or
#: in turn with a marker). A grammar that declares the markers (unary rules)
#: leaves out ``marker`` too.
CANONICAL_READING = READING + ' -bind -swap'
#: ``READING`` for the ladder grammar (``data/ladder.grammar``), whose compose
#: unaries are ``non`` and ``null``, and whose ``bind`` takes one operand off
#: the stack (its other is an identity the situation holds), so it too can be
#: taken round after round over one word: every operator but ``done`` and those.
LADDER_READING = '* -done -non -null -bind'


def lesson(tmp_path, monkeypatch, rules=None, architecture_overrides=None):
    """The small canonical model of the lessons. Its 128 concept rows give
    order one the rows of its reserved concepts and the concepts that give
    a full list room, and order two the columns raised for mutual
    parthood. ``rules``: the operators that run (``rulesAvailable``), the
    default where not given; ``architecture_overrides``: settings of the
    configuration's ``architecture``."""
    from test_compiled_word_chunk import _tiny_canonical_model
    import util
    monkeypatch.setattr(util, 'TheCompileBackend', 'none')
    model = _tiny_canonical_model(tmp_path, monkeypatch, word_buckets='8', input_width=32,
        concept_rows=128, training_overrides={'reconstructionPlacement': 'eager'},
        language_overrides=None if rules is None else {'rulesAvailable': rules},
        architecture_overrides=architecture_overrides)
    model._tensor_peer_while_eager = True
    model.inputSpace.data.has_supervised_outputs = False
    return model


def read(model, text, *, training=False, optimizer=None):
    source = model.inputSpace.prepInput([text])
    return model.runBatch(train=training, optimizer=optimizer or model.getOptimizer(lr=.003), batchSize=1,
                         batch_override=(source, torch.empty(1, 0)))


def omit_second(monkeypatch, model, column=1):
    """Hide the unit at ``column``: the second unit of an untaught model's
    row; with the taught cut the space is a unit of its own (column 1) and
    the second word is column 2."""
    from Omission import Draw
    def draw(valid, *, training):
        hidden = torch.zeros_like(valid)
        hidden[:, column] = valid[:, column]
        return Draw(hidden.any(-1), hidden, torch.zeros(len(valid), dtype=torch.long))
    monkeypatch.setattr(model.omission, 'draw', draw)


def test_81_expectation_restores_the_omitted_native_word(tmp_path, monkeypatch):
    # The subject assumes words: the model reads with the taught cut (an
    # untaught model reads a row as one word).
    from taught_cut import install, taught_cut
    cut = taught_cut()
    model = install(lesson(tmp_path, monkeypatch), cut)
    ordinary = model.omission.draw
    try:
        from PrependedSymbols import word_view
        examples = ('alpha gamma', 'beta delta')
        hidden_rows = []
        # Observation creates no words (b6ee83f84e): the examples' forms are
        # declared, then each example is observed before its held-out word
        # is measured.
        from nomination_fixtures import nominated_sentences, readings_before_nomination
        nominated_sentences(model, list(examples))
        for text in examples:
            readings_before_nomination(model, lambda: read(model, text))
            read(model, text)
            # The second word is the third unit: the space between is a unit.
            hidden_rows.append(int(word_view(model.inputSpace, 'concept_rows')[0, 2]))
        assert all(row >= 0 for row in hidden_rows)
        owner = model._concept_owner()
        from reading_fixtures import read_in_source_order
        read_in_source_order(model, monkeypatch)
        from reading_fixtures import take_binary_rules
        take_binary_rules(model, monkeypatch, operation='compound')
        omit_second(monkeypatch, model, column=2)
        optimizer = model.getOptimizer(lr=.01)
        for presentation in range(200):
            # Each bigram is a separate document. A single continuous
            # stream teaches transitions across the examples and leaves
            # their previous thought episodes open.
            model._thought_document_ends = (True,)
            try:
                read(model, examples[presentation % 2], training=True, optimizer=optimizer)
            finally:
                model._thought_document_ends = ()
                model.End()
                model.dispatch_per_row_reset([True])
                model.dispatch_soft_reset()
                model.post_tick_compact()
        # A wholly hidden suffix has no live span for a narrow look.
        # Ask the same opening predictor that trained on the omission,
        # giving it only the missing extent and the visible observations.
        from LookForecast import LookForecast
        openings = []
        initialize = LookForecast.__init__
        def keep_opening(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            openings.append((self, self.observations))
        monkeypatch.setattr(LookForecast, '__init__', keep_opening)
        for text, hidden_row in zip(examples, hidden_rows):
            openings.clear()
            read(model, text)
            assert owner._observed_knowing[0, hidden_row].sum() == 0
            opening, observations = openings[0]
            extent = torch.tensor([[False, False, True]], device=opening.spans.device)
            prediction = opening.forecast(extent, looked=extent.any(-1), observations=observations)
            _, inputs = opening._outside(extent, compact=False, observations=observations)
            came = inputs[0].amax(-1) > 0
            assert bool(came.any()) and not bool(came[hidden_row])
            knowing = prediction[0]
            values = knowing[:owner._order_caps()[0], 0]
            # Absent: neither the hidden word nor what the earlier looks read.
            absent = torch.ones_like(values, dtype=torch.bool)
            absent[:len(came)] &= ~came
            absent[hidden_row] = False
            print(dict(presentations=200, text=text, hidden_row=hidden_row,
                       omitted=extent.tolist(), came=came.nonzero().flatten().tolist(),
                       expected=float(values[hidden_row]), other_absent=float(values[absent].max())))
            assert values[hidden_row] > values[absent].max()
            assert not owner._expected_knowing.requires_grad
    finally:
        model.omission.draw = ordinary
        from assessment_support import record
        record(model, dict(word='alpha', words=['alpha', 'gamma', 'beta', 'delta']))
        model.End(); model.symbolSpace.soft_reset()
