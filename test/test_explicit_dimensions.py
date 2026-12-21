"""Failing tests that gate the removal of ``<nInputDim>-1</nInputDim>``.

These tests run the CLI end-to-end (``python bin/Models.py data/<config>.xml``)
because the existing unit tests bypass ``ModelFactory.run`` (no compile, no
global state) and therefore mask the regressions a user sees when they invoke
the CLI directly.

Each XML config below currently relies on ``nInputDim=-1`` to flatten
``[N, D] -> [1, N*D]`` and side-step the dim mismatch introduced by
``ConceptualSpace._build_combined_input`` (see ``bin/Spaces.py:7478``).
The flatten obscures the per-vector identity that ``decode_reverse_meta``
relies on, which is why reconstruction breaks for ``XOR_exact.xml`` and
``XOR_spaces.xml`` even though XOR prediction itself converges.

Other XML configs that currently use ``-1`` (kept here for inventory --
when we replace ``-1`` with explicit widths these must all keep passing
elsewhere)::

    data/BasicModel.xml      data/MM_400M.xml
    data/MM_xor_step3.xml    data/MM_xor_step4.xml
    data/XOR_exact.xml       data/XOR_spaces.xml
    data/XOR_recon.xml       data/XOR_pos.xml
    data/stream_smoke.xml

Existing tests touching those configs (must remain green when ``-1`` is
removed):

    test/test_basicmodel.py            (XOR_exact, XOR_pos)
    test/test_xor_spaces.py            (XOR_spaces)
    test/test_lexicon_ownership.py     (XOR_exact)
    test/test_streaming_ar_training.py (BasicModel, stream_smoke)
    test/test_stream_smoke.py          (stream_smoke)
    test/test_use_flags.py             (MM_xor_step4, MM_400M)
    test/test_testpoint.py             (BasicModel, XOR_exact, XOR_spaces,
                                        XOR_recon, XOR_pos)
"""

import os
import re
import subprocess
import sys
import unittest

import pytest
import torch

_RUN_SLOW = os.getenv("RUN_SLOW") == "1"

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VENV_PYTHON = os.path.join(_PROJECT, ".venv", "bin", "python")
_MODELS_PY = os.path.join(_PROJECT, "bin", "Models.py")
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)

def _run_cli(config_relpath, env_extra=None, timeout=180):
    """Invoke ``python bin/Models.py data/<config>.xml`` as a subprocess.

    Returns (returncode, stdout, stderr).
    """
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("BASIC_SEED", None)  # capability checks use a fresh initialization
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [_VENV_PYTHON, _MODELS_PY, config_relpath],
        cwd=_PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _parse_piecewise_overall(stdout):
    """Pull the final 'Piecewise overall: M/T (P%)' percentage from stdout.

    Returns the integer percentage, or ``None`` if the line is absent.
    """
    m = re.search(r"Piecewise overall:\s+\d+/\d+\s+\((\d+)%\)", stdout)
    if not m:
        return None
    return int(m.group(1))


def _parse_correctly_predicted(stdout):
    """Pull 'Correctly predicted 0' / 'Correctly predicted 1' floats.

    Returns (acc0, acc1) -- either may be ``None`` if absent.
    """
    m0 = re.search(r"Correctly predicted 0:\s+([\d.]+)", stdout)
    m1 = re.search(r"Correctly predicted 1:\s+([\d.]+)", stdout)
    return (float(m0.group(1)) if m0 else None,
            float(m1.group(1)) if m1 else None)


def _parse_input_match_counts(stdout):
    """Count OK vs MISMATCH on the per-input reconstruction report lines.

    Each line (from ``BasicModel._reconstructionReport``) looks like::

        row[0] input='hello world' -> reconstructed='hello world' label=0.0000 predicted=-0.0056 OK

    Returns ``(ok_count, total_count)``. This is the right reconstruction
    metric for configs with ``nWhere=0`` -- the Piecewise metric
    structurally reports 0% in that regime because no per-token offsets
    are tracked.
    """
    lines = re.findall(
        r"^\s*row\[\d+\]\s+input=.*?\s+predicted=\S+\s+(OK|MISMATCH)\s*$",
        stdout, flags=re.MULTILINE)
    return sum(1 for s in lines if s == "OK"), len(lines)


def _parse_output_mse(stdout):
    """Mean-squared error of the XOR OUTPUT predictions vs labels, from the
    per-input report lines ``... label=<L> predicted=<P> (OK|MISMATCH)``.

    Returns ``(mse, n)`` -- ``(None, 0)`` when no rows are found. This is the
    metric the accuracy + reconstruction gates MISS: predictions can round to
    the right class (4/4 accuracy, reconstruction OK) yet sit near 0.5 (high
    MSE), as in the pre-lrScale readout-convergence regression (MSE ~0.22)."""
    pairs = re.findall(
        r"label=(-?\d+\.\d+)\s+predicted=(-?\d+\.\d+)", stdout)
    if not pairs:
        return None, 0
    se = [(float(p) - float(l)) ** 2 for l, p in pairs]
    return sum(se) / len(se), len(se)


class TestIdempotentCliRuns(unittest.TestCase):
    """``data/idempotent.xml`` is the minimal C-S round-trip config.

    It deliberately has ``numEpochs=0`` and an empty ``<dataset>inline</dataset>``
    so the test pass produces no ``outputDataPred``. The non-AR branch in
    ``runBatch`` (Models.py:3067) calls ``outputDataPred.squeeze()`` without a
    ``None`` guard, which crashes with ``AttributeError``.
    """

    @pytest.mark.slow
    def test_cli_does_not_crash(self):
        rc, stdout, stderr = _run_cli("data/idempotent.xml", timeout=60)
        self.assertEqual(
            rc, 0,
            f"CLI crashed (rc={rc})\nstdout tail:\n{stdout[-2000:]}\n"
            f"stderr tail:\n{stderr[-2000:]}",
        )




class TestXorExactCliReconstruction(unittest.TestCase):
    """``data/XOR_exact.xml`` should reconstruct its inputs end-to-end.

    The native field witnesses located order-0 conjunctions from primitive
    byte memberships. The supervised output learns an order-1 sigma and
    reads its positive pole. Reconstruction attributes owned forward field
    evidence to native rows and decodes by activity, without input events.
    """

    @pytest.mark.learning_certificate
    def test_at_least_50_pct_inputs_reconstruct(self):
        # Initialization may expose a learning defect; never select a passing basin.
        rc, stdout, stderr = _run_cli("data/XOR_exact.xml", timeout=480)
        self.assertEqual(rc, 0, f"CLI failed: stderr={stderr[-1000:]}")
        ok, total = _parse_input_match_counts(stdout)
        print(f'XOR_exact reconstruction count: {ok}/{total}')
        print('\n'.join(line for line in stdout.splitlines() if 'Reconstructed:' in line))
        self.assertGreater(total, 0,
                           "Did not find any 'Input: ... -> Reconstructed: ...' lines")
        self.assertGreaterEqual(
            2 * ok, total,
            f"XOR_exact reconstruction: {ok}/{total} inputs match "
            f"(expected >=50%).",
        )

    @pytest.mark.learning_certificate
    def test_output_mse_is_crisp(self):
        # Accuracy alone misses predictions clustered near .5; keep MSE < .05.
        rc, stdout, stderr = _run_cli("data/XOR_exact.xml", timeout=480)
        self.assertEqual(rc, 0, f"CLI failed: stderr={stderr[-1000:]}")
        errors = re.findall(r"mse\[(\d+)\] output=(\S+) reconstruction=(\S+)", stdout)
        self.assertEqual([i for i, _, _ in errors], ['0', '1', '2', '3'])
        for i, output, reconstruction in errors:
            self.assertLess(float(output), 1e-6, f'row {i} output MSE')
            self.assertLessEqual(float(reconstruction), 1e-12, f'row {i} reconstruction MSE')
        mse, n = _parse_output_mse(stdout)
        self.assertIsNotNone(
            mse, "no 'label=.. predicted=..' report lines found")
        self.assertEqual(n, 4, f"expected 4 XOR rows, got {n}")
        self.assertLess(
            mse, 0.05,
            f"XOR_exact output MSE={mse:.4f} over {n} rows (expected <0.05; "
            f"reported predictions did not separate the two classes).")


def _run_xor_grammar_in_process():
    """Run the grammar capability gate without selecting an initialization."""
    from collections import defaultdict
    from unittest.mock import patch
    from Models import BasicModel, ModelFactory
    from SentenceAttends import Attends
    arrivals = defaultdict(list)
    run = Attends.run
    commit = BasicModel._commit_sentence

    def capture_arrival(looks, **options):
        # The words that arrived, from the looks the one loop made.
        result = run(looks, **options)
        if not looks.model._sentence_training:
            forms = looks.model._attention_forms[0]
            for decision in looks.decisions:
                for row in decision['pushed'].nonzero().flatten().tolist():
                    arrivals[row].append(forms[row][int(decision['word'][row])])
        return result

    def capture(model, state, sid, active, *args):
        if not model._sentence_training:
            # Observe the existing evaluation before its temporary trace is
            # discarded. This neither advances the clock nor keeps the trace.
            with torch.no_grad():
                texts, unavailable = model.reconstruct_grammar_sentence(state, sid, active)
            model._grammar_gate_arrivals = tuple(tuple(arrivals[row]) for row in range(len(active)))
            arrivals.clear()
            model._grammar_gate_reconstructions = texts
            model._grammar_gate_unavailable = unavailable.detach().cpu().tolist()
        return commit(model, state, sid, active, *args)
    with patch.object(Attends, 'run', capture_arrival), patch.object(BasicModel, '_commit_sentence', capture):
        results = ModelFactory.run("data/XOR_grammar.xml")
    model = results[0][2]  # (name, rCorrect, model)
    # One reconstruction (seventeenth pass, item 8): the open field's
    # reverse is no second report.
    print(f'Grammar reconstruction audit: texts={model._grammar_gate_reconstructions!r}; '
          f'unavailable={model._grammar_gate_unavailable!r}')
    return model


@pytest.fixture(scope="module")
def trained_xor_grammar():
    """One unseeded training supplies both independent capability bars."""
    return _run_xor_grammar_in_process()


@pytest.fixture
def _bind_trained_xor_grammar(request, trained_xor_grammar):
    # unittest assertions stay intact; pytest supplies the shared module fixture.
    request.instance.trained_xor_grammar = trained_xor_grammar


class TestXorGrammarLearnsXor(unittest.TestCase):
    """The class bar reads the numeric field; the verbal inverse stays below."""
    @pytest.mark.learning_certificate
    def test_xor_class_accuracy(self):
        from numeric_xor import fit
        model, answers, mse = fit()
        self.assertEqual(answers.numel(),4)
        self.assertTrue(bool(((answers>.5)==torch.tensor([False,True,True,False])).all()))
        self.assertLess(mse,.05)


@pytest.mark.usefixtures("_bind_trained_xor_grammar")
@pytest.mark.shared_training("xor_grammar")
@pytest.mark.large_memory
@pytest.mark.slow
class TestXorGrammarReconstruction(unittest.TestCase):
    """Every XOR sentence reaches grammar and returns through its inverse in source order."""

    def test_piecewise_overall_at_least_50_pct(self):
        # Keep the historical selector used by the landing sweep.
        model = self.trained_xor_grammar
        test_input, _ = model.inputSpace.getTestData()
        expected = [tuple(model._bytes_to_text(row).replace("\x00", " ").split()) for row in test_input]
        returned = [tuple(text.replace("\x00", " ").split()) if text is not None else None
                    for text in model._grammar_gate_reconstructions]
        _assert_xor_word_order(expected, model._grammar_gate_arrivals, returned, model._grammar_gate_unavailable)


def _assert_xor_word_order(expected, arrivals, returned, unavailable):
    assert len(expected) == len(set(expected)) == 4, 'expected four distinct XOR inputs'
    assert all(len(words) == 2 for words in expected)
    failures = []
    for boundary, actual in (('grammar input', arrivals), ('grammar inverse', returned)):
        assert len(actual) == len(expected), f'{boundary}: expected four rows, received {len(actual)}'
        mismatches = [f'{source!r} -> {observed!r}'
                      for source, observed in zip(expected, actual, strict=True) if observed != source]
        result = f'{boundary}: {len(expected) - len(mismatches)}/4 in order'
        print(result)
        if mismatches:
            failures.append(result + '\n  ' + '\n  '.join(mismatches))
    assert len(unavailable) == len(expected)
    missing = [row for row, absent in zip(expected, unavailable, strict=True) if absent]
    if missing:
        failures.append(f'Unavailable grammar inverse for {missing}')
    if failures:
        pytest.fail('\n'.join(failures))


if __name__ == "__main__":
    unittest.main(verbosity=2)
