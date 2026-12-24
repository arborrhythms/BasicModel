"""pytest configuration -- add bin/etc to sys.path for optional submodules."""
import os
import sys

# The suite's canonical device is CPU, declared HERE because conftest
# executes before any test module imports util (whose import freezes the
# process default device). 120 of the test files already declare this
# intent with their own ``os.environ.setdefault("BASICMODEL_DEVICE",
# "cpu")`` -- but a per-module setdefault only wins for SOLO runs (in a
# full run, whichever module imports util first decides for everyone).
# Historically the suite ran ~all-CPU anyway by ACCIDENT: an early
# module's un-restored ``init_device("cpu")`` leaked into every later
# module, and dozens of tests silently depended on that leak (the
# leak's victims were the full-suite-only test_heat_reverse_wiring
# failures: modules caught between import-time MPS globals and the
# leaked CPU default died on cross-device ops, which the heat path's
# never-break-generation ``except`` converted into a silent ON==OFF
# collapse). Declaring CPU centrally makes the de-facto contract real
# and order-independent. An explicit BASICMODEL_DEVICE in the
# environment still overrides (setdefault); device-detection unit tests
# (test_util_device) pop/restore the variable themselves.
os.environ.setdefault("_BASICMODEL_DEVICE_EXPLICIT", "1" if "BASICMODEL_DEVICE" in os.environ else "0")
os.environ.setdefault("BASICMODEL_DEVICE", "cpu")
# Inductor's C++ cache outside the purged macOS temp folder (see util.py).
os.environ.setdefault(
    "TORCHINDUCTOR_CACHE_DIR",
    os.path.join(os.path.expanduser("~"), ".cache", "torchinductor"))

_PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BIN = os.path.join(_PROJECT, "bin")
if _BIN not in sys.path:
    sys.path.insert(0, _BIN)
# The project root too: a handful of tests import via the package form
# (``from bin import Spaces``), which resolves only when basicmodel/ is
# on sys.path. ``python -m pytest`` gets that via the CWD entry, but the
# ``make test`` runner (``python test/test_report.py``) and any
# from-elsewhere invocation do not.
if _PROJECT not in sys.path:
    sys.path.insert(0, _PROJECT)

_ETC = os.path.join(_BIN, "etc")
if _ETC not in sys.path:
    sys.path.insert(0, _ETC)

import pytest


@pytest.fixture
def eager_reading(monkeypatch):
    """Run behavioral fixtures without capturing higher-order loop graphs.

    MODEL_COMPILE=eager still captures torch.while_loop. These cases exercise
    reading, gradients or ownership; compilation has separate explicit tests.
    The same condition/body functions execute, with ordinary autograd intact.
    """
    from reading_fixtures import use_eager_reading
    use_eager_reading(monkeypatch)


@pytest.fixture
def reduced_evidence(monkeypatch):
    """Each order reduces its for and against sums to one signed value
    (``collapseEveryOrder`` ``yes``, as Basic.xml sets it). The default
    carries both piles, so a case about the signed chart or a Sigma's value
    parameter names the policy it checks."""
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        'yes' if key == 'architecture.collapseEveryOrder' else get(key, *args, **kwargs)))


@pytest.fixture
def property_wholes(monkeypatch):
    """Learned property wholes (``architecture.propertySpace`` ``true``, as
    MM_text_fixture.xml sets it). The default takes structural wholes from
    PartSpace's enclosing chunks and builds no PropertySpace, so a case about
    the property codebook, its evidence, or the sentence expectation sized
    by its rows names the architecture it checks."""
    from util import TheXMLConfig
    get = TheXMLConfig.get
    monkeypatch.setattr(TheXMLConfig, 'get', lambda key, *args, **kwargs: (
        True if key == 'architecture.propertySpace' else get(key, *args, **kwargs)))


@pytest.fixture
def educated_student():
    """``educated_student(age)``: a student ``Teacher`` educated to that age
    of the measured chart, restored from its certified checkpoint. A course
    that cannot reach the age fails the test first, naming the row where it
    stalled and its score (``educated_student.py``)."""
    from educated_student import student
    models = []

    def at(age, **options):
        model = student(age, **options)
        models.append(model)
        return model
    yield at
    for model in models:
        model.End()


@pytest.fixture
def taught_models():
    """Every model built from a configuration meanwhile reads with the cut
    taught by the lesson of words first (``taught_cut``): for a case whose
    subject assumes words, where an untaught model reads a row as one unit."""
    from taught_cut import every_model_taught
    with every_model_taught():
        yield


@pytest.fixture(autouse=True, scope="module")
def _release_test_compilation_cache():
    """Release completed modules' graphs before constructing another model.

    The full suite builds many independent compiled models. Their graph
    caches and Python reference cycles can retain native tensor allocations
    long after a module's fixtures have finished. In the September 16 full
    run this accumulated until macOS terminated pytest for memory pressure.
    Keep every test and within-module cache intact; release only at the
    module boundary, after its explicit model fixtures have torn down.
    """
    yield
    import gc
    import torch
    torch._dynamo.reset()
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture(autouse=True)
def _release_unreachable_test_models():
    """Release cyclic models between independent cases in the single-process sweep.

    Diagnostic continuation measured 2.1--2.7 GiB of unreachable tensors
    released by collection alone. Live module fixtures and compilation caches
    remain owned; module teardown still resets the compilation cache. Collect
    after function fixtures have released their models. Collecting again at
    the next setup scanned the same live module graphs twice per case (the
    perf-1 baseline spent more time in these scans than in test bodies).
    """
    import gc
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def _reset_global_singletons():
    """Reset cross-test global singletons before every test.

    ``Language.TheGrammar`` and ``util.TheXMLConfig`` are module-level
    singletons. A prior test that configured a different model leaves
    ``TheGrammar._configured=True`` (so a later test's ``from_config``
    skips grammar reconfiguration and builds with the wrong level
    shapes -> ``n_vectors=0`` / stale-dim dynamic embedding) and stale
    ``validate_config`` requirement closures. Many helpers already do
    ``Language.TheGrammar._configured = False`` ad hoc; doing it
    uniformly here makes the suite order-independent (tests that pass
    in isolation no longer fail by file-ordering).
    """
    import Language
    from util import TheXMLConfig
    Language.TheGrammar._configured = False
    TheXMLConfig._requirements.clear()
    yield


@pytest.fixture(autouse=True, scope="module")
def _restore_xml_config():
    """Keep a module's configuration changes out of subsequent modules."""
    from copy import deepcopy
    from util import TheXMLConfig
    saved = {name: deepcopy(getattr(TheXMLConfig, name))
             for name in ('_data', '_sources', '_requirements')}
    yield
    for name, value in saved.items():
        setattr(TheXMLConfig, name, value)


@pytest.fixture(autouse=True, scope="module")
def _restore_process_device():
    """Unwind cross-module leaks of the process-wide device.

    Several test modules flip the device at runtime
    (``util.init_device("cpu")`` in build helpers or ``setUpClass``)
    and never restore it. The flip leaks into every LATER module: a
    victim then mixes import-time globals built under the original
    default device with fresh tensors on the flipped one, and dies with
    "Expected all tensors to be on the same device" -- or worse,
    silently: ``LanguageLayer.unreduce``'s heat path catches the device
    mix in its broad never-break-generation ``except`` and degrades to
    the plain reverse, collapsing ON==OFF
    (test_heat_reverse_wiring's full-suite-only failures; minimal
    repro: test_active_payload_audit.py + test_compile_static_loop.py
    + test_heat_reverse_wiring.py).

    Module scope is deliberate: capture happens when a module's first
    test starts (AFTER collection-time imports settled the baseline)
    and restore when its last test ends -- so ``setUpClass``-era flips
    survive across the module's own tests but never reach the next
    module. The env var is restored alongside so ``auto_device()``
    re-resolution agrees.
    """
    prev_env = os.environ.get("BASICMODEL_DEVICE")
    from util import TheDevice, init_device
    prev_dev = str(TheDevice.get())
    yield
    if prev_env is None:
        os.environ.pop("BASICMODEL_DEVICE", None)
    else:
        os.environ["BASICMODEL_DEVICE"] = prev_env
    init_device(prev_dev)


# Skip expensive checks before fixture/model construction, using the existing switch.
pytest_plugins = ["slow_tests", "phase_artifacts", "fineweb_artifacts", "assessment_support"]


@pytest.fixture(autouse=True)
def _external_corpus_is_offline(monkeypatch):
    """A test may read prepared shards; only prepare_data may fetch them."""
    from pathlib import Path
    import data
    from prepare_data import require_local

    def local_shard(index, data_dir):
        try:
            return str(require_local(Path(data_dir) / data._shard_filename(index)))
        except FileNotFoundError as error:
            pytest.skip(str(error))

    monkeypatch.setattr(data, 'download_shard', local_shard)


@pytest.fixture
def on_the_host():
    """One test on the CPU whatever the run's device, for a subject that is
    the host's (float64 numerics: Metal has no float64). The run's device
    comes back after the test. A parametrized float64 case asks for it with
    ``request.getfixturevalue('on_the_host')``."""
    from util import TheDevice, init_device
    before = str(TheDevice.get())
    init_device('cpu')
    yield
    init_device(before)


@pytest.fixture
def existence_grammar(tmp_path):
    """Exercise the optional unary face without enabling it in training."""
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / 'data' / 'complete.grammar'
    rule = '<rule>O1 = exist(I1)</rule>'
    grammar = tmp_path / 'with-existence.grammar'
    grammar.write_text(source.read_text().replace(f'<!-- {rule} -->', rule))
    return grammar
