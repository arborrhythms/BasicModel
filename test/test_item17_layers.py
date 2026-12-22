"""The old classes SigmaLayer and PiLayer are unchanged."""
import ast
import importlib.util
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.assessment_rung(1)

ROOT = Path(__file__).resolve().parents[1]
BEFORE = '1598a9bd46'
OLD_CLASSES = ('SigmaLayer', 'PiLayer')


def _class_sources(text):
    tree = ast.parse(text)
    return {node.name: ast.get_source_segment(text, node) for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name in OLD_CLASSES}


@pytest.fixture(scope='module')
def before(tmp_path_factory):
    text = subprocess.run(['git', 'show', f'{BEFORE}:bin/Layers.py'], cwd=ROOT,
                          check=True, capture_output=True, text=True).stdout
    path = tmp_path_factory.mktemp('before')/'Layers_before.py'
    path.write_text(text)
    spec = importlib.util.spec_from_file_location('Layers_before', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['Layers_before'] = module
    spec.loader.exec_module(module)
    yield text, module
    sys.modules.pop('Layers_before', None)


def _signed_range(*shape):
    x = torch.rand(*shape)*2 - 1
    x.view(-1)[:4] = torch.tensor([-1., 1., 0., -1.])
    return x


# Certificate 1: the old classes are unchanged.

def test_the_old_classes_have_the_same_source(before):
    text, _ = before
    old = _class_sources(text)
    new = _class_sources((ROOT/'bin/Layers.py').read_text())
    assert set(old) == set(OLD_CLASSES)
    # One line differs by design: no rate is written in the source since
    # `cf27ac04e3`, so the self-test of an old class reads its rate from
    # data/model.xml where it had 0.01.
    rate = 'lr=float(TheXMLConfig.training("learningRate"))'
    # The class docstrings also differ by design: since 2026-12-21 each old
    # class opens with a DEPRECATED(remove) note.  The certificate is about
    # the code, so the class docstring is left out of both sides.
    def code(source):
        tree = ast.parse(textwrap.dedent(source))
        body = tree.body[0].body
        if ast.get_docstring(tree.body[0], clean=False) is not None:
            del body[0]
        return ast.dump(tree)
    for name in OLD_CLASSES:
        assert code(new[name].replace(rate, 'lr=0.01')) == code(old[name]), name


@pytest.mark.parametrize('name, build, domain', [
    ('SigmaLayer', lambda m: m.SigmaLayer(6, 6), _signed_range),
    ('SigmaLayer', lambda m: m.SigmaLayer(6, 6, nonlinear=False), _signed_range),
    ('PiLayer', lambda m: m.PiLayer(6, 6, nonlinear=True), _signed_range),
])
@pytest.mark.parametrize("backend", ["solve", "inverse"])
def test_the_old_classes_give_the_same_values(before, name, build, domain, backend, monkeypatch):
    import Layers
    _, old_module = before
    # The historical inverse used triangular solves, now available in naive
    # mode only. Exercise both implementations below.
    with torch.random.fork_rng():
        old = build(old_module)
    new = build(Layers)
    if backend == "solve":
        # Use the original triangular solver without also switching the
        # public forward path to a materialized dense product.
        solve = Layers.InvertibleLinearLayer._solve_ldu
        def triangular(layer, *args):
            with monkeypatch.context() as patch:
                patch.setattr(layer, 'naive', True)
                return solve(layer, *args)
        monkeypatch.setattr(Layers.InvertibleLinearLayer, '_solve_ldu', triangular)
    old.load_state_dict(new.state_dict())
    with torch.no_grad():
        for p in new.parameters():
            p.add_(torch.randn_like(p)*.3)
        old.load_state_dict(new.state_dict())
    x = domain(32, 6)
    torch.testing.assert_close(new(x), old(x), rtol=0, atol=0)
    y = new(x).detach()
    try:
        back = new.reverse(y)
    except AttributeError:
        with pytest.raises(AttributeError):
            old.reverse(y)
        return
    torch.testing.assert_close(back, old.reverse(y), rtol=0, atol=0)
