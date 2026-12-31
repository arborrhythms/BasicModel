"""A student educated by ``Teacher`` to the age a capability test asks of it.

A capability regression (reading words, echoing them, resolving a reference)
is a statement about a student that has already been taught what the task
presupposes. ``student(age)`` asks ``Teacher.educate_to_age`` for a fresh
student of that age on the measured chart (``data/lessons/age-chart.json``,
awarded only by ``Assessment.assess_age`` and certified on a reload from
disk), and hands the test a new model restored from the certified
checkpoint. When the course cannot bring a student that far the test fails
before its own check runs, and the failure names the age reached, the first
row of the chart that was not met and its score.

The course is paid once per cache key: the sources under ``bin/``, the
model, grammar and lesson files under ``data/``, and the numerical runtime.
A course that stalls is kept as well, so every test that asks for the same
age reports the same stall without teaching again. Nothing is seeded: a new
key draws a new student.
"""
from dataclasses import dataclass
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
CONFIG = _ROOT / 'data' / 'MM_early.xml'
#: Rounds of practice ``Teacher`` gives each unmet row before it stops.
EPOCHS = 2


@dataclass(frozen=True)
class Education:
    """What one course produced: its report and where it was written."""
    target: float
    directory: Path
    report: dict

    @property
    def age(self):
        certified = self.report.get('certified')
        return 0. if certified is None else float(certified['age'])

    @property
    def passed(self):
        return self.report.get('status') == 'passed' and self.age >= self.target

    @property
    def checkpoint(self):
        names = self.report.get('checkpoints') or ()
        return self.directory / names[-1] if names else None

    @property
    def unmet(self):
        """The first row of the chart the student did not pass, from the
        last reading that reached one."""
        for reading in reversed(self.report.get('history') or ()):
            for row in reading['rows']:
                if row['status'] != 'passed':
                    return row
        return None

    def stall(self):
        """One line: how far the course came and what stopped it."""
        row = self.unmet
        if row is None:
            where = 'no chart row was read'
        else:
            score = (f"{row['passed']}/{row['total']}" if 'passed' in row
                     else row.get('reason', row['status']))
            where = f"first unmet row {row['measure']!r} at age {row['age']:.2f}, scored {score}"
        attempts = self.report.get('attempts') or {}
        error = self.report.get('error')
        return (f"Teacher could not educate a student to age {self.target:.2f}: "
                f"certified age {self.age:.2f}, course status {self.report.get('status')!r}, "
                f"{where}, practice rounds {attempts}"
                + (f", error {error!r}" if error else '')
                + f" (report {self.directory / 'report.json'})")


def _cache_key(config, epochs):
    """Sources, lesson material and numerical runtime; not the tests."""
    import torch
    from importlib.metadata import version
    digest = hashlib.sha256()
    prefixes = ('BASICMODEL_', 'BASIC_', 'WIKIORACLE_', 'MODEL_', 'TORCH_', 'OMP_', 'MKL_', 'VECLIB_')
    runtime = (sys.version, platform.system(), platform.release(), platform.machine(),
               torch.__version__, version('numpy'), str(Path(config).resolve().relative_to(_ROOT)), epochs,
               {k: v for k, v in os.environ.items() if k.startswith(prefixes)})
    digest.update(json.dumps(runtime, sort_keys=True).encode())
    paths = list(_ROOT.joinpath('bin').rglob('*.py'))
    for pattern in ('*.xml', '*.xsd', '*.grammar', '*.json', 'lessons/**/*', 'assessment/**/*'):
        paths.extend(p for p in _ROOT.joinpath('data').glob(pattern) if p.is_file())
    for path in sorted(set(paths)):
        digest.update(path.relative_to(_ROOT).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:32]


def _course(config, directory, target, epochs):
    """Run Teacher's own command in a process of its own, so the course
    leaves this process's configuration, device and grammar as they were."""
    env = dict(os.environ, PYTHONPATH=str(_ROOT / 'bin'), BASIC_AUTOLOAD='0')
    env.setdefault('BASICMODEL_DEVICE', 'cpu')
    env.setdefault('MODEL_COMPILE', 'none')
    command = [sys.executable, str(_ROOT / 'bin' / 'Teacher.py'), '--model', str(config),
               '--epochs', str(epochs), '--target', f'{target}', '--output', str(directory)]
    done = subprocess.run(command, cwd=_ROOT, env=env, capture_output=True, text=True)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'course.log').write_text(done.stdout + '\n--- stderr ---\n' + done.stderr)
    report = directory / 'report.json'
    if not report.is_file():
        # The course ended before its first reading.
        report.write_text(json.dumps(dict(target=target, status='error', history=[], checkpoints=[],
                                          error=done.stderr.strip().splitlines()[-1:] or done.returncode)))


def _prune_cache(base, keep=4, *, current=None):
    """Retain only the ``keep`` most recent cached education keys."""
    if not base.is_dir():
        return
    entries = []
    for child in base.iterdir():
        if not child.is_dir() or (current is not None and child.name == current):
            continue
        try:
            entries.append((child.stat().st_mtime, child))
        except OSError:
            continue
    entries.sort(key=lambda item: item[0], reverse=True)
    for _, child in entries[max(0, keep - 1):]:
        try:
            shutil.rmtree(child)
        except OSError:
            continue


@lru_cache(maxsize=None)
def _educated_for_key(key, config, target, epochs):
    from filelock import FileLock
    root = Path.home() / '.cache' / 'basicmodel' / 'educated' / key
    _prune_cache(root.parent, keep=4, current=key)
    root.mkdir(parents=True, exist_ok=True)
    directory = root / f'age-{target:.2f}'
    with FileLock(str(directory) + '.lock'):
        if not (directory / 'report.json').is_file():
            pending = root / f'age-{target:.2f}.pending'
            if pending.exists():
                shutil.rmtree(pending)
            _course(Path(config), pending, target, epochs)
            report = json.loads((pending / 'report.json').read_text())
            # The saved recipe sits beside the checkpoints under the final name.
            if 'config' in report:
                report['config'] = str(directory / Path(report['config']).name)
                (pending / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
            pending.rename(directory)
    return Education(target, directory, json.loads((directory / 'report.json').read_text()))


def educated(age, *, config=CONFIG, epochs=EPOCHS):
    """The course to ``age``, shared across pytest processes."""
    from AgeChart import chart
    age = float(age)
    if age not in {years for years, _, _ in chart()}:
        raise ValueError(f'{age} is not an age of the measured chart')
    return _educated_for_key(_cache_key(config, epochs), str(config), age, epochs)


def age_of(measure):
    """The chart age of the row named ``measure``."""
    from AgeChart import chart
    ages = {name: years for years, name, _ in chart()}
    if measure not in ages:
        raise ValueError(f'unknown age-chart row {measure!r}')
    return ages[measure]


def restore(education):
    """A new model restored from the course's certified checkpoint."""
    from unittest.mock import patch
    from Models import BaseModel
    from data import Data
    recipe = Path(education.report['config'])
    with patch.dict(os.environ, BASIC_AUTOLOAD='0'):
        model, _ = BaseModel.from_config(str(recipe), data=Data())
    try:
        model._tensor_peer_while_eager = True
        width = education.report.get('batch_size', 1)
        if width > 1:
            model._lesson_batch_size = width
        if not model.load_weights(str(education.checkpoint), require_match=True):
            raise ValueError(f'the certified checkpoint {education.checkpoint} could not be restored')
        if float(model.age) < education.target:
            raise ValueError(f'restored age {float(model.age):.2f} is below {education.target:.2f}')
    except Exception:
        model.End()
        raise
    return model


def student(age, *, config=CONFIG, epochs=EPOCHS):
    """A student of ``age``, or the test's failure saying where the course
    stalled. The caller ends the model (``model.End()``)."""
    education = educated(age, config=config, epochs=epochs)
    if not education.passed:
        pytest.fail(education.stall(), pytrace=False)
    return restore(education)
