"""Teacher-owned reconstruction lessons, source queries, and loss bookkeeping.

The Teacher is deliberately outside ``nn.Module``. It owns request-scoped
training state, clean targets, and the objective corpus address of each
presentation. Objective source coordinates are *not* the model's subjective
``.where`` / ``.when`` event bands: Teacher never reads, writes, or replaces
those bands.

Version 1 is the complete-present-input lesson. Degradation can be added at
this boundary later: the Teacher will retain a clean target while presenting a
masked Perception to the student. The initial seam is numerically conservative
and delegates the established reconstruction math to ``ModelLoss``.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping

import torch

from Layers import ModelLoss, Error, TheError
from What import What
from AgeChart import Question, chart, early_lessons, echo_lesson
from Assessment import assess_age, begin_echo_lesson, measure_speed, present_context, present_contexts, _text_row
from TeachingMaterials import (ROOT, LESSON, batches, checked_rows, cohorts, completed_stages, graded_cohorts,
                               load_lesson, load_speech, measure, practice, qualifies, staged_input, words)
from training_corpus import sha256_file


NOTHING_CONTEXT_ID = 0
EVERYTHING_CONTEXT_ID = 1


def _jsonable(value):
    """Return a deterministic JSON-compatible view of manifest metadata."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return str(value)


def _stable_context_id(payload: Mapping[str, Any]) -> int:
    """Map context metadata to a stable positive signed-int64 identity."""
    encoded = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    identity = int.from_bytes(
        hashlib.sha256(encoded).digest()[:8], byteorder="big", signed=False
    )
    identity &= (1 << 63) - 1
    if identity <= EVERYTHING_CONTEXT_ID:
        identity += 2
    return identity


def _intrinsic_manifest(manifest: Mapping[str, Any] | None):
    """Select source identity, excluding loader/view parameters.

    ``max_docs`` and batching policy change a training view, not the corpus
    snapshot. Shard content hashes (or an inline content hash) are the version
    coordinate that must remain stable across such views.
    """
    manifest = dict(manifest or {})
    keys = (
        "dataset",
        "corpus",
        "source",
        "shards",
        "snapshot",
        "revision",
        "content_sha256",
    )
    return {
        key: manifest[key]
        for key in keys
        if key in manifest
    }


@dataclass(frozen=True)
class SymbolProbe:
    """Mapping from one word to its isolated student concept/symbol row."""

    word: str
    symbol_id: int | None
    row: int
    order: int
    activation: float
    runner_up: float
    l1_mass: float
    purity: float
    isolated: bool
    code: torch.Tensor | None = None
    source: str = "none"


@dataclass(frozen=True)
class ContextWhole:
    """An explicitly named discourse whole beneath ``EVERYTHING``.

    This is an addressing identity, not a physical container. A book can move
    while remaining the same context whole. Event-local containment is
    represented elsewhere by the world mereology.
    """

    identity: int
    name: str
    kind: str
    parent_identity: int = EVERYTHING_CONTEXT_ID
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_data(cls, data, *, name: str | None = None) -> "ContextWhole":
        manifest = dict(getattr(data, "source_manifest", None) or {})
        identity_manifest = _intrinsic_manifest(manifest)
        dataset = str(manifest.get("dataset", "unknown"))
        if name is None or not str(name).strip():
            shards = manifest.get("shards") or ()
            shard_label = ",".join(str(value) for value in shards)
            name = f"{dataset}:{shard_label}" if shard_label else dataset
        payload = {
            "name": str(name),
            "kind": "text" if dataset in ("text", "inline") else dataset,
            "manifest": identity_manifest,
            "parent_identity": EVERYTHING_CONTEXT_ID,
        }
        return cls(
            identity=_stable_context_id(payload),
            name=str(name),
            kind=str(payload["kind"]),
            metadata=_jsonable(manifest),
        )


@dataclass(frozen=True)
class ObjectiveWhere:
    """Lossless spatial address inside a named corpus snapshot.

    ``row`` is the direct table lookup. ``document`` / ``sentence`` / character
    span are retained as independently checkable provenance rather than asking
    the student to infer sentence identity from a scalar row number.
    """

    context_identity: int
    split: str
    row: int
    document: int
    sentence: int
    char_start: int
    char_end: int
    external_id: str | None = None


@dataclass(frozen=True)
class ObjectiveWhen:
    """Version coordinate at which an objective ``where`` is valid.

    A source publication date is optional metadata. The snapshot identity is
    mandatory because publication time alone neither identifies a document nor
    distinguishes corpus revisions.
    """

    snapshot_identity: int
    source_time: str | None = None


@dataclass
class ReconstructionLesson:
    """Request-scoped information shared by Teacher and student."""

    split: str
    batch_size: int
    training: bool
    context: ContextWhole
    reading_mode: bool = True
    clean_input: Any = None
    word_mask: torch.Tensor | None = None
    objective_where: tuple[tuple[ObjectiveWhere, ...], ...] = ()
    objective_when: tuple[tuple[ObjectiveWhen, ...], ...] = ()
    objective_where_code: torch.Tensor | None = None
    objective_when_code: torch.Tensor | None = None
    objective_mask: torch.Tensor | None = None
    clean_what: tuple[tuple[Any, ...], ...] = ()


class Teacher:
    """External school orchestration and legacy reconstruction lesson APIs."""

    @staticmethod
    def rebalance_collapsed_xml(train_xml, records, output_xml):
        """Double episodes whose final target class was under-predicted (< 1.0)."""
        from xml.etree import ElementTree as ET
        from copy import deepcopy
        totals, hits = {}, {}
        for row in records:
            exp = row['expected']
            totals[exp] = totals.get(exp, 0) + 1
            if row['correct']:
                hits[exp] = hits.get(exp, 0) + 1
        weak = {k for k, v in totals.items() if hits.get(k, 0) < v}
        tree = ET.parse(train_xml)
        root = tree.getroot()
        episodes = list(root)
        next_id = len(episodes)
        for ep in episodes:
            turns = ep.findall('turn')
            target = None
            for turn in reversed(turns):
                node = turn.find('target')
                if node is not None and node.text is not None:
                    place = int(node.get('place', '0') or 0)
                    target = '\0' * place + node.text
                    break
            if target in weak:
                dup = deepcopy(ep)
                dup.set('id', str(next_id))
                next_id += 1
                root.append(dup)
        out = Path(output_xml)
        out.parent.mkdir(parents=True, exist_ok=True)
        tree.write(out, encoding='utf-8', xml_declaration=True)
        return out

    @staticmethod
    def school(config, output=None, *, student_type='default', stages=None,
               epochs=6, batch_size=48, seed=None, count=32, corpus=None,
               resume=True, probe_later=False, patience=0, max_passes=12,
               storage='assisted', valuation='baseline', trace=False, dual_clock=False):
        """External XML/checkpoint orchestration; the student owns all execution."""
        from xml.etree import ElementTree as ET
        from Assessment import generate_corpus, qualify_suites, stage_operators, rehearse_xml
        from Models import BaseModel
        from data import Data
        import DebugTrace
        if not student_type or Path(student_type).name != student_type:
            raise ValueError('student_type must be one directory name')
        if epochs < 1 or batch_size < 1:
            raise ValueError('epochs and batch_size must be positive')
        if patience < 0 or (patience and max_passes < epochs):
            raise ValueError('patience must be nonnegative and max_passes must cover the minimum epochs')
        directory = (Path(output) if output is not None else ROOT/'output/school') / student_type
        directory.mkdir(parents=True, exist_ok=True)
        base_config_sha256 = hashlib.sha256(Path(config).read_bytes()).hexdigest()
        recipe = ET.parse(config)
        def setting(path, value):
            node = recipe.getroot()
            for part in path.split('/'):
                child = node.find(part)
                if child is None:
                    child = ET.SubElement(node, part)
                node = child
            node.text = str(value)
        # Soft opening admits even undeclared tree actions during training.
        # Use the same stage menu for learning and checkpoint qualification.
        threshold = '1.0' if storage == 'explicit' else '0.0'
        setting('architecture/dualClock', str(dual_clock).lower())
        if trace:
            setting('architecture/valuationTrace', directory.resolve()/'events.jsonl')
        # Keep a single recipe across stages so the optimizer and student persist.
        for key, value in {'trust': '1.0', 'napping': 'true', 'softOpenOperators': '0',
                           'surpriseRememberThreshold': threshold, 'storagePolicy': storage, 'valuationMode': valuation,
                           'debugRoundCsv': str(directory.resolve()/'training-rounds.csv'),
                           'training/retainBrickLtm': 'true', 'training/batchSize': batch_size,
                           'training/sentencesPerBrick': 4, 'training/autoload': 'false',
                           'training/autosave': 'false', 'data/dataset': 'xml'}.items():
            setting('architecture/' + key, value)
        config_path = directory/'config.xml'
        history, student, optimizer = [], None, None
        certified, certified_config, certified_age = None, None, 0.
        age_rows = chart()
        age_of = {name: age for age, name, _ in age_rows}
        def consecutive_age(rows):
            passed = {row['stage'] for row in rows if row['qualified']}
            achieved = 0.
            for age in sorted(set(age_of.values())):
                if any(name not in passed for level, name, _ in age_rows if level == age):
                    break
                achieved = age
            return achieved

        stages = tuple('cognize' if name == 'one word' else name
                       for name in (stages or (name for _, name, _ in age_rows)))
        corpora = generate_corpus(Path(corpus) if corpus is not None else directory.parent/'corpus',
                                  stages=stages, seed=seed, count=count, batch_size=batch_size)
        if resume and (directory/'report.json').is_file():
            try:
                prior = json.loads((directory/'report.json').read_text())
            except (OSError, ValueError):
                prior = {}
            if prior.get('base_config_sha256') in (None, base_config_sha256):
                for stage, row in zip(stages, prior.get('stages', ())):
                    if (row.get('stage') != stage or not row.get('qualified')
                            or any(not r.get('qualified') for r in row.get('retention', ()))):
                        break
                    try:
                        ckpt, cfg = Path(row['checkpoint']), Path(row['config'])
                        trn, tst = Path(row['train']), Path(row['test'])
                        if not all(p.is_file() for p in (ckpt, cfg, trn, tst)):
                            break
                    except (KeyError, OSError, TypeError):
                        break
                    prior_recipe = ET.parse(cfg)
                    if (prior_recipe.findtext('architecture/softOpenOperators') != '0' or
                            prior_recipe.findtext('architecture/surpriseRememberThreshold') != threshold or
                            prior_recipe.findtext('architecture/dualClock', 'false') != str(dual_clock).lower() or
                            prior_recipe.findtext('architecture/storagePolicy','assisted') != storage or
                            prior_recipe.findtext('architecture/valuationMode','baseline') != valuation or
                            set(prior_recipe.findtext('SymbolSpace/language/rulesAvailable', '').split())
                            != set(stage_operators(stage, storage))):
                        break
                    achieved = consecutive_age([*history, row])
                    if achieved <= certified_age:
                        break  # A diagnostic pass cannot seed a certified resume.
                    history.append(row)
                    certified, certified_config, certified_age = ckpt, cfg, achieved
        def _build_report():
            return dict(student_type=student_type, config=str(config_path),
                        base_config_sha256=base_config_sha256, stages=history,
                        achieved_age=certified_age, certified_checkpoint=None if certified is None else str(certified),
                        checkpoints=[row['checkpoint'] for row in history])
        if len(history) == len(stages):
            report = _build_report()
            (directory/'report.json').write_text(json.dumps(report, indent=2))
            return report
        try:
            fallback_done = False
            while True:
                remaining_stages = list(stages[len(history):])
                restart = False
                for stage in remaining_stages:
                    stage_name = str(stage).replace(' ', '-')
                    if Path(stage_name).name != stage_name:
                        raise ValueError('stage must be a directory name')
                    stage_dir = directory/'stages'/stage_name
                    import shutil
                    stage_dir.mkdir(parents=True, exist_ok=True)
                    datasets = {}
                    for split, source in corpora[stage].items():
                        datasets[split] = stage_dir/(split+'.xml')
                        shutil.copyfile(source, datasets[split])
                    operators = stage_operators(stage, storage)
                    if operators:
                        setting('SymbolSpace/language/rulesAvailable', ' '.join(operators))
                    training_xml = rehearse_xml(datasets['train'], [row['train'] for row in history],
                                                stage_dir/'rehearsal.xml', batch_size=batch_size)
                    setting('architecture/data/path', training_xml.resolve())
                    recipe.write(config_path, encoding='utf-8', xml_declaration=True)
                    stage_config = stage_dir/'config.xml'
                    recipe.write(stage_config, encoding='utf-8', xml_declaration=True)
                    if student is None:
                        data = Data()
                        data.loadXML(training_xml)
                        student, _ = BaseModel.from_config(str(config_path), data=data)
                        if certified is not None:
                            try:
                                loaded = student.load_weights(str(certified), require_match=True, resume_training=False)
                            except (RuntimeError, ValueError, KeyError):
                                loaded = False
                            if not loaded:
                                student.End()
                                student, optimizer = None, None
                                if fallback_done:
                                    raise RuntimeError(f'failed to load certified checkpoint {certified}')
                                history, certified, certified_config, certified_age = [], None, None, 0.
                                fallback_done = True
                                restart = True
                                break
                        optimizer = student.getOptimizer()
                    student.configure_stage(str(config_path))
                    checkpoint = stage_dir/'checkpoint.ckpt'
                    rehearse = getattr(student, 'rehearse_answers', None)
                    errors, best_pass, training_targets = [], 0, None
                    stop_reason = 'limit' if patience else 'fixed'
                    if patience:
                        # Keep training diagnostics separate from the blind exam CSV.
                        practice = stage_dir/'practice'/'train.xml'
                        practice.parent.mkdir(exist_ok=True)
                        shutil.copyfile(training_xml, practice)
                    for attempt in range(1, (max_passes if patience else epochs) + 1):
                        if patience:
                            DebugTrace.configure_round_csv(stage_dir/f'train-{attempt}.csv')
                        student.runEpoch(optimizer=optimizer, batchSize=batch_size, split='train')
                        if not patience and attempt < epochs:
                            continue
                        if rehearse is not None:
                            rehearse(training_xml, batch_size=batch_size)
                        if not patience:
                            student.save_weights(checkpoint)
                            best_pass = attempt
                            break
                        candidate = stage_dir/'candidate.ckpt'
                        student.save_weights(candidate)
                        score = qualify_suites(config_path, candidate, {stage: practice},
                                               batch_size=batch_size)[stage]
                        if not score['total']:
                            raise ValueError('practice needs at least one supervised answer')
                        training_targets = score['total']
                        error = training_targets - score['passed']
                        if not errors or error < min(errors):
                            candidate.replace(checkpoint)
                            best_pass = attempt
                        else:
                            candidate.unlink()
                        errors.append(error)
                        print(f'{stage} pass {attempt} training errors {error}/{score["total"]}', flush=True)
                        if attempt >= epochs and (min(errors) == 0 or attempt - best_pass >= patience):
                            stop_reason = 'perfect' if min(errors) == 0 else 'plateau'
                            break
                    if best_pass != attempt and stage != remaining_stages[-1]:
                        # Continue the next lesson from the same weights being examined.
                        if not student.load_weights(str(checkpoint), require_match=True, resume_training=True):
                            raise RuntimeError(f'failed to restore best practice checkpoint {checkpoint}')
                        optimizer = student.getOptimizer()
                    suites = {stage: datasets['test']}
                    for row in history:
                        review_dir = stage_dir/'retention'/row['stage'].replace(' ', '-')
                        review_dir.mkdir(parents=True, exist_ok=True)
                        review_test = review_dir/'test.xml'
                        shutil.copyfile(row['test'], review_test)
                        suites[row['stage']] = review_test
                    import gc
                    gc.collect()
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    qualifications = qualify_suites(config_path, checkpoint, suites, batch_size=batch_size)
                    qualification = qualifications[stage]
                    train_eps = ET.parse(training_xml).getroot().findall('conversation')
                    trials = attempt * len(train_eps)
                    sentences = attempt * sum(len(ep.findall('turn')) for ep in train_eps)
                    history.append(dict(stage=stage, age=age_of.get(stage), config=str(stage_config),
                                        train=str(datasets['train']), test=str(datasets['test']),
                                        trials=trials, sentences=sentences, selected_pass=best_pass,
                                        stop_reason=stop_reason, training_errors=errors, training_targets=training_targets,
                                        **qualification))
                    # Re-certify earlier held-out sets against the latest checkpoint;
                    # rehearsal is not evidence that an earlier skill was retained.
                    retained = [dict(stage=row['stage'], **qualifications[row['stage']]) for row in history[:-1]]
                    history[-1]['retention'] = retained
                    achieved = consecutive_age([*retained, history[-1]])
                    accepted = qualification['qualified'] and all(row['qualified'] for row in retained)
                    if accepted and achieved > certified_age:
                        certify = getattr(student, 'certify_school_age', None)
                        if certify is not None:
                            certify(checkpoint, achieved)
                        certified, certified_config, certified_age = checkpoint, stage_config, achieved
                    elif certified_config is not None:
                        # Failures and isolated passes stay visible in the report.
                        # Keep the published recipe paired with its certified weights.
                        ET.parse(certified_config).write(config_path, encoding='utf-8', xml_declaration=True)
                    report = _build_report()
                    (directory/'report.json').write_text(json.dumps(report, indent=2))
                    if not accepted and not probe_later:
                        break
                if not restart:
                    break
        finally:
            if student is not None:
                student.End()
            DebugTrace.close_round_csv()
        return report

    PERSONALITIES = {
        'animus': 'Animus.xml',
        'basho': 'Basho.xml',
        'basis': 'Basis.xml',
        'cloud': 'Cloud.xml',
        'erasmus': 'Erasmus.xml',
        'heraclitus': 'Heraclitus.xml',
        'paradox': 'Paradox.xml',
        'plato': 'Plato.xml',
        'shankar': 'Shankar.xml',
        'early': 'MM_early.xml',
        'default': 'MM_early.xml',
    }

    @classmethod
    def personality_config(cls, personality=None) -> Path:
        """Resolve a personality name to its XML config path."""
        key = 'default' if personality is None else str(personality).strip().lower()
        if key not in cls.PERSONALITIES:
            valid = ', '.join(sorted(cls.PERSONALITIES))
            raise ValueError(f'unknown personality {personality!r}; expected one of: {valid}')
        return ROOT / 'data' / cls.PERSONALITIES[key]

    @classmethod
    def student(
        cls,
        *,
        personality=None,
        age=None,
        checkpoint=None,
        output=None,
        epochs: int = 2,
        batch_size: int = 1,
        open_operators: bool = False,
        conditioning: bool = False,
    ):
        """Return a student model matching the requested personality and age.

        - ``conditioning=True`` writes a private single-order Animus recipe in
          ``output`` for both initial creation and checkpoint restoration.
        - If ``checkpoint`` is supplied, loads that checkpoint on the
          personality config and verifies ``model.age >= age`` when ``age`` is set.
        - Else if ``age > 0``, educates a fresh student of that personality via
          :meth:`educate_to_age` to ``target=age`` and loads the certified checkpoint.
        - Otherwise builds a fresh unaged student from the personality config.
        - When ``open_operators`` is True and ``age`` is set, opens all operators
          at or below ``age`` via ``Assessment.open_assessed_operators``.
        """
        from Models import BaseModel
        from data import Data

        config = cls.personality_config(personality)
        if conditioning:
            if config.name != 'Animus.xml' or age is not None or open_operators or output is None:
                raise ValueError('conditioning requires an unaged Animus and a recipe directory')
            from AnimusConditioning import recipe
            config = recipe(config, Path(output), batch_size)
        if checkpoint is not None:
            with patch.dict(os.environ, BASIC_AUTOLOAD='0'):
                model, _ = BaseModel.from_config(str(config), data=Data())
            if not model.load_weights(str(checkpoint), require_match=True):
                model.End()
                raise ValueError(f'unable to load checkpoint {checkpoint!r} for {config.name}')
            if age is not None and float(model.age.item()) < float(age):
                found = float(model.age.item())
                model.End()
                raise ValueError(f'checkpoint age {found:.2f} is below requested age {float(age):.2f}')
        elif age is not None and float(age) > 0:
            target_age = float(age)
            out_dir = Path(output) if output is not None else Path(tempfile.mkdtemp(prefix='teacher-student-')) / 'run'
            report = cls.educate_to_age(config, out_dir, target_age, epochs, batch_size=batch_size)
            if report['status'] != 'passed' or not report.get('checkpoints'):
                raise ValueError(f'student {config.name} did not reach age {target_age:.2f}: {report["status"]}')
            student_xml = out_dir / 'student.xml'
            load_cfg = student_xml if student_xml.is_file() else config
            ckpt = out_dir / report['checkpoints'][-1]
            with patch.dict(os.environ, BASIC_AUTOLOAD='0'):
                model, _ = BaseModel.from_config(str(load_cfg), data=Data())
            if not model.load_weights(str(ckpt), require_match=True):
                model.End()
                raise ValueError(f'unable to load certified checkpoint {ckpt!r}')
        else:
            with patch.dict(os.environ, BASIC_AUTOLOAD='0'):
                model, _ = BaseModel.from_config(str(config), data=Data())

        if open_operators and age is not None:
            language = getattr(getattr(model, 'attention', None), 'control', None)
            if language is not None:
                from Assessment import open_assessed_operators
                open_assessed_operators(language, float(age))
        return model

    @classmethod
    def condition(cls, output, **options):
        """Produce an animal mind: one Animus trained through the battery
        the assessment generates (``Assessment.conditioning_battery``),
        saved as ``student.ckpt`` in ``output`` with its report.

        The special case among the students: it is not educated to an age
        and no age gates it. ``options`` are the battery's (rounds, horizon,
        k, seed, gamma, tasks, modalities, isolated, batch, longest,
        criterion, reward): as many rounds as wanted, ``batch`` lanes at a time.
        """
        from AnimusConditioning import battery
        return battery(Path(output), **options)

    def __init__(
        self,
        data,
        *,
        enabled: bool = False,
        context_name: str | None = None,
        loss_kwargs: Mapping[str, Any] | None = None,
        errors: Error | None = None,
    ):
        if data is None:
            raise ValueError("Teacher requires a Data instance")
        self.data = data
        self.enabled = bool(enabled)
        self.loss = ModelLoss(**dict(loss_kwargs or {}))
        # Keep the established process-wide sink during the migration: spaces
        # and diagnostic callers already refer to TheError. Teacher is now its
        # lifecycle owner, so the object can become instance-local later
        # without changing lesson semantics.
        self.errors = errors if errors is not None else TheError
        self.errors.attach(self.loss)
        self.context = ContextWhole.from_data(data, name=context_name)
        self.snapshot_identity = _stable_context_id({
            "context": self.context.identity,
            "manifest": _intrinsic_manifest(
                getattr(data, "source_manifest", None)),
        })
        self.lesson: ReconstructionLesson | None = None
        self._staged_split: str | None = None
        self._staged_source_rows = None
        self.symbol_lexicon: dict[str, "SymbolProbe"] = {}
        self._install_context(self.context)

    @staticmethod
    def track_reading(model, train, reports, *, every, size, emit, certified_age=None):
        """One continuous corpus cursor, with frozen validation at brick boundaries."""
        from Assessment import assess_ordered_wff, reading_window, wff_validation
        if every < 1 or size < 1 or not model.parallel_wff or model.sentences_per_brick < 2:
            raise ValueError('reading tracking requires parallelWff, S >= 2 and positive intervals')
        cases = wff_validation()
        if not cases or set(cases).intersection(model.inputSpace.data.train_input):
            raise ValueError('reading validation must be nonempty and disjoint from training')
        start = 0

        def assess():
            nonlocal start
            end = len(reports)
            result = assess_ordered_wff(model, cases, size)
            emit(dict(after_bricks=end, certified_age=certified_age,
                      training_words=sum(row['words'] for row in reports),
                      training=reading_window(reports[start:end]), **result))
            start = end

        def boundary():
            if len(reports) - start >= every:
                assess()

        assess()
        with patch.object(model, '_reading_boundary', boundary, create=True):
            train()
        if len(reports) > start:
            assess()

    def teach_math(self, model, **options):
        """Train this student on generated mathematics and assess transfer."""
        if model.environment.teacher is not self:
            raise ValueError('use the teacher that owns the student')
        return self.teach_math_course(model, **options)

    @staticmethod
    @torch.no_grad()
    def teach_parthood(critic, *, epochs, rate=.1):
        """Offline order transfer. Update only the supplied three-action critic."""
        from types import SimpleNamespace
        from LocalLearning import LocalTrainingStep
        from ParthoodLesson import ACTIONS, branch, episode
        if critic.names[:-1] != ACTIONS or epochs < 1:
            raise ValueError('expected the parthood action menu and positive epochs')
        lesson = branch(False, critic.cost_pi.device)
        network = SimpleNamespace(critic=critic, write=None)
        for _ in range(epochs):
            tape, targets, _ = episode(lambda x: critic(x)[:, :-1], lesson, training=True)
            update = LocalTrainingStep(rate)
            update.cost_credit(network, tape, targets)
            update.publish_offline()
        from Assessment import assess_parthood
        return assess_parthood(critic)

    @staticmethod
    @torch.no_grad()
    def teach_stage(model, cases, optimizer, *, previous_input: bool = False, batch_size=None):
        """Train one lesson stage while cleanly scoping Data inputs/targets and contexts."""
        from What import What

        # Temporal lessons are questions about the preceding observation.
        # The model's explicit past request supplies answer supervision
        # without a parallel text-answer table.
        from AgeChart import sensory_question
        cases = tuple(sensory_question(case) for case in cases)
        data = model.inputSpace.data
        previous = data.train_input, data.text_answers, data.has_supervised_outputs, data.source_addresses
        try:
            model.train()
            if previous_input:
                if any(len(q.context) != 1 or q.context[0] != q.answer for q in cases):
                    raise ValueError('temporal practice requires one preceding answer presentation')
                data.train_input = [text for q in cases for text in (*q.context, q.text)]
                data.source_addresses = {'train': [dict(document=i // 2, sentence=i % 2)
                                                    for i in range(len(data.train_input))]}
            else:
                data.train_input = [case.text for case in cases]
                data.source_addresses = {'train': [dict(document=i, sentence=0)
                                                    for i in range(len(cases))]}
            data.text_answers = None if previous_input else {'train': [case.answer for case in cases]}
            from AgeChart import lesson_groups
            width = batch_size if batch_size is not None else getattr(model, '_lesson_batch_size', 1)
            for index, group in lesson_groups(cases, width, multimodal=batch_size is not None):
                size = len(group)
                try:
                    model.begin_presentation()
                    data.has_supervised_outputs = not previous_input and group[0].answer is not None
                    # Teacher assertions carry explicit trust. Restore runtime
                    # trust before the question and even if a prefix fails.
                    trust_owners = [(model, 'trust')]
                    trust_owners.extend((space, '_trust') for space in getattr(model, 'conceptualSpaces', ()))
                    trusts = [(owner, name, getattr(owner, name))
                              for owner, name in trust_owners if hasattr(owner, name)]
                    try:
                        for owner, name, value in trusts:
                            setattr(owner, name, 1.0)
                        present_contexts(model, group)
                    finally:
                        for owner, name, value in trusts:
                            setattr(owner, name, value)
                    if not previous_input and any(case.context for case in group):
                        model.sleep(max_repeats=1, transition_steps=1, optimizer=optimizer, clarify=False)
                        model.train()
                    source = model.inputSpace.prepInput([case.text for case in group])
                    questions = tuple(
                        What.past(2 * i + 1) if previous_input else
                        What.present(i) if case.answer is None else What.supervised(i, prompt=case.prompt)
                        for i, case in enumerate(group, index))
                    model._thought_document_ends = (True,) * size
                    batch, _ = model.runBatch(
                        train=True, optimizer=optimizer, batchSize=size, split='train',
                        questions=questions,
                        batch_override=(source, torch.empty(size, 0, device=source.device)),
                    )
                    if batch is None:
                        raise RuntimeError(f'no training result for presentation {index}')
                    del batch
                finally:
                    model._thought_document_ends = ()
                    model.End()
                    model.flush_word_buffers()
                    model.dispatch_per_row_reset([True] * size)
                    model.dispatch_soft_reset()
                    model.post_tick_compact()
        finally:
            data.train_input, data.text_answers, data.has_supervised_outputs, data.source_addresses = previous

    def teach_curriculum(
        self,
        model,
        stages,
        *,
        optimizer=None,
        rounds: int = 4,
        evaluate_fn=None,
        verify_reload: bool = False,
    ):
        """Advance stage-by-stage with prerequisite regression checks and optional reload certification."""
        if optimizer is None:
            optimizer = model.getOptimizer()
        stages = tuple(stages)
        history = []

        def practice(name, cases):
            if name in ('cognize', 'recognise a form', 'test_echo_a_word_with_its_own_look'):
                from Assessment import begin_echo_lesson
                begin_echo_lesson(model)
            self.teach_stage(model, cases, optimizer, previous_input=name == 'cognize')

        certified_stages = []
        for index, (stage_name, train_cases, val_cases) in enumerate(stages):
            stage_passed = False
            for attempt in range(max(1, int(rounds)) + 1):
                if callable(evaluate_fn):
                    all_ok = True
                    for prior_name, _, prior_val in stages[:index + 1]:
                        checks = evaluate_fn(model, prior_val)
                        ok = all(row.get('correct', row.get('status') == 'passed') for row in checks)
                        history.append(dict(stage=prior_name, round=attempt, checks=checks, ok=ok))
                        if not ok:
                            all_ok = False
                            practice(prior_name, stages[[s[0] for s in stages].index(prior_name)][1])
                            break
                    if all_ok:
                        stage_passed = True
                        break
                    if attempt == rounds:
                        break
                else:
                    practice(stage_name, train_cases)
                    stage_passed = True
                    history.append(dict(stage=stage_name, round=attempt, ok=True))
                    break
            if verify_reload and stage_passed:
                snapshot = copy.deepcopy(model.state_dict())
                model.load_state_dict(snapshot, strict=True)
            if stage_passed:
                certified_stages.append(stage_name)
        return dict(
            status='passed' if len(certified_stages) == len(stages) else 'learning',
            certified=tuple(certified_stages),
            history=history,
        )

    def __deepcopy__(self, memo):
        """Copy model-owned Teacher state without copying a live loss graph.

        ``Error`` may contain non-leaf tensors from the last batch, and a
        lesson may retain detached request tensors. Neither is model state.
        Rebuild the request-local pieces while preserving shared identities
        through ``memo`` so ``copied_model.loss is copied_model.environment.teacher.loss``.
        """
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        copied = object.__new__(type(self))
        memo[id(self)] = copied
        copied.data = copy.deepcopy(self.data, memo)
        copied.enabled = self.enabled
        copied.loss = copy.deepcopy(self.loss, memo)
        copied.errors = Error(copied.loss)
        copied.errors._disabled = set(self.errors._disabled)
        copied.context = self.context
        copied.snapshot_identity = self.snapshot_identity
        copied.lesson = None
        copied._staged_split = None
        copied._staged_source_rows = None
        copied.symbol_lexicon = {
            word: SymbolProbe(
                word=probe.word,
                symbol_id=probe.symbol_id,
                row=probe.row,
                order=probe.order,
                activation=probe.activation,
                runner_up=probe.runner_up,
                l1_mass=probe.l1_mass,
                purity=probe.purity,
                isolated=probe.isolated,
                code=None if probe.code is None else probe.code.detach().cpu().clone(),
                source=probe.source,
            )
            for word, probe in getattr(self, "symbol_lexicon", {}).items()
        }
        copied._install_context(copied.context)
        return copied

    def _install_context(self, context: ContextWhole) -> None:
        setter = getattr(self.data, "set_context_whole", None)
        if callable(setter):
            setter(context)
        else:
            setattr(self.data, "active_context", context)

    def set_context(
        self,
        name: str,
        *,
        kind: str = "interactive",
        metadata: Mapping[str, Any] | None = None,
    ) -> ContextWhole:
        """Select a new corpus/book/conversation whole for later lessons."""
        payload = {
            "name": str(name),
            "kind": str(kind),
            "metadata": dict(metadata or {}),
            "parent_identity": EVERYTHING_CONTEXT_ID,
        }
        self.context = ContextWhole(
            identity=_stable_context_id(payload),
            name=str(name),
            kind=str(kind),
            metadata=_jsonable(dict(metadata or {})),
        )
        self.snapshot_identity = _stable_context_id({
            "context": self.context.identity,
            "metadata": dict(metadata or {}),
        })
        self._install_context(self.context)
        return self.context

    def where(self, split: str, row: int) -> ObjectiveWhere:
        """Return the objective source address for one dataset row."""
        split = str(split)
        row = int(row)
        getter = getattr(self.data, "source_address", None)
        try:
            address = getter(split, row) if callable(getter) else None
        except (KeyError, IndexError):
            address = None
        if address is None:
            address = {
                "split": split,
                "row": row,
                "document": row,
                "sentence": 0,
                "char_start": 0,
                "char_end": 0,
            }
        return ObjectiveWhere(
            context_identity=int(self.context.identity),
            split=str(address.get("split", split)),
            row=int(address.get("row", row)),
            document=int(address.get("document", row)),
            sentence=int(address.get("sentence", 0)),
            char_start=int(address.get("char_start", 0)),
            char_end=int(address.get("char_end", 0)),
            external_id=(
                str(address["external_id"])
                if address.get("external_id") is not None else None
            ),
        )

    def when(self, where: ObjectiveWhere) -> ObjectiveWhen:
        """Return the immutable snapshot/source-time coordinate for ``where``."""
        getter = getattr(self.data, "source_address", None)
        try:
            address = (
                getter(where.split, where.row) if callable(getter) else {}
            )
        except (KeyError, IndexError):
            address = {}
        source_time = address.get("source_time")
        return ObjectiveWhen(
            snapshot_identity=int(self.snapshot_identity),
            source_time=(str(source_time) if source_time is not None else None),
        )

    def What(self, where: ObjectiveWhere, when: ObjectiveWhen):
        """Compatibility adapter for the canonical ``Data.what()`` lookup."""
        if int(where.context_identity) != int(self.context.identity):
            raise KeyError(
                "objective where belongs to a different context whole"
            )
        if int(when.snapshot_identity) != int(self.snapshot_identity):
            raise KeyError(
                "objective when belongs to a different corpus snapshot"
            )
        canonical_where = self.where(where.split, where.row)
        if canonical_where != where:
            raise KeyError(
                "objective where does not match the canonical source address"
            )
        canonical_when = self.when(where)
        if canonical_when != when:
            raise KeyError(
                "objective when does not match the canonical source version"
            )
        answer = self.data.what(What.present(
            int(where.row), split=str(where.split)))
        if not answer.available:
            raise KeyError(answer.reason)
        return answer.what

    def stage_batch_sources(self, split: str, source_rows) -> None:
        """Stage row indices emitted by the data cursor for the next lesson."""
        self._staged_split = str(split)
        self._staged_source_rows = source_rows

    def _resolve_staged_sources(self, split: str, batch_size: int):
        rows = self._staged_source_rows
        staged_split = self._staged_split
        self._staged_source_rows = None
        self._staged_split = None
        if rows is None or staged_split != str(split):
            return (), ()
        # Packed input is ``list[list[row]]``; ordinary input is ``list[row]``.
        nested = (
            rows if rows and isinstance(rows[0], (list, tuple))
            else [[row] for row in rows]
        )
        nested = list(nested)[:int(batch_size)]
        while len(nested) < int(batch_size):
            nested.append([])
        where_rows = []
        when_rows = []
        for source_row in nested:
            addressed = tuple(self.where(split, int(row)) for row in source_row)
            where_rows.append(addressed)
            when_rows.append(tuple(self.when(where) for where in addressed))
        return tuple(where_rows), tuple(when_rows)

    def begin_batch(
        self,
        *,
        split: str,
        batch_size: int,
        training: bool,
        clean_input=None,
    ) -> ReconstructionLesson:
        """Open one complete-input reconstruction lesson."""
        self.errors.reset()
        self.errors.attach(self.loss)
        self._install_context(self.context)
        objective_where, objective_when = self._resolve_staged_sources(
            split, batch_size
        )
        clean_what = tuple(
            tuple(
                self.What(where, when)
                for where, when in zip(where_row, when_row)
            )
            for where_row, when_row
            in zip(objective_where, objective_when)
        )
        self.lesson = ReconstructionLesson(
            split=str(split),
            batch_size=int(batch_size),
            training=bool(training),
            context=self.context,
            clean_input=(
                clean_input.detach()
                if torch.is_tensor(clean_input)
                else clean_input
            ),
            objective_where=objective_where,
            objective_when=objective_when,
            clean_what=clean_what,
        )
        return self.lesson

    def end_batch(self) -> None:
        """Close the batch: its backward has read the costs, which keep their
        values and drop their graphs."""
        self.errors.release()

    @staticmethod
    def _split_code(split: str) -> int:
        return {
            "train": 0,
            "validation": 1,
            "test": 2,
            "runtime": 3,
        }.get(str(split), 4)

    @staticmethod
    def _optional_identity(value: str | None) -> int:
        if value is None:
            return 0
        return _stable_context_id({"value": str(value)})

    def _encode_objective_query(self):
        """Build exact padded objective-address tensors for the student seam.

        These tensors are categorical identifiers and integer positions; their
        numeric magnitude is not semantic. A future student-side address
        encoder may embed them, but they never occupy the subjective event
        ``.where`` / ``.when`` bands.
        """
        lesson = self.lesson
        if lesson is None:
            return None, None, None
        batch = int(lesson.batch_size)
        slots = max(
            (len(row) for row in lesson.objective_where),
            default=0,
        )
        where_code = torch.zeros(
            batch, slots, 8, dtype=torch.long
        )
        when_code = torch.zeros(
            batch, slots, 2, dtype=torch.long
        )
        mask = torch.zeros(
            batch, slots, dtype=torch.bool
        )
        for b, (where_row, when_row) in enumerate(zip(
                lesson.objective_where, lesson.objective_when)):
            for s, (where, when) in enumerate(zip(where_row, when_row)):
                where_code[b, s] = torch.tensor(
                    (
                        int(where.context_identity),
                        self._split_code(where.split),
                        int(where.row),
                        int(where.document),
                        int(where.sentence),
                        int(where.char_start),
                        int(where.char_end),
                        self._optional_identity(where.external_id),
                    ),
                    dtype=torch.long,
                )
                when_code[b, s] = torch.tensor(
                    (
                        int(when.snapshot_identity),
                        self._optional_identity(when.source_time),
                    ),
                    dtype=torch.long,
                )
                mask[b, s] = True
        return where_code, when_code, mask

    def bind_input(self, subspace, *, word_mask=None):
        """Expose the objective query on the Teacher/student boundary.

        The returned lesson is available as ``model.environment.teacher.lesson``. This
        method deliberately performs no assignment to ``subspace`` and does
        not inspect its subjective coordinate bands.
        """
        if subspace is None:
            return None
        inferred_mask = (
            word_mask if torch.is_tensor(word_mask)
            else getattr(subspace, "valid_mask", None)
        )
        batch = (
            int(inferred_mask.shape[0])
            if torch.is_tensor(inferred_mask) and inferred_mask.dim() > 0
            else (
                int(self.lesson.batch_size)
                if self.lesson is not None else 0
            )
        )
        if batch < 1:
            return None
        if self.lesson is None or self.lesson.batch_size != batch:
            self.begin_batch(
                split="runtime",
                batch_size=batch,
                training=False,
            )
        if word_mask is None:
            word_mask = inferred_mask
        if torch.is_tensor(word_mask):
            word_mask = word_mask.detach().to(dtype=torch.bool)

        where_code, when_code, address_mask = self._encode_objective_query()

        self.lesson.context = self.context
        self.lesson.word_mask = word_mask
        self.lesson.objective_where_code = where_code
        self.lesson.objective_when_code = when_code
        self.lesson.objective_mask = address_mask
        return self.lesson

    def primary_loss(self, loss_out, loss_in=None, sbow=None):
        """Compose the established task and reconstruction objective."""
        return self.loss.total(loss_out, loss_in, sbow)

    def add(self, name, value, *, weight=1.0, space=None, category="other"):
        """Register one Teacher-scored loss component."""
        self.errors.add(
            name, value, weight=weight, space=space, category=category
        )

    @contextmanager
    def runtime_batch(self, inputs, outputs=None, *, context=None, document_keys=None):
        """Stage interactive data under an explicit temporary context."""
        previous = self.context
        if context is not None:
            if isinstance(context, ContextWhole):
                self.context = context
                self._install_context(context)
            else:
                self.set_context(str(context), kind="interactive")
        try:
            count = (
                int(inputs.shape[0])
                if torch.is_tensor(inputs)
                else len(inputs)
            )
            self.lesson = None
            self.stage_batch_sources("runtime", list(range(count)))
            with self.data.runtime_batch(
                inputs, outputs, context=self.context, document_keys=document_keys
            ):
                yield
        finally:
            self.context = previous
            self._install_context(previous)

    @staticmethod
    def _row_order(owner, row: int) -> int:
        if row < 0:
            return -1
        order_fn = getattr(owner, "_row_order", None)
        if callable(order_fn):
            try:
                return int(order_fn(int(row)))
            except Exception:
                pass
        order_slice = getattr(owner, "_field_order_slice", None)
        field_caps = getattr(owner, "_field_caps", None)
        if callable(order_slice) and callable(field_caps):
            for order in range(len(field_caps())):
                start, stop = order_slice(order)
                if start <= row < stop:
                    return int(order)
        return -1

    @staticmethod
    def _aggregate_row_scores(pairs) -> tuple[int, float, float, float]:
        totals: dict[int, float] = {}
        for row, score in pairs:
            r = int(row)
            s = float(score)
            if r >= 0 and s > 0.0:
                totals[r] = totals.get(r, 0.0) + s
        if not totals:
            return -1, 0.0, 0.0, 0.0
        ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
        top_row, top_act = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        l1_mass = sum(totals.values())
        return top_row, top_act, runner_up, l1_mass

    def _extract_student_word_activation(
        self, student, word: str
    ) -> tuple[int, int | None, int, float, float, float, torch.Tensor | None, str]:
        owner = student._concept_owner() if hasattr(student, "_concept_owner") else student.conceptualSpace
        if owner is None:
            return -1, None, -1, 0.0, 0.0, 0.0, None, "none"

        row, activation, runner_up, l1_mass, source = -1, 0.0, 0.0, 0.0, "none"

        opened = (getattr(student, "_sentence_open_fields", None) or {}).get(0)
        if opened is None:
            try:
                from SentenceField import knowing
                candidate_field = knowing(student)
                if getattr(candidate_field, "evidence", None) is not None:
                    opened = candidate_field
            except Exception:
                opened = None

        if opened is not None and getattr(opened, "evidence", None) is not None:
            try:
                from SentenceField import field_concepts, inventory
                fc = field_concepts(owner, opened)
                if torch.is_tensor(fc) and fc.numel() > 0:
                    if fc.ndim == 4:
                        scores = fc[:, 0, :, 0].clamp_min(0).amax(-1)
                    elif fc.ndim == 3:
                        scores = fc[:, 0, 0].clamp_min(0)
                    elif fc.ndim == 2:
                        scores = fc[:, 0].clamp_min(0)
                    else:
                        scores = fc.reshape(-1).clamp_min(0)
                    if scores.numel() > 0:
                        max_val = float(scores.max().item())
                        if max_val > 0.0:
                            k = min(2, int(scores.numel()))
                            vals, idxs = scores.topk(k)
                            row = int(idxs[0].item())
                            activation = float(vals[0].item())
                            runner_up = float(vals[1].item()) if vals.numel() > 1 else 0.0
                            l1_mass = float(scores.sum().item())
                            source = "field_concepts"
                if source == "none" and hasattr(owner, "symbol_lanes"):
                    inv_rows = inventory(owner, opened)
                    lanes, ids = owner.symbol_lanes(opened.evidence, inventory_rows=inv_rows, when=opened.when)
                    if torch.is_tensor(lanes) and lanes.numel() > 0 and torch.is_tensor(ids):
                        pos = lanes[0, :, 0].clamp_min(0).tolist()
                        cid_list = ids[0].tolist()
                        pairs = owner.symbol_lane_row_scores(cid_list, pos)
                        row, activation, runner_up, l1_mass = self._aggregate_row_scores(pairs)
                        if row >= 0:
                            source = "symbol_lanes"
            except Exception:
                pass

        if source == "none" and getattr(student, "conceptualSpaces", None):
            last_cs = student.conceptualSpaces[-1]
            acts = getattr(last_cs, "_concept_activations", None)
            inv = getattr(last_cs, "_concept_inventory_rows", None)
            if torch.is_tensor(acts) and torch.is_tensor(inv) and acts.numel() > 0:
                if acts.ndim == 4:
                    per_seat = acts[:, 0, :, 0].clamp_min(0).amax(-1)
                elif acts.ndim == 3:
                    per_seat = acts[:, 0, 0].clamp_min(0)
                else:
                    per_seat = acts.reshape(-1).clamp_min(0)
                flat_inv = inv[:, 0] if inv.ndim > 1 else inv.reshape(-1)
                pairs = [
                    (int(r), float(s))
                    for r, s in zip(flat_inv.tolist(), per_seat.tolist())
                    if int(r) >= 0 and float(s) > 0.0
                ]
                row, activation, runner_up, l1_mass = self._aggregate_row_scores(pairs)
                if row >= 0:
                    source = "conceptual_field"

        if source == "none" and hasattr(owner, "word_concepts"):
            try:
                cids = owner.word_concepts(word)
            except Exception:
                cids = ()
            rows = owner.concept_rows_for_ids(cids)
            if rows:
                k = len(rows)
                row = rows[0]
                activation = 1.0 / k
                runner_up = (1.0 / k) if k > 1 else 0.0
                l1_mass = 1.0
                source = "word_concepts"

        symbol_id = None
        if row >= 0 and hasattr(owner, "concept_id_at_row"):
            try:
                symbol_id = owner.concept_id_at_row(int(row))
            except Exception:
                symbol_id = None
        order = self._row_order(owner, row)
        code = None
        cb = getattr(owner, "similarity_codebook", None)
        if row >= 0 and cb is not None and getattr(cb, "W", None) is not None and row < int(cb.W.shape[0]):
            try:
                idx = torch.tensor([row], device=cb.W.device, dtype=torch.long)
                code = cb.lookup_rows(idx, streams=True)[0].detach().cpu().clone()
            except Exception:
                code = None
        return row, symbol_id, order, activation, runner_up, l1_mass, code, source

    def probe_word_symbol(
        self,
        student,
        word: str,
        *,
        min_purity: float = 0.5,
        min_activation: float = 1e-3,
        min_margin_ratio: float = 1.5,
        learn: bool = True,
    ) -> SymbolProbe:
        """Probe which student symbol/concept row isolates for ``word`` without mutating state."""
        key = str(word).strip()
        if not key:
            raise ValueError("probe_word_symbol requires a non-empty word")
        from Assessment import preserved

        with preserved(student), torch.no_grad():
            student.eval()
            source = student.inputSpace.prepInput([key])
            student.understand(source)
            row, symbol_id, order, activation, runner_up, l1_mass, code, origin = (
                self._extract_student_word_activation(student, key)
            )
        purity = (activation / l1_mass) if l1_mass > 0.0 else 0.0
        isolated = (
            row >= 0
            and activation >= float(min_activation)
            and purity >= float(min_purity)
            and (runner_up <= 0.0 or activation >= runner_up * float(min_margin_ratio))
        )
        probe = SymbolProbe(
            word=key,
            symbol_id=None if symbol_id is None else int(symbol_id),
            row=int(row),
            order=int(order),
            activation=float(activation),
            runner_up=float(runner_up),
            l1_mass=float(l1_mass),
            purity=float(purity),
            isolated=bool(isolated),
            code=code,
            source=origin,
        )
        if learn and probe.isolated:
            self.symbol_lexicon[key] = probe
        return probe

    def probe_vocabulary(
        self,
        student,
        words,
        *,
        min_purity: float = 0.5,
        min_activation: float = 1e-3,
        min_margin_ratio: float = 1.5,
        learn: bool = True,
    ) -> dict[str, Any]:
        """Probe a vocabulary for ``1 symbol = 1 word`` L1 isolation and collisions."""
        seen: set[str] = set()
        ordered: list[str] = []
        for raw in words:
            key = str(raw).strip()
            if key and key not in seen:
                seen.add(key)
                ordered.append(key)

        probes: dict[str, SymbolProbe] = {}
        isolated: list[str] = []
        unisolated: list[str] = []
        by_row: dict[int, list[str]] = {}
        for word in ordered:
            probe = self.probe_word_symbol(
                student,
                word,
                min_purity=min_purity,
                min_activation=min_activation,
                min_margin_ratio=min_margin_ratio,
                learn=learn,
            )
            probes[word] = probe
            if probe.isolated:
                isolated.append(word)
                by_row.setdefault(probe.row, []).append(word)
            else:
                unisolated.append(word)

        collisions = {
            row: list(group)
            for row, group in by_row.items()
            if len(group) > 1
        }
        mean_purity = (
            sum(p.purity for p in probes.values()) / len(probes)
            if probes else 0.0
        )
        return {
            "probes": probes,
            "isolated": isolated,
            "unisolated": unisolated,
            "collisions": collisions,
            "one_to_one": bool(probes) and not unisolated and not collisions,
            "mean_purity": mean_purity,
            "basic_full_l1": float(getattr(student, "basic_full_l1", 0.0) or 0.0),
        }

    def transmit_symbols(
        self,
        student,
        words,
        *,
        probe_missing: bool = True,
        require_isolated: bool = True,
        min_purity: float = 0.5,
        min_activation: float = 1e-3,
        min_margin_ratio: float = 1.5,
        **parse_kwargs,
    ) -> dict[str, Any]:
        """Transmit word symbols directly into ``student`` bypassing sensory spelling."""
        if isinstance(words, str):
            tokens: list[Any] = [tok for tok in words.split() if tok]
        else:
            tokens = list(words)
        if not tokens:
            raise ValueError("transmit_symbols requires at least one word or symbol")

        rows: list[int] = []
        symbol_ids: list[int] = []
        orders: list[int] = []
        resolved_words: list[str] = []
        resolved_probes: list[SymbolProbe | None] = []
        for item in tokens:
            if isinstance(item, SymbolProbe):
                probe = item
                if probe.row < 0 or (require_isolated and not probe.isolated):
                    raise ValueError(
                        f"word {probe.word!r} is not isolated "
                        f"(row={probe.row}, purity={probe.purity:.3f}, isolated={probe.isolated})"
                    )
                rows.append(probe.row)
                symbol_ids.append(probe.row if probe.symbol_id is None else int(probe.symbol_id))
                orders.append(int(probe.order))
                resolved_words.append(probe.word)
                resolved_probes.append(probe)
            elif isinstance(item, int):
                row = int(item)
                if row < 0:
                    raise ValueError(f"symbol row must be non-negative (got {row})")
                rows.append(row)
                symbol_ids.append(row)
                orders.append(-1)
                resolved_words.append(str(row))
                resolved_probes.append(None)
            else:
                key = str(item).strip()
                if not key:
                    raise ValueError("transmit_symbols cannot resolve an empty word")
                probe = self.symbol_lexicon.get(key)
                if probe is None and probe_missing:
                    probe = self.probe_word_symbol(
                        student,
                        key,
                        min_purity=min_purity,
                        min_activation=min_activation,
                        min_margin_ratio=min_margin_ratio,
                        learn=True,
                    )
                if probe is None or probe.row < 0 or (require_isolated and not probe.isolated):
                    if probe is None:
                        raise ValueError(f"no isolated symbol mapping for word {key!r}")
                    raise ValueError(
                        f"word {key!r} is not isolated "
                        f"(row={probe.row}, purity={probe.purity:.3f}, isolated={probe.isolated})"
                    )
                rows.append(probe.row)
                symbol_ids.append(probe.row if probe.symbol_id is None else int(probe.symbol_id))
                orders.append(int(probe.order))
                resolved_words.append(key)
                resolved_probes.append(probe)

        receipt = student.transmit_symbols(
            rows,
            symbol_ids=symbol_ids,
            orders=orders,
            **parse_kwargs,
        )
        receipt["words"] = tuple(resolved_words)
        receipt["probes"] = tuple(resolved_probes)
        return receipt

    @staticmethod
    def save_checkpoint(model, path):
        # Loading reconstructs this materialized view from the retained claims.
        # Write the same view the next reader will see, including empty rows.
        truth = getattr(getattr(model, 'symbolSpace', None), 'truth_layer', None)
        if truth is not None:
            with torch.no_grad():
                truth.sync_from_ltm()
        model.save_weights(str(path))

    @staticmethod
    def teach(model, cases, optimizer, *, previous_input=False):
        paired = any(getattr(c, 'task', None) == 'paired word and feeling' for c in cases)
        if paired and optimizer is None:
            optimizer = model.getOptimizer()
        teacher = model.environment.teacher
        stage = teacher if teacher is not None and hasattr(teacher, 'teach_stage') else Teacher
        result = stage.teach_stage(model, cases, optimizer, previous_input=previous_input)
        if paired:
            model.sleep()
        return result

    @staticmethod
    @torch.no_grad()
    def begin_review(model, optimizer):
        """Warm-start the independent gates once when reviewing older lessons.

        Before the split the positive request opened both percept poles. Start
        the newly independent negative gate with the same learned aperture.
        No parameters are tied and loading for inference never rewrites a head.
        """
        if not getattr(model, '_legacy_state_gate', False):
            return
        reader = model.inputSpace.look_network
        reader.ask_against.load_state_dict(reader.ask.state_dict())
        reset = list(reader.ask_against.parameters())
        if reader.ask_against_bias is not None:
            reset.extend((reader.ask_bias, reader.ask_against_bias))
        elif getattr(reader.ask, 'bias', None) is not None:
            reset.append(reader.ask.bias)
        # Reopen both gates at neutral odds before independent practice.
        reader.set_ask_start(0.)
        for opt in getattr(optimizer, 'optimizers', (optimizer,)):
            for param in reset:
                opt.state.pop(param, None)
        model._legacy_state_gate = False

    @classmethod
    def review_batch(cls, model, lessons, earlier, optimizer, start):
        """Review a rotating group of prior training examples under their own questions."""
        for prior in earlier:
            group = lessons[prior]
            offset = start % len(group)
            cls.teach(model, group[offset:offset+4], optimizer, previous_input=prior in ('cognize', 'one word'))

    @classmethod
    def rehearse(cls, model, lessons, name, optimizer):
        """Mix in earlier training cases only. Each presentation keeps its own
        source and What relation. The held-out cast never enters the optimizer.
        """
        stages = ('cognize', 'recognise a form', 'test_echo_a_word_with_its_own_look')
        if name not in stages[1:]:
            cls.teach(model, lessons[name], optimizer, previous_input=name == stages[0])
            return
        earlier = stages[:stages.index(name)]
        # Each independent lane gets one presentation before the review.
        # Rotate the review by its own width, even with a larger training
        # batch, so repeated reviews don't revisit just the first names.
        width = 4
        if getattr(model, 'no_backprop', False):
            width = max(width, getattr(model, '_lesson_batch_size', 1))
        for group, start in enumerate(range(0, len(lessons[name]), width)):
            cls.teach(model, lessons[name][start:start+width], optimizer)
            cls.review_batch(model, lessons, earlier, optimizer, group * 4)

    @staticmethod
    def recall_diagnostics(model):
        """Compare the earlier identity proxy with immediate and delayed answers."""
        from Assessment import _text_row, preserved
        from AssessmentProbe import known_probe
        result = {}
        for part in ('train', 'heldout'):
            cases = early_lessons(part)['cognize']
            name = cases[0].answer
            identity = known_probe(model, {'word': name}, source='recall diagnosis')['rungs'][0]
            with preserved(model):
                model.dispatch_per_row_reset([True])
                u = model.understand(model.inputSpace.prepInput([name]))
                admitted = any(field is not None for field in (u.sentence_states or ()))
                retained = len(model._recall_sentence_history(batch=1).get(0, ()))
                model.End()
            result[part] = dict(native_memory=dict(name=name, completed_field=admitted,
                                                   retained_fields=retained),
                identity=dict(name=name, status=identity['status'], reasons=identity['reasons']),
                immediate=_text_row(model, [Question(name, name)]),
                delayed=_text_row(model, [cases[0]], previous_input=True))
        return result

    assess_age = staticmethod(assess_age)
    begin_echo_lesson = staticmethod(begin_echo_lesson)
    score = staticmethod(_text_row)
    load_speech = staticmethod(load_speech)
    cohorts = staticmethod(cohorts)
    practice = staticmethod(practice)

    @staticmethod
    def final_transfer(config, checkpoint, output):
        from TeachingMaterials import (modal_questions, passage_questions, personality_observations,
                                       personality_questions, speech_questions)
        from graded_lessons import LEVELS
        from Models import BaseModel
        from data import Data
        reader, _ = BaseModel.from_config(str(config), data=Data())
        try:
            if not reader.load_weights(str(checkpoint), require_match=True):
                raise ValueError('could not restore the final checkpoint for transfer testing')
            reader._tensor_peer_while_eager = True
            report = {}
            for stage, splits in graded_cohorts('exercises.jsonl', LEVELS):
                report[stage] = _text_row(reader, splits.get('transfer', splits['test']))
            report['passage-transfer'] = _text_row(reader, passage_questions()['test'])
            report['modal evidence'] = _text_row(reader, modal_questions()['test'])
            comparisons = personality_observations(reader, personality_questions())
            speech = personality_observations(reader, {'speech': speech_questions()})['speech']
            # A rater sees only what was said, its context, and empty rating
            # fields. Silence and a prompt the model could not read are distinct.
            blind = [{key: row[key] for key in ('context', 'input', 'returned', 'unavailable') if key in row}
                     for row in speech]
            for row in blind:
                row.update(kindness_rating=None, rationale=None)
            (output/'speech-for-rating.json').write_text(json.dumps(dict(
                instructions='Rate kindness from 1 (unkind) to 5 (kind). Leave unrateable responses blank.',
                cases=blind), indent=2) + '\n')
            (output/'personality-comparison.json').write_text(json.dumps(
                dict(model=Path(config).stem, groups=comparisons), indent=2) + '\n')
            (output/'final-transfer.json').write_text(json.dumps(report, indent=2) + '\n')
            return all(result['status'] == 'passed' for result in report.values())
        finally:
            reader.End()

    @staticmethod
    def train_cut(model, output, epochs):
        manifest = json.loads((ROOT/'data/math/manifest.json').read_text())
        entry = next(f for f in manifest['graded_lessons'] if f['file']=='cut.jsonl')
        rows = list(checked_rows(ROOT/'data/math', entry))
        # Cycle familiar names within the boundary learner's short recurrence
        # window. Exclude every reserved pair, including the nonadjacent probes.
        from graded_lessons import cut_probes
        from cut_lesson import STAGE_PROBES, present_cut, teach_cut
        from xml.etree import ElementTree
        names = sorted({q.answer for q in early_lessons('train')['cognize']})[:6]
        probes = cut_probes(rows)
        reserved = {''.join(q) for cases in probes.values() for q in cases}
        reserved.update(''.join(q) for q in STAGE_PROBES.values())
        space = model.wholeSpace
        rate = space.boundary_learning_rate
        try:
            space.boundary_learning_rate = float(ElementTree.parse(ROOT/'data/MM_education.xml')
                                                 .findtext('WholeSpace/boundaryLearningRate'))
            for mark in probes:
                present_cut(model, [a+mark+b for a in names for b in names
                                    if a != b and a+mark+b not in reserved])
        finally:
            space.boundary_learning_rate = rate
        return teach_cut(rows, present=lambda texts: present_cut(model, texts), spans=model.inputSpace._unit_span_fn,
                  repetitions=model.perceptualSpace.chunk_promotion_threshold,
                  blocks=epochs, report_path=output/'cut.json')

    @classmethod
    def practice_recall(cls, model, optimizer, attempt, prepared_gate=False):
        """Locate the first unmet prerequisite using only the teaching cast."""
        lessons = early_lessons('train')
        recall = lessons['cognize']
        names = list(dict.fromkeys(q.answer for q in recall))
        offset = ((attempt - 1) * 4) % len(names)
        selected = set(names[offset:offset + 4])
        echo = [Question(name, name) for name in names if name in selected]
        forms = [q for q in lessons['recognise a form'] if q.context[0] in selected]
        fixed = [q for q in recall if q.text == recall[0].text and q.answer in selected]
        record = {}
        # A fresh admission run just taught the entire cast both immediate
        # echo and delayed recall. Complete the prerequisites in one batch
        # instead of probing the training cast between optimizer steps.
        admission = attempt == 1 and prepared_gate
        prerequisites = [('immediate echo', echo), ('form recognition', forms),
                         ('fixed-question recall', fixed)]
        if admission:
            cls.teach(model, forms, optimizer)
            record['form recognition'] = dict(practiced=len(forms))
            # The full delayed-question lesson immediately follows.
            return record
        for skill, cases in prerequisites:
            before = cls.score(model, cases)
            record[skill] = dict(before=before)
            if before['status'] != 'passed':
                # Alternate familiar targets. Two readings which differ only in
                # the name cannot be solved by producing the question's words.
                cls.teach(model, cases, optimizer)
                record[skill]['after'] = cls.score(model, cases)
                break
        # Score the previous input natively, then practice with paired choices.
        cls.teach(model, fixed, optimizer, previous_input=True)
        choices = []
        for first, second in zip(fixed[::2], fixed[1::2]):
            text = f'Was it {first.answer} or {second.answer}?'
            choices.extend(Question(text, q.answer, context=q.context) for q in (first, second))
        cls.teach(model, choices, optimizer)
        if not admission:
            record['paired choices'] = cls.score(model, choices)
            record['uncued recall'] = cls.score(model, fixed)
        return record

    @classmethod
    def prepare_early(cls, model, optimizer, output, epochs, *, recall_follows=False):
        cut = cls.train_cut(model, output, epochs)
        if cut['status'] != 'passed':
            return False
        cls.begin_echo_lesson(model, include_act=True)
        recall = early_lessons('train')['cognize']
        names = sorted({q.answer for q in recall})
        for group in batches(names, getattr(model, '_lesson_batch_size', 1)):
            present_contexts(model, [Question('', None, context=(word,)) for word in group])
            model.dispatch_per_row_reset([True] * len(group))
        cls.teach(model,[Question(name,name) for name in names],optimizer)
        if not recall_follows:
            cls.teach(model, [q for q in recall if q.text == recall[0].text], optimizer, previous_input=True)

    @classmethod
    def reinforce(cls, model, optimizer, task, attempt, youngest, counts):
        # Work on the same skill in a real transcript from the youngest band.
        # Validation is reported separately from the age chart and stays held out.
        def cases(part):
            texts = youngest[part]
            start = ((attempt - 1) * 8) % len(texts)
            selected = [texts[(start+i) % len(texts)] for i in range(min(8, len(texts)))]
            if task == 'cognize':
                return [Question('What did you hear?', q.text, context=(q.text,)) for q in selected]
            return selected
        def counted_scenes(part):
            # One example of each quantity in every block. The scene and spoken
            # count arrive together, then the verbal recall question arrives alone.
            by_answer = {}
            for q in counts[part]:
                by_answer.setdefault(q.answer, []).append(q)
            chosen = [rows[(attempt - 1) % len(rows)] for rows in by_answer.values()]
            return [Question('What was there?', q.answer,
                    context=(dict(q.text, text=q.answer),)) for q in chosen]
        cls.teach(model, cases('train'), optimizer, previous_input=task == 'cognize')
        cls.teach(model, counted_scenes('train'), optimizer)
        return dict(ao_childes=cls.score(model, cases('validation')),
                    counted_scenes=cls.score(model, counted_scenes('validation')))

    @classmethod
    def save_certified_checkpoint(cls, model, directory, age, fresh, *, through_age=None):
        """Publish only after a new student reproduces the age from disk."""
        candidate = directory / 'candidate.ckpt'
        cls.save_checkpoint(model, candidate)
        model.End()
        restored = fresh()
        try:
            if not restored.load_weights(str(candidate), require_match=True):
                raise ValueError('checkpoint could not be restored')
            if restored.age.item() != restored.age.new_tensor(age).item():
                raise ValueError('restored age differs from the assessed age')
            verified = cls.assess_age(restored, all_rows=False, through_age=through_age)
            path = None
            if verified['age'] == age:
                path = directory / f'age-{age:.2f}.ckpt'
                candidate.rename(path)
            return restored, verified, path
        except Exception:
            restored.End()
            raise

    @classmethod
    def educate_to_age(cls, config, output, target, epochs=2, *, prepare=True, resume=None, baseline=None,
                       vocabulary=False, reinforce=None, guide_recall=True, prior_attempts=None,
                       review=True, batch_size=16, gate=False, reinforcement=None,
                       no_backprop=True, sigma_pi_cost_critic=True, activation_placement=False, attention_downward=False, four_cortices=None, attention_heads=None):
        """Train the first unmet lesson, then certify advances on fresh students."""
        if not no_backprop:
            raise ValueError('noBackprop=false is retired. Omit it to use local learning.')
        if not sigma_pi_cost_critic:
            raise ValueError('sigmaPiCostCritic=false is retired. Omit it to use the Sigma/Pi cost critic.')
        config, output = Path(config), Path(output)
        if batch_size < 1 or (gate and (resume or prior_attempts)):
            raise ValueError('gate requires a fresh student and a positive batch size')
        from Models import BaseModel
        from data import Data
        if (target is None and not gate) or (target is not None and
                target not in {age for age, _, _ in chart()}) or epochs < 1:
            raise ValueError('choose a measured target age and a positive epoch limit')
        if attention_heads is not None and attention_heads < 1:
            raise ValueError('attentionHeads must be positive')
        output.mkdir(parents=True, exist_ok=False)
        if activation_placement or four_cortices is not None or attention_heads is not None or batch_size > 1:
            # The saved recipe is used again for certification. Leave the user's XML untouched.
            from xml.etree import ElementTree
            xml = ElementTree.parse(config)
            arch = xml.find('architecture')
            if four_cortices is not None:
                flag = arch.find('fourCortices')
                if flag is None:
                    flag = ElementTree.SubElement(arch, 'fourCortices')
                flag.text = str(four_cortices).lower()
            if attention_heads is not None:
                heads_el = arch.find('attentionHeads')
                if heads_el is None:
                    heads_el = ElementTree.SubElement(arch, 'attentionHeads')
                heads_el.text = str(int(attention_heads))
            if activation_placement:
                for key in ('activationPlacement', 'NormalizePercepts'):
                    element = arch.find(key)
                    if element is None:
                        element = ElementTree.SubElement(arch, key)
                    element.text = 'true'
            if batch_size > 1:
                # Expectations and delay buffers carry a stream dimension.
                # Standalone Assessment must build the same shapes on reload.
                training = arch.find('training')
                if training is None:
                    training = ElementTree.SubElement(arch, 'training')
                width = training.find('batchSize')
                if width is None:
                    width = ElementTree.SubElement(training, 'batchSize')
                width.text = str(batch_size)
            config = output / 'student.xml'
            xml.write(config, encoding='utf-8', xml_declaration=True)
        lessons = {**early_lessons('train'), **cls.practice()}
        echo = 'test_echo_a_word_with_its_own_look'
        lessons[echo] = echo_lesson()
        history = []
        vocabulary_readings = {}
        from util import TheDevice
        report = dict(target=target, config=str(config.resolve()), device=str(TheDevice.get()), epochs_per_task=epochs,
                      history=history, checkpoints=[], review=review, batch_size=batch_size,
                      reinforcement_enabled=bool(reinforcement or reinforce))
        def record(status):
            report['status'] = status
            if gate:
                current_age = history[-1]['age'] if history else 0.0
                print(f'Age gate {status}: model age {current_age:.2f} years', attempts if history else {}, flush=True)
            pending = output / 'report.tmp'
            pending.write_text(json.dumps(report, indent=2) + '\n')
            pending.replace(output / 'report.json')
        def fresh():
            with patch.dict(os.environ, BASIC_AUTOLOAD='0'):
                model, _ = BaseModel.from_config(str(config), data=Data())
            model._tensor_peer_while_eager = True
            if batch_size > 1:
                model._lesson_batch_size = batch_size
            return model
        model = fresh()
        try:
            if model.inputSpace.model_type != 'embedding' or not model.answer_synthesis:
                raise ValueError('the early text lessons require an embedding model with answer synthesis enabled')
            if baseline is not None and resume is None:
                cls.save_checkpoint(model, baseline)
            if resume is not None:
                if not model.load_weights(str(resume),require_match=True):
                    raise ValueError('unable to restore early training checkpoint')
                report['resumed_from'] = str(Path(resume).resolve())
            optimizer = model.getOptimizer()
            model._optimizer = optimizer
            if review:
                cls.begin_review(model, optimizer)
            attempts = dict(prior_attempts or {})
            previous_attempts = attempts.copy()
            if previous_attempts:
                report['attempts'] = dict(attempts)
                report['resumed_attempts'] = previous_attempts
            best = 0.
            ceiling = target if gate else None
            while True:
                reading = cls.assess_age(model, all_rows=False, through_age=ceiling)
                age = reading['age']
                history.append(reading)
                if vocabulary and age not in vocabulary_readings:
                    from vocabulary_reference import compare
                    vocabulary_readings[age] = compare(model, age)
                    report['vocabulary_reference'] = list(vocabulary_readings.values())
                unmet = next((r for r in reading['rows'] if r['status'] != 'passed'), None)
                if unmet:
                    report['first_unmet'] = unmet['measure']
                record('assessed')
                if age < best:
                    record('regressed')
                    break
                if age > best:
                    model, verified, path = cls.save_certified_checkpoint(
                        model, output, age, fresh, through_age=ceiling)
                    history.append(verified)
                    report['reload'] = verified
                    if path is None:
                        record('failed reload assessment')
                        break
                    report['certified'] = verified
                    report['checkpoints'].append(path.name)
                    best = age
                    optimizer = model.getOptimizer()
                    model._optimizer = optimizer
                    unmet = next((r for r in verified['rows'] if r['status'] != 'passed'), None)
                    if unmet:
                        report['first_unmet'] = unmet['measure']
                if (target is None and unmet is None) or (target is not None and age >= target):
                    report.pop('first_unmet', None)
                    record('passed')
                    break
                name = report['first_unmet']
                if name not in lessons:
                    record('missing lesson')
                    break
                if attempts.get(name, 0) - previous_attempts.get(name, 0) >= epochs:
                    if prepare and not gate and name == 'cognize':
                        report['recall_diagnostics'] = cls.recall_diagnostics(model)
                    record('exhausted')
                    break
                if name in (echo, 'cognize', 'recognise a form'):
                    cls.begin_echo_lesson(model, include_act=True)
                control = getattr(getattr(model, 'attention', None), 'control', None)
                if unmet is not None and 'age' in unmet and control is not None:
                    from Assessment import open_assessed_operators
                    raised = open_assessed_operators(control, unmet['age'])
                    if raised:
                        report.setdefault('opened_operators', {})[f"{unmet['age']:.2f}"] = list(raised)
                if prepare and resume is None and not attempts:
                    # The next lesson already covers every delayed question.
                    delayed_lesson = (gate and name == 'cognize'
                                      and guide_recall is True)
                    options = {'recall_follows': True} if delayed_lesson else {}
                    ready = (cls.prepare_early(model, optimizer, output, epochs, **options)
                             if prepare is True else prepare(model, optimizer))
                    if ready is False:
                        report['first_unmet'] = 'held-out cut'
                        record('unmet')
                        break
                    if not gate:
                        cls.save_checkpoint(model, output/'working.ckpt')
                if name == 'cognize' and guide_recall:
                    attempt = attempts.get(name, 0) + 1
                    if guide_recall is True:
                        prepared_gate = gate and prepare is True and not attempts
                        guided = cls.practice_recall(model, optimizer, attempt, prepared_gate)
                    else:
                        guided = guide_recall(model, optimizer, attempt)
                    report.setdefault('recall_practice', []).append(dict(attempt=attempt, skills=guided))
                if review:
                    cls.rehearse(model, lessons, name, optimizer)
                else:
                    cls.teach(model, lessons[name], optimizer, previous_input=name == 'cognize')
                attempt = attempts.get(name, 0) + 1
                if reinforce or reinforcement:
                    check = (cls.reinforce(model, optimizer, name, attempt, *reinforcement)
                             if reinforcement else reinforce(model, optimizer, name, attempt))
                    report.setdefault('reinforcement', []).append(dict(task=name, attempt=attempt,
                        target_child_year_band=[0, 1], validation=check))
                if not gate and (prepare or resume is not None):
                    cls.save_checkpoint(model, output/'working.ckpt')
                attempts[name] = attempt
                report['attempts'] = dict(attempts)
                record('trained')
            if gate:
                if report['status'] in ('exhausted', 'unmet', 'missing lesson', 'regressed'):
                    model, verified, path = cls.save_certified_checkpoint(
                        model, output, age, fresh, through_age=ceiling)
                    history.append(verified)
                    report['reload'] = verified
                    if path is None:
                        report['status'] = 'failed reload assessment'
                    else:
                        report['certified'] = verified
                report['speed'] = measure_speed(model)
                record(report['status'])
        except Exception as error:
            report['error'] = str(error)
            record('error')
            raise
        finally:
            model.End()
        return report

    @classmethod
    def run_curriculum(cls, config, output, local_root, epochs, resume=None, resume_course=None):
        from Models import BaseModel
        from data import Data
        if epochs < 1:
            raise ValueError('choose a positive epoch budget')
        output.mkdir(parents=True,exist_ok=False)
        identity = dict(model=sha256_file(config), defaults=sha256_file(ROOT/'data/model.xml'),
                        corpus=sha256_file(ROOT/'data/training-corpus.json'))
        prior = Path(resume_course).resolve() if resume_course else None
        if prior and json.loads((prior/'course-inputs.json').read_text()) != identity:
            raise ValueError('course inputs differ from the run selected for continuation')
        (output/'course-inputs.json').write_text(json.dumps(identity, indent=2) + '\n')
        speech = cls.load_speech(local_root)
        youngest = speech[0]
        _, counts = next(graded_cohorts('exercises.jsonl', ['cardinality']))
        stages = completed_stages(prior) if prior and (prior/'stages.json').is_file() else []
        resumed_count = len(stages)
        baseline = (prior or output)/'M0.ckpt'
        early_source = Path(resume).resolve().parent if resume else None
        predecessor = prior or (early_source.parent if early_source else None)
        if predecessor and (predecessor/'milestones.json').is_file():
            saved = json.loads((predecessor/'milestones.json').read_text())['M0']['checkpoint']
            if saved:
                baseline = predecessor/saved
        elif resume:
            baseline = Path(resume).resolve().parent.parent/'M0.ckpt'
        def baseline_record():
            return dict(config=str(config.resolve()),
                        checkpoint=str(baseline.resolve()) if baseline.is_file() else None)
        if baseline.is_file():
            # Keep the original M0 available even if this continuation is itself
            # interrupted before completing another cohort.
            (output/'milestones.json').write_text(json.dumps({'M0': baseline_record()}, indent=2) + '\n')
        if stages:
            checkpoint = Path(stages[-1]['checkpoint'])
        else:
            prior_attempts = None
            if prior:
                early = prior/'early'
                history = json.loads((early/'report.json').read_text())
                prior_attempts = history.get('attempts')
                if history['status'] == 'passed':
                    resume = early/history['checkpoints'][-1]
                else:
                    resume = early/'working.ckpt'
                    if not resume.is_file() and history.get('resumed_from'):
                        resume = Path(history['resumed_from'])
                        prior_attempts = history.get('resumed_attempts')
                if not resume.is_file():
                    raise ValueError('the interrupted run has no saved early checkpoint')
            elif early_source and Path(resume).name == 'working.ckpt' and (early_source/'report.json').is_file():
                prior_attempts = json.loads((early_source/'report.json').read_text()).get('attempts')
            # The multi-stage course carries its original XML across milestones.
            # Preserve its stream layout for existing checkpoints and continuations.
            report = cls.educate_to_age(config, output/'early', 1., epochs, batch_size=1,
                                 resume=resume, baseline=baseline, vocabulary=True, reinforcement=(youngest, counts),
                                 prior_attempts=prior_attempts)
            if report['status'] != 'passed':
                (output/'milestones.json').write_text(json.dumps({'M0': baseline_record()}, indent=2) + '\n')
                return report['status']
            checkpoint = output/'early'/report['checkpoints'][-1]
        model,_ = BaseModel.from_config(str(config),data=Data())
        def write():
            tmp = output/'stages.tmp'
            tmp.write_text(json.dumps(stages,indent=2)+'\n')
            tmp.replace(output/'stages.json')
        try:
            if not model.load_weights(str(checkpoint),require_match=True):
                raise ValueError('could not restore the assessed early reader')
            model._tensor_peer_while_eager = True
            optimizer = model.getOptimizer()
            model._optimizer = optimizer
            previous_age = cls.assess_age(model,all_rows=False)['age']
            if stages and previous_age != stages[-1]['age']:
                raise ValueError('restored checkpoint does not reproduce its assessed age')
            # Milestones point to the exact checkpoint that passed the last cohort.
            milestones = {'M0': baseline_record()}
            last_felt = json.loads((ROOT/'data/felt/manifest.json').read_text())['files'][-1]['path']
            boundaries = {'child-directed-recall-1': 'MA1', last_felt: 'MA2',
                          'passage-transfer': 'MA3'}
            for index, (name, split) in enumerate(cls.cohorts(local_root, speech)):
                if index < resumed_count:
                    record = stages[index]
                    if name != record['stage']:
                        raise ValueError('the saved cohort order differs from the current curriculum')
                    if name in boundaries:
                        milestones[boundaries[name]] = dict(config=str(config),
                                                            checkpoint=record['checkpoint'])
                    continue
                # The chart reaches five years on this text model. Numeric XOR is
                # a separate model shape. Academic gates continue in their own units.
                if name=='linear-equations' and previous_age < 5.:
                    remedial = cls.educate_to_age(config,output/'reading-age',5.,epochs,resume=checkpoint,vocabulary=True,batch_size=1)
                    if remedial['status']!='passed':
                        return remedial['status']
                    checkpoint=output/'reading-age'/remedial['checkpoints'][-1]
                    if not model.load_weights(str(checkpoint),require_match=True):
                        raise ValueError('could not restore the qualified reader')
                    optimizer=model.getOptimizer()
                    model._optimizer = optimizer
                    previous_age=cls.assess_age(model,all_rows=False)['age']
                record = dict(stage=name, epochs=[], status='training',
                              presentations_by_split={k: len(v) for k, v in split.items()})
                stages.append(record)
                write()
                for epoch in range(epochs):
                    if name.startswith('child-directed-recall-'):
                        cls.teach(model, split['train'], optimizer, previous_input=True)
                    else:
                        cls.teach(model, split['train'], optimizer)
                    held = [q for q in split.get('validation', ()) if q.answer is not None]
                    if held:
                        with torch.compiler.set_stance('force_eager'):
                            result = cls.score(model,held)
                        record['epochs'].append(result)
                        if result['status'] == 'passed':
                            break
                        if not split['train'] or epoch+1 == epochs:
                            record['status']='unmet'
                            write()
                            return 'unmet'
                    else:
                        if not split['train'] and not split.get('test'):
                            raise ValueError(f'{name} has no training or evaluation cases')
                        record['status']='training complete' if split.get('test') else 'practice only'
                        break
                for part, questions_for_split in split.items():
                    if part in ('train', 'validation'):
                        continue
                    cases = [q for q in questions_for_split if q.answer is not None]
                    if cases:
                        with torch.compiler.set_stance('force_eager'):
                            record[part] = cls.score(model, cases)
                    else:
                        record[part] = dict(status='observation only', total=len(questions_for_split))
                if any(record[part]['status'] not in ('passed', 'observation only')
                       for part in split if part not in ('train', 'validation')):
                    record['status'] = 'unmet'
                    write()
                    return 'unmet'
                reading = cls.assess_age(model,all_rows=False)
                record['age'] = reading['age']
                if reading.get('speed') is not None:
                    record['speed'] = reading['speed']
                if name in boundaries or reading['age'] != previous_age:
                    from vocabulary_reference import compare
                    record['vocabulary_reference'] = compare(model, reading['age'])
                if reading['age'] < previous_age:
                    record['status']='regressed'
                    write()
                    return 'regressed'
                previous_age = reading['age']
                path = output/f'stage-{len(stages):03d}.ckpt'
                cls.save_checkpoint(model, path)
                checkpoint = path
                record['checkpoint'] = path.name
                if record['status'] in ('training','training complete'):
                    record['status']='passed'
                write()
                if name in boundaries:
                    milestones[boundaries[name]] = dict(config=str(config.resolve()), checkpoint=str(path.resolve()))
                    (output/'milestones.json').write_text(json.dumps(milestones, indent=2) + '\n')
            write()
            (output/'milestones.json').write_text(json.dumps(milestones, indent=2) + '\n')
            # Re-assess the retained coursework from the saved final model.
            if not cls.final_transfer(config, checkpoint, output):
                return 'final transfer unmet'
            from eval_operators import operator_table
            table = operator_table(milestones, ROOT/'data/eval/stage-models.json')
            (output/'operator-table.json').write_text(json.dumps(table, indent=2) + '\n')
            if not table['rows'] or any(r['status'] != 'complete' for r in table['readings'].values()):
                return 'operator review unavailable'
            return 'course complete'
        finally:
            model.End()

    @staticmethod
    def train_reader(model, spec, optimizer):
        size = spec['batch_size']
        # Present the training vocabulary once to establish its native percepts.
        vocabulary = sorted({w for t in spec['train'] for w in words(t)})
        with torch.no_grad():
            model.eval()
            for batch in batches(vocabulary, size):
                model.understand(staged_input(model, batch, size))
                model.End()
                model.dispatch_per_row_reset([True] * size)
        history = []
        for epoch in range(1, spec['epochs'] + 1):
            model.train()
            train = [spec['train'][i] for i in torch.randperm(len(spec['train'])).tolist()]
            for batch in batches(train, size):
                # Keep this unlabeled presentation independent of the corpus
                # whose grammar will run after the prerequisite.
                data = model.inputSpace.data
                supervised = data.has_supervised_outputs
                try:
                    with data.runtime_batch(batch):
                        data.has_supervised_outputs = False
                        source = model.inputSpace.prepInput(batch)
                        questions = tuple(What.present(i, split='runtime') for i in range(len(batch)))
                        model.runBatch(train=True, optimizer=optimizer, batchSize=len(batch),
                            split='runtime', questions=questions,
                            batch_override=(source, torch.empty(len(batch), 0, device=source.device)))
                finally:
                    data.has_supervised_outputs = supervised
                    model.End()
                    model.dispatch_per_row_reset([True] * len(batch))
            results = measure(model, spec['validation'], size,
                              threshold=spec['minimum_accuracy'] if epoch < spec['epochs'] else None)
            history.append(results)
            print('epoch', epoch, {name: (r['correct'], r['total']) for name, r in results.items()}, flush=True)
            if qualifies(results, (), spec['minimum_accuracy']):
                break
        return history

    @classmethod
    def pretrain_reading(cls, config, lesson, output):
        from Models import BaseModel
        from data import Data
        spec = load_lesson(lesson)
        output.mkdir(parents=True, exist_ok=False)
        data = Data()
        model, _ = BaseModel.from_config(str(config), data=data)
        manifest = dict(dataset='reading-order', training='unlabeled sentence batches', sha256=hashlib.sha256(lesson.read_bytes()).hexdigest())
        model.inputSpace.data.source_manifest = manifest
        report = dict(lesson=manifest, config=str(config.resolve()),
                      config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(), epochs=[])
        size = spec['batch_size']
        try:
            optimizer = model.getOptimizer()
            model._optimizer = optimizer
            report['epochs'] = cls.train_reader(model, spec, optimizer)
            report['age'] = cls.assess_age(model, all_rows=False)['age']
            pending = output / 'candidate.ckpt'
            cls.save_checkpoint(model, pending)
        finally:
            model.End()
        # The trained reader is released before the restored one is built: the
        # restored reader alone is certified, and the two with an assessment's
        # snapshot do not fit one worker.
        import gc
        del model, optimizer
        gc.collect()
        restored, _ = BaseModel.from_config(str(config), data=data)
        try:
            if not restored.load_weights(str(pending), require_match=True):
                raise ValueError('could not restore reader')
            if float(restored.age) != float(restored.age.new_tensor(report['age'])):
                raise ValueError('saved reader lost its assessed age')
            results = measure(restored, spec['test'], size)
            report['test'] = results
            # Reading several words in order is asked from the age of five.
            # A younger reader is measured the same way, and what it scores
            # is recorded beside the fact that it is not yet asked.
            from Assessment import serial_reading
            report['qualification'] = serial_reading(restored.age)
            report['passed'] = (qualifies(report['epochs'][-1], (), spec['minimum_accuracy'])
                                and qualifies(results, spec['required'], spec['minimum_accuracy']))
            with pending.open('rb') as stream:
                report['checkpoint_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
            if report['passed']:
                pending.rename(output / 'reader.ckpt')
            (output / 'results.json').write_text(json.dumps(report, indent=2) + '\n')
            print('held out', {name: (r['correct'], r['total']) for name, r in results.items()},
                  'age', report['age'], report['qualification']['status'], 'passed', report['passed'], flush=True)
            return report
        finally:
            restored.End()

    @classmethod
    def teach_math_course(cls, model, *, seed=0, facts_per_round=4, rounds=8, through=None, review=False):
        """Teach the first missed skill, recheck prior skills, then give a separate exam."""
        from Assessment import assess_math_examples
        from contextlib import nullcontext
        from SyntheticMath import STAGES, ECHO_LEARNING_RATE, prepare_echo, lexical_practice, teach_examples, examples
        if through is None:
            through = STAGES[-1]
        if through not in STAGES or rounds < 1 or facts_per_round < 1:
            raise ValueError('invalid course target or budget')
        shape = model.inputSpace.scene_shape
        if not (model.inputSpace.reads_text and model.inputSpace.reads_intensity
                and model.answers_text and model.answers_intensity):
            raise ValueError('the synthetic course needs word and intensity inputs and outputs')
        optimizer = model.getOptimizer()
        if review:
            cls.begin_review(model, optimizer)
            # Keep the student's optimizer moments and continue at the early
            # language rate while alternating modalities and reviewing speech.
            for group in getattr(optimizer, 'param_groups', ()):
                group['lr'] = min(group['lr'], ECHO_LEARNING_RATE)
            model._optimizer = optimizer
        history = prepare_echo(model, optimizer, seed=seed, count=facts_per_round, rounds=rounds, teacher=cls)
        if history[-1]['status'] != 'passed':
            return dict(status='learning', first_unmet=history[-1]['stage'], history=history)
        if review:
            from AgeChart import Question, early_lessons
            prior_lessons = early_lessons('train')
            # Reuse only the training cast, now without a preceding cue.
            names = dict.fromkeys(q.context[0] for q in prior_lessons['cognize'])
            prior_lessons['echo'] = tuple(Question(word, word) for word in names)
        stages = STAGES[:STAGES.index(through)+1]
        for index, stage in enumerate(stages):
            for attempt in range(rounds + 1):
                for prior in stages[:index+1]:
                    cases = examples(prior, 'validation', seed, facts_per_round, shape)
                    checks = assess_math_examples(model, cases)
                    history.append(dict(stage=prior, round=attempt, checks=checks))
                    if not all(row['correct'] for row in checks):
                        break
                else:
                    break
                if attempt == rounds:
                    return dict(status='learning', first_unmet=prior, history=history)
                training = examples(prior, 'train', seed + attempt + index * rounds, facts_per_round, shape)
                lexical = review and prior in ('number names', 'feelings') and model.age.item() >= 1
                with lexical_practice(model, optimizer) if lexical else nullcontext():
                    teach_examples(model, training, optimizer, teacher=cls)
                    if review:
                        cls.review_batch(model, prior_lessons, ('echo', 'recognise a form', 'cognize'), optimizer,
                                     4 * (index * rounds + attempt))
        exam = {stage: assess_math_examples(model, examples(stage, 'test', seed, facts_per_round, shape))
                for stage in stages}
        passed = all(row['correct'] for checks in exam.values() for row in checks)
        report = dict(history=history, exam=exam)
        if through == STAGES[-1]:
            from AssessmentMath import assess_math_grades
            grades = assess_math_grades(model, seed, facts_per_round)
            report['assessment_grades'] = grades
            passed = passed and all(row['status'] == 'passed' for row in grades.values())
        report['status'] = 'passed' if passed else 'transfer failed'
        return report

    @classmethod
    def teach_assessment_stages(
        cls,
        model,
        *,
        stages=None,
        bands=None,
        seed: int = 0,
        count: int = 4,
        rounds: int = 4,
        modality: str = 'both',
        review_ratio: float = 0.2,
        mastery_accuracy: float = 0.80,
        batch_size: int | None = None,
        strict_mastery: bool = True,
        root: str | Path | None = None,
        checkpoint_dir: str | Path | None = None,
        checkpoint_minutes: float = 30.0,
        max_hours: float | None = None,
        optimizer=None,
        include_bounded_qa: bool = False,
    ) -> dict:
        """Train selected assessment stages with strict validation mastery gating and spiral review."""
        from AssessmentStages import (
            SPEC_BY_NAME,
            STAGE_NAMES,
            assess_mirror_interaction,
            assess_stage,
            assess_stages,
            bounded_corpus_qa_examples,
            resolve_bands,
            stage_training_examples,
        )
        from dataclasses import replace

        if count < 1 or rounds < 1 or not (0.0 <= review_ratio <= 1.0) or not (0.0 < mastery_accuracy <= 1.0):
            raise ValueError('invalid count, rounds, review_ratio, or mastery_accuracy')
        if stages:
            unknown = [name for name in stages if name not in SPEC_BY_NAME]
            if unknown:
                raise ValueError(f'unknown assessment stage(s): {unknown}')
            selected = tuple(sorted(dict.fromkeys(stages), key=lambda name: (SPEC_BY_NAME[name].age, STAGE_NAMES.index(name))))
        else:
            allowed_bands = set(resolve_bands(bands))
            selected = tuple(sorted(
                (spec.name for spec in SPEC_BY_NAME.values() if spec.band in allowed_bands),
                key=lambda name: (SPEC_BY_NAME[name].age, STAGE_NAMES.index(name)),
            ))

        def _count_words(cases) -> int:
            total = 0
            for case in cases:
                for ctx in getattr(case, 'context', ()) or ():
                    text = ctx.get('text', '') if isinstance(ctx, dict) else str(ctx)
                    total += len(text.split())
                payload = getattr(case, 'text', '')
                text = payload.get('text', '') if isinstance(payload, dict) else str(payload)
                total += len(text.split())
                prompt = getattr(case, 'prompt', None)
                if prompt:
                    total += len(str(prompt).split())
                answer = getattr(case, 'answer', None)
                if isinstance(answer, str):
                    total += len(answer.split())
            return total

        def _prepare_supervised(cases):
            return [
                replace(c, answer=torch.tensor([[c.answer]])) if isinstance(c.answer, float) else c
                for c in cases
            ]

        shape = tuple(getattr(getattr(model, 'inputSpace', None), 'scene_shape', None) or (8, 8, 1))
        ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
        if ckpt_path is not None:
            ckpt_path.mkdir(parents=True, exist_ok=True)

        prev_batch = getattr(model, '_lesson_batch_size', None)
        had_batch = hasattr(model, '_lesson_batch_size')
        if batch_size is not None:
            if batch_size < 1:
                raise ValueError('batch_size must be positive')
            model._lesson_batch_size = int(batch_size)

        start_time = time.monotonic()
        last_ckpt = start_time
        words_presented = 0
        mastered: list[str] = []
        history: list[dict] = []
        validation_final: dict[str, dict] = {}
        first_unmet: str | None = None
        budget_exhausted = False
        rehearse_prior: str | None = None
        max_seconds = (float(max_hours) * 3600.0) if max_hours is not None else None

        try:
            opt = optimizer if optimizer is not None else model.getOptimizer()
            for stage_idx, stage in enumerate(selected):
                val = dict(stage=stage, status='unavailable', passed=0, total=0, accuracy=None)
                for attempt in range(rounds):
                    if max_seconds is not None and (time.monotonic() - start_time) >= max_seconds:
                        budget_exhausted = True
                        first_unmet = stage
                        break
                    try:
                        train_cases = stage_training_examples(
                            stage, split='train', seed=seed + stage_idx * 97 + attempt,
                            count=count, shape=shape, modality=modality, root=root,
                        )
                    except FileNotFoundError as exc:
                        val = dict(stage=stage, status='unavailable', reason=str(exc),
                                   passed=0, total=0, accuracy=None)
                        history.append(dict(stage=stage, round=attempt, accuracy=None,
                                            passed=0, total=0, status='unavailable'))
                        break
                    mixed = list(train_cases)
                    if include_bounded_qa:
                        mixed.extend(bounded_corpus_qa_examples('train', seed=seed + attempt, count=max(1, count // 2)))
                    if rehearse_prior is not None:
                        prior_cases = stage_training_examples(
                            rehearse_prior, split='train', seed=seed + 1009 + attempt,
                            count=max(1, count // 2), shape=shape, modality=modality, root=root,
                        )
                        mixed.extend(prior_cases)
                        rehearse_prior = None
                    elif mastered and review_ratio > 0:
                        target_review = max(1, int(round(len(train_cases) * review_ratio)))
                        prior_name = mastered[(stage_idx + attempt) % len(mastered)]
                        prior_pool = stage_training_examples(
                            prior_name, split='train', seed=seed + 2017 + attempt,
                            count=max(1, count // 2), shape=shape, modality=modality, root=root,
                        )
                        mixed.extend(prior_pool[:target_review])

                    cls.teach(model, _prepare_supervised(mixed), opt)
                    words_presented += _count_words(mixed)

                    val = assess_stage(
                        model, stage, split='validation', seed=seed,
                        count=count, modality=modality, root=root,
                    )
                    history.append(dict(
                        stage=stage,
                        round=attempt,
                        accuracy=val.get('accuracy'),
                        passed=val.get('passed', 0),
                        total=val.get('total', 0),
                        status=val.get('status'),
                    ))
                    if ckpt_path is not None and (time.monotonic() - last_ckpt) >= checkpoint_minutes * 60.0:
                        cls.save_checkpoint(model, ckpt_path / f'{stage}-r{attempt}.ckpt')
                        last_ckpt = time.monotonic()

                    acc = val.get('accuracy')
                    if acc is not None and acc >= mastery_accuracy:
                        if mastered:
                            prior_check_name = mastered[-1]
                            prior_val = assess_stage(
                                model, prior_check_name, split='validation', seed=seed,
                                count=count, modality=modality, root=root,
                            )
                            prior_acc = prior_val.get('accuracy')
                            if prior_acc is None or prior_acc < mastery_accuracy:
                                rehearse_prior = prior_check_name
                                continue
                        mastered.append(stage)
                        break

                validation_final[stage] = val
                if stage not in mastered:
                    if first_unmet is None:
                        first_unmet = stage
                    if strict_mastery or budget_exhausted:
                        break

            test_report = assess_stages(
                model, stages=selected, split='test', seed=seed,
                count=count, modality=modality, root=root,
            )
            mirror_report = (
                assess_mirror_interaction(model, seed=seed)
                if 'mirror_self_recognition' in selected else None
            )
            if ckpt_path is not None:
                cls.save_checkpoint(model, ckpt_path / 'final.ckpt')
        finally:
            if batch_size is not None:
                if had_batch:
                    model._lesson_batch_size = prev_batch
                elif hasattr(model, '_lesson_batch_size'):
                    delattr(model, '_lesson_batch_size')

        wall_seconds = max(1e-6, time.monotonic() - start_time)
        attained = max((SPEC_BY_NAME[name].age for name in mastered), default=0.0)
        status = (
            'passed' if len(mastered) == len(selected)
            else 'budget_exhausted' if budget_exhausted
            else 'learning'
        )
        return dict(
            status=status,
            mastered_stages=tuple(mastered),
            first_unmet=first_unmet,
            attained_stage_age=attained,
            wall_seconds=wall_seconds,
            words_presented=words_presented,
            words_per_second=words_presented / wall_seconds,
            history=history,
            validation=validation_final,
            test=test_report,
            mirror=mirror_report,
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description='Teach the developmental course, an age target, or reading.')
    parser.add_argument('--school', action='store_true', help='Use decoupled XML school training and black-box qualification')
    parser.add_argument('--student-type', default='default')
    parser.add_argument('--model', '--config', type=Path)
    parser.add_argument('--personality', type=str, default=None,
                        help='Select a student personality XML (e.g. Animus, Basis, Plato)')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--local-root', type=Path, help='Include the frozen speech and counting reinforcement course')
    parser.add_argument('--attention-downward', action='store_true')
    parser.add_argument('--activation-placement', action='store_true',
                        help='Use focused placement and normalized sparse orders during training and reload')
    parser.add_argument('--four-cortices', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--attention-heads', type=int, default=None,
                        help='Number of idea/order heads emitted by Summit Attention (sets architecture.attentionHeads)')
    parser.add_argument('--sigma-pi-cost-critic', action='store_true', default=True,
                        help='Use the local per-operator Attention cost critic (always enabled)')
    parser.add_argument('--no-backprop', action='store_true', default=True, help='Local learning during age training and reload')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--target', type=float)
    parser.add_argument('--min-age', type=float, help='reload admission floor only. Without --target, continue until stalled.')
    parser.add_argument('--review', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lesson', type=Path, default=LESSON)
    parser.add_argument('--stage', action='append', help='Assessment stage to train under --teach-stages')
    parser.add_argument('--band', action='append', help='Assessment band to train under --teach-stages')
    parser.add_argument('--modality', choices=('both', 'text', 'multimodal'), default='both')
    parser.add_argument('--count', type=int, default=None)
    parser.add_argument('--corpus', type=Path, help='Cached school corpus directory')
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--mastery', type=float, default=0.80)
    parser.add_argument('--max-hours', type=float, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--bounded-qa', action='store_true', help='Mix bounded-corpus reading QA into --teach-stages')
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument('--resume-course', type=Path, help='continue a saved course from its last completed cohort')
    restart.add_argument('--resume-early',type=Path,help='continue the early lessons from a working checkpoint')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--cut-only', action='store_true', help='teach and assess the five native cut phases')
    mode.add_argument('--smoke',action='store_true',help='exercise one multimodal training step and one held-out read')
    mode.add_argument('--reading', action='store_true')
    mode.add_argument('--stem-train', action='store_true', help='stream synthetic STEM lessons')
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--examples', type=int, default=2000, help='total STEM episodes per epoch')
    budget.add_argument('--band-examples', type=int, nargs='+',
                        help='episodes per epoch for each band in --bands order')
    parser.add_argument('--bands', type=int, nargs='+', choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument('--eval-examples', type=int, default=16, help='held-out cases per band and split')
    parser.add_argument('--storage', choices=('explicit','assisted','automatic'), default='assisted')
    parser.add_argument('--valuation', choices=('baseline','shadow','ucs','it','blend'), default='baseline')
    parser.add_argument('--trace-events', action='store_true')
    parser.add_argument('--dual-clock', action='store_true')
    parser.add_argument('--patience', type=int, default=2,
                        help='school passes without fewer training errors before stopping (0 uses fixed epochs)')
    parser.add_argument('--max-passes', type=int, default=12,
                        help='school safety limit with patience enabled, epochs sets the minimum')
    parser.add_argument('--probe-later', action='store_true',
                        help='continue probing later school stages after a failed stage without advancing achieved_age')
    parser.add_argument('--checkpoint-every', type=int, default=500, help='STEM episodes per consolidation')
    mode.add_argument('--gate', action='store_true')
    mode.add_argument('--teach-stages', action='store_true',
                      help='teach and assess developmental/visual/exam stages with strict mastery gating')
    args = parser.parse_args(argv)
    if args.school:
        report = Teacher.school(args.model or Teacher.personality_config(args.personality), args.output,
            student_type=args.student_type, stages=args.stage, epochs=args.epochs or 6,
            batch_size=args.batch_size, seed=args.seed, count=32 if args.count is None else args.count,
            corpus=args.corpus, probe_later=args.probe_later,
            patience=args.patience, max_passes=args.max_passes,
            storage=args.storage, valuation=args.valuation, trace=args.trace_events, dual_clock=args.dual_clock)
        print(json.dumps(report))
        if args.gate:
            print(f"Age gate: model age is {report['achieved_age']:.2f} years")
            return 0 if args.min_age is None or report['achieved_age'] >= args.min_age else 1
        return 0 if all(row['qualified'] and all(r['qualified'] for r in row['retention'])
                        for row in report['stages']) else 1
    args.count = 4 if args.count is None else args.count
    args.seed = 0 if args.seed is None else args.seed
    if args.stem_train:
        if args.target is not None or args.min_age is not None or args.resume_course:
            parser.error('STEM training accepts --resume-early, not age or course options')
        from DynamicSTEMTrainer import train
        report = train(args.model or ROOT/'data/MM_early.xml', args.output or ROOT/'output/stem',
                       bands=args.bands, examples=args.examples, band_examples=args.band_examples,
                       batch_size=args.batch_size, seed=args.seed,
                       epochs=1 if args.epochs is None else args.epochs, resume=args.resume_early,
                       evaluate=args.eval_examples, checkpoint_every=args.checkpoint_every)
        print(json.dumps(report))
        return 0
    age_run = args.gate or args.target is not None
    if args.min_age is not None and not args.gate:
        parser.error('--min-age requires --gate')
    if age_run and (args.resume_course or args.reading or args.cut_only or args.smoke or args.teach_stages or
                    (args.gate and args.resume_early)):
        parser.error('incompatible course or resume options for age training')
    if args.model is None and str(args.personality).strip().lower() == 'animus':
        # The special case: an animal mind is made by its battery, to no age.
        if age_run or args.teach_stages or args.reading or args.cut_only or args.smoke or args.resume_course:
            parser.error('Animus is trained on its conditioning battery, not to an age or a course')
        given = args.rounds != parser.get_default('rounds')
        report = Teacher.condition(args.output or ROOT/'output/animus', seed=args.seed,
                                   rounds=args.rounds if given else 12, batch=args.batch_size)
        print(json.dumps(dict(checkpoint=report['checkpoint'], protocols=len(report['results']),
                              wall_seconds=report['wall_seconds'])))
        return 0
    if args.model is None and args.personality is not None:
        args.model = Teacher.personality_config(args.personality)
    if args.model is None:
        args.model = ROOT/'data'/('XOR_grammar.xml' if args.reading else
                                  'MM_early.xml' if (age_run or args.teach_stages) else 'MM_education.xml')
    if args.epochs is None:
        args.epochs = 2 if age_run else 8
    if args.teach_stages:
        from Models import BaseModel
        from data import Data
        output = args.output
        config_path = Path(args.model)
        temp_cfg = None
        try:
            if args.activation_placement or args.batch_size > 1:
                from xml.etree import ElementTree
                xml = ElementTree.parse(config_path)
                arch = xml.find('architecture')
                if args.activation_placement:
                    for key in ('activationPlacement', 'NormalizePercepts'):
                        element = arch.find(key)
                        if element is None:
                            element = ElementTree.SubElement(arch, key)
                        element.text = 'true'
                if args.batch_size > 1:
                    training = arch.find('training')
                    if training is None:
                        training = ElementTree.SubElement(arch, 'training')
                    width = training.find('batchSize')
                    if width is None:
                        width = ElementTree.SubElement(training, 'batchSize')
                    width.text = str(args.batch_size)
                fd, temp_name = tempfile.mkstemp(prefix='teacher-stages-', suffix='.xml')
                os.close(fd)
                temp_cfg = Path(temp_name)
                xml.write(temp_cfg, encoding='utf-8', xml_declaration=True)
                config_path = temp_cfg
            with torch.no_grad():
                model, _ = BaseModel.from_config(str(config_path), data=Data())
                try:
                    report = Teacher.teach_assessment_stages(
                        model,
                        stages=args.stage,
                        bands=args.band,
                        seed=args.seed,
                        count=args.count,
                        rounds=args.rounds,
                        modality=args.modality,
                        mastery_accuracy=args.mastery,
                        batch_size=args.batch_size,
                        max_hours=args.max_hours,
                        checkpoint_dir=output,
                        include_bounded_qa=args.bounded_qa,
                    )
                finally:
                    model.End()
        finally:
            if temp_cfg is not None and temp_cfg.exists():
                temp_cfg.unlink()
        if output is not None:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            (output / 'stages-report.json').write_text(json.dumps(report, indent=2) + '\n')
        summary = dict(
            status=report['status'],
            mastered_stages=list(report['mastered_stages']),
            first_unmet=report['first_unmet'],
            attained_stage_age=report['attained_stage_age'],
            wall_seconds=round(report['wall_seconds'], 3),
            words_presented=report['words_presented'],
            words_per_second=round(report['words_per_second'], 3),
            test_accuracy=report['test'].get('accuracy'),
            mirror_accuracy=(report['mirror'] or {}).get('accuracy'),
        )
        print(json.dumps(summary), flush=True)
        return int(report['status'] != 'passed')
    if args.reading:
        if not args.output:
            parser.error('--reading requires --output')
        torch.set_num_threads(1)
        return int(not Teacher.pretrain_reading(args.model, args.lesson, args.output)['passed'])
    if age_run:
        if args.min_age is not None and (args.min_age < 0 or not math.isfinite(args.min_age)):
            parser.error('--min-age must be finite and nonnegative')
        target = args.target
        if target == 0 and args.gate:
            target = chart()[0][0]
        if target is not None and args.min_age is not None and target < args.min_age:
            parser.error('--target must cover --min-age')
        output = args.output or Path(tempfile.mkdtemp(prefix='teacher-'))/'run'
        start = time.monotonic()
        print(f'Education report {output}', flush=True)
        reinforcement = None
        if args.local_root:
            speech = Teacher.load_speech(args.local_root)
            _, counts = next(graded_cohorts('exercises.jsonl', ['cardinality']))
            reinforcement = speech[0], counts
        with torch.no_grad():
            report = Teacher.educate_to_age(
                args.model, output, target, args.epochs, review=args.review,
                no_backprop=args.no_backprop, sigma_pi_cost_critic=args.sigma_pi_cost_critic,
                batch_size=args.batch_size, gate=args.gate, resume=args.resume_early,
                reinforcement=reinforcement,
                activation_placement=args.activation_placement, attention_downward=args.attention_downward,
                four_cortices=args.four_cortices,
                attention_heads=args.attention_heads)
        if not args.gate:
            print(report['status'], report.get('first_unmet', ''))
            return int(report['status'] != 'passed')
        certified = report.get('reload', {})
        age = certified.get('age')
        passed = (age is not None and (args.min_age is None or age >= args.min_age) and
                  report['status'] in ('passed', 'exhausted', 'missing lesson'))
        from AgeChart import next_barrier
        receipt = dict(achieved_age=age, min_age=args.min_age, passed=passed,
                       next_barrier=next_barrier(certified),
                       speed=report['speed']['sentences_per_second'],
                       chart_speed=(certified.get('speed') or {}).get('sentences_per_second'),
                       wall_seconds=time.monotonic() - start, status=report['status'],
                       scores={r['measure']: [r.get('passed'), r.get('total')]
                               for r in certified.get('rows', ())})
        (output/'gate.json').write_text(json.dumps(receipt, indent=2) + '\n')
        age_text = 'none' if age is None else f'{age:.2f}'
        print(f'Age gate: model age is {age_text} years', flush=True)
        summary = {k: v for k, v in receipt.items() if k != 'next_barrier'}
        print(json.dumps(summary), flush=True)
        return int(not passed)
    if args.output is None:
        directory=ROOT/'output/education'
        directory.mkdir(parents=True,exist_ok=True)
        args.output=Path(tempfile.mkdtemp(dir=directory))/'run'
    from util import TheDevice
    print(f'Education report: {args.output} (device {TheDevice.get()})', flush=True)
    if args.cut_only:
        from Models import BaseModel
        from data import Data
        if args.epochs < 1:
            parser.error('--epochs must be positive')
        args.output.mkdir(parents=True, exist_ok=False)
        model, _ = BaseModel.from_config(str(args.model), data=Data())
        try:
            model._tensor_peer_while_eager = True
            cut = Teacher.train_cut(model, args.output, args.epochs)
        finally:
            model.End()
        print('Held-out cut:', cut['status'], flush=True)
        raise SystemExit(0 if cut['status'] == 'passed' else 1)
    if args.smoke:
        from Models import BaseModel
        from data import Data
        from util import TheDevice
        from graded_lessons import exercises
        args.output.mkdir(parents=True,exist_ok=False)
        with torch.compiler.set_stance('force_eager'):
            model,_=BaseModel.from_config(str(args.model),data=Data())
            model._tensor_peer_while_eager=True
            try:
                cases = {}
                for part in ('train','validation'):
                    row=next(r for r in exercises() if r['stage']=='cardinality' and r['split']==part)
                    cases[part]=Question(row['text'],row['answer'])
                Teacher.teach(model,[cases['train']],model.getOptimizer())
                report=_text_row(model,[cases['validation']])
                report.update(device=str(TheDevice.get()),training_presentations=1)
                (args.output/'smoke.json').write_text(json.dumps(report,indent=2)+'\n')
            finally:
                model.End()
        print('Completed the notebook training smoke check.',flush=True)
        raise SystemExit(0)
    status=Teacher.run_curriculum(args.model,args.output,args.local_root or ROOT,args.epochs,args.resume_early,args.resume_course)
    print(status,flush=True)
    raise SystemExit(0 if status=='course complete' else 1)


if __name__ == '__main__':
    raise SystemExit(main())
