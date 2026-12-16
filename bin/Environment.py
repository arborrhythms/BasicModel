"""What surrounds a model: the world it learns from and the harness that runs
it. None of this is part of the model, its parameters or its state dict.

The environment holds the data and its teacher, the phases of grammar it was
configured with, the clock, the counts of training, the diagnostic log and the
checkpoint files. A model keeps one reference to its environment and reads the
clock it presents; the environment keeps no reference to the model.
"""
import copy
import os
from pathlib import Path

import torch

from BreakPacket import BreakPacket, current
from util import ProjectPaths, TheMessage, TheXMLConfig


class Clock(torch.nn.Module):
    """The world's present: the tick a model is shown and its code.

    A model is given these two tensors to read (:class:`Memory.ModelState`).
    They follow its device and are saved under its ``when_time`` key.
    """

    def __init__(self):
        super().__init__()
        from RowTime import encoder
        tick = torch.zeros((), dtype=torch.long)
        self.register_buffer('when_time', tick, persistent=False)
        self.register_buffer('when_code', encoder().encode(tick).float(), persistent=False)


class Normalizer:
    """Thin wrapper over the data's min/max scaling.

    Spaces hold a reference to an instance of this class (set during
    model construction) and call ``self.normalizer.{normalize,denormalize}``
    instead of reaching into the TheData global. Keeps the forward/reverse
    contract free of module-level data coupling.
    """

    def __init__(self, source):
        """Hold the underlying TheData-like object as ``_source``."""
        self._source = source

    def normalize(self, x, which="input"):
        """Forward to ``_source.normalize``; ``which`` selects input/output bounds."""
        return self._source.normalize(x, which=which)

    def denormalize(self, x, which="input"):
        """Forward to ``_source.denormalize``; ``which`` selects input/output bounds."""
        return self._source.denormalize(x, which=which)


class Environment:
    """The world and harness of one model."""

    def __init__(self):
        self.data = None
        self.teacher = None
        self.normalizer = None
        self.grammar_phases = None
        self.clock = Clock()
        # Checks of a brick are read once, at its break. MODEL_EAGER_CHECKS=1
        # makes each raise where it stands.
        self.packet = BreakPacket(eager=os.environ.get('MODEL_EAGER_CHECKS', '0') == '1')
        self.word_observation_serial = 0
        self.fineweb_training_progress = None
        self.diagnostics_enabled = True
        self.what_report = {
            "families": {}, "thinking": {"episodes": 0, "iterations": 0,
                                         "forced_closures": 0},
            "batches": 0, "sentences": 0, "seconds": 0.0}
        self.configure_syntax(False, None)
        self.reset_training()

    @staticmethod
    def open_packet():
        """The break packet of the brick that is running, or ``None``."""
        return current()

    def attach_data(self, data, teacher):
        self.data, self.teacher, self.normalizer = data, teacher, Normalizer(data)

    def configure_syntax(self, enabled, path):
        """Write a syntax tree of each forward to ``path``, starting it anew."""
        self.write_syntax, self.syntax_out_path, self.syntax_truncated = bool(enabled), path, False

    # -- training and corpus position --------------------------------------

    def reset_training(self, checkpoint_every_batches=0):
        self.checkpoint_every_batches = int(checkpoint_every_batches)
        self.training_step_count = 0
        self.train_batches_seen = 0
        self.checkpoint_batch_size = None
        self.resume_corpus_cursor = None
        self.resume_batches_to_skip = 0
        self.begin_epoch()

    def begin_epoch(self):
        self.packet.settle()
        self.epoch_batches_seen = 0
        self.resume_batches_to_skip = 0
        self.checkpoint_corpus_cursor = None

    def consumed(self, batch_size, cursor):
        """One more training brick was taken from the corpus."""
        self.train_batches_seen += 1
        self.epoch_batches_seen += 1
        self.checkpoint_batch_size = int(batch_size)
        self.checkpoint_corpus_cursor = copy.deepcopy(cursor)

    def observe_word(self):
        self.word_observation_serial += 1
        return self.word_observation_serial

    def training_state(self):
        """The counts and corpus position a checkpoint keeps."""
        return dict(
            training_step_count=self.training_step_count,
            fineweb_training_progress=copy.deepcopy(self.fineweb_training_progress),
            word_observation_serial=self.word_observation_serial,
            train_batches_seen=self.train_batches_seen,
            epoch_batches_seen=self.epoch_batches_seen,
            checkpoint_batch_size=self.checkpoint_batch_size,
            corpus_cursor=copy.deepcopy(self.checkpoint_corpus_cursor))

    def restore_training(self, state):
        from LearningEvaluation import validated_progress
        self.training_step_count = int(state.get('training_step_count', 0) or 0)
        self.fineweb_training_progress = validated_progress(state.get('fineweb_training_progress'))
        self.word_observation_serial = int(state.get('word_observation_serial', 0))
        self.train_batches_seen = int(state.get('train_batches_seen', 0) or 0)
        self.epoch_batches_seen = int(state.get('epoch_batches_seen', 0) or 0)
        self.resume_batches_to_skip = self.epoch_batches_seen
        self.checkpoint_batch_size = state.get('checkpoint_batch_size')
        self.resume_corpus_cursor = copy.deepcopy(state.get('corpus_cursor'))
        self.checkpoint_corpus_cursor = copy.deepcopy(self.resume_corpus_cursor)

    # -- checkpoint files --------------------------------------------------

    @staticmethod
    def checkpoint_path(model, suffix=None):
        """Resolve the configured checkpoint path, optionally adding a suffix.

        ``BASIC_WEIGHTS_PATH`` is an explicit run-local override. Relative
        override paths resolve from the project root (so ``output/foo.ckpt``
        is stable regardless of the XML's directory); XML paths retain their
        historical config-directory semantics when the override is unset.

        Falls back to ``output/<config-stem>.ckpt`` when no ``weightsPath``
        is set in the XML. Config-specific names prevent unrelated BasicModel
        architectures from silently sharing ``output/BasicModel.ckpt``.
        The ``suffix`` is inserted before the extension so emergency /
        autosave variants can coexist with the canonical checkpoint.
        """
        override = os.environ.get("BASIC_WEIGHTS_PATH", "").strip()
        if override:
            expanded = os.path.expanduser(override)
            path = (expanded if os.path.isabs(expanded)
                    else os.path.join(ProjectPaths.PROJECT_DIR, expanded))
            path = os.path.abspath(path)
        else:
            path = TheXMLConfig.get("architecture.weightsPath", None)
            if path:
                path = model._resolve_artifact_path(path)
            else:
                config_path = getattr(model, "_config_path", None)
                stem = Path(config_path).stem if config_path else str(model.name)
                path = ProjectPaths.output_path(f"{stem}.ckpt")
        if suffix:
            root, ext = os.path.splitext(path)
            path = f"{root}.{suffix}{ext or '.ckpt'}"
        return path

    def save_checkpoint(self, model, reason="checkpoint", suffix=None):
        """Write the model's one checkpoint file at its configured path."""
        self.packet.settle()
        path = self.checkpoint_path(model, suffix=suffix)
        TheMessage(f"[{model.name}] Saving training checkpoint ({reason})")
        model.save_weights(path)
        return path

    def save_periodic(self, model):
        interval, step = self.checkpoint_every_batches, self.training_step_count
        if interval > 0 and step > 0 and step % interval == 0:
            self.save_checkpoint(model, reason=f"batch {step}")

    @staticmethod
    def read_checkpoint(path):
        """A checkpoint's contents on the host, or ``None`` where no file is.

        Always inspect/migrate on CPU before any tensor reaches the live
        accelerator. In particular, a schema-1 checkpoint can contain GiB-
        scale retired WS concept/analysis tables; mapping it to MPS first
        would defeat the reset migration's peak-memory guarantee. mmap keeps
        those soon-to-be-discarded storages file-backed while filtering.
        """
        if not os.path.exists(path):
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        except (TypeError, RuntimeError) as exc:
            # Older torch lacks the keyword; legacy non-zip serialization can
            # expose it but reject mmap. Do not mask unrelated corruption.
            detail = str(exc).lower()
            if not any(token in detail for token in ("mmap", "memory map", "zip", "keyword")):
                raise
            return torch.load(path, map_location="cpu", weights_only=False)

    @staticmethod
    def write_checkpoint(bundle, path):
        import util
        os.makedirs(os.path.dirname(path), exist_ok=True)
        util.atomic_torch_save(bundle, path)


_MOVED = (('request_read.', 'inputSpace.look_network.'), ('look_network.', 'inputSpace.look_network.'),
          ('motor_network.', 'outputSpace.motor_network.'))


def moved_key(name):
    """A checkpoint name as the module's present owner gives it."""
    for old, new in _MOVED:
        if name.startswith(old):
            return new + name[len(old):]
    return name
