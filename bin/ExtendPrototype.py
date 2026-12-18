"""Prototype for BasicModel Item 1.3: a shared ``extend()`` for points in conceptual space.

Implements and simulates the First Experiment of ``doc/extend_proposal.md``:
1. Two-form grammatical operators (``compose`` and ``generate`` only; no
   ``compose_extend`` / ``generate_extend``).
2. A multi-order Pi-Not-Sigma hierarchy with one shared ``extend(point)`` that
   illuminates lower orders down to basic phenomenal features from a freshly
   composed point with no stored concept row, plus an ablation comparing
   against nearest-row lookup via ``ConceptSpread.spread``.
3. Learned invertible chart-space verb operators (``ChartActionVerbOp``,
   ``TransitiveVerbOp``) and temporal Pi-Not-Sigma verb extension
   (``TemporalVerbPiNotSigma``, item 1.4 section 9.17.1).
4. Soft-superposition over ONE open-attention Pi-Not-Sigma pass
   (``SuperposedOperatorField``) compared against separate per-candidate
   composition+extension on bound-participant preservation, changed features,
   chooser agreement, and complete training update wall-clock time at B=64.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, Iterable, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from ConceptSpread import Structure, spread, union as spread_union
from FieldLogic import reduce as field_reduce
from Layers import NotLayer, cube_chart, cube_unchart
from Legacy import PiLayer3, SigmaLayer3
from MeaningKernels import householder_action


# ---------------------------------------------------------------------------
# 1.1 Simulated Conceptual World (power-of-two schema)
# ---------------------------------------------------------------------------

FEATURES: Tuple[str, ...] = (
    # 8 intrinsic / persistent traits (0..7)
    'legs', 'horn', 'mane', 'wings', 'fur', 'whiskers', 'claws', 'hooves',
    # 8 dynamic / behavioral state features (8..15)
    'gait_stride', 'speed_fast', 'speed_moderate', 'posture_upright',
    'arousal_alert', 'contact_pursuit', 'evading', 'resting_calm',
)
FEATURE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(FEATURES)}
INTRINSIC_SLICE = slice(0, 8)
DYNAMIC_SLICE = slice(8, 16)

NOUNS: Dict[str, Tuple[str, ...]] = {
    'horse': ('legs', 'mane', 'fur', 'hooves'),
    'unicorn': ('legs', 'horn', 'mane', 'fur', 'hooves'),
    'dog': ('legs', 'fur', 'claws'),
    'cat': ('legs', 'fur', 'whiskers', 'claws'),
    'wolf': ('legs', 'mane', 'fur', 'claws'),
    'fox': ('legs', 'fur', 'whiskers'),
    'deer': ('legs', 'fur', 'hooves'),
    'pegasus': ('legs', 'wings', 'mane', 'fur', 'hooves'),
}
NOUN_NAMES: Tuple[str, ...] = tuple(NOUNS.keys())

KINDS: Tuple[str, ...] = (
    # 8 taxonomic / trait kinds
    'quadruped', 'equine', 'horned', 'winged',
    'canine', 'feline', 'hoofed', 'clawed',
    # 8 event / state kinds
    'running_event', 'walking_event', 'sleeping_event', 'leaping_event',
    'chasing_event', 'evading_event', 'active_state', 'resting_state',
)
KIND_INDEX: Dict[str, int] = {name: i for i, name in enumerate(KINDS)}

INTRANSITIVE_VERBS: Tuple[str, ...] = ('run', 'walk', 'sleep', 'leap')

INTRANSITIVE_DYNAMIC_STATES: Dict[str, Tuple[str, ...]] = {
    'rest_before': ('posture_upright', 'arousal_alert'),
    'calm_before': ('resting_calm',),
    'run': ('gait_stride', 'speed_fast', 'posture_upright', 'arousal_alert'),
    'walk': ('gait_stride', 'speed_moderate', 'posture_upright', 'arousal_alert'),
    'sleep': ('resting_calm',),
    'leap': ('gait_stride', 'speed_fast', 'speed_moderate', 'posture_upright', 'arousal_alert'),
}

TRANSITIVE_DYNAMIC_ROLES: Dict[str, Tuple[str, ...]] = {
    'chase_agent': ('gait_stride', 'speed_fast', 'posture_upright', 'arousal_alert', 'contact_pursuit'),
    'chase_patient': ('gait_stride', 'speed_fast', 'posture_upright', 'arousal_alert', 'evading'),
}

HI = 0.9375  # 15/16: strictly inside (0, 1) for cube_chart
LO = 0.0625  # 1/16


def _encode_lanes(active_names: Iterable[str], names: Sequence[str],
                  hi: float = HI, lo: float = LO) -> torch.Tensor:
    active = set(active_names)
    for_lane = torch.tensor([hi if name in active else lo for name in names], dtype=torch.float32)
    against_lane = 1.0 - for_lane
    return torch.stack((for_lane, against_lane), dim=-2)


def sample_noise(lanes: torch.Tensor, scale: float = 0.02) -> torch.Tensor:
    if scale <= 0:
        return lanes
    noise = torch.randn_like(lanes) * scale
    return (lanes + noise).clamp(0.03125, 0.96875)


class ConceptualWorld:
    """Simulated multi-order conceptual world of nouns, verbs, and kinds."""

    def __init__(self, hi: float = HI, lo: float = LO):
        self.hi = float(hi)
        self.lo = float(lo)
        self.features = FEATURES
        self.nouns = NOUNS
        self.noun_names = NOUN_NAMES
        self.kinds = KINDS
        self.intransitive_verbs = INTRANSITIVE_VERBS

    def basic_state(self, noun: str, state: str = 'rest_before') -> torch.Tensor:
        if noun not in self.nouns:
            raise KeyError(f'unknown noun: {noun}')
        intrinsic = self.nouns[noun]
        if state in INTRANSITIVE_DYNAMIC_STATES:
            dynamic = INTRANSITIVE_DYNAMIC_STATES[state]
        elif state in TRANSITIVE_DYNAMIC_ROLES:
            dynamic = TRANSITIVE_DYNAMIC_ROLES[state]
        else:
            raise KeyError(f'unknown state: {state}')
        return _encode_lanes((*intrinsic, *dynamic), self.features, self.hi, self.lo)

    def kind_state(self, noun: str, state: str = 'rest_before') -> torch.Tensor:
        intrinsic = set(self.nouns[noun])
        active_kinds = {'quadruped'}
        if 'mane' in intrinsic and 'hooves' in intrinsic:
            active_kinds.add('equine')
        if 'horn' in intrinsic:
            active_kinds.add('horned')
        if 'wings' in intrinsic:
            active_kinds.add('winged')
        if 'claws' in intrinsic and 'whiskers' not in intrinsic and 'mane' not in intrinsic:
            active_kinds.add('canine')
        if 'claws' in intrinsic and 'whiskers' in intrinsic:
            active_kinds.add('feline')
        if 'hooves' in intrinsic:
            active_kinds.add('hoofed')
        if 'claws' in intrinsic:
            active_kinds.add('clawed')

        if state == 'run':
            active_kinds.update(('running_event', 'active_state'))
        elif state == 'walk':
            active_kinds.update(('walking_event', 'active_state'))
        elif state == 'sleep':
            active_kinds.update(('sleeping_event', 'resting_state'))
        elif state == 'leap':
            active_kinds.update(('leaping_event', 'active_state'))
        elif state == 'chase_agent':
            active_kinds.update(('running_event', 'chasing_event', 'active_state'))
        elif state == 'chase_patient':
            active_kinds.update(('running_event', 'evading_event', 'active_state'))
        elif state == 'rest_before':
            active_kinds.add('active_state')
        elif state == 'calm_before':
            active_kinds.add('resting_state')
        return _encode_lanes(active_kinds, self.kinds, self.hi, self.lo)

    def build_dataset(
        self,
        *,
        held_out_noun: str = 'unicorn',
        held_out_verbs: Sequence[str] = ('run',),
        held_out_transitive: Sequence[Tuple[str, str]] = (('dog', 'cat'), ('cat', 'dog')),
    ):
        """Return training splits and held-out evaluation splits."""
        held_verbs = set(held_out_verbs)
        held_pairs = set(held_out_transitive)

        # Static + non-held-out states for training the Π-Not-Σ hierarchy
        hierarchy_basic = []
        hierarchy_kinds = []
        hierarchy_labels = []
        for noun in self.noun_names:
            for state in ('rest_before', 'calm_before'):
                hierarchy_basic.append(self.basic_state(noun, state))
                hierarchy_kinds.append(self.kind_state(noun, state))
                hierarchy_labels.append((noun, state))
            for verb in self.intransitive_verbs:
                if noun == held_out_noun and verb in held_verbs:
                    continue
                hierarchy_basic.append(self.basic_state(noun, verb))
                hierarchy_kinds.append(self.kind_state(noun, verb))
                hierarchy_labels.append((noun, verb))
            # Include chase role patterns for non-held-out nouns (or when not all verbs are held out)
            if not (noun == held_out_noun and len(held_verbs) == len(self.intransitive_verbs)):
                for role in ('chase_agent', 'chase_patient'):
                    hierarchy_basic.append(self.basic_state(noun, role))
                    hierarchy_kinds.append(self.kind_state(noun, role))
                    hierarchy_labels.append((noun, role))

        # Intransitive verb transition pairs: (verb, noun, before_state, after_state)
        verb_train: Dict[str, list] = {v: [] for v in self.intransitive_verbs}
        verb_held_out: Dict[str, list] = {v: [] for v in self.intransitive_verbs}
        for noun in self.noun_names:
            for verb in self.intransitive_verbs:
                for before_state in ('rest_before', 'calm_before'):
                    pair = (
                        noun,
                        self.basic_state(noun, before_state),
                        self.basic_state(noun, verb),
                        self.kind_state(noun, verb),
                    )
                    if noun == held_out_noun and verb in held_verbs:
                        verb_held_out[verb].append(pair)
                    else:
                        verb_train[verb].append(pair)

        # Transitive chase pairs
        chase_train = []
        chase_held_out = []
        for agent in self.noun_names:
            for patient in self.noun_names:
                if agent == patient:
                    continue
                item = (
                    agent,
                    patient,
                    self.basic_state(agent, 'rest_before'),
                    self.basic_state(patient, 'rest_before'),
                    self.basic_state(agent, 'chase_agent'),
                    self.basic_state(patient, 'chase_patient'),
                )
                if (agent, patient) in held_pairs:
                    chase_held_out.append(item)
                else:
                    chase_train.append(item)

        return {
            'hierarchy_basic': torch.stack(hierarchy_basic),
            'hierarchy_kinds': torch.stack(hierarchy_kinds),
            'hierarchy_labels': tuple(hierarchy_labels),
            'verb_train': verb_train,
            'verb_held_out': verb_held_out,
            'chase_train': chase_train,
            'chase_held_out': chase_held_out,
        }


# ---------------------------------------------------------------------------
# 1.2 Multi-order Π-Not-Σ Cognitive Structure & Shared extend()
# ---------------------------------------------------------------------------

class PiNotSigmaStage(nn.Module):
    """One Π -> Not -> Σ stage over two-lane evidence ``[..., 2, width]``."""

    def __init__(
        self,
        n_in: int,
        n_sym: int,
        n_out: int,
        *,
        few: int = 2,
        scale: float = 0.25,
        identity_init: bool = True,
    ):
        super().__init__()
        self.n_in = int(n_in)
        self.n_sym = int(n_sym)
        self.n_out = int(n_out)
        self.atomic = min(self.n_in, self.n_sym)
        self.pi = PiLayer3(self.n_in, self.n_sym, free=True)
        # Initialize first min(n_in, n_sym) symbols as clean 1-hot atomic property seats,
        # and the remaining symbols as sparse multi-feature conjunctions (few=2).
        # All weights remain fully trainable parameters.
        with torch.no_grad():
            raw = torch.zeros_like(self.pi.raw)
            for idx in range(self.atomic):
                raw[:, idx, idx] = 1.0
            for sym in range(self.atomic, self.n_sym):
                for lane in range(2):
                    picks = torch.randperm(self.n_in)[: min(few, self.n_in)]
                    raw[lane, picks, sym] = 1.0 / max(1, min(few, self.n_in))
            if self.atomic < self.n_sym:
                raw[:, :, self.atomic :].add_(torch.rand_like(raw[:, :, self.atomic :]) * 0.0625)
            self.pi.raw.copy_(raw)
        self.sigma_for = SigmaLayer3(self.n_sym, self.n_out, scale=0.0625)
        self.sigma_against = SigmaLayer3(self.n_sym, self.n_out, scale=0.0625)
        with torch.no_grad():
            # Small centered weights everywhere, plus optional symmetric atomic
            # identity seats on the diagonal when input/output spaces align.
            self.sigma_for.weight.sub_(0.03125)
            self.sigma_against.weight.sub_(0.03125)
            if identity_init:
                k = min(self.n_in, self.n_sym, self.n_out)
                idx = torch.arange(k)
                self.sigma_for.weight[idx, idx] = 1.5
                self.sigma_against.weight[idx, idx] = -1.5
        self.bias = nn.Parameter(torch.zeros(2, self.n_out))

    def symbols(self, lanes: torch.Tensor) -> torch.Tensor:
        """Evaluate Π followed by Not difference ``for - against`` -> ``[..., n_sym]``."""
        pi_out = self.pi(lanes)
        return NotLayer.difference(pi_out.transpose(-1, -2))

    def forward(self, lanes: torch.Tensor) -> torch.Tensor:
        sym = self.symbols(lanes)
        # SigmaLayer3 computes tanh(sym @ W); tanh(z) * 0.5 + 0.5 == cube_unchart(z)
        # To support bias cleanly in chart space, read the linear projection and apply cube_unchart.
        y_for = sym @ self.sigma_for.weight + self.bias[0]
        y_against = sym @ self.sigma_against.weight + self.bias[1]
        return cube_unchart(torch.stack((y_for, y_against), dim=-2))

    def pi_l1(self) -> torch.Tensor:
        return self.pi.raw.abs().mean()

    def l1_penalty(self) -> torch.Tensor:
        atomic_sigma = 0.5 * (
            self.sigma_for.weight[: self.atomic].abs().mean()
            + self.sigma_against.weight[: self.atomic].abs().mean()
        )
        penalty = self.pi_l1() + 0.25 * atomic_sigma
        if self.atomic == self.n_sym:
            return penalty
        conj_sigma = 0.5 * (
            self.sigma_for.weight[self.atomic :].abs().mean()
            + self.sigma_against.weight[self.atomic :].abs().mean()
        )
        return penalty + 2.0 * conj_sigma


class RoleSubspaces(nn.Module):
    """Fixed orthogonal role subspaces binding agent and patient into one event point."""

    def __init__(self, n_concepts: int):
        super().__init__()
        self.n_concepts = int(n_concepts)
        # Deterministic orthogonal basis via 2-pass Modified Gram-Schmidt so agent and patient never collide.
        gen = torch.Generator(device='cpu').manual_seed(0x1313)
        mat = torch.randn(2 * self.n_concepts, 2 * self.n_concepts, device='cpu', generator=gen)
        cols = []
        for j in range(mat.shape[1]):
            v = mat[:, j].clone()
            for _ in range(2):
                for u in cols:
                    v = v - torch.dot(u, v) * u
            nrm = v.norm()
            cols.append(v / nrm.clamp_min(1e-12))
        q = torch.stack(cols, dim=1)
        self.register_buffer('r_agent', q[: self.n_concepts, :].contiguous())
        self.register_buffer('r_patient', q[self.n_concepts :, :].contiguous())

    def bind(self, agent_point: torch.Tensor, patient_point: torch.Tensor) -> torch.Tensor:
        a = cube_chart(agent_point, bounded=False)
        p = cube_chart(patient_point, bounded=False)
        event_chart = a @ self.r_agent + p @ self.r_patient
        return cube_unchart(event_chart)

    def unbind(self, event_point: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e = cube_chart(event_point, bounded=False)
        agent = cube_unchart(e @ self.r_agent.T)
        patient = cube_unchart(e @ self.r_patient.T)
        return agent, patient


@dataclass(frozen=True)
class ExtensionResult:
    """Result of extending a conceptual point down to basic phenomena."""

    basic: torch.Tensor
    concepts: torch.Tensor
    kinds: torch.Tensor
    affinities: torch.Tensor | None = None
    roles: Dict[str, 'ExtensionResult'] | None = None


class PiNotSigmaHierarchy(nn.Module):
    """Multi-order Π-Not-Σ conceptual hierarchy with ONE shared ``extend(point)``."""

    def __init__(
        self,
        n_features: int = 16,
        n_sym0: int = 64,
        n_concepts: int = 32,
        n_sym1: int = 64,
        n_kinds: int = 16,
    ):
        super().__init__()
        self.n_features = int(n_features)
        self.n_sym0 = int(n_sym0)
        self.n_concepts = int(n_concepts)
        self.n_sym1 = int(n_sym1)
        self.n_kinds = int(n_kinds)

        self.stage_up_0 = PiNotSigmaStage(self.n_features, self.n_sym0, self.n_concepts, identity_init=True)
        self.stage_up_1 = PiNotSigmaStage(self.n_concepts, self.n_sym1, self.n_kinds, identity_init=False)

        self.stage_down_1 = PiNotSigmaStage(self.n_concepts + self.n_kinds, self.n_sym1, self.n_concepts, identity_init=True)
        self.stage_down_0 = PiNotSigmaStage(self.n_concepts, self.n_sym0, self.n_features, identity_init=True)

        self.roles = RoleSubspaces(self.n_concepts)

        # Stored concept rows (used ONLY for diagnostics & nearest_row_extend ablation)
        self.register_buffer('stored_points', torch.zeros(0, 2, self.n_concepts))
        self.register_buffer('stored_basic', torch.zeros(0, 2, self.n_features))
        self.register_buffer('stored_kinds', torch.zeros(0, 2, self.n_kinds))
        self._stored_structure: Structure | None = None

    def _order_caps(self):
        return (max(1, len(self.stored_points)), self.n_kinds)

    def encode(self, basic_lanes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        concepts = self.stage_up_0(basic_lanes)
        kinds = self.stage_up_1(concepts)
        return concepts, kinds

    def _extend_single(self, point: torch.Tensor) -> ExtensionResult:
        kinds = self.stage_up_1(point)
        joined = torch.cat((point, kinds), dim=-1)
        down_concepts = self.stage_down_1(joined)
        # Residual blend in chart space preserves fine point coordinates during descent
        blended = cube_unchart(0.75 * cube_chart(point, bounded=False) + 0.25 * cube_chart(down_concepts, bounded=False))
        basic = self.stage_down_0(blended)

        affinities = None
        if len(self.stored_points):
            p_chart = cube_chart(point, bounded=False).flatten(-2)
            s_chart = cube_chart(self.stored_points, bounded=False).flatten(-2)
            diff = (p_chart.unsqueeze(-2) - s_chart).square().mean(-1)
            affinities = torch.exp(-diff)

        return ExtensionResult(basic=basic, concepts=point, kinds=kinds, affinities=affinities)

    def extend(self, point: torch.Tensor) -> ExtensionResult:
        """One shared ``extend(point)`` for any composed point at order 1 or 2-role event space."""
        if point.shape[-1] == 2 * self.n_concepts:
            agent_pt, patient_pt = self.roles.unbind(point)
            stacked = torch.stack((agent_pt, patient_pt), dim=0)
            both = self._extend_single(stacked)
            agent_ext = ExtensionResult(
                basic=both.basic[0],
                concepts=both.concepts[0],
                kinds=both.kinds[0],
                affinities=None if both.affinities is None else both.affinities[0],
            )
            patient_ext = ExtensionResult(
                basic=both.basic[1],
                concepts=both.concepts[1],
                kinds=both.kinds[1],
                affinities=None if both.affinities is None else both.affinities[1],
            )
            # Event-level union via FieldLogic.reduce over the participant dimension
            # (FieldLogic expects the two evidence lanes on the final axis).
            joint_basic = field_reduce(
                torch.stack((agent_ext.basic, patient_ext.basic), dim=-3).transpose(-1, -2),
                operation='union',
                dim=-3,
            ).transpose(-1, -2)
            joint_kinds = field_reduce(
                torch.stack((agent_ext.kinds, patient_ext.kinds), dim=-3).transpose(-1, -2),
                operation='union',
                dim=-3,
            ).transpose(-1, -2)
            return ExtensionResult(
                basic=joint_basic,
                concepts=point,
                kinds=joint_kinds,
                roles={'agent': agent_ext, 'patient': patient_ext},
            )
        if point.shape[-1] != self.n_concepts:
            raise ValueError(f'expected concept width {self.n_concepts} or {2 * self.n_concepts}, got {point.shape[-1]}')
        return self._extend_single(point)

    @torch.no_grad()
    def register_stored_rows(self, basic_batch: torch.Tensor) -> None:
        """Store training concept rows and build a ``ConceptSpread.Structure`` for ablation."""
        points, kinds = self.encode(basic_batch)
        self.stored_points = points.detach().clone()
        self.stored_basic = basic_batch.detach().clone()
        self.stored_kinds = kinds.detach().clone()

        V = len(points)
        T = 0
        R = self.n_features
        parents, children, weights, negated = [], [], [], []
        # Map each stored concept row down to basic features (for vs against)
        for r in range(V):
            for f in range(R):
                for_w = float(basic_batch[r, 0, f])
                against_w = float(basic_batch[r, 1, f])
                if for_w >= against_w:
                    parents.append(r)
                    children.append(V + T + f)
                    weights.append(for_w)
                    negated.append(False)
                else:
                    parents.append(r)
                    children.append(V + T + f)
                    weights.append(against_w)
                    negated.append(True)
        device = points.device
        self._stored_structure = Structure(
            parent=torch.tensor(parents, dtype=torch.long, device=device),
            child=torch.tensor(children, dtype=torch.long, device=device),
            weight=torch.tensor(weights, dtype=torch.float32, device=device),
            swap=torch.tensor([-1. if n else 1. for n in negated], dtype=torch.float32, device=device),
            concepts=V,
            symbols=0,
            percepts=R,
            parts=0,
            part_keys=(),
            upper_depth=0,
        )

    @torch.no_grad()
    def nearest_row_extend(self, point: torch.Tensor) -> ExtensionResult:
        """Step 3 ablation: snap to nearest stored concept row and spread via ``ConceptSpread.spread``."""
        if not len(self.stored_points) or self._stored_structure is None:
            raise RuntimeError('stored rows must be registered before nearest_row_extend')
        single = point.ndim == 2
        pts = point.unsqueeze(0) if single else point
        B = pts.shape[0]
        V = len(self.stored_points)
        p_chart = cube_chart(pts, bounded=False).reshape(B, -1)
        s_chart = cube_chart(self.stored_points, bounded=False).reshape(V, -1)
        dists = (p_chart.unsqueeze(1) - s_chart.unsqueeze(0)).square().mean(-1)
        nearest = dists.argmin(dim=-1)

        observed = pts.new_zeros(V, B, 2)
        observed[nearest, torch.arange(B, device=pts.device), 0] = 1.0
        spread_val, graph = spread(self, observed, structure_=self._stored_structure)
        # Convert spread basic features [R, B, 2] -> [B, 2, R] and normalize
        # each feature's two lanes back to [LO, HI] without collapsing active vs inactive.
        raw_basic = spread_val[graph.percept_start : graph.part_start].permute(1, 2, 0)
        total = raw_basic.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        basic = LO + (HI - LO) * (raw_basic / total)
        kinds = self.stored_kinds[nearest]
        if single:
            return ExtensionResult(basic=basic[0], concepts=self.stored_points[nearest[0]], kinds=kinds[0])
        return ExtensionResult(basic=basic, concepts=self.stored_points[nearest], kinds=kinds)


# ---------------------------------------------------------------------------
# 1.3 Two-Form Grammatical Operators (NO compose_extend / generate_extend!)
# ---------------------------------------------------------------------------

class TwoFormOperator(nn.Module):
    """Base contract for two-form operators: ``compose`` and ``generate`` only."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for forbidden in ('compose_extend', 'generate_extend'):
            if forbidden in cls.__dict__:
                raise TypeError(f'{cls.__name__} must use two forms only, not {forbidden}')

    def compose(self, *operands: torch.Tensor):
        raise NotImplementedError

    def generate(self, parent: torch.Tensor):
        raise NotImplementedError


class ChartActionVerbOp(TwoFormOperator):
    """Invertible Householder-rotated gain + shift in ``cube_chart`` space."""

    def __init__(self, n_concepts: int, *, reflections: int = 4):
        super().__init__()
        if reflections < 2 or reflections % 2:
            raise ValueError('paired reflections required for identity initialization')
        self.n_concepts = int(n_concepts)
        # Paired identical reflections give Q = I at initialization (as in MeaningKernels.VerbGroups)
        ref = torch.zeros(reflections, self.n_concepts)
        for i in range(reflections):
            ref[i, (i // 2) % self.n_concepts] = 1.0
        self.reflections = nn.Parameter(ref)
        self.log_scale = nn.Parameter(torch.zeros(2, self.n_concepts))
        self.shift = nn.Parameter(torch.zeros(2, self.n_concepts))

    def compose(self, point: torch.Tensor) -> torch.Tensor:
        u = cube_chart(point, bounded=False)
        q_u = householder_action(u, self.reflections, transpose=True)
        gain = self.log_scale.clamp(-4.0, 4.0).exp()
        transformed = q_u * gain + self.shift
        out_chart = householder_action(transformed, self.reflections, transpose=False)
        return cube_unchart(out_chart)

    def generate(self, event_point: torch.Tensor) -> torch.Tensor:
        u = cube_chart(event_point, bounded=False)
        q_u = householder_action(u, self.reflections, transpose=True)
        inv_gain = (-self.log_scale.clamp(-4.0, 4.0)).exp()
        recovered = (q_u - self.shift) * inv_gain
        in_chart = householder_action(recovered, self.reflections, transpose=False)
        return cube_unchart(in_chart)

    def sparsity_penalty(self) -> torch.Tensor:
        pair_diff = (self.reflections[0::2] - self.reflections[1::2]).square().mean()
        return self.log_scale.abs().mean() + self.log_scale.square().mean() + self.shift.abs().mean() + pair_diff


class TransitiveVerbOp(TwoFormOperator):
    """Two-participant verb operator: role-specific actions bound in RoleSubspaces."""

    def __init__(self, n_concepts: int, roles: RoleSubspaces):
        super().__init__()
        self.roles = roles
        self.agent_action = ChartActionVerbOp(n_concepts)
        self.patient_action = ChartActionVerbOp(n_concepts)

    def compose(self, agent_point: torch.Tensor, patient_point: torch.Tensor) -> torch.Tensor:
        a = self.agent_action.compose(agent_point)
        p = self.patient_action.compose(patient_point)
        return self.roles.bind(a, p)

    def generate(self, event_point: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a_prime, p_prime = self.roles.unbind(event_point)
        return self.agent_action.generate(a_prime), self.patient_action.generate(p_prime)

    def sparsity_penalty(self) -> torch.Tensor:
        return 0.5 * (self.agent_action.sparsity_penalty() + self.patient_action.sparsity_penalty())


class NotOp(TwoFormOperator):
    """Lane-flip negation operator."""

    def compose(self, point: torch.Tensor) -> torch.Tensor:
        return point.flip(-2)

    def generate(self, parent: torch.Tensor) -> torch.Tensor:
        return parent.flip(-2)


class ModifierOp(ChartActionVerbOp):
    """Invertible chart-action modifier (e.g. ``fast``)."""


class TemporalVerbPiNotSigma(nn.Module):
    """Item 1.4 section 9.17.1: a verb's extension is a Pi-Not-Sigma over (before, now)."""

    def __init__(self, n_concepts: int, n_sym: int = 64, n_verbs: int = 4):
        super().__init__()
        self.n_concepts = int(n_concepts)
        self.pi = PiLayer3(2 * self.n_concepts, n_sym, free=True)
        with torch.no_grad():
            raw = torch.zeros_like(self.pi.raw)
            for sym in range(n_sym):
                for lane in range(2):
                    picks = torch.randperm(2 * self.n_concepts)[:4]
                    raw[lane, picks, sym] = 0.25
            self.pi.raw.copy_(raw + 0.0625)
        from Sigma4 import Sigma4
        self.sigma = Sigma4(n_sym, n_verbs)

    def forward(self, before_pt: torch.Tensor, now_pt: torch.Tensor) -> torch.Tensor:
        pair = torch.cat((before_pt, now_pt), dim=-1)
        pi_out = self.pi(pair)
        sums = self.sigma.sums(pi_out)
        # The classifier takes a final signed logit after composing both lanes.
        return sums[..., 0, :] - sums[..., 1, :]


# ---------------------------------------------------------------------------
# 1.4 Soft-Superposition Over ONE Open-Attention Π-Not-Σ Pass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SharedActivation:
    """One conceptual pass with attention open, shared across candidate operators."""

    noun_point: torch.Tensor
    base_basic_chart: torch.Tensor
    base_kinds_chart: torch.Tensor
    bank_signed: torch.Tensor


class SuperposedOperatorField(nn.Module):
    """Read K candidate operator consequences by soft node selection over ONE pass."""

    def __init__(
        self,
        hierarchy: PiNotSigmaHierarchy,
        n_verbs: int = 4,
        n_bank_sym: int = 64,
        n_bank: int = 32,
    ):
        super().__init__()
        self.hierarchy = hierarchy
        self.n_verbs = int(n_verbs)
        self.n_bank = int(n_bank)
        self.open_bank = PiNotSigmaStage(hierarchy.n_concepts, n_bank_sym, self.n_bank, identity_init=False)
        # Per-verb soft selection gates over the shared bank nodes (symmetry broken;
        # readouts are zero-initialized so initial output equals base participant).
        self.verb_gates = nn.Parameter(torch.randn(self.n_verbs, self.n_bank) * 0.5)
        # Zero-initialized readouts so untrained selections match base participant cleanly
        self.readout_basic = nn.Parameter(torch.zeros(self.n_bank, 2, hierarchy.n_features))
        self.readout_kinds = nn.Parameter(torch.zeros(self.n_bank, 2, hierarchy.n_kinds))

    def open_pass(self, noun_point: torch.Tensor) -> SharedActivation:
        base_ext = self.hierarchy.extend(noun_point)
        bank_lanes = self.open_bank(noun_point)
        bank_signed = NotLayer.difference(bank_lanes.transpose(-1, -2))
        return SharedActivation(
            noun_point=noun_point,
            base_basic_chart=cube_chart(base_ext.basic, bounded=False),
            base_kinds_chart=cube_chart(base_ext.kinds, bounded=False),
            bank_signed=bank_signed,
        )

    def select(
        self,
        shared: SharedActivation,
        candidate_ids: torch.Tensor | Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not torch.is_tensor(candidate_ids):
            candidate_ids = torch.tensor(list(candidate_ids), dtype=torch.long, device=shared.noun_point.device)
        gates = torch.sigmoid(self.verb_gates[candidate_ids])  # [K, M]
        delta_basic = torch.einsum('bm,km,mlf->kblf', shared.bank_signed, gates, self.readout_basic)
        delta_kinds = torch.einsum('bm,km,mlj->kblj', shared.bank_signed, gates, self.readout_kinds)
        basic = cube_unchart(shared.base_basic_chart.unsqueeze(0) + delta_basic)
        kinds = cube_unchart(shared.base_kinds_chart.unsqueeze(0) + delta_kinds)
        return basic, kinds

    def soft_superpose(
        self,
        shared: SharedActivation,
        candidate_ids: torch.Tensor | Sequence[int],
        alpha: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Soft superposition over candidate weights ``alpha`` ``[B, K]`` in the same activation."""
        if not torch.is_tensor(candidate_ids):
            candidate_ids = torch.tensor(list(candidate_ids), dtype=torch.long, device=shared.noun_point.device)
        gates = torch.sigmoid(self.verb_gates[candidate_ids])  # [K, M]
        mixed_gates = alpha @ gates  # [B, M]
        weighted_bank = shared.bank_signed * mixed_gates
        delta_basic = torch.einsum('bm,mlf->blf', weighted_bank, self.readout_basic)
        delta_kinds = torch.einsum('bm,mlj->blj', weighted_bank, self.readout_kinds)
        basic = cube_unchart(shared.base_basic_chart + delta_basic)
        kinds = cube_unchart(shared.base_kinds_chart + delta_kinds)
        return basic, kinds


def flat_superpose_extend(
    hierarchy: PiNotSigmaHierarchy,
    verb_ops: Sequence[ChartActionVerbOp],
    noun_point: torch.Tensor,
    alpha: torch.Tensor,
) -> ExtensionResult:
    """Naive ablation: average composed points in chart space without node selection."""
    composed = torch.stack([op.compose(noun_point) for op in verb_ops], dim=1)  # [B, K, 2, D]
    charts = cube_chart(composed, bounded=False)
    mixed = (alpha[..., None, None] * charts).sum(dim=1)
    return hierarchy.extend(cube_unchart(mixed))


# ---------------------------------------------------------------------------
# 1.5 Training Helpers & First Experiment Simulation
# ---------------------------------------------------------------------------

def _chart_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (cube_chart(pred, bounded=False) - cube_chart(target, bounded=False)).square().mean()


def feature_sign_accuracy(pred: torch.Tensor, target: torch.Tensor, idx: slice | None = None) -> float:
    p = pred[..., idx] if idx is not None else pred
    t = target[..., idx] if idx is not None else target
    p_pos = p[..., 0, :] > p[..., 1, :]
    t_pos = t[..., 0, :] > t[..., 1, :]
    return float((p_pos == t_pos).float().mean().item())


def train_hierarchy(
    world: ConceptualWorld,
    *,
    held_out_noun: str = 'unicorn',
    held_out_verbs: Sequence[str] = ('run',),
    held_out_transitive: Sequence[Tuple[str, str]] = (('dog', 'cat'), ('cat', 'dog')),
    steps: int = 256,
    lr: float = 0.015625,
    n_sym0: int = 64,
    n_concepts: int = 32,
    n_sym1: int = 64,
) -> Tuple[PiNotSigmaHierarchy, dict]:
    data = world.build_dataset(
        held_out_noun=held_out_noun,
        held_out_verbs=held_out_verbs,
        held_out_transitive=held_out_transitive,
    )
    hierarchy = PiNotSigmaHierarchy(
        n_features=len(FEATURES),
        n_sym0=n_sym0,
        n_concepts=n_concepts,
        n_sym1=n_sym1,
        n_kinds=len(KINDS),
    )
    optimizer = torch.optim.Adam(hierarchy.parameters(), lr=lr)
    basic_train = data['hierarchy_basic']
    kinds_train = data['hierarchy_kinds']
    # Balance per-noun weights so a held-out noun with fewer dynamic observations
    # receives equal representation in the Pi-Not-Sigma hierarchy.
    noun_counts: Dict[str, int] = {}
    for noun, _ in data['hierarchy_labels']:
        noun_counts[noun] = noun_counts.get(noun, 0) + 1
    row_weights = torch.tensor(
        [1.0 / noun_counts[noun] for noun, _ in data['hierarchy_labels']],
        dtype=torch.float32,
    )
    row_weights = row_weights / row_weights.mean()
    row_weights = row_weights[:, None, None]
    # Equalize positive and negative examples of each kind on top of the
    # noun weights. Some intrinsic kinds occur in only one noun at rest.
    present = kinds_train > 0.5
    total_weight = row_weights.sum()
    positive_weight = (present * row_weights).sum(0)
    negative_weight = total_weight - positive_weight
    group_weight = torch.where(present, positive_weight, negative_weight)
    groups = (positive_weight > 0).long() + (negative_weight > 0).long()
    kind_weights = row_weights * total_weight / (groups * group_weight)

    # Infer nuisance directions from the crossed training observations.
    # Within a noun, some basic coordinates change with state while some
    # kinds remain invariant. The same comparison across nouns at a fixed
    # state gives the complementary directions. Use only observed pairs.
    basic_change = basic_train[:, None, 0] != basic_train[None, :, 0]
    kind_change = kinds_train[:, None, 0] != kinds_train[None, :, 0]
    nuisance, invariant = [], []
    for groups_seen in zip(*data['hierarchy_labels']):
        together = torch.tensor([[left == right for right in groups_seen] for left in groups_seen])
        nuisance.append((together[..., None] & basic_change).any((0, 1)))
        invariant.append(~(together[..., None] & kind_change).any((0, 1)))
    nuisance = torch.stack(nuisance)[:, None, None]
    invariant = torch.stack(invariant)[:, None, None]
    n_atomic = min(hierarchy.n_features, hierarchy.n_concepts)

    for _ in range(steps):
        noisy_basic = sample_noise(basic_train, scale=0.015625)
        concepts, kinds = hierarchy.encode(noisy_basic)
        ext = hierarchy.extend(concepts)
        diff_basic = (cube_chart(ext.basic, bounded=False) - cube_chart(basic_train, bounded=False)).square()
        loss_basic = (diff_basic * row_weights).mean()
        diff_kinds = (
            (cube_chart(kinds, bounded=False) - cube_chart(kinds_train, bounded=False)).square()
            + (cube_chart(ext.kinds, bounded=False) - cube_chart(kinds_train, bounded=False)).square()
        )
        loss_kinds = (diff_kinds * kind_weights).mean()
        loss_sparse = (
            0.00390625 * (
                hierarchy.stage_up_0.l1_penalty()
                + hierarchy.stage_down_1.l1_penalty()
                + hierarchy.stage_down_0.l1_penalty()
            )
            + 0.0078125 * hierarchy.stage_up_1.l1_penalty()
        )
        loss = loss_basic + 0.5 * loss_kinds + loss_sparse
        # Calibrate the existing atomic seats and downward map as a
        # denoising autoencoder throughout the native phenomenal cube.
        # These unlabeled coordinates supply no noun, kind or verb target.
        strength = torch.empty_like(basic_train[:, 0]).uniform_(world.lo, world.hi)
        calibration = torch.stack((strength, 1 - strength), dim=1)
        calibrated, _ = hierarchy.encode(calibration)
        rebuilt = hierarchy.extend(calibrated).basic
        loss = loss + _chart_mse(calibrated[..., :n_atomic], calibration[..., :n_atomic])
        loss = loss + _chart_mse(rebuilt, calibration)
        # Preserve the clean kind estimate under continuous variation
        # along its observed nuisance directions. The varied points have
        # no supervision on any of their other kinds.
        varied = torch.where(nuisance, calibration[None], noisy_basic[None])
        _, varying_kinds = hierarchy.encode(varied)
        difference = cube_chart(varying_kinds, bounded=False) - cube_chart(kinds.detach(), bounded=False)[None]
        loss = loss + (difference.square() * invariant).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    hierarchy.register_stored_rows(basic_train)
    return hierarchy, data


def train_intransitive_verbs(
    hierarchy: PiNotSigmaHierarchy,
    world: ConceptualWorld,
    data: dict,
    *,
    steps: int = 256,
    lr: float = 0.03125,
    verbs: Sequence[str] = INTRANSITIVE_VERBS,
) -> Dict[str, ChartActionVerbOp]:
    # Freeze hierarchy while training verb operators on observed state transitions
    for p in hierarchy.parameters():
        p.requires_grad_(False)

    ops: Dict[str, ChartActionVerbOp] = {}
    for verb in verbs:
        op = ChartActionVerbOp(hierarchy.n_concepts)
        rows = data['verb_train'][verb]
        before_basic = torch.stack([r[1] for r in rows])
        after_basic = torch.stack([r[2] for r in rows])
        after_kinds = torch.stack([r[3] for r in rows])
        with torch.no_grad():
            before_pt, _ = hierarchy.encode(before_basic)
            after_pt, _ = hierarchy.encode(after_basic)

        opt = torch.optim.Adam(op.parameters(), lr=lr)
        # A rotation can fit every observed action while erasing a
        # coordinate that was constant across its subjects. Teach the
        # operator to transport continuous variation on all axes that
        # remain unchanged in the observed transitions.
        stable = (before_basic == after_basic).all(dim=(0, 1))
        for _ in range(steps):
            strength = torch.empty_like(before_basic[:, 0]).uniform_(world.lo, world.hi)
            probes = torch.stack((strength, 1 - strength), dim=1)
            varied = torch.where(stable, probes, before_basic)
            with torch.no_grad():
                varied_pt, _ = hierarchy.encode(varied)
            carried = hierarchy.extend(op.compose(varied_pt)).basic
            retention = _chart_mse(torch.where(stable, carried, varied), varied)
            composed_pt = op.compose(before_pt)
            ext = hierarchy.extend(composed_pt)
            loss_pt = _chart_mse(composed_pt, after_pt)
            loss_basic = _chart_mse(ext.basic, after_basic)
            loss_kinds = _chart_mse(ext.kinds, after_kinds)
            loss_sparse = 0.03125 * op.sparsity_penalty()
            loss = loss_pt + loss_basic + 0.5 * loss_kinds + loss_sparse + retention
            opt.zero_grad()
            loss.backward()
            opt.step()
        ops[verb] = op

    for p in hierarchy.parameters():
        p.requires_grad_(True)
    return ops


def train_temporal_verb_extension(
    hierarchy: PiNotSigmaHierarchy,
    data: dict,
    *,
    steps: int = 256,
    lr: float = 0.015625,
) -> TemporalVerbPiNotSigma:
    """Train item 1.4 §9.17.1 Pi-Not-Sigma over (before, after) concept pairs."""
    model = TemporalVerbPiNotSigma(hierarchy.n_concepts, n_sym=64, n_verbs=len(INTRANSITIVE_VERBS))
    before_list, after_list, targets = [], [], []
    for v_idx, verb in enumerate(INTRANSITIVE_VERBS):
        for _, before_b, after_b, _ in data['verb_train'][verb]:
            before_list.append(before_b)
            after_list.append(after_b)
            targets.append(v_idx)
    with torch.no_grad():
        before_pts, _ = hierarchy.encode(torch.stack(before_list))
        after_pts, _ = hierarchy.encode(torch.stack(after_list))
    y = torch.tensor(targets, dtype=torch.long)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        logits = model(sample_noise(before_pts, 0.015625), sample_noise(after_pts, 0.015625))
        loss = F.cross_entropy(logits, y) + 0.0078125 * model.pi.raw.abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def train_transitive_chase(
    hierarchy: PiNotSigmaHierarchy,
    data: dict,
    *,
    steps: int = 256,
    lr: float = 0.03125,
) -> TransitiveVerbOp:
    for p in hierarchy.parameters():
        p.requires_grad_(False)

    op = TransitiveVerbOp(hierarchy.n_concepts, hierarchy.roles)
    rows = data['chase_train']
    a_before = torch.stack([r[2] for r in rows])
    p_before = torch.stack([r[3] for r in rows])
    a_after = torch.stack([r[4] for r in rows])
    p_after = torch.stack([r[5] for r in rows])

    with torch.no_grad():
        a_before_pt, _ = hierarchy.encode(a_before)
        p_before_pt, _ = hierarchy.encode(p_before)
        a_after_pt, _ = hierarchy.encode(a_after)
        p_after_pt, _ = hierarchy.encode(p_after)

    opt = torch.optim.Adam(op.parameters(), lr=lr)
    for _ in range(steps):
        event_pt = op.compose(a_before_pt, p_before_pt)
        ext = hierarchy.extend(event_pt)
        rec_a_pt, rec_p_pt = op.generate(event_pt)
        loss = (
            _chart_mse(ext.roles['agent'].basic, a_after)
            + _chart_mse(ext.roles['patient'].basic, p_after)
            + _chart_mse(ext.roles['agent'].concepts, a_after_pt)
            + _chart_mse(ext.roles['patient'].concepts, p_after_pt)
            + _chart_mse(rec_a_pt, a_before_pt)
            + _chart_mse(rec_p_pt, p_before_pt)
            + 0.015625 * op.sparsity_penalty()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    for p in hierarchy.parameters():
        p.requires_grad_(True)
    return op


def train_modifier_fast(
    hierarchy: PiNotSigmaHierarchy,
    world: ConceptualWorld,
    walk_op: ChartActionVerbOp,
    *,
    steps: int = 256,
    lr: float = 0.03125,
) -> ModifierOp:
    """Train ``fast`` modifier transforming ``walk(noun)`` toward ``run(noun)``."""
    for p in hierarchy.parameters():
        p.requires_grad_(False)
    for p in walk_op.parameters():
        p.requires_grad_(False)

    fast_op = ModifierOp(hierarchy.n_concepts)
    nouns = [n for n in world.noun_names if n != 'unicorn']
    before_b = torch.stack([world.basic_state(n, 'rest_before') for n in nouns])
    target_b = torch.stack([world.basic_state(n, 'run') for n in nouns])
    with torch.no_grad():
        walk_pt = walk_op.compose(hierarchy.encode(before_b)[0])
        target_pt, _ = hierarchy.encode(target_b)

    opt = torch.optim.Adam(fast_op.parameters(), lr=lr)
    for _ in range(steps):
        mod_pt = fast_op.compose(walk_pt)
        ext = hierarchy.extend(mod_pt)
        loss = _chart_mse(mod_pt, target_pt) + _chart_mse(ext.basic, target_b) + 0.015625 * fast_op.sparsity_penalty()
        opt.zero_grad()
        loss.backward()
        opt.step()

    for p in hierarchy.parameters():
        p.requires_grad_(True)
    for p in walk_op.parameters():
        p.requires_grad_(True)
    return fast_op


def _make_training_batches(
    world: ConceptualWorld,
    hierarchy: PiNotSigmaHierarchy,
    candidate_verbs: Sequence[str],
    *,
    held_out_noun: str = 'unicorn',
    batch_size: int = 64,
):
    """Build deterministic training and held-out tensors of width ``batch_size``."""
    train_nouns = [n for n in world.noun_names if n != held_out_noun]
    noun_b, verb_ids, target_b, target_k = [], [], [], []
    for i in range(batch_size):
        noun = train_nouns[i % len(train_nouns)]
        v_idx = (i // len(train_nouns)) % len(candidate_verbs)
        verb = candidate_verbs[v_idx]
        state = 'rest_before' if (i // (len(train_nouns) * len(candidate_verbs))) % 2 == 0 else 'calm_before'
        noun_b.append(world.basic_state(noun, state))
        verb_ids.append(v_idx)
        target_b.append(world.basic_state(noun, verb))
        target_k.append(world.kind_state(noun, verb))

    with torch.no_grad():
        train_pts, _ = hierarchy.encode(torch.stack(noun_b))
        held_pts, _ = hierarchy.encode(torch.stack([
            world.basic_state(held_out_noun, 'rest_before'),
            world.basic_state(held_out_noun, 'calm_before'),
        ]))

    held_targets = {
        v_idx: torch.stack([world.basic_state(held_out_noun, verb), world.basic_state(held_out_noun, verb)])
        for v_idx, verb in enumerate(candidate_verbs)
    }
    return {
        'train_pts': train_pts,
        'verb_ids': torch.tensor(verb_ids, dtype=torch.long),
        'target_b': torch.stack(target_b),
        'target_k': torch.stack(target_k),
        'held_pts': held_pts,
        'held_targets': held_targets,
    }


def _chooser_score(pred_basic: torch.Tensor, target_basic: torch.Tensor) -> torch.Tensor:
    """Negative chart MSE per batch item between candidate extension and observation."""
    diff = cube_chart(pred_basic, bounded=False) - cube_chart(target_basic, bounded=False)
    return -diff.square().mean(dim=(-2, -1))


def _arm1_step(
    hierarchy: PiNotSigmaHierarchy,
    verb_ops: nn.ModuleList,
    train_pts: torch.Tensor,
    verb_ids: torch.Tensor,
    target_b: torch.Tensor,
    target_k: torch.Tensor,
    opt: torch.optim.Optimizer,
    *,
    K: int,
    step_update: bool = True,
) -> float:
    """Arm 1: K separate compose + K separate extend passes + chooser + backward."""
    B = train_pts.shape[0]
    cand_basic, cand_kinds = [], []
    for k in range(K):
        pt_k = verb_ops[k].compose(train_pts)
        ext_k = hierarchy.extend(pt_k)
        cand_basic.append(ext_k.basic)
        cand_kinds.append(ext_k.kinds)
    all_basic = torch.stack(cand_basic, dim=0)  # [K, B, 2, F]
    all_kinds = torch.stack(cand_kinds, dim=0)  # [K, B, 2, Nk]

    idx = torch.arange(B, device=train_pts.device)
    chosen_basic = all_basic[verb_ids, idx]
    chosen_kinds = all_kinds[verb_ids, idx]

    # Chooser margin over all K candidates + operator sparsity so unused dimensions stay at identity
    scores = torch.stack([_chooser_score(all_basic[k], target_b) for k in range(K)], dim=-1)  # [B, K]
    sparse = sum(op.sparsity_penalty() for op in verb_ops) / K
    loss = (
        _chart_mse(chosen_basic, target_b)
        + 0.5 * _chart_mse(chosen_kinds, target_k)
        + 0.125 * F.cross_entropy(scores, verb_ids)
        + 0.03125 * sparse
    )
    opt.zero_grad()
    loss.backward()
    if step_update:
        opt.step()
    return float(loss.item())


def _arm2_step(
    sup_field: SuperposedOperatorField,
    train_pts: torch.Tensor,
    verb_ids: torch.Tensor,
    target_b: torch.Tensor,
    target_k: torch.Tensor,
    opt: torch.optim.Optimizer,
    *,
    K: int,
    step_update: bool = True,
) -> float:
    """Arm 2: ONE shared Pi-Not-Sigma open pass + K soft node selections + chooser + backward."""
    B = train_pts.shape[0]
    shared = sup_field.open_pass(train_pts)
    all_basic, all_kinds = sup_field.select(shared, list(range(K)))

    idx = torch.arange(B, device=train_pts.device)
    chosen_basic = all_basic[verb_ids, idx]
    chosen_kinds = all_kinds[verb_ids, idx]

    scores = torch.stack([_chooser_score(all_basic[k], target_b) for k in range(K)], dim=-1)
    loss = (
        _chart_mse(chosen_basic, target_b)
        + 0.5 * _chart_mse(chosen_kinds, target_k)
        + 0.125 * F.cross_entropy(scores, verb_ids)
    )
    opt.zero_grad()
    loss.backward()
    if step_update:
        opt.step()
    return float(loss.item())


def _eval_heldout_arm1(hierarchy, verb_ops, held_pts, held_targets) -> Tuple[float, float]:
    with torch.no_grad():
        accs, mses = [], []
        for k, target in held_targets.items():
            ext = hierarchy.extend(verb_ops[k].compose(held_pts))
            accs.append(feature_sign_accuracy(ext.basic, target))
            mses.append(float((ext.basic - target).square().mean().item()))
    return sum(accs) / len(accs), sum(mses) / len(mses)


def _eval_heldout_arm2(sup_field, held_pts, held_targets) -> Tuple[float, float]:
    with torch.no_grad():
        shared = sup_field.open_pass(held_pts)
        all_basic, _ = sup_field.select(shared, list(held_targets.keys()))
        accs, mses = [], []
        for k, target in held_targets.items():
            pred = all_basic[k]
            accs.append(feature_sign_accuracy(pred, target))
            mses.append(float((pred - target).square().mean().item()))
    return sum(accs) / len(accs), sum(mses) / len(mses)


def compare_separate_vs_superposed(
    world: ConceptualWorld,
    *,
    hierarchy: PiNotSigmaHierarchy | None = None,
    candidate_verbs: Sequence[str] = ('run', 'sleep'),
    held_out_noun: str = 'unicorn',
    batch_size: int = 64,
    max_steps: int = 256,
    timing_steps: int = 64,
    width_scale: int = 1,
) -> dict:
    """Compare Separate compose+extend (Arm 1) vs Soft-Superposition over ONE pass (Arm 2)."""
    K = len(candidate_verbs)
    if hierarchy is None:
        hierarchy, _ = train_hierarchy(
            world,
            held_out_noun=held_out_noun,
            held_out_verbs=candidate_verbs,
            n_sym0=64 * width_scale,
            n_concepts=32 * width_scale,
            n_sym1=64 * width_scale,
        )

    # Clone hierarchy so both arms start identically and can be co-trained cleanly
    import copy
    h1 = copy.deepcopy(hierarchy)
    h2 = copy.deepcopy(hierarchy)

    # Freeze underlying hierarchy weights or keep small fine-tune lr so both arms solve the same task
    for p in h1.parameters():
        p.requires_grad_(False)
    for p in h2.parameters():
        p.requires_grad_(False)

    verb_ops = nn.ModuleList([ChartActionVerbOp(h1.n_concepts) for _ in range(K)])
    sup_field = SuperposedOperatorField(h2, n_verbs=K, n_bank_sym=64 * width_scale, n_bank=32 * width_scale)

    batch = _make_training_batches(
        world, h1, candidate_verbs, held_out_noun=held_out_noun, batch_size=batch_size
    )

    opt1 = torch.optim.Adam(verb_ops.parameters(), lr=0.03125)
    opt2 = torch.optim.Adam(
        [p for p in sup_field.parameters() if p.requires_grad],
        lr=0.03125,
    )

    # Train Arm 1 to held-out accuracy bar (sign_acc >= 0.98 and basic_mse <= 0.015),
    # with at least 64 steps so overlapping verbs settle cleanly across all nouns.
    arm1_steps_to_acc = None
    arm1_train_sec = None
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        _arm1_step(
            h1, verb_ops, batch['train_pts'], batch['verb_ids'],
            batch['target_b'], batch['target_k'], opt1, K=K,
        )
        if step % 8 == 0:
            acc, mse = _eval_heldout_arm1(h1, verb_ops, batch['held_pts'], batch['held_targets'])
            if acc >= 0.98 and mse <= 0.015:
                if arm1_steps_to_acc is None:
                    arm1_steps_to_acc = step
                    arm1_train_sec = time.perf_counter() - t0
                if step >= 64:
                    break
    arm1_acc, arm1_mse = _eval_heldout_arm1(h1, verb_ops, batch['held_pts'], batch['held_targets'])

    # Train Arm 2 to the same held-out accuracy bar
    arm2_steps_to_acc = None
    arm2_train_sec = None
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        _arm2_step(
            sup_field, batch['train_pts'], batch['verb_ids'],
            batch['target_b'], batch['target_k'], opt2, K=K,
        )
        if step % 8 == 0:
            acc, mse = _eval_heldout_arm2(sup_field, batch['held_pts'], batch['held_targets'])
            if acc >= 0.98 and mse <= 0.015:
                if arm2_steps_to_acc is None:
                    arm2_steps_to_acc = step
                    arm2_train_sec = time.perf_counter() - t0
                if step >= 64:
                    break
    arm2_acc, arm2_mse = _eval_heldout_arm2(sup_field, batch['held_pts'], batch['held_targets'])

    # Measure agreement on held-out unicorn and across all nouns
    with torch.no_grad():
        eval_nouns = list(world.noun_names)
        eval_pts, _ = h1.encode(torch.stack([world.basic_state(n, 'rest_before') for n in eval_nouns]))

        sep_basic = torch.stack([h1.extend(verb_ops[k].compose(eval_pts)).basic for k in range(K)], dim=0)
        shared = sup_field.open_pass(eval_pts)
        sup_basic, _ = sup_field.select(shared, list(range(K)))

        unicorn_idx = eval_nouns.index(held_out_noun)
        u_sep = sep_basic[:, unicorn_idx]
        u_sup = sup_basic[:, unicorn_idx]

        bound_mae = float((sep_basic[..., INTRINSIC_SLICE] - sup_basic[..., INTRINSIC_SLICE]).abs().mean().item())
        bound_sign_agree = float(
            ((sep_basic[..., 0, INTRINSIC_SLICE] > sep_basic[..., 1, INTRINSIC_SLICE])
             == (sup_basic[..., 0, INTRINSIC_SLICE] > sup_basic[..., 1, INTRINSIC_SLICE])).float().mean().item()
        )
        changed_mae = float((sep_basic[..., DYNAMIC_SLICE] - sup_basic[..., DYNAMIC_SLICE]).abs().mean().item())
        changed_sign_agree = float(
            ((sep_basic[..., 0, DYNAMIC_SLICE] > sep_basic[..., 1, DYNAMIC_SLICE])
             == (sup_basic[..., 0, DYNAMIC_SLICE] > sup_basic[..., 1, DYNAMIC_SLICE])).float().mean().item()
        )
        unicorn_horn_sep = u_sep[:, 0, FEATURE_INDEX['horn']].tolist()
        unicorn_horn_sup = u_sup[:, 0, FEATURE_INDEX['horn']].tolist()

        # Chooser agreement on noisy held-out and all-noun queries (64 queries)
        queries_b, true_k = [], []
        for q in range(64):
            n = eval_nouns[q % len(eval_nouns)]
            vk = q % K
            queries_b.append(sample_noise(world.basic_state(n, candidate_verbs[vk]), scale=0.03125))
            true_k.append(vk)
        queries_b_t = torch.stack(queries_b)
        q_pts, _ = h1.encode(torch.stack([
            world.basic_state(eval_nouns[q % len(eval_nouns)], 'rest_before') for q in range(64)
        ]))
        q_sep = torch.stack([h1.extend(verb_ops[k].compose(q_pts)).basic for k in range(K)], dim=0)
        q_sup, _ = sup_field.select(sup_field.open_pass(q_pts), list(range(K)))
        score_sep = torch.stack([_chooser_score(q_sep[k], queries_b_t) for k in range(K)], dim=-1)
        score_sup = torch.stack([_chooser_score(q_sup[k], queries_b_t) for k in range(K)], dim=-1)
        choice_sep = score_sep.argmax(dim=-1)
        choice_sup = score_sup.argmax(dim=-1)
        chooser_agree = float((choice_sep == choice_sup).float().mean().item())

        # Naive flat superposition interference check on unicorn with uniform alpha
        alpha_unif = torch.full((1, K), 1.0 / K)
        u_pt = eval_pts[unicorn_idx : unicorn_idx + 1]
        flat_ext = flat_superpose_extend(h1, list(verb_ops), u_pt, alpha_unif)
        soft_basic, _ = sup_field.soft_superpose(sup_field.open_pass(u_pt), list(range(K)), alpha_unif)

    # Warmed-up complete training update timing (forward + loss + backward + step) at batch_size
    for _ in range(8):
        _arm1_step(h1, verb_ops, batch['train_pts'], batch['verb_ids'], batch['target_b'], batch['target_k'], opt1, K=K, step_update=False)
        _arm2_step(sup_field, batch['train_pts'], batch['verb_ids'], batch['target_b'], batch['target_k'], opt2, K=K, step_update=False)

    t0 = time.perf_counter()
    for _ in range(timing_steps):
        _arm1_step(h1, verb_ops, batch['train_pts'], batch['verb_ids'], batch['target_b'], batch['target_k'], opt1, K=K)
    arm1_ms = 1000.0 * (time.perf_counter() - t0) / timing_steps

    t0 = time.perf_counter()
    for _ in range(timing_steps):
        _arm2_step(sup_field, batch['train_pts'], batch['verb_ids'], batch['target_b'], batch['target_k'], opt2, K=K)
    arm2_ms = 1000.0 * (time.perf_counter() - t0) / timing_steps

    return {
        'K': K,
        'candidate_verbs': tuple(candidate_verbs),
        'batch_size': batch_size,
        'arm1_heldout_acc': arm1_acc,
        'arm1_heldout_mse': arm1_mse,
        'arm2_heldout_acc': arm2_acc,
        'arm2_heldout_mse': arm2_mse,
        'arm1_steps_to_bar': arm1_steps_to_acc,
        'arm2_steps_to_bar': arm2_steps_to_acc,
        'arm1_time_to_bar_sec': arm1_train_sec,
        'arm2_time_to_bar_sec': arm2_train_sec,
        'bound_mae': bound_mae,
        'bound_sign_agree': bound_sign_agree,
        'changed_mae': changed_mae,
        'changed_sign_agree': changed_sign_agree,
        'chooser_agree': chooser_agree,
        'unicorn_horn_sep': unicorn_horn_sep,
        'unicorn_horn_sup': unicorn_horn_sup,
        'arm1_ms_per_step': arm1_ms,
        'arm2_ms_per_step': arm2_ms,
        'step_speedup': arm1_ms / max(1e-9, arm2_ms),
        'flat_superpose_basic': flat_ext.basic[0].detach(),
        'soft_superpose_basic': soft_basic[0].detach(),
        'sup_field': sup_field,
        'verb_ops': verb_ops,
        'h1': h1,
    }


def run_first_experiment(verbose: bool = True) -> dict:
    """Run the complete First Experiment of ``doc/extend_proposal.md``."""
    world = ConceptualWorld()

    # 1A: Held-out "the unicorn ran" + nearest-row ablation
    # Hold out unicorn from all intransitive verbs so unicorn is only seen at rest!
    hierarchy, data = train_hierarchy(world, held_out_noun='unicorn', held_out_verbs=INTRANSITIVE_VERBS)
    verb_ops = train_intransitive_verbs(hierarchy, world, data)
    temporal_ext = train_temporal_verb_extension(hierarchy, data)

    with torch.no_grad():
        u_before = world.basic_state('unicorn', 'rest_before')
        u_run_target = world.basic_state('unicorn', 'run')
        u_run_kinds = world.kind_state('unicorn', 'run')
        u_before_pt, _ = hierarchy.encode(u_before)
        u_run_pt = verb_ops['run'].compose(u_before_pt)
        u_run_ext = hierarchy.extend(u_run_pt)
        u_nearest_ext = hierarchy.nearest_row_extend(u_run_pt)
        u_inv_pt = verb_ops['run'].generate(u_run_pt)
        u_inv_ext = hierarchy.extend(u_inv_pt)
        temporal_logits = temporal_ext(u_before_pt, u_run_pt)
        temporal_pred = INTRANSITIVE_VERBS[int(temporal_logits.argmax().item())]

    exp1a = {
        'dynamic_sign_acc': feature_sign_accuracy(u_run_ext.basic, u_run_target, DYNAMIC_SLICE),
        'intrinsic_sign_acc': feature_sign_accuracy(u_run_ext.basic, u_run_target, INTRINSIC_SLICE),
        'overall_mse': float((u_run_ext.basic - u_run_target).square().mean().item()),
        'nearest_row_mse': float((u_nearest_ext.basic - u_run_target).square().mean().item()),
        'nearest_row_sign_acc': feature_sign_accuracy(u_nearest_ext.basic, u_run_target),
        'horn_for': float(u_run_ext.basic[0, FEATURE_INDEX['horn']].item()),
        'gait_stride_for': float(u_run_ext.basic[0, FEATURE_INDEX['gait_stride']].item()),
        'speed_fast_for': float(u_run_ext.basic[0, FEATURE_INDEX['speed_fast']].item()),
        'nearest_horn_for': float(u_nearest_ext.basic[0, FEATURE_INDEX['horn']].item()),
        'nearest_speed_fast_for': float(u_nearest_ext.basic[0, FEATURE_INDEX['speed_fast']].item()),
        'kind_horned_for': float(u_run_ext.kinds[0, KIND_INDEX['horned']].item()),
        'kind_running_for': float(u_run_ext.kinds[0, KIND_INDEX['running_event']].item()),
        'kinds_sign_acc': feature_sign_accuracy(u_run_ext.kinds, u_run_kinds),
        'inverse_mse': float((u_inv_ext.basic - u_before).square().mean().item()),
        'temporal_pred': temporal_pred,
    }

    # 1B: Transitive role reversal ("the dog chased the cat" vs "the cat chased the dog")
    chase_op = train_transitive_chase(hierarchy, data)
    with torch.no_grad():
        dog_pt, _ = hierarchy.encode(world.basic_state('dog', 'rest_before'))
        cat_pt, _ = hierarchy.encode(world.basic_state('cat', 'rest_before'))
        e_dc = chase_op.compose(dog_pt, cat_pt)
        e_cd = chase_op.compose(cat_pt, dog_pt)
        ext_dc = hierarchy.extend(e_dc)
        ext_cd = hierarchy.extend(e_cd)
        rec_dog_1, rec_cat_1 = chase_op.generate(e_dc)
        rec_cat_2, rec_dog_2 = chase_op.generate(e_cd)

        dog_agent_target = world.basic_state('dog', 'chase_agent')
        cat_patient_target = world.basic_state('cat', 'chase_patient')
        cat_agent_target = world.basic_state('cat', 'chase_agent')
        dog_patient_target = world.basic_state('dog', 'chase_patient')

    exp1b = {
        'dc_agent_acc': feature_sign_accuracy(ext_dc.roles['agent'].basic, dog_agent_target),
        'dc_patient_acc': feature_sign_accuracy(ext_dc.roles['patient'].basic, cat_patient_target),
        'cd_agent_acc': feature_sign_accuracy(ext_cd.roles['agent'].basic, cat_agent_target),
        'cd_patient_acc': feature_sign_accuracy(ext_cd.roles['patient'].basic, dog_patient_target),
        'dc_agent_whiskers_for': float(ext_dc.roles['agent'].basic[0, FEATURE_INDEX['whiskers']].item()),
        'dc_patient_whiskers_for': float(ext_dc.roles['patient'].basic[0, FEATURE_INDEX['whiskers']].item()),
        'cd_agent_whiskers_for': float(ext_cd.roles['agent'].basic[0, FEATURE_INDEX['whiskers']].item()),
        'cd_patient_whiskers_for': float(ext_cd.roles['patient'].basic[0, FEATURE_INDEX['whiskers']].item()),
        'rec_dog_mse': float((hierarchy.extend(rec_dog_1).basic - world.basic_state('dog', 'rest_before')).square().mean().item()),
        'rec_cat_mse': float((hierarchy.extend(rec_cat_1).basic - world.basic_state('cat', 'rest_before')).square().mean().item()),
        'rec_swap_mse': float((hierarchy.extend(rec_cat_2).basic - world.basic_state('cat', 'rest_before')).square().mean().item()),
    }

    # 1C: Soft-superposition vs Separate arms at batch width B=64 (K=2 and K=4)
    exp1c_k2_opp = compare_separate_vs_superposed(
        world, candidate_verbs=('run', 'sleep'), batch_size=64, width_scale=1
    )
    exp1c_k2_ovl = compare_separate_vs_superposed(
        world, candidate_verbs=('run', 'walk'), batch_size=64, width_scale=1
    )
    exp1c_k4 = compare_separate_vs_superposed(
        world, candidate_verbs=INTRANSITIVE_VERBS, batch_size=64, width_scale=1
    )

    if verbose:
        print('=== Item 1.3 Prototype: First Experiment Results ===')
        print(f"[1A] Held-out 'the unicorn ran':")
        print(f"     shared extend() -> dynamic_acc={exp1a['dynamic_sign_acc']:.3f}, "
              f"intrinsic_acc={exp1a['intrinsic_sign_acc']:.3f}, mse={exp1a['overall_mse']:.4f}, "
              f"horn_for={exp1a['horn_for']:.3f}, gait_for={exp1a['gait_stride_for']:.3f}, fast_for={exp1a['speed_fast_for']:.3f}")
        print(f"     kinds -> horned={exp1a['kind_horned_for']:.3f}, running_event={exp1a['kind_running_for']:.3f}, "
              f"kinds_acc={exp1a['kinds_sign_acc']:.3f}")
        print(f"     nearest-row ablation -> mse={exp1a['nearest_row_mse']:.4f}, "
              f"acc={exp1a['nearest_row_sign_acc']:.3f}, horn={exp1a['nearest_horn_for']:.3f}, fast={exp1a['nearest_speed_fast_for']:.3f}")
        print(f"     inverse extend(run.generate(...)) mse={exp1a['inverse_mse']:.4f} | "
              f"temporal Pi-Not-Sigma verb extension pred={exp1a['temporal_pred']!r}")
        print(f"[1B] Transitive role reversal (held-out dog<->cat):")
        print(f"     dog->cat acc=(agent {exp1b['dc_agent_acc']:.3f}, patient {exp1b['dc_patient_acc']:.3f}) "
              f"whiskers=(agent {exp1b['dc_agent_whiskers_for']:.3f}, patient {exp1b['dc_patient_whiskers_for']:.3f})")
        print(f"     cat->dog acc=(agent {exp1b['cd_agent_acc']:.3f}, patient {exp1b['cd_patient_acc']:.3f}) "
              f"whiskers=(agent {exp1b['cd_agent_whiskers_for']:.3f}, patient {exp1b['cd_patient_whiskers_for']:.3f})")
        print(f"     inverse recovery mse=(dog {exp1b['rec_dog_mse']:.4f}, cat {exp1b['rec_cat_mse']:.4f})")
        for label, r in [('K=2 run/sleep', exp1c_k2_opp), ('K=2 run/walk', exp1c_k2_ovl), ('K=4 all', exp1c_k4)]:
            print(f"[1C {label}, B={r['batch_size']}] "
                  f"bound_agree={r['bound_sign_agree']:.3f} (mae {r['bound_mae']:.4f}), "
                  f"changed_agree={r['changed_sign_agree']:.3f} (mae {r['changed_mae']:.4f}), "
                  f"chooser_agree={r['chooser_agree']:.3f}")
            for arm, name in (('arm1', 'separate'), ('arm2', 'shared')):
                elapsed = r[f'{arm}_time_to_bar_sec']
                steps = r[f'{arm}_steps_to_bar']
                threshold = 'threshold missed' if elapsed is None else f'threshold at {steps} steps ({elapsed:.3f}s)'
                print(f"     {name} {r[f'{arm}_ms_per_step']:.2f} ms/step, {threshold}")
            print(f"     update speedup {r['step_speedup']:.2f}x")

    return {
        'exp1a': exp1a,
        'exp1b': exp1b,
        'exp1c_k2_opp': exp1c_k2_opp,
        'exp1c_k2_ovl': exp1c_k2_ovl,
        'exp1c_k4': exp1c_k4,
    }


# ---------------------------------------------------------------------------
# 1.6 Unified OPERATION + MUX (NP, ADJ, VP, ADV)
# ---------------------------------------------------------------------------

SubspaceOperation = ChartActionVerbOp


def subspace_identity(width: int, *, batch: Tuple[int, ...] = (), device=None) -> torch.Tensor:
    """Zero-chart ``ignoto`` identity element ``cube_chart(0.5) == 0`` for SubspaceOperation."""
    return torch.full((*batch, 2, int(width)), 0.5, dtype=torch.float32, device=device)


def fish_state(world: ConceptualWorld, state: str = 'rest_before') -> torch.Tensor:
    """A legless creature (all 8 quadruped/mammalian intrinsic features LO) in ``state``."""
    if state in INTRANSITIVE_DYNAMIC_STATES:
        dynamic = INTRANSITIVE_DYNAMIC_STATES[state]
    elif state in TRANSITIVE_DYNAMIC_ROLES:
        dynamic = TRANSITIVE_DYNAMIC_ROLES[state]
    else:
        raise KeyError(f'unknown state: {state}')
    return _encode_lanes(dynamic, world.features, world.hi, world.lo)


def fish_kind_state(world: ConceptualWorld, state: str = 'rest_before') -> torch.Tensor:
    active = set()
    if state == 'sleep':
        active.update(('sleeping_event', 'resting_state'))
    elif state == 'calm_before':
        active.add('resting_state')
    elif state == 'run':
        active.update(('running_event', 'active_state'))
    elif state == 'walk':
        active.update(('walking_event', 'active_state'))
    elif state == 'leap':
        active.update(('leaping_event', 'active_state'))
    else:
        active.add('active_state')
    return _encode_lanes(active, world.kinds, world.hi, world.lo)


@dataclass(frozen=True)
class MuxResult:
    """Result of ``PiNotSigmaMux.mux(s_point, t_point)`` combining S and T into basic phenomena."""

    basic: torch.Tensor
    kinds: torch.Tensor
    affordance: torch.Tensor
    s_point: torch.Tensor
    t_point: torch.Tensor


class PiNotSigmaMux(nn.Module):
    """One shared MUX (extend) combining spatial S (NP/ADJ) and temporal T (VP/ADV) via Pi-Not-Sigma."""

    def __init__(self, hierarchy: PiNotSigmaHierarchy, n_temporal: int = 16):
        super().__init__()
        self.hierarchy = hierarchy
        self.n_temporal = int(n_temporal)
        self.temporal_stage = PiNotSigmaStage(
            self.n_temporal, 32, hierarchy.n_features, identity_init=True
        )
        # Small init breaks 0*0 saddle at step 0; centered=(t_signed-e_signed)==0 still guarantees zero delta at e_T
        self.delta_basic_head = nn.Parameter(torch.randn(hierarchy.n_features, 2, hierarchy.n_features) * 0.0625)
        self.delta_kinds_head = nn.Parameter(torch.randn(hierarchy.n_features, 2, hierarchy.n_kinds) * 0.0625)
        self.replace_basic_head = nn.Parameter(torch.zeros(hierarchy.n_features, 2, hierarchy.n_features))
        self.replace_kinds_head = nn.Parameter(torch.zeros(hierarchy.n_features, 2, hierarchy.n_kinds))
        # Joint Pi-Not-Sigma affordance gate reading phenomenal traits (S) and proposed phenomenal changes (T)
        self.affordance_stage = PiNotSigmaStage(
            2 * hierarchy.n_features, 64, 1, identity_init=False
        )

    def _temporal_deltas(
        self, t_point: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        t_lanes = self.temporal_stage(t_point)
        t_signed = NotLayer.difference(t_lanes.transpose(-1, -2))
        e_t = subspace_identity(self.n_temporal, device=t_point.device)
        e_signed = NotLayer.difference(self.temporal_stage(e_t).transpose(-1, -2))
        centered = t_signed - e_signed
        delta_basic = torch.einsum('...m,mlf->...lf', centered, self.delta_basic_head)
        delta_kinds = torch.einsum('...m,mlj->...lj', centered, self.delta_kinds_head)
        replace_basic = torch.sigmoid(torch.einsum('...m,mlf->...lf', centered, self.replace_basic_head) - 4.0)
        replace_kinds = torch.sigmoid(torch.einsum('...m,mlj->...lj', centered, self.replace_kinds_head) - 4.0)
        return delta_basic, delta_kinds, replace_basic, replace_kinds

    def mux(self, s_point: torch.Tensor, t_point: torch.Tensor) -> MuxResult:
        """Combine spatial point ``s_point`` and temporal point ``t_point`` into basic phenomena."""
        base = self.hierarchy.extend(s_point)
        delta_basic, delta_kinds, replace_basic, replace_kinds = self._temporal_deltas(t_point)
        spatial, change = torch.broadcast_tensors(base.basic, cube_unchart(delta_basic))
        affordance = self.affordance_stage(torch.cat((spatial, change), dim=-1)).squeeze(-1)
        compat = affordance[..., :1].unsqueeze(-1)
        # The temporal identity requests no replacement. Scale the gate
        # continuously from zero at identity to full strength at a cube face.
        extent = (t_point - 0.5).abs().amax(dim=(-1, -2), keepdim=True) * 2

        def update(value, delta, replacement):
            edited = cube_chart(value, bounded=False) * (1 - compat * extent * replacement) + compat * delta
            return torch.where(extent == 0, value, cube_unchart(edited))

        return MuxResult(basic=update(base.basic, delta_basic, replace_basic),
                         kinds=update(base.kinds, delta_kinds, replace_kinds),
                         affordance=affordance, s_point=s_point, t_point=t_point)

    def mux_superposed(self, s_point: torch.Tensor, t_points: torch.Tensor) -> MuxResult:
        """Evaluate K temporal candidates over one spatial descent, broadcasting the candidate axis."""
        return self.mux(s_point, t_points)


def train_unified_operation_mux(
    world: ConceptualWorld,
    hierarchy: PiNotSigmaHierarchy,
    *,
    n_temporal: int = 16,
    steps: int = 256,
) -> dict:
    """Train NP, ADJ, VP, ADV as one SubspaceOperation plus one shared PiNotSigmaMux."""
    for p in hierarchy.parameters():
        p.requires_grad_(False)

    D_S = hierarchy.n_concepts
    D_T = int(n_temporal)
    e_S = subspace_identity(D_S)
    e_T = subspace_identity(D_T)

    # 1. NP = OP(e_S)
    np_ops: Dict[str, SubspaceOperation] = {}
    for noun in (*world.noun_names, 'fish'):
        op = SubspaceOperation(D_S)
        target_basic = fish_state(world, 'rest_before') if noun == 'fish' else world.basic_state(noun, 'rest_before')
        with torch.no_grad():
            target_pt, _ = hierarchy.encode(target_basic)
        opt = torch.optim.Adam(op.parameters(), lr=0.03125)
        for _ in range(128):
            pt = op.compose(e_S)
            loss = _chart_mse(pt, target_pt) + 0.015625 * op.sparsity_penalty()
            opt.zero_grad()
            loss.backward()
            opt.step()
        np_ops[noun] = op

    # 2. ADJ(NP): horned adjective trained on non-horse animals (horse -> unicorn held out!)
    horned_adj = SubspaceOperation(D_S)
    adj_nouns = ('dog', 'cat', 'wolf', 'fox', 'deer')
    adj_before_b = torch.stack([world.basic_state(n, 'rest_before') for n in adj_nouns])
    adj_after_b = torch.stack([
        _encode_lanes((*world.nouns[n], 'horn', *INTRANSITIVE_DYNAMIC_STATES['rest_before']),
                      world.features, world.hi, world.lo)
        for n in adj_nouns
    ])
    with torch.no_grad():
        adj_before_pt, _ = hierarchy.encode(adj_before_b)
        adj_after_pt, _ = hierarchy.encode(adj_after_b)
    opt_adj = torch.optim.Adam(horned_adj.parameters(), lr=0.03125)
    for _ in range(steps):
        pred_pt = horned_adj.compose(adj_before_pt)
        pred_ext = hierarchy.extend(pred_pt)
        loss = (
            _chart_mse(pred_pt, adj_after_pt)
            + _chart_mse(pred_ext.basic, adj_after_b)
            + 0.0625 * horned_adj.sparsity_penalty()
        )
        opt_adj.zero_grad()
        loss.backward()
        opt_adj.step()

    # 3. VP = OP(e_T) + PiNotSigmaMux(S, T), holding out unicorn from ALL verbs and fish from leap
    mux = PiNotSigmaMux(hierarchy, n_temporal=D_T)
    vp_ops = nn.ModuleDict({verb: SubspaceOperation(D_T) for verb in INTRANSITIVE_VERBS})
    with torch.no_grad():
        for op in vp_ops.values():
            op.shift.normal_(0.0, 0.25)

    s_list, v_names, tgt_b_list, tgt_k_list, aff_list = [], [], [], [], []
    train_nouns = [n for n in world.noun_names if n != 'unicorn']
    for noun in train_nouns:
        for state in ('rest_before', 'calm_before'):
            s_b = world.basic_state(noun, state)
            with torch.no_grad():
                s_pt, _ = hierarchy.encode(s_b)
            for verb in INTRANSITIVE_VERBS:
                s_list.append(s_pt)
                v_names.append(verb)
                tgt_b_list.append(world.basic_state(noun, verb))
                tgt_k_list.append(world.kind_state(noun, verb))
                aff_list.append(torch.tensor([HI, LO]))
            # Neutral e_T example (no verb applied)
            s_list.append(s_pt)
            v_names.append('__identity__')
            tgt_b_list.append(s_b)
            tgt_k_list.append(world.kind_state(noun, state))
            aff_list.append(torch.tensor([HI, LO]))

    # Fish affordances: fish can sleep, cannot run/walk; fish+leap is held out!
    with torch.no_grad():
        fish_pt, _ = hierarchy.encode(fish_state(world, 'rest_before'))
    # Repeat fish rows (4x) so legless negative/positive affordances have balanced weight
    for _ in range(4):
        s_list.append(fish_pt)
        v_names.append('sleep')
        tgt_b_list.append(fish_state(world, 'sleep'))
        tgt_k_list.append(fish_kind_state(world, 'sleep'))
        aff_list.append(torch.tensor([HI, LO]))
        for bad_verb in ('run', 'walk'):
            s_list.append(fish_pt)
            v_names.append(bad_verb)
            tgt_b_list.append(fish_state(world, 'rest_before'))
            tgt_k_list.append(fish_kind_state(world, 'rest_before'))
            aff_list.append(torch.tensor([LO, HI]))
        s_list.append(fish_pt)
        v_names.append('__identity__')
        tgt_b_list.append(fish_state(world, 'rest_before'))
        tgt_k_list.append(fish_kind_state(world, 'rest_before'))
        aff_list.append(torch.tensor([HI, LO]))

    s_batch = torch.stack(s_list)
    tgt_b_batch = torch.stack(tgt_b_list)
    tgt_k_batch = torch.stack(tgt_k_list)
    aff_batch = torch.stack(aff_list)

    verb_masks = {
        v: torch.tensor([name == v for name in v_names], dtype=torch.bool)
        for v in (*INTRANSITIVE_VERBS, '__identity__')
    }

    opt_mux = torch.optim.Adam(list(mux.parameters()) + list(vp_ops.parameters()), lr=0.03125)
    for _ in range(steps):
        t_batch = torch.empty(len(s_list), 2, D_T)
        t_batch[verb_masks['__identity__']] = e_T
        for verb in INTRANSITIVE_VERBS:
            m = verb_masks[verb]
            t_batch[m] = vp_ops[verb].compose(e_T).expand(int(m.sum()), -1, -1)

        res = mux.mux(s_batch, t_batch)
        loss_b = _chart_mse(res.basic, tgt_b_batch)
        loss_k = _chart_mse(res.kinds, tgt_k_batch)
        loss_aff = _chart_mse(res.affordance, aff_batch)
        loss_sparse = (
            0.00390625 * (
                mux.delta_basic_head.abs().mean()
                + mux.delta_kinds_head.abs().mean()
                + mux.replace_basic_head.abs().mean()
                + mux.replace_kinds_head.abs().mean()
            )
            + 0.0078125 * (mux.affordance_stage.l1_penalty() + mux.temporal_stage.l1_penalty())
            + 0.03125 * sum(op.sparsity_penalty() for op in vp_ops.values()) / len(vp_ops)
        )
        loss = loss_b + 0.5 * loss_k + loss_aff + loss_sparse
        opt_mux.zero_grad()
        loss.backward()
        opt_mux.step()

    # 4. ADV(VP): learned purely inside T (modifying VP before MUX!)
    for p in mux.parameters():
        p.requires_grad_(False)
    for p in vp_ops.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        walk_pt = vp_ops['walk'].compose(e_T)
        run_pt = vp_ops['run'].compose(e_T)

    quickly_adv = SubspaceOperation(D_T)
    slowly_adv = SubspaceOperation(D_T)
    for adv_op, src_pt, dst_pt in (
        (quickly_adv, walk_pt, run_pt),
        (slowly_adv, run_pt, walk_pt),
    ):
        opt_adv = torch.optim.Adam(adv_op.parameters(), lr=0.03125)
        for _ in range(256):
            pred = adv_op.compose(src_pt)
            loss = _chart_mse(pred, dst_pt) + 0.015625 * adv_op.sparsity_penalty()
            opt_adv.zero_grad()
            loss.backward()
            opt_adv.step()

    for p in hierarchy.parameters():
        p.requires_grad_(True)
    for p in mux.parameters():
        p.requires_grad_(True)
    for p in vp_ops.parameters():
        p.requires_grad_(True)

    return {
        'e_S': e_S,
        'e_T': e_T,
        'np_ops': np_ops,
        'adj_ops': {'horned': horned_adj},
        'vp_ops': vp_ops,
        'adv_ops': {'quickly': quickly_adv, 'slowly': slowly_adv},
        'mux': mux,
    }


def run_unified_operation_mux_experiment(
    world: ConceptualWorld | None = None,
    hierarchy: PiNotSigmaHierarchy | None = None,
    *,
    verbose: bool = True,
) -> dict:
    """Evaluate NP, ADJ(NP), VP, ADV(VP), and Pi-Not-Sigma affordance-gated MUX."""
    if world is None:
        world = ConceptualWorld()
    if hierarchy is None:
        hierarchy, _ = train_hierarchy(world, held_out_noun='unicorn', held_out_verbs=INTRANSITIVE_VERBS)

    bundle = train_unified_operation_mux(world, hierarchy)
    e_S, e_T = bundle['e_S'], bundle['e_T']
    mux: PiNotSigmaMux = bundle['mux']
    np_ops = bundle['np_ops']
    horned = bundle['adj_ops']['horned']
    vp_ops = bundle['vp_ops']
    quickly = bundle['adv_ops']['quickly']
    slowly = bundle['adv_ops']['slowly']

    with torch.no_grad():
        horse_pt = np_ops['horse'].compose(e_S)
        unicorn_pt = np_ops['unicorn'].compose(e_S)
        fish_pt = np_ops['fish'].compose(e_S)
        horned_horse_pt = horned.compose(horse_pt)
        recovered_horse_pt = horned.generate(horned_horse_pt)

        run_pt = vp_ops['run'].compose(e_T)
        walk_pt = vp_ops['walk'].compose(e_T)
        sleep_pt = vp_ops['sleep'].compose(e_T)
        leap_pt = vp_ops['leap'].compose(e_T)

        quickly_walk_pt = quickly.compose(walk_pt)
        slowly_run_pt = slowly.compose(run_pt)
        inv_walk_pt = quickly.generate(quickly_walk_pt)
        inv_run_pt = slowly.generate(slowly_run_pt)

        # Held-out extensions
        ext_horned_horse = hierarchy.extend(horned_horse_pt)
        ext_rec_horse = hierarchy.extend(recovered_horse_pt)
        mux_u_qw = mux.mux(unicorn_pt, quickly_walk_pt)
        mux_u_sr = mux.mux(unicorn_pt, slowly_run_pt)
        mux_hh_qw = mux.mux(horned_horse_pt, quickly_walk_pt)

        # Affordance gating checks (fish+leap is completely held out!)
        mux_u_run = mux.mux(unicorn_pt, run_pt)
        mux_f_sleep = mux.mux(fish_pt, sleep_pt)
        mux_f_run = mux.mux(fish_pt, run_pt)
        mux_f_leap = mux.mux(fish_pt, leap_pt)

        # Superposed ADV(VP) check sharing ONE spatial descent
        t_cands = torch.stack((run_pt, slowly_run_pt, sleep_pt), dim=0).unsqueeze(1)  # [3, 1, 2, D_T]
        sup_res = mux.mux_superposed(unicorn_pt.unsqueeze(0), t_cands)

    u_rest = world.basic_state('unicorn', 'rest_before')
    h_rest = world.basic_state('horse', 'rest_before')
    u_run = world.basic_state('unicorn', 'run')
    u_walk = world.basic_state('unicorn', 'walk')

    metrics = {
        'bundle': bundle,
        'adj_horned_horse_acc': feature_sign_accuracy(ext_horned_horse.basic, u_rest),
        'adj_horned_horse_horn': float(ext_horned_horse.basic[0, FEATURE_INDEX['horn']].item()),
        'adj_inverse_horse_acc': feature_sign_accuracy(ext_rec_horse.basic, h_rest),
        'adv_quickly_walk_acc': feature_sign_accuracy(mux_u_qw.basic, u_run),
        'adv_quickly_walk_horn': float(mux_u_qw.basic[0, FEATURE_INDEX['horn']].item()),
        'adv_quickly_walk_fast': float(mux_u_qw.basic[0, FEATURE_INDEX['speed_fast']].item()),
        'adv_slowly_run_acc': feature_sign_accuracy(mux_u_sr.basic, u_walk),
        'adv_slowly_run_horn': float(mux_u_sr.basic[0, FEATURE_INDEX['horn']].item()),
        'adv_slowly_run_mod': float(mux_u_sr.basic[0, FEATURE_INDEX['speed_moderate']].item()),
        'adv_slowly_run_fast': float(mux_u_sr.basic[0, FEATURE_INDEX['speed_fast']].item()),
        'joint_hh_qw_acc': feature_sign_accuracy(mux_hh_qw.basic, u_run),
        'adv_inverse_walk_err': float((inv_walk_pt - walk_pt).abs().max().item()),
        'adv_inverse_run_err': float((inv_run_pt - run_pt).abs().max().item()),
        'aff_unicorn_run': float(mux_u_run.affordance[0].item()),
        'aff_fish_sleep': float(mux_f_sleep.affordance[0].item()),
        'fish_sleep_calm': float(mux_f_sleep.basic[0, FEATURE_INDEX['resting_calm']].item()),
        'aff_fish_run': float(mux_f_run.affordance[0].item()),
        'aff_fish_leap': float(mux_f_leap.affordance[0].item()),
        'fish_leap_gait': float(mux_f_leap.basic[0, FEATURE_INDEX['gait_stride']].item()),
        'sup_max_diff': float((sup_res.basic[:, 0] - torch.stack((
            mux_u_run.basic, mux_u_sr.basic, mux.mux(unicorn_pt, sleep_pt).basic
        ))).abs().max().item()),
    }

    if verbose:
        print(f"[2] Unified OPERATION + MUX (NP, ADJ, VP, ADV):")
        print(f"    ADJ horned(horse) -> acc={metrics['adj_horned_horse_acc']:.3f}, "
              f"horn={metrics['adj_horned_horse_horn']:.3f}, inv_horse_acc={metrics['adj_inverse_horse_acc']:.3f}")
        print(f"    ADV quickly(walk) + unicorn -> acc={metrics['adv_quickly_walk_acc']:.3f}, "
              f"horn={metrics['adv_quickly_walk_horn']:.3f}, fast={metrics['adv_quickly_walk_fast']:.3f}")
        print(f"    ADV slowly(run) + unicorn -> acc={metrics['adv_slowly_run_acc']:.3f}, "
              f"horn={metrics['adv_slowly_run_horn']:.3f}, mod={metrics['adv_slowly_run_mod']:.3f}, "
              f"fast={metrics['adv_slowly_run_fast']:.3f}")
        print(f"    Joint horned(horse) + quickly(walk) -> acc={metrics['joint_hh_qw_acc']:.3f}")
        print(f"    Affordances -> unicorn+run={metrics['aff_unicorn_run']:.3f}, "
              f"fish+sleep={metrics['aff_fish_sleep']:.3f} (calm={metrics['fish_sleep_calm']:.3f}), "
              f"fish+run={metrics['aff_fish_run']:.3f}, held-out fish+leap={metrics['aff_fish_leap']:.3f} "
              f"(gait={metrics['fish_leap_gait']:.3f})")
        print(f"    Superposed ADV(VP) max diff={metrics['sup_max_diff']:.2e}")

    return metrics


if __name__ == '__main__':
    exp1 = run_first_experiment(verbose=True)
    run_unified_operation_mux_experiment(verbose=True)
