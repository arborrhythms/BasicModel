"""Owned grammatical meaning values and explicit physical-layout adapters.

This module owns no memory, executor, or learned parameters. Integer references
are addresses beside semantic payloads, never numeric features of those payloads.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from functools import lru_cache
from dataclasses import dataclass, field, replace
from collections.abc import Mapping
import math
from typing import Any

import torch

from BreakPacket import current as open_packet
from torch.nn import functional as F






@dataclass(frozen=True)
class ClosingImage:
    """An attenuated view beside raw identity, prior and two residual signs."""
    observed: torch.Tensor
    conceived: torch.Tensor
    image: torch.Tensor
    concept_width: int
    gain: object = None
    expected: object = None
    excess: object = None
    omission: object = None
    identities: object = None
    row_expected: object = None

    @classmethod
    def form(cls, observed, estimate, confidence, *, prediction=None, occupied=None, identities=None, withheld=None, lanes=None, activation=None, epsilon=1e-6,
             saturation='clip', gain=0., object_mask=None):
        from Expectation import gain_field, symbol_activations, match_symbols
        raw = observed.detach().clone()
        if prediction is None:
            if estimate is not None:
                raise ValueError('closing estimates require an explicit symbol-bank prediction')
            return cls(raw, raw.clone(), torch.zeros_like(raw), raw.shape[-1],
                       raw.new_ones(raw.shape[0]))
        keys = prediction.symbol_keys.to(raw)
        occupied = raw.abs().sum(-1)>0 if occupied is None else occupied
        activation = (symbol_activations(keys[None], raw[None], occupied[None],
                                       None if lanes is None else lanes[None], identities=None if identities is None else identities[None],
                                       bank_ids=prediction.symbol_ids, key_orders=prediction.symbol_orders,
                                       key_valid=None if getattr(prediction, 'key_valid', None) is None else prediction.key_valid[None])[0]
                      if activation is None else activation.detach().to(raw))
        if activation.shape != (len(keys), 2):
            raise ValueError('retained activation target must align with its prior bank')
        expected = prediction.symbol_logits.detach().to(raw).sigmoid()
        prior_withheld = withheld_symbols(prediction, prediction)
        if prior_withheld is not None:
            expected = expected * (1.-prior_withheld[:, None])
        indices, matched = match_symbols(keys[None], raw[None],
            identities=None if identities is None else identities[None], bank_ids=prediction.symbol_ids,
            key_orders=prediction.symbol_orders,
            key_valid=None if getattr(prediction, 'key_valid', None) is None else prediction.key_valid[None])
        indices, matched = indices[0], matched[0]
        exempt = (torch.zeros(len(keys), device=raw.device, dtype=raw.dtype)
                  if prior_withheld is None else prior_withheld.to(raw).clone())
        role_exempt = object_mask
        if role_exempt is not None:
            exempt.scatter_reduce_(0, indices, role_exempt.to(raw)*matched, reduce='amax')
        if withheld is not None:
            exempt = torch.maximum(exempt, withheld.to(exempt))
        suppressed = exempt.new_zeros(exempt.shape) if prior_withheld is None else prior_withheld.to(exempt)
        if withheld is not None:
            suppressed = torch.maximum(suppressed, withheld.to(suppressed))
        confidence = torch.as_tensor(confidence, device=raw.device, dtype=raw.dtype)
        if confidence.shape != (len(keys),):
            raise ValueError('closing confidence must align with native symbol identities')
        field = gain_field(activation, expected, strength=gain, confidence=confidence,
            exempt=exempt, withheld=suppressed, epsilon=epsilon, saturation=saturation)
        applied = torch.where(matched & occupied, field.gain[indices], 1.)
        content = raw*applied[:, None]
        return cls(raw, content, content-raw, raw.shape[-1], applied,
                   field.expected, field.excess, field.omission, prediction.symbol_ids)

    def restore(self):
        # At gain 1 a confirmed identity may have zero content. Its retained
        # observation, never division by gain, makes restoration lossless.
        return self.observed.clone()

    def awareness(self):
        return dict(observation=self.observed, content=self.conceived,
                    expectation=self.expected, row_expectation=self.row_expected,
                    identities=self.identities)




def require_sentence_tensor(condition, message, error=ValueError, *, streams=False):
    """Check on the stream during a sentence, and report bad external inputs before use.

    Inside a brick the result goes to its break packet. With ``streams`` the
    first dimension of ``condition`` is the batch's streams, and only the
    streams that fail are left out of what the brick commits."""
    packet = None if torch.compiler.is_compiling() else open_packet()
    if packet is not None:
        packet.require(condition, message, error, streams=streams)
        return
    if condition.ndim:
        condition = condition.all()
    if (condition.device.type != 'cpu' and not torch.compiler.is_compiling()
            and _owned_metadata.get() is None):
        # Eager admission and checkpoint migration can still recover from a
        # malformed input before changing storage or scheduling more work.
        if not bool(condition):
            raise error(message)
        return
    try:
        torch._assert_async(condition, message)
    except RuntimeError as exc:
        if condition.device.type != 'cpu' or str(exc) != message:
            raise
        raise error(message) from exc


def canonical_role_payload(payload, depth, layout, role_mask=None, *, concept_dim=None):
    """Return infix NP1/VP/NP2 roles and their explicit occupancy mask.

    STM is newest first: three roles map by [1, 2, 0], two by [1, 0].
    ``role_mask`` is already in canonical order, not physical STM order.
    Only unoccupied padding may be non-finite; it has no semantic value.
    """
    value, occupied = _role_layout(payload, depth, layout, role_mask, concept_dim)
    value = torch.where(occupied[:, None], value, torch.zeros_like(value))
    require_sentence_tensor(torch.isfinite(value).all(), "non-finite occupied meaning role", FloatingPointError)
    return value, occupied


@lru_cache(maxsize=32)
def _role_mask_template(flags, device):
    with torch.inference_mode(False):
        return torch.tensor(flags, device=device, dtype=torch.bool)


def _role_layout(payload, depth, layout, role_mask, concept_dim=None):
    """Reorder and pad the supplied roles before validating their occupied values."""
    if layout not in ("stm", "infix"):
        raise ValueError("meaning layout must be stm or infix")
    if not torch.is_tensor(payload) or payload.ndim != 2 or payload.shape[-1] < 1:
        raise ValueError("meaning payload must have shape [slots, concept_dim]")
    if concept_dim is not None and payload.shape[-1] != int(concept_dim):
        raise ValueError("meaning payload must have shape [slots, concept_dim]")
    depth = int(depth)
    if not 1 <= depth <= 3 or depth > payload.shape[0]:
        raise ValueError("local meaning depth must be 1, 2 or 3")
    value = payload[:depth]
    if not value.is_floating_point():
        value = value.float()
    if layout == "stm":
        value = value[[1, 2, 0]] if depth == 3 else value.flip(0)
    if depth < 3:
        value = F.pad(value, (0, 0, 0, 3 - depth))
    if role_mask is None:
        occupied = torch.arange(3, device=value.device) < depth
        if not torch.compiler.is_compiling():
            occupied._role_mask_host = (depth >= 1, depth >= 2, depth >= 3)
    else:
        if not torch.is_tensor(role_mask) and hasattr(role_mask, "__len__") and len(role_mask) == 3:
            host_flags = tuple(bool(x) for x in role_mask)
        elif torch.is_tensor(role_mask) and not torch.compiler.is_compiling():
            cached_flags = getattr(role_mask, "_role_mask_host", None)
            host_flags = cached_flags if isinstance(cached_flags, tuple) and len(cached_flags) == 3 else None
            # Only read an uncached caller mask once. Carry flags on the
            # owned clone so from_payload, replace and detach reuse them.
            if host_flags is None and role_mask.device.type == "cpu" and role_mask.shape == (3,):
                host_flags = tuple(bool(x) for x in role_mask.tolist())
        else:
            host_flags = None
        if torch.is_tensor(role_mask):
            occupied = role_mask.to(device=value.device, dtype=torch.bool).clone()
        elif host_flags is not None and not torch.compiler.is_compiling():
            occupied = _role_mask_template(host_flags, value.device).clone()
        else:
            occupied = torch.as_tensor(role_mask, device=value.device, dtype=torch.bool).clone()
        if host_flags is not None and not torch.compiler.is_compiling():
            occupied._role_mask_host = host_flags
        if occupied.shape != (3,):
            raise ValueError("canonical role mask must have shape [3]")
        if depth < 3:
            if host_flags is not None:
                if any(host_flags[depth:]):
                    raise ValueError("occupied role has no supplied payload")
            else:
                require_sentence_tensor(~occupied[depth:].any(), "occupied role has no supplied payload")
    return value, occupied


def _freeze_metadata(value):
    """Own semantic addresses/scope without tensors or mutable containers."""
    # Native references already consist mostly of built-in tuples and
    # scalars. Avoid Mapping's ABC checks and one generator frame per tuple
    # on that path. Subclasses retain the original dispatch order below.
    if value is None:
        return value
    kind = type(value)
    if kind is str or kind is bool or kind is int:
        return value
    if kind is tuple:
        known = _owned_metadata.get()
        if not value or (known is not None and known.get(id(value)) is value):
            return value
        if all(x is None or type(x) in (str, bool, int) for x in value):
            return value
        return tuple(map(_freeze_metadata, value))
    if kind is list:
        return tuple(map(_freeze_metadata, value))
    if kind is dict:
        for key in value:
            if type(key) is not str and not isinstance(key, str):
                raise TypeError("semantic metadata mapping keys must be strings")
        return tuple((key, _freeze_metadata(item)) for key, item in sorted(value.items()))
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("semantic metadata mapping keys must be strings")
        return tuple((key, _freeze_metadata(item)) for key, item in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError("semantic metadata must contain finite scalar values or typed references")


_owned_metadata = ContextVar('owned_meaning_metadata', default=None)


@contextmanager
def share_meaning_metadata():
    token = _owned_metadata.set({})
    try:
        yield
    finally:
        _owned_metadata.reset(token)


def expire_meaning_metadata():
    known = _owned_metadata.get()
    if known is not None:
        known.clear()


def frozen_metadata(value):
    """An exact tuple already returned by validation during this sentence."""
    known = _owned_metadata.get()
    return value is not None and known is not None and known.get(id(value)) is value


def _owned_tuple(value):
    if type(value) is tuple and (not value or frozen_metadata(value)):
        return value
    frozen = _freeze_metadata(value)
    known = _owned_metadata.get()
    if known is not None and type(frozen) is tuple and frozen:
        # Keeping the output alive also prevents address reuse. Mutable
        # inputs are always validated again on their next presentation.
        known[id(frozen)] = frozen
    return frozen


@dataclass(frozen=True, eq=False)
class ConceptualMeaning:
    """One full-width grammatical description; occurrence ownership is external.

    Cloning owns tensors without detaching the current computation. Durable
    stores detach on write. A fact's evidential
    degree and source belong to its stored occurrence, not the concept vector.
    """
    roles: torch.Tensor = field(repr=False)
    role_mask: torch.Tensor = field(repr=False)
    polarity: bool = True
    role_refs: tuple = (None, None, None)
    bindings: Any = ()
    scope: Any = ()
    constituents: tuple = field(default=(), repr=False)
    sentence_kind: str | None = None
    # An invocation's operator extension is not a durable row sidecar.
    extension: tuple = field(default=(), repr=False, compare=False)
    _evidence_pair_t: Any = field(default=None, repr=False, compare=False)
    _source_evidence_t: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not torch.is_tensor(self.roles) or self.roles.ndim != 2 or self.roles.shape[0] != 3:
            raise ValueError("canonical meaning roles must have shape [3, concept_dim]")
        # _role_layout already owns the canonical mask and its host
        # flags. Re-reading the input here doubles every thought transfer.
        roles, mask = _role_layout(self.roles, 3, "infix", self.role_mask)
        host_flags = None if torch.compiler.is_compiling() else getattr(mask, "_role_mask_host", None)
        roles = torch.where(mask[:, None], roles, torch.zeros_like(roles))
        require_sentence_tensor(torch.isfinite(roles).all(), "non-finite occupied meaning role", FloatingPointError)
        if host_flags is not None:
            if not any(host_flags):
                raise ValueError("a conceptual meaning requires an occupied role")
        else:
            require_sentence_tensor(mask.any(), "a conceptual meaning requires an occupied role")
        if self.sentence_kind not in (None, 'idea', 'relation'):
            raise ValueError('sentence kind must be idea, relation or unspecified')
        refs = _owned_tuple(self.role_refs)
        if not isinstance(refs, tuple) or len(refs) != 3:
            raise ValueError("role references must contain three canonical entries")
        for index, ref in enumerate(refs):
            if ref is not None:
                if host_flags is not None:
                    if not host_flags[index]:
                        raise ValueError("an absent role cannot carry a semantic reference")
                else:
                    require_sentence_tensor(mask[index], "an absent role cannot carry a semantic reference")
        object.__setattr__(self, "roles", roles)
        object.__setattr__(self, "role_mask", mask)
        object.__setattr__(self, "polarity", bool(self.polarity))
        object.__setattr__(self, "role_refs", refs)
        object.__setattr__(self, "bindings", _owned_tuple(() if self.bindings is None else self.bindings))
        object.__setattr__(self, "scope", _owned_tuple(() if self.scope is None else self.scope))
        children = tuple(self.constituents)
        if any(not isinstance(child, ConceptualMeaning)
               or child.roles.shape[-1] != roles.shape[-1] for child in children):
            raise ValueError("constituents must be complete meanings of the same width")
        object.__setattr__(self, "constituents", children)
        object.__setattr__(self, "_role_mask_host", host_flags)
        object.__setattr__(self, "_open_slots_default", None)

    def role_mask_flags(self) -> tuple[bool, bool, bool]:
        """Cached host boolean occupancy flags for the three canonical roles."""
        flags = self.__dict__.get("_role_mask_host")
        if flags is None:
            cached = getattr(self.role_mask, "_role_mask_host", None)
            if isinstance(cached, tuple) and len(cached) == 3:
                flags = cached
            else:
                flags = tuple(bool(x) for x in self.role_mask.tolist())
                if not torch.compiler.is_compiling():
                    self.role_mask._role_mask_host = flags
            object.__setattr__(self, "_role_mask_host", flags)
        return flags

    def annotated(self, *, bindings=None, extension=..., _evidence_pair_t=..., _source_evidence_t=...):
        """Attach closing metadata to the same, already formed numerical operands."""
        if _owned_metadata.get() is not None:
            result = copy(self)
        else:
            result = replace(self)
            if "_role_mask_host" in self.__dict__:
                object.__setattr__(result, "_role_mask_host", self.__dict__["_role_mask_host"])
            if "_open_slots_default" in self.__dict__:
                object.__setattr__(result, "_open_slots_default", self.__dict__["_open_slots_default"])
        if bindings is not None:
            object.__setattr__(result, 'bindings', _owned_tuple(bindings))
            object.__setattr__(result, '_open_slots_default', None)
        if extension is not ...:
            object.__setattr__(result, 'extension', extension)
        if _evidence_pair_t is not ...:
            object.__setattr__(result, '_evidence_pair_t', _evidence_pair_t)
            result.__dict__.pop('_evidence_pair_host', None)
        if _source_evidence_t is not ...:
            object.__setattr__(result, '_source_evidence_t', _source_evidence_t)
            result.__dict__.pop('_source_evidence_host', None)
        return result

    def snapshot(self):
        """Give a published reader independent storage for the established operands."""
        if _owned_metadata.get() is None:
            result = replace(self)
            if "_role_mask_host" in self.__dict__:
                object.__setattr__(result, "_role_mask_host", self.__dict__["_role_mask_host"])
            if "_open_slots_default" in self.__dict__:
                object.__setattr__(result, "_open_slots_default", self.__dict__["_open_slots_default"])
            return result
        result = copy(self)
        object.__setattr__(result, 'roles', self.roles.clone())
        cloned_mask = self.role_mask.clone()
        host_flags = self.__dict__.get("_role_mask_host")
        if host_flags is not None and not torch.compiler.is_compiling():
            cloned_mask._role_mask_host = host_flags
            object.__setattr__(result, '_role_mask_host', host_flags)
        object.__setattr__(result, 'role_mask', cloned_mask)
        return result

    @classmethod
    def from_payload(cls, payload, *, depth, layout, role_mask=None, **metadata):
        roles, occupied = _role_layout(payload, depth, layout, role_mask)
        result = cls(roles, occupied, **metadata)
        if role_mask is None:
            object.__setattr__(result, "_role_mask_host", tuple(i < int(depth) for i in range(3)))
        return result

    @classmethod
    def from_description(cls, value, **metadata):
        """Explicit legacy interface: a vector is NP1; a matrix is infix.

        Never flatten multiple roles or batches into an apparent unary concept.
        Callers holding physical STM must use ``from_payload(layout='stm')``.
        """
        if isinstance(value, cls):
            if not metadata:
                return value
            out = replace(value, **metadata)
            if '_role_mask_host' in value.__dict__ and 'role_mask' not in metadata:
                object.__setattr__(out, '_role_mask_host', value.__dict__['_role_mask_host'])
            return out
        payload = value if torch.is_tensor(value) else torch.as_tensor(value, dtype=torch.float32)
        if payload.ndim == 1:
            payload = payload[None]
        if payload.ndim != 2 or not 1 <= payload.shape[0] <= 3:
            raise ValueError("description must be a concept vector or 1–3 infix roles")
        return cls.from_payload(payload, depth=payload.shape[0], layout="infix", **metadata)

    @property
    def has_context(self):
        return bool(self.bindings or self.scope or any(ref is not None for ref in self.role_refs))

    def metadata(self):
        """Tensor-free checkpoint metadata; roles remain in the existing store."""
        return {"polarity": self.polarity,
                "role_refs": self.role_refs, "bindings": self.bindings, "scope": self.scope,
                "sentence_kind": self.sentence_kind}

    def detached(self):
        from SentenceBoundary import detached
        ev_t = self._evidence_pair_t
        src_t = self._source_evidence_t
        out = type(self)(
            self.roles.detach(), self.role_mask, **self.metadata(),
            constituents=tuple(child.detached() for child in self.constituents),
            extension=detached(self.extension),
            _evidence_pair_t=None if ev_t is None else ev_t.detach(),
            _source_evidence_t=None if src_t is None else src_t.detach(),
        )
        host_flags = self.__dict__.get("_role_mask_host")
        if host_flags is not None:
            object.__setattr__(out, "_role_mask_host", host_flags)
        return out


def symbol_identities(meaning):
    """Typed native handles beside an observation; absent handles stay unknown."""
    named = dict(meaning.bindings).get('_symbol_handles')
    if named is None:
        named = [ref[1] if isinstance(ref, tuple) and len(ref)==2 and ref[0]=='sym' else -1
                 for ref in meaning.role_refs]
    return torch.tensor(named, device=meaning.roles.device, dtype=torch.long)






def withheld_symbols(meaning, prediction):
    """A non modifier's explicit retained identity has no prior at this level."""
    marks = dict(meaning.bindings).get('_withheld_symbols', ())
    keys = prediction.symbol_keys
    if keys is None:
        return None
    mask = torch.zeros(len(keys), device=keys.device, dtype=keys.dtype)
    if marks:
        values = keys.new_tensor([point for _identity, point in marks])
        ids = prediction.symbol_ids
        marked_ids = ids.new_tensor([identity for identity, _point in marks])
        handles = (ids[:,None] == marked_ids[None]) & (ids[:,None] != -1) & (marked_ids[None] != -1)
        distances = torch.cdist(keys, values, compute_mode='donot_use_mm_for_euclid_dist')
        exact = distances <= 1e-5
        valid = getattr(prediction, 'key_valid', None)
        if valid is not None:
            exact &= valid[:,None]
        mask = (handles | exact).any(-1).to(keys)
    return mask
