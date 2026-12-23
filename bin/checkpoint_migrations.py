"""Versioned, side-effect-free checkpoint migrations.

The checkpoint loader deliberately keeps migration policy out of the model
graph.  Functions in this module operate on ordinary mappings and optimizer
objects; they never write the source artifact and never mutate tensors.

Schema 2 establishes the forward-path ownership rule that WholeSpace contains
only analytic whole-properties.  Pre-schema checkpoints used the terminal
WholeSpace ``what`` Codebook as a concept/symbol inventory and also carried a
second, concept-sized ``analysis_store``.  Those tensors cannot be prefix-
loaded into the property basis: even rows whose shapes happen to match have a
different meaning.  The migration therefore omits them so the model's
deterministic property initialization survives ``load_state_dict``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Iterable, Mapping


CHECKPOINT_SCHEMA_KEY = "checkpoint_schema"
CHECKPOINT_SCHEMA_VERSION = 2
WHOLESPACE_ROLE = "property_basis"
LEGACY_WHOLE_STRUCTURE_KEY = "legacy_whole_structure"
OPTIMIZER_PARAM_NAMES_KEY = "optimizer_param_names"


# Exact module boundaries matter here.  In particular,
# ``wholeSpaces.N.conceptualSpace.*`` is a historical registered alias of a
# ConceptualSpace and must remain checkpoint material.
_WHOLE_DENSE_RE = re.compile(
    r"^(?:wholeSpaces\.\d+|wholeSpace|body_stages\.\d+\.ws)"
    r"(?:\._owned_bases\.what|\.subspace\.what|\.what|\.analysis_store)"
    r"(?:\.|$)"
)
_WHOLE_PARAMETER_RE = re.compile(
    r"^(?:wholeSpaces\.\d+|wholeSpace|body_stages\.\d+\.ws)"
    r"(?:\._owned_bases\.what|\.subspace\.what|\.what|\.analysis_store)"
    r"\.W$"
)
_CANONICAL_WHOLE_PARAMETER_RE = re.compile(
    r"^(wholeSpaces\.\d+)"
    r"(\._owned_bases\.what|\.subspace\.what|\.what|\.analysis_store)"
    r"\.W$"
)

# Before aligned ConceptualSpace folds shared one dictionary, every stage
# registered its own similarity Codebook twice: once below ``layers.K`` (the
# canonical ``named_parameters`` path) and once as ``similarity_codebook`` (a
# state-dict alias).  The optimizer saw only the canonical ``layers.K.W``
# Parameter.  Keep the layer index generic because optional parameter-free
# layers can move the Codebook within the ModuleList.
_CANONICAL_CONCEPT_PARAMETER_RE = re.compile(
    r"^(conceptualSpaces\.(\d+))\.layers\.(\d+)\.W$"
)

# The boundary-growth implementation made the radix PartSpace table an
# explicit optimizer Parameter.  Manifest-less checkpoints predate that
# enlistment: they contain the registered tensor in ``state_dict`` but it was
# absent from the optimizer's parameter group.  A checkpoint produced after
# enlistment always carries a name manifest, so excluding it is specific to
# this legacy-inference path.
_PRE_MANIFEST_UNOPTIMIZED_PARAMETERS = frozenset({
    "perceptualSpace._owned_bases.what.W",
})


def is_legacy_wholespace_dense_key(name: str) -> bool:
    """Return whether *name* belongs to the retired WS dense inventories."""

    return bool(_WHOLE_DENSE_RE.match(str(name)))


def is_reset_wholespace_parameter(name: str) -> bool:
    """Return whether optimizer moments for *name* must start fresh."""

    return bool(_WHOLE_PARAMETER_RE.match(str(name)))


def _tensor_nbytes(value: Any) -> int:
    numel = getattr(value, "numel", None)
    element_size = getattr(value, "element_size", None)
    if not callable(numel) or not callable(element_size):
        return 0
    try:
        return int(numel()) * int(element_size())
    except (TypeError, ValueError, RuntimeError):
        return 0


def _shape(value: Any) -> tuple[int, ...] | None:
    shape = getattr(value, "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(v) for v in shape)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class CheckpointMigrationDiagnostics:
    """Auditable summary of a schema migration."""

    source_version: int
    target_version: int
    dropped_state_keys: tuple[str, ...] = ()
    dropped_state_bytes: int = 0
    dropped_structure_fields: tuple[str, ...] = ()
    whole_copy: int | None = None
    whole_copies: int = 0
    rebuilt_parameters: tuple[str, ...] = ()
    migrated_addresses: int = 0
    merged_property_rows: tuple[int, ...] = ()

    @property
    def migrated(self) -> bool:
        return self.source_version != self.target_version or bool(
            self.dropped_state_keys or self.dropped_structure_fields or self.whole_copies)

    def messages(self) -> tuple[str, ...]:
        lines = []
        if self.whole_copies:
            lines.append(f"checkpoint retained WholeSpace copy {self.whole_copy} of "
                         f"{self.whole_copies}, merged copy 0's property extras, and "
                         f"migrated {self.migrated_addresses} persisted addresses")
        if self.merged_property_rows:
            lines.append(f"checkpoint merged copy 0's split property rows: {self.merged_property_rows}")
        if self.rebuilt_parameters:
            lines.append("checkpoint rebuilt candidate attention for one WholeSpace: "
                         + ", ".join(self.rebuilt_parameters))
        if self.dropped_state_keys:
            mib = self.dropped_state_bytes / (1024.0 * 1024.0)
            lines.append(
                "checkpoint schema migration reset "
                f"{len(self.dropped_state_keys)} obsolete WholeSpace dense "
                f"tensor(s) ({mib:.1f} MiB); live property rows retain "
                "deterministic initialization"
            )
        if self.dropped_structure_fields:
            lines.append(
                "checkpoint schema migration dropped legacy WholeSpace word/META "
                "structure (§11.4): "
                + ", ".join(self.dropped_structure_fields)
            )
        return tuple(lines)


@dataclass(frozen=True)
class CheckpointMigrationResult:
    """Migrated mapping plus metadata needed for optimizer restoration."""

    checkpoint: Mapping[str, Any]
    diagnostics: CheckpointMigrationDiagnostics
    legacy_state_shapes: Mapping[str, tuple[int, ...]]

    @property
    def migrated(self) -> bool:
        return self.diagnostics.migrated


def checkpoint_schema() -> dict[str, Any]:
    """Return a fresh schema-2 marker suitable for a saved bundle."""

    return {
        "version": CHECKPOINT_SCHEMA_VERSION,
        "whole_space_role": WHOLESPACE_ROLE,
    }


def stamp_checkpoint_schema(
    checkpoint: Mapping[str, Any],
    *,
    optimizer_param_names: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a shallow-stamped bundle without modifying *checkpoint*."""

    out = dict(checkpoint)
    out[CHECKPOINT_SCHEMA_KEY] = checkpoint_schema()
    if optimizer_param_names is not None:
        out[OPTIMIZER_PARAM_NAMES_KEY] = optimizer_param_names
    return out


def _source_schema_version(checkpoint: Mapping[str, Any]) -> int:
    marker = checkpoint.get(CHECKPOINT_SCHEMA_KEY)
    if not isinstance(marker, Mapping):
        return 1
    try:
        return int(marker.get("version", 1) or 1)
    except (TypeError, ValueError):
        raise ValueError(
            f"invalid {CHECKPOINT_SCHEMA_KEY}.version: "
            f"{marker.get('version')!r}"
        )


def _drop_legacy_whole_structure(out: dict[str, Any]) -> tuple[str, ...]:
    """Discard retired WholeSpace word/META sidecars, including old quarantine."""
    fields = []
    if LEGACY_WHOLE_STRUCTURE_KEY in out:
        out.pop(LEGACY_WHOLE_STRUCTURE_KEY)
        fields.append(LEGACY_WHOLE_STRUCTURE_KEY)
    vocab = out.get('vocab_extras')
    if isinstance(vocab, Mapping):
        clean = dict(vocab)
        for key in ('well_known_atoms', 'ws_taxonomy_extras'):
            if key in clean:
                clean.pop(key)
                fields.append('vocab_extras.' + key)
        out['vocab_extras'] = clean
    structural = out.get('structural_extras')
    if isinstance(structural, Mapping):
        clean = dict(structural)
        if 'whole_spaces' in clean:
            clean.pop('whole_spaces')
            fields.append('structural_extras.whole_spaces')
        out['structural_extras'] = clean
    return tuple(fields)


def _warn_whole_migration(diagnostics):
    if diagnostics.dropped_state_keys or diagnostics.dropped_structure_fields:
        import warnings
        warnings.warn('Dropping retired WholeSpace word and META rows; '
                      'properties retain their a-priori examples (two-truths §11.4).',
                      UserWarning, stacklevel=3)


def _migrate_whole_addresses(checkpoint, slices, copies, percept_width):
    """Move persisted location bands; concept IDs and occurrence keys do not move."""
    import torch
    from Spaces import WhereEncoding, unsigned_phase, signed_phase
    from architecture import POINT_WIRES, WHERE_WIRES, WHEN_WIRES, WHERE_AXES
    W, P, band = WHERE_WIRES, POINT_WIRES, WHERE_WIRES + WHEN_WIRES
    start, end = slices['wholes']
    width = end - start
    delta = (copies - 1) * width
    if not delta:
        return checkpoint, 0
    old_end = end + delta
    capacity = max(hi for lo, hi in slices.values())
    old = WhereEncoding(nWhere=P, nWhen=WHEN_WIRES, axes=WHERE_AXES, places=1).set_capacity(capacity + delta)
    new = WhereEncoding(nWhere=P, nWhen=WHEN_WIRES, axes=WHERE_AXES, places=1).set_capacity(capacity)
    changed = 0

    def address(ids):
        in_wholes = (ids >= start) & (ids < old_end)
        return torch.where(in_wholes, start + (ids - start).remainder(width),
                           torch.where(ids >= old_end, ids - delta, ids))

    def bands(value):
        nonlocal changed
        if value.numel() == 0:
            return value
        if value.shape[-1] == W:
            return torch.cat((bands(value[..., :P]), bands(value[..., P:])), -1)
        # Zero/empty bands and numerical content are not registry locations.
        finite = torch.isfinite(value).all(-1)
        safe = torch.where(finite[..., None], value, 0.)
        centered = checkpoint.get('coordinate_encoding') != 1
        # The ranges moved are lines: a place (address, 0, 0).
        places = old.decode_place(unsigned_phase(safe) if centered else safe)
        indices = places[..., 0]
        encoded = old.encode_place(old.point(indices)).to(value)
        if centered:
            encoded = signed_phase(encoded)
        located = finite & (indices >= 0) & (indices < capacity + delta) & (places[..., 1:] == 0).all(-1)
        located &= torch.isclose(value, encoded, rtol=0, atol=2e-5).all(-1)
        moved = address(indices)
        rewritten = new.encode_place(new.point(moved)).to(value)
        if centered:
            rewritten = signed_phase(rewritten)
        changed += int((located & (value != rewritten).any(-1)).sum())
        return torch.where(located[..., None], rewritten, value)

    state = checkpoint['state_dict']
    layouts = {key[:-len('percept_layout')]: int(value) for key, value in state.items()
               if key.endswith('.percept_layout')}
    migrated = dict(state)
    for key, value in state.items():
        if not torch.is_tensor(value) or not value.is_floating_point() or value.ndim == 0:
            continue
        if key.endswith('.percept') and value.shape[-1] == band:
            migrated[key] = torch.cat((bands(value[..., :W]), value[..., W:]), -1)
        for prefix, layout in layouts.items():
            if layout >= band and key in (prefix+'slots', prefix+'addressing.recurrence_codes'):
                migrated[key] = torch.cat((value[..., :layout-band],
                    bands(value[..., layout-band:layout-WHEN_WIRES]), value[..., layout-WHEN_WIRES:]), -1)
    out = dict(checkpoint)
    out['state_dict'] = migrated

    def visit(value, name=''):
        nonlocal changed
        if torch.is_tensor(value):
            if value.ndim == 0:
                return value
            if name in ('where', 'percept_where', 'symbol_where', '_live_where'):
                if value.shape[-1] == W and value.is_floating_point():
                    return bands(value)
                if value.shape[-1] == 2 and not value.is_floating_point():
                    first = address(value[..., 0])
                    changed += int((first != value[..., 0]).sum())
                    return torch.stack((first, first + value[..., 1] - value[..., 0]), -1)
            if name == 'percept' and value.shape[-1] == band and value.is_floating_point():
                return torch.cat((bands(value[..., :W]), value[..., W:]), -1)
            if (percept_width is not None and percept_width >= band
                    and value.shape[-1] >= percept_width and value.is_floating_point()
                    and name in ('value', 'values', 'before', 'after', 'basis', 'slots',
                                 'codes', 'buffer', '_live_buffer', 'recurrence_codes',
                                 '_stm_end_states', '_inter_context', '_inter_context_lanes',
                                 '_inter_last_meaning')):
                at = percept_width - band
                return torch.cat((value[..., :at], bands(value[..., at:at+W]), value[..., at+W:]), -1)
            return value
        if isinstance(value, dict):
            # MTM v8-v10 serializes timeline values and event operands as
            # tuples. Their position, rather than a dictionary field name,
            # identifies the native value; occurrence/verb keys stay intact.
            if value.get('version') in (8, 9, 10, 11) and 'entries' in value and 'candidate_counter' in value:
                result = dict(value)
                entries = []
                for entry in value['entries']:
                    item = visit({key: member for key, member in entry.items() if key != 'timelines'})
                    timelines = []
                    for events, current in entry['timelines']:
                        migrated_events = []
                        for event in events:
                            event = list(event)
                            for index in (4, 5, 7, 10):
                                event[index] = visit(event[index], 'value')
                            if len(event) > 11:
                                event[11] = visit(event[11], 'value')
                            event[8] = tuple(visit(modifier, 'value') for modifier in event[8])
                            migrated_events.append(tuple(event))
                        timelines.append((tuple(migrated_events), visit(current, 'value')))
                    item['timelines'] = tuple(timelines)
                    entries.append(item)
                result['entries'] = tuple(entries)
                return result
            return {key: visit(item, str(key)) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(visit(item, name) for item in value)
        from collections import deque
        if isinstance(value, deque):
            return deque((visit(item, name) for item in value), maxlen=value.maxlen)
        from dataclasses import fields, is_dataclass, replace
        if is_dataclass(value) and not isinstance(value, type):
            return replace(value, **{field.name: visit(getattr(value, field.name), field.name)
                                      for field in fields(value)})
        return value
    for key in ('vocab_extras', 'structural_extras', 'training_state'):
        if key in out:
            out[key] = visit(out[key])
    return out, changed


def _one_wholespace(checkpoint, live, *, where_slices, percept_width, bundle):
    """Retain the sole changed property inventory from the former stage copies."""
    import copy
    import torch
    state = checkpoint['state_dict'] if bundle else checkpoint
    member = '_owned_bases.what.primitive_properties.members'
    observed = '_owned_bases.what.primitive_properties.observed'
    copies = sorted({int(match[1]) for key in state
                     if (match := re.fullmatch(r'wholeSpaces\.(\d+)\.' + re.escape(member), key))})
    if not copies or live is None or 'wholeSpace.' + member not in live:
        return checkpoint, {}
    initial = {suffix: live['wholeSpace.' + suffix].detach().cpu()
               for suffix in (member, observed)}
    entries = (checkpoint.get('structural_extras') or {}).get('whole_properties', {}) if bundle else {}
    first = entries.get(0, entries.get('0', {}))
    used = first.get('attributes', {}).get('_property_rows_used', ())
    # A split occupies a previously empty row. It is copy 0's host-produced
    # addition, distinct from learning in the initially defined inventory.
    # Existing rows in _property_rows_used remain part of copy selection.
    split_rows = tuple(sorted(int(row) for row in used
        if 0 <= int(row) < len(initial[member])
        and not bool(initial[member][int(row)].any())
        and not bool(initial[observed][int(row)].any())))
    ordinary = torch.ones(len(initial[member]), dtype=torch.bool)
    ordinary[list(split_rows)] = False
    changed = []
    for index in copies:
        prefix = f'wholeSpaces.{index}.'
        for suffix, baseline in initial.items():
            saved = state.get(prefix + suffix)
            if not torch.is_tensor(saved) or saved.shape != baseline.shape:
                raise ValueError('checkpoint WholeSpace property width differs from construction')
        rows = ordinary if index == 0 else torch.ones_like(ordinary)
        if any(not torch.equal(state[prefix + suffix].cpu()[rows], baseline[rows])
               for suffix, baseline in initial.items()):
            changed.append(index)
    if len(changed) > 1:
        raise ValueError(f'checkpoint has more than one changed WholeSpace copy: {changed}')
    selected = changed[0] if changed else copies[0]
    prefix = f'wholeSpaces.{selected}.'
    mapped = {}
    for key, value in state.items():
        match = re.match(r'wholeSpaces\.(\d+)\.(.*)', key)
        if match:
            if int(match[1]) != selected:
                continue
            key = 'wholeSpace.' + match[2]
        mapped[key] = value
    if selected != 0 and split_rows:
        for suffix, baseline in initial.items():
            key = 'wholeSpace.' + suffix
            retained = mapped[key].clone()
            host = state['wholeSpaces.0.' + suffix]
            for row in split_rows:
                if (not torch.equal(retained[row].cpu(), baseline[row])
                        and not torch.equal(retained[row].cpu(), host[row].cpu())):
                    raise ValueError(f'checkpoint split property row {row} conflicts with retained copy {selected}')
                retained[row] = host[row].to(retained)
            mapped[key] = retained
    out = dict(checkpoint) if bundle else mapped
    if not bundle:
        return out, dict(whole_copy=selected, whole_copies=len(copies))
    out['state_dict'] = mapped
    structural = copy.deepcopy(out.get('structural_extras'))
    if structural is not None:
        entries = structural.get('whole_properties', {})
        kept = copy.deepcopy(entries.get(selected, entries.get(str(selected), {})))
        first = entries.get(0, entries.get('0', {}))
        attrs = kept.setdefault('attributes', {})
        for name in ('_standalone_run_bytes', '_property_rows_used'):
            values = set(attrs.get(name, ())) | set(first.get('attributes', {}).get(name, ()))
            if values:
                attrs[name] = values
        vocab = kept.setdefault('vocab_extras', {})
        first_vocab = first.get('vocab_extras', {})
        values = set(vocab.get('standalone_run_bytes', ())) | set(first_vocab.get('standalone_run_bytes', ()))
        if values:
            vocab['standalone_run_bytes'] = sorted(values)
        structural['whole_properties'] = {0: kept}
        out['structural_extras'] = structural
        if isinstance(out.get('vocab_extras'), dict):
            out['vocab_extras'] = dict(out['vocab_extras'], whole_properties=copy.deepcopy(vocab))
    runtime = (out.get('training_state') or {}).get('corpus_runtime')
    if runtime is not None:
        runtime = dict(runtime)
        surfaces = {}
        for name, value in runtime.get('surfaces', {}).items():
            match = re.match(r'wholeSpaces\.(\d+)(\..*)?$', name)
            if match:
                if int(match[1]) != selected:
                    continue
                name = 'wholeSpace' + (match[2] or '')
            surfaces[name] = value
        runtime['surfaces'] = surfaces
        out['training_state'] = dict(out['training_state'], corpus_runtime=runtime)
    # Optimizer manifests name the same physical parameters. Preserve the
    # chosen copy's slots, drop the discarded copies, and reset the rebuilt
    # reader by leaving its old names unmatched.
    manifest = copy.deepcopy(out.get(OPTIMIZER_PARAM_NAMES_KEY))
    if manifest is not None:
        def rename(value):
            if isinstance(value, dict):
                result = {key: rename(item) for key, item in value.items()}
                name = value.get('name')
                if isinstance(name, str):
                    match = re.match(r'wholeSpaces\.(\d+)\.(.*)', name)
                    if match and int(match[1]) == selected:
                        result['name'] = 'wholeSpace.' + match[2]
                return result
            if isinstance(value, list):
                return [rename(item) for item in value]
            return value
        out[OPTIMIZER_PARAM_NAMES_KEY] = rename(manifest)
    count = 0
    if where_slices is not None:
        out, count = _migrate_whole_addresses(out, where_slices, len(copies), percept_width)
    return out, dict(whole_copy=selected, whole_copies=len(copies),
                    migrated_addresses=count,
                    merged_property_rows=split_rows)


def migrate_wholespace_checkpoint(
    checkpoint: Mapping[str, Any],
    live_state_dict: Mapping[str, Any] | None = None,
    *, where_slices=None, percept_width=None,
) -> CheckpointMigrationResult:
    """Migrate one checkpoint to the properties-only WholeSpace schema.

    The function is intentionally non-destructive: container mappings are
    shallow-copied, retained tensor objects are shared, and no tensor is ever
    modified.  ``live_state_dict`` is accepted as part of the stable loader
    API and lets diagnostics distinguish keys whose destination disappeared;
    semantic reset does not depend on shape because equal-shaped legacy rows
    are still concept/symbol rows rather than properties.

    Raw, pre-bundle state dicts are supported.  They cannot carry a schema
    marker, but their retired keys are still omitted.
    """

    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint must be a mapping")
    source_version = _source_schema_version(checkpoint)
    if source_version > CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"checkpoint schema {source_version} is newer than supported "
            f"schema {CHECKPOINT_SCHEMA_VERSION}"
        )

    is_bundle = "state_dict" in checkpoint
    state_obj = checkpoint.get("state_dict") if is_bundle else checkpoint
    if not isinstance(state_obj, Mapping):
        raise TypeError("checkpoint state_dict must be a mapping")
    legacy_shapes = {
        str(key): shape
        for key, value in state_obj.items()
        if (shape := _shape(value)) is not None
    }

    marker = checkpoint.get(CHECKPOINT_SCHEMA_KEY)
    if (source_version == CHECKPOINT_SCHEMA_VERSION
            and (not isinstance(marker, Mapping)
                 or marker.get("whole_space_role") != WHOLESPACE_ROLE)):
        raise ValueError(
            f"checkpoint schema {source_version} has unsupported "
            f"whole_space_role "
            f"{None if not isinstance(marker, Mapping) else marker.get('whole_space_role')!r}"
        )
    already_properties = (
        source_version == CHECKPOINT_SCHEMA_VERSION
        and isinstance(marker, Mapping)
        and marker.get("whole_space_role") == WHOLESPACE_ROLE
    )
    if already_properties:
        unchanged = dict(checkpoint)
        dropped_structure = _drop_legacy_whole_structure(unchanged)
        if is_bundle:
            unchanged['state_dict'] = dict(state_obj)
        unchanged, single = _one_wholespace(unchanged, live_state_dict,
            where_slices=where_slices, percept_width=percept_width, bundle=is_bundle)
        diagnostics = CheckpointMigrationDiagnostics(
            source_version=source_version, target_version=CHECKPOINT_SCHEMA_VERSION,
            dropped_structure_fields=dropped_structure, **single)
        _warn_whole_migration(diagnostics)
        return CheckpointMigrationResult(checkpoint=unchanged, diagnostics=diagnostics,
                                         legacy_state_shapes=legacy_shapes)

    dropped = tuple(
        str(key) for key in state_obj if is_legacy_wholespace_dense_key(key)
    )
    dropped_bytes = sum(_tensor_nbytes(state_obj[key]) for key in dropped)
    migrated_state = {
        key: value for key, value in state_obj.items()
        if not is_legacy_wholespace_dense_key(key)
    }

    if is_bundle:
        out: dict[str, Any] = dict(checkpoint)
        out["state_dict"] = migrated_state
        dropped_structure = _drop_legacy_whole_structure(out)
        out[CHECKPOINT_SCHEMA_KEY] = checkpoint_schema()
    else:
        # A raw state_dict must remain a raw state_dict; inserting metadata
        # would turn it into an unexpected model key.
        out = migrated_state
        dropped_structure = ()

    diagnostics = CheckpointMigrationDiagnostics(
        source_version=source_version,
        target_version=CHECKPOINT_SCHEMA_VERSION,
        dropped_state_keys=dropped,
        dropped_state_bytes=dropped_bytes,
        dropped_structure_fields=dropped_structure,
    )
    _warn_whole_migration(diagnostics)
    return CheckpointMigrationResult(
        checkpoint=out,
        diagnostics=diagnostics,
        legacy_state_shapes=legacy_shapes,
    )


# ---------------------------------------------------------------------------
# Optimizer name manifests and safe remapping


def _optimizer_objects(optimizer: Any) -> list[Any]:
    children = getattr(optimizer, "optimizers", None)
    if children is None:
        return [optimizer]
    leaves: list[Any] = []
    for child in children:
        leaves.extend(_optimizer_objects(child))
    return leaves


def _optimizer_state_leaves(state: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    children = state.get("optimizers")
    if children is None:
        if "state" not in state or "param_groups" not in state:
            raise ValueError("malformed optimizer state")
        return [state]
    leaves: list[Mapping[str, Any]] = []
    for child in children:
        if not isinstance(child, Mapping):
            raise ValueError("malformed child optimizer state")
        leaves.extend(_optimizer_state_leaves(child))
    return leaves


def _manifest_leaves(manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    if int(manifest.get("version", 0) or 0) != 1:
        raise ValueError("unsupported optimizer parameter manifest version")
    leaves = manifest.get("leaves")
    if not isinstance(leaves, list):
        raise ValueError("optimizer parameter manifest has no leaves list")
    return leaves


def build_optimizer_param_manifest(
    optimizer: Any,
    named_parameters: Iterable[tuple[str, Any]],
) -> dict[str, Any]:
    """Describe optimizer parameter order by stable model names and shapes."""

    name_by_identity: dict[int, str] = {}
    for name, parameter in named_parameters:
        name_by_identity.setdefault(id(parameter), str(name))

    leaves = []
    for leaf in _optimizer_objects(optimizer):
        groups = []
        for group in getattr(leaf, "param_groups", ()):
            entries = []
            for parameter in group.get("params", ()):
                name = name_by_identity.get(id(parameter))
                if name is None:
                    raise ValueError(
                        "optimizer contains a parameter absent from "
                        "model.named_parameters()"
                    )
                entries.append({
                    "name": name,
                    "shape": list(_shape(parameter) or ()),
                })
            groups.append(entries)
        leaves.append({"param_groups": groups})
    return {"version": 1, "leaves": leaves}


def _entry_name(entry: Any) -> str:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping) and isinstance(entry.get("name"), str):
        return entry["name"]
    raise ValueError(f"invalid optimizer manifest entry: {entry!r}")


def _entry_shape(entry: Any) -> tuple[int, ...] | None:
    if not isinstance(entry, Mapping) or "shape" not in entry:
        return None
    try:
        return tuple(int(v) for v in entry["shape"])
    except (TypeError, ValueError):
        raise ValueError(f"invalid optimizer manifest shape: {entry!r}")


def _moment_shape(param_state: Mapping[str, Any]) -> tuple[int, ...] | None:
    shapes = set()
    for key, value in param_state.items():
        shape = _shape(value)
        if shape is None or len(shape) == 0:
            continue
        # Adam variants occasionally store a one-element tensor step.
        if str(key) == "step" and shape in ((), (1,)):
            continue
        shapes.add(shape)
    if not shapes:
        return None
    if len(shapes) != 1:
        raise ValueError(f"optimizer parameter has inconsistent moments: {shapes}")
    return shapes.pop()


def _insert_legacy_ws_parameter(
    names: list[str],
    parameter_name: str,
) -> None:
    """Insert one retired WS parameter at its version-1 optimizer anchor."""

    match = _CANONICAL_WHOLE_PARAMETER_RE.match(parameter_name)
    if match is None:
        raise ValueError(
            "cannot infer optimizer position for non-canonical legacy "
            f"WholeSpace parameter {parameter_name!r}"
        )
    prefix, role = match.groups()
    if "analysis_store" in role:
        anchors = (
            f"{prefix}._pi_stack_modules.",
            f"{prefix}.pi_stack.",
        )
        positions = [
            i for i, name in enumerate(names)
            if any(name.startswith(anchor) for anchor in anchors)
        ]
        if not positions:
            raise ValueError(
                f"cannot anchor retired {parameter_name!r} before WS pi stack"
            )
        names.insert(min(positions), parameter_name)
        return

    # The main codebook preceded every learned WholeSpace analysis layer.
    anchors = (
        f"{prefix}.layers.",
        f"{prefix}.pi.",
        f"{prefix}._pi_stack_modules.",
    )
    positions = [
        i for i, name in enumerate(names)
        if any(name.startswith(anchor) for anchor in anchors)
    ]
    if not positions:
        raise ValueError(
            f"cannot anchor retired {parameter_name!r} before WS layers"
        )
    names.insert(min(positions), parameter_name)


def _legacy_concept_dictionary_parameters(
    legacy_state_shapes: Mapping[str, tuple[int, ...]],
) -> list[str]:
    """Return old per-stage CS dictionary Parameters in stage order.

    A direct ``conceptualSpaces.N.layers.K.W`` is considered the historical
    similarity dictionary only when its registered compatibility alias exists
    with the same shape.  This avoids mistaking an unrelated direct ``W`` layer
    for a retired stage dictionary.
    """

    found: list[tuple[int, int, str]] = []
    for name, shape in legacy_state_shapes.items():
        match = _CANONICAL_CONCEPT_PARAMETER_RE.match(name)
        if match is None:
            continue
        stage = int(match.group(2))
        layer = int(match.group(3))
        alias = f"conceptualSpaces.{stage}.similarity_codebook.W"
        if legacy_state_shapes.get(alias) != shape:
            continue
        found.append((stage, layer, name))
    return [name for _stage, _layer, name in sorted(found)]


def _insert_legacy_concept_parameter(
    names: list[str],
    parameter_name: str,
) -> None:
    """Insert one retired stage dictionary at that CS stage's old tail."""

    match = _CANONICAL_CONCEPT_PARAMETER_RE.match(parameter_name)
    if match is None:
        raise ValueError(
            f"cannot infer optimizer position for non-canonical legacy "
            f"ConceptualSpace parameter {parameter_name!r}"
        )
    prefix = match.group(1) + "."

    # ``self.spaces`` historically visited all ConceptualSpaces before the
    # WholeSpaces.  Some terminal-CS modules are encountered again later via
    # SymbolSpace aliases, so restrict the anchor search to the initial CS
    # block (everything before the first WholeSpace parameter).
    whole_boundary = next(
        (i for i, name in enumerate(names) if name.startswith("wholeSpaces.")),
        len(names),
    )
    positions = [
        i for i, name in enumerate(names[:whole_boundary])
        if name.startswith(prefix)
    ]
    if not positions:
        raise ValueError(
            f"cannot anchor retired {parameter_name!r} at its "
            "ConceptualSpace stage"
        )
    names.insert(max(positions) + 1, parameter_name)


def infer_legacy_optimizer_param_manifest(
    live_manifest: Mapping[str, Any],
    legacy_state_shapes: Mapping[str, tuple[int, ...]],
    saved_optimizer_state: Mapping[str, Any],
) -> dict[str, Any]:
    """Prove and reconstruct a missing schema-1 optimizer name manifest.

    Version-1 checkpoints did not save parameter names.  Inference is limited
    to one optimizer leaf with one parameter group—the layout used by the
    affected training run.  Unchanged live parameters are retained only when
    an exact legacy state key exists, except for parameters explicitly enlisted
    after manifest-bearing saves were introduced.  Retired per-stage CS and WS
    ``W`` parameters are then inserted at their documented module anchors.
    Finally every materialized Adam moment must agree with the inferred legacy
    parameter shape; a count or shape discrepancy raises rather than risking
    positional misassignment.
    """

    live_leaves = _manifest_leaves(live_manifest)
    saved_leaves = _optimizer_state_leaves(saved_optimizer_state)
    if len(live_leaves) != 1 or len(saved_leaves) != 1:
        raise ValueError(
            "legacy optimizer inference requires exactly one optimizer leaf"
        )
    live_groups = live_leaves[0].get("param_groups")
    saved_groups = saved_leaves[0].get("param_groups")
    if (not isinstance(live_groups, list) or len(live_groups) != 1
            or not isinstance(saved_groups, list) or len(saved_groups) != 1):
        raise ValueError(
            "legacy optimizer inference requires exactly one parameter group"
        )

    names = [
        _entry_name(entry) for entry in live_groups[0]
        if _entry_name(entry) in legacy_state_shapes
        and _entry_name(entry) not in _PRE_MANIFEST_UNOPTIMIZED_PARAMETERS
    ]

    # Aligned/property-basis models now share stage 0's CS dictionary across
    # every fold.  Restore the old independent-stage optimizer layout before
    # remapping by name: stage 0 remains live/canonical, while later stages are
    # present only in this inferred saved manifest and are therefore dropped
    # safely by ``remap_optimizer_state_by_name``.
    retired_concepts = [
        name for name in _legacy_concept_dictionary_parameters(
            legacy_state_shapes)
        if name not in names
    ]
    for name in retired_concepts:
        _insert_legacy_concept_parameter(names, name)

    retired = sorted(
        name for name in legacy_state_shapes
        if is_reset_wholespace_parameter(name) and name not in names
    )
    # Primary W must precede analysis_store W within each stage.  Sorting by
    # stage and role explicitly avoids depending on lexical underscore order.
    def _retired_order(name: str) -> tuple[int, int]:
        match = _CANONICAL_WHOLE_PARAMETER_RE.match(name)
        if match is None:
            return (1 << 30, 1 << 30)
        stage = int(match.group(1).split(".")[-1])
        role = 1 if "analysis_store" in match.group(2) else 0
        return stage, role

    for name in sorted(retired, key=_retired_order):
        _insert_legacy_ws_parameter(names, name)

    saved_ids = list(saved_groups[0].get("params", ()))
    if len(names) != len(saved_ids):
        raise ValueError(
            "cannot prove legacy optimizer layout: inferred "
            f"{len(names)} names for {len(saved_ids)} saved parameters"
        )

    saved_state = saved_leaves[0].get("state") or {}
    for parameter_id, name in zip(saved_ids, names):
        param_state = saved_state.get(parameter_id)
        if not isinstance(param_state, Mapping):
            continue
        moment_shape = _moment_shape(param_state)
        expected = legacy_state_shapes.get(name)
        if moment_shape is not None and moment_shape != expected:
            raise ValueError(
                "cannot prove legacy optimizer layout: saved parameter "
                f"{parameter_id} has moment shape {moment_shape}, but "
                f"inferred {name!r} has checkpoint shape {expected}"
            )

    entries = [
        {"name": name, "shape": list(legacy_state_shapes[name])}
        for name in names
    ]
    return {"version": 1, "leaves": [{"param_groups": [entries]}]}


@dataclass(frozen=True)
class OptimizerRemapDiagnostics:
    restored_parameter_states: int
    reset_wholespace_states: tuple[str, ...]
    dropped_saved_states: tuple[str, ...]

    def message(self) -> str:
        return (
            "optimizer checkpoint remapped by parameter name: restored "
            f"{self.restored_parameter_states} state(s), reset "
            f"{len(self.reset_wholespace_states)} WholeSpace property "
            f"state(s), ignored {len(self.dropped_saved_states)} removed "
            "parameter state(s)"
        )


@dataclass(frozen=True)
class OptimizerRemapResult:
    state: Mapping[str, Any]
    diagnostics: OptimizerRemapDiagnostics


def remap_optimizer_state_by_name(
    saved_optimizer_state: Mapping[str, Any],
    saved_manifest: Mapping[str, Any],
    live_optimizer_state: Mapping[str, Any],
    live_manifest: Mapping[str, Any],
    *,
    reset_wholespace: bool = False,
    parameter_row_maps: Mapping[str, tuple[int, ...]] | None = None,
    reset_parameters: tuple[str, ...] = (),
) -> OptimizerRemapResult:
    """Return optimizer state aligned to the live named parameter layout.

    ``reset_wholespace`` is true only at the schema-1 -> schema-2 semantic
    boundary.  Future schema-2 resumes must leave it false: the small dynamic
    property basis is a legitimate trainable inventory and its named moments
    remain valid checkpoint state.
    """

    saved_leaves = _optimizer_state_leaves(saved_optimizer_state)
    live_leaves = _optimizer_state_leaves(live_optimizer_state)
    saved_mleaves = _manifest_leaves(saved_manifest)
    live_mleaves = _manifest_leaves(live_manifest)
    if len(saved_leaves) != len(saved_mleaves):
        raise ValueError("saved optimizer state/manifest leaf counts differ")
    if len(live_leaves) != len(live_mleaves):
        raise ValueError("live optimizer state/manifest leaf counts differ")

    ownership_resets = []
    if any('momentum' in group for leaf in live_leaves for group in leaf['param_groups']):
        # The retained BasicModel/grammar_wording checkpoints predate the
        # objective split. Repartition by physical parameter name. Adam's
        # adaptive moments are not momentum-SGD state: reset only those
        # parameters; readers and predictors keep their Adam moments.
        saved_names = {}
        for leaf, manifest in zip(saved_leaves, saved_mleaves):
            if len(leaf['param_groups']) != len(manifest['param_groups']):
                raise ValueError('optimizer parameter-group layout differs')
            for group, entries in zip(leaf['param_groups'], manifest['param_groups']):
                if len(group['params']) != len(entries):
                    raise ValueError('optimizer manifest group length differs')
                for pid, entry in zip(group['params'], entries):
                    name = _entry_name(entry)
                    if name in saved_names:
                        raise ValueError(f'duplicate saved optimizer name {name!r}')
                    saved_names[name] = (entry, leaf['state'].get(pid), group)
        aligned, manifests, retained = [], [], set()
        for leaf, manifest in zip(live_leaves, live_mleaves):
            groups, mgroups, states = [], [], {}
            for group, entries in zip(leaf['param_groups'], manifest['param_groups']):
                new_group, old_entries = dict(group), []
                compatible_groups = []
                for pid, entry in zip(group['params'], entries):
                    name = _entry_name(entry)
                    retained.add(name)
                    old = saved_names.get(name)
                    old_entries.append(entry if old is None else old[0])
                    if old is None:
                        continue
                    old_entry, state, old_group = old
                    same_family = ('momentum' in group) == ('momentum' in old_group)
                    if not same_family:
                        if isinstance(state, Mapping):
                            ownership_resets.append(name)
                        continue
                    compatible_groups.append(old_group)
                    if isinstance(state, Mapping):
                        states[pid] = state
                if compatible_groups:
                    # A live group cannot silently collapse different saved
                    # learning rates or other optimizer hyperparameters.
                    common = {k:v for k,v in compatible_groups[0].items() if k!='params'}
                    if any({k:v for k,v in g.items() if k!='params'} != common for g in compatible_groups[1:]):
                        raise ValueError('live optimizer group merges different saved hyperparameters')
                    new_group.update(common)
                    new_group['params'] = group['params']
                groups.append(new_group)
                mgroups.append(old_entries)
            aligned.append({'state':states, 'param_groups':groups})
            manifests.append({'param_groups':mgroups})
        ownership_resets.extend(name for name, (_,state,_) in saved_names.items()
                                if name not in retained and isinstance(state, Mapping))
        saved_leaves, saved_mleaves = aligned, manifests

    # A storage owner can deliberately retire an entire optimizer family.
    # The contextual ConceptualSpace dictionary is one example: it used to be
    # the sole RowLocalAdam leaf, and is now a persistent, non-autograd buffer
    # rotated by the contextual reducer.  Preserve the ordinary Adam moments
    # from an older checkpoint, but only discard a whole saved leaf when every
    # manifest name in it is absent from the live optimizer.  In particular,
    # do not let a topology mismatch conceal a leaf that still owns a live
    # parameter.
    dropped_from_retired_leaves: list[str] = ownership_resets
    if len(saved_leaves) != len(live_leaves):
        def _leaf_entries(state_leaf, manifest_leaf):
            groups = state_leaf.get("param_groups")
            manifest_groups = manifest_leaf.get("param_groups")
            if not (
                isinstance(groups, list)
                and isinstance(manifest_groups, list)
                and len(groups) == len(manifest_groups)
            ):
                raise ValueError("optimizer parameter-group layout differs")
            entries = []
            state = state_leaf.get("state") or {}
            for group, manifest_entries in zip(groups, manifest_groups):
                ids = list(group.get("params", ()))
                if len(ids) != len(manifest_entries):
                    raise ValueError(
                        "optimizer manifest group length differs")
                for parameter_id, entry in zip(ids, manifest_entries):
                    entries.append((_entry_name(entry), state.get(parameter_id)))
            return entries

        live_names = {
            name
            for leaf, manifest_leaf in zip(live_leaves, live_mleaves)
            for name, _state in _leaf_entries(leaf, manifest_leaf)
        }
        retained_saved = []
        for leaf, manifest_leaf in zip(saved_leaves, saved_mleaves):
            entries = _leaf_entries(leaf, manifest_leaf)
            names = {name for name, _state in entries}
            if names and names.isdisjoint(live_names):
                dropped_from_retired_leaves.extend(
                    name for name, state in entries
                    if isinstance(state, Mapping))
                continue
            retained_saved.append((leaf, manifest_leaf))
        saved_leaves = [leaf for leaf, _manifest in retained_saved]
        saved_mleaves = [manifest for _leaf, manifest in retained_saved]

    if len(saved_leaves) != len(live_leaves):
        raise ValueError("optimizer state/manifest leaf counts differ")

    remapped_leaves: list[dict[str, Any]] = []
    restored = 0
    reset: list[str] = []
    dropped: list[str] = list(dropped_from_retired_leaves)

    for saved_leaf, saved_ml, live_leaf, live_ml in zip(
        saved_leaves, saved_mleaves, live_leaves, live_mleaves
    ):
        saved_groups = saved_leaf.get("param_groups")
        live_groups = live_leaf.get("param_groups")
        saved_mgroups = saved_ml.get("param_groups")
        live_mgroups = live_ml.get("param_groups")
        if not (
            isinstance(saved_groups, list)
            and isinstance(live_groups, list)
            and isinstance(saved_mgroups, list)
            and isinstance(live_mgroups, list)
            and len(saved_groups) == len(saved_mgroups)
            and len(live_groups) == len(live_mgroups)
            and len(saved_groups) == len(live_groups)
        ):
            raise ValueError("optimizer parameter-group layout differs")

        saved_by_name: dict[str, tuple[Any, Any, tuple[int, ...] | None]] = {}
        for group, entries in zip(saved_groups, saved_mgroups):
            ids = list(group.get("params", ()))
            if len(ids) != len(entries):
                raise ValueError("saved optimizer manifest group length differs")
            for parameter_id, entry in zip(ids, entries):
                name = _entry_name(entry)
                if name in saved_by_name:
                    raise ValueError(f"duplicate saved optimizer name {name!r}")
                saved_by_name[name] = (
                    parameter_id,
                    (saved_leaf.get("state") or {}).get(parameter_id),
                    _entry_shape(entry),
                )

        new_state: dict[Any, Any] = {}
        new_groups: list[dict[str, Any]] = []
        live_names: set[str] = set()
        for saved_group, live_group, entries in zip(
            saved_groups, live_groups, live_mgroups
        ):
            live_ids = list(live_group.get("params", ()))
            if len(live_ids) != len(entries):
                raise ValueError("live optimizer manifest group length differs")
            # Retain saved hyperparameters (LR, betas, etc.) but replace the
            # positional ids with the current optimizer's ids.
            new_group = {
                key: value for key, value in saved_group.items()
                if key != "params"
            }
            new_group["params"] = live_ids
            new_groups.append(new_group)
            for live_id, entry in zip(live_ids, entries):
                name = _entry_name(entry)
                live_names.add(name)
                if name in reset_parameters:
                    if name in saved_by_name:
                        dropped.append(name)
                    continue
                if (reset_wholespace
                        and is_reset_wholespace_parameter(name)):
                    saved_reset = saved_by_name.get(name)
                    if (saved_reset is not None
                            and isinstance(saved_reset[1], Mapping)):
                        reset.append(name)
                    continue
                saved = saved_by_name.get(name)
                if saved is None or not isinstance(saved[1], Mapping):
                    continue
                saved_shape = saved[2]
                live_shape = _entry_shape(entry)
                row_map = (parameter_row_maps or {}).get(name)
                saved_value = saved[1]
                if row_map is not None:
                    # Generate-policy choices changed from compose to the
                    # declared generate catalog. Preserve moments by action
                    # meaning, including permutations and removed actions.
                    import torch
                    migrated = {}
                    for key, value in saved_value.items():
                        if not torch.is_tensor(value) or value.ndim == 0 or key == "step":
                            migrated[key] = value
                            continue
                        if (len(row_map) != live_shape[0]
                                or tuple(value.shape[1:]) != live_shape[1:]):
                            raise ValueError(f"invalid action moment shape for {name!r}")
                        remapped_value = value.new_zeros(live_shape)
                        for dst, src in enumerate(row_map):
                            if src >= 0:
                                remapped_value[dst].copy_(value[src])
                        migrated[key] = remapped_value
                    saved_value = migrated
                    saved_shape = live_shape
                if saved_shape is not None and live_shape is not None:
                    same = saved_shape == live_shape
                    first_axis_growth = (
                        len(saved_shape) > 0
                        and len(saved_shape) == len(live_shape)
                        and saved_shape[1:] == live_shape[1:]
                        and saved_shape[0] <= live_shape[0]
                    )
                    if not (same or first_axis_growth):
                        raise ValueError(
                            f"optimizer parameter {name!r} cannot migrate "
                            f"from shape {saved_shape} to {live_shape}"
                        )
                new_state[live_id] = saved_value
                restored += 1

        for name, (_pid, param_state, _shape_hint) in saved_by_name.items():
            if not isinstance(param_state, Mapping) or name in live_names:
                continue
            if (reset_wholespace
                    and is_reset_wholespace_parameter(name)):
                reset.append(name)
            else:
                dropped.append(name)
        remapped_leaves.append({"state": new_state, "param_groups": new_groups})

    if "optimizers" in live_optimizer_state:
        # MultiOptimizer is a flat list in this project.  Reject a nested
        # shape here rather than silently rebuilding the wrong tree.
        if len(remapped_leaves) != len(live_optimizer_state["optimizers"]):
            raise ValueError("nested optimizer topology is unsupported")
        remapped: Mapping[str, Any] = {"optimizers": remapped_leaves}
    else:
        if len(remapped_leaves) != 1:
            raise ValueError("single optimizer expected one remapped leaf")
        remapped = remapped_leaves[0]

    return OptimizerRemapResult(
        state=remapped,
        diagnostics=OptimizerRemapDiagnostics(
            restored_parameter_states=restored,
            reset_wholespace_states=tuple(sorted(set(reset))),
            dropped_saved_states=tuple(sorted(set(dropped))),
        ),
    )


def _legacy_router(state, prefix=''):
    markers = ('symbolSpace.subspace.languageLayer.', 'symbolSpace.languageSpace.',
               'attention_network.', 'symbolSpace.subspace.layers.0.operation_layer.')
    prefixes = tuple(prefix + marker for marker in markers)
    return any(key.startswith(prefixes) for key in state)


def attention_key(name, *, legacy_router=True):
    """Map both old router registrations to the same physical owner."""
    if name.startswith(('stm.', 'mtm.')):
        return 'attention.' + name
    if not legacy_router:
        return name
    match = re.match(r'conceptualSpaces\.\d+\.syntacticLayer\.(.+)', name)
    if match:
        return 'attention.syntax.CS.' + match[1]
    for old, new in (
        ('symbolSpace.subspace.syntacticLayer.', 'attention.syntax.SS.'),
        ('symbolSpace.subspace.languageLayer.', 'attention.router.'),
        ('symbolSpace.subspace.layers.0.operation_layer.', 'attention.router.operation_layer.'),
        ('symbolSpace.subspace.layers.2.', 'symbolSpace.subspace.layers.1.'),
        ('symbolSpace.subspace.layers.1.', 'symbolSpace.subspace.layers.0.'),
        ('symbolSpace.languageSpace.', 'attention.control.'),
        ('attention_network.', 'attention.network.'),
    ):
        if name.startswith(old):
            return new + name[len(old):]
    return name


def migrate_attention_state(state, model, prefix=''):
    """Rewrite a private load mapping before recursive module shape checks."""
    import torch
    legacy = _legacy_router(state, prefix)
    if not legacy and not any(key.startswith((prefix + 'stm.', prefix + 'mtm.')) for key in state):
        return
    # Renumber the remaining ModuleList entries simultaneously. A file
    # need not serialize the old children in construction order.
    moves = [(key, prefix + attention_key(key[len(prefix):], legacy_router=legacy))
             for key in state if key.startswith(prefix)]
    moved = [(new, state.pop(old)) for old, new in moves if old != new]
    for key, value in moved:
        state.setdefault(key, value)
    base = prefix + 'attention.router.operation_layer.chooser.'
    legacy = state.pop(base + 'generate_embedding', None)
    for key in tuple(state):
        if key.startswith(base + 'feature_projection.'):
            del state[key]
    if legacy is None:
        return
    chooser = model.attention.router.operation_layer.chooser
    keep = list(chooser.legacy_inverse)
    # Retain only verbs without a compose seat. Discard the private stop
    # and duplicate rows, including the corresponding menu-head suffix.
    if base + 'menu_embedding' in state:
        key = base + 'menu_embedding'
        state[key] = torch.cat((state[key], legacy[keep]))
    if len(legacy) and base + 'menu_head' in state:
        key = base + 'menu_head'
        head = state[key]
        state[key] = torch.cat((head[:-len(legacy)], head[-len(legacy):][keep]))


def migrate_attention_checkpoint(saved, model):
    """Preserve optimizer slot order while migrating named parameters."""
    if 'state_dict' not in saved:
        state = dict(saved)
        migrate_attention_state(state, model)
        return state
    out = dict(saved, state_dict=dict(saved['state_dict']))
    legacy = _legacy_router(saved['state_dict'])
    migrate_attention_state(out['state_dict'], model)

    def rename(value):
        if isinstance(value, dict):
            return {k: rename(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(rename(v) for v in value)
        return attention_key(value, legacy_router=legacy) if isinstance(value, str) else value

    if OPTIMIZER_PARAM_NAMES_KEY in out:
        out[OPTIMIZER_PARAM_NAMES_KEY] = rename(out[OPTIMIZER_PARAM_NAMES_KEY])
    return out
