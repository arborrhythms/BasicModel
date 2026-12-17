"""Checked boundary-query contracts; no semantic memory or learned parameters.

Relation identities link grammatical compose/inverse faces and thought interfaces.
These immutable definitions do not create a second VP embedding or a tool-only
semantic store. Native references are addresses; numerical payloads stay in CS.
"""
from dataclasses import dataclass, field, fields, is_dataclass, replace
from types import MappingProxyType
from typing import Callable
import re

import torch
from architecture import WHERE_WIRES

from Meaning import ConceptualMeaning, _owned_metadata, require_sentence_tensor
from AccessibleMind import Subsystem as Mind, check_access
from QueryWork import QueryWorkBudget, QueryWorkExhausted, capture_limits
from Taxonomy import capture_taxonomy, concept_reference


def _snapshot_grammar_context_value(value, *, detach=True):
    """Freeze owner-supplied stream/priming data before any face sees it."""
    if torch.is_tensor(value):
        return value.detach().clone() if detach else value.clone()
    if isinstance(value, ConceptualMeaning):
        return value.detached() if detach else replace(value)
    if isinstance(value, (dict, MappingProxyType)):
        return MappingProxyType({
            key: _snapshot_grammar_context_value(item, detach=detach)
            for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_snapshot_grammar_context_value(item, detach=detach) for item in value)
    if isinstance(value, tuple):
        return tuple(_snapshot_grammar_context_value(item, detach=detach) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class ConceptualSpaceCapability:
    """Read-only geometry contract for a structural grammar face.

    A structural operator already owns its parameterized tensor kernel.  It
    therefore needs only to know the full conceptual width of values it may
    receive, not the mutable ``ConceptualSpace`` / SymbolSpace graph that
    owns allocation, taxonomy, LTM, or a controller.  Keeping this as data
    rather than a back-reference makes the grammar context a real capability
    boundary instead of a conveniently named model escape hatch.
    """
    width: int

    def __post_init__(self):
        if type(self.width) is not int or self.width <= 0:
            raise ValueError('conceptual-space capability requires a positive width')

    def accepts(self, value):
        """Whether ``value`` is one or more full-width concept vectors."""
        return (torch.is_tensor(value) and value.ndim >= 1
                and int(value.shape[-1]) == self.width)


@dataclass(frozen=True)
class GrammarContext:
    """The immutable, owner-selected context common to every grammar face."""
    word_stream: object
    conceptual_space: object
    primed_symbols: object

    def __post_init__(self):
        if self.conceptual_space is None:
            raise ValueError('grammar context requires a conceptual-space capability')
        # These are owner-selected observations, not another route into the
        # structural graph or live taxonomy state.  Operators receive one
        # immutable snapshot regardless of whether a caller used the standard
        # SymbolSubSpace builder or constructed a context in a test/tool.
        object.__setattr__(
            self, 'word_stream', _snapshot_grammar_context_value(
                self.word_stream, detach=not isinstance(self, StructuralGrammarContext)))
        object.__setattr__(
            self, 'primed_symbols', _snapshot_grammar_context_value(
                self.primed_symbols, detach=not isinstance(self, StructuralGrammarContext)))


@dataclass(frozen=True)
class StructuralGrammarContext(GrammarContext):
    """Pure compose/generate context; it has no memory or controller access."""
    phase: str
    selected_cases: object = None
    leaf_counts: object = None
    action_context: object = None
    reference: object = None
    form_context: object = None
    case_view: object = None

    def __post_init__(self):
        super().__post_init__()
        if self.phase not in ('compose', 'generate'):
            raise ValueError('structural grammar context phase must be compose or generate')
        if self.selected_cases is not None:
            from CaseSelection import SelectedCases
            if not isinstance(self.selected_cases, SelectedCases):
                raise TypeError('structural case selection requires the bounded tensor carrier')
            object.__setattr__(self, 'selected_cases', SelectedCases(
                *(value.clone() for value in self.selected_cases)))
        for name in ('case_view',):
            value = getattr(self, name)
            if value is None:
                continue
            from CaseSelection import CaseView
            if not isinstance(value, CaseView):
                raise TypeError('structural case view requires the bounded tensor carrier')
            object.__setattr__(self, name, CaseView(*(item.clone() if torch.is_tensor(item) else item for item in value)))
        if not isinstance(self.conceptual_space, ConceptualSpaceCapability):
            raise ValueError('structural context requires a geometry-only conceptual capability')


@dataclass(frozen=True)
class ThoughtGrammarContext(GrammarContext):
    """Capability-scoped context for one checked completed-row thought call.

    There is intentionally no ``reasoner`` or model attribute.  The caller
    supplies narrowly shaped LTM/taxonomy views, a boundary permit and the
    one non-renewable work meter; a descriptor may use only its declared
    methods through those views.
    """
    ltm: object
    taxonomy: object
    work: QueryWorkBudget
    continuation: Callable | None
    boundary: Callable
    row: int = 0
    max_nodes: int = 256
    max_records: int = 1024
    max_steps: int = 8
    max_expansions: int = 1024
    operand_references: tuple = ()
    operand_values: tuple = ()
    stm: object = None
    focus_when: tuple | None = None
    direction: tuple = (0, 2)
    intuition_rule: tuple | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.ltm is None or self.taxonomy is None:
            raise ValueError('thought grammar context requires LTM and taxonomy capabilities')
        if not isinstance(self.work, QueryWorkBudget):
            raise TypeError('thought grammar context requires one QueryWorkBudget')
        if not callable(self.boundary):
            raise TypeError('thought grammar context requires a boundary permit')
        for name in ('row', 'max_nodes', 'max_records', 'max_steps', 'max_expansions'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'thought grammar context {name} must be a non-negative integer')
        object.__setattr__(self, 'operand_values', tuple(
            (role, _freeze_boundary_value(value)) for role, value in self.operand_values))

    def require_boundary(self):
        """Consume no semantic state; prove the owner opened this row's boundary."""
        self.boundary(self.row)


class _ThoughtCapabilityView:
    """A deliberately small callable surface over one owner-provided reader.

    The context passed to a descriptor is a normal Python object, not a
    security sandbox.  This facade is nevertheless important architectural
    ownership: its public attributes are exactly the named bound readers a
    descriptor declared.  In particular it never keeps a public ``owner``,
    ``model`` or ``reasoner`` escape hatch, and an undeclared reader fails as
    an ordinary missing attribute.
    """

    __slots__ = ('__methods',)

    def __init__(self, source, method_names):
        methods = {}
        for name in method_names:
            method = getattr(source, name, None)
            if callable(method):
                methods[name] = method
        object.__setattr__(self, '_ThoughtCapabilityView__methods',
                           MappingProxyType(methods))

    def __getattr__(self, name):
        methods = object.__getattribute__(
            self, '_ThoughtCapabilityView__methods')
        try:
            return methods[name]
        except KeyError as error:
            raise AttributeError(
                f'thought capability does not admit {name!r}') from error

    def __dir__(self):
        methods = object.__getattribute__(
            self, '_ThoughtCapabilityView__methods')
        return sorted(methods)


@dataclass(frozen=True)
class ThoughtResult:
    """Typed evidence produced by one checked thought operator."""
    semantic_id: str
    domain: str
    result_kind: str
    evidence_kind: str
    request: ConceptualMeaning
    evidence: object

    def __post_init__(self):
        if not isinstance(self.request, ConceptualMeaning):
            raise TypeError('thought result requires its complete request meaning')
        if not isinstance(self.evidence, MappingProxyType):
            raise TypeError('thought result evidence must be immutable')

    @property
    def value(self):
        return self.evidence.get('value')

    @property
    def support_true(self):
        return self.evidence.get('support_true', 0.0)

    @property
    def support_false(self):
        return self.evidence.get('support_false', 0.0)

    @property
    def incomplete(self):
        return self.evidence.get('incomplete', ())

    def detached(self):
        """Copy this checked boundary result for durable thought history.

        A controller may keep the typed result on its existing chronological
        ``ThoughtRecord`` so later choices and checkpoint replay can identify
        a set/code/prediction/subgoal result without rebuilding it from scalar
        support.  That record is not a reader cache: both the request and all
        evidence cross the same detached, immutable boundary as the public
        result.
        """
        return replace(
            self,
            request=self.request.detached(),
            evidence=_freeze_boundary_value(self.evidence),
        )

    def checkpoint(self):
        """Return a plain, detached checkpoint representation.

        ``MappingProxyType`` deliberately guards live public evidence but is
        not a portable checkpoint container.  Serialize only the immutable
        boundary payload; reconstruction re-applies that guard in
        :meth:`from_checkpoint`.
        """
        request = self.request.detached()
        return {
            'semantic_id': self.semantic_id,
            'domain': self.domain,
            'result_kind': self.result_kind,
            'evidence_kind': self.evidence_kind,
            'request': {
                'roles': request.roles.detach().to('cpu').clone(),
                'role_mask': request.role_mask.detach().to('cpu').clone(),
                **_checkpoint_boundary_value(request.metadata()),
            },
            'evidence': _checkpoint_boundary_value(self.evidence),
        }

    @classmethod
    def from_checkpoint(cls, value):
        """Restore one detached typed result from :meth:`checkpoint`."""
        if not isinstance(value, dict):
            raise ValueError('invalid thought result checkpoint')
        required = {
            'semantic_id', 'domain', 'result_kind', 'evidence_kind',
            'request', 'evidence',
        }
        if set(value) != required:
            raise ValueError('invalid thought result checkpoint fields')
        names = ('semantic_id', 'domain', 'result_kind', 'evidence_kind')
        if any(not isinstance(value[name], str) or not value[name]
               for name in names):
            raise ValueError('invalid thought result checkpoint identity')
        request = value['request']
        if not isinstance(request, dict):
            raise ValueError('invalid thought result checkpoint request')
        try:
            request = ConceptualMeaning(**request).detached()
        except (TypeError, ValueError) as error:
            raise ValueError('invalid thought result checkpoint request') from error
        evidence = value['evidence']
        if not isinstance(evidence, (dict, MappingProxyType)):
            raise ValueError('invalid thought result checkpoint evidence')
        try:
            evidence = _restore_checkpoint_boundary_value(evidence)
        except (TypeError, ValueError) as error:
            raise ValueError('invalid thought result checkpoint evidence') from error
        return cls(
            semantic_id=value['semantic_id'], domain=value['domain'],
            result_kind=value['result_kind'], evidence_kind=value['evidence_kind'],
            request=request, evidence=_freeze_boundary_value(evidence),
        )


@dataclass(frozen=True)
class GrammarRequest:
    """One side-effect-free boundary action proposed by the grammar catalog.

    ``semantic_id`` and the structural open-role labels are dispatch metadata,
    never numerical policy features.  The chooser receives ``request``'s
    complete conceptual meaning instead.  Candidate formation may read the
    installed frozen VP payload, but it neither opens a reader nor consumes
    the shared episode meter; the selected action alone does that.
    """
    operation: object
    request: ConceptualMeaning
    open_roles: tuple = ()
    # A transient legality mask for focused selection, never part of Meaning.
    enabled: torch.Tensor | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        semantic_id = getattr(self.operation, 'semantic_id', None)
        roles = tuple(getattr(self.operation, 'operand_roles', ()))
        if not isinstance(semantic_id, str) or not roles:
            raise ValueError('thought candidate requires a structural operation')
        if not isinstance(self.request, ConceptualMeaning):
            raise TypeError('thought candidate requires a complete request')
        open_roles = tuple(self.open_roles)
        allowed = (0, 1, 2) if semantic_id == 'bind' else roles
        if (len(set(open_roles)) != len(open_roles)
                or not set(open_roles).issubset(allowed)):
            raise ValueError('thought candidate has invalid open roles')
        object.__setattr__(self, 'open_roles', open_roles)

    @property
    def semantic_id(self):
        return self.operation.semantic_id


@dataclass(frozen=True)
class QueryContext:
    """One selected call's existing readers and controller continuation.

    Local read limits tighten a shared work meter; they never renew it. The
    boundary controller passes one meter through preparation, readers, and
    nested executors. Standalone evidence audits may omit that meter and
    retain their explicit local limits.
    ``schedule_subgoal`` hands the full question to that same controller.
    """
    reasoner: object
    schedule_subgoal: Callable | None = None
    row: int = 0
    max_nodes: int = 256
    max_records: int = 1024
    max_steps: int = 8
    max_expansions: int = 1024
    work: QueryWorkBudget | None = None

    def __post_init__(self):
        if self.work is not None and not isinstance(self.work, QueryWorkBudget):
            raise TypeError("query work requires one shared QueryWorkBudget")
        for name in ('row', 'max_nodes', 'max_records', 'max_steps', 'max_expansions'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f'query {name} must be a non-negative integer')


def symbolic_reference(value):
    if (isinstance(value, tuple) and len(value) == 2 and value[0] == 'chunk'
            and isinstance(value[1], tuple) and len(value[1]) == 4):
        return value
    if (isinstance(value, tuple) and len(value) == 3 and value[0] == 'ltm'
            and isinstance(value[1], str) and type(value[2]) is int and value[2] >= 0):
        return value
    return concept_reference(value)


def _validate_argument(value, kind):
    if kind == 'meaning':
        if not isinstance(value, ConceptualMeaning) and not (torch.is_tensor(value) and value.ndim == 1):
            raise TypeError('not requires a meaning, an evidence pair, or conceptual content')
    elif kind == 'description':
        if not isinstance(value, ConceptualMeaning):
            raise TypeError('query description argument must preserve a complete ConceptualMeaning')
    elif kind == 'reference':
        symbolic_reference(value)
    elif kind == 'concept':
        if isinstance(value, tuple):
            concept_reference(value)
        elif not torch.is_tensor(value) or value.ndim != 1 or not value.numel():
            raise TypeError('query concept argument requires a typed reference or one full-width vector')
        else:
            require_sentence_tensor(torch.isfinite(value).all(), 'query concept argument must be finite', FloatingPointError)
    else:
        raise ValueError(f'unknown query argument type {kind!r}')


def _require_query_boundary(context):
    """Check model phase and row permission before query reads/execution.

    Standalone evidence readers have no BasicModel runtime. When a model
    supplies the guard, only its explicit completed-answer boundary may open a
    query row.
    """
    if isinstance(context, ThoughtGrammarContext):
        context.require_boundary()
        return
    guard = getattr(context.reasoner.model, '_assert_query_boundary', None)
    if callable(guard):
        guard(context.row)


@dataclass(frozen=True)
class QuerySignature:
    """One checked interface to a shared grammatical relation identity."""
    name: str
    semantic_id: str
    domain: str
    argument_roles: tuple
    argument_kinds: tuple
    occupied_roles: tuple
    open_roles: tuple
    result_roles: tuple
    result_kind: str
    read_scope: tuple
    write_scope: tuple
    evidence_kind: str
    compose_faces: tuple
    executor: Callable

    def __post_init__(self):
        check_access('thought', self.read_scope, self.write_scope)
        if not callable(self.executor):
            raise ValueError('query signature requires an executor')
        if not self.semantic_id or not self.domain or not self.read_scope:
            raise ValueError('query signature requires identity, domain and read scope')
        for roles in (self.argument_roles, self.occupied_roles, self.open_roles, self.result_roles):
            if (not isinstance(roles, tuple) or len(set(roles)) != len(roles)
                    or any(type(role) is not int or role not in (0, 1, 2) for role in roles)):
                raise ValueError('query signature has invalid or ambiguous roles')
        if (len(self.argument_roles) != len(self.argument_kinds)
                or 1 in self.argument_roles or 1 not in self.occupied_roles
                or not set(self.argument_roles).issubset(self.occupied_roles)
                or set(self.open_roles) & set(self.occupied_roles)):
            raise ValueError('query signature has inconsistent grammatical roles')
        if any(kind not in ('reference', 'description', 'concept', 'meaning') for kind in self.argument_kinds):
            raise ValueError('query signature has an unsupported argument type')
        if self.result_kind not in ('truth', 'concept', 'set', 'code', 'prediction', 'subgoal'):
            raise ValueError('query signature has an unsupported result kind')

    @property
    def absent_roles(self):
        return tuple(role for role in range(3)
                     if role not in self.occupied_roles and role not in self.open_roles)

    def invoke(self, context, *arguments, domain=None):
        """Validate a selected call completely before invoking its executor."""
        if not isinstance(context, QueryContext):
            raise TypeError('query execution requires a QueryContext')
        _require_query_boundary(context)
        if domain is not None and domain != self.domain:
            raise ValueError(f'query {self.name} does not support domain {domain!r}')
        if len(arguments) != len(self.argument_kinds):
            raise ValueError(f'query signature {self.name} requires {len(self.argument_kinds)} arguments')
        for value, kind in zip(arguments, self.argument_kinds):
            _validate_argument(value, kind)
        shape = getattr(_concept_space(context), 'outputShape', None)
        if shape is not None:
            width = int(shape[-1])
            for value, kind in zip(arguments, self.argument_kinds):
                payload = value.roles if kind == 'description' else value
                if torch.is_tensor(payload) and payload.shape[-1] != width:
                    raise ValueError('query argument must have the full conceptual width')
        # Canonical operand order is independent of the surface interface.
        by_role = dict(zip(self.argument_roles, arguments))
        try:
            if context.work is not None:
                context.work.require("operation")
            result = self.executor(context, by_role)
        except QueryWorkExhausted:
            result = _work_exhausted()
        if not isinstance(result, dict):
            raise TypeError(f'query executor {self.name} returned an invalid result')
        return dict(result, result_kind=self.result_kind, evidence_kind=self.evidence_kind,
                    semantic_id=self.semantic_id, domain=self.domain)


def _work_exhausted():
    return {"value": None, "support_true": 0.0, "support_false": 0.0,
            "candidates": (), "incomplete": ("work_budget",)}


def _concept_space(context):
    if isinstance(context, ThoughtGrammarContext):
        return context.conceptual_space
    return getattr(context.reasoner.model, 'conceptualSpace', None)


def _argument(arguments, role):
    """Read a canonical thought role or its legacy numeric slot.

    New executor descriptors receive grammar role labels (``argin1`` / ``argin2``).
    The old query registry remains below during migration and still supplies
    the historical ``0`` / ``2`` slots, so this small bridge keeps one
    executor body without reintroducing aliases into the new catalogue.
    """
    if role in arguments:
        return arguments[role]
    slot = {'argin1': 0, 'argin2': 2}.get(role)
    if slot is None or slot not in arguments:
        raise ValueError(f'query argument {role!r} is unavailable')
    return arguments[slot]


def _existing_symbol(space, reference):
    """Validate a live handle; a structural reference needs no vector row."""
    ref = concept_reference(reference)
    allocator = getattr(space, '_concept_allocator', None)
    if (allocator is None or ref[1] not in allocator.concepts
            or ref[1] in allocator.retired):
        raise ValueError('query concept reference is unavailable')
    return ref


def _existing_row(space, reference):
    """Read a concept row without lazy allocator creation or row assignment."""
    ref = _existing_symbol(space, reference)
    allocator = space._concept_allocator
    layer = allocator._layers.get(0)
    if layer is None:
        raise ValueError('query conceptual reference store is unavailable')
    # Row namespaces are addresses in the existing owner, not new semantics.
    for namespace in ('concept', 'snap', 'pool'):
        row = layer.row_of((namespace, ref[1]))
        if row is not None:
            return int(row)
    for order in range(1, len(space._order_caps())):
        row = layer.row_of((f'o{order}', ref[1]))
        if row is not None:
            return int(row)
    raise ValueError('query concept has no allocated payload row')


def _basis(space):
    book = getattr(space, 'similarity_codebook', None)
    if book is None:
        raise ValueError('query conceptual codebook is unavailable')
    read = getattr(book, 'active_prototypes', None)
    values = read() if callable(read) else book.getW()
    if not torch.is_tensor(values) or values.ndim != 2:
        raise ValueError('query conceptual codebook is unavailable')
    return values


def _payload_row(space, row):
    """Read one existing payload without refreshing a reserved inventory."""
    book = space.similarity_codebook
    count = book.active_row_count() if callable(getattr(book, 'active_row_count', None)) else None
    if row < 0 or (count is not None and row >= count):
        raise ValueError('query concept payload is not active')
    derived = getattr(book, 'mereology', None)
    if derived is not None:
        return derived.derive(row).detach().clone()
    lookup = getattr(book, 'lookup_rows', None)
    if callable(lookup):
        return lookup(row).detach().clone()
    values = _basis(space)
    if row >= len(values):
        raise ValueError('query concept payload is not active')
    return values[row].detach().clone()


def _detach_boundary_value(value):
    """Copy tensor-bearing reader output across the checked hard boundary."""
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, ConceptualMeaning):
        return value.detached()
    if isinstance(value, dict):
        return {key: _detach_boundary_value(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [_detach_boundary_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_detach_boundary_value(item) for item in value)
    return value


def _freeze_boundary_value(value, *, detach=True):
    """Own boundary tensors and freeze containers. Production can retain its
    operand's gradient until the response is scored. Stored snapshots detach."""
    if torch.is_tensor(value):
        return value.detach().clone() if detach else value.clone()
    if isinstance(value, ConceptualMeaning):
        return value.detached() if detach else replace(value, constituents=tuple(
            _freeze_boundary_value(child, detach=False) for child in value.constituents))
    if isinstance(value, (dict, MappingProxyType)):
        return MappingProxyType({key: _freeze_boundary_value(item, detach=detach)
                                 for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_boundary_value(item, detach=detach) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{field.name: _freeze_boundary_value(getattr(value, field.name), detach=detach)
                                 for field in fields(value) if field.init})
    return value


_CHECKPOINT_CONCEPTUAL_MEANING = '__basicmodel_checkpoint_conceptual_meaning__'
_CHECKPOINT_THOUGHT_RESULT = '__basicmodel_checkpoint_thought_result__'


def _checkpoint_boundary_value(value):
    """Detach boundary evidence into portable ordinary containers.

    Thought results are already hard-boundary data.  This helper changes only
    container ownership for serialization: mappings become ordinary dicts so
    the checkpoint does not depend on ``MappingProxyType`` pickling, while
    restore funnels the data back through :func:`_freeze_boundary_value`.
    """
    if torch.is_tensor(value):
        return value.detach().to('cpu').clone()
    if isinstance(value, ThoughtResult):
        return {_CHECKPOINT_THOUGHT_RESULT: value.checkpoint()}
    if isinstance(value, ConceptualMeaning):
        meaning = value.detached()
        return {
            _CHECKPOINT_CONCEPTUAL_MEANING: 1,
            'roles': meaning.roles.detach().to('cpu').clone(),
            'role_mask': meaning.role_mask.detach().to('cpu').clone(),
            'metadata': _checkpoint_boundary_value(meaning.metadata()),
        }
    if isinstance(value, (dict, MappingProxyType)):
        return {
            key: _checkpoint_boundary_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_checkpoint_boundary_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_checkpoint_boundary_value(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{
            field.name: _checkpoint_boundary_value(getattr(value, field.name))
            for field in fields(value) if field.init
        })
    return value


def _restore_checkpoint_boundary_value(value):
    """Restore typed values emitted by :func:`_checkpoint_boundary_value`.

    A nested complete meaning is semantic evidence, not an ordinary mapping
    whose field names happen to resemble a meaning.  The explicit tag avoids
    reinterpreting arbitrary executor metadata while preserving the existing
    detached, immutable result boundary for every other container.
    """
    if isinstance(value, (dict, MappingProxyType)):
        if _CHECKPOINT_THOUGHT_RESULT in value:
            if set(value) != {_CHECKPOINT_THOUGHT_RESULT}:
                raise ValueError('invalid nested thought result checkpoint')
            return ThoughtResult.from_checkpoint(value[_CHECKPOINT_THOUGHT_RESULT])
        tagged = value.get(_CHECKPOINT_CONCEPTUAL_MEANING)
        if tagged is not None:
            expected = {
                _CHECKPOINT_CONCEPTUAL_MEANING,
                'roles', 'role_mask', 'metadata',
            }
            if tagged != 1 or set(value) != expected:
                raise ValueError('invalid nested conceptual meaning checkpoint')
            metadata = _restore_checkpoint_boundary_value(value['metadata'])
            if not isinstance(metadata, dict):
                raise ValueError('invalid nested conceptual meaning metadata')
            try:
                return ConceptualMeaning(
                    value['roles'], value['role_mask'], **metadata).detached()
            except (TypeError, ValueError) as error:
                raise ValueError(
                    'invalid nested conceptual meaning checkpoint') from error
        return {
            key: _restore_checkpoint_boundary_value(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_restore_checkpoint_boundary_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_restore_checkpoint_boundary_value(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return replace(value, **{
            field.name: _restore_checkpoint_boundary_value(getattr(value, field.name))
            for field in fields(value) if field.init
        })
    return value


class ThoughtConceptualCapability:
    """Narrow read-only conceptual-space capability for thought execution.

    It deliberately owns no allocator/write API.  The private native-space
    reference exists only to resolve already allocated typed references and
    never reaches an executor: ``ThoughtSignature`` places this behind its
    descriptor-specific facade before a call.
    """

    __slots__ = ('__space', '__equal', 'width', '__form_width')

    def __init__(self, space, equal):
        shape = getattr(space, 'outputShape', None)
        if shape is None or not shape:
            raise ValueError('thought conceptual capability requires a full-width space')
        width = int(shape[-1])
        if width <= 0 or not callable(equal):
            raise ValueError('thought conceptual capability is incomplete')
        object.__setattr__(self, '_ThoughtConceptualCapability__space', space)
        object.__setattr__(self, '_ThoughtConceptualCapability__equal', equal)
        object.__setattr__(self, 'width', width)
        from util import TheXMLConfig
        form = width
        if TheXMLConfig.get('architecture.data.dataType', default=None) == 'embedding':
            form = min(width, int(TheXMLConfig.space('PartSpace', 'nDim')))
        object.__setattr__(self, '_ThoughtConceptualCapability__form_width', form)

    def containment(self, left, right):
        """Coverage and explicit opposition on the same structural basis."""
        from CodeMereology import degree
        start = object.__getattribute__(self, '_ThoughtConceptualCapability__form_width')
        if start == self.width:
            return None
        member, _ = left[start:].chunk(2)
        support, against = right[start:].chunk(2)
        if not bool(member.any()):
            return None
        return float(degree(member, support)), float(degree(member, against))

    def extent(self, value):
        """Independent lane magnitudes; form directions carry no negative pole."""
        form = object.__getattribute__(self, '_ThoughtConceptualCapability__form_width')
        if form == self.width:
            norm = value.norm().clamp(0, 1).detach()
            return dict(value=value.detach(),
                        support_true=norm if norm.device.type != 'cpu' else float(norm),
                        support_false=0.)
        positive, negative = value[form:].chunk(2, -1)
        pair = torch.stack((positive.norm(), negative.norm())).clamp(0, 1).detach()
        if pair.device.type != 'cpu':
            return dict(value=value.detach(), support_true=pair[0], support_false=pair[1])
        st, sf = pair.tolist()
        return dict(value=value.detach(), support_true=float(st), support_false=float(sf))

    def negate(self, value):
        from MeaningCodes import exchange
        form = object.__getattribute__(self, '_ThoughtConceptualCapability__form_width')
        return value.detach().clone() if form == self.width else torch.cat((value[:form], exchange(value[form:])))

    def matches(self, space):
        """Private registry identity check; it is not semantic input."""
        return object.__getattribute__(
            self, '_ThoughtConceptualCapability__space') is space

    def order(self, reference):
        space = object.__getattribute__(self, '_ThoughtConceptualCapability__space')
        allocator = getattr(space, '_concept_allocator', None)
        if allocator is None:
            raise ValueError('concept order owner unavailable')
        cid = concept_reference(reference)[1]
        return int(allocator.order_of(cid))  # Unknown remains -1; a raise flag is not an order.

    def payload(self, reference, *, work=None):
        if work is not None:
            work.require('payload')
        space = object.__getattribute__(self, '_ThoughtConceptualCapability__space')
        row = _existing_row(space, reference)
        value = _payload_row(space, row)
        if value.ndim != 1 or int(value.numel()) != self.width:
            raise ValueError('thought conceptual payload differs from the full width')
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError('thought conceptual payload must be finite')
        return value

    def equal(self, left, right):
        if left.shape != right.shape or int(left.shape[-1]) != self.width:
            raise ValueError('thought equality requires equal full-width concepts')
        equal = object.__getattribute__(self, '_ThoughtConceptualCapability__equal')
        value = equal(left.detach(), right.detach())
        if torch.is_tensor(value):
            value = value.detach().item()
        value = float(value)
        if not 0.0 <= value <= 1.0:
            raise ValueError('thought equality capability returned an invalid score')
        return value

    def boundary_whole(self, left, right, *, references=None):
        space = object.__getattribute__(self, '_ThoughtConceptualCapability__space')
        if references is not None:
            from CodeProjection import boundary_witnesses
            a, b = (concept_reference(ref)[1] for ref in references)
            answer = boundary_witnesses(space, a, b, left)
            if answer is not None:
                return answer
        return space.boundary_whole(left, right)

    def raw_space(self):
        return object.__getattribute__(self, '_ThoughtConceptualCapability__space')

    def quantize(self, *args, **kwargs):
        raise ValueError('quantize thought is retired; all-concept symbolization is future work')

    def intuition(self, operand, *, row, work):
        from IntuitionField import read
        owner = object.__getattribute__(self, '_ThoughtConceptualCapability__space')
        prediction = read(owner, row=row, work=work, operand=operand)
        return prediction, bool(getattr(owner, '_concept_prediction_open', False))

    def implication(self, meaning, frames, *, row, work, premise):
        from Intuition import execute
        return execute(object.__getattribute__(self, '_ThoughtConceptualCapability__space'),
                       meaning, frames, row=row, work=work, premise=premise)

    def intuition_selection(self, term):
        from Intuition import selected, proof
        with torch.no_grad():
            owner = object.__getattribute__(self, '_ThoughtConceptualCapability__space')
            meaning, pair = selected(owner, term)
            return meaning, pair, proof(owner, term, accepted=True)


class ThoughtTaxonomyCapability:
    """Read-only bounded taxonomy traversal over one native conceptual owner."""

    __slots__ = ('__space',)

    def __init__(self, space):
        object.__setattr__(self, '_ThoughtTaxonomyCapability__space', space)

    def evidence(self, part, whole, *, max_nodes, max_records, max_steps,
                 max_expansions, work):
        space = object.__getattribute__(self, '_ThoughtTaxonomyCapability__space')
        nodes, records = capture_limits(work, max_nodes, max_records)
        view = capture_taxonomy(
            object.__getattribute__(self, '_ThoughtTaxonomyCapability__space'),
            max_nodes=nodes, max_records=records, focus=(part, whole), work=work)
        result = view.part_of(part, whole, max_steps=max_steps,
            max_expansions=max_expansions, work=work)
        names = getattr(space._concept_allocator, 'formal_arguments', {})
        result['formal_arguments'] = tuple((name,cid) for name,cid in names.items()
            if any(cid in (edge.part[1],edge.whole[1]) for edge in result['path']))
        return _detach_boundary_value(result)


    def neighbors(self, reference, *, direction, max_nodes, max_records,
                  max_expansions, work):
        """Return bounded up/down neighbors for a grammar-open part role."""
        if direction not in ('up', 'down'):
            raise ValueError('thought taxonomy neighbor direction is invalid')
        nodes, records = capture_limits(work, max_nodes, max_records)
        view = capture_taxonomy(
            object.__getattribute__(self, '_ThoughtTaxonomyCapability__space'),
            max_nodes=nodes, max_records=records, focus=(reference,), work=work)
        edges = view.neighbors(reference, direction=direction)
        values, incomplete, unavailable = [], list(view.incomplete), []
        expanded = 0
        for index, edge in enumerate(edges):
            if index >= max_expansions:
                incomplete.append('traversal_limit')
                break
            if not work.consume('expansion'):
                incomplete.append('work_budget')
                break
            expanded += 1
            # Capture the answer atom inside the selected, metered reader.
            # Output and checkpoint replay must not perform a later lookup.
            if not work.consume('payload'):
                incomplete.append('work_budget')
                break
            target = edge.whole if direction == 'up' else edge.part
            space = object.__getattribute__(self, '_ThoughtTaxonomyCapability__space')
            try:
                row = _existing_row(space, target)
            except ValueError:
                # Taxonomy can name a structural concept before that concept
                # owns a numerical payload. Preserve the missing reference
                # and incompleteness; do not allocate, invent a value or abort
                # the controller's otherwise valid bounded read.
                unavailable.append(target)
                incomplete.append('unavailable_concept_payload')
                continue
            atom = _payload_row(space, row)
            values.append({
                'reference': target,
                'value': atom,
                'source': edge,
                'trust': 1.0,
            })
        return _detach_boundary_value({
            'value': tuple(values),
            'incomplete': tuple(dict.fromkeys(incomplete)),
            'nodes_scanned': view.nodes_scanned,
            'records_scanned': view.records_scanned,
            'edges_expanded': expanded,
            'unavailable_references': tuple(unavailable),
        })


def _requested_relation(pattern):
    """Read the same explicit or grammatical predicate for lookup and fallback."""
    from ThoughtReferences import bindings
    from ClauseRow import predicate_relation
    data = bindings(pattern)
    relation = data.get('_query_relation') or ('equal' if data.get('_equality') else None)
    if relation is not None:
        return relation
    predicate = pattern.role_refs[1]
    return predicate_relation(predicate[1]) if predicate and predicate[:1] == ('sym',) else None


class ThoughtLTMCapability:
    """Narrow LTM/episode/prediction reader used only at a thought boundary."""

    __slots__ = ('__store', '__equal', '__tau', '__memory',
                 '__discourse', '__row', '__expected', '__reference_close', '__reference_decisions')

    from MemoryActivity import read_stream as _read_stream

    def __init__(self, *, store, equal, tau_id,
                 memory=None, discourse=None, row=0, reference_close=None,
                 reference_decisions=None, expected=(), expected_scores=None):
        if not callable(store) or not callable(equal):
            raise TypeError('thought LTM capability requires bounded reader callables')
        object.__setattr__(self, '_ThoughtLTMCapability__store', store)
        object.__setattr__(self, '_ThoughtLTMCapability__equal', equal)
        object.__setattr__(self, '_ThoughtLTMCapability__tau', float(tau_id))
        object.__setattr__(self, '_ThoughtLTMCapability__memory', memory)
        object.__setattr__(self, '_ThoughtLTMCapability__discourse', discourse)
        object.__setattr__(self, '_ThoughtLTMCapability__row', int(row))
        object.__setattr__(self, '_ThoughtLTMCapability__expected',
                           tuple(expected) if expected_scores is None else expected_scores)
        object.__setattr__(self, '_ThoughtLTMCapability__reference_close', reference_close)
        object.__setattr__(self, '_ThoughtLTMCapability__reference_decisions', reference_decisions)

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def implication_rules(self, *, max_records, work):
        """Only rules indexed by the expected knowing; every row read is metered."""
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        if store is None:
            return ()
        owner_ref = getattr(store, '_concept_owner', None)
        owner = None if owner_ref is None else owner_ref()
        if owner is None:
            return ()
        from Memory import SYMBOL
        rows = []
        index_limit = min(max_records, work.remaining // 4)
        expected = object.__getattribute__(self, '_ThoughtLTMCapability__expected')
        if not index_limit:
            return ()
        # A typed implication proof alone needs the bounded host addresses.
        ranked = (expected.argsort(descending=True, stable=True)[:index_limit].tolist()
                  if torch.is_tensor(expected) else expected[:index_limit])
        for row in ranked:
            if not work.consume('index'):
                break
            cid = owner.concept_id_at_row(row)
            if cid is not None:
                rows.extend(store.parts.rows_referencing(SYMBOL, cid))
        result = []
        # Reserve a share of the same meter for the selected definitions.
        limit = min(max_records, work.remaining // 3)
        for symbol in dict.fromkeys(rows):
            if len(result) >= limit or not work.consume('record'):
                break
            frame = store.part_row(symbol, reading='part')
            if any(frame['evidence']):
                result.append(frame)
        return tuple(result)

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def bind_reference(self, meaning, role, *, max_records, work):
        """Read only situated frames and this episode's already held rows."""
        resolver = object.__getattribute__(self, '_ThoughtLTMCapability__reference_close')
        if resolver is None:
            return dict(value=meaning, meaning=meaning, binding_role=role,
                support_true=0., support_false=0., incomplete=('no_accessible_individual',))
        from ReferenceContext import SituationFrame
        from ThoughtReferences import bindings
        discourse = object.__getattribute__(self, '_ThoughtLTMCapability__discourse')
        row = object.__getattribute__(self, '_ThoughtLTMCapability__row')
        frames = []
        for frame in (() if discourse is None else discourse.situation_references(row))[:max_records]:
            work.require('record')
            frames.append(frame)
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        references = [frame['occurrence'] for frame in self.held_frames()]
        own = bindings(meaning).get('_query_occurrence')
        if own is not None:
            references.append(own)
        seen = {frame.row_id for frame in frames}
        for occurrence in references:
            if len(frames) >= max_records:
                break
            index = store.location(occurrence) if store is not None else None
            if isinstance(index, int) and store.row_name(index) not in seen:
                work.require('record')
                frames.append(SituationFrame.from_row(store.row(index)))
                seen.add(store.row_name(index))
        return resolver.bind_site(meaning, role, tuple(frames), stream=row,
            decisions=object.__getattribute__(self, '_ThoughtLTMCapability__reference_decisions'))

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def held_frames(self, limit=32):
        memory = object.__getattribute__(self, '_ThoughtLTMCapability__memory')
        read = getattr(memory, 'retrieved_frames', None)
        return read(b=object.__getattribute__(self, '_ThoughtLTMCapability__row'), limit=limit) if callable(read) else ()

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def _cued(self, description, *, max_records, work, references=(), role_mask=None):
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        from Memory import IdeaRows
        if not isinstance(store, IdeaRows):
            return {'value': (), 'records_scanned': 0, 'incomplete': ('unavailable_ltm',)}
        from EpisodicMemory import recall, stm_key, held_rows, stm_address
        owner_ref = getattr(store, '_concept_owner', None)
        owner = None if owner_ref is None else owner_ref()
        scoped = tuple(dict.fromkeys((*references, *(ref for ref in description.role_refs if ref is not None))))
        occupied = description.role_mask if role_mask is None else role_mask
        found = dict(value=(), records_scanned=0, incomplete=())
        if owner is not None and bool(occupied.any()):
            # The key is the most recent STM, the top of its stack (rule 60),
            # whatever the request; a row STM already holds is left out.
            row = object.__getattribute__(self, '_ThoughtLTMCapability__row')
            stm = getattr(owner, 'stm', None)
            cue = stm_key(store, stm, row, work=work)
            found = recall(store,cue,stream=row,max_records=max_records,work=work,references=scoped,
                          excluded=held_rows(store, stm, row), **stm_address(stm, row))
        result = store.cued_rows(description,
            references=scoped,
            retrieved=tuple(frame['occurrence'] for frame in self.held_frames()),
            episodic_frames=found['value'],
            stream=object.__getattribute__(self, '_ThoughtLTMCapability__row'),
            max_records=max_records, work=work, role_mask=role_mask)
        return dict(result, episodic_frames=found['value'],
            records_scanned=found['records_scanned'] + result['records_scanned'],
            incomplete=tuple(dict.fromkeys((*found['incomplete'], *result['incomplete']))))

    def _timeline_read(self, description, *, max_records, work, references=()):
        from ThoughtReferences import bindings
        if bindings(description).get('_query_event') is None:
            return None
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        if store is None or not callable(getattr(store, '_concept_owner', None)):
            return None
        from TimelineRead import read
        return read(store, description, max_records=max_records, work=work,
            fallback=lambda clean: self._cued(clean, max_records=max_records,
                                              work=work, references=references))

    def _region_evidence(self, description, *, max_records, work):
        from ExtendedRecall import forest, matches, pervasion
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        owner_ref = getattr(store,'_concept_owner',None)
        owner = None if owner_ref is None else owner_ref()
        if owner is None:
            return dict(existence=(0.,0.),pervasion=(0.,0.),exact=(0.,0.),witnesses=(),
                        existence_witnesses=((),()),exact_witnesses=((),()),pervasion_witnesses=((),()),
                        records_scanned=0,incomplete=('unavailable_ltm',))
        start = max(0,len(store)-store.ltm_window)
        # A zero entry contributes zero for every question. No generate walk
        # or decoded row is needed to establish this sparse product.
        values = store.episodic_values
        # Empty windows are common. Reuse the answer across queries until
        # an append, overwrite, checkpoint load or window change.
        stamp = None if values.is_inference() else (id(values), values._version, start, len(store))
        cached = store.__dict__.get('_query_content')
        if stamp is not None and cached is not None and cached[0] == stamp:
            has_content = cached[1]
        else:
            has_content = (start < len(store) and not getattr(store, 'empty_episodes', lambda: False)()
                           and bool(values[start:len(store)].any()))
            if stamp is not None:
                store.__dict__['_query_content'] = stamp, has_content
        results = matches(store,forest(owner,description,work=work) if has_content else ())
        addressed, incomplete = [], []
        values, winners = [0.] * 4, [-1] * 4
        if len(results.ids) and has_content:
            from ExtendedRecall import occurrence_winners
            from MemoryActivity import accessed
            rows, best, degrees, cutoff = occurrence_winners(
                store.trust[results.ids][None], results.values[None],
                results.ids.new_tensor([max_records]), results.ids.new_tensor([work.remaining]))
            # Only the typed proof adapter needs occurrence objects. Keep
            # offsets relative to the bounded window and retain fp64 inputs.
            facts = torch.cat((rows[0], best[0], cutoff, degrees[0].to(
                torch.float64 if degrees.dtype == torch.float64 else torch.float32))).tolist()
            addressed = [start + int(offset) for offset in facts[:4] if offset >= 0]
            winners = [int(offset) for offset in facts[4:8]]
            values = facts[9:]
            if facts[8]:
                incomplete.append('record_limit' if facts[8] == 1 else 'work_budget')
            work.require('record', len(addressed))
            for row in addressed:
                accessed(store, row)
        def admitted(lane):
            offset = winners[lane]
            return values[lane], (store.occurrence_of(start + offset),) if offset >= 0 else ()
        exact, exact_witnesses = zip(admitted(0), admitted(1))
        luminous, existence_witnesses = zip(admitted(2), admitted(3))
        proof = pervasion(owner,description,work=work,max_records=max_records)
        pervasion_witnesses = tuple(tuple(edge.owner for edge in proof.get(name,()))
            for name in ('path','against_path'))
        return dict(existence=luminous,exact=exact,
            pervasion=(proof['support_true'],proof['support_false']),
            witnesses=(*tuple(store.occurrence_of(row) for row in addressed),
                       *pervasion_witnesses[0],*pervasion_witnesses[1]),
            existence_witnesses=existence_witnesses,exact_witnesses=exact_witnesses,
            pervasion_witnesses=pervasion_witnesses,
            records_scanned=len(addressed)+proof.get('records_scanned',0),
            incomplete=tuple(dict.fromkeys((*incomplete,*proof.get('incomplete',())))))

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def existence_evidence(self, description, *, max_records, work):
        timelines = self._timeline_read(description, max_records=max_records, work=work)
        if timelines is not None:
            from TimelineRead import evidence
            return evidence(timelines, description)
        result = self._region_evidence(description,max_records=max_records,work=work)
        positive,negative = result['existence']
        return dict(result,support_true=positive,support_false=negative,
                    familiarity=max(positive,negative),meaning=description.detached())

    def _deductive_evidence(self, description, *, max_records, work):
        result = self._region_evidence(description,max_records=max_records,work=work)
        positive = max(result['pervasion'][0],result['exact'][0])
        negative = max(result['pervasion'][1],result['existence'][1])
        positive_refs = (result['pervasion_witnesses'][0] if result['pervasion'][0] > result['exact'][0]
                         else result['exact_witnesses'][0])
        negative_refs = (result['pervasion_witnesses'][1] if result['pervasion'][1] > result['existence'][1]
                         else result['existence_witnesses'][1])
        return dict(result,value=(),frames=(),result_kind='set',support_true=positive,
            support_false=negative,analogy=result['existence'],meaning=description.detached(),
            witnesses=tuple(dict.fromkeys((*positive_refs,*negative_refs))))

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def end_evidence(self, reference, *, max_records, work):
        """Read the two poles of one addressed ended clause, under the same bound."""
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        from Memory import IdeaRows
        if not isinstance(store, IdeaRows) or store.location(reference) is None:
            raise ValueError('ended clause occurrence is unavailable')
        if not max_records:
            raise ValueError('ended clause is unavailable within the query read limit')
        work.require('record')
        index = store.location(reference)
        if isinstance(index, int):
            from MemoryActivity import accessed
            accessed(store, index)
        retained = store.row(index)
        meaning = retained['meaning']
        if meaning is None:
            raise ValueError('ended clause metadata is unavailable')
        positive, negative = retained['evidence']
        return dict(value=meaning, support_true=positive, support_false=negative, meaning=meaning,
                    occurrence=reference, witnesses=(reference,), trust=retained['trust'],
                    records_scanned=1, incomplete=())

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def best_match(self, pattern, *, max_records, work, references=()):
        """Read the question's extension or its explicitly declared relation."""
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        from ThoughtReferences import bindings, open_slots, unresolved_operands_match
        timelines = self._timeline_read(pattern, max_records=max_records, work=work, references=references)
        if timelines is not None:
            from TimelineRead import evidence
            abstract = timelines['order'] > 0
            scoped = tuple(tuple(row for row in records if row.get('alternative_event', row['order'] > 0) == abstract)
                           for records in timelines['groups'])
            return evidence(dict(timelines, groups=scoped), pattern)
        data = bindings(pattern)
        relation = _requested_relation(pattern)
        if relation == 'truth':
            return self.premise_evidence(pattern.role_refs[0], max_records=max_records, work=work)
        if relation == 'part' and not open_slots(pattern):
            # A request for an explicitly named relation can read that
            # statement itself by its two exact ends. Its returned rule is
            # still available to infer; a geometric analogy supplies none.
            direct = self.relation_evidence(relation,pattern.role_refs[0],pattern.role_refs[2],
                max_records=max_records,work=work,excluded=tuple(data.get('_query_exclude',())))
            from ExtendedRecall import orient_relation
            direct = orient_relation(pattern,direct)
            result = self._deductive_evidence(pattern,max_records=max_records,work=work)
            if not direct['frames']:
                return result
            witnesses = tuple(dict.fromkeys((*result['witnesses'],*direct['witnesses'])))
            return dict(result,value=direct['value'],frames=direct['frames'],meaning=direct['meaning'],
                support_true=max(result['support_true'],direct['support_true']),
                support_false=max(result['support_false'],direct['support_false']),
                exact=tuple(max(result['exact'][i],direct[name]) for i,name in
                            enumerate(('support_true','support_false'))),witnesses=witnesses,
                records_scanned=result['records_scanned']+direct['records_scanned'],
                incomplete=tuple(dict.fromkeys((*result['incomplete'],*direct['incomplete']))))
        if relation is not None:
            excluded = tuple(dict.fromkeys((*data.get('_query_exclude', ()),
                *((data['_query_occurrence'],) if data.get('_query_occurrence') is not None else ()))))
            result = self.relation_evidence(relation, pattern.role_refs[0],
                pattern.role_refs[2], max_records=max_records, work=work, excluded=excluded)
            from ExtendedRecall import orient_relation
            result = orient_relation(pattern,result)
            if data.get('_query_components'):
                result = self._with_components(result, max_records=max_records, work=work)
            return result
        if not open_slots(pattern):
            return self._deductive_evidence(pattern,max_records=max_records,work=work)
        mask = pattern.role_mask.clone()
        for _kind, role in open_slots(pattern):
            mask[role] = False
        if not bool(mask.any()):
            # A lone unfilled name supplies no retained role to match. A
            # primed row is not evidence for an unconstrained wildcard;
            # selecting an antecedent belongs to bind's location menu.
            return dict(value=(), frames=(), result_kind='set', support_true=0.,
                support_false=0., witnesses=(), records_scanned=0, incomplete=())
        clean = replace(pattern, bindings={key: value for key, value in data.items()
                                           if not key.startswith('_')})
        found = self._cued(clean, max_records=max_records, work=work, references=references,
                           role_mask=mask)
        tau = object.__getattribute__(self, '_ThoughtLTMCapability__tau')
        excluded = set(data.get('_query_exclude', ()))
        if data.get('_query_occurrence') is not None:
            excluded.add(data['_query_occurrence'])
        free = [role for kind, role in open_slots(pattern) if kind != 'evidence']
        def can_answer(row):
            meaning = row['meaning']
            marked = dict(bindings(meaning).get('_unresolved_operands', ()))
            if not marked or not free:
                return True
            if data.get('_equality') and bindings(meaning).get('_equality') and len(free) == 1 and free[0] in (0, 2):
                region = pattern.role_refs[2-free[0]]
                return any(answer not in marked and meaning.role_refs[source] == region
                           for source, answer in ((0, 2), (2, 0)))
            return unresolved_operands_match(pattern, meaning) and not any(role in marked for role in free)
        candidates = tuple(row for row in found['value']
                           if row['match'] >= tau
                           and row['occurrence'] not in excluded and can_answer(row))
        # Recall retains the matched episode. An open operand is not
        # converted into a new point here; subsequent thinking reads STM.
        return dict(value=None, frames=candidates, result_kind='set',
            support_true=0., support_false=0.,
            witnesses=tuple(frame['occurrence'] for frame in candidates),
            records_scanned=found['records_scanned'], incomplete=found['incomplete'],
            episodic_frames=found.get('episodic_frames', ()))

    def _with_components(self, result, *, max_records, work):
        """Read chains and their identity-bound values on the same meter."""
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        from ChainRead import components as read_components
        components, scanned, missing = read_components(store,
            [frame['occurrence'] for frame in result.get('frames', ())],
            max_records=max_records, work=work, scanned=result.get('records_scanned', 0))
        incomplete = [*result.get('incomplete', ()), *missing]
        from ChainRead import envelope
        from IdentityRows import coordinates
        from ThoughtReferences import bindings
        owner = store._concept_owner()
        references = dict.fromkeys(ref for frame in result.get('frames', ())
            for ref in frame['meaning'].role_refs if ref is not None)
        references.update(dict.fromkeys(ref for item in components.values() for ref in item['operands']))
        values, identities, evaluations = {}, {}, {}
        for reference in references:
            location = store.location(reference)
            if isinstance(location, tuple):
                continue  # a chain has no composed value
            if scanned >= max_records or not work.consume('record'):
                incomplete.append('identity_read_limit')
                break
            scanned += 1
            if location is None:
                value = store._concept_point(reference[1]) if reference[0] == 'sym' else None
            else:
                value = store.slots[location]
                meaning = store.raw_meaning_of(location)
                identity = store.referent_of(location)
                if identity is not None:
                    token = owner.mtm.token_of(identity)
                    entry = owner.mtm.entries.get(token)
                    held = None if entry is None or entry.pending else owner.mtm.value_of(token)
                    if held is not None:
                        identities[reference] = dict(reference=token,
                            meaning=ConceptualMeaning.from_description(held.detach()))
                    before = store._concept_point(identity[1]) if identity[0] == 'sym' else None
                    after = value
                    if entry is not None:
                        for event in reversed(entry.events):
                            if scanned >= max_records or not work.consume('record'):
                                incomplete.append('identity_read_limit')
                                break
                            scanned += 1
                            if event.occurrence == reference and event.role == 0:
                                before, after = event.before, owner.mtm.event_value(event)
                                break
                    if before is not None and after is not None:
                        # Event operands now arrive from stamped chunks.
                        # The content kernel consumed neither percept band;
                        # its numerical witness must use that same input.
                        before,after = before.detach().clone(),after.detach().clone()
                        if store.when_start is not None:
                            start,end = store.when_start-WHERE_WIRES,store.when_start+4
                            before[start:end] = 0
                            after[start:end] = 0
                        evaluations[reference] = dict(identity=identity,
                            before=before, after=after,
                            native=identity[0] == 'sym')
            if value is not None:
                values[reference] = coordinates(owner, value).clone()
        return dict(result, components=components, records_scanned=scanned,
                    evaluation_values=values, identities=identities,
                    evaluations=evaluations,
                    incomplete=tuple(dict.fromkeys(incomplete)))

    def truth_evidence(self, description, *, max_records, work):
        timelines = self._timeline_read(description, max_records=max_records, work=work)
        if timelines is not None:
            from TimelineRead import evidence
            return evidence(timelines, description, every=timelines['order'] > 0)
        result = self.best_match(description, max_records=max_records, work=work)
        if result['frames']:
            result['trust'] = result['frames'][0]['trust']
        return result

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def premise_evidence(self, reference, *, max_records, work):
        """A proposition's two poles and witnessing occurrence, under the meter."""
        from ThoughtFaces import pair
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        if store is None:
            return pair(frames=(), records_scanned=0)
        if reference and store.location(reference) is not None:
            found = self.end_evidence(reference, max_records=max_records, work=work)
            row = store.row(store.location(reference))
            return dict(found, frames=(row,))
        point = store.point_of_row(reference)
        if point is None:
            return pair(frames=(), records_scanned=0)
        claim = replace(ConceptualMeaning.from_description(point),
                        role_refs=(reference, None, None))
        result = self._deductive_evidence(claim, max_records=max_records, work=work)
        frames = tuple(store.row(store.location(ref)) for ref in result['witnesses']
                       if store.location(ref) is not None)
        return dict(result, frames=frames)

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def relation_evidence(self, relation, left, right, *, max_records, work, excluded=()):
        """Read Part witnesses; argument types determine permissible readings."""
        from ThoughtFaces import pair
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        if store is None:
            return pair(frames=(), incomplete=('unavailable_ltm',), records_scanned=0)
        if relation not in ('part', 'equal', 'implies'):
            raise ValueError('unknown symbolic relation reading')
        candidates, scanned, incomplete = [], 0, []
        from Memory import OCCURRENCE, SYMBOL, RELATION
        def tags(reference):
            if reference is None:
                return ()
            if reference[0] == 'ltm' and reference[1] == store.address_domain:
                return ((OCCURRENCE, reference[-1]),)
            if reference[0] == 'sym':
                # Shared handles can be an endpoint concept or a nested
                # pair. The envelope names that handle; the stored pair
                # retains which of its declared uses it owns.
                return (((RELATION, reference[1]), (SYMBOL, reference[1]))
                        if store.parts.contains(reference[1]) else ((SYMBOL, reference[1]),))
            return ()
        lrefs, rrefs = tags(left), tags(right)
        if left is not None and not lrefs or right is not None and not rrefs:
            symbols = ()
        elif lrefs and rrefs:
            selected = next((row for lref in lrefs for rref in rrefs
                if (row := store.parts.find(lref, rref)) is not None), None)
            if selected is None and relation == 'equal':
                selected = next((row for lref in lrefs for rref in rrefs
                    if (row := store.parts.find(rref, lref)) is not None), None)
            symbols = () if selected is None else (selected,)
        elif lrefs or rrefs:
            symbols = tuple(dict.fromkeys(row for ref in (lrefs or rrefs)
                for row in store.parts.rows_referencing(*ref)))
        else:
            symbols = ()
        for symbol in symbols:
            if scanned >= max_records or not work.consume('record'):
                incomplete.append('work_budget' if work.remaining == 0 else 'capture_limit')
                break
            scanned += 1
            row = store.part_row(symbol, reading='part')
            if row['occurrence'] in excluded or not any(row['evidence']):
                continue
            if relation == 'equal' and 'equality' not in row['readings']:
                continue
            if relation == 'implies' and 'conditional' not in row['readings']:
                continue
            if relation != 'part':
                from ClauseRow import predicate_point, predicate_identity
                meaning = row['meaning']
                roles = meaning.roles.clone()
                roles[1] = predicate_point(relation, roles[1])
                marks = dict(meaning.bindings)
                if relation == 'equal':
                    marks['_equality'] = True
                row = dict(row, meaning=replace(meaning, roles=roles,
                    role_refs=(meaning.role_refs[0], ('sym', predicate_identity(relation)), meaning.role_refs[2]),
                    bindings=marks))
            refs = row['meaning'].role_refs
            direct = (left is None or refs[0] == left) and (right is None or refs[2] == right)
            reverse = relation == 'equal' and (left is None or refs[2] == left) and (right is None or refs[0] == right)
            from ThoughtReferences import bindings
            unresolved = dict(bindings(row['meaning']).get('_unresolved_operands', ()))
            # A fixed unresolved reference can match itself; it cannot supply
            # the missing endpoint of a query in the other direction.
            direct &= (left is not None or 0 not in unresolved) and (right is not None or 2 not in unresolved)
            reverse &= (left is not None or 2 not in unresolved) and (right is not None or 0 not in unresolved)
            if direct or reverse:
                temporal = ()
                if relation == 'implies' and all(store.location(ref) is not None for ref in (refs[0], refs[2])):
                    # The order of two events is the order the store wrote
                    # them in: its row names run in that order.
                    if scanned >= max_records or not work.consume('record'):
                        incomplete.append('temporal_work_budget')
                        continue
                    scanned += 1
                    if refs[0][-1] > refs[2][-1]:
                        incomplete.append('reversed_event_order')
                        continue
                    temporal = (refs[0], refs[2])
                candidates.append(dict(row, temporal_witnesses=temporal, match=1.))
        best = max(candidates, key=lambda row: max(row['evidence'])) if candidates else None
        frames = () if best is None else (best,)
        positive, negative = (0., 0.) if best is None else best['evidence']
        if left == right and left is not None and relation in ('part', 'equal'):
            positive = 1.
        return pair(frames, positive, negative, frames=frames,
                    meaning=None if best is None else best['meaning'],
                    witnesses=() if best is None else (best['occurrence'], *best.get('temporal_witnesses', ())),
                    result_kind='set', records_scanned=scanned, incomplete=tuple(incomplete))

    def retrieve(self, question, *, max_records, work, references=()):
        """Return the matching conceptual members and their own evidence.

        Several answers form a temporary whole. Addresses and external trust
        remain provenance; neither replaces a member's conceptual content or
        its ended identification poles.
        """
        result = self._cued(question, max_records=max_records, work=work,
                            references=references)
        tau = object.__getattribute__(self, '_ThoughtLTMCapability__tau')
        frames = tuple(record for record in result['value'] if record['match'] >= tau)
        positive = negative = 0.
        for record in frames:
            poles = record['evidence']
            if record['meaning'].polarity != question.polarity:
                poles = poles[::-1]
            positive, negative = max(positive, poles[0]), max(negative, poles[1])
        return dict(result, value=frames, frames=frames, result_kind='set',
                    support_true=positive, support_false=negative,
                    write_target=Mind.SERIAL.value, evidence_kind='retrieval')

    def resolve_description(self, reference, *, row, max_records, work):
        memory = object.__getattribute__(self, '_ThoughtLTMCapability__memory')
        if isinstance(reference, tuple) and reference and reference[0] == 'thought':
            if memory is None:
                raise ValueError('thought occurrence owner is unavailable')
            value, scanned = memory.resolve_thought(
                reference, b=row, max_records=max_records, work=work)
            return value.detached(), scanned
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        from Memory import IdeaRows
        if (isinstance(reference, tuple) and len(reference) == 2
                and reference[0] == 'sym' and type(reference[1]) is int):
            if (isinstance(store, IdeaRows) and store.parts.contains(reference[1])
                    and max_records):
                work.require('record')
                return store.meaning_of(reference).detached(), 1
            raise ValueError('description chain reference is unavailable within the query read limit')
        if (not isinstance(reference, tuple) or len(reference) != 3
                or reference[0] != 'ltm' or not isinstance(reference[1], str)
                or type(reference[2]) is not int or reference[2] < 0):
            raise TypeError('description argument requires an existing occurrence reference')
        if (not isinstance(store, IdeaRows)
                or store.address_domain != reference[1]):
            raise ValueError('description occurrence namespace is unavailable')
        # Description addresses are owner-given cue metadata, not a store
        # scan. A bounded direct read prepares what/exist/arma only.
        index = store.location(reference)
        if index is not None and max_records:
            work.require('record')
            value = store.meaning_of(index)
            if value is not None:
                return value.detached(), 1
        raise ValueError('description occurrence is unavailable within the query read limit')

    @_read_stream(attribute='_ThoughtLTMCapability__row')
    def recall(self, pattern, *, max_records, work, references=(), where=None, cache=True):
        """Read semantic content with its scope, and recall matching episodes.

        A field cues episodic readings. A proposition takes the operated
        extension and keeps existence, exact-content evidence and pervasion
        distinct. Rows share one history.
        """
        from Understanding import ConceptualField
        from EpisodicMemory import recall, stm_key, held_rows, stm_address
        store = object.__getattribute__(self, '_ThoughtLTMCapability__store')()
        stream = object.__getattribute__(self, '_ThoughtLTMCapability__row')
        owner_ref = getattr(store, '_concept_owner', None)
        owner = None if owner_ref is None else owner_ref()
        stm = getattr(owner, 'stm', None)
        held = held_rows(store, stm, stream)
        # The key is the top of STM's stack, whatever the pattern (rule 60):
        # a question when one is there, or any other idea.
        located = where is not None
        cue = stm_key(store, stm, stream, work=work)
        # The place of the top of STM can refine a content query. Only a
        # requested location can initiate an address-only search; a time
        # is matched as content, through the whole intension.
        address = dict(where=where) if located else (stm_address(stm, stream) if cue else {})
        if (not cue and not located and store is not None and hasattr(stm, 'state')
                and 0 <= stream < stm.state[0].shape[0]):
            from Memory import STMChunks
            state = stm.state
            top = int(STMChunks.at(state)[stream])
            if top >= 0:
                cue = state[STMChunks.BUFFER][stream, top]
        matched = recall(store, cue, stream=stream,
                        max_records=min(1, max_records), work=work, references=references,
                        excluded=held, **address)
        if located or isinstance(pattern, ConceptualField):
            found = matched
            frames = found['value']
        else:
            # A question's readers by address, and its answer filter over
            # the rows the key ranks, choose first; where they find nothing
            # the top row by the key is pushed.
            found = self.best_match(pattern, max_records=max_records, work=work,
                                    references=references)
            # An episodic near match cannot supply a missing conditional
            # or override the order of its two event occurrences.
            frames = found.get('frames', ())
            if _requested_relation(pattern) != 'implies':
                frames = frames or found.get('episodic_frames', ()) or matched['value']
            found = dict(found, records_scanned=found.get('records_scanned', 0) + matched['records_scanned'],
                         incomplete=tuple(dict.fromkeys((*found.get('incomplete', ()), *matched['incomplete']))))
        # The top row, one STM does not already hold, is pushed onto the
        # stack; the answer is read from the top of the stack after it.
        frames = tuple(frame for frame in frames if store.location(frame['occurrence']) not in held)
        ranked = sorted(range(len(frames)), key=lambda i: -float(frames[i].get('match', 0.)))
        frames = tuple(frames[i] for i in ranked[:1])
        missing = store.push_recalled(frames[0], work=work, stream=stream, cache=cache) if frames else ()
        # The metadata records the read; no semantic result is manufactured.
        result = {name: value for name, value in found.items() if name not in
                  ('value', 'meaning', 'answer_operand', 'answer_candidates', 'binding_value', 'reference')}
        return dict(result, value=None, frames=frames, result_kind='set',
            pushed=bool(frames) and 'held_in_stm' not in missing and 'stm_tree_full' not in missing,
            incomplete=tuple(dict.fromkeys((*found.get('incomplete', ()), *missing))))

    def lookup(self, *args, **kwargs):
        raise ValueError('lookup is retired; use recall')

    def what(self, *args, **kwargs):
        raise ValueError('LTM what is retired; use recall')

    def expectation(self, row, *, work):
        return None  # Sentence prediction is retired; no replacement prior.


def _vector(context, value):
    if torch.is_tensor(value):
        return value
    if context.work is not None:
        context.work.require("payload")
    if isinstance(context, ThoughtGrammarContext):
        payload = getattr(context.conceptual_space, 'payload', None)
        if not callable(payload):
            raise ValueError('thought conceptual capability does not admit payload reads')
        vector = payload(value, work=context.work)
        if not torch.is_tensor(vector) or vector.ndim != 1:
            raise ValueError('thought conceptual payload capability returned no full vector')
        if not bool(torch.isfinite(vector).all()):
            raise FloatingPointError('thought native concept payload must be finite')
        return vector
    space = _concept_space(context)
    row = _existing_row(space, value)
    vector = _payload_row(space, row)
    if not bool(torch.isfinite(vector).all()):
        raise FloatingPointError('query native concept payload must be finite')
    return vector






def _part(context, arguments):
    if isinstance(context, ThoughtGrammarContext):
        if len(arguments) == 1:
            role, reference = next(iter(arguments.items()))
            if role not in ('argin1', 'argin2'):
                raise ValueError('thought open part role is invalid')
            neighbors = getattr(context.taxonomy, 'neighbors', None)
            if not callable(neighbors):
                raise ValueError('thought taxonomy capability does not admit neighbors')
            return dict(neighbors(
                reference, direction='up' if role == 'argin1' else 'down',
                max_nodes=context.max_nodes, max_records=context.max_records,
                max_expansions=context.max_expansions, work=context.work),
                evidence_kind='taxonomy', write_target=Mind.KNOWING.value)
        left, right = (_argument(arguments, role) for role in ('argin1', 'argin2'))
        order = getattr(context.conceptual_space, 'order', None)
        conceptual = (torch.is_tensor(left) or torch.is_tensor(right)
                      or (callable(order) and max(order(left), order(right)) == 0))
        if conceptual:
            from Layers import Ops
            left, right = _vector(context, left), _vector(context, right)
            residual = Ops.part(left, right).detach()
            return {'value': residual, 'support_true': float(Ops.part(left, right, scalar=True)),
                    'support_false': 0., 'result_kind': 'concept',
                    'write_target': Mind.SERIAL.value, 'evidence_kind': 'meronymy'}
        evidence = dict(context.taxonomy.evidence(
            left, right, max_nodes=context.max_nodes,
            max_records=context.max_records, max_steps=context.max_steps,
            max_expansions=context.max_expansions, work=context.work))
        # All allocated symbols participate. No path gives zero symbolic
        # inclusion, even though bounded/incomplete traversal remains marked.
        # The selected request already owns both full-width codes. Reuse that
        # content; returning it must not perform a second codebook read merely
        # because taxonomy required its references for the proof.
        held = dict(context.operand_values)
        try:
            part_value = held['argin1'] if 'argin1' in held else _vector(context, left)
            whole_value = held['argin2'] if 'argin2' in held else _vector(context, right)
        except QueryWorkExhausted:
            # Preserve an already completed bounded proof when the remaining
            # allowance cannot also read its content. No extra read is free.
            part_value = whole_value = None
            evidence['incomplete'] = tuple(dict.fromkeys(
                (*evidence.get('incomplete', ()), 'work_budget')))
        evidence.update(value=part_value, whole=whole_value,
                        result_kind='concept', write_target=Mind.SERIAL.value,
                        evidence_kind='taxonomy')
        return evidence
    keyword = {} if context.work is None else {"work": context.work}
    return context.reasoner.taxonomy_evidence(
        arguments[0], arguments[2], max_nodes=context.max_nodes,
        max_records=context.max_records, max_steps=context.max_steps,
        max_expansions=context.max_expansions, **keyword)


def _structure_owner(context):
    space = _concept_space(context)
    if isinstance(space, ThoughtConceptualCapability):
        return object.__getattribute__(space, '_ThoughtConceptualCapability__space')
    model = getattr(getattr(context, 'reasoner', None), 'model', None)
    owner = getattr(model, '_concept_owner', None)
    return owner() if callable(owner) else space


def _neighbors(context, arguments):
    """``parts`` and ``wholes`` read the Sigma and the Pi themselves
    (:mod:`StructureRead`): each reference with its weight, the number by
    which its entry's lanes pass (``swap``), and its words. LTM1's part table stays the
    evidence of ``isPart``'s proofs."""
    from StructureRead import parts, wholes
    role = next(iter(arguments))
    reference = arguments[role]
    owner = _structure_owner(context)
    cid = int(reference[1]) if isinstance(reference, tuple) else int(reference)
    read = wholes if role == 0 else parts
    entries = read(owner, cid, work=context.work)
    values, incomplete = [], []
    for index, entry in enumerate(entries):
        if index >= context.max_expansions:
            incomplete.append('traversal_limit')
            break
        values.append({'reference': entry.reference, 'weight': entry.weight,
                       'swap': entry.swap, 'words': entry.words,
                       'source': entry, 'trust': entry.weight})
    if context.work is not None and getattr(context.work, 'exhausted', False):
        incomplete.append('work_budget')
    return {'value': values, 'incomplete': tuple(dict.fromkeys(incomplete)),
            'nodes_scanned': len(entries), 'records_scanned': 0,
            'edges_expanded': len(values)}


def _equal(context, arguments):
    left, right = (_vector(context, _argument(arguments, role))
                   for role in ('argin1', 'argin2'))
    if left.shape != right.shape:
        raise ValueError('query equality requires equal full concept width')
    if isinstance(context, ThoughtGrammarContext):
        equal = getattr(context.conceptual_space, 'equal', None)
        if not callable(equal):
            raise ValueError('thought conceptual capability does not admit equality')
        score = equal(left, right)
    else:
        score = context.reasoner.equal(left, right)
    return {'value': left.detach().clone(), 'operands': (left, right),
            'support_true': score, 'support_false': 0.0, 'candidates': [],
            'result_kind': 'concept'}




def _quantize(*args, **kwargs):
    raise ValueError('quantize thought helper is retired; use the declared thought faces')


def _not(*args, **kwargs):
    raise ValueError('not thought helper is retired; use the declared thought faces')


def _arma(*args, **kwargs):
    raise ValueError('arma thought helper is retired; use the declared thought faces')


def _ask(context, arguments):
    question = _argument(arguments, 'argin1')
    references = tuple(reference for role, reference in context.operand_references
                       if role == 'argin1' and reference and reference[0] == 'ltm') if isinstance(
                           context, ThoughtGrammarContext) else ()
    if isinstance(context, ThoughtGrammarContext):
        options = dict(max_records=context.max_records, work=context.work)
        if references:
            options['references'] = references
        found = context.ltm.retrieve(question, **options)
        if found['frames'] or not callable(context.continuation):
            return found
        return dict(found, value=context.continuation(question), result_kind='subgoal')
    if not callable(context.schedule_subgoal):
        raise RuntimeError('query what requires the active boundary controller')
    return {'value': context.schedule_subgoal(question)}


@dataclass(frozen=True)
class ThoughtExecutorDescriptor:
    """Non-grammatical capability contract for one canonical thought face.

    Arity, role labels, open-role variants, converse form, and structural rule
    IDs deliberately do not live here.  They are supplied by the immutable
    ``Grammar.thought_operations`` family before this descriptor can be
    exposed at a boundary.
    """
    semantic_id: str
    domain: str
    argument_kinds: tuple
    write_target: Mind
    read_scope: tuple
    write_scope: tuple
    evidence_kind: str
    executor: Callable
    evidence_pair: bool = False
    routing_kind: str | None = None

    content_kind: str = 'concept'
    effect_kind: str | None = None
    effect_forms: tuple = ()
    method_grants: tuple = ()
    continues: bool = False
    open_operands: bool = False
    open_operand_roles: tuple = ()
    predicate_name: str | None = None
    relation_directions: tuple = ()
    taxonomy_by_order: bool = False
    reverse_executor: Callable | None = None

    def __post_init__(self):
        if (not isinstance(self.semantic_id, str)
                or re.fullmatch(r'[A-Za-z_]\w*(?:-\w+)*', self.semantic_id,
                                re.ASCII) is None):
            raise ValueError('thought executor requires a canonical semantic id')
        if not isinstance(self.domain, str) or not self.domain:
            raise ValueError('thought executor requires a domain')
        if (not isinstance(self.argument_kinds, tuple)
                or any(kind not in ('reference', 'description', 'concept', 'meaning')
                       for kind in self.argument_kinds)):
            raise ValueError('thought executor has unsupported argument kinds')
        if not isinstance(self.write_target, Mind):
            raise ValueError('thought executor requires a subsystem write target')
        check_access('thought', self.read_scope, self.write_scope)
        if self.write_target not in self.write_scope:
            raise ValueError('thought effect target must be in its write scope')
        if (not isinstance(self.read_scope, tuple) or not self.read_scope
                or not isinstance(self.write_scope, tuple)
                or not isinstance(self.evidence_kind, str)
                or not self.evidence_kind or not callable(self.executor)):
            raise ValueError('thought executor has an incomplete capability contract')


# Serialized result kinds describe the internal effect record only. Dispatch
# and ownership are constrained by the subsystem write target above.
    @property
    def result_kind(self):
        return self.content_kind

    def permits_open(self, roles):
        return (self.open_operands and len(roles) == 1
                and (not self.open_operand_roles or roles[0] in self.open_operand_roles))

    def kinds_for(self, open_roles=()):
        # Closed part can act on vectors. A grammar-open side enumerates
        # taxonomy neighbors and therefore needs the remaining native name.
        return (('reference',) * len(self.argument_kinds)
                if open_roles and self.open_operands else self.argument_kinds)


from ThoughtFaces import (act as _act, part as _conceptual_part, has_a as _has_a, is_part as _symbolic_part,
    equal as _conceptual_equal, is_equal as _symbolic_equal, implies as _implies,
    infer as _infer, intuit as _intuit, is_true as _is_true, exist as _exist,
    recall as _recall, ask as _ask, negate as _negate, measure as _measure, gain as _gain, bind as _bind,
    reverse_bind as _reverse_bind, define as _define, withhold as _withhold,
    boundary as _boundary, internal_identity as _internal_identity,
    external_identity as _external_identity,
    referential_identity as _referential_identity)


_thought_executors = (
    ThoughtExecutorDescriptor('act', 'production', ('meaning',), Mind.SERIAL,
        (Mind.SERIAL, Mind.BUDGET), (Mind.SERIAL,), 'unverified', _act,
        effect_kind='production', content_kind='concept'),
    ThoughtExecutorDescriptor('bind', 'situated-reference', ('meaning',), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.EXPECTATION, Mind.LTM, Mind.BUDGET),
        (Mind.SERIAL,), 'reference', _bind, evidence_pair=True,
        method_grants=(('ltm', ('bind_reference',)),), reverse_executor=_reverse_bind),
    ThoughtExecutorDescriptor('not', 'serial-negation', ('meaning',), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.BUDGET), (Mind.SERIAL,), 'inference', _negate,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'extent', 'negate')),)),
    ThoughtExecutorDescriptor('measure', 'serial-measurement', ('meaning',), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.BUDGET), (Mind.SERIAL,), 'inference', _measure,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'extent')),)),
    ThoughtExecutorDescriptor('non', 'serial-withholding', ('meaning',), Mind.SERIAL,
        (Mind.SERIAL, Mind.BUDGET), (Mind.SERIAL,), 'inference', _withhold,
        evidence_pair=True, method_grants=(('conceptual_space', ()),)),
    ThoughtExecutorDescriptor('define', 'conceptual-definition', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.BUDGET), (Mind.SERIAL,),
        'conceptual-identity', _define, evidence_pair=True, predicate_name='operation:define',
        relation_directions=((0, 2), (2, 0)),
        method_grants=(('conceptual_space', ('payload', 'equal')),)),
    *(ThoughtExecutorDescriptor(name, 'directed-definition', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.LTM, Mind.TAXONOMY, Mind.BUDGET), (Mind.SERIAL,),
        'containment', _has_a if name == 'has-a' else _conceptual_part, evidence_pair=True, predicate_name='operation:' + name,
        relation_directions=((0, 2),), method_grants=(('conceptual_space', ('payload', 'containment')),
                       ('ltm', ('relation_evidence',)), ('taxonomy', ('evidence',))))
      for name in ('is-a', 'has-a')),
    ThoughtExecutorDescriptor('part', 'conceptual-containment', ('concept', 'concept'), Mind.SERIAL,
        (Mind.KNOWING, Mind.SYMBOLIC, Mind.SERIAL, Mind.MERONYMY, Mind.LTM, Mind.TAXONOMY, Mind.BUDGET),
        (Mind.SERIAL, Mind.SYMBOLIC, Mind.KNOWING), 'meronymy', _conceptual_part,
        evidence_pair=True, predicate_name='part', relation_directions=((0, 2),),
        method_grants=(('conceptual_space', ('payload', 'containment')),
                       ('ltm', ('relation_evidence',)), ('taxonomy', ('evidence',)))),
    ThoughtExecutorDescriptor('isPart', 'conceptual-taxonomy', ('reference', 'reference'), Mind.SERIAL,
        (Mind.KNOWING, Mind.SYMBOLIC, Mind.SERIAL, Mind.TAXONOMY, Mind.LTM, Mind.BUDGET), (Mind.SERIAL,),
        'taxonomy', _symbolic_part, evidence_pair=True, open_operands=True,
        method_grants=(('conceptual_space', ('payload',)), ('taxonomy', ('evidence', 'neighbors')),
                       ('ltm', ('relation_evidence',)))),
    ThoughtExecutorDescriptor('equal', 'conceptual-identity', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.BUDGET), (Mind.SERIAL,), 'conceptual-identity', _conceptual_equal,
        evidence_pair=True, predicate_name='operation:equal', relation_directions=((0, 2), (2, 0)),
        method_grants=(('conceptual_space', ('payload', 'equal')),)),
    ThoughtExecutorDescriptor('boundary', 'conceptual-boundary', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.MERONYMY, Mind.BUDGET), (Mind.SERIAL,), 'meronymy', _boundary,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'equal', 'boundary_whole')),)),
    ThoughtExecutorDescriptor('internalIdentity', 'internal-identity', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.MERONYMY, Mind.BUDGET), (Mind.SERIAL,), 'conceptual-identity', _internal_identity,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'equal', 'raw_space')),)),
    ThoughtExecutorDescriptor('externalIdentity', 'external-identity', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.MERONYMY, Mind.BUDGET), (Mind.SERIAL,), 'conceptual-identity', _external_identity,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'equal', 'raw_space')),)),
    ThoughtExecutorDescriptor('referentialIdentity', 'referential-identity', ('concept', 'concept'), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.MERONYMY, Mind.BUDGET), (Mind.SERIAL,), 'conceptual-identity', _referential_identity,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'equal', 'raw_space')),)),
    ThoughtExecutorDescriptor('isEqual', 'symbolic-definition', ('reference', 'reference'), Mind.SERIAL,
        (Mind.SERIAL, Mind.SYMBOLIC, Mind.LTM, Mind.BUDGET), (Mind.SERIAL,), 'definition', _symbolic_equal,
        evidence_pair=True, method_grants=(('ltm', ('relation_evidence',)),)),
    ThoughtExecutorDescriptor('implies', 'temporal-implication', ('reference', 'reference'), Mind.SERIAL,
        (Mind.SERIAL, Mind.LTM, Mind.BUDGET), (Mind.SERIAL,), 'conditional', _implies,
        evidence_pair=True, method_grants=(('ltm', ('relation_evidence',)),)),
    ThoughtExecutorDescriptor('infer', 'symbolic-derivation', ('reference', 'reference'), Mind.SERIAL,
        (Mind.SERIAL, Mind.SYMBOLIC, Mind.KNOWING, Mind.LTM, Mind.TAXONOMY, Mind.BUDGET), (Mind.SERIAL, Mind.KNOWING), 'inference', _infer,
        evidence_pair=True, relation_directions=((0, 2), (2, 0)),
        open_operands=True, open_operand_roles=('argin2',),
        effect_forms=(('search', 'implication'), ('selection', None), ('derivation', None)),
        method_grants=(('ltm', ('relation_evidence', 'implication_rules')),
                       ('taxonomy', ('evidence', 'neighbors')),
                       ('conceptual_space', ('intuition_selection', 'implication')))),
    ThoughtExecutorDescriptor('intuit', 'conceptual-inference', ('meaning',), Mind.KNOWING,
        (Mind.SERIAL, Mind.KNOWING, Mind.BUDGET),
        (Mind.KNOWING,), 'intuition', _intuit, evidence_pair=True, effect_kind='intuition',
        method_grants=(('conceptual_space', ('intuition',)),)),
    ThoughtExecutorDescriptor('isTrue', 'symbolic-truth', ('description',), Mind.SERIAL,
        (Mind.SERIAL, Mind.LTM, Mind.BUDGET), (Mind.SERIAL,), 'truth', _is_true, evidence_pair=True,
        method_grants=(('ltm', ('end_evidence', 'truth_evidence', 'resolve_description')),)),
    ThoughtExecutorDescriptor('exist', 'conceptual-presence', ('concept',), Mind.SERIAL,
        (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC, Mind.LTM, Mind.BUDGET), (Mind.SERIAL,), 'presence', _exist,
        evidence_pair=True, method_grants=(('conceptual_space', ('payload', 'extent', 'negate')),
                        ('ltm', ('existence_evidence', 'end_evidence')))),
    ThoughtExecutorDescriptor('recall', 'conceptual-lookup', ('description',), Mind.SERIAL,
        (Mind.SERIAL, Mind.LTM, Mind.PRIMING, Mind.BUDGET), (Mind.SERIAL,), 'retrieval', _recall,
        evidence_pair=True, content_kind='set', effect_kind='recall', method_grants=(('ltm', ('recall', 'resolve_description')),)),
    ThoughtExecutorDescriptor('ask', 'conceptual-subgoal', ('description',), Mind.SERIAL,
        (Mind.SERIAL, Mind.LTM, Mind.PRIMING, Mind.BUDGET), (Mind.SERIAL, Mind.KNOWING, Mind.SYMBOLIC),
        'subgoal', _ask, evidence_pair=True, content_kind='subgoal', effect_kind='recall', continues=True,
        method_grants=(('ltm', ('recall', 'resolve_description')),)),
    ThoughtExecutorDescriptor('gain', 'expectation-gain', ('concept',), Mind.EXPECTATION,
        (Mind.SERIAL, Mind.EXPECTATION, Mind.BUDGET), (Mind.EXPECTATION,), 'gain', _gain,
        evidence_pair=True, effect_kind='gain', method_grants=(('conceptual_space', ('payload', 'extent', 'negate')),)),
)
# These native readers perform declared structural effects. Their classification
# does not depend on a now-retired identity layer in compose or generate.
_thought_executors = tuple(replace(descriptor, routing_kind='structural')
                           for descriptor in _thought_executors)
THOUGHT_EXECUTORS = MappingProxyType({d.semantic_id: d for d in _thought_executors})

def _descriptor_context(context, descriptor):
    """Return the descriptor-scoped view of a checked thought context.

    Reader presence is deliberately soft here: a selected executor gives the
    precise ``does not admit ...`` error when it actually needs a missing
    method.  That keeps a tensor-only operation usable with a minimal
    conceptual capability while still making every *available* method an
    explicit descriptor grant.
    """
    check_access('thought', descriptor.read_scope, descriptor.write_scope)
    fallback = {'conceptual_space': set(), 'ltm': set(), 'taxonomy': set()}
    methods = {
        Mind.SERIAL: ('ltm', ('recall', 'resolve_held_description')),
        Mind.LTM: ('ltm', ('existence_evidence', 'retrieve', 'resolve_description', 'best_match', 'end_evidence', 'truth_evidence', 'relation_evidence', 'premise_evidence', 'bind_reference', 'implication_rules')),
        Mind.EXPECTATION: ('ltm', ('expectation',)),
        Mind.KNOWING: ('conceptual_space', ('containment', 'payload', 'equal', 'extent', 'negate', 'order', 'intuition', 'implication', 'intuition_selection', 'boundary_whole', 'raw_space')),
        Mind.SYMBOLIC: ('conceptual_space', ('payload', 'equal', 'extent', 'negate', 'order', 'boundary_whole', 'raw_space')),
        Mind.TAXONOMY: ('taxonomy', ('evidence', 'neighbors')),
    }
    for scope in descriptor.read_scope:
        if scope in methods:
            member, names = methods[scope]
            fallback[member].update(names)
    selected = dict(descriptor.method_grants) if descriptor.method_grants else fallback
    grants = {name: set(selected.get(name, ())) & fallback[name] for name in fallback}
    return replace(
        context,
        word_stream=context.word_stream if Mind.SERIAL in descriptor.read_scope else (),
        operand_values=context.operand_values if Mind.SERIAL in descriptor.read_scope else (),
        stm=context.stm if Mind.SERIAL in descriptor.read_scope else None,
        focus_when=context.focus_when if Mind.SERIAL in descriptor.write_scope else None,
        primed_symbols=context.primed_symbols if Mind.PRIMING in descriptor.read_scope else None,
        conceptual_space=_ThoughtCapabilityView(
            context.conceptual_space, grants['conceptual_space']),
        ltm=_ThoughtCapabilityView(context.ltm, grants['ltm']),
        taxonomy=_ThoughtCapabilityView(context.taxonomy, grants['taxonomy']),
        continuation=(context.continuation
                      if descriptor.continues and Mind.SERIAL in descriptor.write_scope else None),
    )


@dataclass(frozen=True)
class ThoughtSignature:
    """One occupancy-specialized checked call of a grammar-owned operation."""
    operation: object
    descriptor: ThoughtExecutorDescriptor
    occupied_roles: tuple

    def __post_init__(self):
        roles = tuple(getattr(self.operation, 'operand_roles', ()))
        if (not roles or not set(self.occupied_roles).issubset(roles)
                or len(set(self.occupied_roles)) != len(self.occupied_roles)):
            raise ValueError('thought signature has invalid role occupancy')
        # Each open side must have a declared read: taxonomy neighbors or
        # implication search from a resident premise, never a partial call.
        open_roles = tuple(role for role in roles if role not in self.occupied_roles)
        if open_roles and not (
                self.descriptor.permits_open(open_roles)):
            raise ValueError('thought operation does not admit this open-role form')

    @property
    def open_roles(self):
        return tuple(role for role in self.operation.operand_roles
                     if role not in self.occupied_roles)

    @property
    def argument_kinds(self):
        kinds = dict(zip(self.operation.operand_roles,
                         self.descriptor.kinds_for(self.open_roles)))
        return tuple(kinds[role] for role in self.occupied_roles)

    @property
    def result_kind(self):
        return 'set' if self.open_roles else self.descriptor.result_kind

    def invoke(self, context, *arguments):
        """Validate then run exactly one boundary thought capability."""
        if not isinstance(context, ThoughtGrammarContext):
            raise TypeError('thought execution requires a ThoughtGrammarContext')
        context.require_boundary()
        return self._invoke_permitted(context, *arguments)

    def _invoke_permitted(self, context, *arguments):
        """Run after the public caller has opened this row's boundary once.

        ``GrammaticalThoughtRegistry.execute`` must prove the permit before it
        resolves a description or reads a VP.  Direct signature users have no
        such entry point, so :meth:`invoke` performs that same check.  Sharing
        this body makes both routes obey the common thought context without
        turning one selected call into two observable boundary admissions.
        """
        if len(arguments) != len(self.occupied_roles):
            raise ValueError(
                f'thought operation {self.operation.semantic_id!r} requires '
                f'{len(self.occupied_roles)} bound operands')
        for value, kind in zip(arguments, self.argument_kinds):
            _validate_argument(value, kind)
        # The public thought context carries a capability, not the raw space.
        # It names its full width directly; a raw space remains supported only
        # for isolated legacy fixtures while migration completes.
        width = getattr(context.conceptual_space, 'width', None)
        if type(width) is not int:
            shape = getattr(context.conceptual_space, 'outputShape', None)
            width = int(shape[-1]) if shape is not None else None
        if type(width) is int and width > 0:
            for value, kind in zip(arguments, self.argument_kinds):
                payload = value.roles if kind == 'description' else value
                if torch.is_tensor(payload) and payload.shape[-1] != width:
                    raise ValueError('thought argument must have the full conceptual width')
        # Production forwards the selected operand into the differentiable
        # writer. Every executor receives its own copy.
        detach = self.descriptor.effect_kind != 'production'
        frozen_arguments = tuple(_freeze_boundary_value(value, detach=detach) for value in arguments)
        by_role = dict(zip(self.occupied_roles, frozen_arguments))
        try:
            context.work.require('operation')
            result = self.descriptor.executor(
                _descriptor_context(context, self.descriptor), by_role)
        except QueryWorkExhausted:
            result = _work_exhausted()
        if not isinstance(result, dict):
            raise TypeError(
                f'thought executor {self.operation.semantic_id!r} returned an invalid result')
        target = Mind(result.get('write_target', self.descriptor.write_target.value))
        if target not in self.descriptor.write_scope:
            raise ValueError('thought effect target exceeds its declared write scope')
        result = _freeze_boundary_value(dict(
            result, result_kind=result.get('result_kind', self.result_kind),
            write_target=target.value,
            evidence_kind=result.get('evidence_kind', self.descriptor.evidence_kind),
            semantic_id=self.operation.semantic_id,
            domain=self.descriptor.domain), detach=detach)
        if not isinstance(result, MappingProxyType):  # pragma: no cover - helper invariant
            raise AssertionError('thought result evidence must be frozen')
        return result


class UnaryThought(ThoughtSignature):
    """One bound role, including a binary question with one side open."""

    def invoke(self, context, value):
        return super().invoke(context, value)


class BinaryThought(ThoughtSignature):
    """Two bound roles in canonical operand order."""

    def invoke(self, context, left, right):
        return super().invoke(context, left, right)


def _signature(name, semantic_id, domain, roles, kinds, result_kind,
               evidence_kind, executor, *, open_roles=(), result_roles=(),
               compose_faces=()):
    # Grammatical variants inherit the same checked subsystem vocabulary and
    # capability owner as the canonical thought face; no parallel scope names.
    descriptor = THOUGHT_EXECUTORS[semantic_id]
    return QuerySignature(name, semantic_id, domain, roles, kinds,
                          tuple(sorted(set(roles) | {1})), open_roles,
                          result_roles, result_kind, descriptor.read_scope,
                          descriptor.write_scope, evidence_kind, compose_faces, executor)


_signatures = []
for names, roles in [(('isPart', 'part', 'queryPart', 'PartOf'), (0, 2)),
                     (('isWhole', 'whole'), (2, 0))]:
    for name in names:
        _signatures.append(_signature(name, 'part', 'conceptual-taxonomy', roles,
            ('reference', 'reference'), 'concept', 'taxonomy', _part, compose_faces=('part', 'whole')))
for name, role, opened in [('parts', 2, 0), ('wholes', 0, 2)]:
    _signatures.append(_signature(name, 'part', 'conceptual-taxonomy', (role,),
        ('reference',), 'set', 'taxonomy', _neighbors,
        open_roles=(opened,), result_roles=(opened,), compose_faces=('part', 'whole')))
for name in ('isEqual', 'equal', 'queryEqual'):
    _signatures.append(_signature(name, 'equal', 'conceptual-identity', (0, 2),
        ('concept', 'concept'), 'concept', 'conceptual-identity', _equal, compose_faces=('equal',)))
_signatures += [
    _signature('ask', 'ask', 'conceptual-subgoal', (0,), ('description',),
               'subgoal', 'subgoal', _ask, result_roles=(2,)),
    _signature('recall', 'recall', 'conceptual-lookup', (0,), ('description',),
               'set', 'retrieval', _recall, result_roles=(2,)),
]
BUILTIN_QUERIES = MappingProxyType({item.name: item for item in _signatures})


def _occurrence_description(context, reference):
    """Resolve an existing full description under the selected read limit.

    An occurrence is not a concept row. Never create one while constructing a
    candidate, reinterpret an unknown namespace, or fall back to its NP1.
    """
    if isinstance(context, ThoughtGrammarContext):
        reader = getattr(context.ltm, 'resolve_description', None)
        if not callable(reader):
            raise ValueError(
                'thought LTM capability does not admit description resolution')
        # Preparation is a real selected read.  The capability receives the
        # same meter so it can charge any records it actually scans; this
        # fixed charge accounts for entering the read rather than letting an
        # operand become free metadata.
        context.work.require('description')
        resolved = reader(reference, row=context.row,
                          max_records=context.max_records, work=context.work)
        if (not isinstance(resolved, tuple) or len(resolved) != 2
                or not isinstance(resolved[0], ConceptualMeaning)
                or type(resolved[1]) is not int or resolved[1] < 0
                or resolved[1] > context.max_records):
            raise ValueError(
                'thought LTM description capability returned invalid occurrence data')
        return resolved
    from Memory import IdeaRows
    if not isinstance(context, QueryContext):
        raise TypeError('occurrence reference requires its query context')
    if isinstance(reference, tuple) and reference and reference[0] == 'thought':
        memory = getattr(getattr(context.reasoner.model, 'symbolSpace', None), 'what_memory', None)
        if memory is None:
            raise ValueError('thought occurrence owner is unavailable')
        # The existing interaction owner keeps current episode values live and
        # detaches them at the optimizer boundary. This does not copy a memory
        # store, create a new episode, or change the execution context level.
        return memory.resolve_thought(
            reference, b=context.row, max_records=context.max_records,
            work=context.work)
    store = context.reasoner.reasoning_store()
    if (isinstance(reference, tuple) and len(reference) == 2
            and reference[0] == 'sym' and type(reference[1]) is int):
        if (isinstance(store, IdeaRows) and store.parts.contains(reference[1])
                and context.max_records):
            if context.work is not None:
                context.work.require('record')
            return store.meaning_of(reference), 1
        raise ValueError('description chain reference is unavailable within the query read limit')
    if (not isinstance(reference, tuple) or len(reference) != 3
            or reference[0] != 'ltm' or not isinstance(reference[1], str)
            or type(reference[2]) is not int or reference[2] < 0):
        raise TypeError('description argument requires an existing occurrence reference')
    if (not isinstance(store, IdeaRows)
            or store.address_domain != reference[1]):
        raise ValueError('description occurrence namespace is unavailable')
    for index in range(min(len(store), context.max_records)):
        if context.work is not None:
            context.work.require("record")
        if store.row_name(index) == reference[2]:
            value = store.meaning_of(index)
            if value is None:
                raise ValueError('description occurrence metadata is unavailable')
            return value, index + 1
    raise ValueError('description occurrence is unavailable within the query read limit')




class GrammaticalThoughtRegistry:
    """Join canonical executors to the grammar-selected thought-operation tuple.

    This registry owns neither an alias menu nor a second structural catalogue.
    A descriptor without a selected thought form is absent; a structural
    family omitted from `<thought>` remains pure grammar. Native VP identities
    for part and implies are the closing's row-free predicate identities;
    other VPs stay checkpointed named concepts on the conceptual-space owner.
    """

    _NAME_PREFIX = 'grammatical-vp:'

    def __init__(self, space, grammar):
        self.space = space
        operations = tuple(getattr(grammar, 'thought_operations', ()))
        seen = set()
        for operation in operations:
            semantic_id = getattr(operation, 'semantic_id', None)
            if not isinstance(semantic_id, str) or semantic_id in seen:
                raise ValueError('grammar thought-operation catalogue is malformed')
            seen.add(semantic_id)
        self.operations = operations
        self._operations_by_id = {
            operation.semantic_id: operation for operation in operations}
        forms = {}
        for operation in operations:
            declared_forms = tuple(getattr(operation, 'forms', ()))
            if not declared_forms:
                raise ValueError(
                    f'thought operation {operation.semantic_id!r} has no structural form')
            for form in declared_forms:
                structural_id = getattr(form, 'structural_id', None)
                if not isinstance(structural_id, str) or structural_id in forms:
                    raise ValueError('grammar thought-operation forms are malformed')
                if (tuple(getattr(form, 'operand_roles', ()))
                        != tuple(operation.operand_roles)
                        or getattr(form, 'result_role', None) != operation.result_role
                        or not isinstance(getattr(form, 'permutation', ()), tuple)
                        or set(getattr(form, 'permutation', ()))
                        != set(operation.operand_roles)):
                    raise ValueError('grammar thought-operation form disagrees with its family')
                forms[structural_id] = (operation, form)
        self._forms_by_id = forms
        descriptors = {}
        for operation in operations:
            descriptor = THOUGHT_EXECUTORS.get(operation.semantic_id)
            if descriptor is None:
                raise ValueError(
                    f'thought operation {operation.semantic_id!r} has no checked executor')
            if len(descriptor.argument_kinds) != len(operation.operand_roles):
                raise ValueError(
                    f'thought executor {operation.semantic_id!r} has an arity mismatch '
                    'with its structural role contract')
            descriptors[operation.semantic_id] = descriptor
        self.descriptors = descriptors
        self.executable_operation_ids = tuple(descriptors)
        self.identities = tuple(
            (descriptor.domain, semantic_id)
            for semantic_id, descriptor in descriptors.items())
        # Installation may find that a deliberately tiny ConceptualSpace cannot
        # reserve every native VP.  Keep the full structural catalogue intact,
        # but expose only the all-or-nothing setup-time subset that already has
        # a valid native binding.  No boundary call may mint a deferred VP.
        self._declared_identities = self.identities
        self.unavailable_operation_ids = ()
        self.unavailable_reason = None

    @classmethod
    def install(cls, space, grammar):
        """Bind executable operations once without partial capacity allocation.

        A small structural model may have fewer concept rows than the grammar's
        executable thought faces.  It must still construct and compose its
        grammar. Part needs no inventory row. Preflight every missing inventory
        VP as one group; if that group does not fit, retain part and already
        checkpointed bindings and mark the other
        structural families unavailable for thought.  This is a setup-time
        capability decision, never a lazy allocation or an arbitrary
        declaration-order prefix.
        """
        registry = cls(space, grammar)
        bound, missing = [], []
        names = getattr(space, '_frozen_named', {})
        for identity in registry._declared_identities:
            if registry._predicate_name(identity) is not None:
                bound.append(identity)
            elif registry._name(identity) in names:
                # A checkpointed binding is authoritative but still must name
                # an active aligned native row before it becomes executable.
                registry._reference(identity)
                bound.append(identity)
            else:
                missing.append(identity)
        if missing:
            try:
                registry._preflight_missing_vps(len(missing))
            except RuntimeError as error:
                if 'concept inventory exhausted' not in str(error):
                    raise
                registry._limit_to_bound_identities(
                    bound, unavailable=missing, reason=str(error))
                return registry
            for identity in missing:
                space.mint_frozen_concept(registry._name(identity))
                registry._reference(identity)
            bound.extend(missing)
        registry._limit_to_bound_identities(bound)
        return registry

    def clause_reference(self, relation):
        """Canonical ended predicate, independent of thought authorization."""
        from ClauseRow import predicate_identity
        relation = 'part' if relation in ('whole', 'equal', 'define', 'generic') else relation
        if relation in ('part', 'implies'):
            return ('sym', predicate_identity(relation))
        operation = self.operation_spec(relation)
        return self._reference((self.descriptors[operation.semantic_id].domain, operation.semantic_id))

    def _preflight_missing_vps(self, count):
        """Check both ID and order-zero snap capacity before any VP mint.

        ``ConceptualSpace.nVectors`` is the physical inventory, while a
        non-serial grammar can reserve only its order-zero snap prefix for a
        freshly minted named VP.  The generic ID preflight correctly protects
        allocator IDs but cannot infer that all of these VPs request the snap
        region.  Count its occupied rows here so setup never mints a valid ID
        that has no aligned payload row.
        """
        count = int(count)
        caps_method = getattr(self.space, '_order_caps', None)
        rows = getattr(self.space, '_csw_rows', None)
        if callable(caps_method) and isinstance(rows, dict):
            caps = tuple(caps_method())
            if len(caps) > 1:
                snap_capacity = int(caps[0])
                occupied = {
                    int(row) for row in rows.values()
                    if 0 <= int(row) < snap_capacity}
                if len(occupied) + count > snap_capacity:
                    raise RuntimeError(
                        'ConceptualSpace concept inventory exhausted while '
                        f'allocating {count} id(s) for grammatical thought VPs: '
                        f'snap block has {len(occupied)} occupied rows and '
                        f'capacity {snap_capacity}. No concept was minted.')
        preflight = getattr(self.space, '_preflight_concept_allocation', None)
        if callable(preflight):
            preflight(count, context='grammatical thought VPs')

    def _limit_to_bound_identities(self, identities, *, unavailable=(), reason=None):
        """Expose only setup-time native VP bindings, preserving grammar order."""
        identities = tuple(identities)
        allowed = {semantic_id for _domain, semantic_id in identities}
        self.identities = identities
        self.descriptors = {
            semantic_id: descriptor
            for semantic_id, descriptor in self.descriptors.items()
            if semantic_id in allowed}
        self.executable_operation_ids = tuple(
            semantic_id for semantic_id in self.executable_operation_ids
            if semantic_id in allowed)
        self.unavailable_operation_ids = tuple(
            semantic_id for _domain, semantic_id in unavailable)
        self.unavailable_reason = reason

    @classmethod
    def _name(cls, identity):
        return cls._NAME_PREFIX + ':'.join(identity)

    def _predicate_name(self, identity):
        operation = self._operations_by_id.get(identity[1])
        return None if operation is None else operation.predicate_identity

    def _identifier(self, identity):
        descriptor = self.descriptors.get(identity[1])
        if descriptor is not None and self._predicate_name(identity) is not None:
            from ClauseRow import predicate_identity
            return predicate_identity(self._predicate_name(identity))
        return getattr(self.space, '_frozen_named', {}).get(self._name(identity))

    def _reference(self, identity, *, work=None):
        if identity not in self.identities:
            raise ValueError('grammatical thought operation is not registered')
        identifier = self._identifier(identity)
        if type(identifier) is not int or identifier < 1:
            raise ValueError('grammatical thought VP binding is unavailable')
        reference = ('sym', identifier)
        if work is not None:
            work.require('reference')
        if self._predicate_name(identity) is None:
            # A named VP is a payload-bearing binding: form and
            # _form_candidate read it into the predicate role.
            _existing_row(self.space, reference)
        return reference

    def _operation_form(self, structural_id):
        pair = self._forms_by_id.get(structural_id)
        if pair is None:
            if structural_id in self._operations_by_id:
                # A canonical family always has its own structural form, but
                # retain a precise diagnosis for malformed external metadata.
                raise ValueError(
                    f'thought operation {structural_id!r} has no structural form')
            raise ValueError(
                f'thought operation {structural_id!r} is not registered by this grammar')
        return pair

    def operation_form(self, structural_id):
        """Return the canonical operation and the grammar-spelled form.

        This is structural metadata for program recovery; callers must not use
        it as a second executable catalogue.
        """
        return self._operation_form(structural_id)

    def operation_spec(self, semantic_id):
        """Return a canonical operation even when only a converse face exists.

        ``whole`` may be the only grammar-spelled structural form while its
        family identity remains canonical ``part``.  Boundary recovery has
        already decoded the native VP to that canonical identity, so it must
        not require an additional structural form literally named ``part``.
        """
        pair = self._forms_by_id.get(semantic_id)
        operation = (pair[0] if pair is not None
                     else self._operations_by_id.get(semantic_id))
        if operation is None:
            raise ValueError(
                f'thought operation {semantic_id!r} is not registered by this grammar')
        if operation.semantic_id not in self.descriptors:
            if operation.semantic_id in self.unavailable_operation_ids:
                raise RuntimeError(
                    f'thought operation {semantic_id!r} is unavailable: '
                    f'{self.unavailable_reason}')
            raise ValueError(
                f'structural thought operation {semantic_id!r} has no executor')
        return operation

    def _payload(self, reference, *, work=None):
        from ClauseRow import predicate_point, predicate_relation
        if work is not None:
            work.require('payload')
        identifier = concept_reference(reference)[1]
        book = self.space.similarity_codebook
        # A grammatical address needs one row. Reading the full derived
        # inventory for each menu entry made an episode scale with reserve.
        shape = getattr(book, 'W', None)
        if shape is None:
            shape = book.getW()
        for identity in self.identities:
            descriptor = self.descriptors.get(identity[1])
            if (descriptor is not None and self._predicate_name(identity) is not None
                    and self._identifier(identity) == identifier):
                # Identity codes need width/device, not a derived inventory.
                return predicate_point(self._predicate_name(identity), shape)
        relation = predicate_relation(identifier)
        if relation in ('part', 'implies'):
            return predicate_point(relation, shape)
        row = _existing_row(self.space, reference)
        value = _payload_row(self.space, row)
        require_sentence_tensor(torch.isfinite(value).all(), 'grammatical thought native payload must be finite', FloatingPointError)
        return value

    @staticmethod
    def _slot_for_operand(role):
        slots = {'argin1': 0, 'argin2': 2}
        if role not in slots:
            raise ValueError(
                f'thought operation role {role!r} cannot fit the three-role meaning')
        return slots[role]

    def _description_value(self, description):
        """Fold a held description without leaving the form's unit cube."""
        total = description.roles.sum(0)
        count = description.role_mask.sum()
        mereology = getattr(self.space.similarity_codebook, 'mereology', None)
        width = 0 if mereology is None else mereology.percept_width
        # Meaning and event coordinates retain their existing normalization.
        # Overlapping form coordinates require a centroid: sum/sqrt(n)
        # exceeds one even when every constituent is a valid cube point.
        return torch.cat((total[:width] / count, total[width:] / count.sqrt()))

    def form(self, semantic_id, *arguments, open_roles=(),
             polarity=True, bindings=(), scope=(),
             context=None):
        """Form a canonical thought request without executing or allocating.

        Open roles are explicit structural role labels.  Thus a one-argument
        ``part`` call with ``open_roles=('argin1',)`` is the former ``parts``
        behavior, but it retains the same semantic identity and VP.
        """
        retired = {'what': 'ask (thought) or recall (LTM)', 'lookup': 'recall',
            'chunk': 'synthesize / analyze', 'quantize': 'future symbolization',
            'arma': 'sentenceExpectation / gain', 'expect': 'sentenceExpectation / gain', 'true': 'measure'}
        if semantic_id in retired:
            raise ValueError(f'{semantic_id} is retired; use {retired[semantic_id]}')
        operation, form = self._operation_form(semantic_id)
        descriptor = self.descriptors.get(operation.semantic_id)
        if descriptor is None:
            if operation.semantic_id in self.unavailable_operation_ids:
                raise RuntimeError(
                    f'thought operation {semantic_id!r} is unavailable: '
                    f'{self.unavailable_reason}')
            raise ValueError(
                f'structural thought operation {semantic_id!r} has no executor')
        surface_roles = tuple(form.operand_roles)
        try:
            open_roles = tuple(open_roles)
        except TypeError as error:
            raise TypeError('thought open roles must be an iterable of role labels') from error
        if (len(set(open_roles)) != len(open_roles)
                or not set(open_roles).issubset(surface_roles)):
            raise ValueError('thought open roles must be unique declared operand roles')
        surface_occupied_roles = tuple(
            role for role in surface_roles if role not in open_roles)
        if len(arguments) != len(surface_occupied_roles):
            raise ValueError(
                f'thought operation {semantic_id!r} requires {len(surface_occupied_roles)} '
                'bound operands for its requested open-role mask')
        supplied = dict(zip(surface_occupied_roles, arguments))
        source_by_canonical_role = dict(zip(operation.operand_roles,
                                            form.permutation))
        canonical_open_roles = tuple(
            role for role in operation.operand_roles
            if source_by_canonical_role[role] in open_roles)
        if canonical_open_roles and not (
                descriptor.permits_open(canonical_open_roles)):
            raise ValueError(
                f'thought operation {semantic_id!r} has no executable open-role form')
        occupied_roles = tuple(
            role for role in operation.operand_roles
            if role not in canonical_open_roles)
        work = getattr(context, 'work', None)
        if work is not None and not isinstance(work, QueryWorkBudget):
            raise TypeError('thought context must carry one QueryWorkBudget')
        identity = (descriptor.domain, operation.semantic_id)
        vp = self._reference(identity, work=work)
        vp_payload = self._payload(vp, work=work)
        payloads = [torch.zeros_like(vp_payload), vp_payload,
                    torch.zeros_like(vp_payload)]
        references = [None, vp, None]
        kinds_by_role = dict(zip(operation.operand_roles,
                                 descriptor.kinds_for(canonical_open_roles)))
        preparation_context = (
            _descriptor_context(context, descriptor)
            if isinstance(context, ThoughtGrammarContext) else context)
        constituents = []
        for role in occupied_roles:
            argument = supplied[source_by_canonical_role[role]]
            kind = kinds_by_role[role]
            if kind == 'reference' and isinstance(argument, ConceptualMeaning):
                from ThoughtReferences import bindings as thought_bindings
                when = thought_bindings(argument).get('_chunk_when')
                if when is None:
                    raise ValueError('infer operands must be resident addressed chunks')
                references[self._slot_for_operand(role)] = ('chunk', when)
                payloads[self._slot_for_operand(role)] = self._description_value(argument)
                continue
            if (kind == 'meaning' and isinstance(argument, tuple) and len(argument) == 2
                    and all(type(value) in (int, float) for value in argument)):
                from ThoughtReferences import with_slots
                argument = with_slots(ConceptualMeaning.from_description(torch.zeros_like(vp_payload)),
                                      (), pair=argument)
            if kind in ('description', 'meaning') and isinstance(argument, ConceptualMeaning):
                description = argument
                argument = ('constituent', len(constituents))
                constituents.append(description)
                value = self._description_value(description)
                references[self._slot_for_operand(role)] = argument
            elif kind == 'description':
                if isinstance(argument, ConceptualMeaning):
                    description = argument
                    argument = ('constituent', len(constituents))
                    constituents.append(description)
                else:
                    if context is None:
                        raise TypeError('description thought operands require a ThoughtGrammarContext')
                    description, _ = _occurrence_description(
                        preparation_context, argument)
                value = self._description_value(description)
                references[self._slot_for_operand(role)] = argument
            else:
                _validate_argument(argument, kind)
                if isinstance(argument, tuple):
                    if argument[0] == 'chunk':
                        from ThoughtChunks import read
                        if context is None:
                            raise ValueError('chunk operands require their STM context')
                        value = self._description_value(read(context.stm, argument[1], context.row))
                    elif argument[0] == 'ltm':
                        if context is None:
                            raise TypeError('an occurrence operand requires its bounded context')
                        description, _ = _occurrence_description(context, argument)
                        value = self._description_value(description)
                    else:
                        value = self._payload(argument, work=work)
                    references[self._slot_for_operand(role)] = argument
                else:
                    value = argument
            if value.shape != vp_payload.shape:
                raise ValueError('thought operand must have the full conceptual width')
            payloads[self._slot_for_operand(role)] = value.to(vp_payload)
        mask = (bool('argin1' in occupied_roles), True, bool('argin2' in occupied_roles))
        result = ConceptualMeaning(torch.stack(payloads), mask,
            polarity=polarity, role_refs=tuple(references), bindings=bindings,
            scope=scope, constituents=tuple(constituents))
        from ThoughtReferences import with_slots
        slots = tuple(('referent', self._slot_for_operand(role)) for role in canonical_open_roles)
        result = with_slots(result, slots, pair=(0., 0.), source_evidence=(0., 0.))
        if operation.semantic_id == 'infer':
            from ThoughtReferences import bindings as thought_bindings
            result = replace(result, bindings=dict(thought_bindings(result),
                _infer_direction=(0, 2) if tuple(form.permutation) == tuple(operation.operand_roles) else (2, 0)))
        return result

    def _is_description_reference(self, reference):
        """Whether metadata names an existing owned occurrence, without reading it."""
        if not isinstance(reference, tuple) or not reference:
            return False
        if reference[0] == 'thought':
            return True
        if len(reference) == 2 and reference[0] == 'sym' and type(reference[1]) is int:
            from Spaces import _concept_alloc_of
            return _concept_alloc_of(self.space).parts.contains(reference[1])
        return (len(reference) == 3 and reference[0] == 'ltm'
                and isinstance(reference[1], str)
                and type(reference[2]) is int and reference[2] >= 0)

    def _candidate_operand(self, sources, role, kind, *, occupancy=None):
        """Pick one already-held operand without executing a reader.

        The order is current candidate, active frame, then root.  It is an
        ownership preference, not a learned position feature.  The returned
        full-width value keeps the selected signed operand visible to policy;
        execution later resolves typed references or descriptions through the
        descriptor-scoped context.
        """
        from ThoughtReferences import resident_roles
        slot = self._slot_for_operand(role)
        if occupancy is None:
            if not sources:
                return None
            occupied, holes = resident_roles(sources)
            occupancy = (occupied & ~holes).tolist()
        for source, available in zip(sources, occupancy, strict=True):
            if not available[slot]:
                # A pending site can retain a percept vector and occupancy.
                # That placeholder is not a fixed operand of a new request.
                continue
            value, reference = source.roles[slot], source.role_refs[slot]
            if reference and reference[0] == 'constituent' and kind in ('concept', 'meaning'):
                # This operand is a held code, not an address transferable to
                # another request's constituent table. Inline descriptions
                # are formed separately with their complete owned meaning.
                reference = None
            if kind == 'reference':
                try:
                    symbolic_reference(reference)
                except (TypeError, ValueError):
                    continue
            elif kind == 'description':
                if not self._is_description_reference(reference):
                    continue
            elif kind not in ('concept', 'meaning'):  # pragma: no cover - descriptor validation
                raise AssertionError(f'unknown thought operand kind {kind!r}')
            if not torch.is_tensor(value) or value.ndim != 1:
                continue
            if not (isinstance(source, ConceptualMeaning) and _owned_metadata.get() is not None):
                if not bool(torch.isfinite(value).all()):
                    continue
            return value, reference
        return None

    def _form_candidate(self, operation, descriptor, bindings, *, source,
                        open_roles=()):
        """Build a request from held values only; no LTM/taxonomy read occurs."""
        if operation.semantic_id == 'intuit':
            return self.form('intuit', source)
        open_roles = tuple(open_roles)
        if (len(set(open_roles)) != len(open_roles)
                or not set(open_roles).issubset(operation.operand_roles)):
            raise ValueError('thought candidate has invalid open roles')
        if open_roles and not (
                descriptor.permits_open(open_roles)):
            raise ValueError('thought candidate operation has no open-role executor')
        identity = (descriptor.domain, operation.semantic_id)
        vp = self._reference(identity)
        vp_payload = self._payload(vp)
        payloads = [torch.zeros_like(vp_payload), vp_payload,
                    torch.zeros_like(vp_payload)]
        references = [None, vp, None]
        kinds = dict(zip(operation.operand_roles, descriptor.kinds_for(open_roles)))
        for role in operation.operand_roles:
            if role in open_roles:
                continue
            value, reference = bindings[role]
            kind = kinds[role]
            if kind == 'reference':
                symbolic_reference(reference)
            elif kind == 'description':
                if not self._is_description_reference(reference):
                    raise ValueError('thought candidate has no existing description')
            elif kind not in ('concept', 'meaning'):  # pragma: no cover - descriptor validation
                raise AssertionError(f'unknown thought operand kind {kind!r}')
            if value.shape != vp_payload.shape:
                raise ValueError('thought candidate operand differs from the full width')
            slot = self._slot_for_operand(role)
            payloads[slot] = value.to(vp_payload)
            # A concept value keeps a typed reference as provenance where one
            # exists, but ``execute`` uses its full-width signed value.
            references[slot] = reference
        mask = (
            bool('argin1' in operation.operand_roles and 'argin1' not in open_roles),
            True,
            bool('argin2' in operation.operand_roles and 'argin2' not in open_roles),
        )
        def portable(value):
            # A new request owns its operands, not the source's local child
            # table. Drop a binding as a whole if any of its values address
            # that table; retaining the address would name no constituent.
            return not isinstance(value, tuple) or (
                (not value or value[0] != 'constituent')
                and all(portable(item) for item in value))
        result = ConceptualMeaning(
            torch.stack(payloads), mask,
            polarity=source.polarity,
            role_refs=tuple(references),
            bindings=tuple(item for item in source.bindings if portable(item)),
            scope=source.scope)
        # This request has a new role assignment. A recalled chain's open
        # slots describe that chain, not the newly selected operation.
        # In particular, _chain_view disables inference from an empty mask;
        # carry the grammar-declared holes explicitly, as form() does.
        from ThoughtReferences import with_slots
        return with_slots(result, tuple(('referent', self._slot_for_operand(role))
                                       for role in open_roles))

    def controller_candidates(self, root, active, candidate, *, descriptions=(),
                              result_meanings=(), emissions=(), focused=False, premises=(), matched=None):
        """Return catalog-derived executable requests without touching readers.

        The completed parse provides values and typed provenance, not a menu
        restriction: every declared executor whose closed role contract can
        be bound from the held root/active/current frame appears here, followed
        by each executable grammar-open form.  The current request is retained
        verbatim first so its exact outer polarity/bindings are not
        reconstructed from a folded root.  A later grammar-derived candidate
        preserves the selected source's mode, polarity, bindings and scope
        while replacing only its grammar-owned VP and bound role assignment.
        """
        # Several records can name the same live STM node. Bind from that
        # node once, in newest-first order. Distinct occurrences with equal
        # payloads must still pass the provenance and value comparison below.
        residents = tuple(dict.fromkeys(reversed(result_meanings)))
        sources = (*residents, candidate, active, root)
        if not all(isinstance(item, ConceptualMeaning) for item in sources):
            raise TypeError('thought candidates require complete root/active/current meanings')
        # The serial adapter inspects each resident operand once, irrespective
        # of the number of operation signatures that can consume it.
        from ThoughtReferences import resident_roles
        occupied, holes = resident_roles((*sources, *emissions))
        n = len(sources)
        if matched is not None:
            # A result record refers to the current view by identity. A
            # stale view cannot fill a role or enter the emission menu.
            views = tuple(view for _, view in premises)
            index = matched.new_tensor([views.index(m) if m in views else len(views)
                                        for m in (*sources, *emissions)], dtype=torch.long)
            available = torch.cat((matched, matched.new_ones(1))).index_select(0, index)
            occupied = occupied & available[:, None]
        live = occupied[:n] & ~holes[:n]
        count = occupied[n:].sum(-1)
        emit = ((count == 1) | (count == 3)) & ~holes[n:].any(-1)
        # An unnamed operand has no Python provenance to transfer. Pick the
        # first usable source per role in parallel, independently of its value.
        # Native address selection still requires the typed adapter below.
        dense = (focused and candidate.role_refs[1] is None
                 and all(m.role_refs[k] is None for m in sources for k in (0, 2)))
        if dense:
            first = live.long().argmax(0)
            points = torch.stack([m.roles for m in sources])
            selected = points.gather(0, first[None, :, None].expand(1, -1, points.size(-1)))[0]
            supplied = live.any(0)
            candidate_mask = None
        else:
            packed = torch.cat((live, occupied[n-3:n-2], emit[:, None].expand(-1, 3))).tolist()
            occupancy, candidate_mask = packed[:n], packed[n]
            emit = [row[0] for row in packed[n+1:]]

        def bind(source, operation, descriptor, opened, index=None):
            values, enabled = {}, None
            for role, kind in zip(operation.operand_roles, descriptor.kinds_for(opened)):
                if role in opened:
                    continue
                if dense:
                    if kind not in ('concept', 'meaning'):
                        return None, None
                    slot = self._slot_for_operand(role)
                    ok = supplied[slot] if index is None else live[index, slot]
                    enabled = ok if enabled is None else enabled & ok
                    values[role] = (selected[slot] if index is None else source.roles[slot], None)
                else:
                    bound = (self._candidate_operand(sources, role, kind, occupancy=occupancy)
                             if index is None else self._candidate_operand(
                                 (source,), role, kind, occupancy=(occupancy[index],)))
                    if bound is None:
                        return None, None
                    values[role] = bound
            return values, enabled

        requests = []
        seen_forms = {}
        try:
            signature = self._signature(candidate, candidate_mask, verify_reference=True)
        except (TypeError, ValueError):
            signature = None
        if signature is not None and signature.operation.semantic_id != 'bind':
            entry = GrammarRequest(signature.operation, candidate, signature.open_roles)
            requests.append(entry)
            seen_forms.setdefault((entry.semantic_id, candidate.role_refs), []).append(
                (candidate.bindings, candidate.roles, 0))
        seen = {(item.semantic_id, item.open_roles) for item in requests}

        def append_form(operation, descriptor, open_roles):
            key = (operation.semantic_id, tuple(open_roles))
            if key in seen:
                return
            if operation.semantic_id in ('bind', 'infer', 'act'):
                # The serial owner offers one full-meaning request per site.
                return
            if descriptor.continues:
                # A generic description reference can name an observation.
                # what requires a checked question; use the owned question
                # occurrences supplied below, never guess its mode from a code.
                return
            if operation.semantic_id == 'intuit':
                request = self.form('intuit', candidate)
                entry = GrammarRequest(operation, request, ())
                seen_forms.setdefault((operation.semantic_id, request.role_refs), []).append(
                    (request.bindings, request.roles, len(requests)))
                requests.append(entry)
                seen.add(key)
                return
            bindings, enabled = bind(candidate, operation, descriptor, open_roles)
            if bindings is None:
                return
            request = self._form_candidate(
                operation, descriptor, bindings, source=candidate,
                open_roles=open_roles)
            entry = GrammarRequest(operation, request, tuple(open_roles), enabled)
            seen_forms.setdefault((operation.semantic_id, request.role_refs), []).append(
                (request.bindings, request.roles, len(requests)))
            requests.append(entry)
            seen.add(key)

        # Closed forms stay in grammar order, so an untrained controller's
        # deterministic first action remains the completed request when it is
        # valid.  Open forms are then available without becoming a second menu.
        for semantic_id in self.executable_operation_ids:
            operation = self._operations_by_id[semantic_id]
            append_form(operation, self.descriptors[semantic_id], ())
        for semantic_id in self.executable_operation_ids:
            operation = self._operations_by_id[semantic_id]
            descriptor = self.descriptors[semantic_id]
            if descriptor.open_operands:
                for role in operation.operand_roles:
                    append_form(operation, descriptor, (role,))
        # Retain alternatives from every serial result, including an older
        # result after a newer operation has changed the active candidate.
        # Stage all candidates first and batch any role-tensor deduplication
        # checks across collisions in a single tensor comparison.
        staged = []
        pairs_a, pairs_b, prior = [], [], []
        for i, source in enumerate(residents):
            for semantic_id in self.executable_operation_ids:
                operation = self._operations_by_id[semantic_id]
                descriptor = self.descriptors[semantic_id]
                if descriptor.continues or semantic_id in ('bind', 'infer', 'act'):
                    continue
                bound, enabled = bind(source, operation, descriptor, (), i)
                if bound is None:
                    continue
                request = self._form_candidate(operation, descriptor, bound, source=source)
                bucket_key = (semantic_id, request.role_refs)
                bucket = seen_forms.setdefault(bucket_key, [])
                same = [(roles, index) for previous, roles, index in bucket if previous == request.bindings]
                if any(roles is request.roles for roles, _ in same):
                    continue
                pair_slice = None
                if same:
                    start = len(pairs_a)
                    for prev_roles, index in same:
                        prior.append(index)
                        pairs_a.append(request.roles)
                        pairs_b.append(prev_roles)
                    pair_slice = (start, len(pairs_a))
                bucket.append((request.bindings, request.roles, len(requests) + len(staged)))
                staged.append((operation, request, pair_slice, enabled))
        if pairs_a:
            eq = (torch.stack(pairs_a) == torch.stack(pairs_b)).flatten(1).all(1)
            if dense:
                # An unavailable earlier proposal cannot suppress a live one.
                masks = [item.enabled for item in requests] + [item[-1] for item in staged]
                yes = eq.new_ones(())
                eq = eq & torch.stack([yes if masks[i] is None else masks[i] for i in prior])
            else:
                eq = eq.tolist()
        for operation, request, pair_slice, enabled in staged:
            if pair_slice is not None:
                subset = eq[slice(*pair_slice)]
                if dense:
                    enabled = enabled & ~subset.any()
                elif any(subset):
                    continue
            requests.append(GrammarRequest(operation, request, (), enabled))
        # The active question already has an ordinary history occurrence.
        # Present it as a description operand so the policy can choose
        # what(Q) even when the input itself was a plain part/equal request.
        # No speculative occurrence, reader call or eager child is created.
        if ('ask', ()) not in seen and 'ask' in self.executable_operation_ids:
            for description, reference in descriptions:
                if not (isinstance(description, ConceptualMeaning)
                        and self._is_description_reference(reference)):
                    raise ValueError('controller descriptions require owned occurrences')
                from ThoughtReferences import open_slots
                if not open_slots(description):
                    continue
                operation = self._operations_by_id['ask']
                descriptor = self.descriptors['ask']
                source = ConceptualMeaning(
                    candidate.roles, candidate.role_mask,
                    **dict(candidate.metadata(), polarity=True))
                value = self._description_value(description)
                request = self._form_candidate(operation, descriptor,
                    {operation.operand_roles[0]: (value, reference)}, source=source)
                requests.append(GrammarRequest(operation, request, ()))
                break
        legal = []
        for request in requests:
            # Only the original frame carries externally supplied occupancy.
            # All constructed forms have exactly the grammar's bound slots.
            if request.request is candidate:
                mask = candidate_mask
            else:
                roles = request.operation.operand_roles
                mask = ('argin1' in roles and 'argin1' not in request.open_roles, True,
                        'argin2' in roles and 'argin2' not in request.open_roles)
            try:
                if request.semantic_id == 'isPart':
                    # LTM occurrence provenance is not a taxonomy concept.
                    # Enforce the executor's operand contract before scoring.
                    if request.open_roles or not (mask[0] and mask[2]):
                        continue
                    for slot in (0, 2):
                        reference = concept_reference(request.request.role_refs[slot])
                        # Closed isPart reads relation/taxonomy evidence by
                        # handle; its operand values are already held.
                        _existing_symbol(self.space, reference)
                signature = self._signature(request.request, mask, verify_reference=False)
                for role, kind in zip(signature.occupied_roles, signature.argument_kinds):
                    if kind != 'description':
                        continue
                    reference = request.request.role_refs[self._slot_for_operand(role)]
                    if reference and reference[0] == 'constituent':
                        if not 0 <= reference[1] < len(request.request.constituents):
                            raise ValueError('thought description constituent is unavailable')
                    elif not self._is_description_reference(reference):
                        raise TypeError('thought description requires an occurrence')
            except (TypeError, ValueError):
                # A closed LTM reference is not a native taxonomy endpoint
                # for an open traversal. Preserve the executor's type and
                # polarity contract before the request enters the softmax.
                continue
            legal.append(request)
        if emissions:
            operation = self.operation_spec('act')
            for operand, offer in zip(emissions, emit, strict=True):
                if dense or offer:
                    legal.append(GrammarRequest(operation, self.form('act', operand),
                                                enabled=offer if dense else None))
        return self.field_candidates(legal)

    def field_candidates(self, requests):
        """Each field operation is offered once; it returns no per-order operand."""
        return tuple(requests)

    def signature_for(self, meaning, *, work=None, verify_reference=True):
        """Recover one checked operation from a canonical VP and role mask."""
        if not isinstance(meaning, ConceptualMeaning):
            raise ValueError('thought execution requires a completed meaning')
        return self._signature(meaning, None, work=work, verify_reference=verify_reference)

    def _signature(self, meaning, mask_flags, *, work=None, verify_reference):
        if meaning.role_refs[1] is None or (mask_flags is not None and not mask_flags[1]):
            raise ValueError('thought meaning has no grammatical VP')
        reference = concept_reference(meaning.role_refs[1])
        identity = next((identity for identity in self.identities
                         if self._identifier(identity) == reference[1]), None)
        if identity is None:
            raise ValueError('thought VP is not a registered grammatical operation')
        if verify_reference:
            self._reference(identity, work=work)
        semantic_id = identity[1]
        operation = self.operation_spec(semantic_id)
        if mask_flags is None:
            # A compulsory argument list has one legal mask. Validate the
            # entire row on the stream. Optional forms need the actual side
            # for serial taxonomy or implication traversal.
            descriptor = self.descriptors[semantic_id]
            if not descriptor.open_operands:
                mask_flags = ('argin1' in operation.operand_roles, True, 'argin2' in operation.operand_roles)
                expected = meaning.role_mask.new_tensor(mask_flags)
                require_sentence_tensor((meaning.role_mask == expected).all(),
                                        'thought meaning has invalid operand occupancy')
            else:
                mask_flags = meaning.role_mask.tolist()
        occupied = tuple(
            role for role in operation.operand_roles
            if mask_flags[self._slot_for_operand(role)])
        allowed_slots = {1} | {self._slot_for_operand(role)
                              for role in operation.operand_roles}
        if any(mask_flags[index] and index not in allowed_slots
               for index in range(len(mask_flags))):
            raise ValueError('thought meaning has occupancy outside its structural role contract')
        # A permitted open side is a question. Only the occupied roles
        # supply arguments, in the order declared by the canonical form.
        signature_type = {1: UnaryThought, 2: BinaryThought}.get(len(occupied), ThoughtSignature)
        signature = signature_type(operation, self.descriptors[semantic_id], occupied)
        open_reference_kind = 'chunk' if semantic_id == 'infer' else 'sym'
        if signature.open_roles and any(
                not (isinstance(meaning.role_refs[self._slot_for_operand(role)], tuple)
                     and meaning.role_refs[self._slot_for_operand(role)][0] == open_reference_kind)
                for role in occupied):
            raise ValueError(f'open thought operand requires a native {open_reference_kind} reference')
        if not meaning.polarity and not signature.descriptor.evidence_pair:
            raise ValueError('negated thought requires a truth-valued operation')
        return signature

    def reverse(self, result, leaves):
        """Re-emit an operation's request from the caller's open reading."""
        descriptor = self.descriptors[result.semantic_id]
        if descriptor.reverse_executor is None:
            raise ValueError('thought operation has no declared leaf reverse')
        return descriptor.reverse_executor(result, leaves)

    def execute(self, meaning, context):
        """Execute one completed request through its descriptor-scoped context."""
        if not isinstance(context, ThoughtGrammarContext):
            raise TypeError('thought execution requires a ThoughtGrammarContext')
        # Forming a description operand may touch LTM.  The completed-row
        # permit therefore belongs at the registry entry point, before VP
        # validation, operand preparation, or the final descriptor call.
        # ``ThoughtSignature.invoke`` repeats this read-only assertion so a
        # direct signature call has the same protection.
        context.require_boundary()
        capability_matches = getattr(context.conceptual_space, 'matches', None)
        if (context.conceptual_space is not self.space
                and not (callable(capability_matches)
                         and bool(capability_matches(self.space)))):
            raise ValueError('thought context belongs to a different conceptual space')
        if not isinstance(meaning, ConceptualMeaning):
            raise TypeError('thought execution requires a complete ConceptualMeaning')
        if meaning.roles.shape[-1] != int(self.space.outputShape[-1]):
            raise ValueError('thought meaning must have the full conceptual width')
        resolved = 0
        try:
            signature = self.signature_for(meaning, work=context.work)
            preparation_context = _descriptor_context(
                context, signature.descriptor)
            arguments = []
            order = getattr(context.conceptual_space, 'order', None)
            part_refs = [meaning.role_refs[self._slot_for_operand(role)]
                         for role in signature.occupied_roles]
            part_taxonomic = (signature.descriptor.taxonomy_by_order
                and all(ref and ref[0] == 'sym' for ref in part_refs)
                and (bool(signature.open_roles) or (callable(order)
                     and any(order(ref) > 0 for ref in part_refs))))
            for role, kind in zip(signature.occupied_roles,
                                  signature.argument_kinds):
                slot = self._slot_for_operand(role)
                reference = meaning.role_refs[slot]
                if kind == 'meaning' and reference and reference[0] == 'constituent':
                    context.work.require('context_record')
                    value = meaning.constituents[reference[1]]
                elif kind == 'description':
                    if reference and reference[0] == 'constituent':
                        context.work.require('context_record')
                        value = meaning.constituents[reference[1]]
                    else:
                        value, scanned = _occurrence_description(preparation_context, reference)
                        resolved += scanned
                elif kind in ('concept', 'meaning'):
                    # Concept operands are the selected full-width values.
                    # A typed reference remains provenance metadata; routing
                    # through it here would silently discard a signed leaf.
                    order = getattr(context.conceptual_space, 'order', None)
                    value = (reference if signature.descriptor.taxonomy_by_order
                             and reference is not None and reference[0] == 'sym'
                             and part_taxonomic
                             else meaning.roles[slot])
                elif reference is not None:
                    context.work.require('reference')
                    if reference[0] == 'sym':
                        _existing_symbol(self.space, reference)
                    else:
                        symbolic_reference(reference)
                    value = reference
                else:
                    raise ValueError('thought operand requires a grounded conceptual reference')
                if isinstance(value, ConceptualMeaning):
                    from ThoughtReferences import bindings as thought_bindings
                    when = thought_bindings(value).get('_chunk_when')
                    if when is not None:
                        from ThoughtChunks import read
                        prepared = value
                        value = read(context.stm, when, context.row)
                        # The chosen site belongs to this invocation. Refresh the
                        # operand from STM without losing the chooser's role.
                        if signature.operation.semantic_id == 'bind' and '_bind_role' in thought_bindings(prepared):
                            value = replace(value, bindings=dict(thought_bindings(value),
                                _bind_role=thought_bindings(prepared)['_bind_role']))
                arguments.append(value)
            # ``execute`` already admitted this completed row before any
            # preparation/read above.  Avoid a second observable boundary
            # call while retaining :meth:`ThoughtSignature.invoke`'s guard
            # for direct checked calls.
            from ThoughtReferences import bindings as thought_bindings
            invocation = replace(context, intuition_rule=thought_bindings(meaning).get('_intuition_rule'), direction=thought_bindings(meaning).get('_infer_direction', (0, 2)), operand_values=tuple(
                (role, meaning.roles[self._slot_for_operand(role)])
                for role in signature.occupied_roles), operand_references=tuple(
                (role, meaning.role_refs[self._slot_for_operand(role)])
                for role in signature.occupied_roles))
            evidence = signature._invoke_permitted(invocation, *arguments)
        except QueryWorkExhausted:
            # Result metadata comes from the grammar-owned named VP identity;
            # do not retry its native row lookup after the shared meter has
            # explicitly refused that read.
            signature = self.signature_for(meaning, verify_reference=False)
            evidence = MappingProxyType(dict(
                _work_exhausted(), result_kind=signature.result_kind,
                evidence_kind=signature.descriptor.evidence_kind,
                semantic_id=signature.operation.semantic_id,
                domain=signature.descriptor.domain))
        evidence = dict(evidence, resolution_records_scanned=resolved,
                        records_scanned=evidence.get('records_scanned', 0))
        if not meaning.polarity:
            swapped = dict(evidence)
            swapped['support_true'], swapped['support_false'] = (
                evidence.get('support_false', 0.0), evidence.get('support_true', 0.0))
            evidence = swapped
        return ThoughtResult(
            semantic_id=evidence['semantic_id'], domain=evidence['domain'],
            result_kind=evidence['result_kind'], evidence_kind=evidence['evidence_kind'],
            request=meaning.detached(), evidence=MappingProxyType(evidence))
