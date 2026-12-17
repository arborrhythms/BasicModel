

import itertools, math, os, re, warnings
from collections import namedtuple
from contextlib import contextmanager, nullcontext
from weakref import ref as _weakref
import numpy as np
from RoundTensors import index_range
import torch
from HostReads import free
from Layers import bounded_atanh as _bounded_atanh, cube_chart, cube_unchart, assert_cube
import torch.nn as nn
import torch.nn.functional as F
from GrammarPreference import operator_is_structural, structural_argmax
import random
try:
    from torchviz import make_dot
except ImportError:
    make_dot = None
from sklearn.decomposition import PCA
import torch.optim as optim
from torch.profiler import profile as torch_profile, ProfilerActivity, schedule as profiler_schedule
from functools import partial
from datetime import datetime
import util
from util import TheDevice, TheMessage
from Optimizer import Adam
from visualize import Report, TheReport
from util import ProjectPaths, compile, TheXMLConfig, init_config, init_compile_backend, autocast_compute_dtype
from embed import WordVectors, PretrainModel
from data import Data, TheData
from Layers import Layer, PiLayer, SigmaLayer  # Import custom layers from Model.py
from Layers import LinearLayer, InvertibleLinearLayer, AssociationLayer, MapppingLayer
from Layers import (CertaintyWeightedCrossEntropy, LeafDecoderHead, Loss,
                    ModelLoss, epsilon, Ops)
from Layers import SortingLayer, TruthLayer, LiftingLayer, SymbolExpectation, SparsityRegLayer, SmoothingRegLayer, ImpenetrableLayer
from Memory import LTM0
from Layers import WhatInteractionMemory
from Meaning import ConceptualMeaning
from Queries import ConceptualSpaceCapability, StructuralGrammarContext
from util import parse
from collections import namedtuple as _namedtuple

# Per doc/plans/2026-05-29-grammar-file-refactor.md §5: GrammarLayer
# stays in Layers.py (PiLayer / SigmaLayer / EqualLayer / TrueLayer /
# FalseLayer / SwapLayer / CopyLayer / AreaLayer / LuminosityLayer /
# IsaPartLayer also derive from it and stay). The grammar rule operator
# classes (NotLayer, NonLayer, IntersectionLayer, UnionLayer, ChangeLayer,
# LowerLayer, ConjunctionLayer, DisjunctionLayer,
# IsEqualLayer, PartLayer) physically live in this module
# below, after the Grammar singleton.
from Layers import GrammarLayer, OperationSignature, UnaryOperation, BinaryOperation, PairOperation
from Interpret import InterpretLayer, SignLayer, SilenceLayer, SymbolizeLayer
from Layers import EqualLayer
# true/false/swap/copy/area/luminosity/isaPart were parked in bin/Legacy.py
# in the 2026-07-17 cleanup (documented-dormant ops, not in this algebra).
from Layers import (
    SurfaceSchema, T1_UNARY_AFFIX, T2_BINARY_INFIX,
    T3_BINARY_DIRECTIONAL, T4_BINARY_JUXTAPOSE, T5_BINARY_ELISION,
)

from Spaces import ActiveEncoding, WhereEncoding, WhenEncoding, WhatEncoding, EventEncoding, WordEncoding
from Spaces import Basis, Tensor, Codebook, Embedding, fold_content_apply
from Spaces import (SubSpace, SubSpaceView, Space, InputSpace, PartSpace,
                    ModalSpace, ConceptualSpace, WholeSpace, OutputSpace,
                    LanguageOperationChoice)

import xml.etree.ElementTree as _ET
from pathlib import Path as _Path

_GRAMMAR_DIR = _Path(__file__).parent.parent / "data"


from dataclasses import dataclass, replace, field as _dc_field


def _active_basis_prototypes(basis):
    """Return the logically selectable prototype prefix for ``basis``.

    Learned Codebooks may reserve substantially more physical rows than are
    logically active.  Selection/search consumers in this module must use the
    Codebook's active read surface; ordinary Basis objects and raw tensors keep
    their historical full-table behaviour.
    """
    if basis is None:
        return None
    active = getattr(basis, "active_prototypes", None)
    if callable(active):
        return active()
    get_w = getattr(basis, "getW", None)
    if callable(get_w):
        return get_w()
    return basis if torch.is_tensor(basis) else None




def _filter_active_candidate_rows(rows, active_count):
    """Drop explicit candidate ids outside an active prefix.

    Active Codebooks use a contiguous prefix, so retained ids are still the
    original/global row ids and need no remapping.
    """
    if rows is None:
        return None
    candidate = rows if torch.is_tensor(rows) else torch.as_tensor(rows)
    candidate = candidate.long().reshape(-1)
    return candidate[(candidate >= 0) & (candidate < int(active_count))]


@dataclass
class RoutingState:
    """First-class per-sentence routing decision produced by
    ``SymbolSubSpace.compose``.

    This is the ADDITIVE companion to the long-standing ``current_rules``
    dict: many consumers depend on ``current_rules`` staying exactly
    ``dict[space_role, list[list[int]]]`` (the per-row, per-step rule ids read
    by ``SyntacticLayer._next_rule_name``, the SS-space_role dispatch in
    ``Models``, and ``Spaces``' stack-route path), so ``RoutingState`` is
    stored ALONGSIDE it (on ``SymbolSubSpace.routing_state``) and never
    replaces it. It carries the same information in two extra forms the
    intra-sentence predictor needs:

    Fields
    ------
    rules_by_space_role : dict[space_role, list[list[int]]]
        The exact ``current_rules`` dict (same object), kept here so a
        single ``RoutingState`` is a self-contained snapshot.
    selected_rules : list[int]
        Flat list of the selected rule-ids for the canonical row (row 0
        of every space_role, concatenated in sorted-space_role order). Row 0 is the
        canonical sequence convention already used by
        ``SyntacticLayer._next_rule_name`` (per-row dispatch is a
        follow-on). Used to build ``rule_probs`` and for diagnostics.
    rule_probs : torch.Tensor | None
        Dense ``[B, n_rules]`` float distribution over the grammar's
        rule vocabulary (``n_rules == len(TheGrammar.rule_table)``). This
        is the current rule-conditioning signal. FIRST CUT (see
        ``SymbolSubSpace._synthesize_rule_probs``): mass is scattered onto
        the SELECTED rule-ids and L1-normalized per row, so this encodes
        WHICH rules fired (not yet the gradient-bearing soft marginals
        fragmented in ``LanguageLayer._last_space_role_routings`` -- that is a
        documented future upgrade at the ``_synthesize_rule_probs``
        seam). ``None`` when no grammar/router has fired.
    """
    rules_by_space_role: dict = _dc_field(default_factory=dict)
    selected_rules: list = _dc_field(default_factory=list)
    rule_probs: object = None




def load_grammar(filename):
    """Load a ``.grammar`` XML file and return it as the dict
    ``Grammar.configure()`` reads, in the notation it is written in. A
    relative ``filename`` is read from ``data/``.

    The file is validated against ``data/grammar.xsd`` (a violation is a
    load error); ``Grammar`` compiles it with :func:`compile_grammar`:

        <?xml version="1.0"?>
        <grammar name="example">
          <Symbolic>
            <start name="relative_truth">part.O1</start>
            <compose>
              <rule>O1 = part(I1, I2)</rule>
            </compose>
            <thought>
              <rule>O1 = part(I1, I2)</rule>
            </thought>
            <generate>
              <rule>I1, I2 = part(O1)</rule>
            </generate>
          </Symbolic>
        </grammar>

    Space-role, invertibility, and any other class-level metadata come
    from the rule's ``GrammarLayer`` subclass via ``GRAMMAR_LAYER_CLASSES``
    (set later in ``Grammar.load_from_grammar_file``).

    Compact ordered-category sugar is expanded later in
    ``load_from_grammar_file``: e.g. ``S45`` in a rule body means
    concrete alternatives ``S4`` and ``S5`` in the loaded rule table.
    """
    path = _GRAMMAR_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Grammar file not found: {path}")
    errors = util.XMLConfig._run_schema_validation(str(_GRAMMAR_SCHEMA), str(path))
    if errors:
        raise ValueError(
            f"grammar schema validation failed for {path}\n"
            f"  (schema: {_GRAMMAR_SCHEMA})\n{errors}")
    return _grammar_xml_to_dict(_ET.parse(path).getroot())


_GRAMMAR_SCHEMA = _GRAMMAR_DIR / "grammar.xsd"

# The face each list runs, by its parent and its own element name.
_GRAMMAR_LIST_FACES = {
    ('Symbolic', 'compose'): 'forward',
    ('Symbolic', 'thought'): 'thought',
    ('Symbolic', 'generate'): 'reverse',
    ('PartSpace', 'Synthesize'): 'forward',
    ('PartSpace', 'Analyze'): 'reverse',
}
_GRAMMAR_FORMAL = re.compile(r'([IO])([1-9])')
_GRAMMAR_RULE = re.compile(
    r'\s*(?P<lhs>[^=()]+?)\s*=\s*(?:(?P<name>[^\s(]+)\s*\((?P<args>[^()]*)\)|(?P<body>[^()]+?))\s*')
_GRAMMAR_RENAMED = re.compile(r'_arg(?:in|out)[0-9]')
_GRAMMAR_START_OUTPUT = re.compile(r'([A-Za-z_]\w*(?:-\w+)*)\.O([1-9])', re.ASCII)


def _compile_grammar_rule(text, face, attributes):
    """Compile one rule of a grammar file to the form ``Grammar`` reads.

    The list a rule sits in says which face runs (``face``), so the rule
    writes the operator name alone. Formal arguments ``I<n>`` / ``O<n>``
    are renamed per operator to ``<op>_argin<n>`` / ``<op>_argout<n>``.
    A rule with formals uses formals only: inputs on the right and outputs
    on the left in a forward or thought list, the reverse in a reverse list,
    numbered 1, 2, ... in order, as many as the operator takes. A rule
    over categories (``F = intersection(F)``) keeps its categories.
    """
    match = _GRAMMAR_RULE.fullmatch(text)
    if match is None:
        raise ValueError(f"grammar rule {text!r} is not 'head = op(args)' or 'head = categories'")
    lhs = tuple(token.strip() for token in match['lhs'].split(','))
    name = match['name']
    if _GRAMMAR_RENAMED.search(text):
        raise ValueError(
            f'grammar rule {text!r}: <op>_argin<n> and <op>_argout<n> are the names the '
            'compiler gives formal arguments; write I<n> and O<n>')
    if name is None:
        tokens = lhs + tuple(match['body'].split())
        if any(_GRAMMAR_FORMAL.fullmatch(token) for token in tokens):
            raise ValueError(f'grammar rule {text!r}: formal arguments need an operator call')
        if face == 'thought':
            raise ValueError(f'<thought> rule {text!r} needs an operator call on formal arguments')
        return text.strip()
    if '.' in name:
        raise ValueError(
            f'grammar rule {text!r}: write the operator name alone; the list it sits in '
            'says which face runs (.forward, .thought and .reverse are not written)')
    args = tuple(token.strip() for token in match['args'].split(','))
    formal = [_GRAMMAR_FORMAL.fullmatch(token) for token in lhs + args]
    if any(formal) and not all(formal):
        raise ValueError(f'grammar rule {text!r} mixes formal arguments and categories')
    reverse = face == 'reverse'
    suffix = Grammar.REVERSE_FACE_NAMES.get(name, 'reverse') if reverse else face
    if not any(formal):
        if face == 'thought':
            raise ValueError(f'<thought> rule {text!r} must name formal arguments I1, ... and O1')
        if not reverse and len(lhs) != 1:
            raise ValueError(f'forward rule {text!r} writes one result category')
        if reverse and len(args) != 1:
            raise ValueError(f'reverse rule {text!r} reads one category')
        return f"{', '.join(lhs)} = {name}.{suffix}({', '.join(args)})"
    outputs, inputs = (args, lhs) if reverse else (lhs, args)
    for letter, side, where in (('O', outputs, 'outputs'), ('I', inputs, 'inputs')):
        expected = tuple(f'{letter}{index}' for index in range(1, len(side) + 1))
        if side != expected:
            raise ValueError(
                f'grammar rule {text!r} in a {face} list must write its {where} as '
                f"{', '.join(expected)}")
    implementation = attributes.get('implementation', name)
    layer = GRAMMAR_LAYER_CLASSES.get(implementation)
    signature = getattr(layer, 'signature', None)
    arity = signature.inputs if signature else getattr(layer, 'arity', None)
    if face != 'thought' and arity is not None:
        if len(inputs) != arity:
            raise ValueError(
                f'grammar rule {text!r}: {implementation} takes {arity} inputs, '
                f'the rule writes {len(inputs)}')
        results = signature.outputs if signature else (2 if getattr(layer, 'preserves_pair', False) else 1)
        if len(outputs) != results:
            raise ValueError(
                f'grammar rule {text!r}: {implementation} gives {results} outputs, '
                f'the rule writes {len(outputs)}')
    elif len(outputs) != 1:
        raise ValueError(f'grammar rule {text!r} gives one output')

    def rename(token):
        letter, index = _GRAMMAR_FORMAL.fullmatch(token).groups()
        return f"{name}_{'argin' if letter == 'I' else 'argout'}{index}"
    return (f"{', '.join(map(rename, lhs))} = "
            f"{name}.{suffix}({', '.join(map(rename, args))})")


_GRAMMAR_SPACE_ROLE_LISTS = ('percepts', 'concepts', 'symbols')


def _compile_grammar_list(section, face, name, space_roles=False):
    """Compile the ``<rule>`` entries of one list; ``<operator>`` entries
    are names and pass through. ``<percepts>``, ``<concepts>`` and
    ``<symbols>`` (in compose and generate, ``space_roles``) hold rules of
    the same list tagged with the space that runs them."""
    allowed = {'rule', 'operator', *(_GRAMMAR_SPACE_ROLE_LISTS if space_roles else ())}
    for key in section:
        if key not in allowed:
            raise ValueError(
                f'<{key}> is not a child of <{name}>: a rule is written <rule>head = op(args)</rule>')
    out = dict(section)
    for key in _GRAMMAR_SPACE_ROLE_LISTS:
        if key in section:
            block = section[key] if isinstance(section[key], dict) else {}
            if set(block) - {'rule'}:
                raise ValueError(f'<{key}> in <{name}> holds <rule> entries only')
            out[key] = _compile_grammar_list(block, face, key)
    entries = section.get('rule')
    if entries is None:
        return out
    compiled = []
    for entry in (entries if isinstance(entries, list) else [entries]):
        attributes = dict(entry) if isinstance(entry, dict) else {'_': entry}
        attributes['_'] = _compile_grammar_rule(str(attributes['_']), face, attributes)
        for key in ('head', 'reference', 'permutation'):
            if key in attributes:
                values = [value.strip() for value in str(attributes[key]).split(',')]
                if not all(re.fullmatch(r'I[1-9]', value) for value in values):
                    raise ValueError(f'{key} names input formals I1, I2, ...: {attributes[key]!r}')
                attributes[key] = ','.join('argin' + value[1:] for value in values)
        compiled.append(attributes if isinstance(entry, dict) else attributes['_'])
    out['rule'] = compiled
    return out


def _compile_grammar_starts(starts):
    """Rename ``op.O<n>`` in ``<start>`` entries to the operator's output."""
    def rename(text):
        return _GRAMMAR_START_OUTPUT.sub(lambda m: f'{m[1]}_argout{m[2]}', str(text))
    out = []
    for item in (starts if isinstance(starts, list) else [starts]):
        out.append({**item, '_': rename(item.get('_', ''))} if isinstance(item, dict) else rename(item))
    return out if isinstance(starts, list) else out[0]


def compile_grammar(cfg):
    """Compile a grammar's dict to the form ``Grammar`` reads its tables
    from: operator calls with the face of their list (``op.forward``,
    ``op.thought``, ``op.reverse``) and formals renamed per operator.

    Every grammar is compiled here: a grammar file (``load_grammar``) and
    a grammar written inside a model XML (``Grammar.configure``). It has
    one parent of the three lists, ``<Symbolic>``, holding ``<compose>``,
    ``<thought>`` and ``<generate>`` as siblings, and an optional
    ``<PartSpace>`` with ``<Synthesize>`` and ``<Analyze>``. The schema
    (``data/grammar.xsd``, included by ``data/model.xsd``) checks the
    shape; this checks it again so the error names the misplaced list,
    and checks what the schema cannot: formals numbered in order and as
    many as the operator takes."""
    allowed = {
        None: {'PartSpace', 'Symbolic', 'Anchors'},
        'Symbolic': {'start', 'compose', 'thought', 'generate'},
        'PartSpace': {'start', 'Synthesize', 'Analyze'},
    }
    lists = {name for _, name in _GRAMMAR_LIST_FACES}
    if not isinstance(cfg, dict) or 'Symbolic' not in cfg:
        raise ValueError(
            'a grammar holds its rule lists under <Symbolic>: '
            '<grammar><Symbolic><compose><rule>S = not(S)</rule></compose></Symbolic></grammar>')
    out = {}
    for key, value in cfg.items():
        if key not in allowed[None]:
            raise ValueError(f'<{key}> is not a child of <grammar>: the rule lists sit under <Symbolic>')
        if key == 'Anchors':
            out[key] = value
            continue
        block = value if isinstance(value, dict) else {}
        compiled = {}
        for name, section in block.items():
            if name not in allowed[key]:
                raise ValueError(f'<{name}> is not a child of <{key}>')
            if name == 'start':
                compiled[name] = _compile_grammar_starts(section)
                continue
            section = section if isinstance(section, dict) else {}
            misplaced = lists.intersection(section)
            if misplaced:
                raise ValueError(
                    f'<{sorted(misplaced)[0]}> is nested in <{name}>: the lists are siblings '
                    f'under <Symbolic>')
            compiled[name] = _compile_grammar_list(
                section, _GRAMMAR_LIST_FACES[(key, name)], name,
                space_roles=name in ('compose', 'generate'))
        out[key] = compiled
    return out


_COMPACT_ORDER_SET_RE = re.compile(r'\b([A-Z][A-Z_]*)([0-9]{2,})\b')


def _expand_compact_order_sets_in_rule(rule):
    """Expand compact ordered-category sugar in one rule string.

    In ``.grammar`` files, a multi-digit order suffix denotes a small
    set of concrete orders: ``S45`` expands to ``S4`` and ``S5``. The
    expansion is source-level sugar only; runtime rule signatures still
    carry exact single orders. Repeated uses of the same suffix in one
    rule are correlated, so ``S45 = not(NOT_S45)`` expands pairwise
    rather than as a Cartesian product.
    """
    if not isinstance(rule, str):
        return [rule]
    matches = list(_COMPACT_ORDER_SET_RE.finditer(rule))
    if not matches:
        return [rule]

    order_sets = []
    seen = set()
    for match in matches:
        digits = match.group(2)
        if digits not in seen:
            seen.add(digits)
            order_sets.append(digits)

    choices = [tuple(dict.fromkeys(digits)) for digits in order_sets]
    expanded = []
    for combo in itertools.product(*choices):
        selected = dict(zip(order_sets, combo))

        def repl(match):
            prefix, digits = match.groups()
            return f"{prefix}{selected[digits]}"

        expanded.append(_COMPACT_ORDER_SET_RE.sub(repl, rule))
    return expanded


def _expand_compact_order_sets(cfg):
    """Expand compact order-set sugar under every ``rule`` list."""
    if isinstance(cfg, list):
        # Only the rule-key branch expands alternatives. Other lists contain
        # complete query signatures/anchors, not iterables of characters.
        return [_expand_compact_order_sets(item) for item in cfg]
    if not isinstance(cfg, dict):
        return cfg
    out = {}
    for key, value in cfg.items():
        if key == 'rule':
            rules = value if isinstance(value, list) else [value]
            expanded_rules = []
            for rule in rules:
                if isinstance(rule, dict) and '_' in rule:
                    for expanded in _expand_compact_order_sets_in_rule(
                            rule.get('_')):
                        expanded_rule = dict(rule)
                        expanded_rule['_'] = expanded
                        expanded_rules.append(expanded_rule)
                else:
                    expanded_rules.extend(
                        _expand_compact_order_sets_in_rule(rule))
            out[key] = expanded_rules
        else:
            out[key] = _expand_compact_order_sets(value)
    return out


def _start_item_text(item):
    """Surface text of one ``<start>`` entry.

    Tolerates the attribute-bearing ``{'_': text, 'name': ...}`` dict that
    ``_grammar_xml_to_dict`` now emits for ``<start name=...>`` (so the
    ``relative_truth`` / ``absolute_truth`` / ``everything`` roles survive
    parse), as well as the bare-string legacy shape.
    """
    if isinstance(item, dict):
        return str(item.get('_', '')).strip()
    return str(item).strip()


def _starts_by_name(start_raw):
    """Map each start *symbol* (after compact-order expansion) to the
    ``name`` attribute of the ``<start>`` it came from (or ``None``).

    Lets the loader partition WholeSpace starts into ``relative_truth``
    / ``absolute_truth`` role sets for relative-rule detection (R1.3).
    """
    if start_raw is None:
        return {}
    items = start_raw if isinstance(start_raw, list) else [start_raw]
    out = {}
    for item in items:
        text = _start_item_text(item)
        if not text:
            continue
        name = item.get('name') if isinstance(item, dict) else None
        for expanded in _expand_compact_order_sets_in_rule(text):
            for sym in (p.strip() for p in expanded.split() if p.strip()):
                out.setdefault(sym, name)
    return out


def _start_patterns_from_raw(start_raw, default='S'):
    """Parse one or more ``<start>`` entries into concrete patterns.

    Each pattern is a tuple of category tokens. Compact order-set sugar
    is allowed here too: ``S45`` becomes ``("S4",)`` and ``("S5",)``,
    while ``S45 REL S45`` becomes the two correlated patterns
    ``("S4", "REL", "S4")`` and ``("S5", "REL", "S5")``.
    """
    if start_raw is None:
        raw_items = [default]
    elif isinstance(start_raw, list):
        raw_items = start_raw
    else:
        raw_items = [start_raw]

    patterns = []
    seen = set()
    for raw in raw_items:
        text = _start_item_text(raw)
        if not text:
            continue
        for expanded in _expand_compact_order_sets_in_rule(text):
            pattern = tuple(part.strip() for part in expanded.split()
                            if part.strip())
            if pattern and pattern not in seen:
                seen.add(pattern)
                patterns.append(pattern)
    if not patterns:
        patterns = [(str(default).strip() or 'S',)]
    return tuple(patterns)


def _primary_start_symbol(patterns, default='S'):
    """Pick the primary atomic start symbol from parsed start patterns."""
    for pattern in patterns:
        if len(pattern) == 1:
            return pattern[0]
    if patterns and patterns[0]:
        return patterns[0][0]
    return default


def _grammar_xml_to_dict(node):
    """Convert an ``ElementTree`` grammar node into the nested-dict
    shape that ``Grammar.configure()`` consumes.

    Element nodes with children become dicts; leaf element nodes contribute
    their stripped text. Repeated tags (most importantly ``<rule>``) merge
    into a list under that tag, matching the shape ``TheXMLConfig`` emits
    for a grammar written in a model XML. Attributes on
    ``<rule>`` leaves are preserved as ``{"_": text, **attrs}``.
    """
    result = {}
    for child in node:
        tag = child.tag
        if len(list(child)) > 0:
            value = _grammar_xml_to_dict(child)
        else:
            text = (child.text or '').strip()
            value = {'_': text, **child.attrib} if (
                tag in ('rule', 'start') and child.attrib) else text
        if tag in result:
            if not isinstance(result[tag], list):
                result[tag] = [result[tag]]
            result[tag].append(value)
        else:
            result[tag] = value
    return result


# --------------------------------------------------------------------
# Stage 3 (doc/plans/2026-05-26-two-loop-pi-sigma-substrate.md): the
# chart and STM shift-reduce parsers are retired in favour of the
# signal router (``LanguageLayer``). Configs that still set retired
# knobs must error loudly per the project's fail-loud rule -- silent
# acceptance would let stale settings drift into the new pipeline.
# --------------------------------------------------------------------
_RETIRED_CHART_KNOBS = (
    "parserBackend",
    "routerKind",
    "chartTau",
    "chartTopK",
    "chartNoiseEps",
)
# ``<wMax>`` (the legacy STM-capacity alias) is retired too: STM depth now
# comes from ``<stmCapacity>`` (or the DEFAULT_CAPACITY=8 fallback), never
# ``<wMax>``.
_RETIRED_STM_KNOBS = ("wMax",)


def _assert_retired_chart_knobs_absent():
    """Raise ``ValueError`` if any retired knob lives in the loaded XML
    config under ``<SymbolSpace>``.

    Stage 3 retires ``<parserBackend>``, ``<routerKind>``, ``<chartTau>``,
    ``<chartTopK>``, ``<chartNoiseEps>`` in favour of the signal router;
    ``<wMax>`` is retired in favour of ``<stmCapacity>`` (STM depth). A loud
    failure here catches legacy XML files that still set them. Called from
    ``SymbolSubSpace.__init__`` after grammar configuration.
    """
    try:
        ss_section = TheXMLConfig.get("SymbolSpace", None)
    except (KeyError, AttributeError):
        ss_section = None
    if not isinstance(ss_section, dict):
        return
    offending = [k for k in (_RETIRED_CHART_KNOBS + _RETIRED_STM_KNOBS)
                 if k in ss_section]
    if offending:
        joined = ", ".join(f"<{k}>" for k in offending)
        raise ValueError(
            f"SymbolSpace XML config carries retired knob(s): {joined}. "
            f"The chart/router knobs (parserBackend, routerKind, chartTau, "
            f"chartTopK, chartNoiseEps) were retired in favour of the signal "
            f"router (LanguageLayer); <wMax> was retired in favour of "
            f"<stmCapacity> (STM depth). Remove the offending element(s) "
            f"from your config."
        )


def grammar_uses(rule_name):
    """Return True iff any rule body in the configured grammar invokes
    ``rule_name`` as a function call.

    Note: previously consumed by ConceptualSpace's grammar-driven wiring
    inference (DNF auto-wrap), which has been removed. NegationLayer is
    no longer auto-wired — wire composite CS-space_role wrappers explicitly via
    the ``layer`` kwarg on ConceptualSpace. This helper remains available
    for runtime grammar inspection.

    Reads the parsed XML grammar at SymbolSpace.language.grammar; scans
    rule bodies (string leaves) for the substring ``rule_name(``.
    Returns False on any read error or when no grammar is configured.
    """
    needle = f"{rule_name}("
    try:
        cfg = TheXMLConfig.get("SymbolSpace.language.grammar")
    except (KeyError, AttributeError):
        cfg = None

    def _scan(node):
        if isinstance(node, str):
            return needle in node
        if isinstance(node, dict):
            return any(_scan(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return any(_scan(v) for v in node)
        return False

    if cfg is not None and _scan(cfg):
        return True
    return False


class Grammar:
    """Multi-space_role grammar rule catalog (subsymbolic / CS / SS).

    Space-roles tag each rule with the space that dispatches it:
      - ``subsymbolic`` (perceptual) -- PartSpace's SyntacticLayer.
      - ``CS`` (conceptual) -- ConceptualSpace's SyntacticLayer.
        Bivector pre-codebook activation ``[B, V, 2]``. The lattice
        primitives ``intersection`` / ``union`` bind here (lattice
        min/max on bivector activation).
      - ``SS`` (symbolic)   -- WholeSpace's SyntacticLayer.
        Post-codebook activation: a scalar ``[B, V]`` per
        prototype. SS-space_role ops (``conjunction``, ``disjunction``,
        ``not``, ``lift``, ``lower``, ``part``, ``equal``, ``lookup``,
        ``quantize``, ``arma``, ``what``, ``swap``, ``non``) are
        monotonic functions on that scalar.

    Owns the rule definitions parsed from XML config. All learnable
    parameters and rule execution live on a single unified
    ``SyntacticLayer`` instance owned by ``SymbolSpace``.
    """

    # lhs:          nonterminal this rule reduces to ('S', 'VO', 'NP', 'VP', ...).
    # rhs_symbols:  typed-form RHS category tuple (e.g. ('V', 'O') for VO -> V O).
    #               None for legacy function-call / epsilon / passthrough rules.
    # width_min, width_max: per-rule depth-band gates (Step 1 of the
    # 2026-05-04 perf plan).  When set (defaults: 0 = no minimum,
    # 0 = no maximum), the chart's _chart_inside skips this rule at
    # cells whose width falls outside [width_min, width_max].  Saves
    # per-cell rule-enumeration work for rules that are structurally
    # impossible at most widths (e.g., S = lift(NP, VP) only fires at
    # the root span; NP = N only at width 1).
    RuleDef = _namedtuple(
        'RuleDef',
        ['space_role', 'canonical', 'arity', 'method_name', 'lhs', 'rhs_symbols',
         'width_min', 'width_max', 'query', 'thought_family',
         'thought_permutation', 'reference_roles', 'reference_modes',
         'clause_form', 'head_role', 'surface_name', 'predicate_identity',
         'operand_kinds', 'effect_writes', 'relation_kind', 'scope_transparent',
         'polarity_effect', 'same_reference_idempotent',
         'effect_reads', 'field_eligible', 'case_head_role',
         'footprint_reads', 'footprint_writes', 'determiner_mode', 'substrate', 'mandatory', 'semantic_operand', 'order_delta', 'kernel_index', 'stm_field', 'sentence', 'order_contract', 'rule_id'],
    )
    RuleDef.__new__.__defaults__ = (0, 0, False, None, None, (), (), None, 0, None, None, (), (), None, False, None, False, (), False, 0, (), (), None, False, False, None, 0, None, False, None, None, -1)

    @staticmethod
    def _declared_rule(rule):
        """Copy the selected implementation's declared roles into the rule.

        Execution consumes these properties. Looking up an implementation is
        the only place where its registered spelling identifies its contract.
        """
        implementation = globals().get('GRAMMAR_LAYER_CLASSES', {}).get(rule.method_name)
        implementation = implementation or {'pi': PiLayer, 'sigma': SigmaLayer}.get(rule.method_name, GrammarLayer)
        fields = ('clause_form', 'head_role', 'relation_kind', 'scope_transparent',
                  'polarity_effect', 'same_reference_idempotent',
                  'predicate_identity', 'field_eligible', 'case_head_role', 'determiner_mode', 'reference_modes', 'substrate', 'mandatory', 'semantic_operand', 'order_delta')
        from Queries import THOUGHT_EXECUTORS
        from AccessibleMind import OperatorEffects, OperatorFootprint
        descriptor = THOUGHT_EXECUTORS.get(rule.method_name)
        reads = tuple(implementation.effect_reads)
        writes = tuple(implementation.effect_writes)
        if descriptor is not None:
            # Canonical identity is resolved here, at load. Every subsequent
            # face consumes this same declaration; phase permissions mask it.
            reads = tuple(dict.fromkeys((*reads, *(s.name.lower() for s in descriptor.read_scope))))
            writes = tuple(dict.fromkeys((*writes, *(s.name.lower() for s in descriptor.write_scope))))
        effects = OperatorEffects(reads, writes)
        footprint = OperatorFootprint(implementation.footprint_reads,
            implementation.footprint_writes).check_effects(effects)
        return rule._replace(
            **{name: getattr(implementation, name, None) for name in fields},
            reference_roles=tuple(role for role, _ in implementation.reference_modes),
            operand_kinds=(('field' if getattr(implementation, 'field_only', False) else 'symbol'),) * rule.arity,
            effect_reads=tuple(s.name.lower() for s in effects.reads),
            effect_writes=tuple(s.name.lower() for s in effects.writes),
            footprint_reads=footprint.reads, footprint_writes=footprint.writes)

    @dataclass(frozen=True)
    class ThoughtOperationForm:
        """One grammar-spelled structural form of a canonical operation.

        ``structural_id`` is the method actually called by compose/generate.
        ``permutation`` maps canonical operand order to this form's role
        labels: ``('argin2', 'argin1')`` makes ``whole(A, B)`` mean ``part(B, A)``.
        It is grammar metadata, never a second executor alias or learned
        numeric feature.
        """
        structural_id: str
        operand_roles: tuple
        result_role: str
        permutation: tuple
        forward_rule_ids: tuple
        reverse_rule_ids: tuple

        def __post_init__(self):
            if (not isinstance(self.structural_id, str)
                    or re.fullmatch(r'[A-Za-z_]\w*(?:-\w+)*', self.structural_id,
                                    re.ASCII) is None):
                raise ValueError('thought operation form requires a valid structural id')
            roles = tuple(self.operand_roles)
            if (not roles or len(set(roles)) != len(roles)
                    or any(re.fullmatch(r'argin[1-9]\d*', role, re.ASCII) is None
                           for role in roles)):
                raise ValueError('thought operation form has invalid operand roles')
            if (not isinstance(self.permutation, tuple)
                    or len(self.permutation) != len(roles)
                    or set(self.permutation) != set(roles)):
                raise ValueError('thought operation form has an invalid role permutation')
            if re.fullmatch(r'argout[1-9]\d*', self.result_role, re.ASCII) is None:
                raise ValueError('thought operation form has an invalid result role')
            for ids in (self.forward_rule_ids, self.reverse_rule_ids):
                if (not isinstance(ids, tuple)
                        or any(type(rule_id) is not int or rule_id < 0
                               for rule_id in ids)):
                    raise ValueError('thought operation form has invalid structural rule ids')

    @dataclass(frozen=True)
    class ThoughtOperationSpec:
        """One immutable role-labelled operation selected by `<thought>`.

        This is configuration metadata only.  It deliberately carries no
        executor, native concept, learned parameter, memory owner, or mutable
        registry.  The boundary registry joins a checked thought descriptor by
        ``semantic_id`` after grammar configuration. Matching structural
        faces constrain the contract, while the explicit model `<thought>`
        list supplies boundary membership and may stand alone.
        """
        semantic_id: str
        operand_roles: tuple
        result_role: str
        forward_rule_ids: tuple
        reverse_rule_ids: tuple
        forms: tuple = ()
        predicate_identity: str | None = None

        def __post_init__(self):
            if (not isinstance(self.semantic_id, str)
                    or re.fullmatch(r'[A-Za-z_]\w*(?:-\w+)*', self.semantic_id,
                                    re.ASCII) is None):
                raise ValueError('thought operation requires a valid semantic id')
            roles = tuple(self.operand_roles)
            if (not roles or len(set(roles)) != len(roles)
                    or tuple(sorted(roles, key=lambda role: int(role[5:]))) != roles
                    or any(re.fullmatch(r'argin[1-9]\d*', role, re.ASCII) is None
                           for role in roles)):
                raise ValueError('thought operation has invalid operand roles')
            if re.fullmatch(r'argout[1-9]\d*', self.result_role, re.ASCII) is None:
                raise ValueError('thought operation has an invalid result role')
            for ids in (self.forward_rule_ids, self.reverse_rule_ids):
                if (not isinstance(ids, tuple)
                        or any(type(rule_id) is not int or rule_id < 0
                               for rule_id in ids)):
                    raise ValueError('thought operation has invalid structural rule ids')
            if not isinstance(self.forms, tuple):
                raise TypeError('thought operation forms must be immutable')
            forms = self.forms
            if not forms:
                raise ValueError('thought operation requires at least one structural form')
            seen = set()
            for form in forms:
                if not isinstance(form, Grammar.ThoughtOperationForm):
                    raise TypeError('thought operation form has an invalid type')
                if form.structural_id in seen:
                    raise ValueError('thought operation has duplicate structural forms')
                seen.add(form.structural_id)
                if (form.operand_roles != roles
                        or form.result_role != self.result_role):
                    raise ValueError('thought operation form disagrees with canonical contract')

    # Order-typing primitives (plan:
    # doc/plans/2026-05-20-knowledge-artifact-order-typed-stm.md
    # §Order-Typed Grammar). A category token like ``NP0`` / ``VP1`` /
    # ``NP*`` / ``NP*+1`` / ``NP*-1`` / ``DET`` (bare = constant 0) is
    # parsed into a ``ParsedCategory(name, order)`` where ``order`` is an
    # ``OrderExpr(kind, delta)``:
    #   kind='constant', delta=N   ->  literal order N
    #   kind='variable', delta=D   ->  rule-local '*' plus delta D
    OrderExpr = _namedtuple('OrderExpr', ['kind', 'delta'])
    ParsedCategory = _namedtuple('ParsedCategory', ['name', 'order'])

    # Per-rule order signature derived from the rule's parsed categories
    # plus its operation name. Semantic order is read from the denoted
    # concepts by ReferenceContext.denoted_order, never from a rule delta.
    RuleOrderSignature = _namedtuple(
        'RuleOrderSignature',
        ['lhs_category', 'lhs_order_expr',
         'rhs_categories', 'rhs_order_exprs',
         'op_name'],
    )

    def __init__(self):
        """Initialize an empty rule catalog; XML configuration happens lazily.

        Rules are populated on first access via ``_ensure_configured``.
        Holds space_role-tagged rule lists, the upward / downward / reverse
        derivations, and the default start symbol ``"S"``.
        """
        self.rules = []
        self.rules_upward = []
        self.order_contracts = {}
        self.rules_downward = []
        # The model-selected source of thought-action identity.  Structural
        # compose/generate families supply the shared contracts, but only the
        # explicit <thought> declarations authorize a boundary action.
        self.thought_rules = []
        self.thought_operations = ()
        self.compose_operators = ()
        self.thought_operators = ()
        self.generate_operators = ()
        # PartSpace meronymic rule tables. Populated only when a
        # grammar file carries a ``<PartSpace>`` section (Phase 8b,
        # doc/plans/2026-05-30-subsymbolic-analyzer-terminal-emitter.md).
        # These are kept SEPARATE from the symbolic tables above: the
        # existing symbolic parser reads ``self.rules`` (== the WS table),
        # so adding a PS section never perturbs symbolic rule ids. PS rules
        # carry space_role 'subsymbolic' and are consumed by the PS analyzer phases.
        self.ps_rules_upward = []
        self.ps_rules_downward = []
        self.ps_rules = []
        # Step 6: Layer-2.5 reverse productions, derived mechanically
        # from rules_upward at load time.  Each entry is
        # ``(args_tuple, reverse_op_name, (lhs,))``.
        self.reverse_rules = []
        self.rule_table = {}
        self._configured = False
        self.interpretation = 0.5
        self.thought_free = False
        # Phase 1 of the SubSpace.what STM refactor: V_sym is the size of
        # the terminal symbol codebook, which WholeSpace wires in once
        # its symbol codebook is built. Until then, the rule namespace
        # starts at 1 (treating V_sym=0). Used only by where_id_for_rule.
        # See doc/plans/2026-05-20-subspace-what-stm-signalrouter-refactor.md
        self.symbol_vocab_size = 0
        # Start patterns -- accepted completed derivation shapes.
        # ``start_symbol`` remains the primary single-category start for
        # legacy identity-rule and reset code; ``start_patterns`` can also
        # carry unreduced accepted forms such as ("S4", "REL", "S4").
        # Configurable via one or more <start>...</start> entries; falls
        # back to "S" (the historical default) when unset.
        self.start_symbol = "S"
        self.start_patterns = (("S",),)
        # Space-scoped starts (Phase R1.1,
        # doc/plans/2026-06-02-unified-subsymbolic-analyzer-and-role-collapsed-grammar.md
        # decision 7 / §4.4). ``WholeSpace.start`` configures the
        # symbolic parse starts; ``start_symbol`` / ``start_patterns``
        # above are the back-compat *alias* of them (id_SS,
        # is_start_pattern, reset and relative-rule code key off the
        # symbolic start). ``PartSpace.start`` configures the
        # analyzer root (``U``) -- a separate namespace the symbolic
        # parser never reads.
        self.ws_start_symbol = "S"
        self.ws_start_patterns = (("S",),)
        self.ps_start_symbol = None
        self.ps_start_patterns = ()
        # WS starts partitioned by ``<start name=...>``: a relative truth
        # is a binary-predicate end-state (the equal / part / whole family),
        # an absolute truth collapses to a single idea. Consumed by
        # ``_relative_start_categories`` (R1.3).
        self.ws_relative_starts = frozenset()
        self.ws_absolute_starts = frozenset()
        # Task 6a (doc/plans/2026-05-29-stm-serial-parallel-modes.md §7):
        # cache of rule_ids that produce a RELATIVE truth (the
        # ``part`` / ``equal`` predicate family). Lazily computed by
        # ``_relative_rule_id_set`` and invalidated on every rule-table
        # bump. ``None`` == not yet computed.
        self._relative_rule_ids_cache = None

    # -- Rule catalog --------------------------------------------------

    def __len__(self):
        """Total rule count after lazy configuration."""
        self._ensure_configured()
        return len(self.rules)

    def __getitem__(self, idx):
        """Return the canonical name string for rule ``idx``."""
        self._ensure_configured()
        return self.rules[idx].canonical

    def arity(self, rule_id):
        """Return the arity (1 or 2) of rule ``rule_id``."""
        return self.rules[rule_id].arity

    def method_name(self, rule_id):
        """Return the Python method name implementing rule ``rule_id``."""
        return self.rules[rule_id].method_name

    def space_role(self, rule_id):
        """Return the space_role tag ('subsymbolic' / 'CS' / 'SS') of rule ``rule_id``."""
        return self.rules[rule_id].space_role


    def operation_signatures(self):
        """Yield (section, spelling, signature) for every declared operation.

        Read the grammar in the direction of execution. A control has no
        explicit operands or return values. Rules can share a spelling across
        sections and even overload it within a section.
        """
        self._ensure_configured()
        for section, controls, rules in (
                ('Synthesize', (), self.ps_rules_upward),
                ('Analyze', (), self.ps_rules_downward),
                ('compose', self.compose_operators, self.rules_upward),
                ('thought', self.thought_operators, self.thought_rules),
                ('generate', self.generate_operators, self.rules_downward)):
            for name in controls:
                yield section, name, OperationSignature(0, 0)
            for rule in rules:
                if rule.method_name:
                    yield (section, rule.surface_name or rule.method_name,
                           OperationSignature(rule.arity, len(rule.lhs.split(','))))

    def binary_rules(self):
        """Return the list of rule_ids that have arity 2."""
        return [i for i in range(len(self.rules)) if self.rules[i].arity == 2]

    # -- WholeSpace / PartSpace rule views --------------------
    #
    # The symbolic parser reads ``self.rules`` (and rules_upward /
    # rules_downward). These read-only aliases name that table the
    # WholeSpace table, mirroring ``ps_rules`` for the PartSpace
    # meronymic table. See
    # doc/plans/2026-05-30-subsymbolic-analyzer-terminal-emitter.md.

    @property
    def ws_rules(self):
        """WholeSpace rule table (alias of the canonical ``rules``)."""
        return self.rules

    # -- Phase 1 GrammarRegistry surface --------------------------------
    #
    # Static lookup API for the SubSpace.what STM refactor. These
    # accessors do not run the live parser; they are pure rule-table
    # reads + a stable .where namespace. See
    # doc/plans/2026-05-20-subspace-what-stm-signalrouter-refactor.md
    # §"Phase 1: Grammar Registry Extraction".

    def num_rules(self):
        """Total rule count (configures lazily if needed)."""
        self._ensure_configured()
        return len(self.rules)

    def rule(self, rule_id):
        """Return the full ``RuleDef`` for ``rule_id``."""
        return self.rules[rule_id]

    def rules_for_space_role(self, space_role, arity=None):
        """Return rule_ids whose ``RuleDef.space_role`` matches ``space_role``.

        ``arity`` optionally filters to that arity (1 or 2).
        """
        self._ensure_configured()
        out = []
        for i, r in enumerate(self.rules):
            if r.space_role != space_role:
                continue
            if arity is not None and r.arity != arity:
                continue
            out.append(i)
        return out

    # -- Phase 1 .where namespace ---------------------------------------
    #
    # The stack-mode .where namespace is:
    #     0                           empty slot
    #     1..V_sym                    terminal symbol locations
    #     V_sym+1..V_sym+R_rule       grammar rule locations
    # V_sym is ``self.symbol_vocab_size``, populated by WholeSpace
    # in Phase 3. Empty/invalid inputs collapse to 0.

    def where_id_for_symbol(self, symbol_id):
        """Stack ``.where`` location for a terminal symbol codebook row.

        Returns 0 for invalid/empty inputs (matches the spec's
        zero-is-empty namespace).
        """
        if symbol_id is None or symbol_id < 0:
            return 0
        return int(symbol_id) + 1

    def where_id_for_rule(self, rule_id):
        """Stack ``.where`` location for a grammar rule.

        Returns 0 for invalid/empty inputs.
        """
        if rule_id is None or rule_id < 0:
            return 0
        return int(self.symbol_vocab_size) + 1 + int(rule_id)

    def decode_where(self, where_id):
        """Decode a stack ``.where`` location back into ``(kind, id)``.

        Inverse of ``where_id_for_symbol`` / ``where_id_for_rule`` (used
        in the Phase 7 reverse path; see
        doc/plans/2026-05-20-subspace-what-stm-signalrouter-refactor.md).

        Returns:
            ``('empty', None)``    when ``where_id <= 0``
            ``('terminal', sym_id)`` when ``1 <= where_id <= V_sym``
            ``('rule', rule_id)``    when ``where_id > V_sym``

        ``where_id`` may be a Python int, a float (the live router
        stores the int in a float tensor), or a 0-D tensor; values are
        coerced to int via ``int(round(...))`` so noisy lookups in a
        float-encoded carrier still land on the right bucket.
        """
        if where_id is None:
            return ('empty', None)
        if hasattr(where_id, 'item'):
            where_id = float(where_id.item())
        wid = int(round(float(where_id)))
        if wid <= 0:
            return ('empty', None)
        v_sym = int(self.symbol_vocab_size)
        if wid <= v_sym:
            return ('terminal', wid - 1)
        return ('rule', wid - v_sym - 1)

    # -- Configuration from XML ----------------------------------------

    # Maps the new space_role-bucket section names to the RuleDef.space_role
    # field. Each space space_role (PartSpace, ConceptualSpace,
    # WholeSpace) reads its own subset by space_role when filtering for
    # which rules are licensed in its forward path.
    # The reverse face of an operator whose inverse has its own name
    # (``synthesize`` is undone by ``analyze``); every other reverse face is
    # ``.reverse``. Read by ``compile_grammar`` and ``_parse_rule``.
    REVERSE_FACE_NAMES = {'synthesize': 'analyze'}

    _SPACE_ROLE_SECTIONS = {
        'percepts': 'subsymbolic',
        'concepts': 'CS',
        'symbols':  'SS',
    }

    def configure(self, grammar_dict):
        """Configure rules from a grammar written as a grammar file is: a
        dict of ``<PartSpace>``?, ``<Symbolic>`` and ``<Anchors>``?, rules
        written without a face and with formals ``I<n>`` / ``O<n>``
        (doc/Language.md, "Grammar files"). This is how a grammar written
        inside a model XML (``<SymbolSpace><language><grammar>``) is read.

        It is compiled by :func:`compile_grammar`, the compiler of grammar
        files, so a rule that writes ``.forward``, ``.thought`` or
        ``.reverse``, or a compiler name ``<op>_argin<n>``, is refused here
        as it is in a file. ``<percepts>``, ``<concepts>`` and ``<symbols>``
        in compose or generate tag their rules with space_role
        'subsymbolic', 'CS' and 'SS'; a rule outside them is tagged 'SS'.
        A ``<start>`` under ``<Symbolic>`` or ``<PartSpace>`` sets the
        starts, as in a grammar file.
        """
        # The retired <Queries> catalogue is named before the compiler
        # refuses it as an unknown list.
        if self._contains_retired_queries_block(grammar_dict):
            raise ValueError(
                'Queries is retired; declare boundary operators in <thought>')
        compiled = compile_grammar(grammar_dict)
        starts = self._pop_starts(compiled)
        if starts != (None, None):
            self._configure_starts(*starts)
        self._configure_compiled(compiled)

    @staticmethod
    def _pop_starts(compiled):
        """Remove and return the ``<start>`` entries of a compiled grammar's
        ``<PartSpace>`` and ``<Symbolic>``, so they are not read as rules."""
        return tuple(
            block.pop('start', None) if isinstance(block, dict) else None
            for block in (compiled.get('PartSpace'), compiled.get('Symbolic')))

    def _configure_compiled(self, grammar_dict):
        """Fill the rule tables from a grammar compiled by
        :func:`compile_grammar` (operator calls with their face,
        per-operator formals)."""
        self.rules_upward = []
        self.order_contracts = {}
        self.rules_downward = []
        self.ps_rules_upward = []
        self.ps_rules_downward = []
        self.thought_rules = []
        self.thought_operations = ()
        self.compose_operators = ()
        self.thought_operators = ()
        self.generate_operators = ()
        self._configured = True

        # Phase 8b (doc/plans/2026-05-30-subsymbolic-analyzer-terminal-emitter.md):
        # <PartSpace> nests <Synthesize> (parts -> whole) and <Analyze>
        # (whole -> parts), read into the separate ps_* tables tagged
        # space_role 'subsymbolic'; <Symbolic> is the one parent of the three
        # sibling lists <compose> / <thought> / <generate>, read into the
        # symbolic tables (so symbolic rule ids are unperturbed by the
        # presence of a PS section); role-labelled faces in those lists
        # derive the one thought-operation catalogue.
        ps_block = grammar_dict.get('PartSpace')
        ws_block = grammar_dict['Symbolic']
        self.generate_declared = 'generate' in ws_block
        if isinstance(ps_block, dict):
            self._fill_section(self.ps_rules_upward,
                               ps_block.get('Synthesize') or {},
                               default_space_role='subsymbolic')
            self._fill_section(self.ps_rules_downward,
                               ps_block.get('Analyze') or {},
                               default_space_role='subsymbolic')
        self.compose_operators = self._read_loop_operators(ws_block.get('compose') or {}, 'compose')
        self.thought_operators = self._read_loop_operators(ws_block.get('thought') or {}, 'thought')
        self._read_generate_operators(ws_block.get('generate') or {})
        self._fill_section(self.rules_upward,
                           ws_block.get('compose') or {})
        self._fill_thought_section(ws_block.get('thought') or {})
        self._fill_section(self.rules_downward,
                           ws_block.get('generate') or {})
        # Parse the top-level <Anchors> section (Alec 2026-07-13): the
        # CLOSED-CLASS surfaces of the relation operators — NP-R-NP is a
        # grammatical form (the "is of definition", not reducible to the
        # "is of predication"), so its R-words anchor SYNTACTICALLY:
        # ``surface_anchors[surface.casefold()] -> operator name``. An
        # anchored word's slot resolves to the operator's role directly
        # (no learned centroid needed).
        self.surface_anchors = {}
        a_block = grammar_dict.get('Anchors')
        if isinstance(a_block, dict):
            for _op, _surf in a_block.items():
                _surfs = (_surf if isinstance(_surf, list) else [_surf])
                for _entry in _surfs:
                    for _s in str(_entry).split(','):
                        _s = _s.strip()
                        if _s:
                            self.surface_anchors[_s.casefold()] = \
                                str(_op).strip()
        # Canonical union so callers reading `g.rules` see upward first,
        # then downward. Upward rule IDs stay stable for existing code.
        self.rules = list(self.rules_upward) + list(self.rules_downward)
        self.ps_rules = list(self.ps_rules_upward) + list(self.ps_rules_downward)
        self.thought_operations = self._derive_thought_operations()
        self.rule_table = {idx: rule.canonical
                           for idx, rule in enumerate(self.rules)}
        # Step 6 parity: derive Layer-2.5 reverse rules from upward
        # productions.
        self.reverse_rules = self._derive_reverse_rules(self.rules_upward)
        self.id_SS = self._find_identity_rule_id(self.start_symbol)
        self._bump_rule_table_version()

    @staticmethod
    def _contains_retired_queries_block(value):
        """Whether a grammar mapping contains a retired ``<Queries>`` block.

        This deliberately walks only container structure; grammar text is not
        interpreted here.  It keeps rejection atomic for both top-level and
        ``<Symbolic>``-sectioned XML without making a second parser or a
        compatibility path for the retired catalogue.
        """
        if isinstance(value, dict):
            return ('Queries' in value or any(
                Grammar._contains_retired_queries_block(item)
                for item in value.values()))
        if isinstance(value, (list, tuple)):
            return any(Grammar._contains_retired_queries_block(item)
                       for item in value)
        return False

    @staticmethod
    def _thought_role_tokens(method, tokens, kind):
        """Return canonical role labels from one structural face side.

        A normal category rule is not a thought operation merely because it
        has a method name.  Role-labelled operation faces use exactly
        ``<method>_argin1 … <method>_arginN`` and ``<method>_argout1``. Seeing any
        same-method suffix therefore makes a malformed role spelling a load
        error rather than silently omitting a boundary action.
        """
        prefix = str(method) + '_'
        values = tuple(str(token).strip() for token in tokens if str(token).strip())
        role_like = tuple(token for token in values if token.startswith(prefix))
        if not role_like:
            return None
        pattern = re.compile(re.escape(str(method)) + r'_' + kind + r'([1-9]\d*)$')
        labels = []
        for token in values:
            match = pattern.fullmatch(token)
            if match is None:
                raise ValueError(
                    f'thought operation {method!r} has malformed {kind}-role {token!r}')
            labels.append(kind + match.group(1))
        if not labels or len(set(labels)) != len(labels):
            raise ValueError(f'thought operation {method!r} has ambiguous {kind}-roles')
        ordered = tuple(sorted(labels, key=lambda role: int(role[len(kind):])))
        if tuple(labels) != ordered:
            raise ValueError(
                f'thought operation {method!r} must declare {kind}-roles in canonical order')
        return ordered

    def _thought_contract_from_rule(self, rule, direction):
        """Derive a role contract from one compose or generate declaration."""
        method = getattr(rule, 'method_name', None)
        if not isinstance(method, str) or not method:
            return None
        # A field composition names an explicit working-set operand. The
        # thought face owns its own context read and retains its declared
        # query contract; it is not an alias for that two-position compose.
        if direction != 'thought' and getattr(GRAMMAR_LAYER_CLASSES.get(method), 'field_operand', None):
            return None
        lhs = tuple(part.strip() for part in str(rule.lhs).split(',') if part.strip())
        rhs = tuple(rule.rhs_symbols or ())
        spelling = rule.surface_name or method
        if direction in ('forward', 'thought'):
            inputs = self._thought_role_tokens(spelling, rhs, 'argin')
            outputs = self._thought_role_tokens(spelling, lhs, 'argout')
        elif direction == 'reverse':
            inputs = self._thought_role_tokens(spelling, lhs, 'argin')
            outputs = self._thought_role_tokens(spelling, rhs, 'argout')
        else:
            raise ValueError(f'unknown structural direction {direction!r}')
        if inputs is None and outputs is None:
            return None
        if inputs is None or outputs is None:
            raise ValueError(
                f'thought operation {method!r} has an incomplete {direction} role contract')
        if getattr(GRAMMAR_LAYER_CLASSES.get(method), 'preserves_pair', False):
            if len(inputs) != 2 or len(outputs) != 2:
                raise ValueError('a pair rewrite requires two inputs and two outputs')
            return None
        if len(outputs) != 1:
            raise ValueError(
                f'thought operation {method!r} requires exactly one result role')
        expected = tuple('argin' + str(index) for index in range(1, len(inputs) + 1))
        if inputs != expected:
            raise ValueError(
                f'thought operation {method!r} has non-contiguous operand roles')
        if outputs != ('argout1',):
            raise ValueError(
                f'thought operation {method!r} requires canonical result role argout1')
        return method, inputs, outputs[0]

    def _derive_thought_operations(self):
        """Join explicit thought declarations to role-labelled structural faces.

        Compose/generate declarations and explicit thought declarations share
        exact contracts where a face appears in more than one section. The
        model's <thought> list orders the forms a boundary controller may use;
        it may also contain a thought-only face. A structural family is never
        an implicit thought action.
        """
        def identity(rule, structural_id, operand_roles):
            declared_family = getattr(rule, 'thought_family', None)
            declared_permutation = getattr(rule, 'thought_permutation', None)
            if declared_family is None:
                if declared_permutation is not None:
                    raise ValueError(
                        f'thought operation {structural_id!r} declares a permutation '
                        'without a canonical family')
                return structural_id, operand_roles
            permutation = tuple(declared_permutation or ())
            if (len(permutation) != len(operand_roles)
                    or set(permutation) != set(operand_roles)):
                raise ValueError(
                    f'thought operation {structural_id!r} has an invalid '
                    'canonical role permutation')
            return declared_family, permutation

        families = {}
        faces = (
            ('forward', self.rules_upward, 0),
            ('reverse', self.rules_downward, len(self.rules_upward)),
        )
        for direction, rules, offset in faces:
            for local_id, rule in enumerate(rules):
                contract = self._thought_contract_from_rule(rule, direction)
                if contract is None:
                    if (getattr(rule, 'thought_family', None) is not None
                            or getattr(rule, 'thought_permutation', None) is not None):
                        raise ValueError(
                            'thought family metadata requires a role-labelled structural face')
                    continue
                structural_id, operand_roles, result_role = contract
                semantic_id, permutation = identity(
                    rule, structural_id, operand_roles)
                family = families.get(semantic_id)
                if family is None:
                    family = {
                        'operand_roles': operand_roles,
                        'result_role': result_role,
                        'forms': {},
                    }
                    families[semantic_id] = family
                elif (family['operand_roles'] != operand_roles
                      or family['result_role'] != result_role):
                    raise ValueError(
                        f'thought operation {semantic_id!r} has conflicting role contracts')
                form = family['forms'].get(structural_id)
                if form is None:
                    form = {
                        'operand_roles': operand_roles,
                        'result_role': result_role,
                        'permutation': permutation,
                        'forward_rule_ids': [],
                        'reverse_rule_ids': [],
                    }
                    family['forms'][structural_id] = form
                elif (form['operand_roles'] != operand_roles
                      or form['result_role'] != result_role
                      or form['permutation'] != permutation):
                    raise ValueError(
                        f'thought operation form {structural_id!r} has conflicting '
                        'family or role-permutation declarations')
                form[direction + '_rule_ids'].append(offset + local_id)

        selected, selected_order = {}, []
        for thought_rule in self.thought_rules:
            contract = self._thought_contract_from_rule(thought_rule, 'thought')
            if contract is None:
                raise ValueError(
                    '<thought> requires a role-labelled op.thought declaration')
            structural_id, operand_roles, result_role = contract
            semantic_id, permutation = identity(
                thought_rule, structural_id, operand_roles)
            family = families.get(semantic_id)
            if family is None:
                family = {
                    'operand_roles': operand_roles,
                    'result_role': result_role,
                    'forms': {},
                }
                families[semantic_id] = family
            elif (family['operand_roles'] != operand_roles
                    or family['result_role'] != result_role):
                raise ValueError(
                    f'thought operation {semantic_id!r} disagrees with its '
                    'structural role contract')
            form = family['forms'].get(structural_id)
            if form is None:
                form = {
                    'operand_roles': operand_roles,
                    'result_role': result_role,
                    'permutation': permutation,
                    'forward_rule_ids': [],
                    'reverse_rule_ids': [],
                }
                family['forms'][structural_id] = form
            elif (form['operand_roles'] != operand_roles
                    or form['result_role'] != result_role
                    or form['permutation'] != permutation):
                raise ValueError(
                    f'thought operation form {structural_id!r} disagrees with '
                    'its structural role contract')
            selection = selected.get(semantic_id)
            if selection is None:
                selection = {'forms': [], 'seen': set(), 'predicate': thought_rule.predicate_identity}
                selected[semantic_id] = selection
                selected_order.append(semantic_id)
            if structural_id in selection['seen']:
                raise ValueError(
                    f'thought operation form {structural_id!r} is declared twice')
            selection['seen'].add(structural_id)
            selection['forms'].append((structural_id, form))

        operations = []
        for semantic_id in selected_order:
            family = families[semantic_id]
            forms = tuple(
                self.ThoughtOperationForm(
                    structural_id=structural_id,
                    operand_roles=form['operand_roles'],
                    result_role=form['result_role'],
                    permutation=form['permutation'],
                    forward_rule_ids=tuple(form['forward_rule_ids']),
                    reverse_rule_ids=tuple(form['reverse_rule_ids']))
                for structural_id, form in selected[semantic_id]['forms'])
            operations.append(self.ThoughtOperationSpec(
                semantic_id=semantic_id,
                operand_roles=family['operand_roles'],
                result_role=family['result_role'],
                forward_rule_ids=tuple(
                    rule_id for form in forms for rule_id in form.forward_rule_ids),
                reverse_rule_ids=tuple(
                    rule_id for form in forms for rule_id in form.reverse_rule_ids),
                forms=forms, predicate_identity=selected[semantic_id]['predicate']))
        return tuple(operations)

    def _find_identity_rule_id(self, symbol):
        # Identity rule: LHS == RHS, arity 1, method_name None.
        # Used as the no-op grammatical transition at padding columns of
        # the static per-word loop (doc/plans/2026-05-20-static-per-word-loop-impl.md).
        for idx, rule in enumerate(self.rules_upward):
            if (rule.lhs == symbol
                    and rule.method_name is None
                    and rule.arity == 1
                    and rule.rhs_symbols == (symbol,)):
                return idx
        return None

    def is_start_pattern(self, categories):
        """Return True iff ``categories`` is an accepted start pattern."""
        self._ensure_configured()
        pattern = tuple(str(c).strip() for c in categories if str(c).strip())
        return pattern in set(self.start_patterns)

    def _fill_section(self, target, section_dict, default_space_role='SS'):
        """Read a parse / generate section, dispatching to per-space_role
        rule lists when `<symbols>` / `<concepts>` / `<percepts>`
        sub-sections are present, or to the cross-space_role reader otherwise.

        Space-role-bucket detection is non-destructive: a section with both a
        `<rule>` directly and space_role sub-sections will read both, with the
        direct rules tagged ``default_space_role`` ('SS' for a Symbolic
        list, 'subsymbolic' for a PartSpace list).
        """
        if not isinstance(section_dict, dict):
            return
        # Space-role sub-sections.
        for space_role_key, space_role_letter in self._SPACE_ROLE_SECTIONS.items():
            space_role_block = section_dict.get(space_role_key)
            if space_role_block:
                self._fill_rule_list(target, space_role_block, space_role=space_role_letter)
        # Direct rules (no space_role wrapper) -> the section's default space_role.
        direct_keys = [k for k in section_dict.keys()
                       if k not in self._SPACE_ROLE_SECTIONS]
        if direct_keys:
            direct = {k: section_dict[k] for k in direct_keys}
            self._fill_rule_list(target, direct, space_role=default_space_role)

    def _read_loop_operators(self, section_dict, list_name):
        """The loop operators a list declares by ``<operator>name</operator>``:
        ``look``, ``enqueue``, the tree operators, ``done`` and the
        delimiters. They are not rules of the chart; the one loop holds each
        whatever the grammar declares (``LanguageSpace.LOOK_OPERATORS``,
        ``LanguageSpace.TREE_OPERATORS``), so a list only says where an
        operator is listed."""
        if not isinstance(section_dict, dict):
            return ()
        declared = section_dict.get('operator') or ()
        declared = (declared,) if isinstance(declared, str) else tuple(declared)
        names = tuple(str(name).strip() for name in declared)
        operators = LanguageSpace.TREE_OPERATORS
        if TheXMLConfig.get('architecture.sensoryField', default=False):
            operators = (*operators, 'blink')
        unknown = [name for name in names if name not in ('look', 'done', 'enqueue', *operators)
                   and re.fullmatch(r'Delimiter[1-9][0-9]*', name) is None]
        if unknown:
            raise ValueError(f'<{list_name}> declares operators the loop does not have: {unknown}')
        return names

    def _read_generate_operators(self, section_dict):
        """Terminal actions offered by this generate grammar."""
        declared = section_dict.get('operator', ()) if isinstance(section_dict, dict) else ()
        names = (declared,) if isinstance(declared, str) else tuple(declared)
        if any(name != 'act' for name in names):
            raise ValueError(f'unknown generate terminal operator in {names}')
        self.generate_operators = names

    def _fill_thought_section(self, section_dict):
        """Read the `<thought>` list: the thought rules and loop operators
        this model lists for thinking.

        Thought rules use the ordinary role-labelled `<rule>` syntax but are
        not inserted into either structural rule table, so they have no chart
        rule IDs; their source order is the model-owned thought action order
        after contract joins. Its `<operator>` entries are read by
        `_read_loop_operators`.
        """
        if not isinstance(section_dict, dict):
            return
        unexpected = set(section_dict).difference({'rule', 'operator'})
        if unexpected:
            names = ', '.join(sorted(str(name) for name in unexpected))
            raise ValueError(
                f'<thought> accepts only role-labelled <rule> and <operator> entries, got {names}')
        self._fill_rule_list(self.thought_rules, section_dict, face='thought')

    def _fill_rule_list(self, target, rules_dict, space_role='SS', face=None):
        """Parse the compiled ``<rule>`` entries of ``rules_dict``
        (:func:`compile_grammar`) and append them to ``target``, each
        tagged with the supplied space_role letter. ``<operator>`` entries
        are loop operators (``_read_loop_operators``), not rules.
        """
        # New syntax: <rule>head = body</rule> — head may be a comma-
        # separated tuple of categories (for multi-output downward rules
        # like `S,S = intersection_inv(VO)`). Body is a function call
        # (`f(A, B)`), bare-symbol sequence (`A B`), or a single category
        # (`C` / `A`). Rules in this form arrive under the 'rule' key
        # because that's the XML element name used.
        # Optional attribute: width="MIN..MAX" gates the rule to cells
        # whose width falls in [MIN, MAX]. MIN/MAX may be 0 (no bound),
        # plain integers, or 'N' (means: equals chart's full input N --
        # signals "root span only" when both ends are 'N'). When the
        # XML element has attributes the parser delivers it as a dict
        # with '_' holding the text; bare strings have no width set.
        rule_entries = rules_dict.get('rule', None)
        if rule_entries is not None:
            if isinstance(rule_entries, str) or isinstance(rule_entries, dict):
                rule_entries = [rule_entries]
            for entry in rule_entries:
                if isinstance(entry, dict):
                    text = str(entry.get('_', '')).strip()
                    width_raw = entry.get('width', None)
                    query_raw = entry.get('query', None)
                    family_raw = entry.get('family', None)
                    permutation_raw = entry.get('permutation', None)
                    reference_raw = entry.get('reference', None)
                    clause_raw = entry.get('clause', None)
                    head_raw = entry.get('head', None)
                else:
                    text = str(entry)
                    width_raw = None
                    query_raw = None
                    family_raw = None
                    permutation_raw = None
                    reference_raw = None
                    clause_raw = head_raw = None
                if '=' not in text:
                    raise ValueError(
                        f"<rule> requires 'head = body' syntax, got: {text!r}")
                lhs_raw, body = text.split('=', 1)
                lhs = ','.join(p.strip() for p in lhs_raw.split(',') if p.strip())
                rule = self._parse_rule(lhs, body.strip(), space_role=space_role)
                attributes = entry if isinstance(entry, dict) else {}
                implementation = attributes.get('implementation', rule.method_name)
                if implementation in ('and', 'or'):
                    replacement = {'and': 'intersection', 'or': 'union'}[implementation]
                    raise ValueError(f'field operator {implementation} is retired; use {replacement}')
                self._check_operator_availability(implementation, face=face)
                contract = GRAMMAR_LAYER_CLASSES.get(implementation)
                if 'sentence' in attributes:
                    args, _, result = attributes['sentence'].partition(':')
                    inputs = tuple(args.split())
                    outputs = ('IDEA', 'REL', 'I1') + (('I2',) if rule.arity == 2 else ())
                    if (target is not self.rules_upward or len(inputs) != rule.arity
                            or any(x not in ('S', 'IDEA', 'REL') for x in inputs)
                            or result not in outputs):
                        raise ValueError(f"invalid sentence signature for {implementation}: {attributes['sentence']}")
                    rule = rule._replace(sentence=(*inputs, result))
                if 'orders' in attributes or 'openRoles' in attributes:
                    from OrderContract import Contract, register
                    if not rule.sentence or 'orders' not in attributes:
                        raise ValueError('order declaration requires sentence categories and orders')
                    typed = Contract.parse(rule.method_name, rule.sentence, attributes['orders'],
                                           attributes.get('openRoles', 0))
                    for spelling in (implementation, rule.method_name):
                        if self.order_contracts.setdefault(spelling, typed) != typed:
                            raise ValueError(f'ambiguous order declarations for {spelling}')
                    rule = rule._replace(order_contract=typed, rule_id=register(typed))
                elif target is self.rules_downward and implementation in self.order_contracts:
                    from OrderContract import register
                    typed = self.order_contracts[implementation]
                    rule = rule._replace(order_contract=typed, rule_id=register(typed))
                if 'stm' in attributes:
                    if (attributes['stm'] != 'field' or target is not self.rules_upward or rule.arity not in (1, 2)
                            or not getattr(contract, 'field_only', False)):
                        raise ValueError('stm="field" requires a unary or binary compose field operator')
                    rule = rule._replace(stm_field=True)
                if contract is not None:
                    for method in ('compose_extend', 'generate_extend'):
                        if not callable(getattr(contract, method, None)):
                            raise ValueError(f'grammar operator {implementation} lacks {method}')
                if 'implementation' in attributes:
                    from Queries import THOUGHT_EXECUTORS
                    available = set(GRAMMAR_LAYER_CLASSES) | {'sigma', 'pi', 'merge', 'emit_head', 'boundary'}
                    if face == 'thought':
                        available.update(THOUGHT_EXECUTORS)
                    if implementation not in available:
                        raise ValueError(f'unknown rule implementation: {implementation}')
                rule = self._declared_rule(rule._replace(
                    surface_name=rule.method_name, method_name=implementation))
                if face == 'thought':
                    predicate = getattr(GRAMMAR_LAYER_CLASSES.get(implementation), 'thought_predicate_identity', None)
                    rule = rule._replace(predicate_identity=predicate)
                if 'predicate' in attributes:
                    rule = rule._replace(predicate_identity=attributes['predicate'])
                if 'referent' in attributes:
                    if attributes['referent'] not in ('mint', 'bind', 'kind'):
                        raise ValueError('referent must declare mint, bind or kind')
                    rule = rule._replace(determiner_mode=attributes['referent'])
                if 'relation' in attributes:
                    if attributes['relation'] not in ('part', 'whole', 'equal', 'implies'):
                        raise ValueError('relation requires a declared row relation')
                    rule = rule._replace(relation_kind=attributes['relation'])
                operands = tuple(part.strip() for part in str(attributes['operands']).split(',')) if 'operands' in attributes else rule.operand_kinds
                if len(operands) != rule.arity or any(kind not in ('field', 'symbol') for kind in operands):
                    raise ValueError('operands require a field or symbol kind per input')
                if 'field' in operands and not rule.field_eligible:
                    raise ValueError('order-dependent implementations cannot take a field operand')
                contract = GRAMMAR_LAYER_CLASSES.get(rule.method_name)
                if getattr(contract, 'field_only', False) and 'symbol' in operands:
                    raise ValueError('Boolean operations require field operands')
                if 'writes' in attributes:
                    from AccessibleMind import OperatorEffects
                    writes = tuple(part.strip() for part in str(attributes['writes']).split(',') if part.strip())
                    declared = OperatorEffects(rule.effect_reads, writes)
                    expected = OperatorEffects(rule.effect_reads, rule.effect_writes)
                    if set(declared.writes) != set(expected.writes):
                        raise ValueError('writes must declare the complete implementation contract, with no extra effects')
                from AccessibleMind import OperatorEffects, OperatorFootprint
                footprint = {}
                for name in ('reads', 'writes'):
                    attribute = 'footprint' + name.title()
                    expected = getattr(rule, 'footprint_' + name)
                    values = (tuple(part.strip() for part in str(attributes[attribute]).split(',') if part.strip())
                              if attribute in attributes else expected)
                    if set(values) != set(expected):
                        raise ValueError(f'footprint {name} must declare the complete implementation contract')
                    footprint[name] = values
                OperatorFootprint(**footprint).check_effects(OperatorEffects(rule.effect_reads, rule.effect_writes))
                rule = rule._replace(operand_kinds=operands)
                if clause_raw is not None:
                    if clause_raw not in ('S', 'VP', 'implies'):
                        raise ValueError('clause requires S, VP, or implies')
                    if clause_raw in ('VP', 'implies') and rule.arity != 2:
                        raise ValueError('a predicate or implication requires two inputs')
                    rule = rule._replace(clause_form=clause_raw)
                if head_raw is not None:
                    if (re.fullmatch(r'argin[1-9]\d*', str(head_raw)) is None
                            or int(str(head_raw)[5:]) > rule.arity):
                        raise ValueError('head requires one declared input role')
                    rule = rule._replace(head_role=int(str(head_raw)[5:]))
                # Apply width gate if specified.
                if width_raw is not None:
                    w_min, w_max = self._parse_width_attr(str(width_raw))
                    rule = rule._replace(
                        width_min=int(w_min), width_max=int(w_max))
                if query_raw is not None:
                    raise ValueError(
                        'rule query attribute is retired; mode belongs to the completed idea')
                if family_raw is not None or permutation_raw is not None:
                    family, permutation = self._parse_thought_form_attrs(
                        family_raw, permutation_raw)
                    rule = rule._replace(
                        thought_family=family, thought_permutation=permutation)
                if reference_raw is not None:
                    references = tuple(item.strip() for item in str(reference_raw).split(','))
                    if (len(set(references)) != len(references) or any(
                            re.fullmatch(r'argin[1-9]\d*', role) is None
                            or int(role[5:]) > rule.arity for role in references)):
                        raise ValueError('reference requires distinct positional input roles')
                    rule = rule._replace(reference_roles=references)
                target.append(rule)


    @staticmethod
    def _check_operator_availability(implementation, *, face):
        """All grammar syntaxes and implementation aliases share retirement checks."""
        retired = {'and': 'intersection', 'or': 'union',
                   'what': 'ask (open references) or recall (LTM lookup)',
                   'lookup': 'recall', 'chunk': 'synthesize; inverse analyze',
                   'true': 'measure', 'queryPart': 'part', 'queryEqual': 'a grammar-declared equality query',
                   'quantize': 'all concepts are symbolized; conceptualize is future work',
                   'arma': 'sentenceExpectation and gain', 'expect': 'sentenceExpectation and gain'}
        if implementation in retired:
            raise ValueError(f'{implementation} is retired; use {retired[implementation]}')

    def rule_by_id(self, rule_id):
        """Return the canonical production string for a rule_id (0-based)."""
        return self.rule_table[rule_id]

    @staticmethod
    def _parse_width_attr(text):
        """Parse a ``width="MIN..MAX"`` attribute into (min, max) ints.

        Accepted forms:
          ``"3..5"``     → (3, 5)
          ``"5"``        → (5, 5)  (single value: exact width)
          ``"3.."``      → (3, 0)  (no upper bound; 0 means open)
          ``"..5"``      → (0, 5)  (no lower bound)
          ``"N..N"``     → (-1, -1) (both equal full chart N; resolved
                                     to the actual N at runtime; sentinel
                                     -1 means 'use the live N from data.shape')
        Anything else falls back to (0, 0) = no gate.
        """
        s = str(text).strip()
        if not s:
            return (0, 0)
        if '..' in s:
            lo_s, hi_s = s.split('..', 1)
        else:
            lo_s = hi_s = s
        def _one(v):
            """Coerce one bound from the width attribute to an int sentinel.

            Empty / unparseable -> 0 (no bound). ``'N'`` -> -1 sentinel
            meaning "use the live N from data.shape". Else integer.
            """
            v = v.strip()
            if not v:
                return 0
            if v.upper() == 'N':
                return -1
            try:
                return int(v)
            except ValueError:
                return 0
        return (_one(lo_s), _one(hi_s))

    @staticmethod
    def _parse_bool_attr(value):
        """Parse loose XML boolean attribute values."""
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        return text in ('1', 'true', 'yes', 'y', 'on')

    @staticmethod
    def _parse_thought_form_attrs(family_raw, permutation_raw):
        """Parse the grammar-owned canonical-family/permutation declaration.

        A converse remains an ordinary structural operator in compose and
        generate.  Its ``family`` names the one canonical boundary identity;
        ``permutation`` lists the source role for canonical ``argin1 … arginN``.
        Requiring both attributes avoids a silent alias convention hidden in
        Python or an executor table.
        """
        if family_raw is None or permutation_raw is None:
            raise ValueError(
                'thought family and permutation attributes must be declared together')
        family = str(family_raw).strip()
        if re.fullmatch(r'[A-Za-z_]\w*(?:-\w+)*', family, re.ASCII) is None:
            raise ValueError('thought family attribute requires a valid canonical id')
        if isinstance(permutation_raw, (list, tuple)):
            values = tuple(str(value).strip() for value in permutation_raw)
        else:
            values = tuple(
                value.strip() for value in str(permutation_raw).split(',')
                if value.strip())
        if not values or any(
                re.fullmatch(r'argin[1-9]\d*', value, re.ASCII) is None
                for value in values):
            raise ValueError(
                'thought permutation attribute requires comma-separated argin roles')
        return family, values

    @staticmethod
    def _parse_category(token):
        """Parse a category token into ``(name, OrderExpr)``.

        Accepts (plan:
        doc/plans/2026-05-20-knowledge-artifact-order-typed-stm.md
        §Order-Typed Grammar):

          ``DET``     -> name='DET', order=constant 0   (bare = sugar for 0)
          ``NP3``     -> name='NP',  order=constant 3
          ``VP1``     -> name='VP',  order=constant 1
          ``S4``      -> name='S',   order=constant 4
          ``NP*``     -> name='NP',  order=variable +0  (rule-local *)
          ``NP*+1``   -> name='NP',  order=variable +1
          ``NP*-1``   -> name='NP',  order=variable -1

        2026-05-20 Kleene restoration (path-to-complete §2): the
        polymorphic ``*`` form is restored alongside explicit constants.
        At REDUCE time the rule-local ``*`` is bound from the operand's
        order and propagated through the rule's other slots. Bare
        categories (no annotation) still bind to constant 0.

        Whitespace around the token is stripped. Malformed tokens
        raise ``ValueError``.
        """
        s = str(token).strip()
        if not s:
            raise ValueError(f"Cannot parse category: {token!r}")
        if re.fullmatch(r'(?:[A-Za-z_]\w*(?:-\w+)*_)?arg(?:in|out)[1-9]\d*', s):
            # The trailing number is an operand position, never its order.
            return Grammar.ParsedCategory(
                name=s, order=Grammar.OrderExpr(kind='variable', delta=0))
        i = 0
        while i < len(s) and (s[i].isalpha() or s[i] == '_'):
            i += 1
        if i == 0:
            raise ValueError(f"Cannot parse category: {token!r}")
        name = s[:i]
        suffix = s[i:]
        if not suffix:
            return Grammar.ParsedCategory(
                name=name,
                order=Grammar.OrderExpr(kind='constant', delta=0))
        # Kleene form: '*', '*+N', '*-N'.
        if suffix.startswith('*'):
            rest = suffix[1:]
            if not rest:
                delta = 0
            else:
                try:
                    delta = int(rest)
                except ValueError:
                    raise ValueError(
                        f"Cannot parse category: {token!r} "
                        f"(Kleene suffix must be '*', '*+N', or '*-N')")
            return Grammar.ParsedCategory(
                name=name,
                order=Grammar.OrderExpr(kind='variable', delta=delta))
        try:
            delta = int(suffix)
        except ValueError:
            raise ValueError(
                f"Cannot parse category: {token!r} "
                f"(suffix must be a constant integer or a Kleene '*' form)")
        return Grammar.ParsedCategory(
            name=name,
            order=Grammar.OrderExpr(kind='constant', delta=delta))

    def _rule_order_signature(self, rule):
        """Compute the ``RuleOrderSignature`` for a parsed ``RuleDef``.

        Parses ``rule.lhs`` and each ``rule.rhs_symbols`` token through
        ``_parse_category`` to extract category names + ``OrderExpr``s.
        Categories describe grammar positions; denoted_order reads concept
        orders, including predication and selection of a kind member.
        """
        lhs_parsed = Grammar._parse_category(rule.lhs)
        rhs_parsed = tuple(
            Grammar._parse_category(s) for s in (rule.rhs_symbols or ()))
        op = rule.method_name
        return Grammar.RuleOrderSignature(
            lhs_category=lhs_parsed.name,
            lhs_order_expr=lhs_parsed.order,
            rhs_categories=tuple(p.name for p in rhs_parsed),
            rhs_order_exprs=tuple(p.order for p in rhs_parsed),
            op_name=op,
        )

    # No static validation of ``RuleOrderSignature`` at grammar-load time:
    # words are mapped to the category codebook by *soft assignment* that
    # participates in the parser's superposition state. Whether a given
    # word fills an ``NP3`` vs ``NP4`` slot is a runtime / superposition
    # question — not a fact the grammar can pre-empt. Order admissibility
    # therefore lives in STM REDUCE (Phase 2), where the soft category
    # distributions of operands are matched against the rule's order
    # signature dynamically.

    def _parse_rule(self, lhs, rhs, space_role='SS'):
        """Parse one compiled ``lhs = rhs`` rule string into a ``RuleDef``
        namedtuple.

        ``rhs`` can be a function call (``f(A, B)``), a bare-symbol
        sequence (``A B``), or a single category. :func:`compile_grammar`
        writes each call with the face of its list (``.forward``,
        ``.thought``, ``.reverse``, ``synthesize.analyze``), which is
        stripped from the operator name here. ``space_role`` is the
        per-rule routing tag.
        """
        # `space_role` may be 'SS' (symbols, default), 'CS' (concepts), or
        # 'subsymbolic' (percepts). Set by `_fill_section` from <symbols> /
        # <concepts> / <percepts> sub-sections under <parse> /
        # <generate>. Used by space-space_role filters at runtime to gate
        # which rules apply in each space's forward path.

        if re.search(r'\bsilence\b', rhs):
            raise ValueError('silence is in no grammar file: the closing applies it')

        if '(' in rhs:
            func_name = rhs[:rhs.index('(')]
            args_str = rhs[rhs.index('(') + 1:rhs.rindex(')')]
            args = [a.strip() for a in args_str.split(',') if a.strip()]
            arity = len(args)
            # Strip the face the compiler wrote to recover the bare
            # op-name; the face is the list the rule sits in.
            if func_name.endswith('.forward'):
                func_name = func_name[:-len('.forward')]
            elif func_name.endswith('.thought'):
                func_name = func_name[:-len('.thought')]
            elif func_name in {f'{op}.{face}' for op, face in self.REVERSE_FACE_NAMES.items()}:
                func_name = func_name.partition('.')[0]
            elif func_name.endswith('.reverse'):
                func_name = func_name[:-len('.reverse')]
            # Note: `pi` / `sigma` and other layer-name forms remain
            # as-authored in `method_name`. They resolve to the
            # semantic op name (`intersection` / `union`) at dispatch
            # time via SyntacticLayer's _METHOD_ALIASES lookup; that
            # keeps `RuleDef.method_name` faithful to what the XML
            # said while letting `_RULE_METHODS` stay keyed on the
            # semantic names.
            canonical = f"{lhs} -> {rhs}"
            return self._declared_rule(self.RuleDef(
                space_role, canonical, arity, func_name, lhs, tuple(args)))
        if rhs == 'epsilon':
            return self.RuleDef(space_role, f"{lhs} -> epsilon", 0, None,
                                lhs, ())
        if rhs == lhs:
            return self.RuleDef(space_role, f"{lhs} -> {rhs}", 1, None,
                                lhs, (rhs,))
        # Bare-symbol-sequence form: '<VO>V O</VO>' or '<S>S VO</S>'.
        # RHS is a whitespace-separated sequence of nonterminal / terminal
        # category names. method_name='merge' signals the typed compose
        # path (Phase B chart-like pair selection) vs. the legacy function
        # dispatch. arity = number of RHS slots (0 is already handled by
        # the epsilon branch; unary passthrough is handled by rhs == lhs).
        parts = rhs.split()
        if parts and all(p.isidentifier() for p in parts):
            arity = len(parts)
            # 'C' is the pseudo-terminal used in downward productions:
            # 'S -> C' means "emit the codebook atom that best matches the
            # current deep state." It dispatches through emit_head, not
            # merge, because there's nothing to combine — just a lookup.
            if len(parts) == 1 and parts[0] == 'C':
                method = 'emit_head'
            else:
                method = 'merge'
            return self.RuleDef(space_role, f"{lhs} -> {rhs}", arity, method,
                                lhs, tuple(parts))
        raise ValueError(f"Cannot parse grammar rule: {lhs} -> {rhs}")

    @staticmethod
    def _derive_reverse_rules(forward_rules):
        """Mechanically derive Layer-2.5 reverse productions from
        forward Layer-1 productions.

        Pattern (parent plan §Step 6 lines 562–568):
            forward:  LHS = op(arg1, arg2)
            reverse:  arg1, arg2 = opReverse(LHS)

        Returns a list of tuples
        ``(args_tuple, reverse_op_name, (lhs,))``.

        Self-inverse / exact-inverse ops (``not``, ``project``,
        ``negation``) get ``opReverse`` = same op name (their forward
        body is its own inverse).  Everything else gets the
        ``<op>Reverse`` suffix.

        PROJECT rules surface as ``projectReverse`` for symmetry with
        the parent plan's Layer 2.5 table.  Two shapes count as
        PROJECT:
          * ``method_name is None`` (transition / epsilon / X -> X
            pass-through);
          * ``method_name == 'merge'`` with a single RHS slot — the
            cfg form ``LHS = single_category`` (e.g. ``S = NP``,
            ``NP = N``) which the existing ``_parse_rule`` classifies
            as a unary merge but is semantically a typed projection.
        """
        reverses = []
        for rule in forward_rules:
            op = rule.method_name
            args = rule.rhs_symbols or ()
            lhs = rule.lhs
            is_project = (op is None) or (op == 'merge' and len(args) == 1)
            if is_project:
                reverses.append((args, 'projectReverse', (lhs,)))
                continue
            if rule.polarity_effect == 'invert':
                reverses.append((args, op, (lhs,)))
                continue
            reverses.append((args, op + 'Reverse', (lhs,)))
        return reverses

    _NOOP_GRAMMAR = {'Symbolic': {'compose': {'rule': 'S = not(S)'}}}

    # ---- Rule probability gating (Pattern A, body-only) ------------
    #
    # In useGrammar="all", each operator rule has a learned firing
    # probability that gates the corresponding bottom-up layer
    # (intersection -> Pi, union -> Sigma, not -> propositional NEG).
    # When useGrammar != "all" (or the SyntacticLayer is dormant), the
    # probability is the Python float 1.0 — call sites use ``p is 1.0``
    # as a structural fast path that compiles down to a direct layer
    # call with no spurious mul-by-1 graph nodes.
    #
    # ``_fired_bodies`` enforces single-application per derivation:
    # once a rule body has fired, ``rule_probability`` returns 0 for
    # subsequent calls on the same body until ``reset_derivation`` is
    # invoked. This prevents pathological multi-NOT or multi-OR stacks
    # without splitting SS/CS into typed space_roles.

    def rule_probability(self, body):
        """Probability that rule with given ``body`` fires at the
        current parse step. Returns a Python float in dormant mode so
        call sites can skip the gate via ``p is 1.0`` or ``p is 0.0``.

        ``body`` is the rule's RHS string as it appears in the XML
        (e.g. ``"intersection(C, C)"`` or ``"not(S)"``). Bodies are
        globally unique across the grammar so we don't need the LHS.

        Dormant defaults preserve existing pipeline behavior:
          - fold operators (intersection, union)  -> 1.0 (always fire)
          - negation-like ops (not, non)          -> 0.0 (don't fire)

        These defaults match what the bottom-up Pi/Sigma layers do
        today (always run) and what the previously-absent NEG layer
        did (nothing). In ``useGrammar="all"`` mode, learned predictors
        in ``_learned_rule_probs`` override the dormant defaults.
        """
        fired = getattr(self, "_fired_bodies", None)
        if fired is not None and body in fired:
            return 0.0
        learned = getattr(self, "_learned_rule_probs", None)
        if learned is not None and body in learned:
            return learned[body]
        if body.startswith("not(") or body.startswith("non("):
            return 0.0
        return 1.0

    def note_rule_fired(self, body):
        """Mark a rule body as having fired in the current derivation."""
        fired = getattr(self, "_fired_bodies", None)
        if fired is None:
            self._fired_bodies = set()
            fired = self._fired_bodies
        fired.add(body)

    def reset_derivation(self):
        """Clear the per-derivation single-application bookkeeping."""
        self._fired_bodies = set()

    def load_from_grammar_file(self, filename):
        """Configure rules from a ``.grammar`` XML file (``data/`` for a
        relative name).

        Reads and validates the file with :func:`load_grammar`, compiles
        it with :func:`compile_grammar` (the compiler ``configure()`` uses)
        and fills the tables as ``configure()`` does. Once that's done, each
        ``RuleDef``'s space_role is overwritten with the space_role declared on its
        rule's ``GrammarLayer`` subclass -- the .grammar file lists the
        rule body only (``<rule>O1 = lift(I1)</rule>``); category,
        arity, function name, and return-value count come from the body
        and space_role / invertibility come from the layer class.

        If the grammar file contains ``<start>...</start>``, it sets the
        accepted start patterns and primary start nonterminal for this
        grammar. An implicit identity rule for the current start symbol
        is added when one isn't already present; it's the no-op
        grammatical transition the static per-word loop's cursor
        bookkeeping relies on (see ``_find_identity_rule_id``).
        """
        cfg = compile_grammar(load_grammar(filename))
        # Space-scoped starts: <start> nested under <PartSpace> configures
        # the analyzer root; nested under <Symbolic> the symbolic parse.
        self._configure_starts(*self._pop_starts(cfg))
        cfg = _expand_compact_order_sets(cfg)
        cfg = self._ensure_identity_rule(cfg)
        self._configure_compiled(cfg)
        self._reassign_space_roles_from_layer_classes()

    def _configure_starts(self, ps_start_raw, ws_start_raw):
        """Set space-scoped starts from the raw ``<start>`` blocks.

        ``ws_start_raw`` configures the WholeSpace starts and the
        back-compat global alias (``start_symbol`` / ``start_patterns``);
        the symbolic start is what ``id_SS`` / ``is_start_pattern`` /
        reset and relative-rule detection key off. ``ps_start_raw``
        configures the analyzer root (``U``) -- a separate namespace.
        """
        if ws_start_raw is not None:
            self.ws_start_patterns = _start_patterns_from_raw(
                ws_start_raw, default=self.ws_start_symbol)
            self.ws_start_symbol = _primary_start_symbol(
                self.ws_start_patterns, default=self.ws_start_symbol)
            names = _starts_by_name(ws_start_raw)
            self.ws_relative_starts = frozenset(
                s for s, n in names.items() if n == 'relative_truth')
            self.ws_absolute_starts = frozenset(
                s for s, n in names.items() if n == 'absolute_truth')
        else:
            self.ws_start_patterns = ((self.ws_start_symbol,),)
        # The symbolic start IS the global start (back-compat alias).
        self.start_patterns = self.ws_start_patterns
        self.start_symbol = self.ws_start_symbol
        if ps_start_raw is not None:
            self.ps_start_patterns = _start_patterns_from_raw(
                ps_start_raw, default='U')
            self.ps_start_symbol = _primary_start_symbol(
                self.ps_start_patterns, default='U')

    def _ensure_identity_rule(self, cfg):
        """Return the compiled ``cfg`` with a start-symbol identity in its
        ``<Symbolic>`` compose list if none is present."""
        identity_body = f"{self.start_symbol} = {self.start_symbol}"

        def has_identity(section):
            if not isinstance(section, dict):
                return False
            raw = section.get('rule')
            if isinstance(raw, str):
                return raw.replace(' ', '') == identity_body.replace(' ', '')
            if isinstance(raw, list):
                return any(
                    (isinstance(r, str)
                     and r.replace(' ', '') == identity_body.replace(' ', ''))
                    for r in raw)
            for k, v in section.items():
                if k == 'rule':
                    continue
                if isinstance(v, dict) and has_identity(v):
                    return True
            return False

        def add_identity(section):
            raw = section.get('rule')
            if raw is None:
                section['rule'] = [identity_body]
            elif isinstance(raw, str):
                section['rule'] = [identity_body, raw]
            elif isinstance(raw, list):
                section['rule'] = [identity_body] + list(raw)
            return section

        # The identity rule is a symbolic no-op transition, so it belongs in
        # the Symbolic compose list.
        ws = cfg.get('Symbolic')
        ws = dict(ws) if isinstance(ws, dict) else {}
        cfg['Symbolic'] = ws
        compose = ws.get('compose')
        if compose is None:
            ws['compose'] = {'rule': [identity_body]}
        elif isinstance(compose, dict) and not has_identity(compose):
            ws['compose'] = add_identity(dict(compose))
        return cfg

    def _reassign_space_roles_from_layer_classes(self):
        """Replace each rule's ``space_role`` with the value declared on its
        ``GrammarLayer`` subclass.

        The .grammar file format leaves space_role off the rule body; per the
        2026-05-29 refactor the layer class is the source of truth for
        space_role (and other class-level metadata such as ``invertible``).
        Rules whose ``method_name`` isn't registered in
        ``GRAMMAR_LAYER_CLASSES`` keep the space_role the parser inferred from
        the section header (default 'SS').
        """
        registry = GRAMMAR_LAYER_CLASSES

        def fixup(rules):
            out = []
            for rule in rules:
                cls = registry.get(_dispatch_method_name_for_rule(rule))
                if cls is not None:
                    new_space_role = getattr(cls, 'space_role', rule.space_role) or rule.space_role
                    if new_space_role != rule.space_role:
                        rule = rule._replace(space_role=new_space_role)
                out.append(rule)
            return out

        self.rules_upward = fixup(self.rules_upward)
        self.rules_downward = fixup(self.rules_downward)
        self.rules = list(self.rules_upward) + list(self.rules_downward)
        self.rule_table = {idx: rule.canonical
                           for idx, rule in enumerate(self.rules)}
        self._bump_rule_table_version()

    def _ensure_configured(self):
        """Lazily configure the grammar from XML on first use.

        Resolves the start symbol, then dispatches by precedence:
          1. ``<grammar>name.grammar</grammar>`` -- string body whose
             text matches ``*.grammar``: loaded via
             :py:meth:`load_from_grammar_file`.
          2. ``<grammar><Symbolic>...</Symbolic></grammar>`` -- a grammar
             written in the model XML, as a grammar file is: read by
             :py:meth:`configure`, which compiles it as a file is compiled.
        Subsequent calls are no-ops via the ``_configured`` guard.
        """
        if self._configured:
            return
        # <start>...</start> in SymbolSpace.language: accepted completed
        # derivation shapes. The primary single-category start is kept
        # in ``start_symbol`` for legacy identity/reset code.
        start_raw = TheXMLConfig.get("SymbolSpace.language.start")
        self.start_patterns = _start_patterns_from_raw(
            start_raw, default="S")
        self.start_symbol = _primary_start_symbol(
            self.start_patterns, default="S")
        # The language start is the symbolic start (mirror into the ws_*
        # alias). A <start> in the grammar's <Symbolic> or <PartSpace>, in
        # a grammar file or in the model XML, overrides it with the
        # grammar's space-scoped starts.
        self.ws_start_patterns = self.start_patterns
        self.ws_start_symbol = self.start_symbol
        names = _starts_by_name(start_raw)
        self.ws_relative_starts = frozenset(
            s for s, n in names.items() if n == 'relative_truth')
        self.ws_absolute_starts = frozenset(
            s for s, n in names.items() if n == 'absolute_truth')

        candidate = None
        try:
            candidate = TheXMLConfig.get("SymbolSpace.language.grammar")
        except (KeyError, AttributeError):
            candidate = None

        # New path: ``<grammar>NAME.grammar</grammar>`` -- string body
        # whose text resolves to a ``.grammar`` file in ``data/``.
        if isinstance(candidate, str):
            name = candidate.strip()
            if name.endswith(".grammar"):
                self.load_from_grammar_file(name)
                try:
                    interp = TheXMLConfig.get(
                        "SymbolSpace.language.interpretation")
                    self.interpretation = float(interp)
                except (KeyError, AttributeError, TypeError, ValueError):
                    pass
                return

        self.configure(candidate if isinstance(candidate, dict) else self._NOOP_GRAMMAR)
        try:
            interp = TheXMLConfig.get("SymbolSpace.language.interpretation")
            self.interpretation = float(interp)
        except (KeyError, AttributeError, TypeError, ValueError):
            pass

    # -- Rule queries --------------------------------------------------

    def symbolic(self):
        """Return rule_ids whose space_role is 'SS' (symbolic-space_role rules)."""
        self._ensure_configured()
        return [i for i, r in enumerate(self.rules) if r.space_role == 'SS']

    def symbolic_transition(self):
        """Return rule_id of the unary space_role-SS transition rule, or None.

        Used by the symbolic head to find the unary-transition rule
        when the grammar exposes one (typically the no-op identity).
        """
        self._ensure_configured()
        for i, r in enumerate(self.rules):
            if r.space_role == 'SS' and r.method_name is None and r.arity == 1:
                return i
        return None

    @property
    def s_methods(self):
        """Set of method names available on the SS (symbolic) space_role.

        Excludes rules without a method_name (e.g. pure transitions).
        """
        return {r.method_name for r in self.rules if r.space_role == 'SS' and r.method_name}

    @property
    def categories(self):
        """Ordered tuple of unique derivation labels across all rules.

        Derived from both ``lhs`` (including comma-split multi-output
        heads) and ``rhs_symbols``. Used to size the category codebook
        on ``SymbolSpace``, so every label has its own learned embedding.
        """
        self._ensure_configured()
        names = set()
        for rule in self.rules:
            for cat in str(rule.lhs).split(','):
                cat = cat.strip()
                if cat:
                    names.add(cat)
            for sym in (rule.rhs_symbols or ()):
                if sym:
                    names.add(sym)
        return tuple(sorted(names))

    # -- Relative-truth rule marker (Task 6a) --------------------------
    #
    # doc/plans/2026-05-29-stm-serial-parallel-modes.md §7. A RELATIVE
    # truth is a binary predicate over two ideas (the ``part`` /
    # ``isEqual`` family — the ``relative_truth`` starts of the
    # role-collapsed grammars; ``REL_T`` in the archived transitional
    # ``test/fixtures/transitional_pos.grammar``); its
    # serial sentence-boundary reduce must STOP at the depth-3 end-state
    # ``[predicate, idea1, idea2]`` rather than collapsing to a single
    # idea (which is the correct end-state for an ABSOLUTE truth). The
    # marker below lets the reduce site ask "is this rule_id relative?".

    _RELATIVE_RELATION_KINDS = frozenset({'equal', 'part', 'whole', 'implies'})

    def _relative_start_categories(self):
        """Named relative-truth starts retained from the grammar declaration."""
        return set(self.ws_relative_starts or ())

    def _relative_rule_id_set(self):
        """Cached set of rule_ids that produce a RELATIVE truth.

        A rule is relative iff EITHER
          * its ``lhs`` is a relative start category (primary,
            grammar-driven -- see ``_relative_start_categories``), OR
          * its declared relation kind is relative.
        Computed once per rule-table version; invalidated by
        ``_bump_rule_table_version``.
        """
        self._ensure_configured()
        cache = self._relative_rule_ids_cache
        if cache is not None:
            return cache
        rel_starts = self._relative_start_categories()
        ids = set()
        for i, r in enumerate(self.rules):
            lhs = getattr(r, 'lhs', None)
            relation = getattr(r, 'relation_kind', None)
            signature = getattr(r, 'sentence', None)
            if (lhs in rel_starts or (signature and signature[-1] in rel_starts)
                    or relation in self._RELATIVE_RELATION_KINDS):
                ids.add(i)
        self._relative_rule_ids_cache = ids
        return ids

    def is_relative_rule(self, rule_id):
        """Return True iff ``rule_id`` produces a RELATIVE truth.

        See :meth:`_relative_rule_id_set`. Out-of-range ids and ids that
        cannot be coerced to int return False (conservative: an unknown
        rule is not relative).
        """
        try:
            rid = int(rule_id)
        except (TypeError, ValueError):
            return False
        return rid in self._relative_rule_id_set()

    # All compositional rules live on the unified SyntacticLayer class
    # as *Forward / *Reverse method pairs.  See _RULE_METHODS dispatch.

    # ---- Soft-superposition chart: packed-rule-table machinery -----
    #
    # `softChartCompose=true` on SymbolSpace activates a CKY-style inside
    # pass in `SyntacticLayer._compose_chart_cky`. That path needs the
    # rule catalog as flat tensors rather than a Python list of RuleDef
    # so per-(span, rule) candidates can be enumerated as one bmm-shape
    # op. `build_rule_table_packed` rebuilds those tensors from
    # `self.rules`, applying the marker-compilation step described in
    # the floating-blossom spec: sugar rules (e.g. `absorb`) are NOT
    # given their own row -- they are folded into per-operand
    # `marker_mask` flags on the productive rules they license.
    #
    # `_rule_table_version` is bumped whenever the catalog changes
    # (configure / future add/remove). Consumers (e.g.
    # SyntacticLayer.rule_embed / rule_bias / marker_bias parameters)
    # cache by version and rebuild on mismatch.

    SUGAR_METHODS = frozenset({'absorb'})

    @property
    def rule_table_version(self):
        """Counter bumped on every catalog change. Chart layers read this
        to decide whether to rebuild rule_embed / rule_bias rows."""
        return getattr(self, '_rule_table_version_counter', 0)

    def _bump_rule_table_version(self):
        self._rule_table_version_counter = self.rule_table_version + 1
        # Drop the packed cache so the next read rebuilds.
        self._rule_table_packed_cache = None
        # Task 6a: the relative-rule set is derived from ``self.rules``
        # + ``start_patterns``; both can change on a rule-table bump
        # (configure / space_role-reassign / legacy load), so invalidate.
        self._relative_rule_ids_cache = None

TheGrammar = Grammar()

# =====================================================================
# Grammar rule operator classes -- moved from Layers.py per
# doc/plans/2026-05-29-grammar-file-refactor.md §5. All derive from
# the GrammarLayer base class which stays in Layers.py (alongside
# PiLayer / SigmaLayer and the unmoved subsymbolic-computation
# grammar layers).
# =====================================================================

class NotLayer(UnaryOperation):
    footprint_reads = footprint_writes = ('meaning', 'poles')
    field_only = True
    """Exchange evidence poles, including every pair on the meaning face."""
    inverse_kind = 'unary'
    scope_transparent = True
    polarity_effect = 'invert'
    field_eligible = True
    rule_name  = "not"
    meaning_rule = 'not'
    predicate_identity = 'not'
    operation_identity = 'negation'
    inverse_identity = 'negation'
    invertible = True
    space_role       = 'CS'

    def __init__(self, *, representation='code'):
        """Concept slots carry full codes; evidence poles are explicit."""
        super().__init__(0, 0)
        if representation not in ('code', 'poles'):
            raise ValueError('not requires code or poles representation')
        self.representation = representation

    def forward(self, x):
        """Exchange explicit evidence; serial code slots retain their identity."""
        if self.representation == 'code':
            return self.compose_blocks(lambda form: form, x)
        self._check_bivector_shape(x)
        bivector = x[..., :2].flip(dims=(-1,))
        rest     = x[..., 2:]
        if rest.shape[-1] == 0:
            return bivector
        return torch.cat([bivector, rest], dim=-1)

    def reverse(self, y):
        """Both representations are their own inverse."""
        return self.forward(y)

class MeasureLayer(UnaryOperation):
    """Collapse each evidence pair of the scoped operand in its chart."""
    footprint_reads = footprint_writes = ('meaning', 'poles')
    scope_transparent = True
    field_eligible = True
    rule_name = meaning_rule = predicate_identity = 'measure'
    invertible = False
    lossy = True
    reverse_dispatchable = False
    space_role = 'CS'

    def __init__(self, *, representation='code'):
        super().__init__(0, 0)
        if representation not in ('code', 'poles'):
            raise ValueError('measure requires code or poles representation')
        self.representation = representation

    def forward(self, value):
        if self.representation == 'code':
            return self.compose_blocks(lambda form: form, value)
        from FieldLogic import reduce
        self._check_bivector_shape(value)
        return torch.cat((reduce(value[..., :2], operation='measure'), value[..., 2:]), -1)

    def reverse(self, value):
        self.raise_no_inverse('measure discards common evidence')

    generate = reverse


class NonLayer(UnaryOperation):
    """Withhold both evidence poles, retaining the operand as a marked witness."""
    footprint_reads = footprint_writes = ('meaning', 'poles')
    scope_transparent = True
    polarity_effect = 'exclude'
    retains_operand = True
    field_eligible = True
    rule_name  = "non"
    meaning_rule = 'non'
    predicate_identity = 'non'
    invertible = False
    lossy = True
    reverse_dispatchable = False
    space_role       = 'CS'

    def __init__(self, *, representation='code'):
        """Initialize the parameter-free operator."""
        super().__init__(0, 0)
        if representation not in ('code', 'poles'):
            raise ValueError('non requires code or poles representation')
        self.representation = representation

    def forward(self, x):
        """Remove the expressed concept without asserting its opposite."""
        if self.representation == 'code':
            # The excluded dimension remains in the journal's explicit
            # operand witness, even though it is absent from asserted content.
            return self.compose_blocks(lambda form: form, x)
        self._check_bivector_shape(x)
        return torch.cat((torch.zeros_like(x[..., :2]), x[..., 2:]), -1)

    def reverse(self, y):
        self.raise_no_inverse('non discards the expressed evidence')

    def generate(self, parent):
        return self.reverse(parent)

class IntersectionLayer(BinaryOperation):
    field_only = True
    """Lossy ``intersection(C, C)`` over bivectors via ``Ops.intersection``."""
    inverse_kind = 'search'
    field_eligible = True
    rule_name        = "intersection"
    meaning_rule = 'intersection'
    predicate_identity = 'intersection'
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = True

    def __init__(self, monotonic=False, nInput=0, nOutput=0,
                 butterfly=False, N=None):
        """Initialize IntersectionLayer; allocate state for the class contract.

        See class docstring for invariants.

        ``butterfly`` / ``N`` (Stage 6): when ``butterfly=True``, the
        layer becomes a cross-STM cascade aggregator. ``N`` is the
        per-position slot count (power of two); ``nInput == nOutput``
        defines D, the per-slot feature width.
        """
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)
        self.monotonic = bool(monotonic)

    # -- Butterfly per-pair op (Stage 6) ------------------------------
    def _butterfly_pair_op(self, x_pair, W_node):
        """Intersection per-pair op for the butterfly cascade.

        Split ``x_pair: [B, M, 2D]`` into the two halves ``a, b``
        (each ``[B, M, D]``), apply the intersection kernel element-
        wise (RadMin radial / lattice min monotonic), broadcast the
        result into the ``2D`` packed form, and weight by
        ``W_node: [M, 2D, 2D]``.

        At identity init (``W_node = I``) the output is
        ``cat([min(a,b), min(a,b)])`` -- idempotent on constant input.
        """
        D = self._butterfly_D
        a = x_pair[..., :D]
        b = x_pair[..., D:]
        if self.monotonic:
            m = torch.minimum(a, b)
        else:
            m = Ops.intersection(a, b)
        packed = torch.cat([m, m], dim=-1)
        return torch.einsum('bmi,mij->bmj', packed, W_node)

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        """Reverse of ``_butterfly_pair_op``; approximate (lossy).

        The forward broadcasts the per-pair fold into both halves
        and applies the per-node weight. The reverse un-weights with
        ``W_inv_node`` then averages the two halves and re-broadcasts
        -- the natural ``(parent, parent)`` pseudo-inverse adapted to
        the cascade's packed-pair form.
        """
        unweighted = torch.einsum('bmi,mij->bmj', y_pair, W_inv_node)
        D = self._butterfly_D
        a_rec = unweighted[..., :D]
        b_rec = unweighted[..., D:]
        avg = 0.5 * (a_rec + b_rec)
        return torch.cat([avg, avg], dim=-1)

    def forward(self, left, right=None):
        """Forward pass.

        Non-butterfly mode (default): binary ``forward(left, right)``
        applies the intersection kernel directly on the operand pair.

        Butterfly mode (``self.butterfly``): unary ``forward(x)``
        runs the cascade over the per-position axis of ``x: [B, N, D]``;
        ``right`` is ignored.

        See class docstring for the operation this layer applies.
        """
        if self.butterfly:
            return self._butterfly_forward(left)
        return self.compose_blocks(Ops.intersection, left, right, monotonic=self.monotonic)

    def reverse(self, parent, basis=None,
                left_rows=None, right_rows=None,
                left_priming=None, right_priming=None, snap=False):
        """Reverse pass; inverse of ``forward``.

        Non-butterfly mode:
          * ``basis is None`` (default) -- lossy ``(parent, parent)``
            pseudo-inverse (kept for callers that don't have a
            codebook handy).
          * ``basis`` supplied (a Codebook / Basis with ``getW()``) --
            mereology-guided recommender via
            :py:meth:`Ops.intersectionReverse`: walks ``W = basis.getW()``
            for an operand pair ``(x1, x2)`` such that
            ``intersection(x1, x2) ≈ parent``. ``snap=True`` selects the
            op-respecting MEET snap over ``left_rows`` (Alec 2026-07-14).

        Butterfly mode: cross-STM cascade reverse via the per-pair
        pseudo-inverse (broadcast averaged form); ``basis`` is ignored.

        Callers (signal-router dispatch, chart reverse) are expected
        to pass the relevant Basis (typically ``WholeSpace.
        subspace.what``) at the call site -- no back-ref is stored on
        the layer. See class docstring for the inversion contract.

        ``left_rows`` / ``right_rows`` (optional ``LongTensor``):
            typed/heat candidate restriction for x1 / x2 selection;
            forwarded to :py:meth:`Ops.intersectionReverse`.
            Default ``None`` = current behavior (all rows eligible).

        ``left_priming`` / ``right_priming`` (optional ``FloatTensor``):
            soft boost-above-unity priming for the inverse recommender;
            forwarded to :py:meth:`Ops.intersectionReverse`.
            Default ``None`` = identity (byte-identical to prior behavior).
        """
        if self.butterfly:
            return self._butterfly_reverse(parent)
        if basis is not None:
            # Mereology recommender; falls back internally to
            # (parent, parent) when W is empty.
            W = _active_basis_prototypes(basis)
            if W is not None and torch.is_tensor(W) and W.dim() == 2:
                active_count = int(W.shape[0])
                left_rows = _filter_active_candidate_rows(
                    left_rows, active_count)
                right_rows = _filter_active_candidate_rows(
                    right_rows, active_count)
                # The pair-snap requires at least one real candidate.  When an
                # explicit set contained only reserved rows, fall through to
                # the sentinel-bearing recommender instead.
                snap = bool(snap and left_rows is not None
                            and left_rows.numel() > 0)
                return Ops.intersectionReverse(
                    parent, parent, W, monotonic=self.monotonic,
                    left_rows=left_rows, right_rows=right_rows,
                    left_priming=left_priming, right_priming=right_priming,
                    snap=snap)
        # 2026-07-04 serial plan Task 1: the (parent, parent) pseudo-inverse
        # is revoked -- the min-fold is many-to-one with no residual.
        self.raise_no_inverse("AND-fold is many-to-one; supply a basis for "
                              "the recommender")

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        if self.butterfly:
            # In butterfly mode the binary op is the cross-STM cascade
            # on a single packed tensor; compose still expects the
            # binary signature for chart parsing, so we concatenate
            # ``left`` and ``right`` along the position axis and run
            # the cascade. Caller responsibility: shapes must match
            # the configured N (typically left and right are halves).
            x = torch.cat([left, right], dim=-2)
            return self._butterfly_forward(x)
        return self.compose_blocks(Ops.intersection, left, right, monotonic=self.monotonic)

    def generate(self, parent, basis=None,
                 left_rows=None, right_rows=None,
                 left_priming=None, right_priming=None):
        """Drive the reverse / generation pass.

        ``basis`` (optional Codebook/Basis) forwarded to ``reverse``;
        see its docstring for the recommender vs lossy-fallback
        semantics.

        ``left_rows`` / ``right_rows`` / ``left_priming`` /
        ``right_priming``: forwarded verbatim to ``reverse``; see that
        method's docstring for semantics. Default ``None`` = no
        restriction / identity priming (byte-identical to prior behavior).
        """
        return self.reverse(parent, basis=basis,
                            left_rows=left_rows, right_rows=right_rows,
                            left_priming=left_priming, right_priming=right_priming)

class UnionLayer(BinaryOperation):
    field_only = True
    field_eligible = True
    """Lossy lattice UNION ``union(C, C)`` (RadMax radial / lattice max) via
    ``Ops.union`` — the saturating OR-fold, DUAL to ``intersection`` (RadMin /
    lattice min). RENAMED from ``join`` (2026-07-05, Alec): the additive
    ``left + right`` op that briefly held the ``union`` name moved to
    ``<PartSpace>`` as ``chunk``, so ``union`` / ``intersection`` are the
    lattice pair again (cf. ``Mereology.join_from_bottom``)."""
    inverse_kind = 'search'
    rule_name        = "union"
    meaning_rule = 'union'
    predicate_identity = 'union'
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = True

    def __init__(self, monotonic=False, nInput=0, nOutput=0,
                 butterfly=False, N=None):
        """Initialize the union kernel and optional butterfly cascade."""
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)
        self.monotonic = bool(monotonic)

    # -- Butterfly per-pair op (Stage 6) ------------------------------
    def _butterfly_pair_op(self, x_pair, W_node):
        """Union per-pair op for the butterfly cascade.

        Split ``x_pair: [B, M, 2D]`` into the two halves ``a, b``,
        apply the union kernel element-wise (RadMax radial / lattice
        max monotonic), broadcast into ``2D``, weight by ``W_node``.
        """
        D = self._butterfly_D
        a = x_pair[..., :D]
        b = x_pair[..., D:]
        if self.monotonic:
            m = torch.maximum(a, b)
        else:
            m = Ops._radmax(a, b)
        packed = torch.cat([m, m], dim=-1)
        return torch.einsum('bmi,mij->bmj', packed, W_node)

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        """Reverse of ``_butterfly_pair_op``; lossy ``(parent, parent)``
        analogue adapted to the packed-pair form."""
        unweighted = torch.einsum('bmi,mij->bmj', y_pair, W_inv_node)
        D = self._butterfly_D
        a_rec = unweighted[..., :D]
        b_rec = unweighted[..., D:]
        avg = 0.5 * (a_rec + b_rec)
        return torch.cat([avg, avg], dim=-1)

    def forward(self, left, right=None):
        """Forward pass.

        Non-butterfly: binary ``forward(left, right)`` -> ``Ops.union``.
        Butterfly: unary ``forward(x)`` -> cross-STM cascade; ``right``
        ignored.

        See class docstring for the operation this layer applies.
        """
        if self.butterfly:
            return self._butterfly_forward(left)
        return self.compose_blocks(Ops.union, left, right, monotonic=self.monotonic)

    def reverse(self, parent, basis=None,
                left_rows=None, right_rows=None,
                left_priming=None, right_priming=None, snap=False):
        """Reverse pass; inverse of ``forward``.

        Non-butterfly mode:
          * ``basis is None`` (default) -- lossy ``(parent, parent)``
            pseudo-inverse.
          * ``basis`` supplied (a Codebook / Basis with ``getW()``) --
            mereology-guided recommender via
            :py:meth:`Ops.unionReverse`: walks ``W = basis.getW()``
            for an operand pair ``(x1, x2)`` such that
            ``union(x1, x2) ≈ parent``. ``snap=True`` selects the
            op-respecting JOIN snap over ``left_rows`` (Alec 2026-07-14).

        Butterfly mode: cross-STM cascade reverse; ``basis`` is ignored.

        Callers pass the relevant Basis (typically ``WholeSpace.
        subspace.what``) at the call site -- no back-ref is stored on
        the layer. See class docstring for the inversion contract.

        ``left_rows`` / ``right_rows`` (optional ``LongTensor``):
            typed/heat candidate restriction for x1 / x2 selection;
            forwarded to :py:meth:`Ops.unionReverse`.
            Default ``None`` = current behavior (all rows eligible).

        ``left_priming`` / ``right_priming`` (optional ``FloatTensor``):
            soft boost-above-unity priming for the inverse recommender;
            forwarded to :py:meth:`Ops.unionReverse`.
            Default ``None`` = identity (byte-identical to prior behavior).
        """
        if self.butterfly:
            return self._butterfly_reverse(parent)
        if basis is not None:
            W = _active_basis_prototypes(basis)
            if W is not None and torch.is_tensor(W) and W.dim() == 2:
                active_count = int(W.shape[0])
                left_rows = _filter_active_candidate_rows(
                    left_rows, active_count)
                right_rows = _filter_active_candidate_rows(
                    right_rows, active_count)
                snap = bool(snap and left_rows is not None
                            and left_rows.numel() > 0)
                return Ops.unionReverse(
                    parent, parent, W, monotonic=self.monotonic,
                    left_rows=left_rows, right_rows=right_rows,
                    left_priming=left_priming, right_priming=right_priming,
                    snap=snap)
        # 2026-07-04 serial plan Task 1: the (parent, parent) pseudo-inverse
        # is revoked -- the max-fold is many-to-one with no residual.
        self.raise_no_inverse("OR-fold is many-to-one; supply a basis for "
                              "the recommender")

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        if self.butterfly:
            x = torch.cat([left, right], dim=-2)
            return self._butterfly_forward(x)
        return self.compose_blocks(Ops.union, left, right, monotonic=self.monotonic)

    def generate(self, parent, basis=None,
                 left_rows=None, right_rows=None,
                 left_priming=None, right_priming=None):
        """Drive the reverse / generation pass.

        ``basis`` (optional Codebook/Basis) forwarded to ``reverse``.

        ``left_rows`` / ``right_rows`` / ``left_priming`` /
        ``right_priming``: forwarded verbatim to ``reverse``; see that
        method's docstring for semantics. Default ``None`` = no
        restriction / identity priming (byte-identical to prior behavior).
        """
        return self.reverse(parent, basis=basis,
                            left_rows=left_rows, right_rows=right_rows,
                            left_priming=left_priming, right_priming=right_priming)


# Read-time support / peel-stop threshold (snap contract sec 2.1, 2026-07-06):
# a residual match with |cos| <= PEEL_SUPPORT_EPS is a don't-care (outside the
# dead-zone around 0), so the signed matching pursuit stops. A small fixed
# constant; per-space / learned tuning is a later, minor knob.
PEEL_SUPPORT_EPS = 1e-2


class SynthesizeLayer(BinaryOperation):
    """Additive synthesis in the operand domain's coordinates.

    Native identity values add in the cube chart and return through its
    inverse. Structural numeric tensors retain their additive coordinates.

    RENAMED from ``union`` (2026-07-05, Alec): there is no such GRAMMATICAL
    operation, so ``chunk`` is a STRUCTURAL op that lives in ``<PartSpace>``
    (it may someday replace the radix trie's token chunking). The saturating
    lattice max took the ``union`` name (dual to ``intersection``); the
    element-wise arithmetic sum is now the CS-concept op ``sum``.

    RESIDUAL-BEARING: no tanh / clamp / normalize, so the additive residual
    ``ChunkLayer.difference(chunk(a, b), a) == b`` to float rounding
    (bit-exact on integer-valued content).

    ``invertible=True`` means forward∘reverse == id EXACTLY: the bare
    ``reverse(parent)`` is the ∅-decomposition ``(parent, 0)``
    (``w = w ⊔ ∅`` — honest, recomposes exactly, and 0 is the NULL-word's
    compose identity), NOT a partition-blind halving. Constituent recovery
    takes ``reverse(parent, basis=W)`` (the PEEL step: best store row,
    exact remainder) or :meth:`peel` (greedy matching pursuit)."""
    inverse_kind = 'residual'
    residual_scale = 1
    rule_name        = "synthesize"
    predicate_identity = 'synthesize'
    invertible       = True
    lossy            = False
    space_role       = 'CS'
    reads_activation = False
    identity_cube = False

    def __init__(self, nInput=0, nOutput=0, butterfly=False, N=None):
        """Plain additive binary op; optional butterfly cascade parity."""
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)
        if self.meaning_layout is not None:
            self.configure_identity_domain()

    def configure_identity_domain(self):
        """The language owner supplies cube coordinates to synthesis."""
        self.identity_cube = True
        self.inverse_kind = 'chart_sum'

    # -- Butterfly per-pair op (structural parity with the siblings) ---
    def _butterfly_pair_op(self, x_pair, W_node):
        """Additive per-pair op: broadcast ``a + b`` into the packed form."""
        D = self._butterfly_D
        m = x_pair[..., :D] + x_pair[..., D:]
        return torch.einsum('bmi,mij->bmj', torch.cat([m, m], dim=-1),
                            W_node)

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        """∅-decomposition in packed form: (recovered sum, zeros)."""
        unweighted = torch.einsum('bmi,mij->bmj', y_pair, W_inv_node)
        D = self._butterfly_D
        m = 0.5 * (unweighted[..., :D] + unweighted[..., D:])
        return torch.cat([m, torch.zeros_like(m)], dim=-1)

    def forward(self, left, right=None):
        """Binary ``left + right``; butterfly mode runs the cascade."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1] and right is not None:
            return self.compose_blocks(None, left, right)
        if self.butterfly:
            return self._butterfly_forward(left)
        if self.identity_cube:
            return cube_unchart(cube_chart(left) + cube_chart(right))
        return left + right

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        if self.butterfly:
            return self._butterfly_forward(
                torch.cat([left, right], dim=-2))
        return self.forward(left, right)

    @staticmethod
    def difference(whole, part):
        """The exact residual: ``whole - part`` (recovers the other
        operand of ``union`` to float rounding)."""
        return whole - part

    def analyze(self, parent, **kwargs):
        """Recover parts using this synthesis operator's tied inverse."""
        return self.reverse(parent, **kwargs)

    def reverse(self, parent, basis=None,
                left_rows=None, right_rows=None,
                left_priming=None, right_priming=None):
        """∅-decomposition ``(parent, 0)`` by default; with ``basis`` the
        PEEL step: pick the best-matching store row ``x1`` (max cosine),
        return ``(x1, parent - x1)`` — exact recomposition by
        construction. ``left_rows`` restricts the candidate rows;
        the priming kwargs are accepted for sibling-signature parity."""
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            self.raise_no_inverse('a meaning fold needs its context or the candidate search')
        if self.butterfly:
            return self._butterfly_reverse(parent)
        if basis is not None:
            W = _active_basis_prototypes(basis)
            if W is not None and torch.is_tensor(W) and W.numel() > 0:
                left_rows = _filter_active_candidate_rows(
                    left_rows, int(W.shape[0]))
                rows = W if left_rows is None else W[left_rows]
                if rows.numel() == 0:
                    return parent, torch.full_like(parent, .5 if self.identity_cube else 0.)
                flat = parent.detach().reshape(-1).to(W.dtype)
                if flat.shape[0] == rows.shape[-1]:
                    sims = torch.nn.functional.normalize(rows, dim=-1) @ \
                        torch.nn.functional.normalize(flat, dim=0)
                    best = rows[int(sims.argmax())].reshape(parent.shape)
                    remainder = (cube_unchart(cube_chart(parent) - cube_chart(best))
                                 if self.identity_cube else parent - best)
                    return best, remainder
        return parent, torch.full_like(parent, .5 if self.identity_cube else 0.)

    @classmethod
    def peel(cls, whole, basis, max_parts=8, eps=PEEL_SUPPORT_EPS,
             prototypes=None, tol=1e-4):
        """SIGNED matching pursuit (snap contract sec 2.2, 2026-07-06):
        repeatedly select the store row of largest ABSOLUTE cosine alignment
        with the residual, subtract its signed projection, and emit
        ``(row, coeff)``. Stops when the support falls below ``eps``
        (``|cos| <= eps`` -- a don't-care), the residual is ~0, or
        ``max_parts``.

        Returns ``(parts, residual)`` where ``parts`` is a list of
        ``(row_index, coeff)`` pairs. ``coeff`` is the SIGNED projection
        magnitude ``<residual, w> / <w, w>`` -- an EXCLUSION reads as a
        NEGATIVE coeff, and a plain sum of near-orthogonal rows reads back at
        coeff ~ 1.0. (Un-discards the sign the old peel clamped away: the
        ``<= 0`` break and the fixed unit subtraction are gone; selection is
        the ``_snap_content`` abs-argmax + signed idiom, generalized from
        +/-1 to the real magnitude.) Exact for near-orthogonal signed parts;
        the [0,1] cone is where it degrades -- the contrast case.

        ``prototypes`` (T5 hook, optional): a matrix (same row count + width as
        the basis) of UNFOLDED order-k prototypes; when given, the whole peel
        (ranking AND the OMP refit) runs in this space instead of the raw basis
        rows, so a discontiguous order-k region is matched by its reconstituted
        form rather than its folded order-0 shadow. ``support`` still indexes
        the codebook rows. ``None`` peels against the basis rows directly.
        """
        W = _active_basis_prototypes(basis)
        # Unfolded prototypes are index-aligned with the physical codebook.
        # Slice the same active prefix so support ids remain global prefix ids.
        ref = W if prototypes is None else prototypes[:W.shape[0]]
        target = whole.detach().reshape(-1).to(W.dtype)
        residual = target.clone()
        floor = tol * (1.0 + float(target.norm()))
        Wn = torch.nn.functional.normalize(ref, dim=-1)
        support = []            # distinct selected rows, in selection order
        coeffs = target.new_zeros(0)
        for _ in range(int(max_parts)):
            if float(residual.norm()) < floor:
                break
            sims = Wn @ torch.nn.functional.normalize(residual, dim=0)
            if support:         # ORTHOGONAL MP: never re-pick a selected row
                sims = sims.clone()
                sims[torch.tensor(support, device=sims.device)] = 0.0
            best = int(sims.abs().argmax())
            if float(sims[best].abs()) <= eps:
                break
            support.append(best)
            # Refit ALL selected coeffs by least squares (the OMP step): solve
            # ``ref[support]^T @ c ~= whole`` so the residual is orthogonal to
            # the chosen rows -- exact for a linearly-independent signed
            # support, unlike single-row subtraction which over/undershoots on
            # non-orthogonal rows. Ranking AND refit use ``ref`` (= the basis
            # rows, or the T5 unfolded order-k prototypes) so the whole peel
            # lives in one space; ``support`` still indexes the codebook rows.
            Rs = ref[support]                                   # [k, D]
            if getattr(cls, 'naive', False):
                coeffs = torch.linalg.lstsq(Rs.t(), target).solution
            else:
                from SigmaPi4 import cgls_solve_free
                RsT = Rs.t()
                coeffs = cgls_solve_free(
                    lambda c: c @ Rs,
                    lambda r: r @ RsT,
                    target,
                    steps=max(16, 2 * len(support)),
                )
            residual = target - Rs.t() @ coeffs
        parts = [(r, float(c)) for r, c in zip(support, coeffs.tolist())]
        return parts, residual.reshape(whole.shape)

    def generate(self, parent, basis=None,
                 left_rows=None, right_rows=None,
                 left_priming=None, right_priming=None):
        """Generation dual: forwarded to ``reverse`` (same contract)."""
        return self.reverse(parent, basis=basis,
                            left_rows=left_rows, right_rows=right_rows,
                            left_priming=left_priming,
                            right_priming=right_priming)


class SumLayer(BinaryOperation):
    """Arithmetic mean of two concepts; a known operand gives an exact inverse.

    Free decoding searches the candidate bank for both children. The direct
    balanced split recomposes the parent without claiming operand recovery.
    Structural chunk remains an additive fold.
    """
    inverse_kind = 'residual'
    residual_scale = 2
    rule_name        = "sum"
    meaning_rule = 'sum'
    predicate_identity = 'sum'
    invertible       = True
    lossy            = False
    space_role       = 'CS'
    reads_activation = False

    def __init__(self, nInput=0, nOutput=0, butterfly=False, N=None):
        """Plain additive binary op."""
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)

    def forward(self, left, right=None):
        """Binary arithmetic mean."""
        return (left + right) * .5

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        return self.forward(left, right)

    def reverse(self, parent, basis=None,
                left_rows=None, right_rows=None,
                left_priming=None, right_priming=None):
        """Balanced decomposition; kwargs follow the sibling signature."""
        return parent, parent

    def generate(self, parent, basis=None,
                 left_rows=None, right_rows=None,
                 left_priming=None, right_priming=None):
        """Generation dual: forwarded to ``reverse`` (same contract)."""
        return self.reverse(parent)


class ProductLayer(BinaryOperation):
    """``product(C, C) = left * right`` — the element-wise arithmetic PRODUCT
    over two concepts (CS-space_role), the multiplicative dual of ``sum``
    (added 2026-07-05, Alec; semantic validity over concepts is exploratory).

    Lossy: the Hadamard product is many-to-one (a zero coordinate in either
    operand annihilates its partner), so ``reverse`` is fail-loud unless a
    caller supplies a basis recommender."""
    inverse_kind = 'product'
    rule_name        = "product"
    predicate_identity = 'product'
    invertible       = False
    lossy            = True
    space_role       = 'CS'
    reads_activation = False

    def __init__(self, nInput=0, nOutput=0, butterfly=False, N=None):
        """Plain multiplicative binary op."""
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)

    def forward(self, left, right=None):
        """Binary ``left * right`` (Hadamard)."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return left * right

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        return self.forward(left, right)

    def reverse(self, parent, basis=None,
                left_rows=None, right_rows=None,
                left_priming=None, right_priming=None):
        """The Hadamard product is many-to-one (zeros annihilate); no faithful
        inverse. Fail-loud (2026-07-04 serial plan Task 1 contract)."""
        self.raise_no_inverse("element-wise product is not invertible "
                              "(a zero coordinate annihilates its partner)")

    def generate(self, parent, basis=None,
                 left_rows=None, right_rows=None,
                 left_priming=None, right_priming=None):
        """Generation dual: forwarded to ``reverse`` (same contract)."""
        return self.reverse(parent)


# ===========================================================================
# Grammar-op GrammarLayer subclasses (Surface 3 facade, 2026-05-01).
#
# Each class below names one grammar operation (`rule_name`) and exposes
# the canonical GrammarLayer interface (forward / reverse / compose /
# decompose, plus `gated_run` from the base class). The math kernel
# delegates to the corresponding `SyntacticLayer.*Forward` /
# `*Reverse` method so semantics are byte-identical to the existing
# `_RULE_METHODS` dispatch path. The benefit is uniform surface:
# `isinstance(x, GrammarLayer)` and `x.rule_name` work for every op,
# the chart's per-rule per-cell dispatch can route through these
# subclasses without a separate `_RULE_METHODS` table, and
# `_chart_authority`'s gating applies uniformly via `gated_run`.
#
# The subclasses are stateless wrappers that look up the method by
# name on a SyntacticLayer instance passed in at call time -- they
# don't own a SyntacticLayer reference (which would be a circular
# ownership: SyntacticLayer constructs them via the chart's eager
# build, and they'd point back at SyntacticLayer). Pattern:
#
#     out = ChangeLayer().forward(left, right, layer=syntactic_layer,
#                               subspace=subspace)
#
# Existing `_RULE_METHODS` dispatch in SyntacticLayer.project still
# works -- this is an addition, not a replacement. A follow-up can
# migrate the chart to dispatch through these classes.

# =====================================================================
# Grammar-op GrammarLayer subclasses (Step 8 of the 2026-05-01 syntactic-
# layer refactor). Each class is a self-contained GrammarLayer with
# direct Ops-based math. Replaces the prior `_GrammarOpFacade` /
# SyntacticLayer-dispatch pattern.
#
# `_GrammarOpFacade._registry` is retired: the chart now consults
# `wordSpace.host_layer(space_role, rule_name)` first (Step 7) and falls
# back to a hardcoded class lookup `GRAMMAR_LAYER_CLASSES` declared
# at module scope below.
# =====================================================================

# --- Event modality helpers (modality re-architecture, Phase 3) ----------
# The symbolic layer's events are muxed [what | where | when] (symbols are
# percepts: they keep coordinates); these helpers split / reassemble such an
# event around ``execute`` and shift the .when onset.  Conceptual events
# have no band (architecture.canonical_shape("ConceptualSpace") == (0, 0))
# and are never split: the CS grammar ops take the whole code.
_EVENT_WHEN_WIDTH = 4


def _split_event(x, content_width, when_width=_EVENT_WHEN_WIDTH):
    """Split a muxed event into (what, where, when) given the .what width."""
    what = x[..., :content_width]
    rest = x[..., content_width:]
    when = rest[..., -when_width:]
    where = rest[..., :-when_width]
    return what, where, when


def _make_lex_gate(n_in, rank, seed, bias=1.4722):
    """Build the §2 lexical-mask projection (word code -> gate rank
    space) WITHOUT touching the global RNG (GrammarOpsPass §2).

    ``nn.Linear``'s constructor draws its kaiming init from the global
    generator; grammar operators are built inside seeded fixtures, so
    that draw would shift every later seeded tensor. ``skip_init``
    materializes the module without an init draw; the deterministic
    init (small weight, bias at atanh(0.9): near-identity gates that
    already differ per word) comes from a LOCAL generator.

    ``bias`` (default ``atanh(0.9)``): the constant bias fill. The modifier
    eigenvalue edit (``ChangeLayer._modifier_edit``) passes ``bias=0.0`` so an
    untrained edit is ``tanh(0) ~= 0`` -- the residual barely perturbs the
    sigma fold until training shapes it.
    """
    # skip_init defaults to CPU even when the operator is built on an accelerator.
    lex = torch.nn.utils.skip_init(nn.Linear, int(n_in), int(rank), device=torch.empty(0).device)
    # Seeded draw on CPU (device-agnostic bytes); .copy_ moves it to lex.weight's device.
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    with torch.no_grad():
        lex.weight.copy_(
            torch.randn(lex.weight.shape, generator=gen, device="cpu") * 0.05)
        lex.bias.fill_(float(bias))
    return lex




class ChangeLayer(BinaryOperation):
    """Binary CS grammar op backed by an internal invertible ``SigmaLayer``.

    ``gate`` optionally selects a lexical low-rank slice; grammar theory lives
    in ``doc/Language.md``.
    """
    condition_role = 2  # The VP conditions the subject.
    head_role = 2
    inverse_kind = 'fold'
    rule_name  = "change"
    predicate_identity = 'change'
    invertible = True
    space_role       = 'CS'
    event_aware = True          # operates on the muxed event (extends .when)
    # The verb projection emits LOG eigenvalues.  Leaving those logits
    # unbounded lets ``exp(w)`` overflow while the outer tanh still returns a
    # perfectly finite +/-1.  Backward then encounters the indeterminate
    # product ``0 * inf`` (including for an unselected eager router candidate)
    # and poisons the complete input adjoint.  +/-8 keeps each positive gain
    # in [exp(-8), exp(8)] and the diagonal condition ratio at most exp(16),
    # while leaving the ordinary sparse-spectrum range bit-for-bit unchanged.
    _VERB_LOG_GAIN_LIMIT = 8.0

    def __init__(self, nInput=None, nOutput=None, *,
                 wholeSpace=None, perceptualSpace=None,
                 conceptualSpace=None,
                 invertible=True, nonlinear=True,
                 butterfly=False, N=None,
                 force_verb_spectrum=False,
                 force_modifier_eig_edit=False):
        """Initialize ChangeLayer.

        ``nInput`` / ``nOutput`` size the internal SigmaLayer; both
        default to the symbol codebook width when ``wholeSpace`` is
        supplied (back-compat with the per-space syntactic-layer
        construction path).  ``invertible`` / ``nonlinear`` are passed
        through to the internal SigmaLayer.

        ``butterfly`` / ``N`` (Stage 5): when True, allocate a butterfly
        cascade on the GrammarLayer base alongside the inner sigma. The
        binary ``forward(left, right)`` retains its existing semantics;
        the new ``forward_butterfly(x)`` form (or the GrammarLayer
        ``_butterfly_forward`` directly) runs the cascade over a
        ``[B, N, D]`` per-position tensor. The cascade's per-pair op
        delegates to the internal SigmaLayer's ``_butterfly_pair_op``.

        Back-references via ``object.__setattr__`` bypass nn.Module
        submodule tracking so the Space refs don't create module-tree
        cycles (the Spaces are registered under the top-level Model).
        """
        # Resolve operand width: prefer explicit ``nInput`` / ``nOutput``;
        # else fall back to the symbol codebook width for the legacy
        # ``ChangeLayer(wholeSpace=ws)`` call shape.
        if nInput is None:
            if wholeSpace is not None:
                nInput = int(wholeSpace.subspace.what.nDim)
            else:
                nInput = 0
        if nOutput is None:
            nOutput = nInput
        super().__init__(int(nInput), int(nOutput),
                         butterfly=butterfly, N=N)
        # .what content width -- splits a muxed CS-space_role event operand
        # ([what | where | when]) from a content-only operand.
        object.__setattr__(self, '_content_width', int(nInput))
        # Back-references kept for back-compat with the
        # ``ChangeLayer(wholeSpace=...)`` legacy construction path.
        # They are NOT consulted by ``forward`` / ``reverse`` -- the
        # binary fold runs entirely through ``self._sigma``.
        object.__setattr__(self, 'wholeSpace', wholeSpace)
        object.__setattr__(self, 'perceptualSpace', perceptualSpace)
        object.__setattr__(self, 'conceptualSpace', conceptualSpace)
        # Internal SigmaLayer -- additive log-domain pairwise fold.
        # LDU-invertible so ``reverse`` is exact at the spatial level.
        # The inner sigma is used both for the binary forward(left, right)
        # path and (via its ``_butterfly_pair_op`` method) for the
        # butterfly per-pair op when the cascade is enabled.
        if int(nInput) > 0 and self.meaning_layout is None:
            self._sigma = SigmaLayer(
                nInput=int(nInput), nOutput=int(nOutput),
                invertible=invertible, nonlinear=nonlinear, unit_interval=True)
            self._sigma._bounded_backward = True   # nested grammar fold
            self.layers.append(self._sigma)
            # Lexical-mask projection (GrammarOpsPass §2): the word's
            # code -> the inner LDU's gate rank space. One projection
            # per operator, shared across the vocabulary; the per-verb
            # difference rides entirely in this embedding->gate map.
            # Init near-identity (small weight, bias at atanh(0.9)) so
            # untrained gates barely perturb the shared matrix while
            # already differing per word. Initialized GLOBAL-RNG-NEUTRAL
            # (skip_init + local generator): constructing the operator
            # must not shift the seeded draws of fixtures built after it.
            self._lex_gate = _make_lex_gate(
                int(nInput), min(int(nInput), int(nOutput)), seed=0x11F7)
            # Eigen mechanisms (both eig-based, confirmed 2026-06-20): the VERB is
            # the eig-spectrum OPERATOR (<verbSpectrum>, below); the MODIFIER is the
            # eigenmodifier (<modifierEigEdit>). What was removed is the verbEigEdit
            # RESIDUAL (a sparse edit on top of the symmetric sigma fold) -- it is
            # now the modifier.
            #
            # MODIFIER sparse eigenvalue edit. When <modifierEigEdit> is on, or
            # ModifierLayer forces this helper, an modifier modifies a composed VP
            # through a sparse eigenvalue edit of the verb, masked by the VP's
            # OWN eigen-signature (no learned mask). The only per-modifier
            # parameter is the edit projection δ_adv(ADV_code). Plain ChangeLayer
            # still builds it ONLY when flagged so flag-off is byte-identical.
            # Zero-init -> edit ~0.
            self._modifier_eig_edit = (
                bool(force_modifier_eig_edit)
                or bool(TheXMLConfig.get(
                    "architecture.modifierEigEdit")))
            if self._modifier_eig_edit:
                self._modifier_edit = _make_lex_gate(
                    int(nInput), int(nOutput), seed=0x5EED, bias=0.0)
                with torch.no_grad():
                    self._modifier_edit.weight.zero_()
                self._modifier_shift = nn.Parameter(torch.zeros_like(self._modifier_edit.weight))
            else:
                self._modifier_edit = None
                self.register_parameter('_modifier_shift', None)

            # VERB eig-spectrum OPERATOR (Stage 1; doc/old/2026-06-20-idea-
            # decoder.md "VP parameterization"). When <verbSpectrum> is on, the
            # verb acts on the NP as Q·diag(e^w)·Qᵀ -- here the first increment is
            # the exp-diagonal (Q = I) in atanh-space: VP(NP) = tanh(e^{w_v} ⊙
            # atanh(NP)), with w_v the verb's SPARSE log-eigenvalues from the verb
            # code (soft-thresholded, zero-init). INVERTIBLE by construction
            # (e^w>0): unapply applies e^{-w_v}. Sparse -> most eigs are identity
            # (w=0 -> e^0=1), so the verb is a non-destructive spectral reshaping.
            # (Follow-ons: NP-conditional Q via Householder-from-NP; verb
            # identification on reverse.) Built ONLY when flagged, or when
            # VerbLayer forces this helper, so plain ChangeLayer stays flag-off
            # byte-identical.
            self._verb_spectrum = (
                bool(force_verb_spectrum)
                or bool(TheXMLConfig.get(
                    "architecture.verbSpectrum")))
            if self._verb_spectrum:
                self._verb_spec = _make_lex_gate(
                    int(nInput), int(nOutput), seed=0x5B17, bias=0.0)
                with torch.no_grad():
                    self._verb_spec.weight.zero_()
                self._verb_shift = nn.Parameter(torch.zeros_like(self._verb_spec.weight))
            else:
                self._verb_spec = None
                self.register_parameter('_verb_shift', None)
        else:
            # Zero-width construction (parameter-free harness probe).
            self._sigma = None
            self._lex_gate = None
            self._modifier_eig_edit = False
            self._modifier_edit = None
            self._verb_spectrum = False
            self._verb_spec = None
            self.register_parameter('_modifier_shift', None)
            self.register_parameter('_verb_shift', None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Old gain-only checkpoints are the zero-translation special case.
        for name in ('_verb_shift', '_modifier_shift'):
            value = getattr(self, name, None)
            if value is not None and prefix + name not in state_dict:
                state_dict[prefix + name] = torch.zeros_like(value)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    # -- Butterfly per-pair op delegation (Stage 5) -----------------
    def _butterfly_pair_op(self, x_pair, W_node):
        """Delegate per-pair op to the internal SigmaLayer.

        The cascade weight ``W_node`` is supplied by the ChangeLayer's
        own ``butterfly_W`` (inherited from GrammarLayer); the inner
        sigma contributes only the atanh / tanh nonlinearity around
        the einsum. This keeps ChangeLayer's invertibility contract on
        the cascade while reusing sigma's per-pair kernel.
        """
        if self._sigma is None:
            raise RuntimeError(
                "ChangeLayer._butterfly_pair_op: no internal sigma "
                "(zero-width construction).")
        return self._sigma._butterfly_pair_op(x_pair, W_node)

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        """Reverse of ``_butterfly_pair_op``; delegate to inner sigma."""
        if self._sigma is None:
            raise RuntimeError(
                "ChangeLayer._butterfly_pair_op_reverse: no internal sigma.")
        return self._sigma._butterfly_pair_op_reverse(y_pair, W_inv_node)

    def forward_butterfly(self, x):
        """Run the butterfly cascade forward over a ``[B, N, D]`` tensor.

        Distinct entry point from the binary ``forward(left, right)``
        so the existing binary-fold callers (chart / signal-router
        pair dispatch) are not surprised by the cascade semantics.
        """
        if not self.butterfly:
            raise RuntimeError(
                "ChangeLayer.forward_butterfly: butterfly mode not enabled "
                "at construction.")
        return self._butterfly_forward(x)

    def reverse_butterfly(self, y):
        """Inverse of ``forward_butterfly``."""
        if not self.butterfly:
            raise RuntimeError(
                "ChangeLayer.reverse_butterfly: butterfly mode not enabled.")
        return self._butterfly_reverse(y)

    def lexical_gate(self, code):
        """Per-word gate over the shared operator matrix (GrammarOpsPass
        §2: one matrix, many verbs).

        ``code``: the word's lexical embedding (its codebook row),
        ``[D]`` or ``[..., D]`` -- leading dims are flattened and
        averaged (a graded blend when several words prime one call);
        a wider row (muxed event) is sliced to the content width.
        Returns a tanh-bounded ``[rank]`` gate for ``forward`` /
        ``reverse`` ``gate=``. ``None`` code (or a zero-width layer)
        returns ``None``, so callers can pass the result through
        unconditionally.
        """
        if code is None or getattr(self, '_lex_gate', None) is None:
            return None
        cw = self._content_width
        v = code.reshape(-1, code.shape[-1])
        if cw and v.shape[-1] > cw:
            v = v[..., :cw]
        v = v.to(self._lex_gate.weight.dtype).mean(dim=0)
        return torch.tanh(self._lex_gate(v))

    def forward(self, left, right, gate=None):
        """Sigma-style binary fold over the STM pair ``(left, right)``.

        Delegates to ``SigmaLayer.compose`` which packs the operands
        in atanh-domain (``a + b``), applies the inner linear
        transform, and returns ``tanh(W @ (atanh(a) + atanh(b)) + b)``.

        ``gate`` (optional ``[rank]``, see ``lexical_gate``): lexical
        slice of the shared operator; ``None`` is byte-identical to
        the un-gated baseline.
        """
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        if self._sigma is None:
            raise RuntimeError(
                "ChangeLayer was constructed without operand-width "
                "information; cannot run forward. Pass nInput / "
                "nOutput, or supply a wholeSpace whose subspace "
                "carries a non-empty codebook.")
        # The event is opaque here: concepts are full-width codes
        # (Alec, 2026-09-13); no split, no .when shift.
        return self._sigma.compose(left, right, gate=gate)

    def apply_modifier(self, vp_content, modifier_what):
        """Multiply the verb's chart coordinates by the modifier's gain."""
        if not getattr(self, '_modifier_eig_edit', False) or self._modifier_edit is None:
            return vp_content
        gain = self._modifier_log_gain(modifier_what)
        shift = torch.tanh(F.linear(modifier_what.to(self._modifier_shift), self._modifier_shift))
        return self._verb_rail_transform(vp_content, gain, shift)

    def _modifier_log_gain(self, modifier):
        raw = torch.tanh(self._modifier_edit(modifier.to(self._modifier_edit.weight.dtype)))
        sparse = torch.sign(raw) * (raw.abs() - .1).clamp_min(0)
        return raw + (sparse - raw).detach()

    def unapply_modifier(self, value, modifier):
        if not getattr(self, '_modifier_eig_edit', False) or self._modifier_edit is None:
            return value
        gain = self._modifier_log_gain(modifier)
        shift = torch.tanh(F.linear(modifier.to(self._modifier_shift), self._modifier_shift))
        return self._verb_rail_transform(value, -gain, -shift * torch.exp(-gain))

    def _verb_spectrum_w(self, verb_what):
        """The verb's SPARSE log-eigenvalues w_v from the verb code,
        soft-thresholded so most eigs are 0 (-> e^0 = 1 -> identity), then
        constrained to a finite-condition spectrum.  The symmetric clamp is
        also shared by ``apply_verb`` and ``unapply_verb``, so they retain the
        same inverse pair; values already in range are exactly unchanged."""
        w = self._verb_spec(verb_what.to(self._verb_spec.weight.dtype))
        tau = 0.1
        sparse_w = torch.sign(w) * torch.clamp(w.abs() - tau, min=0.0)
        # Straight-through the soft threshold (2026-09-09): the readout is
        # ZERO-initialised, and inside the dead zone |w| < tau the threshold's
        # derivative is zero, so no gradient ever reached the readout and no
        # verb could start learning by gradient (the successor VP included --
        # test_verb_successor).  The FORWARD is unchanged (sparse, most eigs
        # identity); the gradient is that of the raw readout, so a verb can
        # leave the dead zone when its loss asks for it.
        sparse_w = w + (sparse_w - w).detach()
        return sparse_w.clamp(
            min=-self._VERB_LOG_GAIN_LIMIT,
            max=self._VERB_LOG_GAIN_LIMIT,
        )

    @staticmethod
    def _verb_rail_transform(value, log_gain, shift=None):
        """Apply a diagonal gain in a numerically safe atanh chart.

        Half and bfloat16 cannot represent ``1 - epsilon`` for the module's
        small epsilon, so clamping in the input dtype can leave an exact rail
        value for ``atanh`` and produce an infinite interior.  Keep the full
        chart calculation in float32, including the gain exponential, and
        cast only the bounded result back to the public input dtype.  Using
        this same helper with opposite log gains keeps the forward and inverse
        paths symmetric up to the unavoidable quantization of their outputs.
        """
        output_dtype = value.dtype
        value_f32 = value.to(dtype=torch.float32)
        log_gain_f32 = log_gain.to(dtype=torch.float32)
        interior = cube_chart(value_f32, bounded=False)
        chart = torch.exp(log_gain_f32) * interior
        if shift is not None:
            chart = chart + shift.to(dtype=torch.float32)
        transformed = cube_unchart(chart)
        return transformed.to(dtype=output_dtype)

    def apply_verb(self, np_what, verb_what):
        """VERB eig-spectrum OPERATOR (Stage 1): act on the NP as the verb's
        diagonal spectrum in atanh-space -- VP(NP) = tanh(e^{w_v} ⊙ atanh(NP)),
        with w_v the verb's SPARSE log-eigenvalues (first increment: Q = I).
        INVERTIBLE by construction (e^w > 0; see ``unapply_verb``). Most eigs are
        identity (w=0 -> e^0=1), so the verb is a non-destructive spectral
        reshaping along the few eigs it touches. No-op unless ``<verbSpectrum>``
        or ``VerbLayer`` built the projection."""
        if not getattr(self, '_verb_spectrum', False) or self._verb_spec is None:
            return np_what
        return self._verb_rail_transform(
            np_what, self._verb_spectrum_w(verb_what),
            torch.tanh(F.linear(verb_what.to(self._verb_shift), self._verb_shift)))

    def unapply_verb(self, vp_what, verb_what):
        """Inverse of ``apply_verb`` GIVEN the verb: NP = tanh(e^{-w_v} ⊙
        atanh(VP)). Exact round-trip with ``apply_verb`` for the same verb code.
        (Recovering the verb from the result alone -- the operator-identification
        reverse -- is a follow-on increment.)"""
        if not getattr(self, '_verb_spectrum', False) or self._verb_spec is None:
            return vp_what
        gain = self._verb_spectrum_w(verb_what)
        shift = torch.tanh(F.linear(verb_what.to(self._verb_shift), self._verb_shift))
        return self._verb_rail_transform(vp_what, -gain, -shift * torch.exp(-gain))

    def reverse(self, parent, gate=None, basis=None,
                left_rows=None, right_rows=None,
                left_priming=None, right_priming=None):
        """Split ``parent`` back into a ``(left, right)`` pair.

        The ``.what`` content is recovered by the mereology-guided NEAREST-
        PROTOTYPE recommender (``Ops.liftReverseAll`` -> ``unionReverse``
        -> ``_binary_op_recommend``) when a ``basis`` codebook ``W`` is present:
        it returns REAL stored constituents drawn from the codebook, so two
        distinct operands are recovered by recognition (non-destructive prototype
        match, storing no partition). With no basis it falls back to
        ``SigmaLayer.generate`` -- the partition-blind balanced split
        ``tanh(s/2), tanh(s/2)`` -- which stays the inverse for default-only /
        XOR grammars that carry no codebook. ``.where`` is copied to both
        children and ``.when`` retracted (exact). ``gate``: the forward gate; the
        LDU inverse uses ``1/(d * gate)`` automatically.
        """
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            self.raise_no_inverse('a meaning action needs its operator or the candidate search')
        if self._sigma is None:
            raise RuntimeError(
                "ChangeLayer was constructed without operand-width "
                "information; cannot run reverse.")
        W = _active_basis_prototypes(basis)
        if W is not None and torch.is_tensor(W) and W.dim() == 2:
            active_count = int(W.shape[0])
            left_rows = _filter_active_candidate_rows(
                left_rows, active_count)
            right_rows = _filter_active_candidate_rows(
                right_rows, active_count)

        def _split_what(p_what):
            if W is not None and hasattr(W, 'shape') and int(W.shape[0]) > 0:
                return Ops.liftReverseAll(
                    p_what, W=W, left_rows=left_rows, right_rows=right_rows,
                    left_priming=left_priming, right_priming=right_priming)
            return self._sigma.generate(p_what, gate=gate)

        # The event is opaque here: concepts are full-width codes
        # (Alec, 2026-09-13); no split, no .when shift.
        return _split_what(parent)

    def compose(self, left, right, gate=None):
        """Binary GrammarLayer compose entry -- routes to ``forward``."""
        return self.forward(left, right, gate=gate)

    def generate(self, parent, gate=None, **kwargs):
        """Binary GrammarLayer generate entry -- routes to ``reverse``."""
        return self.reverse(parent, gate=gate, **kwargs)


class CompoundLayer(BinaryOperation):
    """Select the right head's native sigma cases with the left modifier."""
    rule_name = 'compound'
    predicate_identity = 'compound'
    head_role = 2
    meaning_head_role = 1
    case_head_role = 2
    space_role = 'CS'
    inverse_kind = 'case_search'
    invertible = False
    lossy = True
    left_identity = 0.

    def compose(self, modifier, head, *, selected_cases=None, case_view=None):
        if self.meaning_layout is not None and modifier.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, modifier, head, case_view=case_view)
        if selected_cases is None:
            raise ValueError('compound requires the owner-staged native cases')
        from CaseSelection import fold_cases
        return fold_cases(selected_cases)

    def select_view(self, modifier, view):
        """Intersect the staged case field; an ungrounded row reads the kernel."""
        from IdentityRows import meet_ratios
        width = self.meaning_layout[0]
        wanted = modifier[..., width:].unflatten(-1, (2, -1))
        codes = view.codes[..., width:].unflatten(-1, (2, -1))
        while codes.ndim < wanted.ndim+1:
            codes = codes.unsqueeze(-4)
        coverage, _ = meet_ratios(wanted.unsqueeze(-3).clamp_min(0), codes.clamp_min(0))
        known = ((view.weights > 0) & (coverage > 0)).any(-1).any(-1)
        weights = torch.minimum(view.weights, coverage)
        origin = view.origin(meaning_start=width)
        missing = (~known)[...,None]
        # The fixed tensor body supplies only missing-field operands to the
        # fallback. Grounded rows have no kernel test and retain a unit mask.
        test = self.meaning_kernel(torch.where(missing,modifier[...,width:],0.),
                                   torch.where(missing,origin,0.))
        test = torch.where(missing,test,1.)
        test = torch.cat((torch.ones_like(modifier[..., :width]), test), -1)
        fallback = view.select(test)
        return fallback._replace(weights=torch.where(known[...,None,None], weights, view.weights),
            test=torch.where(known[...,None],view.test,fallback.test),
            selected=torch.ones_like(view.selected))

    def compose_case_meaning(self, modifier, head, *, view=None):
        if view is None:
            return head
        width = self.meaning_layout[0]
        padded = torch.nn.functional.pad(modifier, (width, 0))
        selected = self.select_view(padded, view)
        known = (view.weights > 0).any(-1).any(-1)
        return torch.where(known[..., None], selected.fold(meaning_start=width), head)

    def compose_from_grammar_context(self, operands, *, context):
        from FormCentroids import selected
        return self.compose_blocks(self.compose, *operands, selected_cases=context.selected_cases,
            case_view=getattr(context, 'case_view', None),
            counts=getattr(context, 'leaf_counts', None),
            whole=selected(getattr(context, 'form_context', None), 2, operands[0], self))

    def reverse(self, parent, *, case_bank=None, owner=None, previous=None, **kwargs):
        if case_bank is None and owner is not None:
            from IntensionProcess import decompose_pair
            return decompose_pair(owner, parent, previous=previous)
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            self.raise_no_inverse('a meaning fold needs its context or the candidate search')
        if case_bank is None:
            self.raise_no_inverse('supply the primed native case bank')
        from CaseSelection import search_cases
        left, right, available = search_cases(case_bank, parent)
        torch._assert_async(available.all(), 'compound has no admissible primed inverse pair')
        return left, right

    def reverse_blocks(self, parent, reference, **kwargs):
        self.raise_no_inverse('case selection requires a candidate search')

    def generate(self, parent, *, case_bank=None):
        return self.reverse(parent, case_bank=case_bank)


class VerbLayer(ChangeLayer):
    """Give a phrase the basis of its object's meaning, preserving its gain."""
    condition_role = 1  # The verb conditions its object.
    head_role = 1
    inverse_kind = 'gain'
    witness_inverse = 'unapply_verb'
    clause_form = 'VP'
    rule_name = "verb"
    predicate_identity = 'verb'
    invertible = True
    space_role = 'CS'
    event_aware = True
    # The unreduce dispatcher must supply the verb operand to invert
    # apply_verb; without it there is no faithful inverse, so it skips this
    # op's reverse rather than fabricating a split (see reverse()).
    reverse_required_kwargs = ('verb_what',)

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("force_verb_spectrum", True)
        super().__init__(*args, **kwargs)

    def forward(self, left, right, gate=None):
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        if self._sigma is None:
            raise RuntimeError(
                "VerbLayer was constructed without operand-width "
                "information; cannot run forward.")
        # The event is opaque here: concepts are full-width codes
        # (Alec, 2026-09-13); no split, no .when shift.
        return self.apply_verb(left, right)

    def reverse(self, parent, verb_what=None, basis=None, gate=None, object_what=None, **kwargs):
        """Exact inverse of :meth:`forward` -- REQUIRES the verb operand.

        ``unapply_verb`` strips the verb's log-eigenvalue spectrum from the
        parent to recover the NP. Without ``verb_what`` there is no faithful
        reconstruction, so this RAISES rather than fabricating a split (the
        old ``(left, left)`` pseudo-split was a placeholder). Callers that
        cannot supply the operand must not invoke reverse -- the unreduce
        dispatcher gates on ``reverse_required_kwargs``.
        """
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            if object_what is None:
                self.raise_no_inverse('the phrase reverse requires its object')
            return self.reverse_blocks(parent, object_what, counts=kwargs.get('counts', (1, 1)))
        if self._sigma is None:
            raise RuntimeError(
                "VerbLayer was constructed without operand-width "
                "information; cannot run reverse.")
        if verb_what is None:
            raise RuntimeError(
                "VerbLayer.reverse requires the verb operand (verb_what) to "
                "invert apply_verb; refusing to fabricate a split.")
        return self.unapply_verb(parent, verb_what), verb_what


class ModifierLayer(ChangeLayer):
    """Multiplicative modifier, exactly invertible given its modifier operand."""
    inverse_kind = 'gain'
    witness_inverse = 'unapply_modifier'
    clause_form = None
    condition_role = 2  # The modifier conditions its head.
    head_role = 1  # apply_modifier(vp_content, modifier_what)
    rule_name = "modifier"
    predicate_identity = 'modifier'
    invertible = True
    lossy = False
    space_role = 'CS'
    event_aware = True
    reverse_required_kwargs = ('modifier_what',)

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("force_modifier_eig_edit", True)
        super().__init__(*args, **kwargs)

    def compose(self, left, right, gate=None):
        # Element-wise product is the alternative to the gain.
        # return left * right
        return self.forward(left, right, gate=gate)

    def forward(self, left, right, gate=None):
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        if self._sigma is None:
            raise RuntimeError(
                "ModifierLayer was constructed without operand-width "
                "information; cannot run forward.")
        # The event is opaque here: concepts are full-width codes
        # (Alec, 2026-09-13); no split, no .when shift.
        return self.apply_modifier(left, right)

    def reverse(self, parent, modifier_what=None, basis=None, gate=None, **kwargs):
        if modifier_what is None:
            self.raise_no_inverse('modifier reverse requires its modifier operand')
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            return self.reverse_blocks(parent, modifier_what, counts=kwargs.get('counts', (1, 1)))
        return self.unapply_modifier(parent, modifier_what), modifier_what


class LowerLayer(BinaryOperation):
    """A determiner selects a member; its marker contributes no content.

    Reference proposal selects an earlier address for bind, or leaves a fresh
    description for the kept closing to mint. No structural face writes LTM.
    """
    inverse_kind = 'right'
    head_role = 2
    meaning_head_role = 1
    determiner_mode = 'mint'
    reference_modes = (('argin2', 'particular'),)
    rule_name = 'lower'
    predicate_identity = 'lower'
    invertible = False
    lossy = True
    space_role = 'CS'

    left_identity = 0.  # The absent marker leaves the description unchanged.

    def __init__(self, nInput=0, nOutput=None, **kwargs):
        super().__init__(int(nInput or 0), int(nOutput or nInput or 0))

    def forward(self, marker, description, gate=None):
        if self.meaning_layout is not None and marker.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, marker, description)
        return assert_cube(description)

    def compose(self, marker, description, gate=None):
        return self.forward(marker, description, gate=gate)

    def reverse(self, parent, *, marker=None, **kwargs):
        if marker is None:
            self.raise_no_inverse('a determiner reverses by selecting a kind and marker from references')
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            return self.reverse_blocks(parent, marker, reference_right=False, counts=kwargs.get('counts', (1, 1)))
        return marker, parent

    def generate(self, parent, **kwargs):
        return self.reverse(parent, **kwargs)


class SurfaceLayer(BinaryOperation):
    """Attach a surface marker to a complete content constituent.

    The grammar chooser, never a word table, decides whether a word/span is
    a marker. Semantically this rule projects its right operand, including
    that operand's complete polarity, scope and nested structure. Numerically
    both operands remain in the carrier, so the next grammar choice can use
    the marker. A small in-operator MLP supplies an independently chosen
    marker for generation; the residual content guarantees recomposition.
    No text, vocabulary, thought executor or memory is available here.
    """
    inverse_kind = 'surface'
    head_role = 2
    rule_name = "surface"
    predicate_identity = 'surface'
    space_role = 'CS'
    invertible = False
    lossy = True
    semantic_operand = 1
    meaning_head_role = 1

    def __init__(self, nInput=0, nOutput=0):
        super().__init__(nInput, nOutput)
        width = int(nInput)
        if width <= 0 or int(nOutput) != width:
            raise ValueError("surface requires one positive full conceptual width")
        if self.meaning_layout is not None:
            return
        self.marker_map = nn.Linear(width, width)
        self.marker_prior = nn.Sequential(
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, width))
        with torch.no_grad():
            self.marker_map.weight.copy_(torch.eye(width))
            self.marker_map.bias.zero_()
            self.marker_prior[-1].weight.zero_()
            self.marker_prior[-1].bias.zero_()

    def marker_delta(self, chart):
        # The reverse may run outside the forward autocast context. Both
        # faces must use the same affine translation in the cube chart.
        with torch.autocast(device_type=chart.device.type, enabled=False):
            return self.marker_map(chart.to(self.marker_map.weight.dtype))

    def compose(self, left, right):
        # Marker translation acts inside the content chart. An unrestricted
        # learned affine map may move chart coordinates either way without
        # sending the resulting concept outside its membership cube.
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        marker = cube_chart(left)
        delta = self.marker_delta(marker)
        return cube_unchart((delta + cube_chart(right)) / self.chart_scale(delta))

    def chart_scale(self, delta):
        # Keep the affine combination inside the finite chart's range by
        # construction. An unscaled sum saturates tanh at native 0/1 codes
        # and loses the content even with the other operand supplied.
        rail = cube_chart(self.marker_map.weight.new_ones(()))
        # One bit of chart headroom keeps float32 outputs away from tanh's
        # numerical rails, including after a nested surface attachment.
        return 2 * (1 + delta.abs() / rail)

    forward = compose

    def generate(self, parent):
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            self.raise_no_inverse('a meaning fold generates through the candidate search')
        proposed = cube_chart(cube_unchart(self.marker_prior(parent)))
        delta = self.marker_delta(proposed)
        rail = cube_chart(parent.new_ones(()))
        target = 2 * cube_chart(parent)
        change = target * delta.abs() / rail - delta
        # The prior proposes a marker. If its residual is outside the chart,
        # move along the affine line toward zero translation until the
        # content has a valid inverse. No content coordinate is clipped.
        endpoint = torch.where(change > 0, rail - target, -rail - target)
        # Classify the clamped cases before dividing. A tiny translation
        # otherwise computes a huge, unused ratio whose backward pass can
        # overflow even though the final fraction is clamped to one.
        moving = change != 0
        same_direction = endpoint.sign() == change.sign()
        interior = moving & same_direction & (endpoint != 0) & (endpoint.abs() < change.abs())
        boundary = torch.where(moving & (~same_direction | (endpoint == 0)), 0., 1.)
        ratio = torch.where(interior, endpoint, 0.) / torch.where(interior, change, 1.)
        fraction = torch.where(interior, ratio, boundary).amin(-1, keepdim=True)
        if getattr(self, 'naive', False):
            neutral = torch.linalg.solve(self.marker_map.weight,
                                         -self.marker_map.bias.unsqueeze(-1)).squeeze(-1)
        else:
            from SigmaPi4 import cgls_solve_free
            W = self.marker_map.weight
            WT = W.T
            neutral = cgls_solve_free(
                lambda v: v @ WT,
                lambda r: r @ W,
                -self.marker_map.bias,
                steps=max(32, 2 * W.shape[-1]),
            )
        marker = cube_unchart(neutral + fraction * (proposed - neutral))
        return marker, self.reconstruct(parent, marker, 'left')[1]

    reverse = generate

    def reconstruct(self, parent, reference, side):
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            if side not in ('left', 'right'):
                raise ValueError('surface witness side must be left or right')
            return self.reverse_blocks(parent, reference, reference_right=side == 'right')
        if side == "left":
            delta = self.marker_delta(cube_chart(reference))
            return reference, cube_unchart(cube_chart(parent) * self.chart_scale(delta) - delta)
        if side != "right":
            raise ValueError("surface witness side must be left or right")
        chart, known = 2 * cube_chart(parent), cube_chart(reference)
        rail = cube_chart(parent.new_ones(()))
        difference = chart - known
        denominator = 1 - difference.sign() * chart / rail
        # At a shared rail the marker is underdetermined: zero translation
        # is a valid inverse choice. The occurrence inverse supplies the
        # marker instead, retaining the uniquely determined content.
        rhs = difference / torch.where(denominator != 0, denominator, 1.) - self.marker_map.bias
        if getattr(self, 'naive', False):
            marker_chart = torch.linalg.solve(self.marker_map.weight, rhs.unsqueeze(-1)).squeeze(-1)
        else:
            from SigmaPi4 import cgls_solve_free
            W = self.marker_map.weight
            WT = W.T
            marker_chart = cgls_solve_free(
                lambda v: v @ WT,
                lambda r: r @ W,
                rhs,
                steps=max(32, 2 * W.shape[-1]),
            )
        return cube_unchart(marker_chart), reference


class PrepositionLayer(BinaryOperation):
    """Package a phrase whose object is its semantic head."""
    inverse_kind = 'right'
    head_role = 2
    rule_name = "preposition"
    predicate_identity = 'preposition'
    invertible = True; lossy = False; space_role = 'CS'; reads_activation = False
    event_aware = True          # operates on the muxed event (modifies .where)
    semantic_operand = 1
    meaning_head_role = 1
    left_identity = 0.

    def __init__(self, nInput=0, nOutput=0, butterfly=False, N=None):
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)
        object.__setattr__(self, '_content_width', int(nInput))
    def forward(self, left, right):
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        # P (left) is the marker (absorbed); X (right) is the phrase. On a
        # muxed CS-space_role event, PREPOSITION modifies X's .where (the spatial /
        # relational extent the marker imposes), leaving .what / .when. With
        # no content-width info it stays a pass-through (legacy contract).
        # The event is opaque here: concepts are full-width codes
        # (Alec, 2026-09-13); no split, no .when shift.
        return right                       # P is the marker (absorbed), X passes through
    def reverse(self, parent, *, marker=None):
        if marker is None:
            self.raise_no_inverse('preposition reverse requires its marker witness')
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            return self.reverse_blocks(parent, marker, reference_right=False)
        return marker, parent
    def compose(self, left, right):
        return self.forward(left, right)
    def generate(self, parent, **kwargs):
        return self.reverse(parent, **kwargs)

class MarkerUnaryLayer(UnaryOperation):
    """The binary kernel with its left identity, when it has one.

    Surface's learned affine marker map has no fixed raw-input identity, so
    its absent marker remains learned. Projection faces use constant zero.
    """
    head_role = 1
    inverse_kind = 'unary'
    invertible = True
    lossy = False
    space_role = 'CS'
    marker_base = None

    def __init__(self, base):
        width = int(base.nInput)
        super().__init__(width, width)
        # The host owns the binary implementation once. Only the missing
        # marker belongs to this face; no second implementation is trained.
        object.__setattr__(self, 'base', base)
        if self.meaning_layout is not None:
            # The same operation owns its binary and absent-marker faces.
            self.meaning_kernel = base.meaning_kernel
            return
        identity = getattr(base, 'left_identity', None)
        if identity is None:
            self.marker = nn.Parameter(torch.zeros(width))
        else:
            self.register_buffer('marker', torch.full((width,), identity), persistent=False)

    def compose(self, value):
        if self.meaning_layout is not None and value.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, value)
        marker = cube_unchart(self.marker) if isinstance(self.base, SurfaceLayer) else self.marker
        return self.base.compose(marker.expand_as(value), value)

    forward = compose

    def reverse(self, parent):
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            width = self.meaning_layout[0]
            return torch.cat((parent[..., :width], self.meaning_kernel(parent[..., width:], inverse=True)), -1)
        marker = (cube_unchart(self.marker) if isinstance(self.base, SurfaceLayer) else self.marker).expand_as(parent)
        if isinstance(self.base, SurfaceLayer):
            return self.base.reconstruct(parent, marker, 'left')[1]
        return self.base.reverse(parent, marker=marker)[1]

    generate = reverse


class LowerUnaryLayer(MarkerUnaryLayer):
    marker_base = 'lower'
    rule_name = 'lower_unary'
    predicate_identity = 'lower'
    order_delta = -1
    reference_modes = (('argin1', 'particular'),)


class LiftLayer(MarkerUnaryLayer):
    """Raise one order through the inverse of lower's absent-marker kernel."""
    marker_base = 'lower'
    rule_name = predicate_identity = 'lift'
    order_delta = 1
    meaning_inverse = True

    def compose(self, value):
        if self.meaning_layout is not None and value.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, value)
        return super().reverse(value)

    forward = compose

    def reverse(self, parent):
        if self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]:
            width = self.meaning_layout[0]
            return torch.cat((parent[..., :width], self.meaning_kernel(parent[..., width:])), -1)
        return super().compose(parent)

    generate = reverse


class DefiniteUnaryLayer(LowerUnaryLayer):
    rule_name = 'definite_unary'
    determiner_mode = 'bind'
    order_delta = 0


class PrepositionUnaryLayer(MarkerUnaryLayer):
    marker_base = 'preposition'
    rule_name = 'preposition_unary'
    predicate_identity = 'preposition'
    semantic_operand = 0


class SurfaceUnaryLayer(MarkerUnaryLayer):
    marker_base = 'surface'
    rule_name = 'surface_unary'
    predicate_identity = 'surface'
    semantic_operand = 0


class MarkerLayer(UnaryOperation):
    """One grammatical identity, with a fixed family of learned candidates."""
    rule_name = predicate_identity = 'marker'
    head_role = 1
    inverse_kind = 'unary'
    invertible = True
    lossy = False
    space_role = 'CS'
    preserves_form = True

    def __init__(self):
        super().__init__()
        if self.meaning_layout is None:
            raise ValueError('marker requires declared form and meaning blocks')
        count = int(TheXMLConfig.space('ConceptualSpace', 'markerKernels'))
        hidden = int(TheXMLConfig.space('ConceptualSpace', 'markerHidden'))
        pairs = int(TheXMLConfig.space('ConceptualSpace', 'markerLayers'))
        if count <= 0:
            raise ValueError('markerKernels must be positive')
        self.candidates = nn.ModuleList(_MarkerKernel(self.meaning_layout, index, hidden, pairs)
                                        for index in range(count))

    def compose(self, value):
        raise ValueError('marker requires a kernel selected by its grammar chooser')

    forward = reverse = generate = compose


class _MarkerKernel(UnaryOperation):
    """The selected member; its unchanged form supplies its inverse's shift."""
    rule_name = predicate_identity = 'marker'
    head_role = 1
    inverse_kind = 'unary'
    invertible = True
    lossy = False
    space_role = 'CS'
    routing_kind = 'structural'
    preserves_form = True

    def __init__(self, layout, index, hidden, pairs):
        super().__init__(layout[1], layout[1])
        from util import TheXMLConfig
        self.meaning_layout = layout
        self.kernel_index = index
        if int(TheXMLConfig.get('architecture.sigmaPiVersion', default=4)) >= 4:
            from SigmaPi4 import SigmaPi4Stack
            self.stack = SigmaPi4Stack(
                layout[0], layout[1] - layout[0],
                hidden=hidden, pairs=pairs, seed=index, reduce_output=True,
                naive=bool(TheXMLConfig.get('architecture.naive', default=False)))
        else:
            from SigmaPiStack import SigmaPiStack
            self.stack = SigmaPiStack(layout[0], layout[1]-layout[0],
                                      hidden=hidden, pairs=pairs, seed=index)

    def content_operand(self, value):
        return value

    def transform(self, value, *, inverse=False):
        from MeaningKernels import exact_initial
        width = self.meaning_layout[0]
        form, meaning = value[..., :width], value[..., width:]
        # One signed number for each meaning coordinate: the shift.
        shift = self.stack(torch.stack((form, -form), -2))
        result = cube_unchart(cube_chart(meaning) + (-shift if inverse else shift))
        # An untrained member is exactly identity, including boundary values.
        result = exact_initial(meaning, result, shift == 0)
        return torch.cat((form, result), -1)

    def compose(self, value):
        return self.transform(value)

    forward = compose

    def compose_blocks(self, kernel, *operands, **kwargs):
        return self.compose(*operands)

    def compose_from_grammar_context(self, operands, *, context):
        return self.compose(*operands)

    def reverse(self, value):
        return self.transform(value, inverse=True)

    generate = reverse

    def generate_from_grammar_context(self, result, *, context):
        return self.generate(result)


class SwapLayer(PairOperation):
    """Exact 2 -> 2 rewrite of the two newest constituents."""
    rule_name = 'swap'
    predicate_identity = 'swap'
    operation_identity = inverse_identity = 'swap'
    inverse_kind = 'swap'
    invertible = True
    lossy = False
    space_role = 'CS'

    def __init__(self, nInput=0, nOutput=0):
        super().__init__(nInput, nOutput)

    def compose(self, left, right):
        return right, left

    forward = reverse = generate = compose


class _SearchedBinaryLayer(BinaryOperation):
    """Three faces of a commutative code operation with a searched inverse."""
    inverse_kind = 'search'
    invertible = False
    lossy = True
    space_role = 'SS'
    reads_activation = True
    same_reference_idempotent = False

    def __init__(self, nInput=0, nOutput=0, butterfly=False, N=None):
        super().__init__(nInput, nOutput, butterfly=butterfly, N=N)

    def _butterfly_pair_op(self, x_pair, W_node):
        a, b = x_pair[..., :self._butterfly_D], x_pair[..., self._butterfly_D:]
        value = self.kernel(a, b)
        return torch.einsum('bmi,mij->bmj', torch.cat((value, value), -1), W_node)

    def _butterfly_pair_op_reverse(self, y_pair, W_inv_node):
        unweighted = torch.einsum('bmi,mij->bmj', y_pair, W_inv_node)
        a, b = unweighted[..., :self._butterfly_D], unweighted[..., self._butterfly_D:]
        value = (a + b) * .5
        return torch.cat((value, value), -1)

    def forward(self, left, right=None, **activation):
        return self._butterfly_forward(left) if self.butterfly else self.compose(left, right, **activation)

    def compose(self, left, right, **activation):
        if self.butterfly:
            return self._butterfly_forward(torch.cat((left, right), -2))
        if (self.meaning_rule is not None or self.meaning_layout is not None) and getattr(self, 'representation', 'code') == 'code':
            return self.compose_blocks(self.kernel, left, right, **activation)
        return self.kernel(left, right, **activation)

    def reverse(self, parent, basis=None, left_rows=None, right_rows=None,
                left_priming=None, right_priming=None, snap=False):
        """Search the basis through this operator's own compose face."""
        if self.butterfly:
            return self._butterfly_reverse(parent)
        W = None if basis is None else _active_basis_prototypes(basis)
        if W is None or not torch.is_tensor(W) or W.ndim != 2 or not W.shape[0]:
            self.raise_no_inverse('supply the primed concept basis for operand search')
        shape = parent.shape
        flat = parent.reshape(-1, shape[-1])
        candidates = W[None].expand(flat.shape[0], -1, -1)
        valid = torch.ones(candidates.shape[:2], dtype=torch.bool, device=parent.device)
        def allowed(rows):
            if rows is None:
                return valid
            rows = _filter_active_candidate_rows(rows, W.shape[0])
            mask = torch.zeros(W.shape[0], dtype=torch.bool, device=W.device)
            return mask.scatter(0, rows.to(W.device), True)[None].expand_as(valid)
        def weights(value):
            return None if value is None else value.reshape(1, -1).expand_as(valid)
        limit = int(TheXMLConfig.training('reconstructionBasisLimit'))
        left, right, available = LanguageSpace._bounded_binary_reconstruction(
            self, flat, torch.zeros_like(flat), torch.zeros_like(flat[:, 0], dtype=torch.bool),
            torch.zeros_like(flat[:, 0], dtype=torch.bool), candidates, valid, limit,
            left_valid=allowed(left_rows), right_valid=allowed(right_rows),
            left_priming=weights(left_priming), right_priming=weights(right_priming))
        if not bool(available.all()):
            self.raise_no_inverse('the supplied basis has no legal operand pair')
        return left.reshape(shape), right.reshape(shape)

    def generate(self, parent, basis=None, left_rows=None, right_rows=None,
                 left_priming=None, right_priming=None):
        return self.reverse(parent, basis=basis, left_rows=left_rows, right_rows=right_rows,
                            left_priming=left_priming, right_priming=right_priming)


class ChartArithmeticLayer(_SearchedBinaryLayer):
    """Arithmetic on concept points; every coordinate stays in the unit chart."""
    space_role = 'CS'
    reads_activation = False

    def kernel(self, left, right):
        from MeaningCodes import compose
        return compose(self.rule_name, left, right)


class AddLayer(ChartArithmeticLayer):
    rule_name = meaning_rule = predicate_identity = 'add'


class SubtractLayer(ChartArithmeticLayer):
    rule_name = meaning_rule = predicate_identity = 'subtract'


class MultiplyLayer(ChartArithmeticLayer):
    rule_name = meaning_rule = predicate_identity = 'multiply'


class DivideLayer(ChartArithmeticLayer):
    rule_name = meaning_rule = predicate_identity = 'divide'


class ConjunctionLayer(_SearchedBinaryLayer):
    """Bind forms, or meet explicit evidence pairs in the bilattice."""
    uses_operand_activation = True
    footprint_writes = ('form', 'meaning', 'poles')
    field_eligible = True
    rule_name = 'conjunction'
    meaning_rule = 'conjunction'
    predicate_identity = 'conjunction'
    kernel = staticmethod(Ops._conjunction_kernel)
    same_reference_idempotent = True

    def __init__(self, *args, representation='code', **kwargs):
        super().__init__(*args, **kwargs)
        if representation not in ('code', 'poles'):
            raise ValueError('conjunction requires code or poles representation')
        self.representation = representation
        if representation == 'poles':
            self.kernel = self.poles

    @staticmethod
    def poles(left, right):
        if left.shape[-1] != 2 or right.shape[-1] != 2:
            raise ValueError('conjunction evidence requires an explicit pole pair')
        return torch.stack((torch.minimum(left[..., 0], right[..., 0]),
                            torch.maximum(left[..., 1], right[..., 1])), -1)


class DisjunctionLayer(_SearchedBinaryLayer):
    """Probabilistic sum of activations, with combined unit code directions.

    Its free inverse searches both operands through this same kernel.
    """
    uses_operand_activation = True
    field_eligible = False
    rule_name = 'disjunction'
    meaning_rule = 'disjunction'
    predicate_identity = 'disjunction'
    kernel = staticmethod(Ops._disjunction_kernel)


class MinLayer(_SearchedBinaryLayer):
    """Coordinate minimum, offered to grammars independently of conjunction."""
    field_eligible = True
    rule_name = 'min'
    predicate_identity = 'min'
    kernel = staticmethod(torch.minimum)


class MaxLayer(_SearchedBinaryLayer):
    """Coordinate maximum, offered to grammars independently of disjunction."""
    field_eligible = True
    rule_name = 'max'
    predicate_identity = 'max'
    kernel = staticmethod(torch.maximum)


def _argmax_prototype(x):
    """Per-batch top-1 prototype index from a ``[B, V, D]`` muxed
    event tensor.

    Computes the L2 norm of the ``.what`` bivector slice
    ``[..., :2]`` only (not the full muxed event) so the ranking
    reflects symbol identity / presence, not the nWhere / nWhen
    positional channels. When the input has last_dim < 2 the full
    last dim is used (degenerate, single-channel fallback).

    Returns a ``[B]`` long tensor where each entry is the position
    (codebook prototype index) with the largest ``.what`` L2 norm
    in that batch row -- the most-active prototype for that
    operand. Used by ``PartLayer`` / ``IsEqualLayer``
    to map continuous activations to discrete codebook indices for
    mereological-tree bookkeeping.
    """
    if not torch.is_tensor(x):
        return torch.zeros(0, dtype=torch.long)
    if x.dim() < 2:
        return torch.zeros(1, dtype=torch.long, device=x.device)
    # Slice .what bivector when available; else use whole last-dim.
    what = x[..., :2] if x.shape[-1] >= 2 else x
    norms = what.norm(dim=-1)            # [B, V]
    if norms.dim() < 2:
        norms = norms.unsqueeze(0)
    return norms.argmax(dim=-1)          # [B]


def _parthood_geometric(left, right):
    """Clipped cosine parthood on per-batch dominant bivector activations.

    Replaces the explicit ``MereologicalTree`` lookup for
    ``PartLayer`` / ``IsEqualLayer`` after the
    "codebook IS the meronymic tree" unification: parthood is
    expressed by codebook geometry on the bivector cone (see
    ``Architecture.md`` §"Monotonicity of the bivector chain").

    For per-batch dominant slot bivectors ``a = left[b, argmax_left]``
    and ``b = right[b, argmax_right]``, returns the clipped cosine
    similarity

        part(a, b) = max(0, a · b) / (|a| * |b|)

    which is the canonical mereological projection on the
    non-negative paired-index cone. The return is a ``[B]`` tensor
    in ``[0, 1]`` -- 1 means "fully a part of", 0 means disjoint.
    """
    a_idx = _argmax_prototype(left)             # [B]
    b_idx = _argmax_prototype(right)            # [B]
    B = int(left.shape[0])
    a_vec = left[torch.arange(B, device=left.device), a_idx]    # [B, K]
    b_vec = right[torch.arange(B, device=right.device), b_idx]  # [B, K]
    # Restrict to bivector head [pos, neg]; if last_dim < 2 use full.
    K = min(2, a_vec.shape[-1])
    a_biv = a_vec[..., :K]
    b_biv = b_vec[..., :K]
    dot = (a_biv * b_biv).sum(dim=-1)
    na = a_biv.norm(dim=-1)
    nb = b_biv.norm(dim=-1)
    return (dot.clamp(min=0.0) / (na * nb + 1e-9))               # [B]

class IsEqualLayer(BinaryOperation):
    """``S -> isEqual(S, S)`` -- symbolic identity assertion.

    SS-space_role identity: ``isEqual(A, B)`` asserts that A and B name the
    same concept by producing a single parent symbol that represents
    the wholeness of its arguments — a higher-epistemic-level
    assertion that cannot be expressed at the subsymbolic level.
    Compare with the CS-space_role ``equal`` which performs the geometric
    identity check on concept bivectors directly.

    Post-MereologicalTree retirement: equality is expressed purely
    geometrically. The codebook is now the meronymic structure; an
    asserted equality between ``A`` and ``B`` shows up as
    bivector co-location on the cone (mutual parthood
    ``part(A, B) ≈ 1`` AND ``part(B, A) ≈ 1``), which the codebook
    learns through training. No explicit equivalence-class table
    is stored.

    The forward returns ``torch.maximum(left, right)`` -- the
    lattice join under the bivector cone's max-as-disjunction
    interpretation -- so the chart's CKY consumer sees a single
    parent vector (semantics unchanged from the tree-backed
    version; the difference is only the absence of the tree write).

    Lossy with ``(parent, parent)`` pseudo-inverse on reverse.
    """
    rule_name        = "isEqual"
    predicate_identity = 'isEqual'
    invertible       = False
    lossy            = True
    space_role             = 'SS'
    reads_activation = False

    def __init__(self, tree=None):
        """Initialize IsEqualLayer.

        ``tree`` is accepted but ignored for backward compatibility
        with the chart's lazy-build call sites; the
        ``MereologicalTree`` has been retired.
        """
        super().__init__(0, 0)

    def forward(self, left, right):
        """Lattice join on the bivector cone (max element-wise)."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return torch.maximum(left, right)

    def reverse(self, parent):
        """Reverse pass; inverse of ``forward``.

        The max-fold is not bijective: no faithful inverse exists.
        2026-07-04 serial plan Task 1: stub revoked (fail loud); the
        Method-1 replay must recover operands from the STORED derivation,
        not fabricate them here.
        """
        self.raise_no_inverse("max-fold (isEqual) is not bijective")

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        return self.forward(left, right)

    def generate(self, parent):
        """Drive the reverse / generation pass."""
        return self.reverse(parent)


class IsPartLayer(BinaryOperation):
    """``S -> isPart(S, S)`` -- symbolic parthood assertion.

    The mereological analogue of :class:`IsEqualLayer`: an SS-space_role
    *assertive* relation that states "A is part of B" as a single parent
    symbol, a higher-epistemic-level assertion than the CS-space_role geometric
    ``part`` test. Per decision 6 of the role-collapsed grammar spec,
    ``isPart`` remains only for explicit historical grammars and checkpoint
    migration.  Production grammars use the structural ``part`` / ``whole``
    family; a selected thought action is checked separately at a completed
    boundary and is never selected by a rule attribute.

    Forward returns ``right`` -- the encompassing parent -- so the CKY
    consumer sees a single parent vector; the parthood relationship
    between ``left`` and ``right`` is carried by codebook geometry (the
    codebook IS the meronymic tree, see :class:`PartLayer`). Lossy with
    the ``(parent, parent)`` pseudo-inverse on reverse.
    """
    inverse_kind = 'right'
    rule_name        = "isPart"
    predicate_identity = 'isPart'
    invertible       = False
    lossy            = True
    space_role             = 'SS'
    reads_activation = False

    def __init__(self, tree=None):
        """``tree`` accepted but ignored (MereologicalTree retired)."""
        super().__init__(0, 0)

    def forward(self, left, right):
        """Pass the encompassing parent ``right`` through to the CKY
        consumer (the parthood geometry is learned in the codebook)."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return right

    def reverse(self, parent):
        """``isPart(A, B)`` does not preserve A's identity in the parent
        vector -- no faithful inverse. 2026-07-04 serial plan Task 1:
        stub revoked (fail loud)."""
        self.raise_no_inverse("isPart forward returns the encompassing "
                              "parent; A's identity is not preserved")

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        return self.forward(left, right)

    def generate(self, parent):
        """Drive the reverse / generation pass."""
        return self.reverse(parent)


class PartLayer(BinaryOperation):
    """``S -> part(S, S)`` -- mereological part-of on the bivector
    codebook.

    Post-MereologicalTree retirement: parthood is expressed
    geometrically by codebook position on the non-negative
    paired-index bivector cone (see ``Architecture.md``
    §"Monotonicity of the bivector chain"). The codebook IS the
    meronymic tree: A is part of B iff the clipped cosine
    projection of A's prototype onto B's prototype is high. The
    codebook learns this geometry through training on the rule
    composition; no separate adjacency table is stored.

    The forward returns ``right`` -- the encompassing parent --
    so the chart's CKY consumer sees a single parent vector
    (semantics unchanged from the tree-backed version; the
    difference is only the absence of the tree write).

    Lossy with ``(parent, parent)`` pseudo-inverse on reverse.
    """
    inverse_kind = 'right'
    relation_kind = 'part'
    predicate_identity = 'part'
    thought_predicate_identity = 'part'
    rule_name        = "part"
    invertible       = False
    lossy            = True
    space_role             = 'CS'
    reads_activation = False

    def __init__(self, tree=None):
        """Initialize PartLayer.

        ``tree`` is accepted but ignored for backward compatibility
        with the chart's lazy-build call sites; the
        ``MereologicalTree`` has been retired.
        """
        super().__init__(0, 0)

    def forward(self, left, right):
        """Pass the encompassing parent ``right`` through to the
        CKY consumer. The parthood relationship between ``left``
        and ``right`` is captured by the codebook geometry that
        learns under training -- no explicit tree write.
        """
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return right

    def reverse(self, parent):
        """Reverse pass; inverse of ``forward``.

        ``part(A, B)`` does not preserve A's identity in the parent
        vector -- no faithful inverse. 2026-07-04 serial plan Task 1:
        stub revoked (fail loud).
        """
        self.raise_no_inverse("part forward returns the encompassing "
                              "parent; A's identity is not preserved")

    def compose(self, left, right):
        """Compose the input via this layer's parse contract."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return self.forward(left, right)

    def generate(self, parent):
        """Drive the reverse / generation pass."""
        return self.reverse(parent)


class AssertPartLayer(PartLayer):
    """Assertive parthood relation; grammar-level alias for ``part``."""
    rule_name = "assertPart"
    predicate_identity = 'assertPart'


class WitnessFieldLayer(BinaryOperation):
    """A structural chart key with two child links. Extension reads the witnesses."""
    space_role = 'CS'
    field_only = field_eligible = True
    lossy = True
    meaning_rule = 'sum'

    def __init__(self):
        super().__init__(0, 0)

    def forward(self, left, right):
        return self.compose_blocks(lambda a, b: (a + b) * .5, left, right)

    compose = forward


class InternalIdentityLayer(WitnessFieldLayer):
    rule_name = 'internalIdentity'


class ExternalIdentityLayer(WitnessFieldLayer):
    rule_name = 'externalIdentity'


class ReferentialIdentityLayer(WitnessFieldLayer):
    rule_name = 'referentialIdentity'


class OverlapLayer(WitnessFieldLayer):
    rule_name = 'overlap'


class UnderlapLayer(WitnessFieldLayer):
    rule_name = 'underlap'


class ComplementLayer(WitnessFieldLayer):
    rule_name = 'complement'


class ConnectedLayer(WitnessFieldLayer):
    rule_name = 'connected'


class WholeLayer(PartLayer):
    """``S -> whole(S, S)`` -- the CONVERSE of ``part``.

    ``whole(A, B)`` asserts "A is the whole that has part B" -- the same
    mereological relation as ``part(B, A)`` with the arguments swapped. It
    reuses :class:`PartLayer`'s codebook geometry (the codebook IS the
    meronymic tree; no independent weights), differing only in which operand
    is the encompassing whole: ``part`` returns ``right`` (whole = arg 2),
    ``whole`` returns ``left`` (whole = arg 1). So the chart's CKY consumer
    sees the whole as the single parent vector either way.

    Lossy with the ``(parent, parent)`` pseudo-inverse on reverse (the
    non-whole operand's identity is not preserved), same as ``part``.
    """
    inverse_kind = 'left'
    relation_kind = 'whole'
    predicate_identity = 'part'
    rule_name = "whole"

    def forward(self, left, right):
        """Pass the encompassing whole ``left`` through to the CKY consumer
        (the converse of ``part``, which passes ``right``)."""
        if self.meaning_layout is not None and left.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, left, right)
        return left

    def reverse(self, parent):
        """``whole(A, B)`` returns the whole ``A``; ``B``'s identity is not
        preserved -- no faithful inverse (mirrors ``part``)."""
        self.raise_no_inverse("whole forward returns the encompassing "
                              "whole; the part operand's identity is not "
                              "preserved")


def _dispatch_method_name_for_rule(rule):
    """Return the runtime GrammarLayer op for a parsed rule.

    The parser rejects retired ``query`` attributes.  Interrogative mode is
    represented by a structural ``what`` wrapper around the completed idea;
    a selected thought action runs later at the checked boundary.
    """
    return getattr(rule, 'method_name', None)


def _legacy_dispatch_method_name_for_rule(rule):
    """Pre-selected-meaning action name, used only for checkpoint migration."""
    method = getattr(rule, 'method_name', None)
    if getattr(rule, 'query', False) and method == 'isEqual':
        return 'queryEqual'
    if getattr(rule, 'query', False) and method == 'isPart':
        return 'queryPart'
    return method


def is_reference_rule(grammar, rule):
    """True for the generate rules ``symbolize`` and ``interpret`` of a
    grammar that declares both.

    ``symbolize`` replaces a reference on the stack with its symbol, and
    ``interpret`` replaces a symbol with the other concept it holds: an
    object's word. Each carries the idea unchanged and fires no host layer,
    so neither stands between a grammar and its default-only dispatch."""
    declared = {r.method_name for r in grammar.rules_downward}
    return (rule.method_name in ('symbolize', 'interpret')
            and {'symbolize', 'interpret'} <= declared
            and rule in grammar.rules_downward)


class SymbolReference:
    """``symbolize`` in a walk: the stack reference becomes its symbol; ``reverse`` interprets back."""

    def __init__(self, *, symbol_space=None):
        self.symbol_space = symbol_space

    def _interpret_layer(self):
        cs = getattr(self.symbol_space, 'conceptualSpace', None)
        return None if cs is None else getattr(cs, 'interpret', None)

    @staticmethod
    def generate(parent):
        return parent

    compose = generate

    def reverse(self, parent, **kwargs):
        """Reverse of ``symbolize`` (symbol -> concept via ``InterpretLayer`` / ``SymbolizeLayer``)."""
        if torch.is_tensor(parent):
            interpret = self._interpret_layer()
            if interpret is not None and all(k in kwargs for k in ('object_atoms', 'presence', 'evidence')):
                return interpret.forward(parent, **kwargs)
            from Interpret import SymbolizeLayer
            return SymbolizeLayer().reverse(parent)
        interpret = self._interpret_layer()
        if interpret is not None:
            from Interpret import Symbol
            if isinstance(parent, Symbol):
                return interpret.interpret(parent, **kwargs)
            return interpret.interpret(interpret.symbolize(parent), **kwargs)
        return parent

    @staticmethod
    def compose_extend(concept, *, context):
        return concept

    @staticmethod
    def generate_extend(parent, symbol, *, context):
        return (symbol,)

    @staticmethod
    def compose_blocks(kernel, operand, **kwargs):
        return operand


class NameReference:
    """``interpret`` in a walk: the symbol becomes the concept it holds; ``reverse`` symbolizes back."""

    def __init__(self, *, symbol_space=None):
        self.symbol_space = symbol_space

    def _interpret_layer(self):
        cs = getattr(self.symbol_space, 'conceptualSpace', None)
        return None if cs is None else getattr(cs, 'interpret', None)

    @staticmethod
    def generate(parent):
        return parent

    compose = generate

    def reverse(self, parent, **kwargs):
        """Reverse of ``interpret`` (concept -> symbol via ``SymbolizeLayer`` / ``InterpretLayer.reverse``)."""
        if torch.is_tensor(parent):
            interpret = self._interpret_layer()
            if interpret is not None and all(k in kwargs for k in ('word_atoms', 'presence', 'evidence')):
                return interpret.reverse(parent, **kwargs)
            if interpret is not None:
                rows = kwargs.get('reference_rows')
                if rows is None:
                    rows = parent.new_full(parent.shape[:-1], -1, dtype=torch.long)
                # Unshared stages resolve word definitions on the grammar's identity owner.
                owner = interpret.owner._model._concept_owner()
                return owner.interpret.reverse(parent, reference_rows=rows)
            from Interpret import SymbolizeLayer
            return SymbolizeLayer().forward(parent)
        interpret = self._interpret_layer()
        if interpret is not None:
            return interpret.reverse(parent)
        return parent

    @staticmethod
    def compose_extend(word, *, context):
        from Extension import interpreted, stored
        return stored(context.owner, interpreted(context.owner, word, stream=context.stream))

    @staticmethod
    def generate_extend(parent, word, *, context):
        return (word,)

    @staticmethod
    def compose_blocks(kernel, operand, **kwargs):
        return operand


class NullLayer(UnaryOperation):
    """The null grammatical operation (fold-ladder plan, contract 3): the
    unary identity a unit contributes when it carries no meaning of its
    own, e.g. a whitespace unit presented to the loop. Composing it folds
    the unit away; reversing it restores it. Invertible, lossless."""
    inverse_kind = 'identity'
    rule_name        = "null"
    predicate_identity = 'null'
    invertible       = True
    lossy            = False
    space_role       = 'CS'
    reads_activation = False

    def __init__(self):
        super().__init__(0, 0)

    def forward(self, x):
        if self.meaning_layout is not None and x.shape[-1] == self.meaning_layout[1]:
            return self.compose_blocks(None, x)
        return x

    def reverse(self, parent):
        if (self.meaning_layout is not None and parent.shape[-1] == self.meaning_layout[1]
                and getattr(self, 'meaning_kernel', None) is not None):
            width = self.meaning_layout[0]
            return torch.cat((parent[..., :width], self.meaning_kernel(parent[..., width:], inverse=True)), -1)
        return parent

    def compose(self, x):
        return self.forward(x)

    def generate(self, parent):
        return self.reverse(parent)




class PendingLayer(NullLayer):
    """Keep a reference to the operator cue on STM until its operand arrives."""
    rule_name = 'pending'
    predicate_identity = None

    def forward(self, cue):
        return cue

    compose = forward


class _ThoughtUnaryNoopLayer(NullLayer):
    """A structural carrier for a boundary-only unary thought operation.

    The operation's semantic request is retained by the grammar trace and
    later canonical meaning, while the tensor face deliberately preserves the
    full-width concept.  Its checked executor is reachable only through the
    thought boundary registry.
    """
    clause_form = None
    space_role = 'CS'






class AskLayer(_ThoughtUnaryNoopLayer):
    scope_transparent = True
    rule_name = 'ask'
    predicate_identity = 'ask'




class GenericLayer(NullLayer):
    """Nominal type marker; the selected reference role supplies its order."""
    clause_form = None
    rule_name = 'generic'
    predicate_identity = 'part'
    head_role = 1
    reference_modes = (('argin1', 'generic'),)
    space_role = 'CS'


class BindLayer(BinaryOperation):
    """Read the chosen off-stack field entry, or keep the dummy's own content."""
    rule_name = 'bind'
    predicate_identity = 'bind'
    head_role = 1
    field_operand = 2
    scope_transparent = True

    def __init__(self):
        super().__init__(0, 0)

    def forward(self, left, right, *, dummy=None):
        if dummy is None:
            dummy = ~right.ne(0).any(-1)
        return torch.where(dummy[...,None],left,right)

    compose = forward

    def compose_from_grammar_context(self, operands, *, context):
        return self.forward(*operands)


class ImpliesLayer(SumLayer):
    meaning_rule = None
    """Structural carrier over two truth operands; the clause closing retains both."""
    relation_kind = 'implies'
    predicate_identity = 'implies'
    rule_name = 'implies'

    def reverse(self, parent, basis=None, *, owner=None, previous=None, **kwargs):
        if owner is not None:
            from IntensionProcess import decompose_pair
            return decompose_pair(owner, parent, previous=previous)
        return super().reverse(parent, basis=basis, **kwargs)




# Hardcoded module-level lookup -- replaces the retired
# -- Conceptual introspection (2026-05-12) ----------------------------
#
# Per-stage introspective grammar operations that read mental content
# and produce scalar / vector annotations the network can condition on
# at subsequent conceptual orders. Design source:
# doc/plans/2026-05-04-conceptual-introspection-handoff.md
#
# Each is implemented as a fully differentiable function of the input
# activation (no learned parameters of its own). Plug them in by
# registering an op-class entry in `GRAMMAR_LAYER_CLASSES` and a
# `<rule>area(S)</rule>`-style entry in the model's grammar XML.

def area_op(x, sigma=None):
    """Normalised Gaussian region area: ``min(sigma**2, 1)``.

    Args:
        x: ``[..., D]`` activation (the proposition whose extent we
            measure). Used only for device / dtype routing -- the area
            depends solely on `sigma`.
        sigma: scalar or tensor (mean reduced). When None falls back to
            `_DEFAULT_SUBSYMBOLIC_SIGMA`.

    Returns:
        Scalar tensor on `x.device` / `x.dtype` in [0, 1].
    """
    if sigma is None:
        sigma = _DEFAULT_SUBSYMBOLIC_SIGMA
    if torch.is_tensor(sigma):
        s = sigma.float().mean()
    else:
        s = float(sigma)
        s = (x.new_tensor(s) if torch.is_tensor(x) else torch.tensor(s))
    return torch.clamp(s.pow(2), max=1.0)


def luminosity_op(x_a, x_b, sigma=None):
    """Pairwise luminosity ``area − overlapArea * |t_A − t_B|`` ∈ [-1, 1].

    Both inputs are bivector-tail activations ``[..., D]`` (D >= 2);
    the first two components carry the [pos, neg] poles. Returns a
    scalar consistent with `Mereology.Luminosity`'s pairwise term.
    """
    if sigma is None:
        sigma = _DEFAULT_SUBSYMBOLIC_SIGMA
    sigma_f = float(sigma) if not torch.is_tensor(sigma) else float(
        sigma.float().mean().item())
    a_flat = x_a.reshape(-1, x_a.shape[-1])
    b_flat = x_b.reshape(-1, x_b.shape[-1])
    overlap = _gaussian_kernel_overlap(
        a_flat, b_flat, sigma_f, sigma_f).mean()
    if x_a.shape[-1] >= 2 and x_b.shape[-1] >= 2:
        dot_a = (x_a[..., 0] - x_a[..., 1]).mean()
        dot_b = (x_b[..., 0] - x_b[..., 1]).mean()
    else:
        dot_a = x_a.mean()
        dot_b = x_b.mean()
    disagree = (dot_a - dot_b).abs()
    area = area_op(x_a, sigma_f).to(device=overlap.device, dtype=overlap.dtype)
    lum = area - overlap * disagree
    return torch.clamp(lum, min=-1.0, max=1.0)


def isa_part_op(child, parent, sigma=None):
    """One-step kernel overlap ``K(child, parent) ∈ [0, 1]`` per the
    plan's "is the child contained in the parent at this conceptual
    order" semantics. Floating-point underflow can produce zero.
    """
    if sigma is None:
        sigma = _DEFAULT_SUBSYMBOLIC_SIGMA
    sigma_f = float(sigma) if not torch.is_tensor(sigma) else float(
        sigma.float().mean().item())
    c_flat = child.reshape(-1, child.shape[-1])
    p_flat = parent.reshape(-1, parent.shape[-1])
    overlap = _gaussian_kernel_overlap(
        c_flat, p_flat, sigma_f, sigma_f)
    return overlap.mean()

# Method-name -> GrammarLayer subclass mapping. Moved from Layers.py
# per the 2026-05-29 grammar refactor (§5); most concrete subclasses
# now live above in this module, the remaining ones (Equal/True/False/
# Swap/Copy/Area/Luminosity/IsaPart) are imported at the top from Layers.

GRAMMAR_LAYER_CLASSES = {
    'add': AddLayer, 'subtract': SubtractLayer, 'multiply': MultiplyLayer, 'divide': DivideLayer,
    'symbolize':    SymbolizeLayer,
    'interpret':    InterpretLayer,
    'sign':         SignLayer,
    'silence':      SilenceLayer,
    'bind':         BindLayer,
    'not':          NotLayer,
    'non':          NonLayer,
    'measure':      MeasureLayer,
    'intersection': IntersectionLayer,
    'union':        UnionLayer,
    'synthesize':   SynthesizeLayer,
    'sum':          SumLayer,
    'product':      ProductLayer,
    'change':         ChangeLayer,
    'lift':          LiftLayer,
    'verb':         VerbLayer,
    'compound':     CompoundLayer,
    'modifier':       ModifierLayer,
    'lower':        LowerLayer,
    'swap': SwapLayer,
    'lower_unary': LowerUnaryLayer,
    'definite_unary': DefiniteUnaryLayer,
    'preposition_unary': PrepositionUnaryLayer,
    'surface_unary': SurfaceUnaryLayer,
    'marker':       MarkerLayer,
    'surface':      SurfaceLayer,
    'preposition':  PrepositionLayer,
    'conjunction':  ConjunctionLayer,
    'disjunction':  DisjunctionLayer,
    'min':          MinLayer,
    'max':          MaxLayer,
    'isEqual':      IsEqualLayer,
    'isPart':       IsPartLayer,
    'equal':        EqualLayer,
    'part':         PartLayer,
    'whole':        WholeLayer,
    'overlap': OverlapLayer, 'underlap': UnderlapLayer,
    'complement': ComplementLayer, 'connected': ConnectedLayer,
    'internalIdentity': InternalIdentityLayer,
    'externalIdentity': ExternalIdentityLayer,
    'referentialIdentity': ReferentialIdentityLayer,
    'assertPart':   AssertPartLayer,
    'ask':          AskLayer,
    'generic':      GenericLayer,
    'implies':      ImpliesLayer,
    'null':         NullLayer,
    'pending':      PendingLayer,
    # false/swap/copy/area/luminosity/isaPart parked in bin/Legacy.py
    # (2026-07-17): documented-dormant, no live grammar dispatches them.
    # Revive by moving the class back to Layers.py and re-adding it here.
}

# These shipped implementations have explicit grammatical contracts. An
# extension must declare its own kind; merely borrowing a name is insufficient.
for _structural_class in (*GRAMMAR_LAYER_CLASSES.values(), PiLayer, SigmaLayer):
    _structural_class.routing_kind = 'structural'


# ----------------------------------------------------------------------
# Corpus-scale connective supervision (Phase R5)
# ----------------------------------------------------------------------
# doc/plans/2026-06-02-unified-subsymbolic-analyzer-and-role-collapsed-
# grammar.md decision 8 + §5.5 + §8 R5. ``A AND B`` and ``A OR B`` are
# surface-indiscriminable, so the role-collapsed grammar does NOT give
# them distinct categories; they are discriminated by the slot-0
# OPERATOR SUPERPOSITION over {conjunction, disjunction}. The three
# helpers below supply the truth / consequence signal that makes that
# superposition load-bearing: a differentiable operator-superposition
# plus an MSE loss
# against the observed consequence ``y``, so supervising on a corpus
# of (operands, consequence) pairs drives the slot-0 distribution to
# the connective whose truth table matches -- even when the operands
# (the surface) are identical between the AND and OR corpora.
def soft_connective_compose(dist, a, b, op_names, classes=None):
    """Tensor-weighted connective supervision over ``op_names``.

    ``dist`` is a 1-D weight tensor aligned with ``op_names`` (gradients
    flow to these supervision weights). A
    one-hot ``dist`` reduces to that operator's hard compose, preserving
    the typed grammar as the limit.
    """
    if classes is None:
        classes = GRAMMAR_LAYER_CLASSES
    out = None
    for k, name in enumerate(op_names):
        y = classes[name]().compose(a, b)
        contrib = dist[k] * y
        out = contrib if out is None else out + contrib
    return out


def connective_truth_loss(logits, a, b, y, op_names, classes=None):
    """MSE between the slot-0 operator superposition's composed
    prediction and the observed consequence ``y``. ``logits`` are the
    (learnable) slot-0 operator logits; ``softmax(logits)`` is the
    superposition.
    """
    dist = torch.softmax(logits, dim=-1)
    pred = soft_connective_compose(dist, a, b, op_names, classes=classes)
    return ((pred - y) ** 2).mean()


def learn_connective_distribution(a, b, y,
                                  op_names=("conjunction", "disjunction"),
                                  steps=None, lr=None, seed=None, classes=None):
    """Fit the slot-0 operator superposition to a truth/consequence corpus.

    Minimizes :func:`connective_truth_loss` over ``steps`` Adam updates on
    the operator logits, then returns the learned distribution as
    ``{op_name: weight}``. The operands ``a`` / ``b`` are the surface (the
    same for AND and OR); ``y`` is the consequence that discriminates them.
    """
    if steps is None:
        steps = int(TheXMLConfig.training("connectiveFitSteps"))
    if lr is None:
        lr = float(TheXMLConfig.training("connectiveLearningRate"))
    if seed is None:
        seed = int(TheXMLConfig.training("connectiveFitSeed"))
    torch.manual_seed(int(seed))
    logits = torch.zeros(len(op_names), requires_grad=True)
    opt = Adam([logits], lr=lr)
    for _ in range(int(steps)):
        opt.zero_grad()
        loss = connective_truth_loss(logits, a, b, y, op_names, classes=classes)
        loss.backward()
        opt.step()
    dist = torch.softmax(logits.detach(), dim=-1)
    return {name: float(dist[k]) for k, name in enumerate(op_names)}


# Per-operator SurfaceSchema assignment (doc/plans/2026-05-30-subsymbolic
# -analyzer-terminal-emitter.md, "Per-operator schema" table). Operators
# not listed keep the GrammarLayer default (T4 BINARY_JUXTAPOSE). The
# template is a class attribute so it is shared by every instance of an
# operator -- conjunction / disjunction / isEqual all reference the one
# T2 singleton (they are surface-indiscriminable, discriminated by the
# slot-0 operator vector). Assigning here (rather than per-class) keeps
# the table in one place next to the layer registry.
_OPERATOR_SURFACE_SCHEMAS = {
    # Unary affixes (T1): the operator owns a learned marker.
    'not':          T1_UNARY_AFFIX,
    'non':          T1_UNARY_AFFIX,
    'measure':      T1_UNARY_AFFIX,
    'recall':       T1_UNARY_AFFIX,
    'queryEqual':   T1_UNARY_AFFIX,
    'null':         T1_UNARY_AFFIX,
    # Binary infix (T2): one INFIX/CIRCUM marker slot that may select
    # which op fires; order free.
    'conjunction':  T2_BINARY_INFIX,
    'disjunction':  T2_BINARY_INFIX,
    'min':          T2_BINARY_INFIX,
    'max':          T2_BINARY_INFIX,
    'isEqual':      T2_BINARY_INFIX,
    'equal':        T2_BINARY_INFIX,
    # The lattice pair (order-free infix): union = RadMax, intersection = RadMin.
    'union':        T2_BINARY_INFIX,
    'intersection': T2_BINARY_INFIX,
    # The arithmetic concept pair (2026-07-05): sum = a+b, product = a*b, both
    # commutative order-free infix. chunk is the structural <PartSpace> sum.
    'sum':          T2_BINARY_INFIX,
    'product':      T2_BINARY_INFIX,
    'synthesize':   T2_BINARY_INFIX,
    # Binary directional (T3): (position, marker) co-varies with a
    # recorded order bit -- the part / possessive family. ``isPart`` is
    # the role-collapsed relation name (query-dispatched) that supersedes
    # ``assertPart`` / ``queryPart``.
    'isPart':       T3_BINARY_DIRECTIONAL,
    'part':         T3_BINARY_DIRECTIONAL,
    'whole':        T3_BINARY_DIRECTIONAL,
    'queryPart':    T3_BINARY_DIRECTIONAL,
    'assertPart':   T3_BINARY_DIRECTIONAL,
    # lift / lower / verb / modifier: T3/T4 -- modifier marker or bare; the
    # bare (T4) default is kept so they round-trip without a marker.
    'change':         T4_BINARY_JUXTAPOSE,
    'verb':         T4_BINARY_JUXTAPOSE,
    'modifier':       T4_BINARY_JUXTAPOSE,
    'lower':        T4_BINARY_JUXTAPOSE,
    # PREPOSITION (T3): a learned PRE marker (that / to / in / because /
    # when) heads the phrase; the marker does NOT select the op (it is
    # recorded, not folded into content). Directional: the marker side and
    # the content side are distinguishable by recorded order.
    'preposition':  T3_BINARY_DIRECTIONAL,
    # BIND (T5): contextual missing-NP marker. The surface BIND token is
    # elided -- it carries no content of its own; at parse time the left
    # slot is resolved to an accessible participant (nearest-left / control
    # licensing), so the realized phrase has no overt marker (spec
    # "Operation 2").
    'bind':         T5_BINARY_ELISION,
    'lower_unary':       T1_UNARY_AFFIX,
    'definite_unary':    T1_UNARY_AFFIX,
    'preposition_unary': T1_UNARY_AFFIX,
    'surface_unary':     T1_UNARY_AFFIX,
    # copy/swap (T5 BINARY_ELISION) were parked in bin/Legacy.py
    # (2026-07-17); their surface schema is set there.
}
for _op_name, _op_schema in _OPERATOR_SURFACE_SCHEMAS.items():
    _op_cls = GRAMMAR_LAYER_CLASSES.get(_op_name)
    if _op_cls is not None:
        _op_cls.surface_schema = _op_schema


def _bind_moved_ops_singletons():
    """Bind ``Ops.<grammar_op>`` to ``_OpHandle`` instances for the grammar
    rule operator classes that moved here from Layers.py per the
    2026-05-29 grammar-file-refactor (\xa75).

    Mirrors ``Layers._bind_ops_singletons`` for the moved subset
    (negation / non / conjunction / disjunction / lift / lower / part).
    Called once at module load. The ``equal`` binding remains in
    Layers.py because EqualLayer stays there.
    """
    from Layers import _OpHandle
    bindings = (
        ('negation',    Ops._negation_kernel,    NotLayer),
        ('non',         Ops._non_kernel,         NonLayer),
        ('conjunction', Ops._conjunction_kernel, ConjunctionLayer),
        ('disjunction', Ops._disjunction_kernel, DisjunctionLayer),
        ('min', torch.minimum, MinLayer),
        ('max', torch.maximum, MaxLayer),
        ('change',        Ops._lift_kernel,        ChangeLayer),
        ('lower',       Ops._lower_kernel,       LowerLayer),
        ('part',        Ops._part_kernel,        PartLayer),
    )
    for name, kernel, cls in bindings:
        try:
            inst = cls()
        except TypeError:
            continue
        setattr(Ops, name, _OpHandle(kernel, inst))


_bind_moved_ops_singletons()


# =====================================================================
# RuleCodebook -- grammatical operation codebook (Phase 3 of the
# SubSpace.what STM refactor; see
# doc/plans/2026-05-20-subspace-what-stm-signalrouter-refactor.md).
#
# The rule codebook holds rule **identity / location**, NOT parent
# vectors. Parent vectors for reductions are computed by SyntacticLayer
# .execute on child arguments. This codebook only provides:
#   * the ``.where`` location stamped into reduced stack slots
#     (delegated to ``Grammar.where_id_for_rule``)
#   * an optional learned per-rule embedding for router scoring
#   * an optional rule identity vector for diagnostics
#
# Distinct from the WholeSpace symbol codebook (`WholeSpace
# .subspace.what`), which holds the long-term terminal symbol prototypes
# the SHIFT path quantizes against.
# =====================================================================
class RuleCodebook(nn.Module):
    """Long-term identity store for grammatical operations.

    Args:
        num_rules: number of grammar rules (R).
        embedding_dim: width of the optional per-rule scoring embedding.
            Default 0 (no learned embedding).
        grammar: optional non-owning reference to a ``Grammar`` whose
            ``where_id_for_rule`` provides the ``.where`` namespace.
            When unset the location falls back to a bare ``rule_id + 1``.
    """

    def __init__(self, num_rules, *, embedding_dim=0, grammar=None):
        """Allocate state; see class docstring."""
        super().__init__()
        self.num_rules = int(num_rules)
        # Non-owning reference so the Module graph stays cycle-free
        # (Grammar is a plain Python object, not an nn.Module, but the
        # stash-via-object.__setattr__ pattern is conservative).
        object.__setattr__(self, '_grammar', grammar)
        if embedding_dim and embedding_dim > 0:
            self.embedding = nn.Parameter(
                torch.zeros(self.num_rules, int(embedding_dim))
            )
            if self.num_rules > 0:
                nn.init.xavier_normal_(self.embedding)
        else:
            self.register_parameter('embedding', None)

    @property
    def grammar(self):
        """Read-only accessor for the bound Grammar (or None)."""
        return self._grammar

    def location(self, rule_id):
        """Return the ``.where`` location for ``rule_id``.

        Routes through ``grammar.where_id_for_rule`` when a Grammar is
        attached; otherwise uses a bare ``rule_id + 1`` fallback so
        ``RuleCodebook(num_rules=R)`` is usable in isolation.
        Returns 0 for invalid inputs (matches the spec's empty sentinel).
        """
        if rule_id is None:
            return 0
        rid = int(rule_id)
        if rid < 0:
            return 0
        if self._grammar is not None:
            return self._grammar.where_id_for_rule(rid)
        return rid + 1


# =====================================================================
# LanguageLayer -- inlined from bin/LanguageLayer.py (2026-05-11 module
# consolidation). Stage 3 (2026-05-27): promoted to the canonical
# parser; constructed directly on ``SymbolSubSpace.languageLayer``. The
# CKY chart and its ``_ensure_signal_router`` lazy bridge retired
# alongside the chart class.
# =====================================================================
def _freeze_structural_snapshot(value):
    """Copy owner metadata without retaining aliases; current structural reads stay live."""
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_freeze_structural_snapshot(item) for item in value)
    if isinstance(value, list):
        return tuple(_freeze_structural_snapshot(item) for item in value)
    return value


def _conceptual_space_capability(owner):
    """Return the grammar's narrow full-width conceptual capability.

    Do not put the actual space owner on a context: from it an operator could
    walk to SymbolSpace, taxonomy, LTM, or the model.  Its parameters are
    already owned by the dispatched layer; the only shared fact a structural
    face needs is the width of a legal full conceptual value.
    """
    space = getattr(owner, 'conceptualSpace', None)
    geometry = getattr(space, 'subspace', None) if space is not None else None
    candidates = (
        getattr(geometry, 'muxedSize', 0) if geometry is not None else 0,
        getattr(space, 'muxedSize', 0) if space is not None else 0,
        getattr(geometry, 'nDim', 0) if geometry is not None else 0,
        getattr(space, 'nDim', 0) if space is not None else 0,
    )
    width = next((int(value) for value in candidates
                  if isinstance(value, (int, np.integer)) and int(value) > 0), 0)
    if width <= 0:
        raise ValueError('structural grammar context requires conceptual-space width')
    return ConceptualSpaceCapability(width)


def _structural_face_phase(layer, operands, *, context, phase=None):
    """Validate the public structural-face boundary and return its phase.

    The contextual BIND compatibility path still receives an internal live
    slab so its configured gradient path remains intact.  It shares this
    validation helper rather than bypassing the public context contract.
    """
    if not isinstance(context, StructuralGrammarContext):
        raise TypeError('structural grammar execution requires StructuralGrammarContext')
    if any(getattr(context, name, None) is not None for name in ('ltm', 'taxonomy', 'continuation', 'expectation')):
        raise ValueError('structural context contains a forbidden capability')
    if context.phase == 'generate' and context.primed_symbols is not None:
        raise ValueError('generate context cannot read priming')
    resolved_phase = context.phase if phase is None else str(phase)
    if resolved_phase not in ('compose', 'generate'):
        raise ValueError('structural grammar phase must be compose or generate')
    if context.phase != resolved_phase:
        raise ValueError(
            f'structural grammar context phase {context.phase!r} does not match '
            f'{resolved_phase!r}')
    operands = tuple(operands)
    expected = getattr(layer, 'arity', None)
    if resolved_phase == 'compose':
        if type(expected) is int and len(operands) != expected:
            raise ValueError(
                f'structural compose expects {expected} operands, got {len(operands)}')
    elif isinstance(layer, PairOperation):
        if len(operands) != layer.signature.outputs:
            raise ValueError('pair generation takes exactly two result concepts')
    elif len(operands) != 1:
        raise ValueError('structural generate takes exactly one result concept')
    return resolved_phase, operands


def invoke_structural_face(layer, operands, *, context, phase=None):
    """Run one pure grammar face through its common capability contract.

    Legacy grammar layers retain their tensor-shaped kernels behind
    ``GrammarLayer.compose_from_grammar_context`` and
    ``.generate_from_grammar_context``.  Every new structural call reaches
    this single adapter with the owner-selected context; it has no route to
    LTM, taxonomy, a controller, or an executor.
    """
    resolved_phase, operands = _structural_face_phase(
        layer, operands, context=context, phase=phase)
    if resolved_phase == 'compose':
        call = getattr(layer, 'compose_from_grammar_context', None)
        if callable(call):
            return call(operands, context=context)
        compose = getattr(layer, 'compose', None)
        if callable(compose):
            return compose(*operands)
        # Some established unary grammar hosts (notably the membership
        # pi/sigma fold) predate ``GrammarLayer`` and expose only the normal
        # PyTorch forward/reverse pair.  Adapt that kernel *behind* this
        # owner-validated public call; do not let the caller bypass the
        # StructuralGrammarContext merely because the layer is older.
        forward = getattr(layer, 'forward', None)
        if len(operands) == 1 and callable(forward):
            return forward(operands[0])
        raise TypeError(
            'structural compose layer must provide compose_from_grammar_context, '
            'compose, or a unary forward kernel')
    call = getattr(layer, 'generate_from_grammar_context', None)
    if callable(call):
        value = call(*operands, context=context)
    else:
        generate = getattr(layer, 'generate', None)
        if callable(generate):
            value = generate(operands[0])
        else:
            reverse = getattr(layer, 'reverse', None)
            if not callable(reverse):
                raise TypeError(
                    'structural generate layer must provide '
                    'generate_from_grammar_context, generate, or a '
                    'reverse kernel')
            value = reverse(operands[0])
    return value if isinstance(value, tuple) else (value,)


class _BinaryGrammarOpAdapter(nn.Module):
    """Adapt a GrammarLayer with a `.compose(left, right)` method into a
    plain binary callable for the LanguageLayer's `OperationSelectionLayer`.

    The CKY chart calls `gl.compose(left, right)` on `[..., D]` pairs;
    `OperationSelectionLayer` calls `op(left, right)` on
    `[B, N-1, D]` pairs. The two contracts agree element-wise; this
    adapter just forwards.
    """

    def __init__(self, gl):
        """Wrap a GrammarLayer ``gl`` so it can act as a binary callable."""
        super().__init__()
        self.gl = gl

    def forward(self, left, right):
        """Forward ``(left, right)`` to the wrapped grammar layer's compose."""
        if getattr(self.gl, 'preserves_pair', False):
            return self.gl.compose(left, right)[0]
        return self.gl.compose_blocks(self.gl.compose, left, right)

    def forward_with_context(self, left, right, slab):
        """Apply an operator's optional explicit, read-only parse context."""
        compose = getattr(self.gl, "compose_with_context", None)
        if callable(compose):
            return compose(left, right, slab)
        if getattr(self.gl, 'preserves_pair', False):
            return self.gl.compose(left, right)[0]
        return self.gl.compose_blocks(self.gl.compose, left, right)

    def forward_with_grammar_context(self, left, right, slab, *, context):
        """Run a routed compose face with its formal grammar context."""
        _structural_face_phase(
            self.gl, (left, right), context=context, phase='compose')
        compose = getattr(self.gl, 'compose_with_context', None)
        if callable(compose):
            return compose(left, right, slab)
        # The base GrammarLayer adapter only delegates back to ``compose``.
        # Keep that established tensor kernel (and its selected-op gradient
        # path) intact; a layer that actually consumes a grammar context
        # overrides the base method and is routed through the public call.
        if getattr(self.gl, 'meaning_layout', None) is not None:
            return invoke_structural_face(self.gl, (left, right), context=context, phase='compose')
        if (getattr(type(self.gl), 'compose_from_grammar_context', None)
                is getattr(GrammarLayer, 'compose_from_grammar_context', None)):
            return self.forward_with_context(left, right, slab)
        return invoke_structural_face(
            self.gl, (left, right), context=context, phase='compose')


class _UnaryGrammarOpAdapter(nn.Module):
    """Give unary router candidates the same structural-face boundary."""

    def __init__(self, gl):
        super().__init__()
        self.gl = gl

    @property
    def nInput(self):
        return int(getattr(self.gl, 'nInput', 0) or 0)

    @property
    def nOutput(self):
        return int(getattr(self.gl, 'nOutput', 0) or 0)

    @property
    def arity(self):
        return int(getattr(self.gl, 'arity', 1) or 1)

    def forward(self, value):
        return self.gl.compose_blocks(self.gl.compose, value)

    def forward_with_grammar_context(self, value, *, context):
        _structural_face_phase(
            self.gl, (value,), context=context, phase='compose')
        if getattr(self.gl, 'meaning_layout', None) is not None:
            return invoke_structural_face(self.gl, (value,), context=context, phase='compose')
        if (getattr(type(self.gl), 'compose_from_grammar_context', None)
                is getattr(GrammarLayer, 'compose_from_grammar_context', None)):
            return self.forward(value)
        return invoke_structural_face(
            self.gl, (value,), context=context, phase='compose')


def sentence_anchor_mask(word_subspace, B, device=None):
    """Existing closed-class anchor evidence, with tensor-only live PID reads."""
    owner = getattr(word_subspace, 'conceptualSpace', None)
    anchors = getattr(owner, '_anchored_pids', None) or {}
    anchored = torch.zeros(B, dtype=torch.bool, device=device)
    ps = getattr(word_subspace, 'perceptualSpace', None)
    current = getattr(ps, '_forward_input', None)
    pids = current.get('indices') if isinstance(current, dict) else None
    if anchors and torch.is_tensor(pids) and pids.dim() >= 2 and pids.shape[0] == B:
        known = torch.tensor(tuple(anchors), dtype=pids.dtype, device=pids.device)
        anchored = anchored | torch.isin(pids, known).reshape(B, -1).any(-1).to(device=device)
    return anchored


def sentence_relative_mask(word_subspace, B, device=None):
    """Per-row ``[B]`` bool: True where the current sentence is a RELATIVE
    truth, read from the final sentence's selected operation trace. Explicit
    grammar plans remain readable when no operation trace is staged. Shared
    with the reducer. An actual clause state takes priority; incomplete
    role-plan evidence retains the existing conservative anchor check.
    """
    false_mask = torch.zeros(B, dtype=torch.bool, device=device)
    if word_subspace is None:
        return false_mask
    stm = getattr(getattr(word_subspace, 'conceptualSpace', None), 'stm', None)
    state = getattr(stm, '_clause_state', None)
    if torch.is_tensor(state) and state.shape[0] == B:
        from ClauseScope import ClauseScope
        return (ClauseScope.slots(state, stm._depth) == 3).to(device=device)
    trace = getattr(word_subspace, 'reconstruction_stack', None)
    ids = getattr(trace, '_choice_rule_ids', None)
    valid = getattr(trace, '_choice_mask', None)
    owners = getattr(trace, '_choice_sentence_ids', None)
    last = getattr(trace, '_last_sentence_id', None)
    relative_ids = getattr(trace, '_relative_rule_ids', None)
    if (torch.is_tensor(ids) and ids.shape[0] == B and torch.is_tensor(valid)
            and torch.is_tensor(owners) and owners.shape == ids.shape
            and torch.is_tensor(last) and torch.is_tensor(relative_ids)):
        selected = (ids[..., None] == relative_ids.to(ids.device)).any(-1)
        scoped = valid & (owners == last)
        return (selected & scoped).any(-1) & sentence_anchor_mask(word_subspace, B, device=device)
    current_rules = getattr(word_subspace, 'current_rules', None)
    if not current_rules:
        return false_mask
    if not TheGrammar._relative_rule_id_set():
        return false_mask

    def _row_is_relative(rule_ids):
        for rid in (rule_ids or ()):
            if TheGrammar.is_relative_rule(rid):
                return True
        return False

    def _mask_for(s_rules):
        if not s_rules:
            return false_mask
        try:
            n_outer = len(s_rules)
        except TypeError:
            return false_mask
        if n_outer > 0 and not isinstance(s_rules[0], (list, tuple)):
            shared = _row_is_relative(s_rules)
            return torch.full((B,), bool(shared), dtype=torch.bool,
                              device=device)
        if n_outer == B:
            flags = [_row_is_relative(row) for row in s_rules]
            return torch.tensor(flags, dtype=torch.bool, device=device)
        if n_outer == 1:
            shared = _row_is_relative(s_rules[0])
            return torch.full((B,), bool(shared), dtype=torch.bool,
                              device=device)
        return false_mask

    mask = false_mask
    if 'SS' in current_rules:
        mask = mask | _mask_for(current_rules['SS'])
    if 'CS' in current_rules:
        mask = mask | (_mask_for(current_rules['CS']) & sentence_anchor_mask(word_subspace, B, device=device))
    return mask


def sentence_row_slots(relative):
    """An absolute sentence fuses to one event; a relative keeps S REL S."""
    return torch.where(relative, 3, 1)


class LanguageLayer(Layer):
    """Compose parser with one shared selector for every arity and location.

    ``compose`` returns the exploit rule sequence. The same operation layer
    serves the serial two-slot STM window; supplied stack actions remain
    available for replay through ``forward`` and ``reverse``.
    """

    def __init__(self, n_input, n_output, *, hidden_dim, feature_dim,
                 max_depth, temperature=0.0):
        super().__init__(int(n_input), int(n_output))
        self.n_input, self.n_output = int(n_input), int(n_output)
        self.hidden_dim, self.feature_dim = int(hidden_dim), int(feature_dim)
        self.max_depth, self.temperature = int(max_depth), float(temperature)
        self.subsymbolic_order = 1
        self.operation_layer = None
        self._operation_specs = {}
        self._unary_rule_ids, self._binary_rule_ids = {}, {}
        self._last_input = self._last_output = None
        self._last_space_role_routings = {}
        self._last_rules = {}

    def _attach_ops(self, arity, ops, rule_ids, op_names, op_space_roles, space_role):
        ops = tuple(ops)
        for op in ops:
            implementation = getattr(op, 'gl', op)
            if isinstance(implementation, SynthesizeLayer):
                implementation.configure_identity_domain()
        rule_ids = list(range(len(ops))) if rule_ids is None else list(map(int, rule_ids))
        if len(rule_ids) != len(ops):
            raise ValueError("one rule id is required for each compose operator")
        role = str(space_role)
        self._operation_specs[(role, arity)] = (ops, rule_ids, op_names, op_space_roles)
        (self._binary_rule_ids if arity == 2 else self._unary_rule_ids)[role] = rule_ids
        tables = {1: ([], [], [], [], []), 2: ([], [], [], [], [])}
        for (owner, a), (operations, ids, names, roles) in sorted(self._operation_specs.items()):
            table = tables[a]
            table[0].extend(operations); table[1].extend(ids)
            table[2].extend(names or [None] * len(operations))
            table[3].extend(roles or [owner] * len(operations))
            table[4].extend([owner] * len(operations))
        binary, unary = tables[2], tables[1]
        from FragmentRead import kinds
        rules = tuple(TheGrammar.rules_upward)
        self.operation_layer = OperationSelectionLayer(
            d_model=self.feature_dim, ops=binary[0], unary_ops=unary[0],
            op_names=binary[2], unary_names=unary[2], op_space_roles=binary[3],
            temperature=self.temperature,
            fragments=kinds(rules[i] for i in (*binary[1], *unary[1]) if 0 <= i < len(rules)))
        self.binary_rule_ids, self.unary_rule_ids = binary[1], unary[1]
        self.binary_roles, self.unary_roles = binary[4], unary[4]



    def attach_unary_ops(self, *, ops, rule_ids=None, op_names=None,
                         op_space_roles=None, space_role="SS"):
        """Add unary candidates to the same global operation layer."""
        self._attach_ops(1, ops, rule_ids, op_names, op_space_roles, space_role)


    def attach_layer_ops(self, *, ops, rule_ids=None, op_names=None,
                         op_space_roles=None, space_role="SS"):
        """Add binary candidates to the same global operation layer."""
        self._attach_ops(2, ops, rule_ids, op_names, op_space_roles, space_role)


    def compose(self, data, word_space, subspace=None, grammar_context=None):
        """Select one operation each round and publish the program."""
        if self.operation_layer is None:
            raise RuntimeError("LanguageLayer.compose needs attach_layer_ops or attach_unary_ops")
        # The row contract is one absolute slot or three relative slots.
        slots = sentence_row_slots(sentence_relative_mask(word_space, data.shape[0], device=data.device))
        budget = max(1, self.max_depth, 2 * data.shape[1])
        derivation = self.operation_layer.derive(
            data, slots=slots, rounds=budget,
            greedy=not self.training,
            what_ctx=getattr(self, '_what_context', None), grammar_context=grammar_context)
        self._last_derivation = derivation
        traces = derivation['traces']
        roles = sorted(set(self.binary_roles + self.unary_roles))
        rules = {role: [[] for _ in range(data.shape[0])] for role in roles}
        for route in traces:
            rows = torch.stack((route['kind'], route['op'], route['valid'].long()), -1).detach().cpu().tolist()
            for b, (kind, op, valid) in enumerate(rows):
                if valid and kind in (1, 2, 3):
                    ids, owners = ((self.binary_rule_ids, self.binary_roles) if kind in (1, 3)
                                   else (self.unary_rule_ids, self.unary_roles))
                    rules[owners[op]][b].append(ids[op])
        self._last_input = data
        self._last_root_state = derivation['value'][:, :1]
        self._last_output = self._last_root_state.expand(-1, data.shape[1], -1).contiguous()
        # These are this trial's transient reconstruction/feedback carriers.
        # runBatch keeps the lower-loss trial's carriers after both train.
        complete = derivation['complete'].detach().tolist()
        self._last_rules = {role: [row if complete[b] else [] for b, row in enumerate(rows)]
                            for role, rows in rules.items()}
        self._last_space_role_routings = {'operations': {'rounds': traces}}
        return self._last_rules






    def generate(self, target, word_space, subspace=None, grammar_context=None):
        """Reverse-pass mirror: emit the compose-order rule list reversed.

        If compose has not yet been called for ``target``, run it now.
        Space-role order is reversed (innermost first) and each row's rule
        sequence is reversed so the inverse pass pops last-applied first.
        """
        if self.operation_layer is None:
            raise RuntimeError(
                "LanguageLayer.generate called before attach_layer_ops() / "
                "attach_unary_ops().")
        if grammar_context is not None and grammar_context.phase != 'generate':
            raise ValueError('LanguageLayer.generate requires a generate context')
        if not self._last_space_role_routings:
            # This legacy route recovery selects a structural program; it is
            # not output realization and must never expose ``target`` as the
            # generate face's word stream.  The owner will later execute the
            # selected inverse with its output-owned generate context.
            self.compose(target, word_space, subspace=subspace)
        # Generate emits the compose-order list reversed per row, so that
        # the inverse pass pops the last-applied rule first. Space-role order is
        # also reversed (innermost first).
        compose_rules = self._compose_rules_from_routings()
        all_space_roles = sorted(compose_rules.keys(), reverse=True)
        return {space_role: [row[::-1] for row in compose_rules[space_role]]
                for space_role in all_space_roles}

    def _compose_rules_from_routings(self):
        return self._last_rules


    # -- backwards-compat shims for diagnostics / older tests -----------
    @property
    def _last_routing(self):
        traces = self._last_space_role_routings.get('operations', {}).get('rounds', [])
        return traces[-1] if traces else None


    @property
    def _last_hard_slab(self):
        return self._last_output

    @property
    def _last_soft_slab(self):
        return self._last_output

    # -- Phase 4 stack-rewrite path -------------------------------------
    #
    # See doc/plans/2026-05-20-subspace-what-stm-signalrouter-refactor.md
    # §"Phase 4: LanguageLayer Stack Rewrite Path". These methods operate
    # on a stack-mode SubSpace whose ``.what`` IS the live STM:
    #
    #     subspace.what:       [B, K, D] payloads
    #     subspace.where:      [B, K, W] codebook locations
    #     subspace.activation: [B, K]    occupancy mask (1=live, 0=empty)
    #
    # Existing ``compose`` / ``generate`` paths above remain intact for
    # the chart-router compatibility surface; ``shift`` / ``reduce`` /
    # ``forward_stack`` are the new path.
    #
    # First-patch design choices (per the plan's "Implementation Notes
    # For Claude"):
    #   * Hard SHIFT/REDUCE actions are explicit replay inputs.
    #   * Per-row occupancy reads use a small eager bridge (occ.sum
    #     along K). This is the documented "small eager bridge" the
    #     plan permits for a first correctness patch.
    #   * Gradient flow: parent.what flows through the cloned-then-
    #     scatter write into subspace.what, then back through the
    #     SyntacticLayer.execute call to left/right child payloads and
    #     to the op's parameters.

    @staticmethod
    def _stack_n_live(subspace):
        """Per-row count of live stack slots (``activation > 0``)."""
        occ = subspace.materialize(mode="activation")
        if occ is None:
            raise RuntimeError(
                "LanguageLayer stack-mode: subspace.activation is None; "
                "set_activation([B, K]) must be called before SHIFT/REDUCE"
            )
        if occ.ndim != 2:
            raise ValueError(
                f"LanguageLayer stack-mode: activation must be [B, K], "
                f"got shape {tuple(occ.shape)}"
            )
        return (occ.abs() > 0).long().sum(dim=-1)              # [B]

    @staticmethod
    def _encode_where(where_buf, where_id):
        """Encode a scalar location into a single-slot ``.where`` vector.

        First-patch convention: stamp the integer into element [0] of
        the W-wide row; remaining elements are zero. The plan's
        encode/decode helpers can later swap this for a proper sin/cos
        encoding without changing the namespace semantics.
        """
        W = where_buf.shape[-1]
        vec = where_buf.new_zeros(W)
        if W >= 1:
            vec[0] = float(where_id)
        return vec

    def shift(self, subspace, terminal_what, where_id):
        """Push a terminal payload into the next empty stack slot.

        Mutates ``subspace.what`` / ``.where`` / ``.activation`` in
        place (via setters; the underlying Basis tensors are replaced).
        Returns the same subspace for fluent call chains.

        Args:
            subspace: stack-mode SubSpace.
            terminal_what: ``[B, D]`` payload (the snap of a continuous
                concept against the terminal symbol codebook).
            where_id: scalar int location in the stack ``.where``
                namespace (typically ``grammar.where_id_for_symbol(s)``).

        Raises:
            RuntimeError: if any batch row's stack is already full
                (no empty slot to receive the terminal).
        """
        what = subspace.materialize(mode="what")
        where = subspace.materialize(mode="where")
        if what is None or what.ndim != 3:
            raise ValueError(
                f"LanguageLayer.shift: subspace.what must be [B, K, D], "
                f"got shape {None if what is None else tuple(what.shape)}"
            )
        if where is None or where.ndim != 3:
            raise ValueError(
                f"LanguageLayer.shift: subspace.where must be [B, K, W], "
                f"got shape {None if where is None else tuple(where.shape)}"
            )
        B, K, D = what.shape
        if terminal_what.shape != (B, D):
            raise ValueError(
                f"LanguageLayer.shift: terminal_what shape {tuple(terminal_what.shape)} "
                f"!= ({B}, {D})"
            )
        n_live = self._stack_n_live(subspace)                  # [B]
        if (n_live >= K).any():
            raise RuntimeError(
                f"LanguageLayer.shift: stack full (K={K}); per-row n_live="
                f"{n_live.tolist()}"
            )
        next_empty = n_live                                    # [B] -- push index
        arange_B = torch.arange(B, device=what.device)

        # Clone-then-scatter preserves gradient flow back through the
        # untouched slots (autograd path: each row's other slots are
        # functions of the prior `what` tensor) AND through the new
        # `terminal_what` (the scatter writes it into slot `next_empty`).
        what_new = what.clone()
        what_new[arange_B, next_empty, :] = terminal_what

        where_new = where.clone()
        where_vec = self._encode_where(where, where_id)        # [W]
        where_new[arange_B, next_empty, :] = where_vec

        # Activation: stack-mode occupancy is a scalar 1.0 per live slot.
        occ = subspace.materialize(mode="activation")
        occ_new = occ.clone()
        occ_new[arange_B, next_empty] = 1.0

        subspace.set_what(what_new)
        subspace.set_where(where_new)
        subspace.set_activation(occ_new)
        return subspace

    def reduce(self, subspace, syntactic_layer, rule_id,
               *, rule_codebook=None, where_id=None):
        """Reduce the top two live stack slots with the given grammar rule.

        Implements the plan's hard REDUCE pseudo-code:

            parent = syntactic_layer.execute(rule_id, left, right)
            what[:, i, :] = parent      # surviving slot
            where[:, i, :] = rule_where
            occ[:, i] = 1
            what[:, j, :] = 0           # consumed slot
            where[:, j, :] = 0
            occ[:, j] = 0

        where ``i = n_live - 2`` (left, survives) and
              ``j = n_live - 1`` (right, consumed).

        Args:
            subspace: stack-mode SubSpace.
            syntactic_layer: per-space_role SyntacticLayer with ``execute``
                (Phase 2). Computes parent.what from child payloads.
            rule_id: grammar rule id (must be arity 2 for top-2 reduce).
            rule_codebook: optional RuleCodebook providing the .where
                stamp via ``rule_codebook.location(rule_id)``. Either
                ``rule_codebook`` or ``where_id`` must be supplied.
            where_id: explicit ``.where`` location override. Wins when
                both are provided.

        Raises:
            RuntimeError: if any batch row has fewer than 2 live slots.
            ValueError: when neither rule_codebook nor where_id supply
                the rule's .where location.
        """
        if where_id is None and rule_codebook is None:
            raise ValueError(
                "LanguageLayer.reduce: provide either `rule_codebook` "
                "(preferred) or `where_id` (override)"
            )
        if where_id is None:
            where_id = rule_codebook.location(rule_id)

        what = subspace.materialize(mode="what")
        where = subspace.materialize(mode="where")
        n_live = self._stack_n_live(subspace)                  # [B]
        if (n_live < 2).any():
            raise RuntimeError(
                f"LanguageLayer.reduce: stack underflow (need >=2 live "
                f"slots); per-row n_live={n_live.tolist()}"
            )
        B, K, D = what.shape
        arange_B = torch.arange(B, device=what.device)
        i_slot = n_live - 2                                    # [B] survives
        j_slot = n_live - 1                                    # [B] consumed

        # CS-space_role ops operate on the muxed event [what | where | when] so
        # LIFT/LOWER can alter the .when span and PREPOSITION can modify the
        # .where (spec Section 5 / 6.4). The WS-space_role stack route stays
        # content-only (WS carries no where/when). Space-role comes off the
        # per-space_role syntactic layer.
        # Only event-aware ops (LIFT / LOWER / PREPOSITION) receive the muxed
        # event; content-only CS-space_role ops (intersection / union / ...) keep the
        # .what operand so their content-sized folds are unaffected.
        is_c_space_role = str(getattr(syntactic_layer, 'space_role', '')) == 'CS'
        _op = None
        if is_c_space_role:
            _mname = TheGrammar.method_name(int(rule_id))
            _op = syntactic_layer._by_name.get(_mname) if _mname else None
        _event_op = bool(getattr(_op, 'event_aware', False))
        when = subspace.materialize(mode="when") if _event_op else None
        use_event = (_event_op and when is not None
                     and when.ndim == 3 and when.shape[-1] > 0)
        if use_event:
            def _ev(slot):
                return torch.cat([what[arange_B, slot, :],
                                  where[arange_B, slot, :],
                                  when[arange_B, slot, :]], dim=-1)
            parent = syntactic_layer.execute(int(rule_id), _ev(i_slot), _ev(j_slot))
            p_what, p_where, p_when = _split_event(
                parent, what.shape[-1], when_width=when.shape[-1])
        else:
            left  = what[arange_B, i_slot, :]                  # [B, D]
            right = what[arange_B, j_slot, :]                  # [B, D]
            parent = syntactic_layer.execute(int(rule_id), left, right)  # [B, D]
            p_what, p_where, p_when = parent, None, None

        what_new = what.clone()
        what_new[arange_B, i_slot, :] = p_what
        what_new[arange_B, j_slot, :] = 0.0

        where_new = where.clone()
        if p_where is not None:
            # Op-modified .where (e.g. PREPOSITION) wins over the rule stamp.
            where_new[arange_B, i_slot, :] = p_where
        else:
            where_vec = self._encode_where(where, where_id)    # [W]
            where_new[arange_B, i_slot, :] = where_vec
        where_new[arange_B, j_slot, :] = 0.0

        occ = subspace.materialize(mode="activation")
        occ_new = occ.clone()
        occ_new[arange_B, i_slot] = 1.0
        occ_new[arange_B, j_slot] = 0.0

        subspace.set_what(what_new)
        subspace.set_where(where_new)
        if p_when is not None and when is not None:
            when_new = when.clone()
            when_new[arange_B, i_slot, :] = p_when             # op-altered .when
            when_new[arange_B, j_slot, :] = 0.0
            subspace.set_when(when_new)
        subspace.set_activation(occ_new)
        return subspace


    def unreduce(self, subspace, syntactic_layer, *,
                 grammar=None, rule_codebook=None):
        """Inverse of ``reduce``: split the top live slot via ``layer.reverse``.

        Phase 7 of the SubSpace.what STM refactor (see plan §"Reverse
        And Reconstruction"). Decodes the top live slot's ``.where`` to
        find which rule produced the parent, then calls that rule
        layer's ``reverse`` on the parent payload to recover children
        and writes them back into the stack.

        The identity/pass-through stub sanction is REVOKED (2026-07-04
        serial-derivation plan, Task 1): a rule that cannot run a
        FAITHFUL reverse raises ``NotImplementedError`` naming the rule
        (the Gate-S1 inventory row) instead of fabricating
        ``(parent, parent)`` children. Rules with real inverses (or the
        basis recommender) are untouched.

        No-op when the top slot is empty or stamped as a terminal --
        terminals are leaves on this path; their reverse is the
        codebook unsnap (Phase 8+ work).

        Args:
            subspace: stack-mode SubSpace (mutated in place).
            syntactic_layer: per-space_role SyntacticLayer; provides the
                host layer for the decoded rule via ``_by_name``.
            grammar: Grammar for ``decode_where``. Required when
                ``rule_codebook`` is not supplied (or its grammar is
                None).
            rule_codebook: optional RuleCodebook with an attached
                Grammar; falls back to ``grammar`` when None.

        Raises:
            RuntimeError: on stack underflow (no live slots) or
                overflow (no room for the new right-child slot).
            KeyError: when the decoded rule is not registered on the
                SyntacticLayer's ``_by_name`` table.
        """
        # Resolve the Grammar used for .where decoding.
        if grammar is None and rule_codebook is not None:
            grammar = rule_codebook.grammar
        if grammar is None:
            raise ValueError(
                "LanguageLayer.unreduce: provide `grammar` or a "
                "`rule_codebook` with an attached Grammar"
            )

        what = subspace.materialize(mode="what")
        where = subspace.materialize(mode="where")
        n_live = self._stack_n_live(subspace)                  # [B]
        if (n_live < 1).any():
            raise RuntimeError(
                f"LanguageLayer.unreduce: stack underflow (no live "
                f"slots); per-row n_live={n_live.tolist()}"
            )
        B, K, D = what.shape
        if (n_live >= K).any():
            raise RuntimeError(
                f"LanguageLayer.unreduce: stack overflow (K={K}); "
                f"unreduce needs an empty slot to the right of the "
                f"top. Per-row n_live={n_live.tolist()}"
            )
        arange_B = torch.arange(B, device=what.device)
        top_slot = n_live - 1                                  # [B]

        # Decode .where to find the rule. First-patch convention:
        # batch-row-0's slot is canonical; per-row decoding is a
        # follow-up. The where carrier is float; decode_where rounds.
        top_where_b0 = where[0, int(top_slot[0].item()), 0]
        kind, decoded_id = grammar.decode_where(top_where_b0)

        if kind != 'rule':
            # Empty or terminal -- no reverse on this path.
            return subspace

        rule_id = int(decoded_id)
        method_name = grammar.method_name(rule_id)
        owner = getattr(syntactic_layer, '_word_space', None)
        generation = getattr(owner, '_generation_space', None)
        # Output may dispatch only its declared catalogue. Reconstruction
        # replays the recorded compose rule, using the same numerical owner.
        layer = (generation.resolve_generation_op(syntactic_layer.space_role, method_name)
                 if generation is not None and generation._generation_active
                 else syntactic_layer._by_name.get(method_name))
        if layer is None:
            # Post-2026-05-29 grammar-file-refactor (\xa75): rule's class
            # space_role may differ from this syntactic_layer's space_role (e.g.
            # intersection lives in IntersectionLayer with space_role='CS', so it
            # binds on ConceptualSpace's syntactic layer rather than the
            # WholeSpace one). Fall back to a fresh GRAMMAR_LAYER_CLASSES
            # instance so the dispatch path still completes; the identity-
            # stub reverse logic below will run on it.
            cls = GRAMMAR_LAYER_CLASSES.get(method_name)
            if cls is not None:
                try:
                    layer = cls()
                except TypeError:
                    layer = None
        if layer is None:
            raise KeyError(
                f"LanguageLayer.unreduce: space_role={syntactic_layer.space_role!r} "
                f"has no host layer for rule_id={rule_id} "
                f"(method_name={method_name!r}). Registered rules: "
                f"{sorted(syntactic_layer._by_name.keys())}"
            )
        arity = int(getattr(layer, 'arity', 2))

        parent = what[arange_B, top_slot, :]                   # [B, D]

        # 2026-07-04 serial plan Task 1: the identity-stub fallback is
        # REVOKED. A rule that cannot run a faithful reverse raises the
        # Gate-S1 inventory error (write a real reverse or remove the
        # rule); nothing on this path fabricates (parent[, parent]).
        def _no_inverse(why):
            raiser = getattr(layer, 'raise_no_inverse', None)
            if raiser is not None:
                raiser(why)
            raise NotImplementedError(
                f"unreduce: rule {method_name!r} has no faithful "
                f"reverse [{why}] -- write a real reverse() or remove "
                f"the rule from the grammar.")

        # 2026-05-29: pass the space_role-local Basis (codebook) as an
        # explicit arg so binary reverses (UnionLayer /
        # IntersectionLayer) can use the mereology-guided recommender
        # (``Ops.unionReverse`` / ``Ops.intersectionReverse``)
        # to recover an actual operand pair instead of returning the
        # lossy ``(parent, parent)`` pseudo-inverse. The layer's
        # ``reverse`` accepts ``basis`` as a keyword and falls back to
        # ``(parent, parent)`` when ``basis`` is None or has no W.
        # Passing the Basis (rather than its W tensor) keeps the door
        # open for richer codebook methods on reverse without changing
        # the call site.
        space_role_basis = getattr(subspace, 'what', None)

        reverse_kwargs = {}

        # Reverse only when a FAITHFUL inverse is available. Two ways an op
        # opts out: (1) it declares ``reverse_dispatchable = False`` because
        # no inverse exists at all (a lossy op, e.g. ModifierLayer); (2) it
        # declares ``reverse_required_kwargs`` naming operands the reverse
        # path could not recover (VerbLayer needs ``verb_what``). Either way
        # the rule RAISES the inventory error (fabricating a split would
        # corrupt the reconstruction -- and hiding that fact is worse).
        _required = getattr(layer, 'reverse_required_kwargs', ())
        _missing = [k for k in _required if k not in reverse_kwargs]
        if not getattr(layer, 'reverse_dispatchable', True):
            _no_inverse("reverse_dispatchable=False")
        if arity == 2 and getattr(layer, 'meaning_layout', None) is not None:
            bank = _active_basis_prototypes(space_role_basis)
            if bank is None:
                _no_inverse('a meaning fold requires the symbol bank')
            if bank.ndim == 2:
                bank = bank[None].expand(parent.shape[0], -1, -1)
            left, right, available = LanguageSpace._bounded_binary_reconstruction(layer, parent,
                torch.zeros_like(parent), torch.ones(len(parent), dtype=torch.bool, device=parent.device),
                torch.zeros(len(parent), dtype=torch.bool, device=parent.device), bank,
                torch.ones(bank.shape[:2], dtype=torch.bool, device=parent.device), 16)
            torch._assert_async(available.all(), 'a meaning fold has no admissible symbol pair')
            child = left, right
        else:
            if _missing:
                _no_inverse(f"reverse needs operands this path cannot "
                            f"recover: {_missing}")
            try:
                child = layer.reverse(parent, basis=space_role_basis,
                                      **reverse_kwargs)
            except TypeError:
                # Legacy unary reverses may not accept a basis keyword.
                child = layer.reverse(parent)
        if arity == 2 and (not isinstance(child, tuple)
                            or len(child) != 2):
            _no_inverse(f"reverse returned "
                        f"{type(child).__name__}, not the (left, right) "
                        f"pair arity 2 demands")

        what_new = what.clone()
        where_new = where.clone()
        occ = subspace.materialize(mode="activation")
        occ_new = occ.clone()

        if arity == 1:
            # Reverse returned a single tensor; write back into the
            # top slot and leave occupancy / where unchanged for the
            # other slots. (Arity-1 reduce is not yet a primitive --
            # this branch is forward-looking.)
            if isinstance(child, tuple):
                # Some arity-1 reverses return single-tuple wrappings.
                child = child[0]
            what_new[arange_B, top_slot, :] = child
            # Where stays as the rule stamp; downstream callers can
            # re-decode if they want to track depth.
        else:
            # Arity-2: child is (left, right). Write left into the
            # top slot and right into the next-empty slot (top + 1).
            if not isinstance(child, tuple) or len(child) != 2:
                raise TypeError(
                    f"LanguageLayer.unreduce: arity-2 layer "
                    f"{method_name!r}.reverse(parent) must return "
                    f"(left, right); got {type(child).__name__}"
                )
            left, right = child
            new_slot = top_slot + 1                            # [B]
            what_new[arange_B, top_slot, :] = left
            what_new[arange_B, new_slot, :] = right

            # Children's .where is unknown without history -- clear it
            # to the empty sentinel (the plan permits identity-stub
            # behavior for reverse). Phase 8+ can carry an in-band
            # provenance trail if needed.
            where_new[arange_B, top_slot, :] = 0.0
            where_new[arange_B, new_slot, :] = 0.0
            occ_new[arange_B, new_slot] = 1.0
            # Top slot was already occupied; activation[top_slot] stays
            # at 1.0.

        subspace.set_what(what_new)
        subspace.set_where(where_new)
        subspace.set_activation(occ_new)
        return subspace

    def reverse_stack(self, subspace, syntactic_layer, *,
                      grammar=None, rule_codebook=None, max_steps=None):
        """Repeatedly ``unreduce`` until only terminal / empty slots
        remain (or ``max_steps`` is reached).

        Inverse-orchestrator counterpart to ``forward_stack``. Each
        step examines the top live slot's ``.where``; if it decodes
        to a rule, unreduce; otherwise we are done. ``max_steps``
        bounds the loop (defaults to ``K-1`` reductions worth).

        Returns the same subspace after unwinding.
        """
        if grammar is None and rule_codebook is not None:
            grammar = rule_codebook.grammar
        if grammar is None:
            raise ValueError(
                "LanguageLayer.reverse_stack: provide `grammar` or a "
                "`rule_codebook` with an attached Grammar"
            )
        what = subspace.materialize(mode="what")
        K = what.shape[1]
        budget = (K - 1) if max_steps is None else int(max_steps)
        for _ in range(budget):
            where = subspace.materialize(mode="where")
            n_live = self._stack_n_live(subspace)
            if int(n_live[0].item()) < 1:
                break
            top = int(n_live[0].item()) - 1
            top_where = where[0, top, 0]
            kind, _id = grammar.decode_where(top_where)
            if kind != 'rule':
                break
            self.unreduce(subspace, syntactic_layer,
                          grammar=grammar, rule_codebook=rule_codebook)
        return subspace

    def forward_stack(self, subspace, syntactic_layer, *,
                      actions, rule_codebook=None, grammar=None):
        """Run a sequence of hard SHIFT / REDUCE actions on a stack-mode subspace.

        First-patch orchestrator: takes an explicit ``actions`` list.
        Production routing belongs to OperationSelectionLayer. This replay
        contract is that the actions, regardless
        of how they are produced, rewrite ``subspace.what / .where /
        .activation`` correctly.

        Action format:
            ('shift', terminal_what: Tensor [B, D], where_id: int)
            ('reduce', rule_id: int)

        Args:
            subspace: stack-mode SubSpace (mutated in place).
            syntactic_layer: per-space_role SyntacticLayer for REDUCE.
            actions: iterable of (kind, ...) tuples.
            rule_codebook: optional, used to resolve rule .where ids
                for REDUCE actions. Falls back to ``grammar`` when
                None.
            grammar: optional Grammar, used as a secondary fallback
                for ``where_id_for_rule`` when no rule_codebook is
                provided.

        Returns:
            The same subspace.
        """
        for step, action in enumerate(actions):
            if not action:
                continue
            kind = action[0]
            if kind == 'shift':
                if len(action) != 3:
                    raise ValueError(
                        f"forward_stack step {step}: shift expects "
                        f"(kind, terminal_what, where_id); got {action!r}"
                    )
                _, terminal_what, where_id = action
                self.shift(subspace, terminal_what, where_id)
            elif kind == 'reduce':
                if len(action) != 2:
                    raise ValueError(
                        f"forward_stack step {step}: reduce expects "
                        f"(kind, rule_id); got {action!r}"
                    )
                _, rule_id = action
                where_id = None
                rc = rule_codebook
                if rc is None and grammar is not None:
                    where_id = grammar.where_id_for_rule(int(rule_id))
                self.reduce(subspace, syntactic_layer, rule_id,
                            rule_codebook=rc, where_id=where_id)
            else:
                raise ValueError(
                    f"forward_stack step {step}: unknown action kind "
                    f"{kind!r}; expected 'shift' or 'reduce'"
                )
        return subspace

    # -- Canonical Layer-style entry points ----------------------------
    #
    # Mirrors the plan's "target call shape" (§"LanguageLayer Refactor"):
    #
    #     subspace = self.languageLayer.forward(
    #         subspace=subspace, syntactic_layer=...,
    #         grammar=..., terminal_codebook=...,
    #         rule_codebook=...,
    #     )
    #
    # ``forward`` wraps ``forward_stack``; ``reverse`` wraps
    # ``reverse_stack``. The wrappers exist so callers can treat
    # LanguageLayer like any other Layer subclass (``languageLayer
    # .forward(...) / .reverse(...)``) instead of having to know about
    # the lower-level shift/reduce/unreduce primitives.

    def forward(self, subspace, syntactic_layer, *,
                grammar=None, rule_codebook=None,
                terminal_codebook=None, actions=None):
        """Canonical forward entry: dispatch the stack-rewrite path.

        Args mirror the plan's target call shape. The router needs an
        explicit ``actions`` list for the first-patch implementation;
        a learned SHIFT-vs-REDUCE scorer that produces actions from
        ``terminal_codebook`` + ``rule_codebook`` is Phase 8+ work.

        Args:
            subspace: stack-mode SubSpace (mutated in place).
            syntactic_layer: per-space_role SyntacticLayer with ``execute``.
            grammar: Grammar (used for rule .where decoding when
                ``rule_codebook`` is omitted).
            rule_codebook: optional RuleCodebook for rule .where
                stamping.
            terminal_codebook: accepted for plan-API symmetry but
                NOT consumed yet -- the terminal snap currently
                lives in ``WholeSpace._stack_route_forward`` as
                the eager bridge; future phases can move it here.
            actions: explicit ``[('shift', payload, where_id), ...]``
                action list. Required until a learned policy is wired.

        Raises:
            NotImplementedError: when ``actions`` is None (no learned
                scorer yet). The error message points to the lower-
                level shift/reduce primitives for the explicit path.
        """
        # ``terminal_codebook`` is part of the plan's target signature
        # but the stack-rewrite path's snap stays in WholeSpace for
        # now (first-patch eager bridge). Accepting + ignoring keeps
        # the API stable so future phases can move the snap here.
        del terminal_codebook
        if actions is None:
            raise NotImplementedError(
                "LanguageLayer.forward without explicit `actions` "
                "requires a learned SHIFT/REDUCE scorer (Phase 8+). "
                "Either pass actions=[('shift', payload, where_id), "
                "('reduce', rule_id), ...] explicitly, or call the "
                "shift()/reduce() primitives directly."
            )
        return self.forward_stack(
            subspace, syntactic_layer,
            actions=actions,
            rule_codebook=rule_codebook,
            grammar=grammar,
        )

    def reverse(self, subspace, syntactic_layer, *,
                grammar=None, rule_codebook=None, max_steps=None):
        """Canonical reverse entry: unwind the stack via reverse_stack.

        Args:
            subspace: stack-mode SubSpace (mutated in place).
            syntactic_layer: per-space_role SyntacticLayer (provides
                ``_by_name`` for rule layer lookup).
            grammar: Grammar for ``.where`` decoding. Required when
                ``rule_codebook`` is None.
            rule_codebook: optional RuleCodebook with an attached
                Grammar; falls back to ``grammar`` when None.
            max_steps: bound on the unwind loop; defaults to ``K - 1``.

        Note: under the identity-stub contract (lossy ops like
        ConjunctionLayer where ``reverse(parent) == (parent, parent)``)
        the unwind only goes one level deep -- the children's .where
        is cleared by ``unreduce`` so reverse_stack sees an empty
        top and halts. Full multi-level unwinding requires a
        provenance trail (Phase 8+).
        """
        return self.reverse_stack(
            subspace, syntactic_layer,
            grammar=grammar,
            rule_codebook=rule_codebook,
            max_steps=max_steps,
        )


def _masked_softmax_lastdim(scores: torch.Tensor) -> torch.Tensor:
    """Softmax over the last dim that is NaN-safe for fully-masked rows.

    Standard ``F.softmax`` returns NaN for a row that is entirely
    ``-inf`` (every entry masked out). Here such a row is a
    structurally-impossible action whose action-level marginal is
    already 0, so the per-op posterior is multiplied by 0 downstream --
    any finite value is correct. This returns a 0 posterior on
    fully-dead rows and the ordinary softmax elsewhere, keeping the op
    posterior finite without altering the live (non-dead) rows or
    silencing a genuine divergence. Gradient-safe: dead rows carry no
    gradient (they are constant 0), live rows get the usual softmax
    gradient.
    """
    if scores.numel() == 0:
        return scores
    # A row is "dead" when its max over ops is non-finite (all -inf).
    row_max = scores.amax(dim=-1, keepdim=True)            # [..., 1]
    dead = ~torch.isfinite(row_max)                        # [..., 1] bool
    # Replace dead rows with zeros so softmax is finite (uniform) there;
    # zero out that uniform afterwards so the posterior is exactly 0.
    safe_scores = torch.where(dead, torch.zeros_like(scores), scores)
    post = F.softmax(safe_scores, dim=-1)
    post = torch.where(dead, torch.zeros_like(post), post)
    return post


def sample_eligible_logits(logits, draw=None):
    """Sample the masked policy at unit temperature; no gradient through RNG.

    A departure excludes the greedy action before this call. Its original
    unmasked policy still owns the selected action's training credit.
    """
    probabilities = _masked_softmax_lastdim(logits.detach())
    if draw is None:
        draw = torch.rand(*logits.shape[:-1], 1, device=logits.device,
                          dtype=logits.dtype)
    # Normalize the CDF endpoint to one even after floating-point summation.
    cumulative = probabilities.cumsum(-1)
    cumulative = cumulative / cumulative[..., -1:].clamp_min(torch.finfo(logits.dtype).tiny)
    return (draw.reshape(*logits.shape[:-1], 1) >= cumulative).sum(-1).clamp_max(logits.shape[-1] - 1)


def _chooser_size(value, name, *, minimum=1):
    """Validate architectural dimensions without silently truncating them."""
    try:
        size = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}") from exc
    if (isinstance(value, bool) or size < minimum
            or (not isinstance(value, str) and size != value)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return size


def _chooser_mlp(in_dim, hidden, depth):
    """Hidden Linear/GELU blocks plus a scalar score; preserve depth-1 keys."""
    layers = []
    for i in range(depth):
        layers.extend((nn.Linear(in_dim if i == 0 else hidden, hidden), nn.GELU()))
    layers.append(nn.Linear(hidden, 1))
    return nn.Sequential(*layers)


class MLPTransformChooser(nn.Module):
    """The chooser of acts: a learned MLP over each candidate's context.

    It reads the slot / pair state, the candidate op's output, a learned
    tool-identity embedding and a sinusoidal position encoding, and gives
    ``copy_score`` / ``apply_score`` (unary) and ``copy_score`` /
    ``reduce_score`` (binary) for every (op, location). It is the only
    chooser: a choice may depend on several things read together.

    Sizing (one chooser per layer): ``n_copy`` copy ops then ``n_op``
    apply/reduce ops, one tool-embedding row each (copy rows first).
    Binary layers pass ``ordered_binary=True`` so operand/role means and
    signed differences enter the same first hidden layer. Unary heads retain
    their existing input and checkpoint layout.
    """

    # relation one-hot (5); the model's 4-dim .where ladder of the offset to
    # the target, of the question's and the target's positions, of the LTM
    # input and output counts, of the open depth and of the closure
    # pressure (28); and four bounded summary features for each side of the
    # latest relevant LTM slot (8).
    WHAT_CONTEXT_DIM = 41

    def __init__(self, *, d_model, n_copy, n_op, embed_dim=8, pos_dim=8,
                 hidden=None, depth=1, ordered_binary=False, binding_choices=False, n_late=0,
                 sigma_pi=None):
        super().__init__()
        self.use_sigma_pi = bool(
            TheXMLConfig.get('architecture.sigmaPiPredictors', default=False)
            if sigma_pi is None else sigma_pi)
        self.d_model = int(d_model)
        self.n_copy = int(n_copy)
        self.n_op = int(n_op)
        self.embed_dim = int(embed_dim)
        self.pos_dim = int(pos_dim)
        self.hidden = _chooser_size(
            hidden if hidden is not None else max(8, self.d_model),
            "transformChooserHidden")
        self.depth = _chooser_size(depth, "transformChooserDepth")
        # The last ``n_late`` rows of the tool table are drawn from a fork
        # of the CPU stream: the rows before them, and every module built
        # after, draw as they would without them.
        rows = max(1, self.n_copy + self.n_op)
        late = min(int(n_late), rows - 1)
        early = torch.randn(rows - late, self.embed_dim)
        with torch.random.fork_rng(devices=[]):
            tail = torch.randn(late, self.embed_dim, device='cpu')
        self.tool_embedding = nn.Parameter(torch.cat((early, tail.to(early))) * 0.02)
        in_dim = (2 * self.d_model + self.embed_dim
                  + self.pos_dim)
        from TreeRead import FLAGS
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_stack
            proj_hidden = min(self.hidden, 32)
            self.sp_trunk = sigma_pi_stack(in_dim, self.hidden, self.hidden, live=True)
            self.sp_head = sigma_pi_stack(self.hidden, 1, proj_hidden)
            self.tool_to_hidden = sigma_pi_stack(self.embed_dim, self.hidden, proj_hidden)
            self.mlp = None
            if binding_choices:
                self.reference_choice = sigma_pi_stack(2 * self.d_model + 2, self.hidden, proj_hidden)
            self.operand_order = None
            self.copy_order = None
            if ordered_binary:
                self.operand_order = sigma_pi_stack(self.d_model, self.hidden, proj_hidden)
                self.register_buffer("_operand_order_version", torch.tensor(1))
                self.copy_order = sigma_pi_stack(self.d_model, self.hidden, proj_hidden)
                self.register_buffer("_copy_order_version", torch.tensor(1))
            self.what_projection = sigma_pi_stack(
                self.WHAT_CONTEXT_DIM, max(1, self.n_copy + self.n_op), proj_hidden)
            self.budget_projection = sigma_pi_stack(BUDGET_WIDTH, self.hidden, proj_hidden)
            self.menu_embedding = nn.Parameter(self.tool_embedding.new_zeros(0, self.embed_dim))
            self.generate_embedding = nn.Parameter(self.tool_embedding.new_zeros(0, self.embed_dim))
            self.menu_head = nn.Parameter(self.tool_embedding.new_zeros(0, self.hidden))
            self.feature_projection = sigma_pi_stack(GENERATE_FEATURES, self.hidden, proj_hidden)
            self.seat_match = nn.Parameter(self.tool_embedding.new_zeros(0, 0))
            self.flag_weight = nn.Parameter(self.tool_embedding.new_zeros(FLAGS))
            self.prefix_projection = nn.Parameter(self.tool_embedding.new_zeros(self.hidden, 0))
            return
        self.mlp = _chooser_mlp(in_dim, self.hidden, self.depth)
        # Reference variants share their operation's score at initialization.
        # Both the candidate-value columns and the reference projection must
        # start neutral: a small random projection gives no bound as retained
        # candidates grow or their coordinates differ. The other columns keep
        # the operation/context preference; both neutral paths receive ordinary
        # gradients. No additional random draw or checkpoint key is introduced.
        if binding_choices:
            with torch.no_grad():
                self.mlp[0].weight[:, self.d_model:2 * self.d_model].zero_()
            self.reference_choice = nn.Linear(2 * self.d_model + 2, self.hidden,
                                              bias=False, device='meta')
            self.reference_choice.weight = nn.Parameter(
                self.mlp[0].weight.new_zeros(self.hidden, 2 * self.d_model + 2))
        # The mean alone identifies (left, right) with (right, left).
        # Feed their signed difference into THIS MLP's first hidden layer;
        # together mean and difference retain both full-width operands and
        # both role vectors. No lexical classifier or additional policy owns
        # this association. Zero initialization preserves old predictions and
        # the RNG stream while ordinary reconstruction/answer credit learns
        # how order affects a grammar choice.
        self.operand_order = None
        self.copy_order = None
        if ordered_binary:
            # Allocate without a random draw on ANY default device. A CPU
            # fork_rng alone would still advance the production MPS stream.
            self.operand_order = nn.Linear(
                self.d_model, self.hidden, bias=False,
                device="meta")
            self.operand_order.weight = nn.Parameter(self.mlp[0].weight.new_zeros(
                self.hidden, self.d_model))
            self.register_buffer("_operand_order_version", torch.tensor(1))
            # Waiting is also a contextual grammar decision. A function
            # word's isolated copy preference must not override a licensed
            # attachment to its neighbour. This feeds the same hidden layer;
            # it is not another classifier or policy.
            self.copy_order = nn.Linear(
                self.d_model, self.hidden, bias=False,
                device="meta")
            self.copy_order.weight = nn.Parameter(torch.zeros_like(self.operand_order.weight))
            self.register_buffer("_copy_order_version", torch.tensor(1))
        # Question intent is a chooser input, not an output shortcut.  This
        # zero-initialized head preserves the established clean route exactly
        # until a temporal/supervised curriculum trains it.  One logit bias is
        # learned for every copy/apply-or-reduce operation.
        # Preserve the pre-What initialization stream.  Although the weights
        # start at zero, ``nn.Linear`` initializes them before we clear them;
        # without an RNG fork that invisible draw shifts every module built
        # after the chooser and changes established seed-pinned convergence
        # behaviour.
        with torch.random.fork_rng(devices=[]):
            self.what_projection = nn.Linear(
                self.WHAT_CONTEXT_DIM, max(1, self.n_copy + self.n_op),
                bias=False)
        nn.init.zeros_(self.what_projection.weight)
        # How much is left of the budget in hand (``budget_code``) enters
        # the first hidden layer. Zero at the start, it draws nothing from
        # the random stream; the path cost of the load left teaches it.
        self.budget_projection = nn.Linear(BUDGET_WIDTH, self.hidden, bias=False, device='meta')
        self.budget_projection.weight = nn.Parameter(self.mlp[0].weight.new_zeros(self.hidden, BUDGET_WIDTH))
        # The rows of the operators the tool table has none for (the menu's
        # thought, tree and terminal operators) and of each choice of the
        # generate walk, made when the language space names them
        # (:meth:`extend`); a generate choice's features enter the first
        # hidden layer through a projection that starts at zero, as the
        # budget's does.
        self.menu_embedding = nn.Parameter(self.tool_embedding.new_zeros(0, self.embed_dim))
        self.generate_embedding = nn.Parameter(self.tool_embedding.new_zeros(0, self.embed_dim))
        self.menu_head = nn.Parameter(self.tool_embedding.new_zeros(0, self.hidden))
        self.feature_projection = nn.Linear(GENERATE_FEATURES, self.hidden, bias=False, device='meta')
        self.feature_projection.weight = nn.Parameter(self.mlp[0].weight.new_zeros(self.hidden, GENERATE_FEATURES))
        # What each operator reads of the tree in prefix order (``TreeRead``):
        # how a node's seats match the seats the operator takes, the weight
        # of a node's flags, and the read's way into the first hidden layer.
        # Sized when the language space names the grammar's seats
        # (:meth:`extend_seats`); the way in starts at zero, so the read
        # changes no score until it is taught, and nothing is drawn.
        from TreeRead import FLAGS
        self.seat_match = nn.Parameter(self.tool_embedding.new_zeros(0, 0))
        self.flag_weight = nn.Parameter(self.tool_embedding.new_zeros(FLAGS))
        self.prefix_projection = nn.Parameter(self.tool_embedding.new_zeros(self.hidden, 0))

    def extend_seats(self, seats):
        """Size the tree read for a grammar of ``seats`` formal arguments: a
        node is matched to the seat it is (the identity) and the way in is
        zero. The parameters keep their identity (their data is replaced)."""
        from TreeRead import FLAGS
        like = self.tool_embedding
        self.seat_match.data = torch.eye(int(seats), device=like.device, dtype=like.dtype)
        self.prefix_projection.data = like.new_zeros(self.hidden, int(seats) + FLAGS)

    def read_prefix(self, rows, queries):
        """``[B, R, H]``: each menu operator's read of the tree
        (:func:`TreeRead.read`); ``None`` where the seats are not sized."""
        if rows is None or self.prefix_projection.shape[1] == 0 or rows['is'].shape[-1] != self.seat_match.shape[0]:
            return None
        from TreeRead import read
        return read(self.seat_match, self.flag_weight, self.prefix_projection, rows, queries)

    def extend(self, menu, generate):
        """Give the table ``menu`` rows for operators it has no row for and
        ``generate`` rows for the generate walk's choices, drawn as the tool
        table's own rows are and from a fork of the CPU stream, so that no
        module built after draws differently. The parameters keep their
        identity (their data is replaced), so that an owner that listed them
        before still holds them."""
        def rows(parameter, count):
            with torch.random.fork_rng(devices=[]):
                drawn = torch.randn(int(count), self.embed_dim, device='cpu')
            parameter.data = (drawn * 0.02).to(self.tool_embedding)
        rows(self.menu_embedding, menu)
        rows(self.generate_embedding, generate)
        self.menu_head.data = self.tool_embedding.new_zeros(
            len(self.tool_embedding) + int(menu) + int(generate), self.hidden)

    def table(self):
        """Every row: the tool table's, the menu's, then the generate walk's."""
        return torch.cat((self.tool_embedding, self.menu_embedding, self.generate_embedding))

    SIGMA_PI_LOGIT_SCALE = 4.0

    def score_prefix(self, rows, queries):
        """``[B, R]``: associative prefix-tree contribution to menu scores."""
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            from TreeRead import _pooled
            pooled = _pooled(self.seat_match, self.flag_weight, rows, queries)
            extra = pooled @ self.prefix_projection.to(pooled).T
            return (sigma_pi_read(self.sp_head, extra) * self.SIGMA_PI_LOGIT_SCALE).squeeze(-1)
        from TreeRead import read_scores
        return read_scores(
            self.seat_match,
            self.flag_weight,
            self.prefix_projection,
            self.mlp[-1].weight,
            rows,
            queries,
        )

    def score_menu(self, read, rows, *, extra=None, features=None):
        """``[B, R]``: the score of each operator whose rows of :meth:`table`
        are ``rows`` ``[R]``, all reading the shared state ``read`` ``[B, D]``.

        Evaluates the shared trunk once at shape ``[B, H]`` rather than
        expanding across ``[B, R, H]``, then projects to all ``R`` menu rows
        in one GEMM and adds associative ``TreeRead`` / ``features`` terms
        directly in ``[B, R]``."""
        B = read.shape[0]
        R = int(rows.shape[0])
        if R == 0:
            return read.new_zeros(B, 0)
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            zero_tool = read.new_zeros(B, self.embed_dim)
            pos = self._pos_emb(1, read.device, read.dtype).expand(B, -1)
            h = F.relu(sigma_pi_read(self.sp_trunk, torch.cat((read, read, zero_tool, pos), -1)))
            table = self.table()
            tool_rows = table.index_select(0, rows)
            op_dir = sigma_pi_read(self.tool_to_hidden, tool_rows)
            if self.menu_head.shape[0] >= table.shape[0]:
                op_dir = op_dir + self.menu_head.index_select(0, rows).to(op_dir)
            base_score = sigma_pi_read(self.sp_head, h) * self.SIGMA_PI_LOGIT_SCALE
            scores = F.linear(h.to(op_dir.dtype), op_dir) + base_score.to(op_dir.dtype)
            if features is not None:
                feat_h = sigma_pi_read(self.feature_projection, features)
                scores = scores + (sigma_pi_read(self.sp_head, feat_h) * self.SIGMA_PI_LOGIT_SCALE).squeeze(-1).to(scores.dtype)
            if extra is not None:
                scores = scores + (sigma_pi_read(self.sp_head, extra) * self.SIGMA_PI_LOGIT_SCALE).squeeze(-1).to(scores.dtype)
            return scores.to(read.dtype)
        linear0 = self.mlp[0]
        w_slot, w_cand, w_tool, w_pos = linear0.weight.split(
            (self.d_model, self.d_model, self.embed_dim, self.pos_dim), dim=1)
        pos = self._pos_emb(1, read.device, read.dtype)
        h = F.linear(read, w_slot + w_cand) + F.linear(pos, w_pos, linear0.bias)
        for block in self.mlp[1:-1]:
            h = block(h)
        table = self.table()
        tool_rows = table.index_select(0, rows)
        op_dir = F.linear(tool_rows, w_tool) * (1.0 / math.sqrt(self.hidden))
        if self.menu_head.shape[0] >= table.shape[0]:
            op_dir = op_dir + self.menu_head.index_select(0, rows)
        scores = F.linear(h, op_dir.to(h.dtype)) + self.mlp[-1](h)
        w_out = self.mlp[-1].weight
        if features is not None:
            w_feat = w_out.to(features.dtype) @ self.feature_projection.weight.to(features.dtype)
            scores = scores + F.linear(features, w_feat).squeeze(-1).to(scores.dtype)
        if extra is not None:
            scores = scores + F.linear(extra.to(w_out.dtype), w_out).squeeze(-1).to(scores.dtype)
        return scores.to(read.dtype)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.use_sigma_pi:
            from LookNetwork import drop_retired_keys
            drop_retired_keys(self, state_dict, prefix)
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict,
                missing_keys, unexpected_keys, error_msgs)
            return
        # A table saved before the compose loop's fragment operators lacks
        # their rows, the last: they keep their initial values.
        for name, own in (('tool_embedding', self.tool_embedding), ('what_projection.weight', self.what_projection.weight)):
            saved = state_dict.get(prefix + name)
            if torch.is_tensor(saved) and saved.ndim == 2 and saved.shape[1] == own.shape[1] \
                    and saved.shape[0] < own.shape[0]:
                state_dict[prefix + name] = torch.cat((saved, own.detach()[saved.shape[0]:].to(saved)))
        if prefix + 'budget_projection.weight' not in state_dict:
            state_dict[prefix + 'budget_projection.weight'] = torch.zeros_like(self.budget_projection.weight)
        # A table saved before the menu's and the walk's rows lacks them:
        # they keep their initial values.
        for name, own in (('menu_embedding', self.menu_embedding), ('generate_embedding', self.generate_embedding),
                          ('menu_head', self.menu_head),
                          ('feature_projection.weight', self.feature_projection.weight),
                          ('seat_match', self.seat_match), ('flag_weight', self.flag_weight),
                          ('prefix_projection', self.prefix_projection)):
            saved = state_dict.get(prefix + name)
            added = getattr(self, 'field_menu_rows', 0)
            if (name in ('menu_embedding', 'menu_head') and torch.is_tensor(saved) and saved.ndim == 2
                    and saved.shape[1:] == own.shape[1:] and 0 < saved.shape[0] < own.shape[0]
                    and 0 < own.shape[0] - saved.shape[0] <= added + 2):
                state_dict[prefix + name] = torch.cat((saved, own.detach()[saved.shape[0]:].to(saved)))
            elif saved is None or (torch.is_tensor(saved) and saved.shape != own.shape and saved.shape[0] == 0):
                state_dict[prefix + name] = own.detach().clone()
        if hasattr(self, 'reference_choice') and prefix + 'reference_choice.weight' not in state_dict:
            state_dict[prefix + 'reference_choice.weight'] = self.reference_choice.weight.detach().clone()
        if hasattr(self, 'reference_choice'):
            key = prefix + 'reference_choice.weight'
            if state_dict[key].shape[-1] == 2 * self.d_model:
                state_dict[key] = F.pad(state_dict[key], (0, 2))
        if self.copy_order is not None:
            marker, weight = prefix + "_copy_order_version", prefix + "copy_order.weight"
            if marker not in state_dict and weight not in state_dict:
                state_dict[marker] = self._copy_order_version.detach().clone()
                state_dict[weight] = torch.zeros_like(self.copy_order.weight)
            elif marker in state_dict and int(state_dict[marker]) != 1:
                error_msgs.append(prefix + "unsupported grammar copy-context schema")
        if self.operand_order is not None:
            marker = prefix + "_operand_order_version"
            weight = prefix + "operand_order.weight"
            if marker not in state_dict and weight not in state_dict:
                # Only a pre-order checkpoint gets the zero extension. A
                # marked current checkpoint missing its learned projection
                # must still fail strict restoration.
                state_dict[marker] = self._operand_order_version.detach().clone()
                state_dict[weight] = torch.zeros_like(self.operand_order.weight)
            elif marker in state_dict and int(state_dict[marker]) != 1:
                error_msgs.append(prefix + "unsupported grammar operand-order schema")
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def _pos_emb(self, n, device, dtype):
        """Sinusoidal positional encoding ``[n, pos_dim]``."""
        if n <= 0:
            return torch.zeros(0, self.pos_dim, device=device, dtype=dtype)
        pos = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)   # [n,1]
        half = max(1, self.pos_dim // 2)
        k = torch.arange(half, device=device, dtype=dtype)
        div = torch.exp(-math.log(10000.0) * k / float(half))           # [half]
        ang = pos * div.unsqueeze(0)                                    # [n, half]
        pe = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if pe.shape[-1] < self.pos_dim:                                # pad odd
            pe = torch.cat(
                [pe, pe.new_zeros(n, self.pos_dim - pe.shape[-1])], dim=-1)
        return pe[:, :self.pos_dim]

    def _score(self, slot, cand, tool_rows, pos, order_ctx=None,
               order_projection=None, reference_ctx=None, budget=None, extra=None):
        """Score ``R`` candidates at each of ``Npos`` locations.

        ``slot`` / ``cand``: ``[B, Npos, D]`` (broadcast over R) or ``cand``
        ``[B, Npos, R, D]``; ``tool_rows``: ``[R, embed_dim]``; ``pos``:
        ``[Npos, pos_dim]``. Returns ``[B, Npos, R]``.
        """
        B, Npos = slot.shape[0], slot.shape[1]
        R = int(tool_rows.shape[0])
        if R == 0 or Npos == 0:
            return slot.new_zeros(B, Npos, R)
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            slots = slot.unsqueeze(2).expand(B, Npos, R, -1)
            values = cand if cand.dim() == 4 else cand.unsqueeze(2).expand_as(slots)
            tools = tool_rows.view(1, 1, R, -1).expand(B, Npos, R, -1)
            positions = pos.view(1, Npos, 1, -1).expand(B, Npos, R, -1)
            hidden = F.relu(sigma_pi_read(self.sp_trunk, torch.cat((slots, values, tools, positions), -1)))
            projection = self.operand_order if order_projection is None else order_projection
            if budget is not None:
                hidden = hidden + sigma_pi_read(self.budget_projection, budget).to(hidden)[:, None, None]
            if extra is not None:
                hidden = hidden + extra.to(hidden)
            if projection is not None and order_ctx is not None:
                hidden = hidden + sigma_pi_read(projection, order_ctx).unsqueeze(2).to(hidden)
            if reference_ctx is not None:
                if reference_ctx.shape[-1] == 2 * self.d_model:
                    reference_ctx = F.pad(reference_ctx, (0, 2))
                hidden = hidden + sigma_pi_read(self.reference_choice, reference_ctx).to(hidden)
            return (sigma_pi_read(self.sp_head, hidden) * self.SIGMA_PI_LOGIT_SCALE).squeeze(-1).to(slot.dtype)
        # The context-free public head has a bitwise legacy contract.
        # Keep its single reduction order. Contextual scoring factors the
        # projection to avoid expanding the tree over every candidate.
        if budget is None and extra is None and reference_ctx is None:
            slots = slot.unsqueeze(2).expand(B, Npos, R, -1)
            values = cand if cand.dim() == 4 else cand.unsqueeze(2).expand_as(slots)
            tools = tool_rows.view(1, 1, R, -1).expand(B, Npos, R, -1)
            positions = pos.view(1, Npos, 1, -1).expand(B, Npos, R, -1)
            # A zero-initialized order projection must give exactly the
            # same scores when loading an unordered checkpoint.
            hidden = self.mlp[0](torch.cat((slots, values, tools, positions), -1))
        else:
            linear0 = self.mlp[0]
            w_slot, w_cand, w_tool, w_pos = linear0.weight.split(
                (self.d_model, self.d_model, self.embed_dim, self.pos_dim), dim=1)
            h_base = F.linear(slot, w_slot) + F.linear(pos, w_pos, linear0.bias).unsqueeze(0)
            h_tool = F.linear(tool_rows, w_tool).view(1, 1, R, -1)
            h_cand = F.linear(cand, w_cand)
            if cand.dim() == 4:
                hidden = h_cand + h_base.unsqueeze(2) + h_tool
            else:
                hidden = (h_base + h_cand).unsqueeze(2) + h_tool
        # Cast to the slot dtype so the computed path and the degenerate
        # zero fallbacks agree even under autocast (the MLP may emit
        # bf16/fp16; the fallbacks keep the input dtype).
        projection = self.operand_order if order_projection is None else order_projection
        if budget is not None:
            hidden = hidden + self.budget_projection(budget.to(hidden.dtype))[:, None, None]
        if extra is not None:
            hidden = hidden + extra.to(hidden.dtype)
        if projection is not None and order_ctx is not None:
            hidden = hidden + projection(order_ctx).unsqueeze(2).to(hidden.dtype)
        if reference_ctx is not None:
            if reference_ctx.shape[-1] == 2 * self.d_model:
                reference_ctx = F.pad(reference_ctx, (0, 2))
            hidden = hidden + self.reference_choice(reference_ctx).to(hidden.dtype)
        for index, block in enumerate(self.mlp):
            if index:
                hidden = block(hidden)
        return hidden.squeeze(-1).to(slot.dtype)              # [B,Npos,R]

    def _what_bias(self, what_ctx, *, batch, device, dtype):
        if what_ctx is None:
            return None
        ctx = torch.as_tensor(what_ctx, device=device, dtype=dtype)
        if ctx.dim() == 1:
            ctx = ctx.unsqueeze(0)
        if ctx.shape[-1] != self.WHAT_CONTEXT_DIM:
            raise ValueError(
                f"what grammar context width {ctx.shape[-1]} != "
                f"{self.WHAT_CONTEXT_DIM}")
        if ctx.shape[0] == 1 and batch > 1:
            ctx = ctx.expand(batch, -1)
        if ctx.shape[0] != batch:
            raise ValueError(
                f"what grammar context batch {ctx.shape[0]} != {batch}")
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            return (sigma_pi_read(self.what_projection, ctx) * self.SIGMA_PI_LOGIT_SCALE).to(dtype)
        return self.what_projection(ctx).to(dtype)

    def score_unary(self, x_score, applied_score, *,
                    what_ctx=None, op_offset=0, op_indices=None, reference_ctx=None, budget=None):
        B, N, D = x_score.shape
        pos = self._pos_emb(N, x_score.device, x_score.dtype)
        copy_rows = self.tool_embedding[:self.n_copy]
        copy_score = self._score(x_score, x_score, copy_rows, pos, budget=budget)       # copy=slot
        r_apply = applied_score.shape[2] if applied_score.dim() == 4 else 0
        if r_apply > 0:
            indices = (torch.arange(r_apply, device=x_score.device) if op_indices is None else op_indices)
            indices = indices + self.n_copy + op_offset
            apply_rows = self.tool_embedding.index_select(0, indices)
            apply_score = self._score(x_score, applied_score, apply_rows, pos,
                                      reference_ctx=reference_ctx, budget=budget)
        else:
            apply_score = x_score.new_zeros(B, N, 0)
        what_bias = self._what_bias(
            what_ctx, batch=B, device=x_score.device, dtype=x_score.dtype)
        if what_bias is not None:
            copy_score = copy_score + what_bias[:, None, :self.n_copy]
            if r_apply > 0:
                apply_score = apply_score + what_bias.index_select(-1, indices)[:, None]
        return copy_score, apply_score

    def score_binary(self, x_score, reduced_score, *,
                     what_ctx=None, op_indices=None, reference_ctx=None, budget=None):
        B, N, D = x_score.shape
        pos = self._pos_emb(N, x_score.device, x_score.dtype)
        copy_rows = self.tool_embedding[:self.n_copy]
        copy_context = None
        if self.copy_order is not None and N >= 2:
            pair = .5 * (x_score[:, :-1] - x_score[:, 1:])
            zero = torch.zeros_like(pair[:, :1])
            copy_context = torch.cat((pair, zero), 1) + torch.cat((zero, pair), 1)
        copy_score = self._score(x_score, x_score, copy_rows, pos,
                                 order_ctx=copy_context,
                                 order_projection=self.copy_order, budget=budget)
        if (N >= 2 and reduced_score.dim() == 4
                and reduced_score.shape[1] > 0 and reduced_score.shape[2] > 0):
            pair_slot = 0.5 * (x_score[:, :-1] + x_score[:, 1:])       # [B,N-1,D]
            # Means keep the old feature layout. The signed differences are
            # additional inputs to the same first hidden layer, so symmetric
            # candidate results cannot erase converse/role order.
            order_ctx = None
            if self.operand_order is not None:
                order_ctx = 0.5 * (x_score[:, :-1] - x_score[:, 1:])
            pos_pair = self._pos_emb(N - 1, x_score.device, x_score.dtype)
            r_reduce = int(reduced_score.shape[2])
            # Reference variants share their grammar operator's scoring row.
            indices = (torch.arange(r_reduce, device=x_score.device) if op_indices is None else op_indices)
            indices = indices + self.n_copy
            reduce_rows = self.tool_embedding.index_select(0, indices)
            reduce_score = self._score(
                pair_slot, reduced_score, reduce_rows, pos_pair,
                order_ctx=order_ctx, reference_ctx=reference_ctx, budget=budget)
        else:
            reduce_score = x_score.new_zeros(B, max(N - 1, 0), int(reduced_score.shape[2]) if reduced_score.dim() == 4 else self.n_op)
        what_bias = self._what_bias(
            what_ctx, batch=B, device=x_score.device, dtype=x_score.dtype)
        if what_bias is not None:
            copy_score = copy_score + what_bias[:, None, :self.n_copy]
            if reduce_score.shape[1] > 0 and reduce_score.shape[-1] > 0:
                reduce_score = reduce_score + what_bias.index_select(-1, indices)[:, None]
        return copy_score, reduce_score


def make_transform_chooser(*, d_model, n_copy, n_op, ordered_binary=False, n_late=0, sigma_pi=None):
    """Build the chooser of acts for a structured layer: the
    :class:`MLPTransformChooser`, sized by ``transformChooserHidden`` and
    ``transformChooserDepth``. ``ordered_binary`` retains left/right
    differences in a binary head; ``n_late`` tool rows, the last, draw
    nothing from the random stream."""
    hidden = _chooser_size(TheXMLConfig.get(
        "architecture.transformChooserHidden", default=0),
        "transformChooserHidden", minimum=0)
    depth = _chooser_size(TheXMLConfig.get(
        "architecture.transformChooserDepth", default=1),
        "transformChooserDepth")
    return MLPTransformChooser(
        d_model=d_model, n_copy=n_copy, n_op=n_op,
        hidden=hidden or None, depth=depth, ordered_binary=ordered_binary, n_late=n_late,
        binding_choices=ordered_binary and any(
            getattr(rule, 'determiner_mode', None) in ('mint', 'bind') or
            bool(getattr(rule, 'reference_roles', ()))
            for rule in (getattr(TheGrammar, 'rules_upward', None) or ())),
        sigma_pi=sigma_pi)









def configured_reduction_cost():
    """Path cost per step for the load left on the stack (a fraction of
    its allowance): the scale of a cost, never a learned weight."""
    cost = float(TheXMLConfig.get('architecture.reductionCost', default=1.))
    if not math.isfinite(cost) or cost < 0:
        raise ValueError('reductionCost must be finite and nonnegative')
    return cost


def budget_encoding():
    """The code of how much is left of a budget: the two-rung sinusoid of
    ``.where`` (``WhereEncoding``) over the budget's capacity. Made where
    the model is built."""
    from Spaces import WhereEncoding
    return WhereEncoding(nWhere=4).set_capacity(BUDGET_CAPACITY)


def budget_code(encoding, rounds_left, batch, *, device, dtype):
    """How much is left of the budget in hand, ``[B, 4]``, by ``encoding``
    (:func:`budget_encoding`): the count of rounds as positions are read,
    never as a count."""
    left = torch.as_tensor(rounds_left, device=device).to(torch.long).reshape(-1)
    left = left.expand(batch) if left.numel() == 1 else left
    return encoding.encode(left.clamp_min(0)).to(dtype)


# The ladder's capacity for a budget's rounds: above any compose, closing
# or attention budget the model holds.
BUDGET_CAPACITY = 256
BUDGET_WIDTH = 4
# The features of one generate choice: five of the menu's (inverse quality)
# and three of formal argument occupation.
GENERATE_FEATURES = 8


def configured_operator_cost():
    cost = float(TheXMLConfig.get('architecture.operatorCost', default=1.))
    if not math.isfinite(cost) or cost < 0:
        raise ValueError('operatorCost must be finite and nonnegative')
    return cost


def configured_chooser_entropy_weight():
    weight = float(TheXMLConfig.get('architecture.chooserEntropyWeight', default=0.02))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('chooserEntropyWeight must be finite and nonnegative')
    return weight


def round_cost():
    """What one round of the loop pays in the credit of its clause: its
    share of the budget, ``operatorCost / attentionBudget`` (Alec,
    2026-12-11). A row that spends its whole budget pays ``operatorCost``
    once, the scale of the charge on a full answer
    (:func:`answer_length_cost`). Nothing where there is no budget."""
    budget = int(TheXMLConfig.get('architecture.attentionBudget', default=64) or 0)
    return configured_operator_cost() / budget if budget > 0 else 0.


def illegal_operator_cost():
    """What an illegal operator pays: a quarter of the declared ``operatorCost``,
    whatever ``minimalWFF`` is. The loop allows an illegal operator and
    charges it; that charge is what teaches legality, so it is not the
    charge on the answer's length that ``minimalWFF`` gates (Alec,
    2026-12-07)."""
    return 0.25 * configured_operator_cost()


def configured_minimal_wff():
    """k, ``architecture.minimalWFF``: how steeply C(O) rises with the
    answer's length (:func:`answer_length_cost`), a finite number >= 0; 0
    charges nothing. A boolean is refused: the gate is a number."""
    k = TheXMLConfig.get('architecture.minimalWFF', default=0)
    if isinstance(k, bool) or not isinstance(k, (int, float)) or not math.isfinite(k) or k < 0:
        raise ValueError(f'minimalWFF must be a finite number >= 0 (0 charges nothing), not {k!r}')
    return float(k)


def answer_length_cost(length, capacity):
    """C(O), the charge on a path's answer: ``length`` ``[B]``, the units the
    answer holds of its output buffer's ``capacity`` (``SentencePath.answer_length``).
    Alec, 2026-12-07: "Please gate operator cost with minimalWFF. It should
    probably be an increasing cost, so a dozen words for an answer costs
    nothing, but longer answers are increasingly penalized. Maybe cost is
    exponentially increasing from 0..1 according to MinimalWFF parameter
    over the length of the sentence output buffer." With k =
    ``minimalWFF`` (:func:`configured_minimal_wff`) and C = ``operatorCost``,
    it is C (exp(k n/N) - 1) / (exp(k) - 1) for n of N, and nothing at
    k = 0: nothing for an empty answer, C for a full buffer, rising and
    convex between (k = 8, N = 64: a dozen words about 0.001 C, 48 words
    about 0.13 C). It is computed as C exp(k (n/N - 1)) expm1(-k n/N) /
    expm1(-k), the same value, which no k overflows. A plain function of
    the count: no gradient reaches the count."""
    k, cost = configured_minimal_wff(), configured_operator_cost()
    length = torch.as_tensor(length)
    if not length.is_floating_point():
        length = length.to(torch.get_default_dtype())
    length = length.detach()
    if k == 0 or cost == 0 or int(capacity) <= 0:
        return torch.zeros_like(length)
    share = length / int(capacity)
    return cost * torch.exp(k * (share - 1)) * torch.expm1(-k * share) / math.expm1(-k)


def operator_ceiling():
    """MAX_O, the most operators a sentence's path can count
    (``SentencePath.operator_count``), from the budgets that bound each: one
    reading operator a round of the compose loop (``attentionBudget``) or a
    word arriving where no look reads it (``occurrenceCapacity``), whichever
    is more (a compose rule is a round of that loop, so the rounds cover
    it); the ``done`` that ends the loop; and the output's trips
    (``generateBudget``)."""
    rounds = int(TheXMLConfig.get('architecture.attentionBudget', default=64) or 0)
    words = TheXMLConfig.get('architecture.occurrenceCapacity', default=None)
    if words in (None, ''):
        # The bound is declared, never defaulted (Models: the same refusal).
        raise ValueError('<occurrenceCapacity> must declare the sentence occurrence bound')
    words = int(words)
    trips = int(TheXMLConfig.get('architecture.generateBudget', default=32))
    return max(rounds, words) + 1 + trips


def configured_not_trying_cost():
    """MAX_N, the cost of a path that takes no operator: the least power of
    two above MAX_O × C(O) (:func:`operator_ceiling` × ``operatorCost``),
    which is at least the most a path's operators can be charged, so that
    taking none costs more than taking any number of them: C(O) on its
    answer's length, at most ``operatorCost`` (:func:`answer_length_cost`),
    and a quarter of it for each illegal operator, at most one a round of
    the compose loop (:func:`illegal_operator_cost`), C(O) (1 + rounds / 4)
    <= MAX_O × C(O), since MAX_O >= rounds + 1."""
    most = operator_ceiling() * configured_operator_cost()
    return float(2 ** (math.floor(math.log2(most)) + 1)) if most >= 1 else 1.


# What an operator needs to be on a round's menu (plan 2026-12-03, 3.2), one
# column each: nothing (``done``); a word left in the input (``look``, a
# fragment); one node on the vine (a unary rule, ``interpret``, a unary
# thought operator, ``recall``); two nodes on the vine (a binary rule, a binary
# thought operator); a node a binary rule made (swap); a node in the tree
# (a generate rule, ``name``, ``next``); and a unit the row's last look
# took, not yet in STM, with room for its leaf (``enqueue``).
NEED_KINDS = (NEED_NOTHING, NEED_WORD, NEED_END, NEED_PAIR, NEED_BINARY_NODE, NEED_TREE,
              NEED_PENDING) = tuple(range(7))
NEEDS = len(NEED_KINDS)


# The stores an operator may write (item 1.4, Alec 2026-12-04: an operator's
# signature is what it may change, kept by a test of what it touches): a row's
# STM tree, the conceptual activation (the field of every percept and
# concept), the concept store, LTM, the discourse (the identities MTM holds at
# the front of the symbol array) and the percept store. Every other store is
# written by no operator. ``test/test_item14_operator_writes.py`` reads the
# table (:meth:`LanguageSpace.writes`) and checks each operator against it.
STORE_STM, STORE_ACTIVATION, STORE_CONCEPTS, STORE_LTM, STORE_DISCOURSE, STORE_PERCEPTS = STORES = (
    'stm', 'activation', 'concepts', 'ltm', 'discourse', 'percepts')
# What each kind of operator declares. A rule of the grammar rewrites the end
# of the vine and the activation it reads; a look sets the activation and
# keeps its place in the tree; ``enqueue`` puts the unit the last look took on
# the tree as a leaf. Dequeue returns a root to cognitive activation.
# Act reads live symbols and writes motor cortex. A thought
# operator declares the subsystems it writes (``Queries.THOUGHT_EXECUTORS``,
# ``write_scope``), each read here as its store.
RULE_WRITES = frozenset((STORE_STM, STORE_ACTIVATION))
LOOK_WRITES = frozenset((STORE_STM, STORE_ACTIVATION))
PUSH_WRITES = frozenset((STORE_STM, STORE_ACTIVATION))
TREE_WRITES = frozenset((STORE_STM,))
GENERATE_WRITES = frozenset((STORE_STM,))
SUBSYSTEM_STORES = {'SERIAL': STORE_STM, 'KNOWING': STORE_ACTIVATION, 'SYMBOLIC': STORE_ACTIVATION,
                    'EXPECTATION': STORE_ACTIVATION, 'LTM': STORE_LTM}


def thought_writes(semantic_id):
    """The stores a thought operator declares: its executor's ``write_scope``
    read as stores (the budget is a meter and no store); ``None`` where the
    operator has no executor."""
    from Queries import THOUGHT_EXECUTORS
    descriptor = THOUGHT_EXECUTORS.get(semantic_id)
    if descriptor is None:
        return None
    return frozenset(SUBSYSTEM_STORES[scope.name] for scope in descriptor.write_scope
                     if scope.name in SUBSYSTEM_STORES)


def operator_needs(kinds, state, words_left, *, pending=None, excluded=None):
    """``[B, R]`` bool: which operators can be taken in each row. ``kinds``
    ``[R, NEEDS]`` marks each operator's needs, any one of which suffices (an
    operator with a compose and a generate face needs what either needs);
    each need is a comparison on the row's STM tree ``state``, the words
    left in its input ``words_left`` ``[B]`` and the unit its last look took
    and no ``enqueue`` has placed, ``pending`` ``[B]`` (``-1`` none; none in any
    row where not given). ``excluded`` ``[B, R]`` takes
    operators off (a unary rule straight after its own inverse)."""
    from Memory import STMChunks
    depth = state[STMChunks.DEPTH]
    held = STMChunks.held(state)
    binary_node = STMChunks.binary_roots(state).any(-1)
    unit = (torch.zeros_like(binary_node) if pending is None
            else (pending.to(depth.device) >= 0) & STMChunks.room(state))
    have = torch.stack((torch.ones_like(binary_node), torch.as_tensor(words_left, device=depth.device) > 0,
                        depth >= 1, depth >= 2, binary_node, held.any(-1), unit), -1)
    needs = (have[:, None, :] & kinds.to(have.device)[None]).any(-1)
    return needs if excluded is None else needs & ~excluded


_HASH_COEFF_CACHE = {}


def _hash_coeffs(width: int, device: torch.device):
    """Cached deterministic odd int64 multipliers on ``device`` for exact-check hashing."""
    key = (width, device)
    cached = _HASH_COEFF_CACHE.get(key)
    if cached is None:
        idx = torch.arange(1, width + 1, device=device, dtype=torch.int64)
        c1 = (idx * 6364136223846793005 + 1442695040888963407) | 1
        c2 = (idx * 2862933555777941757 + 3037000493) | 1
        cached = (c1, c2)
        if not torch.compiler.is_compiling():
            _HASH_COEFF_CACHE[key] = cached
    return cached


class OperationSelectionLayer(nn.Module):
    """One global categorical choice over operations at all live locations.

    The slab width and round budget are static. Only the occupied depth changes;
    binary rewrites remove one operand, unary rewrites preserve depth, and STOP
    is admissible only when the sequence fits its destination row. The chosen
    candidate retains its own operand/operator gradient. The selector learns
    only from the reconstruction-owned paired-cost surrogate at the sampled
    departure; neither the hard argmax nor STOP supplies a pathwise gradient.
    """

    def __init__(self, *, d_model, ops=(), unary_ops=(), temperature=0.0,
                 op_names=None, unary_names=None, op_space_roles=None, fragments=(), sigma_pi=None):
        super().__init__()
        self.use_sigma_pi = bool(
            TheXMLConfig.get('architecture.sigmaPiPredictors', default=False)
            if sigma_pi is None else sigma_pi)
        # The compose loop's fragment operators, ``(name, seat)``
        # (FragmentRead.kinds), each with a row of the tool table after
        # look's and done's.
        self.fragment_kinds = tuple(fragments)
        # The budget's code holds no learned state; kept out of the modules.
        object.__setattr__(self, '_budget_encoding', budget_encoding())
        self.use_proprioception = bool(TheXMLConfig.get("architecture.useProprioception", default=True))
        self.d_model = int(d_model)
        self.ops = nn.ModuleList(ops)
        self.unary_ops = nn.ModuleList(unary_ops)
        self.r_reduce, self.r_apply = len(self.ops), len(self.unary_ops)
        self.pair_rewrites = tuple(bool(getattr(getattr(op, 'gl', op), 'preserves_pair', False))
                                   for op in self.ops)
        self.bind_rules = tuple(getattr(getattr(op, 'gl', op), 'rule_name', None) == 'bind' for op in self.ops)
        declared = tuple(getattr(op, 'gl', op) for op in self.unary_ops)
        self.unary_order_deltas = tuple(int(getattr(op, 'order_delta', 0) or 0) for op in declared)
        # The grammar's rule tables, read by each menu variant's rule index.
        self.register_buffer('_binary_rule_index', torch.arange(self.r_reduce), persistent=False)
        self.register_buffer('_unary_rule_index', torch.arange(self.r_apply), persistent=False)
        self.register_buffer('_pair_rewrite_rules', torch.tensor(self.pair_rewrites, dtype=torch.bool), persistent=False)
        self.register_buffer('_bind_rules', torch.tensor(self.bind_rules, dtype=torch.bool), persistent=False)
        self.register_buffer('_unary_order_delta_rules', torch.tensor(self.unary_order_deltas, dtype=torch.long),
                             persistent=False)
        if sum(getattr(op, 'rule_name', None) == 'interpret' for op in declared) > 1:
            raise ValueError('interpret has more than one unary declaration')
        from FragmentRead import LEAF_READINGS
        self.register_buffer('_reference_leaf', torch.tensor([
            getattr(op, 'rule_name', None) in LEAF_READINGS for op in declared
        ], dtype=torch.bool), persistent=False)
        # look's and done's rows of the scorer's tool table, two of its
        # reserved rows past the rules (the fourth is the thought phase's),
        # then one row for each fragment.
        looks = 2 + len(self.fragment_kinds)
        self.register_buffer('_look_operator_rows', torch.arange(looks) + self.r_reduce + self.r_apply + 4,
                             persistent=False)
        self.register_buffer('_done_only', torch.arange(looks) == 1, persistent=False)
        self.register_buffer('_unary_inverse_pairs', torch.tensor(tuple(tuple(
            getattr(candidate, 'inverse_identity', None) is not None
            and getattr(candidate, 'inverse_identity', None) == getattr(previous, 'operation_identity', None)
            for candidate in declared) for previous in declared), dtype=torch.bool), persistent=False)
        self.register_buffer('_needs_cases', torch.tensor([
            bool(getattr(getattr(op, 'gl', op), 'case_head_role', 0)) for op in self.ops
        ], dtype=torch.bool), persistent=False)
        self.structural_ops = tuple(operator_is_structural(op) for op in self.ops)
        self.unary_structural_ops = tuple(operator_is_structural(op) for op in self.unary_ops)
        from Expectation import unit, positive
        self.temperature = float(temperature)
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("compose temperature must be finite and nonnegative")
        self.chooser = make_transform_chooser(
            d_model=self.d_model, n_copy=1,
            n_op=self.r_reduce + self.r_apply + 6 + len(self.fragment_kinds),
            ordered_binary=True, n_late=len(self.fragment_kinds), sigma_pi=self.use_sigma_pi)
        self.op_names = list(op_names) if op_names is not None else None
        self.unary_names = list(unary_names) if unary_names is not None else None
        self.op_space_roles = list(op_space_roles) if op_space_roles is not None else None
        self.register_buffer('argument_inputs', torch.empty((self.r_reduce+self.r_apply, 2), dtype=torch.long), persistent=False)
        # The menu: one row of the chooser's table for each operator, all
        # read from the same state. Until a language space names its
        # inventory (:meth:`LanguageSpace._configure_rule_availability`) it is
        # the rules and the compose loop's operators, in the table's order.
        offset = self.chooser.n_copy
        rows = torch.cat((torch.arange(self.r_reduce + self.r_apply) + offset, self._look_operator_rows + offset))
        self.configure_menu(rows, torch.arange(looks) + self.r_reduce + self.r_apply)
        # What the thought phase's chooser reads of the activations over
        # symbols: each lit symbol's code weighed by its two lanes
        # (:func:`LookNetwork.lit_symbols`), projected to the chooser's
        # width. Drawn by the layer's own initialiser from a fork of the
        # CPU stream, so that no module built after draws differently.
        from architecture import STATE_WIRES
        hidden = int(self.chooser.hidden)
        sym_rank = min(self.d_model, hidden)
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_stack
            sp_hid = min(sym_rank, 32)
            self.symbol_projection = sigma_pi_stack(2 * self.d_model, sym_rank, sp_hid, live=True)
            self.symbol_out = (sigma_pi_stack(sym_rank, self.d_model, sp_hid, live=True)
                               if sym_rank < self.d_model else None)
            self.state_proj = sigma_pi_stack(STATE_WIRES, self.d_model, min(self.d_model, 32))
        else:
            with torch.random.fork_rng(devices=[]):
                self.symbol_projection = nn.Linear(2 * self.d_model, sym_rank, bias=False)
                self.symbol_out = nn.Linear(sym_rank, self.d_model, bias=False) if sym_rank < self.d_model else None
                self.state_proj = nn.Linear(STATE_WIRES, self.d_model, bias=False)
            nn.init.zeros_(self.state_proj.weight)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        if self.use_sigma_pi:
            from LookNetwork import drop_retired_keys
            drop_retired_keys(self, state_dict, prefix)
            super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                          missing_keys, unexpected_keys, error_msgs)
            return
        key = prefix + 'state_proj.weight'
        if key not in state_dict:
            state_dict[key] = self.state_proj.weight.detach().clone()
        compat = [('symbol_projection.weight', self.symbol_projection.weight)]
        if self.symbol_out is not None:
            compat.append(('symbol_out.weight', self.symbol_out.weight))
        for param_key, param in compat:
            key = prefix + param_key
            saved = state_dict.get(key)
            if saved is None or (torch.is_tensor(saved) and saved.shape != param.shape):
                state_dict[key] = param.detach().clone()
        if self.symbol_out is None:
            state_dict.pop(prefix + 'symbol_out.weight', None)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def configure_menu(self, rows, look_columns, generate_rows=None, rule_columns=None, push_column=None,
                       tree_columns=None, reverse_columns=None):
        """The menu's rows of the chooser's table (``rows`` ``[R]``), the menu
        columns of ``look``, ``done`` and each fragment (``look_columns``),
        the table rows of the generate walk's choices (``generate_rows``,
        none where not given), the menu columns of the compose rules, the
        binary rules and then the unary ones (``rule_columns``; where not
        given the first columns, the layout before a language space names
        its inventory), the menu column of ``enqueue`` (``push_column``;
        a menu with none has no ``enqueue`` on a round's choice), the menu
        columns of the tree's operators (``LanguageSpace.TREE_OPERATORS``)
        (``tree_columns``; a menu with none has none of them on a round's choice),
        and the menu columns of the reverse rules (``reverse_columns``)."""
        device = self._look_operator_rows.device
        self.register_buffer('_tree_menu_columns', torch.as_tensor(
            () if tree_columns is None else tree_columns, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('_reverse_menu_columns', torch.as_tensor(
            () if reverse_columns is None else reverse_columns, dtype=torch.long, device=device), persistent=False)
        self._push_index = None if push_column is None else int(push_column)
        self.register_buffer('_push_menu_column', torch.as_tensor(
            [] if push_column is None else [push_column], dtype=torch.long, device=device), persistent=False)
        if rule_columns is None:
            rule_columns = torch.arange(self.r_reduce + self.r_apply)
        self.register_buffer('_rule_menu_columns', torch.as_tensor(rule_columns, dtype=torch.long, device=device),
                             persistent=False)
        self.register_buffer('_menu_rows', torch.as_tensor(rows, dtype=torch.long, device=device), persistent=False)
        self.register_buffer('_look_menu_columns', torch.as_tensor(look_columns, dtype=torch.long, device=device),
                             persistent=False)
        self.register_buffer('_generate_rows', torch.as_tensor(() if generate_rows is None else generate_rows,
                             dtype=torch.long, device=device), persistent=False)

    def tree_read(self, state, symbols=None):
        """``[B, D]``, what the thought phase's chooser reads: of a row's
        STM tree ``state``, detached, the value at the end of the vine with
        the mean of every held node's value (zeros where the tree is empty or
        there is none); and of the activations over symbols, ``symbols`` =
        ``(codes [B, K, Dc], lanes [B, K, 2])`` of the lit symbols, read by
        index (:func:`LookNetwork.lit_symbols`), each code weighed by each
        lane, summed and projected (:attr:`symbol_projection`)."""
        D = int(self.d_model)
        read = self._read_tree(state)
        if symbols is None:
            return read
        codes, lanes = symbols
        if self.use_sigma_pi:
            from LookNetwork import sigma_pi_read
            w = self.symbol_projection.stages[0].pi.raw
            codes = F.pad(codes.detach(), (0, max(0, D - codes.shape[-1])))[..., :D].to(device=w.device, dtype=w.dtype)
            lanes = lanes.detach().to(codes)
            held = torch.einsum('bkl,bkd->bld', lanes, codes).flatten(1)
            sym = sigma_pi_read(self.symbol_projection, held)
            if getattr(self, 'symbol_out', None) is not None:
                sym = sigma_pi_read(self.symbol_out, sym)
            return read.to(sym) + sym
        codes = F.pad(codes.detach(), (0, max(0, D - codes.shape[-1])))[..., :D].to(self.symbol_projection.weight)
        lanes = lanes.detach().to(codes)
        held = torch.einsum('bkl,bkd->bld', lanes, codes).flatten(1)
        sym = self.symbol_projection(held)
        if getattr(self, 'symbol_out', None) is not None:
            sym = self.symbol_out(sym)
        return read.to(codes) + sym

    def _read_tree(self, state):
        D = int(self.d_model)
        if state is None:
            return self._menu_rows.new_zeros(1, D, dtype=torch.float32)
        from Memory import STMChunks
        value = state[STMChunks.BUFFER].detach()
        held = STMChunks.held(state)
        end = STMChunks.at(state)
        last = torch.where((end >= 0)[:, None], STMChunks.gather(value, end.clamp_min(0)), 0.)
        denom = held.sum(-1, keepdim=True).clamp_min(1)
        mean = (value * held[..., None]).sum(1) / denom
        read = last + mean
        read = F.pad(read, (0, max(0, D - read.shape[-1])))[:, :D]
        if len(state) > STMChunks.STATE and getattr(self, 'state_proj', None) is not None:
            st = state[STMChunks.STATE].detach()
            mean_state = (st * held[..., None]).sum(1) / denom
            if self.use_sigma_pi:
                from LookNetwork import sigma_pi_read
                read = read + sigma_pi_read(self.state_proj, mean_state).to(read)
            else:
                read = read + self.state_proj(mean_state.to(self.state_proj.weight)).to(read)
        return read

    def generate_logits(self, top, features=None):
        """``[B, C]``: the generate walk's choices (its binary rules, unary
        rules and stop), each a row of the one chooser, reading the walk's
        node ``top`` ``[B, D]``; each choice's ``features`` ``[B, C, 8]`` where
        given enter the chooser's first hidden layer."""
        read = top.detach()
        read = F.pad(read, (0, max(0, self.d_model - read.shape[-1])))[:, :self.d_model]
        feats = None if features is None else features.detach().to(read)
        return self.chooser.score_menu(read, self._generate_rows, features=feats)

    @staticmethod
    def variant_rules(rule_ids, layout):
        """Each menu variant's rule, read from the rule table.

        Each run of one rule's variants is a view of that rule's row of the
        table; nothing is built from the layout's values.
        """
        if tuple(layout) == tuple(range(len(rule_ids))):
            return rule_ids
        runs = [(rule, len(tuple(group))) for rule, group in itertools.groupby(layout)]
        return torch.cat([rule_ids[rule:rule+1].expand(count) for rule, count in runs]) if runs else rule_ids[:0]

    def _columns(self, cols, device, dtype=torch.long):
        cols = tuple(cols)
        if torch.compiler.is_compiling():
            return torch.tensor(cols, device=device, dtype=dtype)
        key = (cols, device, dtype)
        cache = self.__dict__.setdefault('_menu_indices', {})
        if key not in cache:
            if len(cache) >= 128:
                cache.clear()
            with torch.inference_mode(False):
                cache[key] = torch.tensor(cols, device=device, dtype=dtype)
        return cache[key]

    def _variant_columns(self, layout, rule, device):
        return self._columns(tuple(i for i, op in enumerate(layout) if op == rule), device)

    def configure_arguments(self, arguments, binary_rules, unary_rules):
        from PartsOfSpeech import operation_name
        index = {name: i for i, name in enumerate(arguments)}
        rows = []
        for rule in (*binary_rules, *unary_rules):
            name = operation_name(rule)
            rows.append([index[f'{name}_argin{i+1}'] for i in range(len(rule.rhs_symbols))])
        self.argument_inputs = torch.tensor([row+[row[0]]*(2-len(row)) for row in rows], dtype=torch.long, device=self.argument_inputs.device).reshape(-1, 2)
        self.argument_operation_names = tuple(operation_name(rule) for rule in (*binary_rules, *unary_rules))

    def _cached_arange(self, n, device):
        if torch.compiler.is_compiling():
            return torch.arange(n, device=device)
        cache = self.__dict__.setdefault('_arange_cache', {})
        key = (int(n), device)
        t = cache.get(key)
        if t is None:
            t = cache[key] = torch.arange(n, device=device)
        return t

    def _cached_done_only(self, n, device):
        if torch.compiler.is_compiling():
            return torch.arange(n, device=device) == 1
        cache = self.__dict__.setdefault('_done_only_cache', {})
        key = (int(n), device)
        t = cache.get(key)
        if t is None:
            t = cache[key] = (self._cached_arange(n, device) == 1)
        return t

    @staticmethod
    def _cached_structural(n):
        return (True,) * int(n)

    def select_logits(self, logits, *, structural, replay_action=None, sample=False,
                      return_proposal=False):
        """The greatest legal action, or in training a draw at the compose
        temperature; a replayed action is taken as given."""
        probabilities=_masked_softmax_lastdim(logits)
        proposal_inverse = logits.new_zeros(logits.shape[0])
        action=structural_argmax(logits,structural)
        if self.training and sample and self.temperature>0:
            replayed_all = (
                replay_action is not None
                and not torch.compiler.is_compiling()
                and bool((replay_action >= 0).all())
            )
            if not replayed_all:
                noise=-torch.log(-torch.log(torch.rand_like(logits).clamp(torch.finfo(logits.dtype).tiny,1-torch.finfo(logits.dtype).eps)))
                action=(logits/self.temperature+noise).argmax(-1)
        if replay_action is not None:
            action=torch.where(replay_action>=0,replay_action,action)
        legal=torch.isfinite(logits.gather(1,action[:,None])).squeeze(1)
        result = (action, probabilities, legal)
        return (*result, proposal_inverse.detach()) if return_proposal else result

    def operator_runs(self, name):
        """Whether the operator ``name`` runs, a 0-dim bool tensor read from
        the language space's running flags (:meth:`LanguageSpace.runs`);
        None for a chooser with no language space, which gates nothing, as
        its compose menu gates no rule."""
        owner = getattr(self, '_rule_owner', None)
        return None if owner is None else owner.runs(name)

    def fragments_running(self):
        """Whether any fragment operator runs (:meth:`LanguageSpace.fragments_run`,
        a host read); False for a chooser with no language space or none held."""
        owner = getattr(self, '_rule_owner', None)
        return bool(self.fragment_kinds) if owner is None else owner.fragments_run()

    def choose_look(self, menu, can_look, *, replay_action=None,
                    rules=None, done_open=None, push_open=None, tree_open=None,
                    reverse_open=None, learned_legality=False, open_rows=None, draw=False, pipeline=None):
        """The compose loop's operator at one round: ``look`` (action 0,
        one look), ``done`` (action 1, the sentence closes) or a fragment
        (action ``2 + k`` for :attr:`fragment_kinds` ``[k]``, one look whose
        returned words are read as one node, :mod:`FragmentRead`).
        ``look`` and each fragment can be taken where ``can_look`` ``[B]``
        (a word is left) and it runs; ``done`` can always be taken where it
        runs. Their scores are their columns of the round's menu
        ``menu`` ``[B, R]``, Attention's score of every operator
        (:class:`AttentionNetwork.AttentionNetwork`), and none pays a cost:
        the choice is Attention's alone. Where one alone can be taken it is
        taken; where none, ``done`` is.

        ``push_open`` ``[B]`` bool offers ``enqueue``, where the row's last
        look took a unit no ``enqueue`` has placed and the tree has room for
        its leaf (``Attends._choose_round``) and ``enqueue`` runs: the last
        action of the choice, after the rules, scored by its own column of
        the same menu. A round that takes it makes no look: the unit is put
        on the tree (the grammar's arrival). Not given, or on a menu with
        no ``enqueue``, it is not on the round's choice.

        ``tree_open`` ``[B, T]`` bool offers the tree's operators
        (``LanguageSpace.TREE_OPERATORS``), each where the row
        has what it needs and the operator runs: the actions after ``enqueue``,
        each scored by its own column of the same menu. A round that takes
        one makes no look. Not given, or on a menu with none, they are not
        on the round's choice.

        ``rules`` ``[B, C]`` bool offers the compose rules, the binary rules
        and then the unary ones, each where the row's tree meets its need
        and the row has a slot free (``Attends._offered_rules``): rule ``j`` is
        action ``2 + K + j`` for ``K`` fragments, scored by its own column
        of the same menu. A round that takes a rule makes no look and does
        not close the sentence; the grammar applies that rule alone
        (``only_rule`` of :meth:`LanguageSpace.choose_operation`). Not given,
        no rule is on the round's choice. ``done_open`` ``[B]``: with the
        rules on the choice, ``done`` can also be taken where the grammar's
        closing could stop (no word is left and the tree fits its close),
        whether or not ``done`` runs: there ``done`` was the one operator
        that could be taken before the rules joined the choice, and the
        closing's rounds could stop.

        ``replay_action`` (``-1`` where none) takes the action it names. Every
        fragment is scored when it is available, with no self-target loss term.
        Returns
        the choice: ``action``, ``look`` ``[B]`` bool, ``looks`` (a look is
        made: look or a fragment), ``fragment`` (``k``, ``-1`` where none),
        ``enqueue`` ``[B]`` bool, ``tree`` (the tree operator's place in
        ``TREE_OPERATORS``, ``-1`` where none),
        ``eligible`` (more than one could be taken), ``probability`` of the
        action, ``proposal`` (the departure's inverse proposal, zero where
        none), ``logits`` and ``scores`` (every operator's, before what can
        be taken masks them); and ``rule`` (``j``, ``-1`` where none) with
        ``rule_kind`` (1 binary, 2 unary, 0 none) and ``rule_local`` (its
        place among its kind's rules)."""
        runs_look, runs_done = self.operator_runs('look'), self.operator_runs('done')
        row_open = can_look if not learned_legality else (
            torch.ones_like(can_look) if open_rows is None else open_rows.to(can_look.device))
        look_legal = row_open if runs_look is None else row_open & runs_look
        done_legal = torch.ones_like(can_look) if runs_done is None else runs_done.expand_as(can_look)
        if done_open is not None:
            done_legal = done_legal | done_open
        owner = getattr(self, '_rule_owner', None)
        K = len(self.fragment_kinds)
        fragments_run = (can_look.new_ones(K) if owner is None else owner.available_fragments())
        scores = menu.index_select(-1, self._look_menu_columns)
        legal = torch.cat((torch.stack((look_legal, done_legal), -1),
                           row_open[:, None] & fragments_run[None]), -1)
        looks = legal.shape[-1]
        done_only = self._done_only
        if rules is not None:
            scores = torch.cat((scores, menu.index_select(-1, self._rule_menu_columns)), -1)
            rules = rules.to(legal.device)
            if learned_legality and open_rows is not None:
                rules = rules & row_open[:, None]
            if replay_action is not None:
                # A rule the path replays was offered on the path it replays.
                columns = self._cached_arange(rules.shape[-1], legal.device)
                rules = rules | (columns[None] == (replay_action - looks)[:, None])
            legal = torch.cat((legal, rules), -1)
        pushes = legal.shape[-1]
        if push_open is not None and self._push_menu_column.numel():
            scores = torch.cat((scores, menu.index_select(-1, self._push_menu_column)), -1)
            runs_push = self.operator_runs('enqueue')
            push_source = row_open if learned_legality else push_open
            push_legal = push_source if runs_push is None else push_source & runs_push
            if replay_action is not None:
                # A push the path replays was offered on the path it replays.
                push_legal = push_legal | (replay_action == pushes)
            legal = torch.cat((legal, push_legal[:, None]), -1)
        trees = legal.shape[-1]
        if tree_open is not None and self._tree_menu_columns.numel():
            scores = torch.cat((scores, menu.index_select(-1, self._tree_menu_columns)), -1)
            if learned_legality:
                tree_runs = (owner.tree_runs().to(legal.device) if owner is not None
                             else torch.ones(tree_open.shape[-1], dtype=torch.bool, device=legal.device))
                tree_legal = row_open[:, None] & tree_runs[None]
            else:
                tree_legal = tree_open.to(legal.device)
            if replay_action is not None:
                # A tree operator the path replays was offered on the path it replays.
                columns = self._cached_arange(tree_legal.shape[-1], legal.device)
                tree_legal = tree_legal | (columns[None] == (replay_action - trees)[:, None])
            legal = torch.cat((legal, tree_legal), -1)
        reverses = legal.shape[-1]
        if reverse_open is not None and getattr(self, '_reverse_menu_columns', None) is not None and self._reverse_menu_columns.numel():
            scores = torch.cat((scores, menu.index_select(-1, self._reverse_menu_columns)), -1)
            reverse_legal = reverse_open.to(legal.device)
            if replay_action is not None:
                columns = self._cached_arange(reverse_legal.shape[-1], legal.device)
                reverse_legal = reverse_legal | (columns[None] == (replay_action - reverses)[:, None])
            legal = torch.cat((legal, reverse_legal), -1)
        done_only = self._cached_done_only(legal.shape[-1], legal.device)
        if learned_legality:
            legal = torch.where(row_open[:, None], legal, done_only)
        if pipeline is not None:
            from Attention import stage_choices
            idle, pending, act, *register = pipeline
            opened = torch.ones_like(can_look) if open_rows is None else open_rows.to(legal.device)
            legal = torch.where(opened[:, None] & legal.any(-1, keepdim=True), legal, done_only)
            return stage_choices(scores, legal, idle, pending, can_look, opened, push_open,
                                 looks, pushes, trees, reverses,
                                 trees + act if (act >= 0 and trees + act < reverses) else scores.shape[-1] + 1,
                                 self.temperature if draw and self.training else 0., *register)
        # With none legal, done closes the sentence.
        legal = torch.where(legal.any(-1, keepdim=True), legal, done_only)
        logits = scores.masked_fill(~legal, -torch.inf)
        eligible = legal.sum(-1) > 1
        # ``draw``: a round of the loop. In training it draws its choice at
        # the compose temperature; in evaluation, and at temperature zero,
        # it takes the greatest. Any other caller takes the greatest.
        action, probabilities, valid, proposal = self.select_logits(
            logits, structural=(True,) * logits.shape[-1],
            replay_action=replay_action, sample=bool(draw), return_proposal=True)
        action = torch.where(valid, action, legal.long().argmax(-1))
        if draw and self.training and self.temperature > 0:
            # One over the chance the draw gave what was taken, which is the
            # policy's own chance at temperature one. A supplied choice was
            # not drawn and has none.
            drawn = _masked_softmax_lastdim(logits.float() / self.temperature).gather(1, action[:, None])[:, 0].detach()
            proposal = torch.where(drawn > 0, drawn.clamp_min(torch.finfo(drawn.dtype).tiny).reciprocal(), 0.).to(proposal)
            if replay_action is not None:
                proposal = torch.where(replay_action >= 0, 0., proposal)
        fragment = torch.where((action >= 2) & (action < looks), action - 2, -1)
        push = (action == pushes) & (trees > pushes)
        tree = torch.where((action >= trees) & (action < reverses), action - trees, -1)
        reverse = torch.where(action >= reverses, action - reverses, -1)
        rule = torch.where((action >= looks) & (action < pushes), action - looks, -1)
        binary = rule < self.r_reduce
        return dict(action=action, look=action.eq(0), close=action.eq(1), looks=action.eq(0) | (fragment >= 0),
                    fragment=fragment, push=push, tree=tree, reverse=reverse, eligible=eligible,
                    probability=probabilities.gather(1, action[:, None])[:, 0],
                    proposal=proposal, logits=logits, scores=scores, rule=rule,
                    rule_kind=torch.where(rule < 0, 0, torch.where(binary, 1, 2)),
                    rule_local=torch.where(rule < 0, 0, torch.where(binary, rule, rule - self.r_reduce)))

    def thought_inputs(self, active, requests, *, operators=None, tree=None):
        """Thought locations use the compose scorer and its one categorical law.

        Each canonical role is an existing slot. The candidate's own role
        contents carry its arguments; numeric addresses are absent. Each
        request is scored by its operator's row of the menu, ``operators``
        naming each request's operator (its ``semantic_id``); a request whose
        operator is not named is scored by the thought phase's reserved row.
        ``tree`` ``[D]`` (:meth:`tree_read`), where given, is what the chooser
        reads of the row's STM tree, added to every row of the state read.
        """
        if active.roles.shape[-1] != self.d_model:
            raise ValueError('thought and compose must share the conceptual width')
        if not requests:
            raise ValueError('thought requires at least one legal candidate')
        from ThoughtReferences import evidence_pair_raw
        from ThoughtFeatures import semantic_metadata
        meanings = (active, *(active if request is None else request for request in requests))
        metadata = semantic_metadata(meanings)
        evidence = [evidence_pair_raw(m) for m in meanings]
        if not any(torch.is_tensor(v) for pair in evidence for v in pair):
            evidence = active.roles.new_tensor(evidence).unbind()
        def payload(meaning, semantics, raw_pair):
            roles = meaning.roles * meaning.role_mask.to(meaning.roles)[:, None]
            # Both independent poles are ordinary scorer inputs. Their two
            # positions are distinct, and no address is encoded as a number.
            if torch.is_tensor(raw_pair):
                poles_vec = raw_pair.to(roles)
            elif any(torch.is_tensor(x) for x in raw_pair):
                poles_vec = torch.stack([
                    x.detach().to(device=roles.device, dtype=roles.dtype) if torch.is_tensor(x)
                    else roles.new_tensor(float(x))
                    for x in raw_pair
                ])
            else:
                poles_vec = roles.new_tensor(raw_pair)
            poles = poles_vec[:, None].expand(2, self.d_model)
            pad = (-semantics.numel()) % self.d_model
            semantics = F.pad(semantics, (0, pad)).reshape(-1, self.d_model)
            return torch.cat((roles, poles, semantics), 0).detach()
        state = payload(active, metadata[0], evidence[0])[None]
        if tree is not None:
            state = state + tree.detach().to(state)[None, None]
        payloads = torch.stack([payload(m, s, pair)
                                for m, s, pair in zip(meanings[1:], metadata[1:], evidence[1:])])
        candidates = payloads.permute(1, 0, 2)[None]
        count = len(requests)
        phase = self.chooser.n_copy + self.r_reduce + self.r_apply + 3
        owner = getattr(self, '_rule_owner', None)
        names = () if owner is None else owner.rule_names
        named = operators if operators is not None else (None,) * count
        columns = self._columns([names.index(name) if name in names else -1 for name in named], state.device)
        rows = torch.where(columns >= 0, self._menu_rows.to(state.device).index_select(0, columns.clamp_min(0)), phase)
        stops = self._columns([request is None for request in requests], state.device, torch.bool)
        return state, candidates, rows, stops, columns

    def thought_logits(self, active, requests, *, operators=None, tree=None):
        """Inspect the same scores used by focused selection."""
        state, candidates, rows, stops, _ = self.thought_inputs(
            active, requests, operators=operators, tree=tree)
        return self.thought_menu(state, candidates, rows, stops)

    def thought_menu(self, state, candidates, rows, stops, legal=None):
        """Shared catalog, one resident request per lane and menu column.

        State [B, positions, D] and requests [B, positions, candidates, D]
        keep the same semantic slots as the scalar closing transaction.
        A missing request is masked independently for each stream.
        """
        pos = self.chooser._pos_emb(state.shape[1], state.device, state.dtype)
        stop = self.chooser._score(state, state, self.chooser.tool_embedding[:self.chooser.n_copy], pos)
        scores = self.chooser._score(state, candidates, self.chooser.table().index_select(0, rows), pos)
        # Position features distinguish the roles; reduction pools scores,
        # never operands or references into a replacement conceptual object.
        def pooled(values):
            # Padding the categorical metadata must not dilute the three
            # semantic roles on small-width models.
            return values[:, :3].mean(1)+values[:, 3:5].mean(1)+values[:, 5:].mean(1)
        logits = pooled(scores)
        logits = torch.where(stops[None], pooled(stop), logits)
        return logits if legal is None else logits.masked_fill(~legal, -torch.inf)

    def prime_bias(self, candidates, prime, orders):
        """The uncapped expectation prior in each candidate's own order."""
        return prime.bias(candidates[..., :self.d_model], orders)

    def rule_legality(self, x, *, depth=None, slots=1, allowance=None,
                      rounds_left=None, load_depth=None, reference_data=None,
                      previous_unary=None, closing=False, swap_ready=None, typed_menu=None):
        """``[B, C + 1]`` bool: the compose rules open at the end of the vine
        (without evaluating operators or scorer weights), and whether STOP is legal."""
        B, N, _ = x.shape
        if N < 1:
            raise ValueError("compose needs a nonempty static slab")
        device = x.device
        depth = torch.full((B,), N, dtype=torch.long, device=device) if depth is None else depth
        positions = torch.arange(N, device=device)[None, :]
        live = positions < depth[:, None]
        binary_ops = (tuple(range(self.r_reduce)) if reference_data is None
                      else reference_data.get('binary_ops', tuple(range(self.r_reduce))))
        unary_ops = (tuple(range(self.r_apply)) if reference_data is None
                     else reference_data.get('unary_ops', tuple(range(self.r_apply))))
        bi = self.variant_rules(self._binary_rule_index, binary_ops)
        ui = self.variant_rules(self._unary_rule_index, unary_ops)
        r_reduce, r_apply = len(binary_ops), len(unary_ops)
        swaps = self._pair_rewrite_rules.index_select(0, bi)
        binds = self._bind_rules.index_select(0, bi) & (reference_data is not None)
        deadline = torch.zeros_like(depth, dtype=torch.bool)
        needs_reduction = torch.zeros_like(depth, dtype=torch.bool)
        if rounds_left is not None:
            load = depth if load_depth is None else load_depth
            limit = slots if allowance is None else allowance
            limit_v = limit.to(device) if torch.is_tensor(limit) else limit
            rounds_v = rounds_left.to(device) if torch.is_tensor(rounds_left) else rounds_left
            required = (load - limit_v).clamp_min(0)
            needs_reduction = required > 0
            deadline = required >= rounds_v
        binary_ok = torch.ones((B, max(0, N - 1), r_reduce), dtype=torch.bool, device=device)
        unary_ok = torch.ones((B, N, r_apply), dtype=torch.bool, device=device)
        if reference_data is None:
            binary_ok = binary_ok & ~self._needs_cases[None, None]
            unary_ok = unary_ok & ~self._reference_leaf.index_select(0, ui)[None, None]
        else:
            binary_ok = binary_ok & reference_data['binary_valid']
            unary_ok = unary_ok & reference_data['unary_valid']
        if typed_menu is not None:
            binary_ok = binary_ok & typed_menu[0].index_select(-1, bi)
            unary_ok = unary_ok & typed_menu[1].index_select(-1, ui)
        owner = getattr(self, '_rule_owner', None)
        if owner is not None and len(owner._compose_binary_rules) == self.r_reduce \
                and len(owner._compose_unary_rules) == self.r_apply:
            binary_ok = binary_ok & owner.available_rules('compose_binary').index_select(0, bi)[None, None]
            unary_ok = unary_ok & owner.available_rules('compose_unary').index_select(0, ui)[None, None]
        ready = (torch.zeros_like(depth, dtype=torch.bool) if swap_ready is None
                 else swap_ready.reshape(-1).to(device=device, dtype=torch.bool))
        end_pair = live[:, 1:] & (positions[:, :-1] == depth[:, None] - 2)
        occupied = torch.where(binds[None, None], live.any(-1)[:, None, None], end_pair[..., None])
        occupied = torch.where(swaps[None, None], (ready[:, None] & (positions[:, :-1] == 0))[..., None], occupied)
        binary_ok = binary_ok & occupied & ~(binds[None, None] & deadline[:, None, None])
        if rounds_left is not None and (torch.is_tensor(closing) or closing):
            closing_mask = closing.to(device=device, dtype=torch.bool) if torch.is_tensor(closing) else True
            slots_eq_3 = (slots.to(device) == 3) if torch.is_tensor(slots) else (slots == 3)
            stranded = closing_mask & (load == 3) & slots_eq_3 & (rounds_v == 1)
            binary_ok = binary_ok & ~(stranded[:, None, None] & (~swaps & ~binds)[None, None])
        swap_legal = ~deadline[:, None].expand(-1, max(0, N - 1))
        if previous_unary is not None:
            import UnaryHistory
            previous_rule = UnaryHistory.last(previous_unary)
            swap_legal = swap_legal & ~((previous_rule[:, :-1] == -2) & (previous_rule[:, 1:] == -2))
        binary_ok = binary_ok & ~(swaps[None, None] & ~swap_legal[..., None])
        end = live & (positions == depth[:, None] - 1)
        unary_ok = unary_ok & end[..., None] & ~deadline[:, None, None]
        if previous_unary is not None and self.r_apply:
            excluded = self._unary_inverse_pairs[previous_rule.clamp(0, self.r_apply - 1)]
            excluded = excluded & (previous_rule >= 0)[..., None]
            excluded = excluded.index_select(-1, ui)
            unary_ok = unary_ok & ~excluded
        limit_stop = slots.to(device) if torch.is_tensor(slots) else slots
        stop_ok = ~((depth > limit_stop) | needs_reduction | deadline)
        open_binary = binary_ok.any(1).long()
        open_unary = unary_ok.any(1).long()
        return torch.cat((
            open_binary.new_zeros(B, self.r_reduce).index_add(1, bi.to(device), open_binary) > 0,
            open_unary.new_zeros(B, self.r_apply).index_add(1, ui.to(device), open_unary) > 0,
            stop_ok[:, None]), -1)

    def forward(self, x, *, depth=None, slots=1, active=None, sample=False,
                replay_action=None, what_ctx=None, op_prior=None, occupation=None,
                grammar_context=None, allowance=None,
                rounds_left=None, load_depth=None, reference_data=None,
                previous_unary=None, stop_exact=None, operand_activations=None,
                operand_content_activations=None, operand_identities=None, operand_orders=None, policy_grad=True,
                expectation_prime=None, candidate_orders=None, closing=False, symbol_read=None, swap_ready=None,
                only_rule=None, typed_menu=None):
        """One choice over the rules at the end of the vine (plan 2026-12-03,
        3.2 and 3.4): a binary rule needs the last two entries, a unary rule
        the last, and swap a node a binary rule made anywhere in the tree
        (``swap_ready`` ``[B]``, none where not given)."""
        B, N, D = x.shape
        if N < 1:
            raise ValueError("compose needs a nonempty static slab")
        depth = (torch.full((B,), N, dtype=torch.long, device=x.device)
                 if depth is None else depth)
        active = (depth > 0 if active is None else active.bool() & (depth > 0))
        positions = torch.arange(N, device=x.device)[None, :]
        live = positions < depth[:, None]
        x = torch.where(live[..., None], x, 0.)
        binary_ops = (tuple(range(self.r_reduce)) if reference_data is None
                      else reference_data.get('binary_ops', tuple(range(self.r_reduce))))
        unary_ops = (tuple(range(self.r_apply)) if reference_data is None
                     else reference_data.get('unary_ops', tuple(range(self.r_apply))))
        bi = self.variant_rules(self._binary_rule_index, binary_ops)
        ui = self.variant_rules(self._unary_rule_index, unary_ops)
        # A CPU replay can dispatch only the requested families. Retain
        # original columns for legality masks, variant routing and journals.
        replay = only_rule is not None
        selected_ops = None
        if replay and free(x):
            kind, local = only_rule
            requests = torch.stack((kind, local, active.long()), -1).tolist()  # free(x)
            replay = all(k or not live_row for k, _, live_row in requests)
            if replay:
                selected_ops = {(k, op) for k, op, live_row in requests if live_row}
        # Eager CPU masks just the compact operand slab. The compiled
        # path retains fixed widths and masks every statically present face.
        def masked(value, kind, indices):
            matches = (requested[:, None] == kind) & (local_rule[:, None] == indices.to(x.device)[None])
            selected = active[:, None] & ((requested[:, None] == 0) | matches)
            return torch.where(selected[:, None, :, None], value, .5)

        if only_rule is not None and reference_data is not None:
            requested, local_rule = (v.to(x.device) for v in only_rule)
            if selected_ops is None:
                reference_data = dict(reference_data, left=masked(reference_data['left'], 1, bi),
                                      right=masked(reference_data['right'], 1, bi),
                                      unary=masked(reference_data['unary'], 2, ui))
        if selected_ops is None:
            binary = self._stacked_reduced(x, grammar_context, reference_data, operand_activations)
            unary = self._stacked_applied(x, grammar_context, reference_data)
        else:
            def selected_faces(kind, ops, keys, activations=None):
                cols = tuple(i for i, op in enumerate(ops) if (kind, op) in selected_ops)
                out = x.new_zeros(B, N - (kind == 1), len(ops), D)
                if not cols:
                    return out
                index = self._columns(cols, x.device)
                layout = tuple(ops[i] for i in cols)
                data = None
                if reference_data is not None:
                    data = dict(reference_data)
                    ids = (bi if kind == 1 else ui).index_select(0, index)
                    for key in keys:
                        if key in data and torch.is_tensor(data[key]):
                            value = data[key].index_select(2, index)
                            data[key] = masked(value, kind, ids) if key in ('left', 'right', 'unary') else value
                    data['binary_ops' if kind == 1 else 'unary_ops'] = layout
                values = (self._stacked_reduced(x, grammar_context, data, activations, layout)
                          if kind == 1 else self._stacked_applied(x, grammar_context, data, layout))
                return out.index_copy(2, index, values)
            binary_keys = ('left', 'right', 'binary_refs', 'binary_valid', 'case_weights')
            binary = selected_faces(1, binary_ops, binary_keys, operand_activations)
            unary = selected_faces(2, unary_ops, ('unary',))
        r_reduce, r_apply = len(binary_ops), len(unary_ops)
        swaps = self._pair_rewrite_rules.index_select(0, bi)
        # Only a reference menu carries bind's variants; the first of a bind
        # rule's variants is its dummy (ReferenceContext.prepare_operands).
        binding = reference_data is not None and any(self.bind_rules[i] for i in binary_ops)
        binds = self._bind_rules.index_select(0, bi) & (reference_data is not None)
        binary_dummy = binds & torch.cat((binds[:1] | True, bi[1:] != bi[:-1]))
        content = x[..., :self.d_model]
        if symbol_read is None:
            symbol_read = getattr(self, '_symbol_expectation_read', None)
        what_ctx = getattr(self, '_what_context', None) if what_ctx is None else what_ctx
        score_context = what_ctx
        # Only a sampled departure owns a policy graph. Other chooser
        # probabilities are observations; their selected operators still train.
        # ``policy_grad`` may be the round's tensor flag (a departure is at
        # this round): the scores then keep their graph only where it holds.
        # A unique end position has no alternative to rank. Only bind
        # positions and repeated reference variants need learned logits.
        narrow = replay
        def ranked_columns(kind, ops):
            return tuple(i for i, op in enumerate(ops)
                         if (selected_ops is None or (kind, op) in selected_ops)
                         and (ops.count(op) > 1 or (kind == 1 and binding and self.bind_rules[op])))
        ranked_b = ranked_columns(1, binary_ops) if narrow else ()
        ranked_u = ranked_columns(2, unary_ops) if narrow else ()
        single_only_rule = narrow and not ranked_b and not ranked_u
        with torch.set_grad_enabled(torch.is_grad_enabled() and policy_grad is not False):
            reference_contexts = ({}, {})
            if (not single_only_rule and reference_data is not None and reference_data.get('binding_choices')
                    and hasattr(self.chooser, 'reference_choice')):
                def reference_context(label, kind, keys, columns, ids):
                    if narrow and not columns:
                        return {}
                    index = self._columns(columns, x.device) if narrow else None
                    def take(key):
                        value = reference_data[key]
                        return value if index is None else value.index_select(2, index)
                    operands = tuple(take(key) for key in keys)
                    if selected_ops is not None:
                        local_ids = ids.index_select(0, index)
                        operands = tuple(masked(value, kind, local_ids) for value in operands)
                    if kind == 2:
                        operands = (*operands, torch.zeros_like(operands[0]))
                    choices = take(label + '_choices')
                    signs = (choices == -2).to(x.dtype) - (choices == 0).to(x.dtype)
                    parts = tuple(value[..., :self.d_model] * signs[..., i, None]
                                  for i, value in enumerate(operands))
                    return dict(reference_ctx=torch.cat((*parts, take(label + '_found').to(x.dtype)), -1))
                reference_contexts = (
                    reference_context('binary', 1, ('left', 'right'), ranked_b, bi),
                    reference_context('unary', 2, ('unary',), ranked_u, ui))
            # The chooser reads how much is left of the budget in hand as a
            # sinusoidal code; the load left is a path cost it can learn.
            if single_only_rule:
                stop_scores = content.new_zeros(B, N, 1)
                binary_scores = content.new_zeros(B, max(N - 1, 0), r_reduce)
                unary_scores = content.new_zeros(B, N, r_apply)
                score_delta = None
            else:
                budget = (None if rounds_left is None else
                          budget_code(self._budget_encoding, rounds_left, x.shape[0], device=x.device, dtype=x.dtype))
                if narrow:
                    stop_scores = content.new_zeros(B, N, 1)
                    def rank(values, ids, columns, context, score, source=content, **kwargs):
                        result = content.new_zeros(values.shape[:-1])
                        if not columns:
                            return result
                        index = self._columns(columns, x.device)
                        _, scores = score(source, values.index_select(2, index)[..., :self.d_model],
                                          what_ctx=score_context, op_indices=ids.index_select(0, index),
                                          budget=budget, **kwargs, **context)
                        return result.index_copy(2, index, scores.to(result))
                    binary_scores = rank(binary, bi, ranked_b, reference_contexts[0], self.chooser.score_binary)
                    unary_scores = rank(unary, ui, ranked_u, reference_contexts[1], self.chooser.score_unary,
                                        op_offset=self.r_reduce)
                else:
                    stop_scores, binary_scores = self.chooser.score_binary(
                        content, binary[..., :self.d_model], what_ctx=score_context,
                        op_indices=bi, budget=budget, **reference_contexts[0])
                    _, unary_scores = self.chooser.score_unary(
                        content, unary[..., :self.d_model], what_ctx=score_context,
                        op_offset=self.r_reduce, op_indices=ui, budget=budget, **reference_contexts[1])
                score_delta = None
                if symbol_read is not None and symbol_read.strength > 0.:
                    # Identify before attenuation. Composed operands have presence
                    # and leaves their projection coefficient; S is one
                    # scalar on this consumer view and never mutates either.
                    operand_gain = symbol_read.gains(x, live, identities=operand_identities, orders=operand_orders)
                    # Activation-aware operators also consume S. Their content
                    # candidates are scored beside the raw identity candidates;
                    # only the latter may be selected into STM or the journal.
                    content_activations = operand_content_activations
                    if content_activations is None:
                        raw_activation = x.ne(0).any(-1).to(x) if operand_activations is None else operand_activations
                        content_activations = raw_activation * operand_gain
                    content_binary = (self._stacked_reduced(x, grammar_context, reference_data, content_activations)
                                      if selected_ops is None else selected_faces(1, binary_ops, binary_keys,
                                                                                  content_activations))
                    split = binary.shape[1]*binary.shape[2]
                    binary_orders = None if candidate_orders is None else candidate_orders[:, :split]
                    unary_orders = None if candidate_orders is None else candidate_orders[:, split:-1]
                    binary_gain = symbol_read.gains(binary.flatten(1,2), orders=binary_orders).reshape(binary.shape[:-1])
                    unary_gain = symbol_read.gains(unary.flatten(1,2), orders=unary_orders).reshape(unary.shape[:-1])
                    dimmed = content * operand_gain.detach()[...,None]
                    if narrow:
                        stop_content = stop_scores
                        binary_content = rank(content_binary * binary_gain.detach()[..., None], bi, ranked_b,
                                              reference_contexts[0], self.chooser.score_binary, dimmed)
                        unary_content = rank(unary * unary_gain.detach()[..., None], ui, ranked_u,
                                             reference_contexts[1], self.chooser.score_unary, dimmed,
                                             op_offset=self.r_reduce)
                    else:
                        stop_content, binary_content = self.chooser.score_binary(dimmed,
                            content_binary[..., :self.d_model]*binary_gain.detach()[...,None], what_ctx=score_context,
                            op_indices=bi, budget=budget, **reference_contexts[0])
                        _, unary_content = self.chooser.score_unary(dimmed,
                            unary[..., :self.d_model]*unary_gain.detach()[...,None], what_ctx=score_context,
                            op_offset=self.r_reduce, op_indices=ui, budget=budget, **reference_contexts[1])
                    stop_delta = ((stop_content-stop_scores).squeeze(-1)*live).sum(-1)/depth.clamp_min(1)
                    score_delta = torch.cat(((binary_content-binary_scores).flatten(1),
                        (unary_content-unary_scores).flatten(1), stop_delta[:,None]), -1)
            if occupation is not None:
                inputs = self.argument_inputs.to(x.device)
                left = inputs[:self.r_reduce, 0].index_select(0, bi)
                right = inputs[:self.r_reduce, 1].index_select(0, bi)
                unary_input = inputs[self.r_reduce:, 0].index_select(0, ui)
                pair_occupation = (occupation[:, :-1].index_select(-1, left)
                                   + occupation[:, 1:].index_select(-1, right))
                # The field operand has no word occupation. Bind's mention
                # is the newest stack chunk even at depth one; an older
                # stack neighbour must not contribute to its score.
                newest = (depth-1).clamp_min(0)
                mention_occupation = occupation.gather(1,newest[:,None,None].expand(
                    -1,1,occupation.shape[-1])).index_select(-1,left)
                binary_scores = binary_scores + torch.where(binds[None,None],mention_occupation,pair_occupation)
                unary_scores = unary_scores + occupation.index_select(-1, unary_input)
            if op_prior is not None:
                binary_scores = binary_scores + op_prior.index_select(-1, bi).detach().to(binary_scores)
        if policy_grad is True:
            pass
        elif policy_grad is False:
            stop_scores = None if stop_scores is None else stop_scores.detach()
            binary_scores = None if binary_scores is None else binary_scores.detach()
            unary_scores = None if unary_scores is None else unary_scores.detach()
            score_delta = None if score_delta is None else score_delta.detach()
        else:
            policy_gate = policy_grad if torch.is_tensor(policy_grad) and policy_grad.device == x.device else torch.as_tensor(policy_grad, device=x.device)
            def gated(value):
                return None if value is None else torch.where(policy_gate, value, value.detach())
            stop_scores, binary_scores, unary_scores, score_delta = (
                gated(stop_scores), gated(binary_scores), gated(unary_scores), gated(score_delta))
        deadline = torch.zeros_like(depth, dtype=torch.bool)
        needs_reduction = torch.zeros_like(depth, dtype=torch.bool)
        if rounds_left is not None:
            # A serial candidate sees two operands, but load/deadline apply
            # to the entire STM. Parallel candidates already see that depth.
            load = depth if load_depth is None else load_depth
            limit = slots if allowance is None else allowance
            limit_v = limit.to(x.device) if torch.is_tensor(limit) else limit
            rounds_v = rounds_left.to(x.device) if torch.is_tensor(rounds_left) else rounds_left
            required = (load - limit_v).clamp_min(0)
            needs_reduction = required > 0
            deadline = required >= rounds_v
        if reference_data is None:
            binary_scores = binary_scores.masked_fill(self._needs_cases[None, None], -torch.inf)
            unary_scores = unary_scores.masked_fill(self._reference_leaf.index_select(0, ui)[None, None], -torch.inf)
        if reference_data is not None:
            binary_scores = binary_scores.masked_fill(~reference_data['binary_valid'], -torch.inf)
            unary_scores = unary_scores.masked_fill(~reference_data['unary_valid'], -torch.inf)
            binary_scores = torch.where(binary_dummy[None, None] & reference_data['binary_valid']
                                        & torch.isfinite(binary_scores), 0., binary_scores)
        if typed_menu is not None:
            binary_scores = binary_scores.masked_fill(~typed_menu[0].index_select(-1, bi), -torch.inf)
            unary_scores = unary_scores.masked_fill(~typed_menu[1].index_select(-1, ui), -torch.inf)
        owner = getattr(self, '_rule_owner', None)
        if owner is not None and len(owner._compose_binary_rules) == self.r_reduce \
                and len(owner._compose_unary_rules) == self.r_apply:
            # A rule not yet taught is on no menu (§19.135, 6).
            binary_scores = binary_scores.masked_fill(
                ~owner.available_rules('compose_binary').index_select(0, bi)[None, None], -torch.inf)
            unary_scores = unary_scores.masked_fill(
                ~owner.available_rules('compose_unary').index_select(0, ui)[None, None], -torch.inf)
        # Rules act at the end of the vine: a binary rule on its last two
        # entries, bind on its last; swap needs a node a binary rule made.
        ready = (torch.zeros_like(depth, dtype=torch.bool) if swap_ready is None
                 else swap_ready.reshape(-1).to(device=x.device, dtype=torch.bool))
        end_pair = live[:, 1:] & (positions[:, :-1] == depth[:, None] - 2)
        occupied = torch.where(binds[None, None], live.any(-1)[:, None, None], end_pair[..., None])
        occupied = torch.where(swaps[None, None], (ready[:, None] & (positions[:, :-1] == 0))[..., None], occupied)
        binary_scores = binary_scores.masked_fill(~occupied, -torch.inf)
        binary_scores = binary_scores.masked_fill(binds[None,None] & deadline[:,None,None],-torch.inf)
        if rounds_left is not None and (torch.is_tensor(closing) or closing):
            # A relative field can close at three slots. A reduction to two
            # needs a further round to reach one, even though three fits now.
            slots_eq_3 = (slots.to(x.device) == 3) if torch.is_tensor(slots) else (slots == 3)
            stranded = closing & (load == 3) & slots_eq_3 & ((rounds_left.to(x.device) if torch.is_tensor(rounds_left) else rounds_left) == 1)
            binary_scores = binary_scores.masked_fill(stranded[:, None, None] & (~swaps & ~binds)[None, None], -torch.inf)
        # Swap cannot meet a deletion deadline.
        swap_legal = ~deadline[:, None].expand(-1, N - 1)
        import UnaryHistory
        if previous_unary is not None:
            previous_rule = UnaryHistory.last(previous_unary)
            swap_legal &= ~((previous_rule[:,:-1] == -2) & (previous_rule[:,1:] == -2))
        binary_scores = binary_scores.masked_fill(swaps[None,None] & ~swap_legal[...,None], -torch.inf)
        end = live & (positions == depth[:, None] - 1)
        unary_scores = unary_scores.masked_fill(~end[..., None] | deadline[:, None, None], -torch.inf)
        if previous_unary is not None and self.r_apply:
            excluded = self._unary_inverse_pairs[previous_rule.clamp(0, self.r_apply - 1)]
            excluded = excluded & (previous_rule >= 0)[..., None]
            excluded = excluded.index_select(-1, ui)
            unary_scores = unary_scores.masked_fill(excluded, -torch.inf)
        stop = (stop_scores.squeeze(-1) * live).sum(-1) / depth.clamp_min(1)
        limit_stop = slots.to(x.device) if torch.is_tensor(slots) else slots
        # In a small STM a relative row can fit while the next-word slot is
        # still occupied. Early STOP must also satisfy the phase allowance.
        stop = stop.masked_fill((depth > limit_stop) | needs_reduction | deadline, -torch.inf)
        # The rules this choice can take as the tree stands (``[B, C]``, the
        # binary rules and then the unary ones): a rule with a variant open
        # at the end of the vine. The loop's round offers these. A last
        # column is whether this choice could stop.
        open_binary = torch.isfinite(binary_scores).any(1).long()
        open_unary = torch.isfinite(unary_scores).any(1).long()
        rule_legal = torch.cat((
            open_binary.new_zeros(B, self.r_reduce).index_add(1, bi.to(x.device), open_binary) > 0,
            open_unary.new_zeros(B, self.r_apply).index_add(1, ui.to(x.device), open_unary) > 0,
            torch.isfinite(stop)[:, None]), -1)
        if only_rule is not None:
            # The round has taken its rule from the one menu
            # (``only_rule``: its kind, 1 binary or 2 unary, 0 none, and its
            # place among its kind's rules, each ``[B]``): every other rule is
            # off this choice, and so is stopping where the rule can be taken.
            # Which of the rule's variants is taken is still this choice's.
            kind, local = (value.to(x.device) for value in only_rule)
            demanded = kind > 0
            keep_binary = (kind == 1)[:, None, None] & (bi.to(x.device)[None, None] == local[:, None, None])
            keep_unary = (kind == 2)[:, None, None] & (ui.to(x.device)[None, None] == local[:, None, None])
            binary_scores = binary_scores.masked_fill(demanded[:, None, None] & ~keep_binary, -torch.inf)
            unary_scores = unary_scores.masked_fill(demanded[:, None, None] & ~keep_unary, -torch.inf)
            possible = (torch.isfinite(binary_scores).flatten(1).any(-1)
                        | torch.isfinite(unary_scores).flatten(1).any(-1))
            stop = stop.masked_fill(demanded & possible, -torch.inf)
            stop = torch.where(demanded & ~possible, torch.zeros_like(stop), stop)
        logits = torch.cat((binary_scores.reshape(B, -1),
                            unary_scores.reshape(B, -1), stop[:, None]), -1)
        # Credit always uses the model's own distribution over legal actions;
        # sampling temperature does not change it.
        flags = (tuple(self.structural_ops[i] for i in binary_ops) * (N - 1)
                 + tuple(self.unary_structural_ops[i] for i in unary_ops) * N + (True,))
        nb = (N - 1) * r_reduce
        nu = N * r_apply
        candidates = torch.cat((binary.reshape(B, nb, D), unary.reshape(B, nu, D),
                                x.new_zeros(B, 1, D)), 1)
        if score_delta is not None:
            logits = logits + score_delta
        prime = (getattr(self, '_expectation_prime', None) if expectation_prime is None
                 else expectation_prime)
        if prime is not None:
            if candidate_orders is None:
                raise ValueError('expectation priming requires candidate orders')
            bias = self.prime_bias(candidates, prime, candidate_orders)
            logits = logits + bias
        if reference_data is not None:
            # The dummy has no learned score, including expectation bias.
            # Preserve every eligibility/deadline decision already applied.
            fixed = torch.cat((binary_dummy.expand(N-1, -1).reshape(-1), binary_dummy.new_zeros(nu + 1)))[None]
            fixed_score = torch.zeros_like(logits)
            logits = torch.where(fixed & torch.isfinite(logits), fixed_score, logits)
        action, probabilities, has_choice = self.select_logits(logits, structural=flags,
            replay_action=replay_action, sample=sample)
        # At the closing a stream may hold trees that no declared rule joins;
        # it ends there unreduced, and the sentence's closing writes it as
        # silence. Before the closing every round has a legal act.
        if closing is not True:
            torch._assert_async((~active | has_choice | closing).all(),
                                "compose has no legal alternative at the selected exploration round")
        active = active & has_choice
        is_binary = active & (action < nb)
        is_unary = active & (action >= nb) & (action < nb + nu)
        is_transpose = is_binary & swaps[action.clamp_max(max(0, nb-1)) % max(1,r_reduce)] if r_reduce else torch.zeros_like(is_binary)
        kind = torch.where(is_transpose, 3, torch.where(is_binary, 1, torch.where(is_unary, 2, 0)))
        position = torch.where(is_binary, action // max(1, r_reduce),
                               (action - nb) // max(1, r_apply)).clamp(0, N - 1)
        b_index = bi[action % r_reduce] if r_reduce else torch.zeros_like(action)
        u_index = ui[(action - nb) % r_apply] if r_apply else torch.zeros_like(action)
        local_op = torch.where(is_binary, b_index, u_index)
        # Advanced indexing saves only the two indices for backward.
        # gather retains all unchosen vectors on every round.
        streams = torch.arange(B, device=action.device)
        chosen = candidates[streams, action]
        probability = probabilities.gather(1, action[:, None])
        is_bind = is_binary & binds[action.clamp_max(max(0,nb-1)) % max(1,r_reduce)] if r_reduce else torch.zeros_like(is_binary)
        position = torch.where(is_bind,(depth-1).clamp_min(0),position)
        folding = is_binary & ~is_transpose & ~is_bind
        next_depth = depth - folding.long()
        # A single deletion/rewrite, not tile compaction or a length DP.
        source = positions.expand(B, N) + (folding[:, None] & (positions > position[:, None])).long()
        base = x.gather(1, source.clamp_max(N - 1)[..., None].expand(B, N, D))
        selected = (is_binary | is_unary)[:, None] & (positions == position[:, None])
        path = torch.where(selected[..., None], chosen[:, None], base)
        hard = torch.where(selected[..., None], chosen.detach()[:, None], base)
        swap_source = torch.where(positions == position[:,None], position[:,None]+1,
            torch.where(positions == position[:,None]+1, position[:,None], positions)).clamp_max(N-1)
        swapped = x.gather(1, swap_source[...,None].expand(B,N,D))
        path = torch.where(is_transpose[:,None,None], swapped, path)
        hard = torch.where(is_transpose[:,None,None], swapped, hard)
        path = torch.where((active & (kind == 0))[:, None, None], x, path)
        path = torch.where((positions < next_depth[:, None])[..., None], path, 0.)
        hard = torch.where((positions < next_depth[:, None])[..., None], hard, 0.)
        routing = dict(action=torch.where(active, action, -1), kind=kind, position=position, op=local_op,
                       depth=next_depth, probabilities=probabilities, logits=logits,
                       probability=probability.squeeze(-1), candidate=chosen,
                       stopped=active & (kind == 0), valid=active, bind=is_bind,
                       binary_probabilities=probabilities[:, :nb].reshape(B, N - 1, r_reduce),
                       unary_probabilities=probabilities[:, nb:nb + nu].reshape(B, N, r_apply))
        history = (torch.full((B, N), -1, device=x.device, dtype=torch.long)
                   if previous_unary is None else previous_unary)
        history = history.gather(1, source.clamp_max(N - 1))
        prior_history = history
        history = torch.where(selected, torch.where(is_unary[:, None],
            UnaryHistory.applied(history, local_op[:, None]), -1), history)
        swapped_history = prior_history.gather(1, swap_source)
        swap_history = torch.where((positions == position[:,None]) | (positions == position[:,None]+1),
            UnaryHistory.transposed(swapped_history), history)
        history = torch.where(is_transpose[:,None], swap_history, history)
        routing['previous_unary'] = torch.where(positions < next_depth[:, None], history, -1)
        routing['rule_legal'] = rule_legal & (depth > 0)[:, None] & (
            True if active is None else active.reshape(B, 1))
        if reference_data is not None:
            b_operands = torch.stack((reference_data['left'], reference_data['right']), -2)
            u_operands = torch.stack(
                (reference_data.get('unary_own', reference_data['unary']),
                 reference_data.get('unary_record', torch.zeros_like(reference_data['unary']))), -2)
            operands = torch.cat((b_operands.reshape(B, nb, 2, D),
                                 u_operands.reshape(B, nu, 2, D), x.new_zeros(B, 1, 2, D)), 1)
            routing['operands'] = operands[streams, action]
            for label in ('refs', 'relations', 'resolved', 'requested_orders'):
                b = reference_data['binary_' + label].reshape(B, nb, 2)
                u = reference_data['unary_' + label].reshape(B, nu, 2)
                values = torch.cat(
                    (b, u, torch.zeros((B, 1, 2), device=b.device, dtype=b.dtype)), 1)
                routing[label] = values.gather(1, action[:, None, None].expand(B, 1, 2))[:, 0]
            identities = torch.cat((reference_data['binary_refs'][...,1].reshape(B,nb),
                torch.full((B,nu+1),-1,device=x.device,dtype=torch.long)),-1)
            selected_chunks = torch.cat((reference_data['binary_choices'][...,1].reshape(B,nb),
                torch.full((B,nu+1),-1,device=x.device,dtype=torch.long)),-1)
            routing['identity'] = torch.where(is_bind,identities.gather(1,action[:,None])[:,0],-1)
            routing['chunk'] = torch.where(is_bind,selected_chunks.gather(1,action[:,None])[:,0],-1)
        return hard, path, routing

    def derive(self, x, *, slots=1, rounds, depth=None, greedy=False,
               what_ctx=None, grammar_context=None):
        """Reduce ``x`` for up to ``rounds`` rounds, one derivation per row."""
        B, N, _ = x.shape
        depth = (torch.full((B,), N, dtype=torch.long, device=x.device)
                 if depth is None else depth)
        active = depth > 0
        used = torch.zeros_like(depth)
        history = torch.full((B, N), -1, device=x.device, dtype=torch.long)
        actions = torch.full((B, int(rounds)), -1, device=x.device, dtype=torch.long)
        traces = []
        for i in range(int(rounds)):
            _, next_x, route = self(
                x, depth=depth, slots=slots, active=active, sample=not greedy,
                what_ctx=what_ctx,
                grammar_context=grammar_context, allowance=slots, rounds_left=int(rounds) - i, closing=True,
                previous_unary=history)
            actions = actions.scatter(1, torch.full((B, 1), i, device=x.device, dtype=torch.long),
                                      torch.where(active, route['action'], actions[:, i])[:, None])
            used = used + (active & route['valid']).long()
            x = torch.where(active[:, None, None], next_x, x)
            depth = torch.where(active, route['depth'], depth)
            history = torch.where(active[:, None], route['previous_unary'], history)
            active = active & route['valid'] & ~route['stopped']
            traces.append(route)
        return dict(value=x, depth=depth, actions=actions, used=used,
                    complete=depth <= torch.as_tensor(slots, device=x.device),
                    traces=traces)


    def _witness_batch(self, operations, data, context):
        """Group the parameter-free sum faces, preserving each span and order.

        The menu layout is static. Each column still sees its own masked
        operands, even for mixed requests and repeated reference variants.
        Marker networks are grouped separately on the unary side.
        """
        if data is None or context is None:
            return ()
        columns = []
        layers = []
        for column, local in enumerate(operations):
            op = self.ops[local]
            layer = getattr(op, 'gl', None)
            if (type(layer) in (InternalIdentityLayer, ExternalIdentityLayer, ReferentialIdentityLayer,
                                OverlapLayer, UnderlapLayer, ComplementLayer, ConnectedLayer)
                    and layer.meaning_layout is not None and layer.meaning_rule == 'sum'
                    and layer.meaning_layout[1] == data['left'].shape[-1]):
                columns.append(column)
                layers.append(layer)
        if len(columns) < 2 or any(layer.meaning_layout != layers[0].meaning_layout or
                                   layer.percept_band != layers[0].percept_band for layer in layers):
            return ()
        from FormCentroids import selected, WholeRead
        indices = self._columns(columns, data['left'].device)
        left, right = (layers[0].content_operand(data[key].index_select(2, indices))
                       for key in ('left', 'right'))
        _structural_face_phase(layers[0], (left, right), context=context, phase='compose')
        # Form eligibility is rule-specific even though meaning composition
        # is identical. Keep that dimension distinct from the position axis.
        whole = None
        if context.form_context is not None:
            spans = [selected(context.form_context, 2, left[:, :, i], layer)
                     for i, layer in enumerate(layers)]
            whole = WholeRead(*(torch.stack([span[j] for span in spans], 2) for j in range(3)))
        counts = context.leaf_counts
        if counts is not None:
            counts = tuple(n[..., None, None] if torch.is_tensor(n) and n.ndim == 2 else n
                           for n in counts)
        values = layers[0].compose_blocks(None, left, right, counts=counts, whole=whole)
        return tuple(operations[i] for i in columns), indices, assert_cube(values)

    def _stacked_reduced(self, x, grammar_context=None, reference_data=None, activations=None, layout=None):
        """Candidate operators consume their own resolved operands."""
        operations = (layout if layout is not None else tuple(range(self.r_reduce)) if reference_data is None
                      else reference_data.get('binary_ops', tuple(range(self.r_reduce))))
        if x.shape[1] < 2 or not operations:
            return x.new_zeros(x.shape[0], max(0, x.shape[1] - 1), len(operations), x.shape[-1])
        batch = self._witness_batch(operations, reference_data, grammar_context)
        if batch or (reference_data is not None and len(set(operations)) < len(operations)):
            B, P, R, D = reference_data['left'].shape
            result = x.new_zeros(B, P, R, D)
            if batch:
                result = result.index_copy(2, batch[1], batch[2])
            for local in dict.fromkeys(operations):
                if batch and local in batch[0]:
                    continue
                columns = self._variant_columns(operations, local, x.device)
                count = len(columns)
                implementation = getattr(self.ops[local], 'gl', self.ops[local])
                if (callable(getattr(implementation, 'compose_with_context', None))
                        or (grammar_context is not None and getattr(implementation, 'case_head_role', 0))):
                    # Contextual operators index the original live slab by
                    # pair position. Keep that axis separate from variants.
                    for column in columns.unbind():
                        one = column.reshape(1)
                        selected = dict(reference_data, binary_ops=(local,))
                        for key in ('left', 'right', 'binary_refs', 'binary_valid', 'case_weights'):
                            if key in reference_data:
                                selected[key] = reference_data[key].index_select(2, one)
                        value = self._stacked_reduced(x, grammar_context, selected, activations)
                        result = result.index_copy(2, one, value)
                    continue
                grouped = dict(reference_data, binary_ops=(local,))
                for key in ('left', 'right', 'binary_refs', 'binary_valid', 'case_weights'):
                    if key in reference_data:
                        value = reference_data[key].index_select(2, columns)
                        grouped[key] = value.reshape(B, P * count, 1, *value.shape[3:])
                if activations is not None:
                    grouped['_left_activation'] = activations[:, :-1, None].expand(B,P,count).reshape(B,P*count)
                    grouped['_right_activation'] = activations[:, 1:, None].expand(B,P,count).reshape(B,P*count)
                values = self._stacked_reduced(x, grammar_context, grouped, activations)
                result = result.index_copy(2, columns, values.reshape(B,P,count,D))
            return result
        result = []
        for i, local in enumerate(operations):
            op = self.ops[local]
            left = x[:, :-1] if reference_data is None else reference_data['left'][:, :, i]
            right = x[:, 1:] if reference_data is None else reference_data['right'][:, :, i]
            selected_context = grammar_context
            if (getattr(getattr(op, 'gl', op), 'case_head_role', 0)
                    and getattr(getattr(op, 'gl', op), 'meaning_layout', None) is None):
                if (reference_data is None or grammar_context is None
                        or reference_data.get('case_bank') is None):
                    result.append(torch.zeros_like(left))
                    continue
                from dataclasses import replace
                from CaseSelection import SelectedCases
                selected_context = replace(grammar_context, selected_cases=SelectedCases(
                    reference_data['case_bank'].codes,
                    reference_data['case_weights'][:, :, i],
                    reference_data['binary_valid'][:, :, i]))
            implementation = getattr(op, 'gl', op)
            if getattr(implementation,'rule_name',None) == 'bind' and reference_data is not None:
                result.append(implementation.forward(left,right,dummy=reference_data['binary_refs'][:,:,i,1] == 0))
                continue
            if grammar_context is not None and hasattr(implementation,'content_operand'):
                left,right = implementation.content_operand(left),implementation.content_operand(right)
            if (getattr(implementation, 'uses_operand_activation', False)
                    and getattr(implementation, 'meaning_layout', None) is None):
                if selected_context is not None:
                    _structural_face_phase(implementation, (left, right), context=selected_context, phase='compose')
                value = implementation.compose(left, right,
                    left_activation=(reference_data['_left_activation'] if reference_data is not None and
                        '_left_activation' in reference_data else None if activations is None else activations[:, :-1]),
                    right_activation=(reference_data['_right_activation'] if reference_data is not None and
                        '_right_activation' in reference_data else None if activations is None else activations[:, 1:]))
            else:
                value = (op.forward_with_grammar_context(left, right, x, context=selected_context)
                          if grammar_context is not None and hasattr(op, 'forward_with_grammar_context')
                          else op.forward_with_context(left, right, x) if hasattr(op, 'forward_with_context')
                          else op(left, right))
            if (reference_data is not None
                    and getattr(getattr(op, 'gl', op), 'same_reference_idempotent', False)
                    and getattr(getattr(op, 'gl', op), 'meaning_layout', None) is None):
                refs = reference_data['binary_refs'][:, :, i]
                same = (refs[..., 0] == refs[..., 1]) & (refs[..., 0] != -1) & (refs[..., 0] != 0)
                from MeaningCodes import repeated_symbol
                layout = getattr(implementation, 'meaning_layout', None)
                width = layout[0] if layout is not None and layout[1] == left.shape[-1] else None
                repeated = repeated_symbol(left, width,
                    reference_data.get('_left_activation', None if activations is None else activations[:, :-1]))
                value = torch.where(same[..., None], repeated, value)
            if grammar_context is not None:
                assert_cube(value)
            result.append(value)
        return torch.stack(result, 2)



    def _marker_batch(self, operations, x, data, context):
        from SigmaPi4 import SigmaPi4Stack, SequentialHouseholder, batched_marker_stacks
        from MeaningKernels import exact_initial
        columns, layers = [], []
        for i, local in enumerate(operations):
            layer = getattr(self.unary_ops[local], 'gl', None)
            if type(layer) is _MarkerKernel and isinstance(layer.stack, SigmaPi4Stack):
                columns.append(i)
                layers.append(layer)
        if len(columns) < 2:
            return ()
        stacks = [layer.stack for layer in layers]
        layout = layers[0].meaning_layout
        if any(layer.meaning_layout != layout for layer in layers):
            return ()
        def signature(stack):
            shapes = []
            for stage in stack.stages:
                sigma = stage.sigma
                if sigma.nonneg or not isinstance(sigma.svd.q_in, SequentialHouseholder) or not isinstance(
                        sigma.svd.q_out, SequentialHouseholder):
                    return None
                shapes.append((stage.nInput, stage.nHidden, stage.nOutput, sigma.bias is None,
                               sigma.nonlinear, stage.reduce_output, sigma.svd.q_in.k, sigma.svd.q_out.k))
            return tuple(shapes)
        shape = signature(stacks[0])
        if shape is None or any(signature(stack) != shape for stack in stacks[1:]):
            return ()
        index = self._columns(columns, x.device)
        values = (x.unsqueeze(0).expand(len(columns), -1, -1, -1) if data is None else
                  data['unary'].index_select(2, index).movedim(2, 0))
        if context is not None:
            _structural_face_phase(layers[0], (values,), context=context, phase='compose')
        form, meaning = values[..., :layout[0]], values[..., layout[0]:layout[1]]
        shift = batched_marker_stacks(stacks, torch.stack((form, -form), -2))
        shifted = exact_initial(meaning, cube_unchart(cube_chart(meaning) + shift), shift == 0)
        result = torch.cat((form, shifted, values[..., layout[1]:]), -1)
        return tuple(operations[i] for i in columns), index, result.movedim(0, 2)

    def _stacked_applied(self, x, grammar_context=None, reference_data=None, layout=None):
        """[B, N, R_apply, D] each unary op applied to every position."""
        operations = (layout if layout is not None else tuple(range(self.r_apply)) if reference_data is None
                      else reference_data.get('unary_ops', tuple(range(self.r_apply))))
        if not operations:
            B, N, D = x.shape
            return x.new_zeros(B, N, len(operations), D)
        batch = self._marker_batch(operations, x, reference_data, grammar_context)
        if batch or (reference_data is not None and len(set(operations)) < len(operations)):
            B, N, D = x.shape
            R = len(operations)
            operands = (x.unsqueeze(2).expand(B, N, R, D) if reference_data is None
                        else reference_data['unary'])
            result = x.new_zeros(B, N, R, D)
            if batch:
                result = result.index_copy(2, batch[1], batch[2])
            for local in dict.fromkeys(operations):
                if batch and local in batch[0]:
                    continue
                columns = self._variant_columns(operations, local, x.device)
                implementation = getattr(self.unary_ops[local], 'gl', self.unary_ops[local])
                if grammar_context is not None and getattr(implementation, 'case_head_role', 0):
                    # Phase views index positions independently of lexical alternatives.
                    for column in columns.unbind():
                        one = column.reshape(1)
                        values = operands.index_select(2, one)[:, :, 0]
                        values = self._apply_op(self.unary_ops[local], values, grammar_context=grammar_context)
                        result = result.index_copy(2, one, values[:, :, None])
                    continue
                values = operands.index_select(2,columns).reshape(B,N*len(columns),D)
                values = self._apply_op(self.unary_ops[local],values,grammar_context=grammar_context)
                result = result.index_copy(2,columns,values.reshape(B,N,len(columns),D))
            return result
        per_op = [
            self._apply_op(self.unary_ops[local], x if reference_data is None else reference_data['unary'][:, :, i],
                           grammar_context=grammar_context)
            for i, local in enumerate(operations)]
        return torch.stack(per_op, dim=2)


    def _apply_op(self, op, x, grammar_context=None):
        """Apply one unary op; a content-sized meronymic fold (nInput < D)
        folds the leading .what columns and rides the where/when band
        [nInput:] through unchanged -- ConceptualSpace's content-fold + band-
        passthrough π contract (Spaces._pi_for_pass dispatch), so the stack
        stays width D without resizing the layer."""
        implementation = getattr(op,'gl',op)
        if getattr(implementation, 'rule_name', None) == 'interpret' and not torch.compiler.is_compiling():
            # ``interpret`` is left uncompiled: its node holds what is under
            # it until the tree is computed at ``done``
            # (:func:`TreeEvaluation.compiled`). A forward compiled whole
            # cannot compute the tree there and computes it here.
            return x
        if grammar_context is not None and hasattr(implementation,'content_operand'):
            x = implementation.content_operand(x)
        def apply(value):
            if grammar_context is not None and hasattr(op, "forward_with_grammar_context"):
                return op.forward_with_grammar_context(value, context=grammar_context)
            return op(value)

        w = int(getattr(op, "nInput", 0) or 0)
        if 0 < w < x.shape[-1]:
            return torch.cat([apply(x[..., :w]), x[..., w:]], dim=-1)
        return apply(x)









# -- End inlined LanguageLayer section -------------------------------

# =====================================================================
# Chart -- RETIRED 2026-05-27 (Stage 3 of doc/plans/2026-05-26-two-loop-
# pi-sigma-substrate.md).
#
# The soft-superposition CKY chart parser and its inside / outside
# passes, packed rule-table machinery, load-balance bookkeeping, top-K
# gating, and POS side-channel are gone. The signal router
# (``LanguageLayer`` -- see above) is the canonical parser. SymbolSubSpace
# constructs ``self.languageLayer`` directly; rule-firing probability is
# served by ``SymbolSubSpace.should_run_rule`` via the grammar's
# ``rule_probability`` lookup. The retired XML knobs
# (``parserBackend``, ``routerKind``, ``chartTau``, ``chartTopK``,
# ``chartNoiseEps``) raise a loud ``ValueError`` at config load time --
# see ``_assert_retired_chart_knobs_absent`` above.
# =====================================================================


# =====================================================================
# Per-space SyntacticLayer (2026-05-01 refactor; legacy class retired
# 2026-05-08).
#
# Spec: doc/specs/2026-05-01-syntactic-layer-refactor.md §4.
#
# Each PartSpace / ConceptualSpace / WholeSpace owns one of
# these. Holds the parametrized GrammarLayer instances for its space_role's
# rules and dispatches `forward` / `reverse` based on the rule choice
# the chart wrote into ``word_space.current_rules`` /
# ``generate_rules`` (Q4 / Q10.1).
# =====================================================================
class SyntacticLayer(Layer):
    """Per-space dispatcher.

    Construction:
        SyntacticLayer(space_role='CS', word_space=word_space,
                            host_layers={'pi': pi_layer},
                            host_space=concept_space)

    Each entry in ``host_layers`` is registered with ``word_space`` at
    construction. The space's ``forward()`` and ``reverse()`` delegate
    here; ``forward()`` reads ``word_space.current_rules[space_role]``,
    advances a per-space_role cursor, and dispatches to the appropriate
    layer's ``compose`` (binary) or ``forward`` (unary). ``reverse()``
    mirrors via ``word_space.generate_rules[space_role]`` and ``layer.generate``.

    The cursor resets at the start of each new ``word_space.compose()``
    / ``word_space.generate()`` call via the generation counters on
    SymbolSpace (Q10.1).

    Per the 2026-05-07 rollback: there is no ``default_rule`` parameter.
    The grammar XML drives which rules fire — when the chart hasn't
    populated rules for this space_role the dispatch is a no-op.
    """

    def __init__(self, space_role, word_space, host_layers, host_space=None):
        """Register host layers with the SymbolSpace dispatch table.

        ``host_layers`` is a name -> Layer mapping; each is registered
        under ``(space_role, rule_name)`` on the SymbolSpace so the chart can
        dispatch into the right parametrized fold. SymbolSpace / host_space
        are stashed via ``object.__setattr__`` to avoid the nn.Module
        ownership cycle (SymbolSpace owns the chart -> chart references
        this layer -> this layer references SymbolSpace).
        """
        super().__init__(0, 0)
        self.space_role = str(space_role)
        # Stash host_layers in two parallel structures: ModuleList for
        # nn.Module bookkeeping (so optimizer scans see the parameters)
        # and a name-keyed dict for O(1) dispatch lookup.
        layers_list = [layer for layer in host_layers.values()
                       if layer is not None]
        self.layers = nn.ModuleList(layers_list)
        self._by_name = {name: layer for name, layer in host_layers.items()
                         if layer is not None}
        # Register each host_layer with the symbolSpace's host_layer
        # registry so the chart can dispatch into them.
        for rule_name, layer in self._by_name.items():
            word_space.register_host_layer(self.space_role, rule_name, layer)
        self._cursor_compose = 0
        self._cursor_generate = 0
        self._cursor_compose_gen = -1
        self._cursor_generate_gen = -1
        # Stash the symbolSpace and host_space as non-Module attributes
        # to avoid the circular nn.Module ownership trap (symbolSpace
        # owns the chart; chart's host_layer registry references this
        # layer's children; this layer references symbolSpace).
        object.__setattr__(self, '_word_space', word_space)
        # ``host_space`` is the per-space_role Space (Perceptual / Conceptual /
        # Symbolic) that owns this dispatcher. When the chart fires
        # ``pi`` / ``sigma`` and the host space exposes
        # ``_pi_reverse`` / ``_sigma_reverse`` (two-pass ergodic mode
        # routes through ``pi2`` / ``sigma2``), reverse() delegates
        # there instead of the layer's bare ``reverse``.
        object.__setattr__(self, '_host_space', host_space)

    # -- cursor management ---------------------------------------------
    def _space_role_index(self):
        """Map this layer's space_role label to its slot in the per-sentence
        SymbolSpace ``cursor`` tensor (shape ``[n_space_roles=3]``).

        ``space_role`` is set once at construction to one of the string
        literals 'subsymbolic' / 'CS' / 'SS' (Language.py
        ``_attach_per_space_syntactic_layer`` passes ``space_role='subsymbolic'`` /
        ``'CS'`` / ``'SS'``; ``__init__`` coerces with ``str(space_role)``),
        so this map is total over the live domain.
        """
        return {'subsymbolic': 0, 'CS': 1, 'SS': 2}[str(self.space_role)]

    def _next_rule_name(self, *, direction):
        """Pop the next rule name for ``direction`` ('compose' or
        'generate'). Resets the cursor when symbolSpace has bumped its
        generation counter for this direction.

        Reads ``word_space.current_rules`` / ``generate_rules`` as
        ``dict[space_role, list[list[int]]]`` (per-row, per-step). For now
        we use row 0 as the canonical sequence; per-row dispatch (where
        rows fire different rules at the same step) is a follow-on.

        Returns the rule's ``method_name`` (string) or ``None`` when
        no chart rule is available (no code-level fallback — the grammar
        XML is the sole source of truth). The method name is the key
        used in ``self._by_name``.
        """
        ss = self._word_space
        if direction == 'compose':
            rules = ss.current_rules
            # ``ss.cursor`` is a host ``list[int]`` of length 3 (one per
            # space_role subsymbolic/CS/SS). Reading via Python list indexing gives a
            # backed Python int the trace can compare with
            # ``len(per_step)`` — an int64 tensor read via ``int(...)``
            # would yield an unbacked SymInt and crash
            # ``fullgraph=True``. The per-compose reset happens
            # unconditionally at the top of SymbolSpace.compose, so there
            # is NO data-dependent generation gate here (recompile
            # cause #3 eliminated).
            ti = self._space_role_index()
            cursor = ss.cursor[ti]
        else:
            rules = ss.generate_rules
            gen = ss._generate_generation
            if gen != self._cursor_generate_gen:
                self._cursor_generate = 0
                self._cursor_generate_gen = gen
            cursor = self._cursor_generate
        per_space_role = rules.get(self.space_role) if rules else None
        per_step = self._row_zero_rules(per_space_role)
        if cursor < len(per_step):
            rule_id = per_step[cursor]
            if direction == 'compose':
                ss.cursor[self._space_role_index()] = cursor + 1
            else:
                self._cursor_generate = cursor + 1
            try:
                method_name = TheGrammar.rules[int(rule_id)].method_name
            except (IndexError, AttributeError, ValueError, TypeError):
                method_name = None
            return method_name
        # No chart rule available -- post-2026-05-07 rollback removed
        # the ``default_rule`` code-level fallback. The grammar XML is
        # the sole source of truth; callers handle ``None`` as a no-op.
        return None

    @staticmethod
    def _row_zero_rules(per_space_role):
        """Extract row 0's rule sequence from a per-row container.

        Tolerates both legacy ``list[int]`` (flat) and the multi-row
        ``list[list[int]]`` shape so callers using either contract
        keep working during the migration window.
        """
        if not per_space_role:
            return []
        # Multi-row: list of lists.
        if isinstance(per_space_role[0], list):
            return per_space_role[0]
        # Flat list of ints (legacy).
        return per_space_role

    def _structural_context(self, *, phase, input_stream=None):
        """Return the owner-built context for a direct structural dispatch.

        The normal SymbolSubSpace has already captured its compose/generate
        context before cursor dispatch begins.  Small legacy test harnesses
        do not own that capability and retain their direct tensor fallback;
        production dispatch never manufactures a model or taxonomy reference.
        """
        ss = self._word_space
        cache_name = ('_last_structural_compose_context'
                      if phase == 'compose'
                      else '_last_structural_generate_context')
        cached = getattr(ss, cache_name, None) if ss is not None else None
        if isinstance(cached, StructuralGrammarContext) and cached.phase == phase:
            return cached
        builder = getattr(ss, '_structural_grammar_context', None)
        if callable(builder):
            return builder(phase=phase, input_stream=input_stream)
        return None

    # -- Phase 2 executor API (cursor-free) -----------------------------
    #
    # See doc/plans/2026-05-20-subspace-what-stm-signalrouter-refactor.md
    # §"Phase 2: SyntacticLayer Executor API". The LanguageLayer calls
    # these directly with a rule_id it has already selected; no
    # SymbolSpace.current_rules indirection.

    def execute(self, rule_id, left, right=None, *, context=None):
        """Run the grammar op for ``rule_id`` on ``(left[, right])``.

        Resolves ``rule_id`` to a host layer via ``TheGrammar`` and
        ``self._by_name`` and calls ``layer.compose`` with the right
        number of operands for the rule's arity. Returns the parent
        tensor. No cursor; no SymbolSpace state read.

        Identity rule (``method_name is None``, ``rhs == lhs``):
        returns ``left`` unchanged. No layer lookup, no parameter touch
        — the grammatical no-op used at padding columns of the static
        per-word loop.
        """
        method_name = TheGrammar.method_name(int(rule_id))
        if method_name is None:
            return left
        layer = self._by_name.get(method_name)
        if layer is None:
            # Post-2026-05-29 grammar-file-refactor (\xa75): the rule may
            # bind at a different space_role's syntactic layer than self
            # (intersection / union / lift / lower carry the CS-space_role class
            # space_role so they register on ConceptualSpace rather than
            # WholeSpace; an SS-space_role execute that hits one of those
            # rule_ids needs the layer even though _by_name doesn't have
            # it). Fall back to a fresh GRAMMAR_LAYER_CLASSES instance for
            # the dispatch; parameterized layers that need an inner pi /
            # sigma won't instantiate (TypeError) and we re-raise the
            # original KeyError so the failure mode stays loud.
            cls = GRAMMAR_LAYER_CLASSES.get(method_name)
            if cls is not None:
                try:
                    layer = cls()
                except TypeError:
                    layer = None
        if layer is None:
            raise KeyError(
                f"SyntacticLayer.execute: space_role={self.space_role!r} has no host "
                f"layer for rule_id={rule_id} (method_name={method_name!r}). "
                f"Registered rules: {sorted(self._by_name.keys())}"
            )
        context = (context if context is not None else self._structural_context(
            phase='compose', input_stream=left))
        arity = int(getattr(layer, 'arity', 1))
        if arity == 1:
            if context is not None:
                return invoke_structural_face(
                    layer, (left,), context=context, phase='compose')
            return layer.compose(left)
        if right is None:
            raise ValueError(
                f"SyntacticLayer.execute: arity-2 rule {method_name!r} "
                f"requires `right`; got None"
            )
        if context is not None:
            return invoke_structural_face(
                layer, (left, right), context=context, phase='compose')
        return layer.compose(left, right)

    def execute_superposed(self, rule_weights, left, right=None,
                           rule_ids=None, *, context=None):
        """Weighted combination of independent per-rule executions.

        Each candidate op computes on its own copy of ``(left, right)``
        and the results are combined once by weighted sum. Independent
        contribution semantics: no shared in-place accumulator one op
        mutates before the next. Matches the plan's superposed pseudo-
        code; implementations may optimize internally but must preserve
        the semantics.

        Args:
            rule_weights: shape ``[..., R]`` -- soft weights over the R
                candidate rules. Broadcast against the per-rule output's
                leading dims.
            left: arity-1 input (and arity-2 left operand).
            right: arity-2 right operand (None for arity-1-only mixes).
            rule_ids: iterable of R rule ids in the same order as the
                last axis of ``rule_weights``. Required.

        Returns:
            Tensor with the same per-rule output shape (R axis summed
            out).
        """
        if rule_ids is None:
            raise ValueError(
                "SyntacticLayer.execute_superposed: rule_ids is required"
            )
        if hasattr(rule_ids, "tolist"):
            rule_ids = list(rule_ids.tolist())
        rule_ids = list(rule_ids)
        if rule_weights.shape[-1] != len(rule_ids):
            raise ValueError(
                f"rule_weights last dim {rule_weights.shape[-1]} does not "
                f"match rule_ids length {len(rule_ids)}"
            )
        outs = []
        for rid in rule_ids:
            outs.append(self.execute(int(rid), left, right, context=context))
        stacked = torch.stack(outs, dim=-2)              # [..., R, D]
        return (stacked * rule_weights.unsqueeze(-1)).sum(dim=-2)

    # -- forward / reverse dispatch ------------------------------------
    #
    # The per-space dispatch takes a subspace and operates on the
    # subspace's space_role-appropriate field:
    #   * SS space_role: the .what content (symbol activations)
    #   * subsymbolic / CS space_role: the .event content (percept / concept activations)
    #
    # Rule choices come from word_space.current_rules / generate_rules
    # (populated by the chart). Cursor advances one step per call.
    def forward(self, subspace):
        """Fire one fold step on ``subspace`` per the chart's rule choice.

        Materializes the subspace's space_role-appropriate field, applies
        the chosen rule's GrammarLayer.forward, writes the result back
        into the same field. Returns the (possibly-mutated) subspace.

        Per the 2026-05-07 rollback, when the chart hasn't written a
        rule for this space_role, dispatch is a no-op (no code-level
        fallback).

        Stage 3 (chart retirement): the signal router has already
        executed the derivation tensorially (languageLayer.compose
        folded the slab via the op modules and wrote the [B, 1, D] root
        state back into subspace.event). The legacy per-rule unary fold
        here would double-apply the op (and crash on truly-binary ops
        like ConjunctionLayer / DisjunctionLayer that don't expose a
        unary forward). When a non-default grammar is wired, skip it.
        """
        ss = self._word_space
        if (ss is not None
                and getattr(ss, 'languageLayer', None) is not None
                and not getattr(ss, '_grammar_is_default_only', True)):
            # Still advance the cursor so reverse() pops in sync.
            self._next_rule_name(direction='compose')
            return subspace
        rule_name = self._next_rule_name(direction='compose')
        if rule_name is None:
            return subspace
        layer = self._by_name.get(rule_name)
        if layer is None:
            return subspace
        # Binary (arity-2) rules are executed inside the chart's compose
        # via host_layer.compose(left, right). Calling .forward(x) on
        # them as a unary post-chart fold would crash (no `right` arg).
        # Only fire unary rules here.
        if int(getattr(layer, 'arity', 1)) != 1:
            return subspace
        x = self._read_subspace(subspace, layer=layer)
        if x is None:
            return subspace
        # Unified fold-width law: content-sized folds (0 < nInput < D) fold
        # the leading content columns; the where/when band rides through.
        context = self._structural_context(phase='compose', input_stream=x)
        if context is None:
            apply = layer.forward
        else:
            apply = lambda value: invoke_structural_face(
                layer, (value,), context=context, phase='compose')
        y = fold_content_apply(apply, getattr(layer, 'nInput', 0), x)
        self._write_subspace(subspace, y, layer=layer)
        return subspace

    def reverse(self, subspace):
        """Inverse of ``forward``: fire one fold-reverse step on the
        subspace's space_role-appropriate field.

        2026-07-04 serial plan Task 1: the silent skip for hosted
        NON-INVERTIBLE rules is revoked -- it raises the Gate-S1
        inventory error (the replay must not walk past a recorded rule
        it cannot undo). Un-hosted rules (cross-space_role dispatch) and
        binary rules still route elsewhere (chart generate).

        Stage 3 (chart retirement): on the signal-router path the
        router's ``generate`` handles inverse routing tensorially,
        so the per-rule reverse here is a cursor-advance no-op.
        """
        ss = self._word_space
        if (ss is not None
                and getattr(ss, 'languageLayer', None) is not None
                and not getattr(ss, '_grammar_is_default_only', True)):
            self._next_rule_name(direction='generate')
            return subspace
        rule_name = self._next_rule_name(direction='generate')
        if rule_name is None:
            return subspace
        generation = getattr(ss, '_generation_space', None)
        layer = (generation.resolve_generation_op(self.space_role, rule_name)
                 if generation is not None and generation._generation_active
                 else self._by_name.get(rule_name))
        if layer is None:
            return subspace                 # cross-space_role routing skip
        if not getattr(layer, 'invertible', False):
            # Fail loud: a recorded rule with no faithful inverse
            # (the fifth fail-loud application; Gate-S1 inventory).
            raiser = getattr(layer, 'raise_no_inverse', None)
            if raiser is not None:
                raiser("recorded rule reached SyntacticLayer.reverse "
                       "with invertible=False")
            raise NotImplementedError(
                f"SyntacticLayer.reverse: rule {rule_name!r} is not "
                f"invertible -- write a real reverse() or remove the "
                f"rule from the grammar.")
        # Binary rules' inverse is handled by the chart's generate via
        # host_layer.generate(parent); skip here.
        if int(getattr(layer, 'arity', 1)) != 1:
            return subspace
        y = self._read_subspace(subspace, layer=layer)
        if y is None:
            return subspace
        context = self._structural_context(phase='generate')
        # Two-pass ergodic adapter: when ``pi`` / ``sigma`` fires and
        # the host space exposes a space_role-specific ``_pi_reverse`` /
        # ``_sigma_reverse`` (which routes through pi2/sigma2 in
        # two-pass ergodic mode), delegate there. Other unary rules
        # (not, etc.) keep going through ``layer.reverse``.
        host = getattr(self, '_host_space', None)
        host_reverse = getattr(layer, 'host_reverse_method', None)
        if host is not None and host_reverse and hasattr(host, host_reverse):
            if context is not None:
                _structural_face_phase(layer, (y,), context=context, phase='generate')
            x = getattr(host, host_reverse)(y)
        else:
            # Unified fold-width law (same trim as forward's dispatch).
            def generate(value):
                if context is None:
                    return layer.reverse(value)
                operands = invoke_structural_face(
                    layer, (value,), context=context, phase='generate')
                if len(operands) != 1:
                    raise ValueError(
                        'unary structural generate must return one operand')
                return operands[0]
            x = fold_content_apply(
                generate, getattr(layer, 'nInput', 0), y)
        self._write_subspace(subspace, x, layer=layer)
        return subspace

    # -- subspace I/O per space_role ------------------------------------------
    def _read_subspace(self, subspace, layer=None):
        """Read the per-position tensor from ``subspace`` for op dispatch.

        Routes through ``subspace.materialize()`` so the
        ``.active`` mask is applied and the op sees the live
        per-position activation -- never the underlying codebook
        weights ``W``. ``getW()`` on any ``.what`` / ``.where`` /
        ``.when`` Basis returns the codebook (a global lookup
        table); operating on that would mutate the codebook itself
        instead of the per-position activations the op is meant to
        transform.

        When ``layer.reads_activation`` is True (e.g.
        ``IntersectionLayer`` / ``UnionLayer``), the read source
        switches to ``materialize(mode='activation')`` -- the
        ``[B, V, 2]`` bivector activation -- because those ops
        operate on the activation poles, not the muxed event.

        Space-role distinction is irrelevant here: every space_role's per-
        position read goes through ``materialize()``. Space-role-specific
        slicing of the muxed event (e.g. operating on the ``.what``
        bivector only) is the op's responsibility.
        """
        if subspace is None:
            return None
        # Activation-reading ops (IntersectionLayer / UnionLayer at
        # CS-space_role) read the bivector activation directly.
        if layer is not None and getattr(layer, 'reads_activation', False):
            if hasattr(subspace, 'materialize'):
                try:
                    return subspace.materialize(mode='activation')
                except Exception:
                    pass
        if hasattr(subspace, 'materialize'):
            return subspace.materialize()
        return getattr(subspace, 'event', None)

    def _write_subspace(self, subspace, tensor, layer=None):
        """Write the op's output back into ``subspace``.

        Default path: ``set_event(tensor)`` writes the muxed event
        and invalidates the cached materialize.

        Activation-writing path: when ``layer.reads_activation`` is
        True, the op produced a bivector activation
        ``[..., 2]`` -- write it via ``set_activation`` so the
        ``.activation`` Basis is updated and downstream
        ``materialize(mode='activation')`` reads the new value.
        """
        if subspace is None or tensor is None:
            return
        if layer is not None and getattr(layer, 'reads_activation', False):
            if hasattr(subspace, 'set_activation'):
                try:
                    subspace.set_activation(tensor)
                    return
                except Exception:
                    pass
        if hasattr(subspace, 'set_event'):
            subspace.set_event(tensor)

# =====================================================================
# Grammar-op class registry for lazy host_layer construction (Q10.4).
# Maps rule method_name -> GrammarLayer class. Per-space syntactic
# layers consult this when the grammar references a rule whose host
# parametrized layer isn't already owned by the space.
# =====================================================================
def _grammar_layer_classes():
    """Return the rule_name -> GrammarLayer class registry.

    Step 8 of the 2026-05-01 refactor: read from the canonical module-
    level ``GRAMMAR_LAYER_CLASSES`` dict on Layers.py instead of
    rebuilding it. Returns ``{}`` if Layers.py isn't yet importable
    (Layers.py imports from Language.py at module load).
    """
    try:
        from Layers import GRAMMAR_LAYER_CLASSES
    except ImportError:
        return {}
    return dict(GRAMMAR_LAYER_CLASSES)

def build_space_syntactic_layer(space, word_space, *, space_role,
                                builtin_layers=None, owner_space=None):
    """Construct a per-space SyntacticLayer.

    Args:
        space: the host Space whose geometry sizes host operations.
        owner_space: optional architectural owner of the dispatcher.  When
            omitted this is ``space``.  The split is used by the canonical
            property-basis model: symbolic grammar is owned by SymbolSpace,
            while its operands use ConceptualSpace geometry.
        word_space: the SymbolSpace coordinator. Owns the host_layer
            registry and the chart.
        space_role: space_role name ('subsymbolic' / 'CS' / 'SS') used as the registry key.
        builtin_layers: dict[rule_name -> GrammarLayer instance] for
            rules backed by an already-constructed parametrized layer
            (e.g. {'intersection': space.pi}). These instances are
            registered as-is so their existing weights participate in
            training.

    Per the 2026-05-07 rollback there is no ``default_rule`` parameter;
    the grammar XML is the sole source of truth for which rule fires.
    """
    builtin_layers = dict(builtin_layers or {})
    host_layers = dict(builtin_layers)
    cls_registry = _grammar_layer_classes()
    for rule in TheGrammar.rules:
        rule_space_role = getattr(rule, 'space_role', None)
        if rule_space_role != space_role:
            continue
        mn = getattr(rule, 'method_name', None)
        if not mn or mn in host_layers:
            continue
        cls = cls_registry.get(mn)
        if cls is None:
            continue
        try:
            width = int(space.muxedSize)
            if issubclass(cls, MarkerUnaryLayer):
                base = host_layers.get(cls.marker_base)
                if base is None:
                    base = cls_registry[cls.marker_base](nInput=width, nOutput=width)
                    host_layers[cls.marker_base] = base
                host_layers[mn] = cls(base)
            elif cls in (SurfaceLayer, LowerLayer, PrepositionLayer):
                host_layers[mn] = cls(nInput=width, nOutput=width)
            else:
                host_layers[mn] = cls()
        except TypeError:
            # Some GrammarLayer wrappers (IntersectionLayer / UnionLayer)
            # require a parametrized inner layer at construction. Without
            # one, the host space's existing instance should already be
            # in builtin_layers; if it isn't, skip rather than fail.
            continue
    change, verb = host_layers.get('change'), host_layers.get('verb')
    if change is not None and verb is not None and hasattr(verb, 'meaning_basis'):
        change.meaning_action.bind_basis(verb.meaning_basis)
    layer = SyntacticLayer(
        space_role=space_role, word_space=word_space,
        host_layers=host_layers, host_space=space)
    (owner_space if owner_space is not None else space).syntacticLayer = layer
    return layer

class CategoryStack:
    """Per-row push/pop stack of derivation-state embeddings.

    Holds one learned embedding per category slot pushed during parsing
    (e.g. S, VO). Consumed by the rule predictor MLP as a flattened
    window over recent stack frames.

    Storage is one Python list per batch row (``self._entries[b]``).
    The spec proposed a ``[B, max_depth, dim]`` tensor backing, but
    in-place ``__setitem__`` on a non-grad tensor breaks autograd
    propagation back to the pushed vec — and the rule-predictor
    gradient test depends on that propagation. List-of-lists preserves
    autograd through ``torch.cat`` in ``flatten`` while still giving
    per-row isolation under microbatch ``B*K`` rows.
    """

    def __init__(self, dim, batch=1, max_depth=64):
        """Allocate per-row empty lists sized for ``batch`` rows.

        ``dim`` is the embedding dim; ``max_depth`` caps per-row depth
        (push asserts on overflow).
        """
        self._dim = int(dim)
        self._batch = int(batch)
        self._max_depth = int(max_depth)
        self._entries = [[] for _ in range(self._batch)]

    def ensure_batch(self, batch):
        """Reset per-row state to ``batch`` empty stacks.

        Cheap no-op when ``batch`` already matches the current width.
        """
        batch = int(batch)
        if batch == self._batch:
            return
        self._batch = batch
        self._entries = [[] for _ in range(self._batch)]

    def push(self, b, vec):
        """Append ``vec`` to row ``b``'s stack; assert shape + depth bound."""
        assert vec.shape == (self._dim,), (
            f"CategoryStack dim={self._dim}, got vec shape {tuple(vec.shape)}"
        )
        assert len(self._entries[b]) < self._max_depth, (
            f"CategoryStack overflow at row {b}: max_depth={self._max_depth}"
        )
        self._entries[b].append(vec)

    def pop(self, b):
        """Pop and return row ``b``'s top embedding."""
        return self._entries[b].pop()

    def depth(self, b):
        """Return current stack depth for row ``b``."""
        return len(self._entries[b])

    def flatten(self, b):
        """Concatenate row ``b``'s stack into a single 1D tensor.

        Empty rows return a zero-length tensor. Uses ``torch.cat`` so
        autograd flows back through any param-bearing entries.
        """
        if not self._entries[b]:
            return torch.zeros(0)
        return torch.cat(self._entries[b], dim=0)

    def clear_rows(self, start, end):
        """Empty rows ``[start, end)``. Used by per-row hard reset.

        Drops all pushed embeddings for the row range; subsequent
        ``depth(b)`` returns 0. Does not free the backing list slot.
        """
        for b in range(int(start), min(int(end), self._batch)):
            self._entries[b] = []

class ReconstructionStack:
    """SymbolSpace-owned, sentence-scoped forward-construction trace.

    ``_entries`` preserves the original per-row ``(rule_id, word_id)`` stack
    API.  The live serial path also records the two sufficient teacher
    artifacts that used to be parked on ``BasicModel``:

    * the ordered word identities and exact percept leaves; and
    * the grammatical reduction choices made while constructing the idea.

    All artifacts are detached observations of the forward construction.
    They are authoritative targets for reconstruction / reverse-choice
    training, not hidden inputs to a free reverse derivation.  Compatibility
    evaluators may still replay the stored leaves or legacy reduction trace;
    a learned idea-only reverse must consume ``S`` alone.  Keeping the teacher
    here gives it one lifecycle and one owner (SymbolSpace) without putting
    request-scoped state in checkpoints.
    """

    def __init__(self, batch=1, max_depth=64):
        """Allocate ``[B, max_depth, 2]`` long storage plus per-row top index."""
        self._batch = int(batch)
        self._max_depth = int(max_depth)
        self._entries = torch.zeros(self._batch, self._max_depth, 2,
                                    dtype=torch.long)
        self._top = torch.zeros(self._batch, dtype=torch.long)
        self._word_ids = None
        self._word_mask = None
        self._word_part_ids = None
        self._word_part_mask = None
        self._leaf_slab = None
        self._reductions = None
        self._reductions_sentence_scoped = False
        self._choice_rule_ids = None
        self._parse_pairs = self._parse_roots = self._parse_order = None
        self._parse_word_events = self._parse_depths = None
        self._choice_arities = None
        self._choice_mask = None
        self._choice_positions = self._choice_actions = self._choice_attempted = None
        self._unary_rule_map = None
        self._binary_rule_map = None
        self._forward_losses = None
        self._forward_loss_mask = None

    @staticmethod
    def _detached_clone(value):
        return value.detach().clone() if torch.is_tensor(value) else None

    def begin_sentence(self):
        """Clear every artifact before recording one sentence."""
        self._entries.zero_()
        self._top.zero_()
        self._word_ids = None
        self._word_mask = None
        self._word_part_ids = None
        self._word_part_mask = None
        self._leaf_slab = None
        self._reductions = []
        self._reductions_sentence_scoped = True
        self._choice_rule_ids = None
        self._parse_pairs = self._parse_roots = self._parse_order = None
        self._parse_word_events = self._parse_depths = None
        self._choice_arities = None
        self._choice_mask = None
        self._choice_positions = self._choice_actions = self._choice_attempted = None
        self._forward_losses = None
        self._forward_loss_mask = None

    def ensure_batch(self, batch):
        """Reallocate backing tensors if ``batch`` width changed."""
        batch = int(batch)
        if batch == self._batch:
            return
        self._batch = batch
        self._entries = torch.zeros(batch, self._max_depth, 2,
                                    dtype=torch.long)
        self._top = torch.zeros(batch, dtype=torch.long)
        self._word_ids = None
        self._word_mask = None
        self._word_part_ids = None
        self._word_part_mask = None
        self._leaf_slab = None
        self._reductions = None
        self._reductions_sentence_scoped = False
        self._choice_rule_ids = None
        self._parse_pairs = self._parse_roots = self._parse_order = None
        self._parse_word_events = self._parse_depths = None
        self._choice_arities = None
        self._choice_mask = None
        self._choice_positions = self._choice_actions = self._choice_attempted = None
        self._unary_rule_map = None
        self._binary_rule_map = None
        self._forward_losses = None
        self._forward_loss_mask = None

    def push(self, b, rule_id, word_id):
        """Push ``(rule_id, word_id)`` onto row ``b``'s stack.

        Asserts the depth bound and advances the row's top index.
        """
        idx = int(self._top[b].item())
        assert idx < self._max_depth, (
            f"ReconstructionStack overflow at row {b}: max_depth={self._max_depth}"
        )
        self._entries[b, idx, 0] = int(rule_id)
        self._entries[b, idx, 1] = int(word_id)
        self._top[b] += 1

    def peek(self, b):
        """Return the top (rule_id, word_id) tuple for row ``b`` without popping."""
        idx = int(self._top[b].item()) - 1
        return (int(self._entries[b, idx, 0].item()),
                int(self._entries[b, idx, 1].item()))

    def pop(self, b):
        """Pop and return the top (rule_id, word_id) tuple from row ``b``."""
        self._top[b] -= 1
        idx = int(self._top[b].item())
        return (int(self._entries[b, idx, 0].item()),
                int(self._entries[b, idx, 1].item()))

    def clear_rows(self, start, end):
        """Reset rows ``[start, end)`` to empty stacks. Per-row hard reset.

        Zeros the (rule_id, word_id) backing tensor slice and the
        per-row top index; no-op when the range is empty / past end.
        """
        s, e = int(start), min(int(end), self._batch)
        if e <= s:
            return
        self._entries[s:e].zero_()
        self._top[s:e] = 0
        if (torch.is_tensor(self._word_mask)
                and int(self._word_mask.shape[0]) >= e):
            self._word_mask[s:e] = False
        if (torch.is_tensor(self._word_ids)
                and int(self._word_ids.shape[0]) >= e):
            self._word_ids[s:e] = -1
        if (torch.is_tensor(self._word_part_mask)
                and int(self._word_part_mask.shape[0]) >= e):
            self._word_part_mask[s:e] = False
        if (torch.is_tensor(self._word_part_ids)
                and int(self._word_part_ids.shape[0]) >= e):
            self._word_part_ids[s:e] = -1
        if (torch.is_tensor(self._leaf_slab)
                and int(self._leaf_slab.shape[0]) >= e):
            self._leaf_slab[s:e].zero_()
        if self._reductions:
            cleared = []
            for step in self._reductions:
                values = list(step)
                # Slot 1 is the per-row ``can`` mask; optional slots 2/3 are
                # the corresponding left/right word-provenance masks.
                for i in range(1, min(4, len(values))):
                    value = values[i]
                    if (torch.is_tensor(value) and value.dim() >= 1
                            and int(value.shape[0]) >= e):
                        value = value.clone()
                        value[s:e] = False
                        values[i] = value
                cleared.append(tuple(values))
            self._reductions = cleared
        if (torch.is_tensor(self._choice_mask)
                and int(self._choice_mask.shape[0]) >= e):
            self._choice_mask[s:e] = False
            self._choice_rule_ids[s:e] = -1
            self._choice_arities[s:e] = 0
            self._choice_attempted[s:e] = False
            for name in ("_choice_left_rows", "_choice_right_rows", "_choice_positions", "_choice_actions"):
                slab = getattr(self, name, None)
                if torch.is_tensor(slab) and int(slab.shape[0]) >= e:
                    slab[s:e] = -1
        if (torch.is_tensor(self._forward_loss_mask)
                and int(self._forward_loss_mask.shape[0]) >= e):
            self._forward_loss_mask[s:e] = False
            self._forward_losses[s:e] = 0

    def depth(self, b):
        """Return current stack depth for row ``b`` (number of entries)."""
        return int(self._top[b].item())

    # -- sentence teacher artifacts -----------------------------------
    def store_words(self, word_ids, mask=None):
        """Store ordered durable word identities and their validity mask."""
        if not torch.is_tensor(word_ids) or word_ids.dim() != 2:
            raise ValueError("ReconstructionStack word_ids must be [B, W]")
        if mask is None:
            mask = word_ids >= 0
        if (not torch.is_tensor(mask) or mask.shape != word_ids.shape):
            raise ValueError(
                "ReconstructionStack word mask must match word_ids [B, W]")
        self._word_ids = self._detached_clone(word_ids).to(dtype=torch.long)
        self._word_mask = self._detached_clone(mask).to(dtype=torch.bool)

    def words(self):
        """Return ``(word_ids, valid_mask)`` for the current sentence."""
        return self._word_ids, self._word_mask

    def store_word_parts(self, part_ids, mask):
        """Store each word's exact radix spelling as ``[B, W, P]`` IDs.

        A promoted word may have one percept ID while an open-vocabulary word
        has several.  This representation is therefore the lossless discrete
        surface teacher even when no single durable concept ID exists yet.
        """
        if (not torch.is_tensor(part_ids) or part_ids.dim() != 3
                or not torch.is_tensor(mask)
                or tuple(mask.shape) != tuple(part_ids.shape)):
            raise ValueError(
                "ReconstructionStack word parts must be matching [B, W, P]")
        self._word_part_ids = self._detached_clone(part_ids).to(
            dtype=torch.long)
        self._word_part_mask = self._detached_clone(mask).to(dtype=torch.bool)

    def word_parts(self):
        """Return the exact ``(part_ids, mask)`` surface-word teacher."""
        return self._word_part_ids, self._word_part_mask

    def store_leaves(self, slab):
        """Store the exact ``[B, W, D]`` percept leaves used by forward."""
        if not torch.is_tensor(slab) or slab.dim() != 3:
            raise ValueError("ReconstructionStack leaves must be [B, W, D]")
        self._leaf_slab = self._detached_clone(slab)

    def leaves(self):
        """Return the detached exact-leaf teacher for the current sentence."""
        return self._leaf_slab

    def begin_reductions(self, *, sentence_scoped=False):
        """Reset and enable grammatical-choice recording."""
        self._reductions = []
        self._reductions_sentence_scoped = bool(sentence_scoped)

    @property
    def reductions_sentence_scoped(self):
        return bool(self._reductions_sentence_scoped)

    def record_reduction(self, marginal, can, left_word=None, right_word=None):
        """Append one detached grammatical reduction decision.

        ``marginal`` is ``[B, 1, R]`` in the reducer's fixed local-op order;
        its argmax plus LanguageLayer's immutable local-op -> global-rule map
        is the hard teacher choice.  ``can`` records which rows actually
        committed the fold.  Optional word-provenance masks retain the legacy
        trace-walk information without creating another model-owned cache.
        """
        if self._reductions is None:
            return
        if (not torch.is_tensor(marginal) or marginal.dim() != 3
                or not torch.is_tensor(can) or can.dim() != 1
                or int(marginal.shape[0]) != int(can.shape[0])):
            raise ValueError(
                "ReconstructionStack reduction must be [B,1,R] plus [B]")
        values = [self._detached_clone(marginal),
                  self._detached_clone(can).to(dtype=torch.bool)]
        if left_word is not None or right_word is not None:
            if (not torch.is_tensor(left_word)
                    or not torch.is_tensor(right_word)
                    or left_word.shape != can.shape
                    or right_word.shape != can.shape):
                raise ValueError(
                    "ReconstructionStack word provenance must match can [B]")
            values.extend([
                self._detached_clone(left_word).to(dtype=torch.bool),
                self._detached_clone(right_word).to(dtype=torch.bool),
            ])
        self._reductions.append(tuple(values))

    def reduction_trace(self):
        """Return the current grammatical-choice trace as an immutable tuple."""
        return tuple(self._reductions or ())

    def clear_reductions(self):
        """Disable and discard grammatical-choice recording."""
        self._reductions = None
        self._reductions_sentence_scoped = False

    # -- compiler-visible hard choices --------------------------------
    def prepare_choices(self, batch, max_steps, *, device,
                        unary_rule_ids=(), binary_rule_ids=()):
        """Allocate a fixed hard-choice slab before a captured W loop.

        The fullgraph loop writes only small integer/mask tensors here; no
        Python list append, tensor-to-host read, or dense activation copy sits
        in the captured recurrence.  A fresh sentence overwrites every slot.
        """
        batch, max_steps = int(batch), int(max_steps)
        if batch <= 0 or max_steps <= 0:
            raise ValueError("ReconstructionStack choice slab must be non-empty")
        self._choice_rule_ids = torch.full(
            (batch, max_steps), -1, dtype=torch.long, device=device)
        self._choice_positions = torch.full((batch, max_steps), -1, dtype=torch.long, device=device)
        self._choice_actions = torch.full((batch, max_steps), -1, dtype=torch.long, device=device)
        self._choice_attempted = torch.zeros((batch, max_steps), dtype=torch.bool, device=device)
        self._choice_arities = torch.zeros(
            batch, max_steps, dtype=torch.int8, device=device)
        self._choice_mask = torch.zeros(
            batch, max_steps, dtype=torch.bool, device=device)
        # Float loss slots deliberately remain ordinary tensors.  A copy from
        # a grad-bearing local objective gives the slab a CopySlices grad_fn;
        # consuming its masked mean after the compiled sentence body preserves
        # the chooser gradient without Python list appends in the W loop.
        self._forward_losses = torch.zeros(
            batch, max_steps, dtype=torch.float32, device=device)
        self._forward_loss_mask = torch.zeros(
            batch, max_steps, dtype=torch.bool, device=device)
        # Operand identity per recorded fold (contract 1 of the compiled
        # reverse-loops plan): the concept rows of the left (older) and
        # right (newest) operands at the fold, -1 for a composite.
        self._choice_left_rows = torch.full(
            (batch, max_steps), -1, dtype=torch.long, device=device)
        self._choice_right_rows = torch.full(
            (batch, max_steps), -1, dtype=torch.long, device=device)
        self._unary_rule_map = torch.as_tensor(
            tuple(int(v) for v in unary_rule_ids),
            dtype=torch.long, device=device)
        self._binary_rule_map = torch.as_tensor(
            tuple(int(v) for v in binary_rule_ids),
            dtype=torch.long, device=device)

    def rule_map(self, arity):
        """Return the immutable local-op -> global-rule map for ``arity``."""
        return self._unary_rule_map if int(arity) == 1 else self._binary_rule_map

    def operand_rows(self):
        """``(left_rows, right_rows)`` ``[B, max_steps]`` concept rows of
        each recorded fold's operands (-1: composite / unknown), or
        ``(None, None)`` before a slab exists."""
        return (getattr(self, "_choice_left_rows", None),
                getattr(self, "_choice_right_rows", None))

    def record_choice(self, slot, rule_ids, arity, mask,
                      local_structural_loss=None, left_row=None,
                      right_row=None, position=0):
        """Commit one hard choice and its optional bounded local objective."""
        if self._choice_rule_ids is None:
            return
        slot = int(slot)
        if slot < 0 or slot >= int(self._choice_rule_ids.shape[1]):
            raise IndexError(
                f"ReconstructionStack choice slot {slot} out of range")
        active = mask.to(device=self._choice_mask.device, dtype=torch.bool)
        chosen = rule_ids.to(
            device=self._choice_rule_ids.device, dtype=torch.long)
        chosen = torch.where(active, chosen, torch.full_like(chosen, -1))
        self._choice_rule_ids[:, slot].copy_(chosen)
        self._choice_arities[:, slot].copy_(torch.where(
            active,
            torch.full_like(chosen, int(arity), dtype=torch.int8),
            torch.zeros_like(chosen, dtype=torch.int8)))
        self._choice_mask[:, slot].copy_(active)
        self._choice_positions[:, slot].copy_(torch.where(active,
            torch.as_tensor(position, device=active.device), -1))
        self._choice_attempted[:, slot].copy_(active)
        for name, value in (("_choice_left_rows", left_row),
                            ("_choice_right_rows", right_row)):
            slab = getattr(self, name, None)
            if torch.is_tensor(slab) and torch.is_tensor(value):
                rows = value.reshape(-1).to(device=slab.device, dtype=torch.long)
                slab[:, slot].copy_(torch.where(active, rows, torch.full_like(rows, -1)))
        if (torch.is_tensor(local_structural_loss)
                and torch.is_tensor(self._forward_losses)):
            local = local_structural_loss.reshape(-1).to(
                device=self._forward_losses.device,
                dtype=self._forward_losses.dtype)
            local = torch.where(active, local, torch.zeros_like(local))
            self._forward_losses[:, slot].copy_(local)
            self._forward_loss_mask[:, slot].copy_(active)

    def detach_live(self):
        """Cut the autograd history of the trace's floating slabs at a
        brick boundary: ``record_choice`` writes each step's bounded local
        loss in place (``copy_``), and an in-place write on a tensor with
        a graph chains every brick's graph to the previous one."""
        for name, value in list(self.__dict__.items()):
            if (torch.is_tensor(value) and value.is_floating_point()
                    and value.grad_fn is not None):
                self.__dict__[name] = value.detach()

    def choices(self):
        """Return ``(rule_ids, arities, mask)`` for reverse supervision."""
        return (self._choice_rule_ids, self._choice_arities,
                self._choice_mask)

    def forward_loss_slots(self):
        """Return fixed local-loss values/mask for compiler-safe remapping."""
        return self._forward_losses, self._forward_loss_mask

    def forward_loss(self):
        """Mean bounded local grammar loss over choices that actually fired."""
        values, mask = self.forward_loss_slots()
        if (not torch.is_tensor(values) or not torch.is_tensor(mask)
                or not values.requires_grad):
            return None
        weight = mask.to(values.dtype)
        return (values * weight).sum() / weight.sum().clamp_min(1.0)







class SymbolSubSpace(SubSpace):
    """Per-sentence grammar / serial-processing carrier — the third
    argument that travels alongside the data SubSpaces through the
    pipeline (reached via ``subspace.symbolSpace`` after
    ``copy_context`` stamps the back-reference).

    Runtime-parallel to PartSpace / ConceptualSpace / WholeSpace
    but functionally a composition dispatcher rather than a pipeline
    stage that produces data tensors. SymbolSubSpace owns:

      * the per-space_role ``SyntacticLayer`` dispatchers (registered on
        each home space; reached via ``forwardSymbols`` /
        ``reverseSymbols``);
      * the CKY chart and truth store;
      * the per-sentence parser cursor (``self.cursor`` — Python ints,
        one per space_role) and PartSpace recurrent-pass index
        (``self.recur_pass`` — Python int);
      * the **typed STM stack** (payload frames + per-frame category /
        order / ref_id metadata) — formerly held by ``TypedStack`` at
        ``ConceptualSpace._stm_typed``; the ``ShortTermMemory`` Layer
        on ``ConceptualSpace`` reads/writes these buffers (Phase D of
        doc/specs/2026-05-21-wordsubspace-stm-layer-refactor.md);
      * inter-sentence discourse substrate (``SymbolExpectation`` /
        priming taxonomy).

    The standalone ``SentenceState`` carrier was retired (2026-05-21):
    ``cursor`` and ``recur_pass`` now live directly on SymbolSubSpace;
    the cross-pass C→P / C→S feedback is read straight off
    ``ConceptualSpace._subspaceForPS`` / ``_subspaceForWS`` (the
    persistent CS-space_role storage that ``ConceptualSpace.forward``
    mutates in place).

    Real ``SubSpace`` subclass (2026-05-21 SymbolSubSpace/STM Layer
    refactor): SymbolSubSpace IS the data carrier the STM driver acts on.
    It inherits the SubSpace slot machinery but is not a pipeline
    ``Space`` and does not produce data tensors of its own; the inherited
    ``.event`` / ``.what`` / ``.where`` / ``.when`` slots stay empty,
    while the parallel-tensor typed STM stack (``_buffer`` / ``_category``
    / ``_order`` / ``_ref_id`` / ``_depth``) carries the parse state.
    """

    name = "Words"
    config_section = "SymbolSpace"

    def __init__(self, perceptualSpace, conceptualSpace, wholeSpace,
                 nPercepts, nConcepts, nSymbols,
                 concept_dim, symbol_dim, ltm_store=None):
        """Build the chart, grammar layer, truth store, per-space_role dispatch,
        and the typed STM stack data.

        SymbolSpace IS a SubSpace (2026-05-21 refactor) and bypasses the
        Space factory because its construction crosses space_role boundaries
        (it needs references to Perceptual / Conceptual / Symbolic
        spaces). Detects the default-only grammar case so compose /
        generate can skip the CKY pass entirely. Mutates ``self`` to
        install ``syntacticLayer``, ``chart``, ``truthLayer``, the
        host_layer registry, per-row buffers, and the typed STM stack.
        """
        # 1. Symbolic operations consume conceptual activations, so mirror
        # ConceptualSpace's column layout for the Space-contract fields that
        # downstream callers occasionally read off SymbolSpace.  WholeSpace
        # is an upstream, native-width property tower in the canonical model;
        # its 128-D WHAT basis must never size the 1024-D grammar/STM path.
        # (``nDim`` / ``nWhat`` / ``nWhere`` / ``nWhen`` / ``muxedSize``).
        geometry_space = (conceptualSpace
                          if conceptualSpace is not None else wholeSpace)
        if geometry_space is None:
            raise ValueError(
                "SymbolSubSpace requires ConceptualSpace geometry (or a "
                "legacy WholeSpace fallback).")
        sub = geometry_space.subspace
        # The symbol event has the concept's width, but symbols are
        # percepts and keep their own .where/.when coordinates (the
        # SymbolSpace band), while the concept is one opaque code with no
        # band (Alec, 2026-09-14).
        from architecture import canonical_shape as _cshape
        muxed  = int(getattr(sub, 'muxedSize', 0) or getattr(sub, 'nWhat', 0) or 0)
        nWhere, nWhen = (int(v) for v in _cshape("SymbolSpace"))
        if muxed <= nWhere + nWhen:
            nWhere, nWhen = 0, 0
        nWhat  = max(0, muxed - nWhere - nWhen)
        symbol_dim = nWhat

        # 2. Initialise as a real SubSpace. The slot Bases stay empty
        # — SymbolSubSpace is a data carrier (typed STM stack), not a
        # pipeline space that produces tensors via ``.what`` / ``.event``.
        # Pass encodings sized to mirror ConceptualSpace's band so encoding
        # nDim == self.nWhen / self.nWhere downstream readers expect (the
        # 2026-06-06 uniform-band convention gives WS (2, 2) so the
        # default WhereEncoding(0,0) / WhenEncoding(0,0) would drift).
        from Spaces import WhereEncoding as _WhereEncoding
        from architecture import WHERE_AXES
        from RowTime import encoder as _when_encoder
        SubSpace.__init__(
            self,
            inputShape=[0, muxed], outputShape=[0, muxed],
            nInputDim=muxed, nOutputDim=muxed,
            whereEncoding=_WhereEncoding(0, nWhere, nWhen, axes=WHERE_AXES) if nWhere else None,
            whenEncoding=_when_encoder() if nWhen else None,
        )
        # Restamp nWhat / nWhere / nWhen to mirror ConceptualSpace's column
        # layout (downstream callers read these to size projections).
        self.nWhat = nWhat
        self.nWhere = nWhere
        self.nWhen = nWhen
        self.muxedSize = muxed
        self.nDim = muxed
        self.spaceShape = [0, muxed]

        # Back-references to the three Spaces. Used post-2026-05-12 by
        # the grammar's lift/lower wiring to pass perceptual / conceptual
        # references to ChangeLayer / LowerLayer at construction time, so
        # those layers can route the substrate sigma/pi after gating.
        # ``object.__setattr__`` bypasses nn.Module's submodule
        # registration so we don't create cycles (each Space is already
        # a direct child of the Model).
        object.__setattr__(self, 'perceptualSpace', perceptualSpace)
        object.__setattr__(self, 'conceptualSpace', conceptualSpace)
        object.__setattr__(self, 'wholeSpace', wholeSpace)

        # 3. Grammar must be configured before any SyntacticLayer
        # construction can resolve rule sets / transition rules.
        TheGrammar._configured = False
        TheGrammar._ensure_configured()
        grammar = TheGrammar

        # Legacy WS-as-symbol-dictionary configurations stored operation
        # identities beside their symbols.  A property-basis WholeSpace is
        # upstream perceptual state, so grammar construction must not mutate or
        # even annotate it; operators and parsing live on this SymbolSpace.
        pass

        # 3a. Detect the default-only case (every operational rule is
        # a unary substrate fold registered as the per-space_role default).
        # When true, ``compose`` / ``generate`` skip the CKY-style
        # inside / outside pass entirely; per-space SyntacticLayer
        # dispatch falls through to its registered default rule, which
        # fires the substrate layer (``pi_input``, ``sigma_percept``,
        # …) exactly once per step -- mathematically identical to the
        # bare ``self.sigma_percept(x)`` / ``self.pi_input(x)`` call
        # sites. Legacy ``pi`` / ``sigma`` names alias to the new
        # substrates (see ``_attach_per_space_syntactic_layer``), so
        # both old and new grammar names qualify for the bypass.
        # Implicit non-operational rules (epsilon, X -> X passthrough
        # whose method_name is None) and the reference rules (which replace a
        # reference and fire no host layer) don't disqualify
        # the bypass.
        self._grammar_is_default_only = all(
            r.method_name is None or 'field' in r.operand_kinds or (
                r.substrate and r.arity == 1) or is_reference_rule(grammar, r)
            for r in grammar.rules
        )

        # 4. Space-contract fields. SubSpace.__init__ already set
        # ``self.symbolSpace = None``; the rest are SymbolSubSpace-specific.
        self.layers = nn.ModuleList()
        self.params = []

        # 4. Per-space SyntacticLayer dispatch lives on each space
        # (``space.syntacticLayer``); SymbolSpace itself no longer owns a
        # central SyntacticLayer instance.
        # 4a. Chart + host-layer registry. Per the 2026-05-01 syntactic-
        # layer refactor (doc/specs/2026-05-01-syntactic-layer-refactor.md):
        # SymbolSpace owns a Chart that runs CKY inside / outside passes
        # and writes per-(space_role, step) rule selections into
        # ``current_rules`` / ``generate_rules``. Each per-space
        # SyntacticLayer registers its parametrized layers via
        # ``register_host_layer``; the chart consults
        # ``host_layer(space_role, rule_name)`` to fire host-owned folds.
        self._host_layer_registry = {}
        # Initialize current_rules / generate_rules from the grammar
        # XML's per-space_role natural folds. Per the 2026-05-07 rollback,
        # the grammar XML is the sole source of truth -- with no
        # ``default_rule`` code-level fallback the per-stage Spaces'
        # syntacticLayer dispatch must always have rules to fire.
        # ``compose`` / ``generate`` overwrite these on call.
        self.current_rules = self._default_compose_rules()
        self.generate_rules = self._default_generate_rules()
        # First-class routing decision (ADDITIVE companion to
        # ``current_rules``; never replaces it -- see ``RoutingState``).
        # Built in ``compose`` (both the default-only fast path and the
        # full-router path) right after ``current_rules`` is set. Carries
        # the dense ``[B, n_rules]`` ``rule_probs`` the intra-sentence
        # predictor consumes. Initialized here from the default fold so
        # ``routing_state`` is always a valid object (its ``rule_probs``
        # is None until the first ``compose`` with a known batch size).
        self.routing_state = self._build_routing_state(
            self.current_rules, batch_size=None)
        # Bumped on each compose / generate. Per-space SyntacticLayers
        # compare against this to know when to reset their per-space_role
        # cursor (Q10.1).
        self._compose_generation = 0
        self._generate_generation = 0
        # Per-sentence serial-parser state, owned directly by SymbolSpace
        # (no separate SentenceState carrier).
        #   ``cursor``      — ``list[int]`` of length 3 (one per space_role
        #                     subsymbolic/CS/SS), the per-space_role rule cursor consumed
        #                     by ``SyntacticLayer._next_rule_name``.
        #                     HOST Python ints (not a tensor) so the
        #                     read inside compiled forwards produces a
        #                     backed Python int that Dynamo can compare
        #                     against ``len(per_step)`` — an int64
        #                     tensor read via ``int(tensor)`` would
        #                     produce an unbacked SymInt and break
        #                     ``fullgraph=True`` at the rule-list
        #                     bounds check. Dynamo specializes the
        #                     traced graph per observed cursor value;
        #                     compose() resets to ``[0, 0, 0]`` at the
        #                     top of every call.
        #   ``recur_pass``  — Python int, PartSpace recurrent-pass
        #                     index that selects ``pi_input[oi]`` from a
        #                     ModuleList (Dynamo-specialized natively;
        #                     Inductor would emit an unbacked SymInt for
        #                     a 0-d tensor source — see D8 capture-gate).
        self.cursor = [0, 0, 0]
        self.recur_pass = 0
        # Forward-only padding target for the static per-word loop
        # (doc/plans/2026-05-20-static-per-word-loop-impl.md §1).
        # The Model sets this to InputSpace.outputShape[0] after
        # construction; 0 means "no padding" so legacy / non-static
        # callers behave unchanged. The reverse cursor is NOT padded
        # — see §2R for the asymmetric left-shift on reconstruction.
        self._target_cursor_length = 0
        # Output realization is the sole owner of this stream. It begins
        # empty; a generate context never substitutes a target teacher or
        # reconstruction seed for it.
        self._generated_word_stream = ()
        self._last_structural_compose_context = None
        self._last_structural_generate_context = None

        # Stage 3 (doc/plans/2026-05-26-two-loop-pi-sigma-substrate.md):
        # the signal router (``LanguageLayer``) is the canonical parser.
        # The CKY ``Chart`` class and the STM shift-reduce path retire
        # here. ``self.languageLayer`` is constructed directly on the
        # SymbolSubSpace -- the chart's lazy ``_ensure_signal_router``
        # indirection is gone.
        _assert_retired_chart_knobs_absent()
        chart_hidden = self._resolve_hidden_dim(nSymbols)
        compose_temperature = float(TheXMLConfig.get(
            "architecture.composeTemperature", 0.0))
        self.languageLayer = LanguageLayer(
            n_input=nSymbols, n_output=nSymbols,
            hidden_dim=chart_hidden,
            # The grammar sees opaque concept codes, including every
            # coordinate. The symbol's located-event content width is not
            # a semantic slice of those codes.
            feature_dim=self.muxedSize,
            max_depth=max(nSymbols - 1, 1),
            temperature=compose_temperature,
        )
        # The signal router's grammar reference (read by per-rule gating
        # and the diagnostics that used to call ``chart.grammar``).
        self.languageLayer.grammar = grammar
        self.layers.append(self.languageLayer)
        # Stage 3: the chart was the GrammarLayer ``_chart_authority``
        # gating per-rule firing via ``should_run_rule``. The chart is
        # retired; SymbolSubSpace itself now serves as the authority --
        # it owns the live grammar and exposes the same
        # ``register_grammar_layer`` / ``should_run_rule`` surface.
        self._registered_grammar_layers = []
        try:
            from Layers import GrammarLayer as _GrammarLayer
            _GrammarLayer.set_chart_authority(self)
        except Exception:
            pass

        # 5. Per-space SyntacticLayer attachment. The perceptual
        # and conceptual spaces also get a ``symbolSpace`` back-reference
        # so they can route through the shared buffer, but only the
        # symbolic space's compose() fires the chart.
        # Post-split: grammar's canonical home is S; the
        # SyntacticLayers at the subsymbolic and CS space_roles are retained
        # as backward-compat dispatchers that no-op for grammars omitting
        # per-space_role rules. They're not the architectural locus of grammar
        # after the split (SS is), but the mechanism stays in place so
        # legacy configs continue to function and so any future
        # subsymbolic/CS-space_role rule (e.g. for lift/lower at concept_dim) can
        # still fire through the chart's per-space_role dispatch.
        if perceptualSpace is not None:
            perceptualSpace.attach_symbolSpace(self)
            # subsymbolic-space_role SyntacticLayer retired (2026-05-18 CS/SS split): the
            # perceptual space no longer carries a chart-dispatched
            # SyntacticLayer. ``attach_symbolSpace`` (shared-buffer
            # back-ref) is unrelated wiring and is kept. The space_role='subsymbolic'
            # branch in ``_attach_per_space_syntactic_layer`` is now
            # unreached but left dead-safe.
        if conceptualSpace is not None:
            conceptualSpace.attach_symbolSpace(self)
            self._attach_per_space_syntactic_layer(
                conceptualSpace, space_role='CS')
        if conceptualSpace is not None:
            # Symbolic operators are downstream of concepts.  Keep their
            # dispatcher physically on SymbolSpace, and use ConceptualSpace
            # solely as the operand-geometry host.  This preserves the distinct
            # CS-role dispatcher already owned by ConceptualSpace.
            self._attach_per_space_syntactic_layer(
                conceptualSpace, space_role='SS', owner_space=self)

        # 5b. Signal-router grammar wiring. The LanguageLayer needs
        # explicit op modules attached to its per-space_role scorers before
        # compose() can fire. We wire from the host_layer registry
        # populated in step 5 above. Stage 3 (chart retirement): this
        # always runs -- the signal router is the canonical parser.
        self._wire_signal_router_grammar_ops()
        # ``LanguageLayer`` starts with empty unary/binary ModuleDicts.  The
        # wiring call above constructs their routing anchors, chooser MLPs,
        # and comparator, so taking the optimizer snapshot before it would
        # omit every router-local Parameter while still saving them in the
        # state_dict.  Enlist only after wiring; identity dedup preserves the
        # single optimizer owner for host grammar layers shared with CS.
        for p in self.languageLayer.parameters():
            if p.requires_grad and all(p is not q for q in self.params):
                self.params.append(p)

        # 6. TruthLayer -- shared truth store for symbolic activations.
        # Lives on SymbolSpace so WholeSpace doesn't have to carry it
        # alongside its already heavy pi/sort/codebook machinery.
        try:
            max_truths = int(TheXMLConfig.get("SymbolSpace.truthMaxEntries"))
        except (KeyError, TypeError, ValueError):
            max_truths = 1024
        # Truths and relative triples hold IDEAS (concept codes): the
        # concept width, not the symbol's content width (2026-09-14).
        self.truth_layer = TruthLayer(muxed, max_truths=max_truths)
        if self.truth_layer not in self.layers:
            self.layers.append(self.truth_layer)
        for p in self.truth_layer.parameters():
            if all(p is not q for q in self.params):
                self.params.append(p)

        # The store holds ideas: its content is the what of an idea's event.
        if ltm_store is not None:
            import weakref
            object.__setattr__(self, '_ltm_store_ref', weakref.ref(ltm_store))
            self.truth_layer.attach_ltm(ltm_store)
        else:
            _ltm_cap = int(TheXMLConfig.space(
                "SymbolSpace", "ltmCapacity", default=max_truths) or max_truths)
            # The input batch bounds the simultaneous stream memberships; the
            # form event owns the clock band before the conceptual complement.
            _paired = getattr(getattr(conceptualSpace, 'similarity_codebook', None), 'mereology', None)
            self._owned_ltm_store = LTM0(muxed, capacity=_ltm_cap, content_width=nWhat,
                episodic_concepts=int(TheXMLConfig.space('SymbolSpace', 'episodicConcepts', 4)),
                relation_capacity=int(TheXMLConfig.space("SymbolSpace","relationCapacity",8192)),
                percept_width=getattr(_paired, 'percept_event_width', muxed))
            self.truth_layer.attach_ltm(self._owned_ltm_store)
            self.register_load_state_dict_post_hook(self._revive_ltm_post_load)
        self._stateless = bool(TheXMLConfig.get("architecture.stateless"))

        # 6b. Category codebook -- learned embedding per derivation label.
        # The first len(TheGrammar.categories) rows are reserved one-per-
        # label (category_index maps 'S' -> 0, 'VO' -> 1, ... in sorted
        # order); extra capacity is kept for the legacy pos_lookup path
        # (nearest-neighbor over activations). Not registered in
        # self.layers (no training-loop integration yet); the
        # VectorQuantize backend provides the nn.Module bookkeeping.
        #
        # Step 6: capacity is now max(64, len(categories)) so a richer
        # grammar.cfg (Layer 1 productions add VO, NP, VP, AP, MP, PP,
        # DEF, HAS plus the closed-class terminals) cannot overflow the
        # per-label slot reservation.  Legacy XML grammars stay at 64
        # since their category set is small.
        # Category / part-of-speech codebook.  This is the SymbolSpace's
        # ONLY codebook -- distinct from WholeSpace's symbol-prototype
        # codebook on ``WholeSpace.subspace.what.W``.
        #
        # Stores learned ``pos_dim``-wide embeddings for grammar
        # nonterminals AND POS terminals (S, NP, VP, AP, MP, PP, N, V,
        # ADJ, ADV, DET, P, O, '?', plus headroom).  Keyed by name via
        # ``self.category_index: dict[str, int]``; row ``i`` is the
        # embedding for category ``ordered_categories[i]``.
        #
        # Read by:
        #   * the chart's per-leaf POS scorer (Language.py: ``_chart_pos``,
        #     ``_apply_codebook_pos_seed``)
        #   * the rule predictor's input stack (the parsing-history
        #     vectors pushed onto ``self.category_stack``)
        # NOT used for symbol quantization -- that runs against the
        # symbolic codebook on WholeSpace.subspace.what.
        #
        # 2026-05-20 category_codebook retirement (plan
        # ``doc/plans/2026-05-20-knowledge-artifact-order-typed-stm.md``):
        # the embedding is now an ``nn.Embedding[N_categories, pos_dim]``
        # rather than a ``Codebook``. The codebook's VQ / polarity /
        # meronomy / SVD machinery was never used by the category-label
        # consumers; a plain Embedding is the right type and removes the
        # weight (no Codebook hidden state in the checkpoint).
        pos_dim = 4  # embedding width; also the category stack vector dim
        category_capacity = max(64, len(TheGrammar.categories))
        self.category_embedding = nn.Embedding(category_capacity, pos_dim)
        # Feed the manual optimizer-feed list (consumed by
        # ``getParameters``); ``nn.Embedding`` auto-registers its weight
        # as a Parameter on the parent module via attribute assignment,
        # but ``self.params`` is the canonical list callers walk.
        for p in self.category_embedding.parameters():
            if all(p is not q for q in self.params):
                self.params.append(p)
        self.category_index = {
            name: idx for idx, name in enumerate(TheGrammar.categories)
        }
        # 6c. Category stack -- push/pop store for category-embedding
        # vectors during parsing. One frame per reduction step.
        self.category_stack = CategoryStack(dim=pos_dim)

        # 6c'. Reconstruction stack -- SymbolSpace owns the sentence's
        # detached forward-construction teacher.  A W-position may contribute
        # a word, a binary choice, a unary choice, and a boundary fold, so the
        # configured word capacity needs four trace slots per position.
        try:
            trace_words = int(TheXMLConfig.get(
                "architecture.occurrenceCapacity", default=16) or 16)
        except (TypeError, ValueError):
            trace_words = 16
        self.reconstruction_stack = ReconstructionStack(
            max_depth=max(64, 4 * trace_words))

        # Historical checkpoints may contain reverse_chooser keys; loading
        # drops them. The tied inverse has no independent student parameters.
        self.detached_reverse = False
        self.reverse_chooser = None

        # Shared activation prediction has one owner. What memory remains
        # independent when expectation is disabled.
        self.expectation = None
        # Interaction state has one owner, independent of expectation.
        self.what_memory = WhatInteractionMemory(
            batch=1,
            capacity=int(TheXMLConfig.space(
                "SymbolSpace", "ltmCapacity", default=1024) or 1024))
        try:
            n_sym_rows = int(wholeSpace.outputShape[0])
        except (AttributeError, IndexError, TypeError):
            n_sym_rows = int(getattr(wholeSpace, 'nVectors', 0) or 0)
        self._expectation_options = (dict(
            n_symbols=n_sym_rows,
            max_depth=int(getattr(self.__dict__.get('subspace'), 'max_depth', 256) or 256),
            n_dim=muxed,
            concept_dim=int(concept_dim),
            ltm_capacity=int(TheXMLConfig.space("SymbolSpace", "ltmCapacity", default=1024) or 1024),
        ) if n_sym_rows > 0 and muxed > 0 else None)
        if (bool(TheXMLConfig.training("sentenceExpectation", True)) or bool(TheXMLConfig.training("wordExpectation"))) and self._expectation_options:
            self.ensure_sentence_expectation()

        # -- pipeline-carried per-batch state -----------------------------
        # batch / svo_dim track the per-row state allocations below.
        # ensure_batch() resizes them in step.
        self.batch = 1
        self.svo_dim = int(symbol_dim)

        # last_svo: (subject, verb, object) snapshot from the most recent
        # chart-compose trace. Stored as [B, 3, svo_dim] + a [B] bool valid
        # mask so each batch row is independent. Written via set_last_svo;
        # cleared by clear_last_svo (also at Reset on sentence boundary).
        # persistent=False: runtime scratch state, not learned weights.
        # Excluding from state_dict avoids load-time shape mismatches when
        # the live model rebuilds at batch=1 and ensure_batch() resizes later.
        self.register_buffer(
            "_last_svo", torch.zeros(self.batch, 3, self.svo_dim),
            persistent=False)
        self.register_buffer(
            "_svo_valid", torch.zeros(self.batch, dtype=torch.bool),
            persistent=False)

        self._source_batch = int(self.batch)

        # Per-source-row sentence-completed signal driven by
        # SyntacticLayer.compose: True for row b when this tick's parse
        # derivation matches a configured Grammar start pattern. Outer
        # doc-streaming loop drains via drain_sentence_completed() after
        # each runBatch and dispatches soft_reset(batch=b). Host-side
        # list (no GPU sync); resized to B by ensure_microbatch.
        self._sentence_completed = [False] * self.batch

        # -- typed STM stack (Phase D of the 2026-05-21 SymbolSubSpace /
        # STM Layer refactor) ---------------------------------------------
        # The parallel-tensor stack carrying per-frame ``category`` /
        # ``order`` / ``ref_id`` metadata alongside the vector payload.
        # Formerly ``TypedStack`` lived at ``ConceptualSpace._stm_typed``;
        # it is now SymbolSubSpace's own data. The ``ShortTermMemory`` Layer
        # on ``ConceptualSpace`` (Phase E) reads / writes these buffers.
        # Capacity defaults to ConceptualSpace's stm_capacity (XML
        # ``<stmCapacity>`` -- see ConceptualSpace.__init__), else 8.
        try:
            stm_capacity = int(getattr(conceptualSpace, 'stm_capacity', 0))
        except (TypeError, ValueError):
            stm_capacity = 0
        if stm_capacity <= 0:
            stm_capacity = 8
        self._stm_capacity = int(stm_capacity)
        self._stm_payload_dim = int(concept_dim)
        # TypedStack-equivalent public attributes (mirror its old API
        # so legacy callers and tests still see ``.max_depth`` / ``.dim``
        # on the stack carrier).
        self.max_depth = self._stm_capacity
        self.dim = self._stm_payload_dim
        cap = self._stm_capacity
        dim_p = self._stm_payload_dim
        # Float payload + long-typed metadata, all sized to ``self.batch``
        # (which ``ensure_batch`` / ``ensure_microbatch`` grow on demand).
        self.register_buffer(
            '_buffer',
            torch.zeros(self.batch, cap, dim_p),
            persistent=False)
        self.register_buffer(
            '_category',
            torch.full((self.batch, cap), -1, dtype=torch.long),
            persistent=False)
        self.register_buffer(
            '_order',
            torch.zeros((self.batch, cap), dtype=torch.long),
            persistent=False)
        self.register_buffer(
            '_ref_id',
            torch.full((self.batch, cap), -1, dtype=torch.long),
            persistent=False)
        self.register_buffer(
            '_depth',
            torch.zeros(self.batch, dtype=torch.long),
            persistent=False)
        # Parallel host-side string-form category names. Populated when
        # ``retain`` is given ``category_id_str``; left ``None`` when the
        # int id is the primary form.
        self._category_names = [
            [None] * cap for _ in range(self.batch)
        ]

        # -- legacy idea-stack buffers (Phase E completion of doc/specs/
        # 2026-05-21-wordsubspace-stm-layer-refactor.md) --------------------
        # The CKY-compose chart pushes unquantized CS-space_role activations
        # ("ideas") via the ``ShortTermMemory`` Layer; spec §"Removed
        # Public Surfaces" calls for that Layer to be data-free. The
        # idea-stack data therefore lives on SymbolSubSpace alongside the
        # typed STM (separate parallel buffers; the chart's push doesn't
        # carry typed metadata so they cannot share a row). The
        # ``ShortTermMemory`` Layer proxies ``retain`` / ``peek`` /
        # ``snapshot`` / ``push_step`` / ``push_window_batch`` /
        # ``push_step_masked`` / ``size`` / ``is_full`` / ``is_empty`` /
        # ``clear`` / ``ensure_batch`` / ``ensure_capacity`` to the
        # ``_idea_*`` methods below via the back-reference attached at
        # ``SymbolSubSpace.__init__`` tail.
        self._idea_capacity = cap
        self._idea_max_depth_host = 0
        self.register_buffer(
            '_idea_buffer',
            torch.zeros(self.batch, cap, dim_p),
            persistent=False)
        self.register_buffer(
            '_idea_depth',
            torch.zeros(self.batch, dtype=torch.long),
            persistent=False)

        # Attach this SymbolSubSpace to conceptualSpace.stm so the
        # ShortTermMemory Layer can route its data-accessor methods to
        # our idea-stack buffers (Phase E completion).
        stm_layer = getattr(conceptualSpace, 'stm', None)
        if stm_layer is not None and hasattr(stm_layer, 'attach_word_subspace'):
            stm_layer.attach_word_subspace(self)

    # -- typed STM stack API (formerly TypedStack methods) -------------------
    # Mirrors the public surface of the retired ``typed_stack.TypedStack``.
    # Callers pass the row index ``b`` (host-side int); all four parallel
    # buffers stay in sync. The ``ShortTermMemory`` Layer on
    # ``ConceptualSpace`` invokes these via
    # ``ss.push(...)`` / ``ss.pop(b)`` / ``ss.top(b)`` etc.


    def push(self, b, vec, *, category_id=None, category_id_str=None,
             order=0, ref_id=-1):
        """Push one frame onto row ``b``'s typed STM stack.

        ``category_id`` (int) and / or ``category_id_str`` (str) may be
        provided. At least one must be set. When only the string form
        is given, the int slot defaults to -1 and the integer-keyed
        admissibility paths can't be used until a codebook lookup fills
        in the id.
        """
        if category_id is None and category_id_str is None:
            raise ValueError(
                "SymbolSubSpace.push: provide category_id or category_id_str")
        d = int(self._depth[b].item())
        assert d < self.max_depth, (
            f"SymbolSubSpace STM overflow at row {b}: "
            f"max_depth={self.max_depth}")
        self._buffer[b, d] = vec.to(
            device=self._buffer.device, dtype=self._buffer.dtype)
        self._category[b, d] = (
            int(category_id) if category_id is not None else -1)
        self._order[b, d] = int(order)
        self._ref_id[b, d] = int(ref_id)
        self._category_names[b][d] = category_id_str
        self._depth[b] = d + 1

    def pop(self, b):
        """Pop the top frame from row ``b`` and return its metadata.

        Returns a dict with ``payload``, ``category`` (int),
        ``category_str`` (Optional[str]), ``order``, ``ref_id``.
        """
        d = int(self._depth[b].item())
        assert d > 0, (
            f"SymbolSubSpace STM underflow at row {b}: stack is empty")
        top_slot = d - 1
        out = {
            'payload':  self._buffer[b, top_slot].clone(),
            'category': int(self._category[b, top_slot].item()),
            'category_str': self._category_names[b][top_slot],
            'order':    int(self._order[b, top_slot].item()),
            'ref_id':   int(self._ref_id[b, top_slot].item()),
        }
        self._buffer[b, top_slot] = 0
        self._category[b, top_slot] = -1
        self._order[b, top_slot] = 0
        self._ref_id[b, top_slot] = -1
        self._category_names[b][top_slot] = None
        self._depth[b] = top_slot
        return out

    def top(self, b, k=1):
        """Peek at the k-th frame from the top on row ``b`` without popping
        (k=1 is the most recent; k=2 the one beneath it; etc.).
        """
        d = int(self._depth[b].item())
        assert d >= k, (
            f"SymbolSubSpace.top: row {b} has {d} items, asked for k={k}")
        slot = d - k
        return {
            'payload':  self._buffer[b, slot].clone(),
            'category': int(self._category[b, slot].item()),
            'category_str': self._category_names[b][slot],
            'order':    int(self._order[b, slot].item()),
            'ref_id':   int(self._ref_id[b, slot].item()),
        }

    def reduce_admissibility(self, b, rule_signatures):
        """Build the admissibility mask for row ``b``'s current stack top.

        Reads the top two items (or top one for unary REDUCEs at
        depth==1) and matches against each rule signature via
        :func:`embed.admissibility_mask`. Returns a length-
        ``len(rule_signatures)`` ``BoolTensor``.

        Convention: with depth ``d``, the "left operand" is slot
        ``d-2`` (second from top) and the "right operand" is slot
        ``d-1`` (top). When ``d == 1``, only ``left`` is set --
        producing a unary admissibility check.
        """
        from embed import admissibility_mask as _admissibility_mask
        d = int(self._depth[b].item())
        if d == 0:
            return torch.zeros(len(rule_signatures), dtype=torch.bool)
        right_slot = d - 1
        left_slot = d - 2 if d >= 2 else d - 1
        if d == 1:
            return _admissibility_mask(
                rule_signatures,
                left_cat=self._category_names[b][left_slot]
                or str(int(self._category[b, left_slot].item())),
                left_order=int(self._order[b, left_slot].item()),
            )
        return _admissibility_mask(
            rule_signatures,
            left_cat=self._category_names[b][left_slot]
            or str(int(self._category[b, left_slot].item())),
            left_order=int(self._order[b, left_slot].item()),
            right_cat=self._category_names[b][right_slot]
            or str(int(self._category[b, right_slot].item())),
            right_order=int(self._order[b, right_slot].item()),
        )

    def _ensure_stm_batch(self, batch):
        """Grow the typed-STM row dimension to ``batch``, preserving
        existing live stack state. Called from ``ensure_batch`` so the
        STM (and the parallel idea-stack buffers) stays in lockstep
        with the rest of SymbolSubSpace's per-row buffers.
        """
        batch = int(batch)
        if batch <= self._buffer.shape[0]:
            return
        device = self._buffer.device
        cap = self._stm_capacity
        dim_p = self._stm_payload_dim
        prev = self._buffer.shape[0]
        new_buffer = torch.zeros(
            batch, cap, dim_p,
            dtype=self._buffer.dtype, device=device)
        new_category = torch.full(
            (batch, cap), -1,
            dtype=self._category.dtype, device=device)
        new_order = torch.zeros(
            (batch, cap),
            dtype=self._order.dtype, device=device)
        new_ref_id = torch.full(
            (batch, cap), -1,
            dtype=self._ref_id.dtype, device=device)
        new_depth = torch.zeros(
            batch, dtype=self._depth.dtype, device=device)
        new_buffer[:prev] = self._buffer
        new_category[:prev] = self._category
        new_order[:prev] = self._order
        new_ref_id[:prev] = self._ref_id
        new_depth[:prev] = self._depth
        self._buffer = new_buffer
        self._category = new_category
        self._order = new_order
        self._ref_id = new_ref_id
        self._depth = new_depth
        self._category_names.extend(
            [[None] * cap for _ in range(batch - prev)])
        # Mirror the resize onto the legacy idea-stack buffers (Phase E
        # completion of the 2026-05-21 refactor). Fresh allocation
        # zero-fills new rows; existing live state is preserved.
        idea_cap = self._idea_capacity
        new_idea_buf = torch.zeros(
            batch, idea_cap, dim_p,
            dtype=self._idea_buffer.dtype, device=device)
        new_idea_depth = torch.zeros(
            batch, dtype=self._idea_depth.dtype, device=device)
        new_idea_buf[:prev] = self._idea_buffer
        new_idea_depth[:prev] = self._idea_depth
        self._idea_buffer = new_idea_buf
        self._idea_depth = new_idea_depth

    # -- idea-stack methods (Phase E completion: chart's
    # ``ShortTermMemory.push`` / ``peek`` / etc. proxy here) ---------------

    def idea_push(self, b, idea):
        """Untyped push onto row ``b`` of the idea stack. Mirrors the
        retired ``ShortTermMemory.push(b, idea)``.

        Newest-at-slot-0 convention: the new idea lands at slot 0 and the
        existing occupants shift RIGHT (slots ``[0, depth)`` -> ``[1,
        depth+1)``). Overflow RAISES (capacity is managed by the caller /
        the rolling-window ``_stm_shift_and_push``; ``retain`` itself is the
        strict-bound primitive).
        """
        depth = int(self._idea_depth[b].item())
        if depth >= self._idea_capacity:
            raise RuntimeError(
                f"SymbolSubSpace.idea_push: row {b} is at capacity "
                f"({self._idea_capacity}); reduce before pushing further.")
        if depth > 0:
            self._idea_buffer[b, 1:depth + 1] = self._idea_buffer[
                b, 0:depth].clone()
        self._idea_buffer[b, 0] = idea
        self._idea_depth[b] = depth + 1
        if depth + 1 > self._idea_max_depth_host:
            self._idea_max_depth_host = depth + 1

    def idea_push_step(self, ideas):
        """Vectorised single-step push: shape ``[B, D]``.

        Newest-at-slot-0: shift every row's stack RIGHT by one slot, then
        write the new idea to slot 0.
        """
        B, D = ideas.shape
        buf = self._idea_buffer
        cap = int(buf.shape[1])
        if cap > 1:
            buf[:, 1:cap] = buf[:, 0:cap - 1].clone()
        buf[:, 0] = ideas
        self._idea_depth = self._idea_depth + 1
        self._idea_max_depth_host = self._idea_max_depth_host + 1

    def idea_size(self, b):
        """Current depth (number of occupied slots) for row ``b``."""
        return int(self._idea_depth[b].item())

    def idea_ensure_capacity(self, capacity):
        """Grow the per-slot capacity to at least ``capacity`` (grow-only)."""
        capacity = int(capacity)
        if capacity <= self._idea_capacity:
            return
        device = self._idea_buffer.device
        B = int(self._idea_buffer.shape[0])
        new_buf = torch.zeros(
            B, capacity, self._stm_payload_dim, device=device,
            dtype=self._idea_buffer.dtype)
        old_cap = int(self._idea_buffer.shape[1])
        if old_cap > 0:
            new_buf[:, :old_cap, :] = self._idea_buffer
        self._idea_buffer = new_buf
        self._idea_capacity = capacity

    # -- WS-side constituent stack (MeronomySpec §6 rev 2026-06-10c/11;
    # MeronomyPlan Stage 7) -------------------------------------------
    # The serial-mode ANALYSIS workspace: symbolic constituents under
    # analysis, word codes at the leaves -- the dual of the PS-side
    # ``_idea_*`` stack (which is structurally unchanged and holds
    # semantic referent content). Same newest-at-slot-0 convention and
    # capacity discipline. Allocated lazily on first use: parallel mode
    # never touches it (the duals engage only in serial mode), so the
    # stack stays dark for every existing path.

    def _ensure_constituent_stack(self, code_dim=None):
        """Lazily allocate the constituent stack beside the idea stack."""
        if getattr(self, '_constituent_buffer', None) is not None:
            return
        B = int(self._idea_buffer.shape[0])
        D = int(code_dim if code_dim is not None else self._stm_payload_dim)
        cap = int(self._idea_capacity)
        device = self._idea_buffer.device
        self._constituent_buffer = torch.zeros(B, cap, D, device=device)
        self._constituent_depth = torch.zeros(
            B, dtype=torch.long, device=device)

    def constituent_depth_of(self, b):
        """Current analysis-stack depth for row ``b`` (0 when dark)."""
        if getattr(self, '_constituent_buffer', None) is None:
            return 0
        return int(self._constituent_depth[b].item())

    def constituent_peek(self, b, n=0):
        """The n-th most recent constituent (newest at 0)."""
        depth = self.constituent_depth_of(b)
        if n >= depth:
            raise IndexError(
                f"constituent_peek({b}, {n}): depth is {depth}")
        return self._constituent_buffer[b, n]

    def constituent_push(self, b, code):
        """One ANALYSIS write: push a symbolic constituent (newest at 0).

        Overflow raises, mirroring ``idea_push`` -- capacity is the
        workspace's Miller cap, managed by the caller.
        """
        code = torch.as_tensor(code)
        self._ensure_constituent_stack(code_dim=int(code.shape[-1]))
        depth = int(self._constituent_depth[b].item())
        cap = int(self._constituent_buffer.shape[1])
        if depth >= cap:
            raise RuntimeError(
                f"SymbolSubSpace.constituent_push: row {b} is at capacity "
                f"({cap}); split/shift before pushing further.")
        if depth > 0:
            self._constituent_buffer[b, 1:depth + 1] = \
                self._constituent_buffer[b, 0:depth].clone()
        self._constituent_buffer[b, 0] = code
        self._constituent_depth[b] = depth + 1

    def constituent_pop(self, b):
        """Pop and return the newest constituent (slot 0)."""
        depth = self.constituent_depth_of(b)
        if depth == 0:
            raise RuntimeError(
                f"SymbolSubSpace.constituent_pop: row {b} is empty")
        top = self._constituent_buffer[b, 0].clone()
        if depth > 1:
            self._constituent_buffer[b, 0:depth - 1] = \
                self._constituent_buffer[b, 1:depth].clone()
        self._constituent_buffer[b, depth - 1] = 0
        self._constituent_depth[b] = depth - 1
        return top

    def constituent_split(self, b, left, right):
        """The binary SPLIT move (the serial form of π; spec §6 rev c).

        Replaces the top constituent with its two parts -- ONE move,
        one stack written (the single-writer mutex counts this as the
        tick's move). ``left`` lands newest (slot 0), ``right`` beneath
        it, mirroring left-to-right analysis order.
        """
        self.constituent_pop(b)
        self.constituent_push(b, torch.as_tensor(right))
        self.constituent_push(b, torch.as_tensor(left))

    def constituent_clear(self):
        """Sentence-boundary reset of the analysis stack (idempotent)."""
        if getattr(self, '_constituent_buffer', None) is None:
            return
        self._constituent_buffer.zero_()
        self._constituent_depth.zero_()

    # -- per-row last_svo accessors ---------------------------------------
    def set_last_svo(self, b, subj, verb, obj):
        """Write the SVO triple for batch row ``b``.

        Stamps the three vectors into the ``[B, 3, svo_dim]`` buffer
        and marks the row's valid flag True. Subsequent reads via
        ``get_last_svo`` until ``clear_last_svo`` fires.
        """
        self._last_svo[b, 0] = subj
        self._last_svo[b, 1] = verb
        self._last_svo[b, 2] = obj
        self._svo_valid[b] = True

    def get_last_svo(self, b):
        """Return ``(subj, verb, obj)`` tensors for batch row ``b``.

        Caller is responsible for checking ``svo_valid(b)`` first;
        otherwise the returned vectors may be stale or zero.
        """
        e = self._last_svo[b]
        return e[0], e[1], e[2]

    def svo_valid(self, b):
        """True iff set_last_svo has fired for row ``b`` since last clear.

        Cheap CPU sync via ``.item()``; do not call inside tight loops.
        """
        return bool(self._svo_valid[b].item())

    def clear_last_svo(self, b=None):
        """Clear the SVO valid mask for row ``b`` (or all rows when None).

        Does not zero the underlying tensor -- subsequent ``get_last_svo``
        will return stale data unless re-stamped by ``set_last_svo``.
        """
        if torch.compiler.is_exporting():
            # Host bookkeeping -- skip under torch.export. ``_svo_valid`` is not
            # a registered buffer, so it lifts as a CONSTANT and this in-place
            # ``zero_()`` trips executorch edge-lowering ("Constant ... is
            # mutated in the forward method. Pls register it as buffer"). The
            # mask only gates the NEXT cycle's get_last_svo; it never feeds the
            # exported head prediction, so skipping it during export is a no-op
            # on the traced output (normal/compiled runs are unaffected).
            return
        if b is None:
            self._svo_valid.zero_()
        else:
            self._svo_valid[b] = False

    # -- Category helpers ---------------------------------------------
    def category_lookup(self, category):
        """Return the learned embedding row for a derivation label.

        One entry per label: ``category_index['S'] = 0``,
        ``category_index['VO'] = 1``, etc. Looks up directly by index —
        no activation-similarity snap — so this is the canonical path
        for "embedding for category X" when the label is already known
        from the grammar.

        Args:
            category: string category name ('S', 'VO', ...) or int
                row index into ``category_embedding``.

        Returns:
            Tensor of shape ``(pos_dim,)`` — the embedding row.
        """
        if isinstance(category, str):
            idx = self.category_index[category]
        else:
            idx = int(category)
        return self.category_embedding.weight[idx]

    # -- PoS helpers (legacy) -----------------------------------------
    def pos_lookup(self, active_symbols):
        """Activation-similarity nearest-neighbor lookup into the embedding.

        Legacy path kept so ``WholeSpace.forward`` (and its tests) can
        map an active-symbol pattern to an embedding row without knowing
        the grammar category up-front. New code that already has the
        category name should use ``category_lookup(name)`` instead.

        Args:
            active_symbols: 1-D tensor of shape [N], typically resolved
                activations from WholeSpace.resolve().

        Returns:
            Tensor of shape (pos_dim,) -- the matching prototype row.
        """
        w = self.category_embedding.weight  # [N_categories, pos_dim]
        # Project active_symbols to a query vector by taking the weighted
        # mean of codebook rows, then snap to the nearest row.
        # For a pure lookup, we map from symbol-index space to a scalar
        # by summing activation * codebook row for each symbol slot
        # (mod number of codebook rows).
        n_sym = active_symbols.shape[0]
        n_cb = w.shape[0]
        # Compute a soft query: sum active_symbols[i] * w[i % n_cb]
        indices = torch.arange(n_sym, device=w.device) % n_cb
        query = (active_symbols.to(w.device).unsqueeze(-1) * w[indices]).sum(0)  # [4]
        # Nearest-neighbor snap: argmax cosine similarity
        query_norm = query / (query.norm() + 1e-8)
        w_norm = w / (w.norm(dim=-1, keepdim=True) + 1e-8)
        idx = (w_norm @ query_norm).argmax()
        return w[idx]

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        for key in [k for k in state_dict if k.startswith(prefix + 'rule_predictor.')]:
            state_dict.pop(key, None)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    # -- reconstruction stack -----------------------------------------
    def record_derivation(self, rule_id, word_id, b=0):
        """Record a (rule_id, word_id) derivation step on row ``b``'s reconstruction stack.

        Compatibility surface for explicit derivation producers. The live
        serial path records its tensor teachers on the same stack via
        ``store_words`` / ``store_leaves`` / ``record_reduction``.
        """
        self.reconstruction_stack.push(b, rule_id, word_id)

    def set_generated_word_stream(self, stream):
        """Install an output-owned emitted prefix for structural generation.

        Input teachers and reconstruction seeds are intentionally not accepted
        as substitutes. The stored snapshot cannot be mutated by a later
        output step or by an operator receiving a context.
        """
        self._generated_word_stream = _freeze_structural_snapshot(stream)

    def _structural_grammar_context(self, *, phase, input_stream=None):
        """Build the one capability-limited context for a structural face.

        Compose owns its current input stream. Generate owns only its emitted
        output prefix, so ``input_stream`` is purposefully ignored in that
        branch even where a legacy caller passes a reconstruction target.
        """
        phase = str(phase)
        if phase == 'compose':
            stream = input_stream if input_stream is not None else ()
        elif phase == 'generate':
            stream = getattr(self, '_generated_word_stream', ())
        else:
            raise ValueError('structural grammar context phase must be compose or generate')
        return StructuralGrammarContext(
            word_stream=_freeze_structural_snapshot(stream),
            conceptual_space=_conceptual_space_capability(self),
            primed_symbols=None,
            phase=phase)

    # -- chart compose / generate (2026-05-01 refactor) ---------------
    def compose(self, input_vectors, subspace=None):
        """Run the signal router's compose pass; populate
        ``self.current_rules``.

        Idempotent within a forward pass: each per-space SyntacticLayer
        resets its per-space_role cursor to 0 and pops one rule per fold step.

        Fast paths (no router compose):
          * ``_grammar_is_default_only`` — every rule is the unary pi /
            sigma fold; rule selection is fully determined by the
            grammar XML so the router adds no information.

        Stage 3 (doc/plans/2026-05-26-two-loop-pi-sigma-substrate.md):
        the CKY ``Chart`` and STM shift-reduce parsers retire; the
        signal router (``self.languageLayer``) is the canonical parser.
        The ``<parserBackend>`` and ``<routerKind>`` knobs that gated
        the legacy paths raise loudly at config load.

        WS-analysis / CS-execution split
        --------------------------------
        Conceptually this is the WS-side analysis stage: a soft
        superposition over the taxonymic codebook that selects, per
        space_role, a hard rule list (the returned ``current_rules`` dict,
        ``{space_role: [rule_id, ...]}``). The CS-side execution stage --
        actually applying the chosen reductions (lift / lower / union /
        intersection / swap / quantize / not) to the concept tensors --
        runs in ``ConceptualSpace.forward`` (and the WholeSpace
        stack-route path) and the per-space_role ``SyntacticLayer`` cursors
        during reverse. Only lift / lower / union / intersection consult
        the codebook (inverse-recommended via ``Ops.unionReverse``
        / ``Ops.intersectionReverse``); swap / quantize / not are
        tensor-only.

        Implementation caveat (read before trusting the split as a code
        boundary): on the DEFAULT-ONLY fast path the split holds
        cleanly -- ``compose`` emits ``current_rules`` from the grammar
        XML and runs NO tensor reduction, and the per-space_role
        ``SyntacticLayer.forward`` cursors execute the unary pi / sigma
        fold (CS-side). On the FULL-ROUTER path, however,
        ``LanguageLayer.compose`` currently does BOTH: it selects the
        rules AND folds the slab tensorially through the op modules
        (``OperationSelectionLayer.forward`` -> ``op(left,
        right)``), caching the [B, 1, D] root in ``_last_root_state``.
        The per-space_role ``SyntacticLayer.forward`` / ``reverse`` then
        deliberately SKIP re-execution on that path (guarded by
        ``not _grammar_is_default_only``) precisely because re-running
        the ops would double-apply them. So in the full-router case the
        WS-analysis and CS-execution stages are co-located inside
        ``LanguageLayer.compose`` rather than separated across the
        modules named above. See plan task 5 follow-up.
        """
        grammar_context = self._structural_grammar_context(
            phase='compose', input_stream=input_vectors)
        self._last_structural_compose_context = grammar_context
        # Per-compose cursor reset. The OLD semantics zeroed each
        # per-space_role SyntacticLayer cursor lazily on every compose() call
        # (via the ``gen != _cursor_compose_gen`` branch keyed off this
        # counter). On the SymbolSpace.cursor path we reproduce that
        # EXACTLY with an unconditional in-place reset of all space_roles'
        # cursors at the top of compose -- no data-dependent Python
        # branch on a per-batch nn.Module int (recompile cause #3
        # eliminated). ``cursor`` is a host list[int] so the read in
        # SyntacticLayer._next_rule_name traces cleanly under Dynamo
        # (no unbacked SymInt from ``int(tensor)``).
        for i in range(len(self.cursor)):
            self.cursor[i] = 0
        # Bump the generation counter for any consumers that haven't
        # been migrated off it yet (purely host-side bookkeeping).
        self._compose_generation += 1
        # Two firing modes, gated by ``_grammar_is_default_only``
        # (computed from the configured grammar at __init__ time):
        #
        #   * Default-only fast path — every operational rule is the
        #     unary substrate fold (``pi`` / ``sigma`` arity-1). The
        #     router adds no information; ``current_rules`` is
        #     populated from the grammar XML directly.
        #
        #   * Full router — any other rule is present (``intersection``,
        #     ``union``, ``lift``, ``lower``, ``not``, …). The signal
        #     router runs its compose pass to select per-position
        #     copy / reduce ops.
        #
        # The retired ``<SymbolSpace><useGrammar>`` XML knob used to
        # also gate this; the grammar XML is now the sole driver.
        # Batch size for the dense ``rule_probs``: the per-word /
        # boundary fire passes the STM snapshot ``[B, N, D]`` as
        # ``input_vectors``, so its leading dim is the predictor's B.
        # ``None`` when the operand is not a [B, ...] tensor (the
        # ``RoutingState`` then falls back to inferring B from the rule
        # rows / leaves ``rule_probs=None`` -- see ``_build_routing_state``).
        b_hint = (int(input_vectors.shape[0])
                  if torch.is_tensor(input_vectors) and input_vectors.dim() >= 1
                  else None)
        # A5 fullgraph fix: thread the compose operand's device into the
        # RoutingState build so the dense ``rule_probs`` allocation avoids
        # the non-proxyable ``TheDevice.get()`` inside the traced forward.
        dev_hint = (input_vectors.device
                    if torch.is_tensor(input_vectors) else None)
        if self._grammar_is_default_only:
            self.current_rules = self._default_compose_rules()
            self._pad_S_cursor_to_target(self.current_rules)
            # ADDITIVE: build the first-class RoutingState alongside the
            # (unchanged) ``current_rules`` dict so the intra-sentence
            # predictor can read a dense ``[B, n_rules]`` ``rule_probs``.
            self.routing_state = self._build_routing_state(
                self.current_rules, batch_size=b_hint, device=dev_hint)
            return self.current_rules
        self.current_rules = self.languageLayer.compose(
            input_vectors, self, subspace=subspace,
            grammar_context=grammar_context) or {}
        self._pad_S_cursor_to_target(self.current_rules)
        # ADDITIVE: same RoutingState build on the full-router path.
        self.routing_state = self._build_routing_state(
            self.current_rules, batch_size=b_hint, device=dev_hint)
        return self.current_rules

    def _pad_S_cursor_to_target(self, rules_dict):
        # Forward-only asymmetric padding: extend the SS-space_role rule cursor
        # to ``self._target_cursor_length`` with ``TheGrammar.id_SS``
        # (the no-op grammatical transition).
        # See doc/plans/2026-05-20-static-per-word-loop-impl.md §1.
        # Non-SS space_roles naturally return None past their end (a no-op),
        # so only the SS space_role — the one that owns the per-word stem —
        # needs explicit padding.
        N = int(self._target_cursor_length)
        if N <= 0:
            return rules_dict
        id_SS = TheGrammar.id_SS
        if id_SS is None or rules_dict is None:
            return rules_dict
        s_rules = rules_dict.get('SS')
        if s_rules is None:
            rules_dict['SS'] = [id_SS] * N
            return rules_dict
        if s_rules and isinstance(s_rules[0], list):
            for row in s_rules:
                while len(row) < N:
                    row.append(id_SS)
        else:
            while len(s_rules) < N:
                s_rules.append(id_SS)
        return rules_dict

    def generate(self, target_vectors, subspace=None):
        """Run the signal router's reverse pass; populate
        ``self.generate_rules``.

        Default-only fast path mirrors ``compose``.

        Stage 3 (doc/plans/2026-05-26-two-loop-pi-sigma-substrate.md):
        the signal router (``self.languageLayer``) is the canonical
        parser. The retired chart and STM shift-reduce dispatch paths
        are gone.

        Reverse mirror of the WS-analysis / CS-execution split (see
        ``compose``): this populates ``self.generate_rules`` (the hard
        reverse rule list per space_role). On the default-only path the
        CS-side execution stage is the per-space_role ``SyntacticLayer.reverse``
        cursors, which pop ``generate_rules`` last-applied-first and run
        each rule's inverse fold. On the full-router path
        ``LanguageLayer.generate`` handles the inverse routing
        tensorially and ``SyntacticLayer.reverse`` is a cursor-advance
        no-op (same co-location caveat as ``compose``).
        """
        grammar_context = self._structural_grammar_context(
            phase='generate', input_stream=target_vectors)
        self._last_structural_generate_context = grammar_context
        self._generate_generation += 1
        if self._grammar_is_default_only:
            self.generate_rules = self._default_generate_rules()
            return self.generate_rules
        self.generate_rules = self.languageLayer.generate(
            target_vectors, self, subspace=subspace,
            grammar_context=grammar_context) or {}
        return self.generate_rules

    # Method names that count as the per-space_role "natural fold". The
    # default-only / useGrammar='none' fast paths fire only these from
    # the grammar XML so the per-space dispatch doesn't accidentally
    # invoke compositional operators (not, intersection, lift, ...)
    # that were authored for the chart's selection pass and are
    # disabled under useGrammar='none'. Maps the OLD ``default_rule``
    # semantics ('pi' for CS, 'sigma' for subsymbolic / SS) onto the grammar XML
    # without re-introducing a code-level fallback: when the grammar
    # XML lacks ``C = pi(C)`` / ``S = sigma(S)`` / ``P = sigma(P)``
    # entries the dispatch is correctly a no-op for that space_role.
    _NATURAL_FOLD_METHODS = ('pi', 'sigma')

    # Map a rule's LHS nonterminal to a per-space_role value for dispatch
    # routing. A rule outside the <percepts> / <concepts> / <symbols>
    # lists is tagged ``space_role='SS'`` regardless of LHS; the canonical's LHS is
    # authoritative. Restrict to the three Space space_roles; non-space_role
    # nonterminals (NP, VP, ...) get filtered out by the caller.
    # KEYS are LHS nonterminal categories ('P' / 'C' / 'S'); VALUES are
    # the space_role labels.
    _LHS_SPACE_ROLE_MAP = {'P': 'subsymbolic', 'C': 'CS', 'S': 'SS'}

    # -- RoutingState construction (Task: rule-conditioned predictor) --

    @staticmethod
    def _flatten_selected_rules(rules_by_space_role):
        """Flat row-0 rule-id list across space_roles (sorted-space_role order).

        Row 0 is the canonical sequence convention already used by
        ``SyntacticLayer._next_rule_name`` (per-row dispatch is a
        follow-on). Tolerates both the multi-row ``list[list[int]]`` and
        the legacy flat ``list[int]`` per-space_role shapes via
        ``SyntacticLayer._row_zero_rules``.
        """
        if not rules_by_space_role:
            return []
        flat = []
        for space_role in sorted(rules_by_space_role.keys()):
            per_space_role = rules_by_space_role.get(space_role)
            row0 = SyntacticLayer._row_zero_rules(per_space_role)
            for rid in row0:
                try:
                    flat.append(int(rid))
                except (TypeError, ValueError):
                    continue
        return flat

    def _synthesize_rule_probs(self, rules_by_space_role, batch_size, device=None):
        """Build the dense ``[B, n_rules]`` rule distribution.

        ``device`` (A5 fullgraph fix): the compose operand's device,
        threaded down to the ``torch.zeros`` allocations so neither builder
        calls ``TheDevice.get()`` inside the traced forward (DeviceHandle is
        not Dynamo-proxyable). ``None`` falls back to ``TheDevice.get()``.

        Dispatches between two builders:

        * SOFT path (``_synthesize_rule_probs_soft``): when the signal
          router (``self.languageLayer``) ran ``compose`` and cached its
          per-space_role SOFT marginals in ``_last_space_role_routings``, aggregate
          those differentiable marginals into a global ``[B, n_rules]``
          tensor. This keeps a graph back to the router's anchor
          scorers, so the intra-sentence predictor's ``routing_proj``
          bias backprops predictor-loss -> ``rule_probs`` -> router
          marginals -> the chooser's network.
        * HARD path (``_synthesize_rule_probs_hard``): the default-only /
          ``useGrammar='none'`` fast path never calls
          ``LanguageLayer.compose`` (so ``_last_space_role_routings`` is
          empty); there is no router to train. Fall back to the
          (detached) hard scatter -- unit mass onto the SELECTED rule-ids,
          L1-normalized per row.

        Branch on whether ``self.languageLayer._last_space_role_routings`` is
        populated.
        """
        ll = getattr(self, 'languageLayer', None)
        space_role_routings = getattr(ll, '_last_space_role_routings', None) if ll is not None else None
        if space_role_routings:
            soft = self._synthesize_rule_probs_soft(
                space_role_routings, batch_size, device=device)
            if soft is not None:
                return soft
            # Soft aggregation declined (no usable marginals / shapes did
            # not line up): fall through to the hard scatter so the
            # predictor still gets a (detached) conditioning signal.
        return self._synthesize_rule_probs_hard(
            rules_by_space_role, batch_size, device=device)

    def _synthesize_rule_probs_soft(self, space_role_routings, batch_size, device=None):
        layer = self.languageLayer
        traces = space_role_routings.get('operations', {}).get('rounds', [])
        if not traces:
            return None
        first = traces[0]['probabilities']
        result = first.new_zeros(first.shape[0], len(TheGrammar.rule_table))
        for trace in traces:
            for name, ids in (('binary_probabilities', layer.binary_rule_ids),
                              ('unary_probabilities', layer.unary_rule_ids)):
                counts = trace[name].sum(1) * trace['valid'][:, None]
                if ids:
                    index = torch.tensor(ids, device=result.device, dtype=torch.long)
                    result = result.index_add(1, index, counts)
        return result / result.sum(-1, keepdim=True).clamp_min(torch.finfo(result.dtype).tiny)


    def _map_op_columns(self, counts, rid_table, n_rules):
        """Map per-op count columns ``counts`` ``[B, R]`` to their global
        rule_id indices for a differentiable ``index_add``.

        ``rid_table`` is the per-space_role ``op_id -> rule_id`` list
        (``_unary_rule_ids`` / ``_binary_rule_ids``). Returns
        ``(idx [K] long, cols [B, K] float)`` selecting only the op
        columns whose rule_id is in ``[0, n_rules)``; ``(None, None)``
        when no column maps. ``cols`` is a (differentiable) column
        gather of ``counts`` -- it keeps the graph to the marginals.
        """
        if not torch.is_tensor(counts) or counts.dim() != 2:
            return None, None
        R = int(counts.shape[1])
        keep_cols = []
        keep_rids = []
        for op_id in range(min(R, len(rid_table))):
            try:
                rid = int(rid_table[op_id])
            except (TypeError, ValueError):
                continue
            if 0 <= rid < n_rules:
                keep_cols.append(op_id)
                keep_rids.append(rid)
        if not keep_cols:
            return None, None
        col_idx = torch.tensor(keep_cols, dtype=torch.long,
                               device=counts.device)
        cols = counts.index_select(1, col_idx)                  # [B, K]
        idx = torch.tensor(keep_rids, dtype=torch.long)
        return idx, cols

    def _synthesize_rule_probs_hard(self, rules_by_space_role, batch_size,
                                    device=None):
        """Build the dense ``[B, n_rules]`` rule distribution (HARD scatter).

        DETACHED fallback for the default-only / ``useGrammar='none'``
        fast path (no router to train): scatter unit mass onto the
        SELECTED rule-ids and L1-normalize per row, so each
        ``rule_probs[b]`` is a distribution over the rules that FIRED on
        row ``b``. This conditions the intra-sentence predictor on WHICH
        rules fired. The gradient-bearing soft-marginal aggregation lives
        in ``_synthesize_rule_probs_soft`` (used whenever the router ran).

        Per-row handling
        ----------------
        * Full-router path: ``rules_by_space_role[space_role]`` is ``B`` rows (one
          per batch element, see ``LanguageLayer.compose``); each row's
          own selected ids are scattered onto that row.
        * Default-only / single-canonical-row path: a single row 0 is the
          canonical sequence; it is BROADCAST across all ``B`` rows (the
          predictor then sees one shared distribution -- matching the
          "row 0 is canonical" convention).

        Zero-fire rows (no selected ids) are left as an all-zero row (the
        additive bias then contributes only ``routing_proj``'s bias term;
        documented). Returns ``None`` when ``n_rules <= 0`` or no usable
        batch size can be resolved.

        FAIL LOUD: a non-finite value in the assembled tensor raises
        (never silently sanitized) per the project's numerical policy.
        """
        n_rules = int(len(TheGrammar.rule_table))
        if n_rules <= 0:
            return None

        # Resolve B: prefer the caller's hint (the compose operand's
        # leading dim). Fall back to the rule-row count when the operand
        # batch dim was unavailable but the rows are per-row.
        per_space_role_rows = None
        max_rows = 0
        if rules_by_space_role:
            for space_role in rules_by_space_role:
                rows = rules_by_space_role[space_role]
                if isinstance(rows, list) and rows and isinstance(rows[0], list):
                    max_rows = max(max_rows, len(rows))
                    per_space_role_rows = per_space_role_rows or {}
        B = batch_size if batch_size is not None else (max_rows or None)
        if B is None or int(B) <= 0:
            return None
        B = int(B)

        # A5: device threaded from the compose operand (avoids the
        # non-proxyable ``TheDevice.get()`` inside the traced forward).
        if device is None:
            device = TheDevice.get()
        probs = torch.zeros(B, n_rules, device=device)

        # Per-row scatter. For each batch row, accumulate the row's own
        # rule-ids if the per-space_role container is per-row (len == B or the
        # row index exists), else fall back to row 0 (broadcast canonical).
        canonical_flat = self._flatten_selected_rules(rules_by_space_role)
        for b in range(B):
            row_addresses = []
            for space_role in sorted(rules_by_space_role.keys()) if rules_by_space_role else []:
                per_space_role = rules_by_space_role.get(space_role)
                if (isinstance(per_space_role, list) and per_space_role
                        and isinstance(per_space_role[0], list)):
                    # Per-row container: use this row when present, else
                    # the canonical row 0 (broadcast).
                    row = per_space_role[b] if b < len(per_space_role) else per_space_role[0]
                    for rid in row:
                        try:
                            row_addresses.append(int(rid))
                        except (TypeError, ValueError):
                            continue
                else:
                    # Legacy flat list: shared across rows.
                    for rid in (per_space_role or []):
                        try:
                            row_addresses.append(int(rid))
                        except (TypeError, ValueError):
                            continue
            if not row_addresses:
                # Per-row container existed but this row fired nothing AND
                # there is no per-row fallback -> use the canonical flat.
                row_addresses = canonical_flat
            for rid in row_addresses:
                if 0 <= rid < n_rules:
                    probs[b, rid] += 1.0

        # L1-normalize each row that has any mass; zero rows stay zero
        # (documented: the additive bias is then just routing_proj's bias).
        # Branchless so the compiled forward carries no data-dependent guard:
        # a zero row has ``probs == 0`` and ``row_sum == 0``, and
        # ``0 / clamp_min(tiny) == 0``; non-zero rows have integer mass
        # ``>= 1`` that ``clamp_min(tiny)`` leaves untouched. Equivalent to
        # the old ``if nz.any(): probs[nz] /= row_sums[nz]``.
        row_sums = probs.sum(dim=1, keepdim=True)
        probs = probs / row_sums.clamp_min(torch.finfo(probs.dtype).tiny)

        # FAIL LOUD on a non-finite rule-prob tensor -- but gate behind
        # MODEL_DEBUG: ``isfinite().all()`` is a data-dependent host sync
        # (graph break) under torch.compile, and ``util.MODEL_DEBUG`` is a
        # constant the tracer folds away when off, so the check leaves the
        # compiled forward entirely. Divergence still surfaces under
        # MODEL_DEBUG runs and via the eager finite-loss guard.
        if util.MODEL_DEBUG and not torch.isfinite(probs).all():
            raise ValueError(
                "SymbolSubSpace._synthesize_rule_probs produced a non-finite "
                "rule_probs tensor (fail-loud per numerical policy).")
        return probs

    def _build_routing_state(self, rules_by_space_role, batch_size, device=None):
        """Assemble the ``RoutingState`` companion for ``current_rules``.

        ``rules_by_space_role`` is the (unchanged) ``current_rules`` dict;
        ``batch_size`` is the predictor's B (the compose operand's
        leading dim) or ``None``. Builds ``selected_rules`` (flat row-0
        ids) and the dense ``rule_probs`` ``[B, n_rules]`` (or ``None``).

        ``device`` (A5 fullgraph fix): the compose operand's device,
        threaded so the dense ``rule_probs`` is allocated WITHOUT calling
        ``TheDevice.get()`` inside the traced forward (that returns a
        ``DeviceHandle`` Dynamo cannot proxy -> a fullgraph graph break).
        ``None`` (the eager ``__init__`` seed call) falls back to
        ``TheDevice.get()``.
        """
        rules_by_space_role = rules_by_space_role or {}
        selected = self._flatten_selected_rules(rules_by_space_role)
        rule_probs = self._synthesize_rule_probs(
            rules_by_space_role, batch_size, device=device)
        return RoutingState(
            rules_by_space_role=rules_by_space_role,
            selected_rules=selected,
            rule_probs=rule_probs)

    def _default_compose_rules(self):
        """Per-space_role rule IDs for the default-only / useGrammar='none'
        fast path (forward direction).

        Returns ``dict[space_role, list[list[int]]]`` listing each space_role's
        forward natural-fold rule_ids from ``TheGrammar.rules``
        (``method_name`` in :data:`_NATURAL_FOLD_METHODS`,
        ``canonical`` not containing ``.reverse``). Cached after
        first call -- the grammar is fixed at construction time.
        """
        cache = getattr(self, '_default_compose_rules_cache', None)
        if cache is not None:
            return cache
        per_space_role = {}
        for i, r in enumerate(TheGrammar.rules):
            mn = getattr(r, 'method_name', None)
            if mn not in self._NATURAL_FOLD_METHODS:
                continue
            canonical = getattr(r, 'canonical', '') or ''
            if '.reverse' in canonical:
                continue
            # The legacy flat-format parser tags every rule
            # ``space_role='SS'``; the canonical's LHS nonterminal is
            # authoritative for which Space space_role should dispatch.
            space_role = self._LHS_SPACE_ROLE_MAP.get(getattr(r, 'lhs', None))
            if space_role is None:
                continue
            per_space_role.setdefault(space_role, []).append([i])
        merged = {space_role: [[rid for row in rows for rid in row]]
                  for space_role, rows in per_space_role.items()}
        self._default_compose_rules_cache = merged
        return merged

    def _default_generate_rules(self):
        """Per-space_role rule IDs for the default-only / useGrammar='none'
        fast path (reverse direction).

        Returns ``dict[space_role, list[list[int]]]`` listing each space_role's
        reverse natural-fold rule_ids (``method_name`` in
        :data:`_NATURAL_FOLD_METHODS`, ``canonical`` containing
        ``.reverse``). The dispatched ``method_name`` is shared with
        the matching forward rule so ``SyntacticLayer._by_name``
        resolves to the same parametrized layer either way.

        Falls back to the per-space_role forward rule_ids when no explicit
        ``.reverse`` rules are listed for that space_role. A grammar
        without a ``<generate>`` list (``S = sigma(S)`` in ``<compose>``
        only) still gets the per-space_role reverse
        dispatch because dispatch reads ``method_name`` rather than
        the canonical string.
        """
        cache = getattr(self, '_default_generate_rules_cache', None)
        if cache is not None:
            return cache
        forward_per_space_role = {}
        reverse_per_space_role = {}
        for i, r in enumerate(TheGrammar.rules):
            mn = getattr(r, 'method_name', None)
            if mn not in self._NATURAL_FOLD_METHODS:
                continue
            space_role = self._LHS_SPACE_ROLE_MAP.get(getattr(r, 'lhs', None))
            if space_role is None:
                continue
            canonical = getattr(r, 'canonical', '') or ''
            if '.reverse' in canonical:
                reverse_per_space_role.setdefault(space_role, []).append([i])
            else:
                forward_per_space_role.setdefault(space_role, []).append([i])
        per_space_role = {}
        all_space_roles = set(forward_per_space_role) | set(reverse_per_space_role)
        for space_role in all_space_roles:
            per_space_role[space_role] = (
                reverse_per_space_role.get(space_role)
                or forward_per_space_role.get(space_role))
        merged = {space_role: [[rid for row in rows for rid in row]]
                  for space_role, rows in per_space_role.items()}
        self._default_generate_rules_cache = merged
        return merged

    def clear_grammar_cache(self):
        """Erase forward-derived grammar/routing traces before idea reverse.

        ``reconstructFromIdea`` uses this to avoid replaying the parse tree
        that comprehension left behind. The next ``generate`` call must infer a
        fresh reverse rule path from its target idea snapshot.
        """
        self.current_rules = {}
        self.generate_rules = {}
        self.recur_pass = 0
        for i in range(len(self.cursor)):
            self.cursor[i] = 0
        self.routing_state = self._build_routing_state(
            {}, batch_size=None)
        ll = getattr(self, 'languageLayer', None)
        if ll is not None:
            ll._last_space_role_routings = {}
            ll._last_output = None
            ll._last_root_state = None

    def gate_l1_loss(self, lam=0.0):
        """L1 penalty on every per-rule ``raw_gate`` Parameter owned by
        this SymbolSpace's per-space SyntacticLayers.

        Post-2026-05-12: ChangeLayer and LowerLayer no longer carry a
        learnable ``raw_gate`` -- VP's codebook activation now supplies
        the gate via elementwise multiplication. So this loss is a
        no-op for the rewritten lift/lower layers. The method is kept
        for back-compat with any GrammarLayer subclass that still
        owns a ``raw_gate`` parameter (none in tree today). Returns
        ``None`` when no such parameter is found.
        """
        lam = float(lam or 0.0)
        if lam <= 0.0:
            return None
        total = None
        for (_space_role, _name), layer in self._host_layer_registry.items():
            raw = getattr(layer, 'raw_gate', None)
            if raw is not None and torch.is_tensor(raw):
                term = torch.tanh(raw).abs().sum()
                total = term if total is None else total + term
            # Modifier eigenvalue edit: an L1 pull on the per-modifier edit
            # projection encourages a sparse expression over the eigs (the
            # primary sparsity is the in-forward soft-threshold; this is the
            # additional training pressure). Only present when <modifierEigEdit>
            # built it, so this is naturally gated.
            modifier_edit = getattr(layer, '_modifier_edit', None)
            if modifier_edit is not None and hasattr(modifier_edit, 'weight'):
                term = torch.tanh(modifier_edit.weight).abs().sum()
                total = term if total is None else total + term
        if total is None:
            return None
        return lam * total

    def register_host_layer(self, space_role, rule_name, layer):
        """Register ``layer`` as the parametrized GrammarLayer for
        ``(space_role, rule_name)``. The chart's per-cell rule dispatch reads
        the registry to fire the host space's owned fold.

        Per-space SyntacticLayers call this at construction.
        """
        if not rule_name:
            return
        self._host_layer_registry[(space_role, rule_name)] = layer

    def host_layer(self, space_role, rule_name):
        """Return the registered GrammarLayer for ``(space_role, rule_name)``,
        or ``None``. The chart treats ``None`` as "rule has no host
        parametrized layer", routing to the generic fallback (Ops /
        typed-GrammarLayer facade) instead.
        """
        return self._host_layer_registry.get((space_role, rule_name))

    # -- Chart-authority surface (Stage 3) --
    #
    # The chart's ``register_grammar_layer`` / ``should_run_rule`` pair
    # serviced ``GrammarLayer.gated_run`` via ``_chart_authority``. The
    # chart is retired; SymbolSubSpace inherits the responsibility.

    def register_grammar_layer(self, layer):
        """Add a GrammarLayer instance to the chart-authority roster.
        Idempotent on repeated registration."""
        if layer not in self._registered_grammar_layers:
            self._registered_grammar_layers.append(layer)

    def should_run_rule(self, rule_name):
        """Return the firing probability for ``rule_name`` per the
        grammar's ``rule_probability`` lookup.

        Synthesizes a body string matching ``Grammar.rule_probability``
        prefix-checks (``"<name>("``) so dormant defaults (e.g.
        ``not(...) -> 0.0``) still apply. Used by
        ``GrammarLayer.gated_run`` to gate parameterized folds. Returns
        1.0 when no grammar is wired.
        """
        grammar = getattr(self.languageLayer, 'grammar', None)
        if grammar is None or not rule_name:
            return 1.0
        body = f"{rule_name}(S)"
        try:
            return float(grammar.rule_probability(body))
        except Exception:
            return 1.0

    def _wire_signal_router_grammar_ops(self):
        """Attach grammar-rule layers to the signal router, grouped by
        (space_role, arity), driven by the loaded rule list.

        Post-2026-05-29 grammar-file-refactor (\xa75): the rule list is
        the canonical source of (name, space_role, arity) — the .grammar XML
        the model config points to is decoded into ``TheGrammar.rules``
        by ``Grammar.load_from_grammar_file``; this method consumes the
        decoded list, resolves a layer for each entry, and calls
        ``attach_unary_ops`` / ``attach_layer_ops`` per (space_role, arity).
        Per-rule space_role and op-name metadata is now propagated to the
        attached layers so the binary reduction layer can do
        space_role-respecting position gating (plan \xa76).

        Binary GrammarLayers (IntersectionLayer, UnionLayer, ...) expose
        their pair-wise math via ``.compose(left, right)``; unary ones
        (NotLayer, NonLayer, ...) via ``.forward(x)``. The signal
        router's ``OperationSelectionLayer`` calls ``op(left,
        right)``, so binary ops get wrapped with
        ``_BinaryGrammarOpAdapter``.
        """
        router = self.languageLayer

        # Group: (space_role, arity) -> list of (rule_id, layer, rule_name)
        #
        # Only compose rules (rules_upward) participate in the
        # forward-direction wiring: each one becomes an op the router
        # can dispatch in ``compose()``. Generate rules (rules_downward
        # — bodies like ``S, S = lower(S)``) describe the *reverse*
        # operation of the same op, not a separate op. Their arity counts
        # the LHS multi-output -- e.g. ``S, S = lower(S)`` has body arity
        # 1 but the underlying layer is binary, so attaching it again as
        # a unary op would call ``LowerLayer.forward(x)`` with one
        # argument and trip the layer's binary kernel.
        by_space_role_arity = {}
        field_expressions = []
        n_upward = len(TheGrammar.rules_upward)
        for rule_id in range(n_upward):
            rule = TheGrammar.rules_upward[rule_id]
            space_role = rule.space_role
            arity = int(rule.arity)
            if arity not in (1, 2):
                continue
            rule_name = rule.method_name
            # Declared field expressions also have nodes of their own arity in STM.
            stm_field = getattr(rule, 'stm_field', False)
            if (not rule_name or (rule.mandatory and rule_name != 'interpret')
                    or (getattr(GRAMMAR_LAYER_CLASSES.get(rule_name), 'field_only', False)
                        and not stm_field)):
                continue
            layer = self._resolve_rule_layer(
                space_role, _dispatch_method_name_for_rule(rule))
            if layer is None:
                continue
            for candidate in getattr(layer, 'candidates', (layer,)):
                if stm_field:
                    field_expressions.append(((space_role, arity), (rule_id, candidate, rule_name)))
                else:
                    by_space_role_arity.setdefault((space_role, arity), []).append(
                        (rule_id, candidate, rule_name))

        # plan \xa76: collapse CS and SS into a single reduction space_role in CS.
        # Instead of attaching one layer per (space_role, arity), aggregate every
        # entry of a given arity ACROSS space_roles into a single attach call under
        # the conceptual reduction space_role 'CS'. ``op_space_roles`` / ``op_names`` still
        # carry the .grammar-declared metadata, so the merged binary layer
        # (OperationSelectionLayer) keeps each op's original space_role
        # tag for lift/lower (CS<->SS) role identification; ops, rule_ids,
        # op_names and op_space_roles are concatenated in lockstep so op order
        # stays aligned with rule_id order. Group by arity only, with a
        # stable (space_role, original-order) ordering for determinism.
        REDUCE_SPACE_ROLE = 'CS'
        by_arity = {}
        # Local binary indices occur in stored programs. Append the newly
        # admitted field rules after the existing catalogue.
        groups = sorted(by_space_role_arity.items())
        groups.extend((key, (entry,)) for key, entry in field_expressions)
        for (space_role, arity), entries in groups:
            for rule_id, layer, name in entries:
                if arity == 2:
                    op = _BinaryGrammarOpAdapter(layer)
                else:
                    op = _UnaryGrammarOpAdapter(layer)
                by_arity.setdefault(arity, {
                    "ops": [], "rule_ids": [], "op_names": [],
                    "op_space_roles": [],
                })
                bucket = by_arity[arity]
                bucket["ops"].append(op)
                bucket["rule_ids"].append(rule_id)
                bucket["op_names"].append(name)
                # preserve the op's *original* space_role letter as the role label
                bucket["op_space_roles"].append(space_role)
        for arity, bucket in sorted(by_arity.items()):
            if arity == 1:
                router.attach_unary_ops(
                    ops=bucket["ops"], rule_ids=bucket["rule_ids"],
                    op_names=bucket["op_names"], op_space_roles=bucket["op_space_roles"],
                    space_role=REDUCE_SPACE_ROLE)
            else:
                router.attach_layer_ops(
                    ops=bucket["ops"], rule_ids=bucket["rule_ids"],
                    op_names=bucket["op_names"], op_space_roles=bucket["op_space_roles"],
                    space_role=REDUCE_SPACE_ROLE)

        if router.operation_layer is None:
            router.attach_unary_ops(ops=(), rule_ids=(), space_role='CS')

        # plan \xa76: plumb the conceptual-reduction round floor onto the
        # router. bindingDepth lives on the model (Models.py), not on
        # SymbolSubSpace, and is not cleanly reachable here within ~2 attribute
        # hops -- so leave the LanguageLayer default of 1. ``max(1, N-1) ==
        # N-1`` reproduces the pre-collapse round count, making the floor a
        # harmless no-op until/unless a host wires bindingDepth through.
        _co = getattr(self, 'bindingDepth', None)
        if _co is not None:
            router.subsymbolic_order = int(_co)

    def _resolve_rule_layer(self, space_role, rule_name):
        """Return a Layer instance for ``(space_role, rule_name)`` from the host
        registry, falling back to a fresh GRAMMAR_LAYER_CLASSES instance.

        Lookup order:
          1. Exact ``(space_role, rule_name)`` match in ``_host_layer_registry``
             -- the canonical wiring set up when the host space (e.g.
             ConceptualSpace) constructs its parametrized fold.
          2. Same ``rule_name`` registered under any other space_role --
             IntersectionLayer's PiLayer is owned by ConceptualSpace; the
             grammar may name it at the symbolic space_role.
          3. Fresh ``GRAMMAR_LAYER_CLASSES[rule_name]()`` instance --
             parameter-free ops (NotLayer, NonLayer, ...) that don't need
             a learned host module.
        Returns None if no resolution succeeds.
        """
        layer = self._host_layer_registry.get((space_role, rule_name))
        if layer is not None:
            return layer
        for (_other_space_role, other_rule), other_layer in (
                self._host_layer_registry.items()):
            if other_rule == rule_name:
                return other_layer
        cls = GRAMMAR_LAYER_CLASSES.get(rule_name)
        if cls is None:
            return None
        if issubclass(cls, MarkerUnaryLayer):
            base = self._resolve_rule_layer(space_role, cls.marker_base)
            layer = cls(base)
            self.register_host_layer(space_role, rule_name, layer)
            return layer
        if cls in (SurfaceLayer, LowerLayer, PrepositionLayer):
            # The host owns this numerical map once; the separate compose and
            # generate catalogues retain references to that identical instance.
            width = int(self.muxedSize)
            layer = cls(nInput=width, nOutput=width)
            self.register_host_layer(space_role, rule_name, layer)
            return layer
        try:
            return cls()
        except TypeError:
            return None

    # -- truth-modulated loss -----------------------------------------
    def truth_modulated_loss(self, total_loss, symbolic_space,
                             symbol_acts=None, universality_score=None,
                             luminosity_weight=0.1, universality_weight=0.1,
                             truth_loss_weight=0.0,
                             allow_excluded_middle=1,
                             allow_contradiction=1,
                             balance_weight=0.1,
                             model=None, gradient_objectives=None):
        """Apply the SymbolSpace-owned TruthLayer modulation to a loss.

        The transform has two parts:

        1. **Multiplicative modulation** -- penalize irrational and
           unkind propositions by scaling ``total_loss`` by
           ``(1 + lum_w * (1 - lum_norm) + u_w * (1 - u_norm))``,
           where ``lum_norm = luminosity(symbolic_space.sigma).clamp(0, 1)``
           and ``u_norm = universality_score.detach().clamp(-1, 1)`` (or 0
           when the caller has no universality score cached yet).

        2. **Additive falsity penalty** -- when
           ``truth_loss_weight > 0`` and the caller provides
           committed symbol activations, add
           ``truth_loss_weight * falsity_penalty(symbol_acts, basis)``
           using ``symbolic_space.subspace.basis``.  ``symbol_acts``
           should be the last entry of the model's ``symbol_states``
           cache -- the post-pi activations from the final Sigma-Pi
           iteration.  Both operands of the
           disjunction then live in symbol space by construction
           (stored truths were also recorded from symbol-space
           activations in ``WholeSpace.forwardEnd``).

        Returns ``total_loss`` unchanged when the TruthLayer is
        absent or empty (bootstrap case with no truths recorded
        yet).  The caller is responsible for only invoking this in
        train mode -- the method itself has no ``train`` flag.

        All inputs that reach outside SymbolSpace (``symbolic_space``,
        ``symbol_acts``, ``universality_score``, the three weights)
        are passed explicitly so SymbolSpace never needs a back-
        reference to the model.

        When supplied, ``gradient_objectives`` contains weighted primary
        losses used for per-operator diagnostics. Apply the same detached
        contextual multiplier to each branch. A context-dependent scale must
        not reopen the concluded-state boundary. Additive truth/balance
        penalties remain independent auxiliary objectives.
        """
        if self.truth_layer is None or self.truth_layer.is_empty():
            return total_loss

        # Luminosity is now a Mereology measure on the model itself.
        # When the caller supplies a `model` reference we delegate to
        # `model.Luminosity(truth_layer=...)`; otherwise (legacy path
        # without a model handle) we fall back to a neutral 0.0 score
        # so the multiplicative modulation degenerates to the
        # universality-only term -- preserving training stability for
        # callers that haven't been migrated yet.
        if model is not None and hasattr(model, 'Luminosity'):
            lum_val = float(model.Luminosity(truth_layer=self.truth_layer))
        else:
            lum_val = 0.0
        lum = torch.tensor(lum_val, device=total_loss.device,
                           dtype=total_loss.dtype)
        lum_norm = lum.clamp(0, 1)
        if universality_score is not None:
            u_norm = universality_score.detach().clamp(-1, 1)
        else:
            u_norm = torch.tensor(0.0, device=total_loss.device)

        multiplier = (1 + luminosity_weight * (1 - lum_norm)
                      + universality_weight * (1 - u_norm))
        total_loss = total_loss * multiplier
        registry = getattr(model, 'errors', None) if model is not None else None
        if registry is not None:
            registry.scale(multiplier)
        if gradient_objectives is not None:
            for name, objective in gradient_objectives.items():
                gradient_objectives[name] = objective * multiplier

        if truth_loss_weight > 0 and symbol_acts is not None:
            basis = getattr(
                getattr(symbolic_space, 'subspace', None), 'basis', None)
            if basis is not None:
                truth_penalty = self.truth_layer.falsity_penalty(
                    symbol_acts, basis)
                total_loss = total_loss + truth_loss_weight * truth_penalty
                if registry is not None:
                    registry.add('truth.falsity', truth_penalty, weight=truth_loss_weight,
                                 category='truth', kind='penalty')

        # Quaternary-corner balance penalty: discourages forbidden
        # corners (N, B). The bivector substrate was retired (Phase 3):
        # ``symbol_acts`` is now a single signed scalar, so the old
        # ``symbol_acts[..., :2]`` pole slice is gone. The corner policy
        # instead reads the TruthLayer-internal accumulator -- the only
        # legitimate remaining bivector surface. ``tetralemma_balance_
        # penalty`` is a kept op that returns 0 for a non-paired
        # accumulator, so the term is inert until a paired/bivector
        # accumulator is configured; the Phase 5 client assessment
        # builds on this same accumulator read.
        wants_balance = (int(allow_excluded_middle) == -1
                         or int(allow_contradiction) == 0)
        if (balance_weight > 0 and wants_balance
                and not self.truth_layer.is_empty()):
            n = self.truth_layer.count.item()
            accumulator = self.truth_layer.truths[:n]
            balance = self.truth_layer.tetralemma_balance_penalty(
                accumulator,
                allow_excluded_middle=int(allow_excluded_middle),
                allow_contradiction=int(allow_contradiction))
            total_loss = total_loss + balance_weight * balance
            if registry is not None:
                registry.add('truth.balance', balance, weight=balance_weight,
                             category='truth', kind='penalty')

        return total_loss

    # -- wiring -------------------------------------------------------
    # -- private factory helper: build + wire the SyntacticLayer -----
    def _resolve_hidden_dim(self, n_slots):
        try:
            configured = int(TheXMLConfig.get("SymbolSpace.syntacticHiddenDim"))
            if configured > 0:
                return configured
        except (KeyError, TypeError, ValueError):
            pass
        return min(256, max(64, n_slots * 4))

    def _attach_per_space_syntactic_layer(self, space, *, space_role,
                                          owner_space=None):
        """Build the per-space SyntacticLayer for ``space`` (Step 4
        of doc/specs/2026-05-01-syntactic-layer-refactor.md).

        Gathers the space's already-constructed parametrized layers
        (PiLayer / SigmaLayer / NotLayer / ContiguousLayer) and passes
        them into ``build_space_syntactic_layer`` as ``builtin_layers``
        so their existing weights stay live. Other rules the configured
        grammar references for this space_role get lazy-constructed
        GrammarLayer wrappers.
        """
        builtin_layers = {}
        # Inner instance probes: use try/except rather than getattr-with-
        # defaults per the project's no-defensive-getattr stance.
        if space_role == 'subsymbolic':
            # Phase C (2026-05-13 rebalance): PartSpace owns
            # ``pi_input`` (input_dim → percept_dim) and ``pi_concept``
            # (concept_dim → percept_dim); both fire unconditionally
            # in the bare forward path. The chart can dispatch them by
            # rule name as well — ``pi_input`` is the IS-side fold so
            # we register it under both the new ``pi`` rule name (per
            # the doc/Spaces.md migration table: ``P = pi(IS)``) and
            # the legacy ``sigma`` alias (so old grammars
            # ``P = sigma(P)`` continue to find a layer). ``pi_concept``
            # is the C-feedback fold and gets the ``lower`` rule name.
            pi_input = getattr(space, 'pi_input', None)
            if pi_input is not None:
                builtin_layers['pi'] = pi_input
                builtin_layers['sigma'] = pi_input  # legacy alias
            pi_concept = getattr(space, 'pi_concept', None)
            if pi_concept is not None:
                builtin_layers['lower'] = pi_concept
        elif space_role == 'CS':
            # Phase B (2026-05-13 rebalance): ConceptualSpace owns
            # ``sigma_percept`` (percept_dim → concept_dim) — the
            # canonical forward CS-space_role fold. Register it under the new
            # ``sigma`` rule name (per the doc/Spaces.md migration
            # table: ``C = sigma(PS)``) and the legacy ``pi`` alias so
            # old grammars ``C = pi(C)`` continue to dispatch correctly.
            sigma_percept = getattr(space, 'sigma_percept', None)
            if sigma_percept is not None:
                builtin_layers['sigma'] = sigma_percept
                builtin_layers['pi'] = sigma_percept  # legacy alias
            # Stage 4 (2026-05-27 doc/plans/2026-05-26-two-loop-pi-
            # sigma-substrate.md): ChangeLayer / LowerLayer are binary
            # GrammarLayer ops at the CS space_role (STM-pair composition).
            # When the active grammar declares them inside <concepts>
            # (rule.space_role == 'CS'), build them here so they bind at the
            # ConceptualSpace SyntacticLayer and flow through to the
            # signal router as CS-space_role reduce ops via
            # ``_wire_signal_router_grammar_ops``.
            #
            # These operators act on ConceptualSpace WHAT.  WholeSpace may be
            # a much narrower property basis, so its codebook width is not an
            # admissible sizing source.  Event-aware operators retain the
            # ConceptualSpace where/when band around this content fold.
            grammar_C_methods = {
                r.method_name for r in TheGrammar.rules
                if r.space_role == 'CS' and r.method_name is not None}
            wholeSpace = getattr(self, 'wholeSpace', None)
            perceptualSpace = getattr(self, 'perceptualSpace', None)
            conceptualSpace = getattr(self, 'conceptualSpace', None)
            # Concepts are full-width codes (a codebook lookup generalised
            # over what/where/when): the grammar ops take the whole muxed
            # event and never split it (Alec, 2026-09-13).
            _cs_sub = getattr(conceptualSpace, 'subspace', None)
            concept_width = int(getattr(_cs_sub, 'muxedSize', 0)
                                or getattr(_cs_sub, 'nWhat', 0) or 0)
            if 'change' in grammar_C_methods:
                from Layers import ChangeLayer
                builtin_layers['change'] = ChangeLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=wholeSpace,
                    conceptualSpace=conceptualSpace)
            if 'verb' in grammar_C_methods:
                builtin_layers['verb'] = VerbLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=wholeSpace,
                    conceptualSpace=conceptualSpace)
            if 'modifier' in grammar_C_methods:
                builtin_layers['modifier'] = ModifierLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=wholeSpace,
                    conceptualSpace=conceptualSpace)
            if 'lower' in grammar_C_methods:
                from Layers import LowerLayer
                builtin_layers['lower'] = LowerLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=wholeSpace,
                    conceptualSpace=conceptualSpace)
        elif space_role == 'SS':
            # Pi/Sigma swap (analysis/synthesis plan Phase 3, rev.
            # 2026-06-09): the WS-owned fold is ``self.pi`` (top-down
            # analysis). Register it under the new ``pi`` rule name AND the
            # legacy ``sigma`` alias -- the same alias idiom the subsymbolic/CS space_roles
            # use above -- so existing grammars (``S = sigma(S)``,
            # model.xml's default) keep dispatching the WS fold. The
            # grammar-DSL token migration is Phase-4 (knob split) work.
            fold = getattr(space, 'pi', None)
            if fold is not None:
                builtin_layers['pi'] = fold
                builtin_layers['sigma'] = fold  # legacy alias
            if getattr(self, 'conceptualSpace', None) is not None:
                builtin_layers['symbolize'] = self.conceptualSpace.symbolize
                builtin_layers['interpret'] = self.conceptualSpace.interpret
                builtin_layers['sign'] = self.conceptualSpace.sign
            negation = getattr(space, 'propositional_negation', None)
            if negation is not None:
                builtin_layers['not'] = negation
            # FusionLayer / ContiguousLayer were retired 2026-05-04:
            # the operator was a duplicate of DisjunctionLayer at
            # SS-space_role. Existing XML grammars referencing
            # ``Fusion(S, S)`` / ``Contiguous(S)`` should migrate to
            # ``disjunction(S, S)``.
            # Lift / Lower wiring: per Stage 4 of doc/plans/
            # 2026-05-26-two-loop-pi-sigma-substrate.md, ChangeLayer
            # and LowerLayer are first-class binary GrammarLayer ops
            # at the CS space_role with their own internal SigmaLayer /
            # PiLayer (no substrate borrow).  This SS-space_role branch is
            # kept for back-compat with XML grammars that still
            # declare ``<S>lift(S, S)</S>`` / ``<S>lower(S, S)</S>``
            # -- in that case rule.space_role == 'SS' and the wiring picks
            # the layer up under the SS-space_role host registry.  The
            # canonical home (post-Stage 4) is the CS-space_role branch
            # above.
            # Host registration and ModuleList order follow the grammar's
            # declaration order, including the first use of repeated names.
            grammar_S_methods = tuple(dict.fromkeys(
                r.method_name for r in TheGrammar.rules
                if r.space_role == 'SS' and r.method_name is not None))
            conceptualSpace = getattr(self, 'conceptualSpace', None)
            # Concepts are full-width codes (a codebook lookup generalised
            # over what/where/when): the grammar ops take the whole muxed
            # event and never split it (Alec, 2026-09-13).
            _cs_sub = getattr(conceptualSpace, 'subspace', None)
            concept_width = int(getattr(_cs_sub, 'muxedSize', 0)
                                or getattr(_cs_sub, 'nWhat', 0) or 0)
            # Lift / Lower stay explicit: they are parametrized ops that
            # need host wiring (``wholeSpace=space``), so the generic
            # ``cls()`` below would mis-build them. They are wired first
            # and the loop's ``if name in builtin_layers`` guard skips
            # them.
            if 'change' in grammar_S_methods:
                from Layers import ChangeLayer
                builtin_layers['change'] = ChangeLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=space,
                    conceptualSpace=conceptualSpace)
            if 'verb' in grammar_S_methods:
                builtin_layers['verb'] = VerbLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=space,
                    conceptualSpace=conceptualSpace)
            if 'modifier' in grammar_S_methods:
                builtin_layers['modifier'] = ModifierLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=space,
                    conceptualSpace=conceptualSpace)
            if 'lower' in grammar_S_methods:
                from Layers import LowerLayer
                builtin_layers['lower'] = LowerLayer(
                    nInput=concept_width, nOutput=concept_width,
                    wholeSpace=space,
                    conceptualSpace=conceptualSpace)
            # All other SS-space_role ops: instantiate the parameter-free ops
            # generically from the module-local GRAMMAR_LAYER_CLASSES
            # registry rather than a hardcoded per-op special-case chain.
            # The registry maps every op name to its canonical class
            # (defined in THIS file), so this both (a) preserves the ops
            # the old chain wired (``isEqual`` / ``part`` / ``query``)
            # and (b) picks up any other parameter-free op a grammar
            # declares at the symbolic (SS) space_role (``queryPart`` / ``assertPart``
            # / ``not`` / ``swap`` / ``copy`` / ...) that the old chain
            # silently missed.
            #
            # Mereological grammar layers (``part`` / ``isEqual`` /
            # ``query`` / ...) are pure-geometric operations on the
            # WholeSpace codebook (clipped cosine projection on the
            # non-negative paired-index cone, per Architecture.md
            # §"Monotonicity of the bivector chain"); the standalone
            # ``MereologicalTree`` sidecar was retired -- the codebook IS
            # the meronymic structure.
            for name in grammar_S_methods:
                if name in builtin_layers:
                    # Already wired (lift / lower above; sigma / not from
                    # the substrate). Don't clobber the parametrized
                    # instance with a fresh parameter-free one.
                    continue
                cls = GRAMMAR_LAYER_CLASSES.get(name)
                if cls is None:
                    # 'merge' / unknown -- not a registry op.
                    continue
                try:
                    if issubclass(cls, MarkerUnaryLayer):
                        continue  # Built together with its shared base below.
                    builtin_layers[name] = (cls(nInput=concept_width, nOutput=concept_width)
                        if cls in (SurfaceLayer, GRAMMAR_LAYER_CLASSES["lower"], PrepositionLayer) else cls())
                except TypeError:
                    # Op needs constructor params (host-wired elsewhere,
                    # e.g. via _resolve_rule_layer / the CS-space_role branch).
                    # Skip rather than force; only the narrow
                    # constructor-arity TypeError is swallowed -- any
                    # other exception propagates (fail loud).
                    continue
        layer = build_space_syntactic_layer(
            space, self, space_role=space_role,
            builtin_layers=builtin_layers, owner_space=owner_space)
        # Register the new layer's parameters with the SymbolSpace param
        # list so the optimizer scan sees the lazily-constructed
        # GrammarLayer instances. The space already owns the built-in
        # parametrized fold layers (PiLayer / SigmaLayer / NotLayer /
        # ContiguousLayer) in its own params list, so register only
        # the *new* lazy-constructed wrappers (their parameters won't
        # already be in self.params).
        for p in layer.parameters():
            if all(p is not q for q in self.params):
                self.params.append(p)
        return layer

    # -- composition dispatch ----------------------------------------
    def forwardSymbols(self, data, subspace):
        """Demux the muxed symbol tensor into the subspace's modality
        slots (Rule #2 axis commitment side effect).

        Post-2026-05-12 refactor: the actual symbolic composition runs
        on the chart at CS-space_role over the per-word STM buffer
        (``_chart_compose_at_C`` inside ``_forward_body``), with the
        per-space ``SyntacticLayer.forward`` dispatch consuming the
        chart's rule choices.  This helper retains the demux side
        effect that downstream slot selectors depend on.

        Per the 2026-05-07 rollback, demux is skipped when there are
        no aux axes to split (nWhere == 0 and nWhen == 0). In that
        configuration the muxed event IS the .what content; routing
        it through ``set_what`` would clobber the codebook's transient
        slot and shadow the prototype Parameter from downstream
        ``getW()`` consumers (e.g. ``_nearest_symbol_target``).
        """
        if data.ndim == 3 and data.shape[-1] == getattr(subspace, 'muxedSize', -1):
            has_aux = (
                getattr(subspace, 'nWhere', 0) > 0
                or getattr(subspace, 'nWhen', 0) > 0)
            if has_aux:
                subspace.demux(data)
        return data

    def reverseSymbols(self, data, subspace):
        """No-op pass-through: chart-driven generation handles the
        symbol-side reverse via ``BasicModel._chart_generate_from_stm``
        + per-space ``SyntacticLayer.reverse`` dispatch.
        """
        return data

    def reconstruct(self, state, codebook_space, max_tokens=1):
        """Downward-generation MVP. The ``emit_head`` kernel lived on
        the legacy ``SyntacticLayer`` class (retired 2026-05-08); the
        Chart-based generation surface that replaces it doesn't yet
        expose a one-shot head emission. Until it does, this method
        returns the empty-emission stub callers (``Models._predicted_head``)
        already gate on.
        """
        return {'heads': [], 'residual': state, 'state': state}

    # -- buffer access + lifecycle ------------------------------------
    def clear_sentence(self):
        """Reset per-sentence state at sentence boundaries.

        Called by ``BasicModel`` on sentence boundary signals. The
        legacy SR-parser SymbolSubSpace stack was removed (2026-05-20);
        the per-sentence cursor / recur_pass on SymbolSubSpace are reset
        in ``soft_reset``, and the category / reconstruction stacks
        have their own ``clear`` paths — so this entry point is now a
        no-op retained for API compatibility with existing callers.
        """
        return

    def _detach_persistent_state(self):
        """Sever the autograd graph carried across batches by persistent
        per-row state tensors.

        In-place writes during forward (``set_last_svo``, ``subspace.event.setW(...)``,
        etc.) leave the persistent buffers wired to the previous batch's
        autograd graph. Once that batch's ``backward()`` runs, the saved
        tensors are freed; the next batch's forward re-reads the same
        buffers, so its ``backward()`` walks into freed nodes and raises
        "Trying to backward through the graph a second time."

        Detaching here breaks history without changing values: the
        carried numeric state is preserved, but no autograd edges cross
        the batch boundary.

        Must be called only from the eager post-backward dispatch path
        (``BasicModel.post_tick_compact``) -- never from inside a
        ``torch.compile``'d region. ``self.buffers()`` / ``self.modules()``
        iteration trips Dynamo's "getattr() on nn.Module with pending
        mutation" guard under ``fullgraph=True``.
        """
        self._last_svo = self._last_svo.detach()
        # Catch floating-point buffers carried transitively by
        # submodules (subspace, category_stack, reconstruction_stack,
        # discourse, truth_layer).
        for buf in self.buffers():
            if buf.is_floating_point():
                buf.detach_()
        # Basis ``Tensor`` payloads (``subspace.event``, ``.what``, etc.)
        # store the live activation in ``W`` when ``W`` is a plain tensor
        # (non-Parameter slots) — those are plain attributes, not
        # registered buffers, so ``self.buffers()`` misses them.
        # The ``_active_payload`` shadow was retired Stage 4 of
        # doc/plans/2026-05-21-active-payload-retirement.md; per-batch
        # content for codebook-bearing slots reconstructs via
        # ``SubSpace.materialize``. Skip ``W`` when it's an
        # ``nn.Parameter`` (learned weight, not a transient).
        for mod in self.modules():
            w = getattr(mod, 'W', None)
            if (w is not None and torch.is_tensor(w)
                    and not isinstance(w, nn.Parameter)
                    and w.is_floating_point()):
                mod.W = w.detach()

    # -- Space-contract lifecycle hooks --------------------------------
    # SymbolSubSpace is a plain ``nn.Module`` (not a ``Space``) but the
    # model iterates ``self.spaces`` calling ``set_sigma`` /
    # ``paramUpdate`` / ``getParameters`` / ``Start`` / ``End`` /
    # ``Reset`` on each entry, so we provide the same surface directly.
    # All five inline the same "iterate self.layers, call if present"
    # pattern the ``Space`` base class implements.

    def set_sigma(self, sigma):
        """Propagate exploration meta-parameters to owned layers.

        Mirrors ``Space.set_sigma`` (the no-basis branch — SymbolSubSpace
        has no codebook basis slots; ``self.subspace`` is ``None``).
        """
        for layer in self.layers:
            if hasattr(layer, 'set_sigma'):
                layer.set_sigma(sigma)

    def paramUpdate(self):
        """In-place parameter update hook called once per training step."""
        for layer in self.layers:
            if hasattr(layer, 'paramUpdate'):
                layer.paramUpdate()

    def ensure_sentence_expectation(self):
        """Create the configured head once, with normal SymbolSpace ownership."""
        if self.expectation is not None:
            return self.expectation
        if not self._expectation_options:
            raise RuntimeError("sentence expectation requires a nonempty symbol/concept space")
        # An optional head must not change the random initialization of
        # later comprehension modules or the caller's sampling stream.
        device_type = torch.device(str(TheDevice.get())).type
        devices = [] if device_type == "cpu" else [TheDevice.get().index or 0]
        with torch.random.fork_rng(devices=devices, device_type=device_type):
            discourse = SymbolExpectation(**self._expectation_options)
        parameter = next(self.parameters(), None)
        if parameter is not None:
            discourse.to(device=parameter.device, dtype=parameter.dtype)
        discourse.train(self.training)
        discourse.set_expectation_enabled(bool(TheXMLConfig.training('sentenceExpectation', True)))
        discourse.enabled_levels = tuple(level for level in discourse.levels
            if bool(TheXMLConfig.training(('word' if level == 'word' else 'sentence')+'Expectation', True)))
        store = getattr(self, "ltm_store", None)
        if store is not None:
            discourse._ltm_store = store
            discourse._ltm_consolidation = True
        self.expectation = discourse
        self.layers.append(discourse)
        for parameter in discourse.parameters():
            if all(parameter is not existing for existing in self.params):
                self.params.append(parameter)
        return discourse

    def getParameters(self):
        """Return optimizable parameters owned by this module."""
        return self.params

    def Start(self):
        """Per-run initialization: cascade ``Start`` to owned layers."""
        for layer in self.layers:
            if hasattr(layer, 'Start'):
                layer.Start()

    def End(self):
        """Per-batch teardown: cascade ``End`` to owned layers."""
        for layer in self.layers:
            if hasattr(layer, 'End'):
                layer.End()

    def Reset(self, batch=None, hard=True):
        """Per-document teardown called by the outer doc-streaming loop.

        ``batch`` (optional int): clear per-row state only for source
        row ``batch``. ``None`` clears every row. When ``batch`` is set,
        the SyntacticLayer per-cell state at rows ``batch*K..(batch+1)*K``
        is cleared via the underlying stack helpers; the per-source-row
        ``_sentence_completed[batch]`` is cleared.

        ``hard`` (default True): True is the document boundary (full
        wipe of stack, SVO, STM, discourse). False is a sentence-internal
        soft reset — see ``soft_reset(batch=b)`` for the structured entry
        point. Cascades ``Reset`` to owned layers (no ``super().Reset``
        — SymbolSubSpace inherits from ``nn.Module``, not ``Space``).
        """
        for layer in self.layers:
            if hasattr(layer, 'Reset'):
                layer.Reset(batch=batch, hard=hard)
        if getattr(self, 'what_memory', None) is not None:
            self.what_memory.Reset(batch=batch, hard=hard)
        if not hard:
            # Soft reset (sentence boundary): callers should use
            # soft_reset(batch=b) directly. Treat a soft Reset as a
            # request to soft_reset every row in batch=None scope so the
            # cascade stays well-defined for callers that pass hard=False.
            if batch is None:
                B = int(self._source_batch)
                for b in range(B):
                    self.soft_reset(batch=b)
            else:
                self.soft_reset(batch=batch)
            return
        if batch is None:
            self.clear_sentence()
            # Re-arm STM residual on every row so the next sentence fires
            # once per row; drop the stale per-row SVO so composed-chart
            # readers don't carry it across sentence boundaries.

            self.clear_last_svo()
            self.clear_sentence_completed()
            return
        # Per-row hard reset. The body-side parse stack lives at
        # [B*K, ...] so the row's K cells span indices [batch*K, (batch+1)*K).
        # Use the existing per-row helpers where they exist; fall back to
        # a localized clear when not.
        K = self._row_K()
        bk_start, bk_end = int(batch) * K, (int(batch) + 1) * K
        # Stack: clear the K cells owned by this source row.
        sub = getattr(self, 'subspace', None)
        if sub is not None and hasattr(sub, 'clear_rows'):
            sub.clear_rows(bk_start, bk_end)
        elif sub is not None:
            # Fallback: full subspace clear keeps semantics safe even if
            # the per-row helper isn't available; the next forward will
            # reseed per-row state from the input.
            sub.clear()
        if hasattr(self, 'category_stack') and self.category_stack is not None:
            if hasattr(self.category_stack, 'clear_rows'):
                self.category_stack.clear_rows(bk_start, bk_end)
        if (hasattr(self, 'reconstruction_stack')
                and self.reconstruction_stack is not None):
            if hasattr(self.reconstruction_stack, 'clear_rows'):
                self.reconstruction_stack.clear_rows(bk_start, bk_end)
        # Per-source-row STM / SVO / sentence-complete signal.

        self.clear_last_svo(int(batch))
        self.clear_sentence_completed(int(batch))

    @staticmethod
    def build_ltm_store(perceptualSpace, conceptualSpace, wholeSpace):
        """Construct the canonical LTM0 idea + LTM1 relation store from space widths."""
        from architecture import canonical_shape as _cshape
        geometry_space = conceptualSpace if conceptualSpace is not None else wholeSpace
        if geometry_space is None:
            raise ValueError(
                "SymbolSubSpace requires ConceptualSpace geometry (or a "
                "legacy WholeSpace fallback).")
        sub = geometry_space.subspace
        muxed = int(getattr(sub, 'muxedSize', 0) or getattr(sub, 'nWhat', 0) or 0)
        nWhere, nWhen = (int(v) for v in _cshape("SymbolSpace"))
        if muxed <= nWhere + nWhen:
            nWhere, nWhen = 0, 0
        nWhat = max(0, muxed - nWhere - nWhen)
        try:
            max_truths = int(TheXMLConfig.get("SymbolSpace.truthMaxEntries"))
        except (KeyError, TypeError, ValueError):
            max_truths = 1024
        _ltm_cap = int(TheXMLConfig.space(
            "SymbolSpace", "ltmCapacity", default=max_truths) or max_truths)
        _paired = getattr(getattr(conceptualSpace, 'similarity_codebook', None), 'mereology', None)
        return LTM0(muxed, capacity=_ltm_cap, content_width=nWhat,
            episodic_concepts=int(TheXMLConfig.space('SymbolSpace', 'episodicConcepts', 4)),
            relation_capacity=int(TheXMLConfig.space("SymbolSpace", "relationCapacity", 8192)),
            percept_width=getattr(_paired, 'percept_event_width', muxed))

    @property
    def ltm_store(self):
        ref = self.__dict__.get('_ltm_store_ref')
        if ref is not None:
            return ref()
        return self._modules.get('_owned_ltm_store')

    @ltm_store.setter
    def ltm_store(self, value):
        import weakref
        if value is None:
            self.__dict__.pop('_ltm_store_ref', None)
            self._modules.pop('_owned_ltm_store', None)
        elif '_owned_ltm_store' in self._modules and '_ltm_store_ref' not in self.__dict__:
            self._modules['_owned_ltm_store'] = value
        else:
            object.__setattr__(self, '_ltm_store_ref', weakref.ref(value))

    def _revive_ltm_post_load(self, module, incompatible_keys):
        """Restoring the tables changes no retained claim's trust."""
        self._finish_ltm_restore()

    def _finish_ltm_restore(self):
        store = getattr(self, 'ltm_store', None)
        truth = getattr(self, 'truth_layer', None)
        if store is not None and truth is not None and truth.ltm_backed is store:
            truth.sync_from_ltm()

    def soft_reset(self, batch=None):
        """Re-arm sentence-internal state for row ``batch`` (or all rows).

        Soft reset fires when the parse derivation for a row reaches the
        configured ``Grammar.start_symbol`` — the structural sentence
        boundary. Clears every per-sentence working buffer so the next
        sentence starts fresh, while preserving the document-scoped
        carryover that bridges sentences:
          * **Cleared**: parse stack, category stack, reconstruction
            stack, ``_last_svo[batch]``, ``_sentence_completed[batch]`` (cleared);
            sentence-completed flag.
          * **Preserved**: ``SymbolExpectation`` discourse history (the
            chronological context and predictor) — this is the
            inter-sentence prior, accumulating across true sentences
            within a document.
          * **Preserved**: codebook EMA, learned weights — those are
            training-time state, not per-sentence context.

        Differs from a hard reset (``Reset(batch=b, hard=True)``) by
        leaving discourse history alone; hard reset wipes that too.
        """
        if batch is None:

            self.clear_last_svo()
            self.clear_sentence_completed()
            # ``cursor`` is a host-side list[int] of length 3 (see
            # __init__ for rationale). Reset in place to preserve
            # object identity for Dynamo cache reuse.
            for i in range(len(self.cursor)):
                self.cursor[i] = 0
            self.recur_pass = 0
            # Reset every row's parse-side working state. clear_sentence
            # zeroes the SymbolSubSpace stack; the category and
            # reconstruction stacks fan out to the same row count.
            self.clear_sentence()
            if (hasattr(self, 'category_stack')
                    and self.category_stack is not None
                    and hasattr(self.category_stack, 'clear_rows')):
                self.category_stack.clear_rows(0, self.batch)
            if (hasattr(self, 'reconstruction_stack')
                    and self.reconstruction_stack is not None
                    and hasattr(self.reconstruction_stack, 'clear_rows')):
                self.reconstruction_stack.clear_rows(0, self.batch)
            return
        b = int(batch)

        self.clear_last_svo(b)
        self.clear_sentence_completed(b)
        # ``cursor`` is a host-side list[int] (see __init__); reset in
        # place to keep object identity stable for the Dynamo cache.
        for i in range(len(self.cursor)):
            self.cursor[i] = 0
        self.recur_pass = 0
        # Per-row clear over the K cells [b*K, (b+1)*K) that own this
        # source row in the body's flattened microbatch view.
        K = self._row_K()
        bk_start, bk_end = b * K, (b + 1) * K
        sub = getattr(self, 'subspace', None)
        if sub is not None and hasattr(sub, 'clear_rows'):
            sub.clear_rows(bk_start, bk_end)
        if (hasattr(self, 'category_stack')
                and self.category_stack is not None
                and hasattr(self.category_stack, 'clear_rows')):
            self.category_stack.clear_rows(bk_start, bk_end)
        if (hasattr(self, 'reconstruction_stack')
                and self.reconstruction_stack is not None
                and hasattr(self.reconstruction_stack, 'clear_rows')):
            self.reconstruction_stack.clear_rows(bk_start, bk_end)

    def _row_K(self):
        """Per-source-row K (microbatch window count) inferred from state.

        ``_source_batch`` retains B (source rows); the body-side
        ``self.batch`` is sized [B*K]. The ratio recovers K. Returns 1
        when no microbatch has been allocated yet.
        """
        try:
            B = int(self._source_batch)
        except (AttributeError, IndexError, TypeError):
            return 1
        if B <= 0:
            return 1
        return max(1, int(self.batch) // B)

    def clear_sentence_completed(self, batch=None):
        """Clear the sentence-completed signal for row ``batch`` (or all).

        ``_sentence_completed`` is a host-side ``list[bool]`` of length B
        that ``SyntacticLayer.compose`` appends into when a row's
        derivation matches a configured ``Grammar.start_patterns`` entry.
        The outer doc-streaming loop drains it after each ``runBatch``.
        """
        # Lazy-init so callers (and Reset) work before the first compose
        # has populated the list.
        if not hasattr(self, '_sentence_completed') or self._sentence_completed is None:
            try:
                B = int(self._source_batch)
            except (AttributeError, IndexError, TypeError):
                B = 1
            self._sentence_completed = [False] * B
            return
        if batch is None:
            for i in range(len(self._sentence_completed)):
                self._sentence_completed[i] = False
            return
        b = int(batch)
        if 0 <= b < len(self._sentence_completed):
            self._sentence_completed[b] = False

    def drain_sentence_completed(self):
        """Return-and-clear the per-row sentence-completed signal.

        Outer loop pattern (post-runBatch):
          ``for b in symbolSpace.drain_sentence_completed(): soft_reset(b)``

        Returns a ``list[int]`` of source-row indices whose derivation
        completed during the last compose; the underlying buffer is then
        cleared so the next tick starts from a clean slate.
        """
        if not hasattr(self, '_sentence_completed') or self._sentence_completed is None:
            return []
        completed = [
            i for i, v in enumerate(self._sentence_completed) if v]
        for i in completed:
            self._sentence_completed[i] = False
        return completed

    def ensure_batch(self, batch):
        """Resize the BODY-side per-row buffers to ``batch`` (= B*K under
        the microbatch contract).

        Body-side buffers owned here: the SymbolSubSpace event, the
        CategoryStack / ReconstructionStack stacks, and the per-window
        transient tensors ``_last_svo`` / ``_svo_valid``.  These reallocate
        fresh-zero on shape change -- they're per-microbatch-row state
        with no cross-batch lifecycle.

        Source-row completion and discourse are owned by ensure_microbatch;
        changing K must not clear the B chronological streams.
        """
        batch = int(batch)
        if batch == self.batch:
            # Cascade still runs in case callers grew their own state
            # without going through the SymbolSpace.batch counter.
            self.category_stack.ensure_batch(batch)
            self.reconstruction_stack.ensure_batch(batch)
            self._ensure_stm_batch(batch)
            return
        device = self._last_svo.device
        self.batch = batch
        self.category_stack.ensure_batch(batch)
        self.reconstruction_stack.ensure_batch(batch)
        self._ensure_stm_batch(batch)
        self._last_svo = torch.zeros(batch, 3, self.svo_dim, device=device)
        self._svo_valid = torch.zeros(batch, dtype=torch.bool, device=device)
        # Source-row completion is intentionally not resized here -- see
        # docstring.  ``ensure_microbatch`` handles the B-sized fields.

    def ensure_microbatch(self, B, K):
        """Resize per-row state for the microbatch AR pipeline.

        Body-side state (subspace, stacks, last_svo, svo_valid) is sized
        to B*K — each window has its own row inside the body's flattened
        view. Sentence completion stays at B, shared by all K windows.
        Discourse buffers (SymbolExpectation) also stay at B: discourse
        history accumulates across sentences within one source stream,
        and all K windows of a stream share that history (the post-body
        snapshot collapses K to mirror legacy last-cursor semantics).
        """
        BK = int(B) * int(K)
        self.ensure_batch(BK)  # body-side only; preserves source rows
        self._source_batch = int(B)
        if self.expectation is not None and hasattr(self.expectation, 'ensure_batch'):
            self.expectation.ensure_batch(int(B))
        if getattr(self, 'what_memory', None) is not None:
            self.what_memory.ensure_batch(int(B))
        # _sentence_completed: per-source-row host bool, drained by the
        # outer doc-streaming loop after each runBatch. Resized in step
        # with the source-row count B so soft-reset signaling tracks the
        # current microbatch shape.
        if (not hasattr(self, '_sentence_completed')
                or self._sentence_completed is None
                or len(self._sentence_completed) != int(B)):
            self._sentence_completed = [False] * int(B)


# Plain-attr writes that the held SymbolSubSpace coordinator reads back
# INTERNALLY must forward through ``SymbolSpace.__setattr__`` -- otherwise an
# external ``symbolSpace.recur_pass = t`` would land on the wrapper while the
# coordinator's own ``self.recur_pass`` read never sees it.
_SYMBOLSPACE_FORWARD_WRITES = {
    'recur_pass', 'serial_mode', 'normalizer',
    '_per_sentence_initialized', '_target_cursor_length',
}



class LanguageSpace(nn.Module):
    """Scheduling owner for the grammar layer without owning a second copy.

    ``SymbolSubSpace.languageLayer`` remains the sole parameter/state owner.
    This Space is the explicit pipeline stage that invokes it after CSsym/SS;
    it chooses immutable operation results for ConceptualSpace to apply
    instead of constructing or mutating the next CS state.
    """
    def __init__(self, symbol_space, stm=None):
        super().__init__()
        # A path's answer is charged on its length (answer_length_cost); a
        # ``minimalWFF`` it cannot read is refused here, not at a path.
        configured_minimal_wff()
        self.sensory_field_enabled = TheXMLConfig.get('architecture.sensoryField', default=False)
        if self.sensory_field_enabled:
            self.FIELD_OPERATORS = (*self.FIELD_OPERATORS, 'blink')
            self.TREE_OPERATORS = (*self.TREE_OPERATORS, 'blink')
        self.learned_legality = bool(TheXMLConfig.get('architecture.learnedLegality', default=True))
        self.illegal_operator_cost = illegal_operator_cost()
        self.not_trying_cost = configured_not_trying_cost()
        self.reduction_cost = configured_reduction_cost()
        object.__setattr__(self, "_symbol_space", symbol_space)
        object.__setattr__(
            self, "_language_layer_ref",
            getattr(symbol_space.subspace, "languageLayer", None))
        layer = self._language_layer_ref
        from DecompositionChooser import DecompositionChooser
        self.decomposition_chooser = DecompositionChooser()
        unary_ids = tuple(
            int(value)
            for value in ((getattr(layer, "_unary_rule_ids", {}) or {}).get(
                "CS", ()) or ()))
        binary_ids = tuple(
            int(value)
            for value in ((getattr(layer, "_binary_rule_ids", {}) or {}).get(
                "CS", ()) or ()))
        self.register_buffer(
            "_cs_unary_rule_ids",
            torch.tensor(unary_ids, dtype=torch.long), persistent=False)
        self.register_buffer(
            "_cs_binary_rule_ids",
            torch.tensor(binary_ids, dtype=torch.long), persistent=False)
        # A program records *local* compose-op indices.  Keep the immutable
        # grammar definitions that those indices meant at construction time so
        # a later global grammar reconfiguration cannot relabel an already
        # completed sentence.  This is metadata only: the SymbolSubSpace
        # language layer remains the sole owner of compose parameters.
        def snapshot_compose_rules(rule_ids, arity):
            rules = tuple(TheGrammar.rules_upward)
            # A non-output LanguageSpace can legitimately be assembled from a
            # small chooser harness with synthetic local rule IDs.  It has no
            # completed grammar program to recover, so retain no misleading
            # structural metadata.  Production construction has already
            # configured every referenced rule and still fails later if its
            # actual dispatcher cannot resolve one.
            if any(rule_id < 0 or rule_id >= len(rules) for rule_id in rule_ids):
                return ()
            operations = layer.operation_layer
            ops = operations.ops if arity == 2 else operations.unary_ops
            return tuple(rules[rule_id]._replace(kernel_index=getattr(getattr(op, 'gl', op), 'kernel_index', None))
                         for rule_id, op in zip(rule_ids, ops))

        object.__setattr__(
            self, "_compose_unary_rules", snapshot_compose_rules(unary_ids, 1))
        object.__setattr__(
            self, "_compose_binary_rules", snapshot_compose_rules(binary_ids, 2))
        for label, entries in (('binary', self._compose_binary_rules),
                               ('unary', self._compose_unary_rules)):
            self.register_buffer(f'_{label}_contracts', torch.tensor(
                [rule.rule_id for rule in entries] or [-1], dtype=torch.long), persistent=False)
        self._typed_orders = any(rule.rule_id >= 0
                                 for rule in (*self._compose_binary_rules, *self._compose_unary_rules))
        from ParseForest import validate_catalog
        self._parse_interfaces = validate_catalog(self._compose_binary_rules, self._compose_unary_rules)
        from ClauseScope import ClauseScope
        self.clause_scope = ClauseScope(self._compose_binary_rules, self._compose_unary_rules)
        from ChunkJournal import ChunkJournal
        self.chunk_journal = ChunkJournal(self._compose_binary_rules, self._compose_unary_rules,
            pool_capacity=int(TheXMLConfig.space('ConceptualSpace','mtmCapacity')),
            percept_band=next((getattr(getattr(op,'gl',op),'percept_band',None)
                for op in self.language_layer.operation_layer.ops
                if getattr(getattr(op,'gl',op),'percept_band',None) is not None),None),
            stm=stm)
        # One immutable reservation candidate per constructed MTM pool seat;
        # trial assignments themselves live only in chunks and their journal.
        self.register_buffer('_free_transient_ids', torch.full((int(TheXMLConfig.space(
            'ConceptualSpace', 'mtmCapacity')),), -1, dtype=torch.long), persistent=False)
        from PartsOfSpeech import PartsOfSpeech, formal_arguments, flow_mask, operation_name
        self.parts_of_speech = PartsOfSpeech(formal_arguments(TheGrammar.rules_upward))
        for kind, rules in (('binary', self._compose_binary_rules), ('unary', self._compose_unary_rules)):
            self.register_buffer('_parse_' + kind + '_operators', torch.tensor(
                [self.parts_of_speech.operations.index(operation_name(rule)) for rule in rules],
                dtype=torch.long), persistent=False)
        right_first = [self.parts_of_speech.operations.index(operation_name(rule))
                       for rule, adapter in zip(self._compose_binary_rules, layer.operation_layer.ops)
                       if getattr(getattr(adapter, 'gl', adapter), 'condition_role', 1) == 2]
        self.register_buffer('_right_first_operations', torch.tensor(right_first, dtype=torch.long),
                             persistent=False)
        self.register_buffer('_occupation_binary_flow', torch.tensor(
            [flow_mask(rule) for rule in self._compose_binary_rules], dtype=torch.long), persistent=False)
        self.register_buffer('_occupation_unary_flow', torch.tensor(
            [flow_mask(rule) for rule in self._compose_unary_rules], dtype=torch.long), persistent=False)
        if self._compose_binary_rules or self._compose_unary_rules:
            self.language_layer.operation_layer.configure_arguments(self.parts_of_speech.arguments,
                self._compose_binary_rules, self._compose_unary_rules)
        # An unreduced lexical relative sentence can retain the native VP of a
        # canonical family while losing which grammar-spelled converse form
        # anchored its middle word.  Copy only the grammar's closed-class
        # surface-to-form classification with this program owner.  The eager
        # forward resolves it once per retained WORD row; capture gathers that
        # result without consulting text or anchors again.  A future global
        # grammar reconfiguration cannot relabel a completed sentence.
        # A normal private dict (rather than a mapping proxy) keeps cloned
        # training models deepcopy-safe.
        anchors = getattr(TheGrammar, "surface_anchors", {}) or {}
        object.__setattr__(
            self, "_surface_anchors", {
                str(surface).casefold(): str(form)
                for surface, form in anchors.items()
                if isinstance(surface, str) and isinstance(form, str)
            })
        self._n_rules = int(len(TheGrammar.rule_table))
        # Relative-row eligibility follows the operations that actually fired.
        # This immutable grammar map is also read inside the tensor word loop.
        self.register_buffer(
            "_relative_cs_rule_ids",
            torch.tensor(tuple(rule_id for rule_id in (*binary_ids, *unary_ids)
                               if TheGrammar.is_relative_rule(rule_id)), dtype=torch.long),
            persistent=False)
        # The decoder has its own rule inventory. The LHS counts generated
        # children; the RHS arity of a binary reverse is only one parent.
        width = int(getattr(symbol_space.subspace, "muxedSize", 0))
        catalog = {1: [], 2: []}
        resolved = {}
        default_only = getattr(symbol_space.subspace, "_grammar_is_default_only", False)
        default_interfaces = {}
        # Natural-fold dispatch uses exact per-space hosts. An inactive space
        # may retain a declaration in the grammar but has no executable fold;
        # borrowing another space's sigma/pi would also borrow its geometry.
        if width and default_only:
            hosts = symbol_space.subspace._host_layer_registry
            for role, rows in symbol_space.subspace._default_generate_rules().items():
                for row in rows:
                    for rule_id in row:
                        rule = TheGrammar.rules[rule_id]
                        identity = (role, _dispatch_method_name_for_rule(rule))
                        if identity in hosts:
                            default_interfaces[rule_id] = (identity, hosts[identity])
                            resolved[identity] = hosts[identity]
        # A zero-width scheduling harness has no numerical dispatcher. Every
        # real model snapshots its declarations, including non-loop output.
        for offset, rule in enumerate(TheGrammar.rules_downward if width else ()):
            arity = len(str(rule.lhs).split(','))
            if is_reference_rule(TheGrammar, rule):
                # A reference becomes its symbol, and a symbol the word it
                # holds; the idea either carries passes on unchanged.
                catalog[1].append((rule.space_role, offset, rule,
                    SymbolReference(symbol_space=symbol_space) if rule.method_name == 'symbolize'
                    else NameReference(symbol_space=symbol_space)))
                continue
            if arity not in catalog or not rule.method_name or getattr(rule, 'mandatory', False):
                # Lexicalization is the mandatory leaf inverse, not a chooser.
                continue
            identity = (rule.space_role, _dispatch_method_name_for_rule(rule))
            if default_only:
                interface = default_interfaces.get(len(TheGrammar.rules_upward) + offset)
                if interface is None:
                    continue
                identity, op = interface
            else:
                op = resolved.get(identity)
                if op is None:
                    op = symbol_space.subspace._resolve_rule_layer(*identity)
            if op is None:
                raise ValueError(f"unresolved generate rule: {rule.canonical}")
            resolved[identity] = op
            if not getattr(op, 'preserves_pair', False):
                for candidate in getattr(op, 'candidates', (op,)):
                    selected_rule = rule._replace(kernel_index=getattr(candidate, 'kernel_index', None))
                    catalog[arity].append((rule.space_role, offset, selected_rule, candidate))
        # A compose-only grammar declares the same operators' generate
        # faces implicitly. It must still reconstruct, including numeric
        # answer configurations with no output loop. No recorded choice is
        # supplied: only this immutable operator catalogue is shared.
        if width and not TheGrammar.rules_downward and not getattr(TheGrammar, 'generate_declared', False):
            for arity, ids in ((2, binary_ids), (1, unary_ids)):
                tree = self._tree_layer(arity)
                ops = (() if tree is None else
                       tree.ops if arity == 2 else tree.unary_ops)
                for rid, wrapped in zip(ids, ops):
                    if rid >= len(TheGrammar.rules_upward):
                        continue
                    rule = TheGrammar.rules_upward[rid]
                    op = getattr(wrapped, 'gl', wrapped)
                    identity = (rule.space_role, _dispatch_method_name_for_rule(rule))
                    resolved[identity] = op
                    if not rule.mandatory and not getattr(op, 'preserves_pair', False):
                        selected_rule = rule._replace(kernel_index=getattr(op, 'kernel_index', None))
                        catalog[arity].append((rule.space_role, rid-len(TheGrammar.rules_upward), selected_rule, op))
        # Non-owning views: no copied weights, state-dict aliases, parameter
        # adoption or RNG consumption. The host keeps its checkpoint identity.
        object.__setattr__(self, "_generation_resolved", resolved)
        object.__setattr__(symbol_space.subspace, "_generation_space", self)
        self._generation_active = False
        for arity in (2, 1):
            catalog[arity].sort(key=lambda entry: entry[:2])
            entries = catalog[arity]
            label = "binary" if arity == 2 else "unary"
            self.register_buffer(
                f"_generate_{label}_rule_ids", torch.tensor([
                    len(TheGrammar.rules_upward) + entry[1] for entry in entries
                ], dtype=torch.long), persistent=False)
            # Learned numerical operators remain owned by their host spaces.
            object.__setattr__(self, f"_generate_{label}_ops",
                               tuple(entry[3] for entry in entries))
            setattr(self, f"_generate_{label}_names",
                    tuple(entry[2].method_name for entry in entries))
            setattr(self, f"_generate_{label}_rules", tuple(entry[2] for entry in entries))
        self.symbolize_action, self.name_action = (
            next((len(catalog[2]) + i for i, entry in enumerate(catalog[1]) if isinstance(entry[3], kind)), None)
            for kind in (SymbolReference, NameReference))
        keys = [self._generate_rule_key(entry[2], arity)
                for arity in (2, 1) for entry in catalog[arity]] + [0]
        self._host_generate_rule_keys = tuple(self._generate_rule_key(entry[2], arity, surface=False)
            for arity in (2, 1) for entry in catalog[arity]) + (0,)
        self._generate_rule_canonicals = tuple(entry[2].canonical
            for arity in (2, 1) for entry in catalog[arity]) + ('STOP',)
        cw = width
        # Legacy action keys exist only to migrate the output-owned chooser.
        # A non-output LanguageSpace may legitimately be assembled from a
        # local chooser harness whose rule ids have no configured grammar
        # rows; it neither owns nor consumes that checkpoint metadata.
        legacy_keys = ([self._legacy_generate_rule_key(TheGrammar.rules_upward[rid], arity)
                        for arity, ids in ((2, binary_ids), (1, unary_ids))
                        for rid in ids] + [0]) if cw else ()
        self._legacy_generate_rule_keys = tuple(legacy_keys)
        # The walk's choices are rows of the one chooser (the operation
        # layer's), made with the menu (:meth:`_configure_rule_availability`).
        self._generate_choices = len(keys) if cw else 0
        self._generate_policy_width = int(cw)
        if cw:
            self.register_buffer("_generate_rule_keys", torch.tensor(keys, dtype=torch.long))
        self._configure_rule_availability()

    # The compose loop's two operators: ``look`` (one look) and ``done``
    # (the sentence closes). Every model holds both.
    LOOK_OPERATORS = ('look', 'done')
    OPERATOR_ALIASES = {'close': 'done'}

    @classmethod
    def _canonical_op(cls, name):
        return cls.OPERATOR_ALIASES.get(name, name)
    # Apply and dequeue remove the root. Dequeue reactivates a known
    # symbol or compiles a novel treelet in the temporary Pi pool.
    # Act reads live symbols without consuming the root.
    # ``visualize`` projects either the active symbolic field or the focused STM
    # root top-down into the attended sensory buffer without consuming the tree;
    # ``extend`` illuminates parts (``.reverse()``) and wholes (``.forward()``);
    # ``intend`` triangulates the spreading-activation peak back to one concept;
    # ``intersection`` and ``union`` combine the live graph field with the incoming
    # STM extension (or previous field); ``nothing`` and ``everything`` darken or
    # illuminate the symbolic field.
    DIRECTED_RELATIONS = ('is-a', 'has-a')
    # ``imagine`` is the general top-down operation: the active concepts fall
    # through every order and fill the attended sensory buffer. ``noun`` and
    # ``verb`` isolate the one strongest active concept that reads one time,
    # or two (:meth:`Spaces.ConceptualSpace.concept_temporal_arity`).
    # The menu's embeddings are positional, so later operators come after
    # ``remember`` and no earlier column moves.
    LATER_FIELD_OPERATORS = ('imagine', 'noun', 'verb')
    FIELD_OPERATORS = ('apply', 'conceptualize', 'visualize', 'parts', 'wholes', 'cognize', 'extend', 'intend',
                       'intersection', 'union', 'nothing', 'everything', *LATER_FIELD_OPERATORS)
    TREE_OPERATORS = ('act', 'dequeue', *FIELD_OPERATORS[:-len(LATER_FIELD_OPERATORS)], 'remember',
                      *LATER_FIELD_OPERATORS)
    # ``enqueue`` puts the unit a row's last look took, what the percept
    # buffer holds, on its STM tree as a leaf (the grammar's arrival). Every
    # model holds it: a look writes nothing to STM, and nothing reaches the
    # tree but by ``enqueue`` (Alec, 2026-12-05 and 2026-12-07).
    ENQUEUE_OPERATOR = 'enqueue'

    def _configure_rule_availability(self):
        """One running flag for each operator the model holds, by its name:
        the compose rules and the walk's generate rules (§19.135, 6), the
        compose loop's ``look`` and ``done``, ``interpret``, each thought
        operator of the grammar's ``<thought>`` section, the tree's
        ``next`` and ``enqueue``. An operator
        that does not run is never taken: a rule is on neither the compose
        chooser's menu nor the walk's, ``look``, ``done`` and ``enqueue`` are
        not chosen at a round, and a thought
        operator is not a thought candidate. The key
        ``SymbolSpace.language.rulesAvailable`` names the operators that run
        at the start: ``*`` every one that is not a fragment, ``*Fragment``
        every fragment (:data:`FragmentRead.ALL`), a name that one; empty
        none; ``-`` before a name or ``*Fragment`` leaves it out, whatever
        else names it. The values are a persistent buffer, saved and loaded
        with the model; :meth:`make_available` raises one, and nothing
        lowers it."""
        groups = (self._compose_binary_rules, self._compose_unary_rules,
                  getattr(self, '_generate_binary_rules', ()), getattr(self, '_generate_unary_rules', ()))
        generate_contracts = [getattr(rule, 'rule_id', -1) for group in groups[2:] for rule in group]
        self.register_buffer('_reverse_contracts', torch.tensor(generate_contracts, dtype=torch.long),
                             persistent=False)
        thoughts = tuple(getattr(operation, 'semantic_id', None)
                         for operation in getattr(TheGrammar, 'thought_operations', ()))
        operations = getattr(self.language_layer, 'operation_layer', None)
        # The compose loop's fragment operators, one for each composing
        # operation with a result (FragmentRead.kinds), last; a layer of
        # operations that defines none holds none.
        fragments = tuple(getattr(operations, 'fragment_kinds', ()))
        self._fragment_kinds = fragments
        delimiters = tuple(name for name in TheGrammar.compose_operators if name.startswith('Delimiter'))
        self.generate_operators = TheGrammar.generate_operators
        self.delimiter_names = delimiters
        grammar_names = tuple(rule.method_name for rules in groups for rule in rules)
        common = (*self.LOOK_OPERATORS, 'interpret', *(n for n in thoughts if isinstance(n, str)))
        kinds = tuple(name for name, _ in fragments)
        base = grammar_names + common
        names = tuple(dict.fromkeys((*base, *self.TREE_OPERATORS, self.ENQUEUE_OPERATOR, *delimiters,
                                     *self.generate_operators, *kinds)))
        if self.sensory_field_enabled:
            # Keep every existing named menu column in place.
            names = tuple(name for name in names if name != 'blink') + ('blink',)
        # Positional checkpoints from before operator names were saved.
        historical_base = tuple(name for name in base if name not in self.DIRECTED_RELATIONS)
        self._post_delimiter_rules = tuple(dict.fromkeys((*historical_base, *kinds, *delimiters, *self.generate_operators)))
        self.rule_names = names
        raw = TheXMLConfig.get('SymbolSpace.language.rulesAvailable')
        listed = () if raw is None else tuple(str(raw).split())
        normalized = set()
        for raw_name in listed:
            if raw_name == '*':
                normalized.add('*')
            elif raw_name.startswith('-'):
                normalized.add('-' + self._canonical_op(raw_name[1:]))
            else:
                normalized.add(self._canonical_op(raw_name))
        listed = tuple(normalized)
        from FragmentRead import ALL
        unknown = [name for name in listed
                   if name != '*' and name.removeprefix('-') not in (*names, ALL)]
        if unknown:
            raise ValueError(f'rulesAvailable names operators the model does not have: {unknown}')
        fragment_names = {name for name, _ in fragments}

        def runs(name):
            group = ALL if name in fragment_names else '*'
            return ((group in listed or name in listed)
                    and '-' + name not in listed and '-' + group not in listed)
        self.register_buffer('rule_available', torch.tensor(
            [runs(name) for name in names], dtype=torch.bool))
        # The tree's operators in the loop (``TREE_OPERATORS``) run where
        # each is named or opened by its age (:meth:`make_available`); ``*``
        # does not name them. An untaught chooser offered them takes them in
        # place of the next word, and with ``act`` always on offer a row
        # whose ``done`` does not run never closes.
        self.register_buffer('tree_available', torch.tensor(
            [name in listed and '-' + name not in listed for name in self.TREE_OPERATORS], dtype=torch.bool))
        for label, rules in zip(('compose_binary', 'compose_unary', 'generate_binary', 'generate_unary'), groups):
            self.register_buffer(f'_{label}_availability', torch.tensor(
                [names.index(rule.method_name) for rule in rules], dtype=torch.long), persistent=False)
        # The operators that can make an answer of several outputs: each
        # generate rule and each thought operator (:meth:`answers_once`).
        # ``act`` is not one: it paints the one output.
        self.register_buffer('_answer_operators', torch.tensor(sorted(
            ({names.index(rule.method_name) for rules in groups[2:] for rule in rules}
             | {names.index(name) for name in thoughts if isinstance(name, str)}
             | {names.index(name) for name in self.generate_operators}) - {names.index('act')}), dtype=torch.long),
            persistent=False)
        # Each fragment's flag, its seat among the parts of speech and
        # whether its operation carries words up.
        from PartsOfSpeech import flow_mask, operation_name
        flows = {operation_name(rule): flow_mask(rule) != 0
                 for rules in groups[:2] for rule in rules}
        arguments = self.parts_of_speech.index
        from FragmentRead import operation
        self.register_buffer('_fragment_availability', torch.tensor(
            [names.index(name) for name, _ in fragments], dtype=torch.long), persistent=False)
        self.register_buffer('_fragment_seats', torch.tensor(
            [arguments[seat] for _, seat in fragments], dtype=torch.long), persistent=False)
        self.register_buffer('_fragment_flows', torch.tensor(
            [flows.get(operation(name), False) for name, _ in fragments], dtype=torch.bool), persistent=False)
        if operations is not None:
            # A reference, not a submodule: the buffer stays the language
            # space's alone in the state dict.
            object.__setattr__(operations, '_rule_owner', self)
        self._configure_menu(names, fragments, operations)
        self.sync_enabled_tree_ops()

    def _configure_menu(self, names, fragments, operations):
        """One menu of every operator of :attr:`rule_names`, scored by the one
        chooser, and what each needs (plan 2026-12-03, 3.1 and 3.2). A rule
        keeps its row of the chooser's tool table, and ``look``, ``done``
        and each fragment theirs; a name only the generate walk has takes the
        row of its first choice; every other operator (``interpret`` where no
        compose rule has it, each thought operator, ``act``, the
        delimiters, ``next``) a row of its own."""
        binary = tuple(rule.method_name for rule in self._compose_binary_rules)
        unary = tuple(rule.method_name for rule in self._compose_unary_rules)
        generate = (*getattr(self, '_generate_binary_names', ()), *getattr(self, '_generate_unary_names', ()))
        kinds_of_fragments = tuple(kind for kind, _ in fragments)
        kinds = torch.zeros(len(names), NEEDS, dtype=torch.bool)
        arity = {getattr(operation, 'semantic_id', None): len(getattr(operation, 'operand_roles', ()) or ())
                 for operation in getattr(TheGrammar, 'thought_operations', ())}
        pair_rewrites = getattr(operations, 'pair_rewrites', ())
        bind_rules = getattr(operations, 'bind_rules', ())
        for i, name in enumerate(names):
            if name in binary:
                local = binary.index(name)
                swap = local < len(pair_rewrites) and pair_rewrites[local]
                bind = local < len(bind_rules) and bind_rules[local]
                kinds[i, NEED_BINARY_NODE if swap else NEED_END if bind else NEED_PAIR] = True
            if name in unary or name == 'interpret':
                kinds[i, NEED_END] = True
            if name in arity:
                kinds[i, NEED_PAIR if arity[name] >= 2 else NEED_END] = True
            if name in generate or name in self.generate_operators:
                kinds[i, NEED_TREE] = True
            if name in ('act', 'dequeue', 'apply', 'remember'):
                kinds[i, NEED_END] = True
            if name == 'look' or name in kinds_of_fragments:
                kinds[i, NEED_WORD] = True
            if name == self.ENQUEUE_OPERATOR:
                kinds[i, NEED_PENDING] = True
            if not kinds[i].any():
                kinds[i, NEED_NOTHING] = True
        self.register_buffer('_operator_needs', kinds, persistent=False)
        # What each operator may write (:data:`STORES`): the union of what
        # each of its faces declares.
        writes = torch.zeros(len(names), len(STORES), dtype=torch.bool)
        delimiters = set(getattr(self, 'delimiter_names', ()))

        def declare(row, stores):
            for store in stores:
                writes[row, STORES.index(store)] = True
        for i, name in enumerate(names):
            if name in binary or name in unary or name == 'interpret' or name in kinds_of_fragments or name in delimiters:
                declare(i, RULE_WRITES)
            if name == 'look':
                declare(i, LOOK_WRITES)
            if name == self.ENQUEUE_OPERATOR:
                declare(i, PUSH_WRITES)
            if name in ('act', 'apply', 'dequeue', 'remember'):
                declare(i, TREE_WRITES)
            if name == 'visualize' or (name == 'imagine' and not self.sensory_field_enabled):
                declare(i, LOOK_WRITES)
            elif name in self.FIELD_OPERATORS:
                declare(i, (STORE_ACTIVATION,))
            if name in ('act', 'dequeue', 'apply'):
                declare(i, (STORE_ACTIVATION,))
            if name in generate or name in self.generate_operators:
                declare(i, GENERATE_WRITES)
            if name in arity:
                declare(i, thought_writes(name) or ())
        self.register_buffer('_operator_writes', writes, persistent=False)
        # Every operator of the grammar is bound to the one place it reads
        # and writes, opened by a round of the loop (``OperatorStores``).
        from OperatorStores import OperatorStores
        self.operator_stores = OperatorStores(self)
        # The seats each operator of the menu takes, and the chooser's read
        # of the tree sized to the grammar's seats.
        seated = getattr(operations, 'chooser', None)
        if seated is not None and hasattr(seated, 'extend_seats'):
            from TreeRead import menu_seats
            operations.register_buffer('_menu_seats', menu_seats(self), persistent=False)
            seated.extend_seats(len(self.parts_of_speech.arguments))
        for group in (getattr(operations, 'ops', ()), getattr(operations, 'unary_ops', ())):
            for place, adapter in enumerate(group):
                operator = getattr(adapter, 'gl', adapter)
                if isinstance(operator, GrammarLayer):
                    operator.stores, operator.menu_place = self.operator_stores, place
        self.register_buffer('_unary_menu_columns', torch.tensor([names.index(name) for name in unary],
                             dtype=torch.long), persistent=False)
        chooser = getattr(operations, 'chooser', None)
        if chooser is None:
            # A harness with no chooser has no menu to score.
            return
        offset = chooser.n_copy
        looks = (operations._look_operator_rows + offset).tolist()
        tools = len(chooser.tool_embedding)
        own = [name for name in names
               if name not in binary and name not in unary and name not in generate
               and name not in ('look', 'done') and name not in kinds_of_fragments]
        # Old menu embeddings are positional. Append the new controls after every old row.
        added = [name for name in own if name in (*self.FIELD_OPERATORS, *self.DIRECTED_RELATIONS, 'remember')]
        own = [name for name in own if name not in added] + added
        chooser.field_menu_rows = len(added)
        choices = self._generate_choices
        chooser.extend(len(own), choices)
        first = {}
        for c, name in enumerate(generate):
            first.setdefault(name, c)
        rows = []
        for name in names:
            if name in binary:
                rows.append(offset + binary.index(name))
            elif name in unary:
                rows.append(offset + len(binary) + unary.index(name))
            elif name == 'look':
                rows.append(looks[0])
            elif name == 'done':
                rows.append(looks[1])
            elif name in kinds_of_fragments:
                rows.append(looks[2 + kinds_of_fragments.index(name)])
            elif name in first:
                rows.append(tools + len(own) + first[name])
            else:
                rows.append(tools + own.index(name))
        columns = [names.index('look'), names.index('done'), *(names.index(kind) for kind in kinds_of_fragments)]
        operations.configure_menu(rows, columns, torch.arange(choices) + tools + len(own),
                                  rule_columns=[names.index(name) for name in (*binary, *unary)],
                                  push_column=names.index(self.ENQUEUE_OPERATOR),
                                  tree_columns=[names.index(name) for name in self.TREE_OPERATORS],
                                  reverse_columns=[names.index(name) for name in generate])

    def needs(self, state, words_left, *, previous_unary=None, pending=None):
        """``[B, R]`` bool: the operators of :attr:`rule_names` on each row's
        menu: those whose flag in :attr:`rule_available` is up and whose need
        (:func:`operator_needs`) the row's STM tree ``state``, its words
        left ``words_left`` ``[B]`` and the unit its last look took
        ``pending`` ``[B]`` meet. A unary rule is not on the menu
        straight after its own inverse: ``previous_unary`` ``[B]`` is the
        compose unary rule (its local index, ``-1`` none) that made the end of
        the vine."""
        excluded = None
        operations = getattr(self.language_layer, 'operation_layer', None)
        compiling = torch.compiler.is_compiling()
        if previous_unary is not None and operations is not None and operations.r_apply:
            inverse = operations._unary_inverse_pairs[previous_unary.clamp_min(0)] & (previous_unary >= 0)[:, None]
            unary_cols = self._unary_menu_columns
            if compiling:
                columns = F.one_hot(unary_cols, len(self.rule_names)).to(inverse.device)
            else:
                oh_key = (id(unary_cols), getattr(unary_cols, '_version', None), len(self.rule_names), inverse.device)
                oh_cached = self.__dict__.get('_unary_menu_onehot_cache')
                if oh_cached is not None and oh_cached[0] == oh_key:
                    columns = oh_cached[2]
                else:
                    columns = F.one_hot(unary_cols, len(self.rule_names)).to(inverse.device)
                    self.__dict__['_unary_menu_onehot_cache'] = (oh_key, unary_cols, columns)
            excluded = (inverse.long() @ columns.long()) > 0
        needs = operator_needs(self._operator_needs, state, words_left, pending=pending, excluded=excluded)
        avail = self.rule_available
        if compiling:
            avail_dev = avail.to(needs.device)
        else:
            av_key = (id(avail), getattr(avail, '_version', None), needs.device)
            av_cached = self.__dict__.get('_rule_available_dev_cache')
            if av_cached is not None and av_cached[0] == av_key:
                avail_dev = av_cached[2]
            else:
                avail_dev = avail.to(needs.device)
                self.__dict__['_rule_available_dev_cache'] = (av_key, avail, avail_dev)
        return needs & avail_dev

    def operator_concept(self, kind, local):
        """``[B]``: the concept of the compose rule taken, by its kind (1
        binary, 2 unary) and its place among its kind's rules; ``-1`` where
        the grammar's operators have no concepts yet or the kind is neither."""
        none = torch.full_like(local, -1)
        speech = getattr(self, 'parts_of_speech', None)
        symbols = None if speech is None else speech._operation_symbols
        if symbols is None or not symbols.numel():
            return none

        def named(table):
            if not table.numel():
                return none
            return symbols.to(local.device)[table.to(local.device)[local.clamp(0, table.numel() - 1)]]
        unary = named(self._parse_unary_operators)
        binary = named(self._parse_binary_operators)
        return torch.where(kind == 2, unary, torch.where(kind == 1, binary, none))

    def writes(self, name):
        """The stores the operator ``name`` may write (:data:`STORES`)."""
        canonical = self._canonical_op(name)
        row = self._operator_writes[self.rule_names.index(canonical)]
        return frozenset(store for store, held in zip(STORES, row.tolist()) if held)

    def get_extra_state(self):
        from IndependentComponents import _pack_state
        return _pack_state(self.rule_names)

    def set_extra_state(self, state):
        # The checkpoint's names address its flags below. The constructed
        # grammar owns the operator inventory of the running model.
        pass

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        names_key = prefix + '_extra_state'
        from IndependentComponents import _unpack_state
        order = _unpack_state(state_dict.get(names_key))
        if order is None:
            order = self._post_delimiter_rules
            state_dict[names_key] = order
        key = prefix + 'rule_available'
        saved = state_dict.get(key)
        if (torch.is_tensor(saved) and saved.ndim == 1 and len(saved) <= len(order)
                and (order != self.rule_names or len(saved) != len(self.rule_names))):
            flags = self.rule_available.clone()
            slots = {name: i for i, name in enumerate(self.rule_names)}
            for i, name in enumerate(order[:len(saved)]):
                if name in slots:
                    flags[slots[name]] = saved[i]
            state_dict[key] = flags
        # A checkpoint from before the tree's operators had their own flags.
        key = prefix + 'tree_available'
        saved = state_dict.get(key)
        if saved is None:
            state_dict[key] = self.tree_available.clone()
        elif saved.ndim == 1 and saved.numel() < self.tree_available.numel():
            # Tree controls are appended; the old prefix retains its learned flags.
            flags = self.tree_available.clone()
            flags[:saved.numel()] = saved
            state_dict[key] = flags
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)
        self.sync_enabled_tree_ops()

    def available_fragments(self):
        """``[K]`` bool: which fragment operators run, in their order."""
        ra = self.rule_available
        if torch.compiler.is_compiling():
            return ra.index_select(0, self._fragment_availability)
        base = ra._base if ra._base is not None else ra
        key = (id(base), getattr(base, '_version', None), ra.shape, ra.storage_offset(), ra.device)
        cached = self.__dict__.get('_avail_fragments_cache')
        if cached is not None and cached[0] == key:
            return cached[2]
        val = ra.index_select(0, self._fragment_availability)
        self.__dict__['_avail_fragments_cache'] = (key, base, val)
        return val

    def fragments_run(self):
        """Whether any fragment operator runs: a host read of the flags.
        Under a forward compiled whole it is whether the model holds any,
        and the flags mask them."""
        if not len(self._fragment_kinds):
            return False
        if torch.compiler.is_compiling():
            return True
        ra = self.rule_available
        if not ra.is_inference():
            base = ra._base if ra._base is not None else ra
            cached = self.__dict__.get('_fragments_run_cache')
            if (cached is not None and cached[0]() is base and cached[1] == base._version
                    and cached[2] == ra.shape and cached[3] == ra.storage_offset()):
                return cached[4]
            val = bool(self.available_fragments().any())
            self.__dict__['_fragments_run_cache'] = (
                _weakref(base), base._version, ra.shape, ra.storage_offset(), val)
            return val
        return bool(self.available_fragments().any())

    def make_available(self, name):
        """Raise one operator's running flag (the curriculum's step); an
        operator once running stays so."""
        canonical = self._canonical_op(name)
        self.rule_available[self.rule_names.index(canonical)] = True
        if canonical in self.TREE_OPERATORS:
            self.tree_available[self.TREE_OPERATORS.index(canonical)] = True
            self.sync_enabled_tree_ops()

    def sync_enabled_tree_ops(self):
        """Snapshot ``tree_available`` into a host frozenset for compiled-loop specialization."""
        if torch.compiler.is_compiling():
            return
        ta = self.tree_available
        flags = ta.tolist()
        self._enabled_tree_ops = frozenset(
            name for name, flag in zip(self.TREE_OPERATORS, flags) if flag)
        base = ta._base if ta._base is not None else ta
        self._enabled_tree_ops_key = (id(base), base._version, ta.shape, ta.storage_offset())

    def enabled_tree_operators(self):
        """Return enabled ``TREE_OPERATORS`` names without reading device flags inside compiled code."""
        cached = self.__dict__.get('_enabled_tree_ops')
        if torch.compiler.is_compiling():
            return cached if cached is not None else frozenset(self.TREE_OPERATORS)
        ta = self.tree_available
        base = ta._base if ta._base is not None else ta
        key = (id(base), base._version, ta.shape, ta.storage_offset())
        if cached is None or self.__dict__.get('_enabled_tree_ops_key') != key:
            self.sync_enabled_tree_ops()
        return self._enabled_tree_ops

    def tree_runs(self):
        """``[T]`` bool: which of the tree's operators (``TREE_OPERATORS``)
        the loop offers: those named in ``rulesAvailable`` or opened since
        (:meth:`make_available`). A view of the flags."""
        return self.tree_available

    def runs(self, name):
        """Whether the operator ``name`` runs: a 0-dim bool tensor, a view of
        its flag (no read to the host)."""
        return self.rule_available[self.rule_names.index(self._canonical_op(name))]

    def motor_output_enabled(self):
        """Whether the compose loop's ``act`` speaks for this curriculum."""
        return 'act' in self.enabled_tree_operators()

    def answers_once(self):
        """Whether a sentence's answer is one output (plan §9.12, §9.15): no
        generate rule and no thought operator runs, so there is no walk of
        several outputs and no ``act`` thought to choose. Then the answer
        is the conceptual field as it stands at ``done`` reversed once
        through the percept pyramid (:func:`Output.single_output`). A host
        read of the running flags; a forward compiled whole does not make
        it, and there the answer is made by the generate walk."""
        if torch.compiler.is_compiling():
            return False
        ra = self.rule_available
        if not ra.is_inference():
            base = ra._base if ra._base is not None else ra
            cached = self.__dict__.get('_answers_once_cache')
            if (cached is not None and cached[0]() is base and cached[1] == base._version
                    and cached[2] == ra.shape and cached[3] == ra.storage_offset()):
                return cached[4]
            val = not bool(ra.index_select(0, self._answer_operators).any())
            self.__dict__['_answers_once_cache'] = (
                _weakref(base), base._version, ra.shape, ra.storage_offset(), val)
            return val
        return not bool(ra.index_select(0, self._answer_operators).any())

    def available_rules(self, label):
        """``[R]`` bool: which of ``label``'s rules (``compose_binary``,
        ``compose_unary``, ``generate_binary``, ``generate_unary``, in that
        list's order) are available."""
        return self.rule_available.index_select(0, getattr(self, f'_{label}_availability'))

    @contextmanager
    def generation_scope(self):
        """Scope ordinary output dispatch to this model's declared catalogue.

        The model already scopes its mutable synthesis carriers. This host
        phase bit restores on errors and nested calls; compiled dispatch can
        guard its value without reading a process-global context variable.
        """
        previous = self._generation_active
        self._generation_active = True
        try:
            yield
        finally:
            self._generation_active = previous

    def resolve_generation_op(self, space_role, method):
        """Resolve a declared interface to its shared numerical host."""
        exact = self._generation_resolved.get((str(space_role), str(method)))
        if exact is not None:
            return exact
        # Structural aliases can share a host across roles; natural folds
        # have space-specific geometry and require the exact interface.
        if method not in SymbolSubSpace._NATURAL_FOLD_METHODS:
            matches = {id(op): op for (_role, name), op in self._generation_resolved.items()
                       if name == method}
            if len(matches) == 1:
                return next(iter(matches.values()))
        raise KeyError(f"undeclared or ambiguous generate operator: {space_role}:{method}")

    @staticmethod
    def _generate_rule_key(rule, arity, *, surface=True):
        """Stable action meaning, shared with a legacy compose counterpart."""
        import hashlib
        key = repr((rule.space_role, _dispatch_method_name_for_rule(rule),
                    arity, rule.width_min, rule.width_max))
        if getattr(rule, 'kernel_index', None) is not None:
            key += repr(('kernel', rule.kernel_index))
        # Definite/kind aliases share lower's numerical host, but express
        # different identity operations. Keep the established mint key for
        # old checkpoints; new semantic alternatives receive separate rows.
        mode = getattr(rule, 'determiner_mode', None)
        if mode in ('bind', 'kind'):
            key += repr(('referent', mode))
        name = getattr(rule, 'surface_name', None)
        if surface and name and name != _dispatch_method_name_for_rule(rule):
            key += repr(('operator', name))
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') >> 1

    @staticmethod
    def _legacy_generate_rule_key(rule, arity):
        """Action key used by checkpoints saved before pure query composition."""
        import hashlib
        key = repr((rule.space_role, _legacy_dispatch_method_name_for_rule(rule),
                    arity, rule.width_min, rule.width_max))
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') >> 1

    def migrate_generate_checkpoint(self, state, prefix, *, grammar_catalog=None):
        """A checkpoint whose generate walk had a linear layer of its own
        (``generate_policy``) loads without it: the walk's choices are rows
        of the one chooser, which keep their initial values. No row map."""
        for key in [key for key in state if key.startswith(prefix + "generate_policy.")]:
            state.pop(key)
        if self._generate_choices:
            state[prefix + "_generate_rule_keys"] = self._generate_rule_keys.detach().clone()
        return {}

    def generate_parameters(self):
        """The parameters only the generate walk's choices own: their rows of
        the one chooser and the projection of their features."""
        operations = getattr(self.language_layer, 'operation_layer', None)
        if operations is None or not self._generate_choices:
            return ()
        chooser = operations.chooser
        if getattr(chooser, 'use_sigma_pi', False):
            return (chooser.generate_embedding, *chooser.feature_projection.parameters())
        return (chooser.generate_embedding, chooser.feature_projection.weight)

    def generate_policy_logits(self, top, features=None):
        """``[B, R2 + R1 + 1]`` logits of the generate walk's choices (binary
        rules, unary rules, stop) on the walk's node ``top``, each a row of the
        one chooser (:meth:`OperationSelectionLayer.generate_logits`); zeros
        (stop) where the model has no walk."""
        B = int(top.shape[0])
        if not self._generate_choices:
            return top.new_zeros(B, 1)
        cw = self._generate_policy_width
        return self.language_layer.operation_layer.generate_logits(top[:, :cw], features)

    def choose_generate(self, logits, *, return_logits=False):
        """The choice of the generate policy's scores and, when needed, the scores."""
        if logits.shape[-1] == 1:
            choice = logits.argmax(dim=-1)  # A disabled output policy only has STOP.
            return (choice, logits) if return_logits else choice
        flags = tuple(operator_is_structural(op) for op in
                      (*self._generate_binary_ops, *self._generate_unary_ops)) + (True,)
        choice = structural_argmax(logits, flags)
        return (choice, logits) if return_logits else choice

    @property
    def language_layer(self):
        return self._language_layer_ref

    def _structural_context(self, *, phase, input_stream=None):
        """Get the owning SymbolSubSpace's structural context when present.

        This is used by the forced/replay path as well as the ordinary router:
        a recorded structural action remains a structural face, not a hidden
        legacy call that loses its owner-selected stream and capability view.
        Detached local harnesses deliberately return ``None`` and retain their
        tensor-only compatibility path.
        """
        owner = getattr(self._symbol_space, 'subspace', self._symbol_space)
        cache_name = ('_last_structural_compose_context'
                      if phase == 'compose'
                      else '_last_structural_generate_context')
        cached = getattr(owner, cache_name, None) if owner is not None else None
        if isinstance(cached, StructuralGrammarContext) and cached.phase == phase:
            return cached
        builder = getattr(owner, '_structural_grammar_context', None)
        if callable(builder):
            return builder(phase=phase, input_stream=input_stream)
        return None

    def _tree_layer(self, arity):
        return self.language_layer.operation_layer

    def verb_action(self):
        layer = self._tree_layer(2)
        for wrapped in (() if layer is None else layer.ops):
            op = getattr(wrapped, 'gl', wrapped)
            if op.rule_name == 'change':
                return getattr(op, 'meaning_action', None)
        return None

    def modifier_action(self):
        layer = self._tree_layer(2)
        for wrapped in (() if layer is None else layer.ops):
            op = getattr(wrapped, 'gl', wrapped)
            if op.rule_name == 'modifier':
                return getattr(op, 'meaning_action', None)
        return None

    def phrase_basis(self):
        layer = self._tree_layer(2)
        for wrapped in (() if layer is None else layer.ops):
            op = getattr(wrapped, 'gl', wrapped)
            if op.rule_name == 'verb':
                return getattr(op, 'meaning_basis', None)
        return None

    def temporal_verb(self, dim=None, *, reflections=None, verb_dim=None):
        """Return a solve-free ``HouseholderTemporalVerb`` for ``complete.grammar`` verb transitions."""
        cache = self.__dict__.setdefault('_temporal_verbs', {})
        width = int(dim or getattr(getattr(self._symbol_space, 'conceptualSpace', None), 'nDim', 0) or self._generate_policy_width or 1)
        if width not in cache:
            from MeaningKernels import HouseholderTemporalVerb
            n_ref = int(TheXMLConfig.space('ConceptualSpace', 'verbBasisReflections', default=8)
                        if reflections is None else reflections)
            dev = next(self.parameters()).device if any(True for _ in self.parameters()) else torch.device('cpu')
            mod = HouseholderTemporalVerb(width, reflections=max(2, n_ref), verb_dim=verb_dim).to(dev)
            cache[width] = mod
        return cache[width]

    def stage_verb_groups(self, resolver, words, like):
        """Freeze host assignments before composition; the loop reads tensors."""
        self._verb_group_table = self.verb_group_table(resolver, words, like)

    def verb_group_table(self, resolver, words, like):
        """Declared identities and lexical denotations share one assignment map."""
        action = self.verb_action()
        if action is None:
            return None
        assignments = action.groups.assignments
        entries = dict(assignments)
        for word in words.detach().flatten().unique().tolist():
            entries[int(word)] = assignments.get(resolver._event_symbol(int(word)), -1)
        return (torch.tensor(tuple(entries) or (-1,), device=like.device),
            torch.tensor(tuple(entries.values()) or (-1,), device=like.device))

    def choose_operation(self, state, row_gate, *, slots=1, op_prior=None,
                         sample=True,
                         allowance=None, rounds_left=None, reference_scope=None,
                         previous_unary=None, policy_grad=True, lesson_slot=None, occupation=None,
                         form_spans=None, case_state=None, closing=False, symbol_read=None, only_rule=None,
                         legality=False):
        """The shared compose layer reads the two newest stack chunks.
        ``only_rule``: the rule the loop's round took from the one menu (its
        kind and its place among its kind's rules, each ``[B]``; kind 0
        none), the one rule this choice may take. ``legality``: nothing is
        chosen or recorded; returned is ``[B, C + 1]`` bool, the rules this
        choice could take in each row (the binary rules and then the unary
        ones), which the loop's round offers, and last whether it could
        stop."""
        from Memory import STMChunks
        if legality and not torch.compiler.is_compiling():
            layer = self.language_layer.operation_layer
            state_tensors = tuple(t for i, t in enumerate(state)
                                  if (len(state) <= STMChunks.READ or i != STMChunks.READ) and torch.is_tensor(t))
            state_sig = tuple((id(t), getattr(t, '_version', None)) for t in state_tensors)
            raw_bank = self._reference_bank if reference_scope is not None else None
            bank_sig = (None if raw_bank is None else (
                id(raw_bank), id(raw_bank.values), getattr(raw_bank.values, '_version', None),
                id(raw_bank.query), getattr(raw_bank.query, '_version', None),
            ))
            binds = (any(getattr(rule, 'method_name', None) == 'bind' for rule in self._compose_binary_rules)
                     if reference_scope is not None else False)
            prep_key = (
                state_sig,
                id(reference_scope), None if reference_scope is None else getattr(reference_scope, '_version', None),
                id(previous_unary), None if previous_unary is None else getattr(previous_unary, '_version', None),
                bank_sig,
                binds,
            )
            cached = self.__dict__.get('_legality_prep_cache')
            if cached is not None and cached[0] == prep_key:
                window, window_depth, depth, references, prev_unary_g, swap_ready, typed_menu = cached[2]
                B = window.shape[0]
                limit = slots if torch.is_tensor(slots) and slots.device == window.device else torch.as_tensor(slots, device=window.device)
                stop_slots = torch.where(depth <= limit, window.shape[1], 0)
                out = layer.rule_legality(
                    window, depth=window_depth, slots=stop_slots,
                    allowance=slots if allowance is None else allowance,
                    rounds_left=rounds_left, load_depth=depth, closing=closing,
                    reference_data=references, previous_unary=prev_unary_g, swap_ready=swap_ready, typed_menu=typed_menu)
                gate = row_gate.reshape(B, 1).to(device=out.device, dtype=torch.bool)
                return torch.cat((out[:, :-1] & gate, out[:, -1:]), -1)
        original = state
        # Grammar reads each idea of STM as the whole intension it is.
        model = self._symbol_space.conceptualSpace._model
        chunks = state
        from OrderContract import tree_types
        order, category = tree_types(chunks)
        state, stack_idx = STMChunks.stack_view_with_indices(chunks, orders=order)
        buffer, depth = state[:2]
        B, K, D = buffer.shape
        n = min(2, K)
        window_depth = depth.clamp(0, n)
        source = (window_depth[:, None] - 1 - index_range(n, buffer.device)[None, :]).clamp_min(0)
        window_live = index_range(n, buffer.device)[None] < window_depth[:, None]
        window_active = window_live if legality else (window_live & row_gate.reshape(B, 1))
        from ReferenceContext import OrderReference
        from ChunkJournal import TIMELINE
        window_timelines = (torch.zeros_like(source, dtype=torch.bool) if reference_scope is None or reference_scope.shape[-1] <= TIMELINE
                            else reference_scope[..., TIMELINE].gather(1, source) > 0)
        window_ids = state[4].gather(1, source)
        window_orders = state[2].gather(1, source)
        denotations = tuple(OrderReference(window_ids[:, i], window_timelines[:, i]) for i in range(n))
        window = buffer.gather(1, source[..., None].expand(B, n, D))
        physical = stack_idx.gather(1, source)
        typed_menu = None
        if getattr(self, '_typed_orders', False):
            from OrderContract import menu
            categories = category.gather(1, physical.clamp_min(0))
            typed_menu = menu(self._binary_contracts, self._unary_contracts,
                              window_orders, categories, chunks[STMChunks.BLOCK_ENDS])
        _, window, held_refresh = STMChunks.refresh(chunks, physical, window_active, witness=True)
        # Native leaves carry their projection coefficient separately. A wide
        # cube value is a present working identity, not a unit direction:
        # its Euclidean length is not an activation probability.
        window_activations = None
        if not legality and len(state) >= 6:
            magnitudes = torch.where(state[4] >= 0, state[5].abs(), buffer.ne(0).any(-1).to(buffer))
            window_activations = magnitudes.gather(1, source)
        # STOP tests the whole sentence/STM depth, not the two-slot window.
        limit = slots if torch.is_tensor(slots) and slots.device == buffer.device else torch.as_tensor(slots, device=buffer.device)
        stop_slots = torch.where(depth <= limit, n, 0)
        # A STOP departure cannot improve already exact leaf read-back. This
        # uses the same primed bank as reconstruction and the leaves' source
        # identities, without cost evaluation, targets, or another random draw.
        stop_exact = None
        bank = None if legality else getattr(self, '_compose_primed_bank', None)
        if bank is not None:
            from SentenceUnderstanding import readback_scores
            bank_live = ~(bank.valid & bank.byte_valid.any(-1))
            exact = []
            for i in range(n):
                scores = readback_scores(window[:, i].detach(), bank.codes.detach(),
                    bank.weights.detach(), percept_width=bank.percept_width, meaning_start=bank.meaning_start)
                scores = scores.masked_fill(bank_live, -torch.inf)
                winner = scores.argmax(-1, keepdim=True)
                exact.append((window_ids[:, i] >= 0)
                    & (bank.rows.gather(1, winner).squeeze(1) == window_ids[:, i])
                    & (scores.gather(1, winner).squeeze(1) > 0))
            stop_exact = ((torch.stack(exact, -1) | ~window_live).all(-1)
                          & (depth > 0) & (depth <= n))
        references = None
        if reference_scope is not None:
            from ReferenceContext import prepare_operands
            # The bank's values and its query are read as they are held.
            raw_bank = reference_bank = self._reference_bank
            scopes = reference_scope[:,:,:2].gather(1, source[..., None].expand(B, n, 2))
            positions = depth[:, None] - 1 - source
            live_positions = depth[:, None] - 1 - index_range(K, buffer.device)[None]
            orders = torch.where(live_positions >= 0, state[2], -1)
            from ChunkJournal import SOURCE, LEAVES
            from ClauseScope import ClauseScope
            signable = interpretable = symbolizable = None
            word_sources = None
            if reference_scope.shape[-1] > LEAVES:
                word_sources = reference_scope[:,:,SOURCE].gather(1, source)
                leaf = word_sources < 0
                forced = getattr(self._reference_bank, 'forces_interpretation',
                    getattr(self._reference_bank, 'close_references', False) and
                    getattr(getattr(self._reference_bank, 'interpreter', None), 'mandatory', True))
                signable = ((leaf & forced) |
                            (scopes[..., 0].bitwise_and(ClauseScope.INTERPRETED_LEAF) != 0))
                # ``symbolize`` is above a word and ``interpret`` above a
                # ``symbolize``; until its ``interpret``, the word is a
                # literal to every other rule.
                flags = scopes[..., 0]
                symbolizable = (leaf & (not forced) & (flags.bitwise_and(
                    ClauseScope.SYMBOLIZED_LEAF | ClauseScope.INTERPRETED_LEAF) == 0))
                interpretable = (scopes[..., 0].bitwise_and(ClauseScope.SYMBOLIZED_LEAF) != 0) & (not forced)
                scopes = torch.stack((scopes[..., 0] | torch.where(symbolizable | interpretable,
                    ClauseScope.UNINTERPRETED_LEAF, 0), scopes[..., 1]), -1)
            binds = any(getattr(rule, 'method_name', None) == 'bind' for rule in self._compose_binary_rules)
            references = prepare_operands(window, scopes[..., 1], scopes[..., 0], positions,
                                          orders=window_orders,
                                          rules=self._compose_binary_rules, unary_rules=self._compose_unary_rules,
                                          bank=reference_bank,
                                          chunk_state=chunks, source=source, signable=signable,
                                          word_sources=word_sources, word_inputs=model.inputSpace if binds else None,
                                          word_interpreter=model._concept_owner().interpret if binds else None,
                                          interpretable=interpretable, symbolizable=symbolizable,
                                          meaning_blocks=any(getattr(getattr(op, 'gl', op), 'meaning_layout', None) is not None
                                              for op in self._tree_layer(2).ops),
                                          live=(buffer, reference_scope[..., 1], orders,
                                                reference_scope[..., 0].bitwise_and(1) != 0, live_positions,
                                                reference_scope[..., 0].bitwise_and(16) != 0),
                                          active=window_active)
        if legality:
            layer = self.language_layer.operation_layer
            prev_unary_g = None if previous_unary is None else previous_unary.gather(1, source)
            swap_ready = STMChunks.binary_roots(chunks).any(-1)
            if not torch.compiler.is_compiling():
                self.__dict__['_legality_prep_cache'] = (
                    prep_key,
                    (state_tensors, reference_scope, previous_unary, raw_bank),
                    (window, window_depth, depth, references, prev_unary_g, swap_ready, typed_menu),
                )
            out = layer.rule_legality(
                window,
                depth=window_depth,
                slots=stop_slots,
                allowance=slots if allowance is None else allowance,
                rounds_left=rounds_left,
                load_depth=depth,
                closing=closing,
                reference_data=references,
                previous_unary=prev_unary_g,
                swap_ready=swap_ready, typed_menu=typed_menu)
            gate = row_gate.reshape(B, 1).to(device=out.device, dtype=torch.bool)
            return torch.cat((out[:, :-1] & gate, out[:, -1:]), -1)
        structural_context = self._structural_context(phase='compose', input_stream=buffer)
        if structural_context is not None and case_state is not None:
            from dataclasses import replace
            import CaseFlow
            structural_context = replace(structural_context,
                case_view=CaseFlow.view(case_state, self._reference_bank.cases, source[:, 1:]))
        form_bank = getattr(self, '_form_wholes', None)
        if structural_context is not None and form_bank is not None and form_spans is not None:
            from dataclasses import replace
            spans = form_spans[..., 3:5].gather(1, source[..., None].expand(B, n, 2))
            whole = form_bank.read_presence(spans)
            pair_span = torch.stack((torch.minimum(spans[:, :-1, 0], spans[:, 1:, 0]),
                                     torch.maximum(spans[:, :-1, 1], spans[:, 1:, 1])), -1)
            form_context = {1: (*whole, (window_orders,)),
                            2: (*form_bank.read_presence(pair_span), (window_orders[:, :-1], window_orders[:, 1:])),
                            'references': {1: (OrderReference(window_ids, window_timelines),),
                                2: (OrderReference(window_ids[:, :-1], window_timelines[:, :-1]),
                                    OrderReference(window_ids[:, 1:], window_timelines[:, 1:]))}}
            structural_context = replace(structural_context, form_context=form_context)
        if structural_context is not None and reference_scope is not None and reference_scope.shape[-1] > 2:
            from dataclasses import replace
            from ChunkJournal import read_identity, OBJECT, VERB, LEAVES, TIMELINE
            stack = STMChunks.gather(reference_scope,source)
            right = stack[:,1:]
            obj = right[...,OBJECT]
            object_value, present, _ = read_identity(chunks,obj,torch.zeros_like(obj))
            from Generative import verb_groups
            groups = verb_groups(right[...,VERB], getattr(self,'_verb_group_table',None))
            structural_context = replace(structural_context,
                leaf_counts=(stack[:,:-1,LEAVES].clamp_min(1),stack[:,1:,LEAVES].clamp_min(1)),
                action_context=dict(object_value=object_value,object_present=present,group=groups))
        layer = self.language_layer.operation_layer
        if symbol_read is None:
            symbol_read = getattr(layer, '_symbol_expectation_read', None)
        content_activations = None
        if symbol_read is not None and symbol_read.strength > 0.:
            # Keep the raw presence/projection coefficient for identity operators
            # and the explicit gained coefficient for their consumer view.
            raw_activation = window.ne(0).any(-1).to(window) if window_activations is None else window_activations
            content_activations = raw_activation * symbol_read.gains(window, window_live,
                identities=window_ids, orders=window_orders)
        arguments = dict(depth=window_depth, slots=stop_slots, symbol_read=symbol_read, typed_menu=typed_menu,
            occupation=(None if occupation is None else occupation.gather(1,
                source[..., None].expand(B, n, occupation.shape[-1]))),
            active=row_gate.reshape(B), sample=sample,
            allowance=slots if allowance is None else allowance,
            rounds_left=rounds_left, load_depth=depth, closing=closing,
            stop_exact=stop_exact,
            operand_activations=window_activations,
            operand_content_activations=content_activations, operand_identities=state[4].gather(1, source),
            operand_orders=window_orders, policy_grad=policy_grad,
            previous_unary=(None if previous_unary is None else previous_unary.gather(1, source)),
            op_prior=op_prior, grammar_context=structural_context, reference_data=references,
            swap_ready=STMChunks.binary_roots(chunks).any(-1),
            only_rule=only_rule)
        from ReferenceContext import composition_orders
        arguments['candidate_orders'] = composition_orders(
            window_orders, denotations,
            self._compose_binary_rules, self._compose_unary_rules,
            references=references, bank=getattr(self, '_reference_bank', None), chunks=chunks)
        replay = getattr(self, '_kept_compose_actions', None)
        if replay is not None:
            slot = torch.as_tensor(lesson_slot, device=replay.device).expand(B).reshape(B, 1)
            arguments['replay_action'] = replay.gather(1, slot)[:, 0]
            arguments['sample'] = False
        _, _, route = layer(window, **arguments)
        if legality:
            return route['rule_legal']
        lesson = getattr(self, '_compose_lesson_states', None)
        if lesson is not None and replay is None:
            # Freeze the context used by this decision before another sentence
            # can replace the layer's implicit What context.
            lesson.record(lesson_slot, window,
                dict(arguments, what_ctx=getattr(layer, '_what_context', None)), route)
        position = (window_depth - 1 - route['position']).clamp_min(0)
        from ReferenceContext import menu_orders
        selected_order = state[2].gather(1, position[:, None]).squeeze(1)
        def selected_stamp(rules, operands, identities=()):
            stamps = menu_orders(rules, operands, identities)
            fallback = torch.stack(operands, -1)
            fallback = torch.where((fallback >= 0).all(-1), fallback.amax(-1), -1)
            table = torch.stack(stamps, -1) if stamps else fallback[:, None]
            return table.gather(1, route['op'].clamp(0, table.shape[1]-1)[:, None]).squeeze(1)
        binary_order = selected_stamp(getattr(self, '_compose_binary_rules', ()),
            (window_orders[:, 0], window_orders[:, min(1, n-1)]), denotations)
        unary_order = selected_stamp(getattr(self, '_compose_unary_rules', ()), (selected_order,))
        output_order = torch.where(route['kind'] == 1, binary_order, unary_order)
        if references is not None:
            interpreted = torch.zeros_like(route['valid'])
            for index, rule in enumerate(self._compose_unary_rules):
                if rule.method_name == 'interpret':
                    interpreted = (route['kind'] == 2) & (route['op'] == index)
            bank = self._reference_bank
            identity = route['refs'][:, 0]
            native_order = torch.full_like(output_order, -1)
            if bank.denoted_orders is not None and bank.ids.shape[1]:
                native_order = torch.where(bank.ids == identity[:, None], bank.denoted_orders, -1).amax(-1)
            if bank.types is not None:
                native_order = torch.maximum(native_order, torch.where(
                    bank.types.identities == identity[:, None, None], bank.types.orders, -1).flatten(1).amax(-1))
            output_order = torch.where(interpreted & (native_order >= 0), native_order, output_order)
        choice = LanguageOperationChoice(
            route['candidate'], route['kind'], position, route['op'],
            route['valid'] & (route['kind'] != 0), route['probability'],
            route['action'], route['valid'],
            torch.where(route['valid'],
                torch.log_softmax(torch.where(route['valid'][:, None],
                    route['logits'], torch.zeros_like(route['logits'])), -1)
                .gather(1, route['action'].clamp_min(0)[:, None]).squeeze(1), 0.),
            output_order, route.get('identity'))
        binding = route.get('bind',torch.zeros_like(choice.applied))
        # A bind's referent is a place of its menu (STMChunks.bind_menu): one
        # of what MTM reaches (PrependedSymbols.reachable: the identities it
        # holds, recent LTM, the words' concepts), else a named node of this
        # sentence's tree. The menu's bank differs from this one only in its
        # values.
        from PrependedSymbols import reachable
        _, held_ids, held_orders, held_timelines = reachable(
            getattr(model, 'inputSpace', None), getattr(self, '_reference_bank', None), state[0])
        P = held_ids.shape[1]
        bound_place = route.get('chunk', torch.full_like(position, -1))
        bound_chunk = torch.where(bound_place >= P, bound_place - P, -1)
        in_tree = (STMChunks.gather(table, bound_chunk.clamp_min(0)[:, None])[:, 0]
                   for table in (chunks[STMChunks.IDENTITY], STMChunks.orders(chunks), chunks[STMChunks.TIMELINE]))
        def held(table, tree):
            told = (table.gather(1, bound_place.clamp(0, P-1)[:, None])[:, 0] if P
                    else torch.full_like(bound_place, -1))
            return torch.where(bound_chunk >= 0, tree, torch.where(bound_place >= 0, told, -1))
        tree_identity, tree_order, tree_timeline = in_tree
        bound_order = torch.where(bound_place >= 0, held(held_orders, tree_order), state[2][:, 0])
        choice = choice._replace(position=torch.where(binding,0,choice.position),
            order=torch.where(binding,bound_order,choice.order),
            stack_arity=torch.where(binding,1,2), chunk=bound_chunk,
            reference_witness=(None if 'resolved' not in route else
                torch.cat((route['resolved'].long(), route['requested_orders']), -1)))
        operand_position = route['position'].clamp(0,n-1)
        first = held_refresh.gather(1,operand_position[:,None,None].expand(B,1,3))[:,0]
        second = held_refresh.gather(1,(operand_position+1).clamp_max(n-1)[:,None,None].expand(B,1,3))[:,0]
        first = torch.where(binding[:,None],held_refresh[:,-1],first)
        second = torch.where(((choice.kind == 1) & ~binding)[:,None],second,-1)
        # A swap's position is the trace column of the binary rule that made
        # the node it swaps (its head names that column's pair record:
        # STMParse.apply), so that the reading replays it (ReadingIndex).
        from Memory import RELATION
        swapped = STMChunks.swap_node(chunks, choice.candidate)
        if any(self.language_layer.operation_layer.pair_rewrites):
            from TreeEvaluation import swapped_root_value
            root = torch.where((choice.kind == 3) & choice.applied, swapped, -1)
            choice = choice._replace(swapped_value=swapped_root_value(self, original, root), swapped_node=swapped)
        made = STMChunks.gather(chunks[STMChunks.HEADS], swapped.clamp_min(0)[:, None])[:, 0]
        made_column = torch.where((swapped >= 0) & (made[:, 0] == RELATION), (made[:, 1] - 1).div(2, rounding_mode='floor'), -1)
        choice = choice._replace(position=torch.where(choice.kind == 3, made_column, choice.position))
        bind_read = torch.stack((bound_chunk,held(held_ids,tree_identity),held(held_timelines,tree_timeline)),-1)
        choice = choice._replace(held_refresh=torch.stack((first,second),1),
            held_bind=torch.where((binding & (bound_place >= 0))[:,None],bind_read,-1))
        if reference_scope is not None and reference_scope.shape[-1] > 2:
            # Keep the attempted action and its probability for credit. Only
            # a well-typed reduction can change the stack or write a clause.
            choice = self.clause_scope.check_sentence(reference_scope, choice)
            choice = self.chunk_journal.choice(reference_scope,choice)
        # Column zero of the journal's rule tables is each rule's head role.
        bheads, uheads = self.chunk_journal.binary[:, 0], self.chunk_journal.unary[:, 0]
        choice = choice._replace(head_role=torch.where(choice.kind == 1,
            bheads[choice.local_op.clamp(0,len(bheads)-1)], uheads[choice.local_op.clamp(0,len(uheads)-1)]))
        # A stand-in for the language space that names no operators names none.
        named = getattr(self, 'operator_concept', None)
        if callable(named):
            choice = choice._replace(operator=named(choice.kind, choice.local_op))
        if typed_menu is not None:
            binary, unary = self._binary_contracts, self._unary_contracts
            ids = torch.where(choice.kind == 1,
                binary[choice.local_op.clamp(0, len(binary)-1)], unary[choice.local_op.clamp(0, len(unary)-1)])
            seat = torch.full_like(ids, -1)
            if references is not None:
                from OrderContract import rule_id
                reference = torch.where(binding, bind_read[:, 1], route['refs'][:, 0])
                bank = self._reference_bank
                if bank.concept_rows is not None and bank.ids.shape[1]:
                    current = torch.where(bank.ids == reference[:, None], bank.concept_rows, -1).amax(-1)
                    seat = torch.where(binding | (ids == rule_id('interpret')), current, -1)
                local = chunks[STMChunks.ROWS].gather(1, bound_chunk.clamp_min(0)[:, None])[:, 0]
                seat = torch.where(binding & (bound_chunk >= 0), local, seat)
            choice = choice._replace(rule_id=ids, referent_row=seat)
        start = model.symbolSpace.ltm_store.when_start
        if start is not None:
            newest, older = STMChunks.at(original, 0), STMChunks.at(original, 1)
            chosen = STMChunks.at(original, choice.position)
            binary = (choice.kind == 1) & (choice.stack_arity == 2)
            target = torch.where(binary, torch.where(choice.head_role == 2, newest, older),
                torch.where((choice.kind == 1) & (choice.stack_arity == 1), newest, chosen))
            band = STMChunks.gather(original[STMChunks.WHEN], target.clamp_min(0)[:, None])[:, 0]
            candidate = torch.cat((choice.candidate[..., :start], band,
                                   choice.candidate[..., start+4:]), -1)
            choice = choice._replace(candidate=candidate)
        if structural_context is not None and structural_context.action_context is not None:
            # Keep the exact context consumed by the selected forward face.
            # A later identity refresh or group assignment cannot replace it.
            context = structural_context.action_context
            selected = route['position'].clamp(0, context['group'].shape[1]-1)
            batch = index_range(B, buffer.device)
            choice = choice._replace(action_context={name: value[batch, selected].clone()
                for name, value in context.items()})
        if reference_scope is None:
            return choice
        return choice, route['refs'], route['relations'], route['operands']

    @staticmethod
    def push_unary_history(history, active):
        """Move each slot's last unary with the newest-first STM push."""
        pushed = torch.cat((torch.full_like(history[:, :1], -1), history[:, :-1]), 1)
        return torch.where(active.reshape(-1, 1), pushed, history)

    @staticmethod
    def update_unary_history(history, choice):
        """A binary result has no last unary; an untouched slot keeps its own."""
        import UnaryHistory
        binary = choice.applied & (choice.kind == 1)
        if choice.stack_arity is not None:
            binary &= choice.stack_arity == 2
        folded = torch.cat((torch.full_like(history[:, :1], -1), history[:, 2:],
                            torch.full_like(history[:, :1], -1)), 1)[:, :history.shape[1]]
        history = torch.where(binary[:, None], folded, history)
        transpose = choice.applied & (choice.kind == 3)
        swapped = torch.cat((history[:, :2].flip(1), history[:, 2:]), 1)
        history = torch.where(transpose[:,None] & (torch.arange(history.shape[1], device=history.device)[None] < 2),
            UnaryHistory.transposed(swapped), history)
        unary = choice.applied & (choice.kind == 2)
        position = torch.arange(history.shape[1], device=history.device)[None]
        return torch.where(unary[:, None] & (position == choice.position[:, None]),
                           UnaryHistory.applied(history, choice.local_op[:, None]), history)


    @torch.compiler.disable
    def resolve_lexical_references(self, owner, word_rows, concept_ids, actions, *, leaf_orders=None, admit=True,
                                   interpreted=None, omit_empty=False):
        """Resolve the selected grammar's reference orders at capture time.

        Each operand's stamp and operation supply the order, never its name.
        Existing associations are resolved first; an unassociated word can
        acquire testimony through interpret. Ambiguous associations stay unknown.
        """
        if owner is None or not callable(getattr(owner, 'resolve_word_concept', None)):
            return (None, None) if omit_empty else (concept_ids.clone(), torch.full_like(concept_ids, -1))
        from ReferenceContext import reference_requests
        if leaf_orders is None:
            leaf_orders = concept_ids.new_tensor([
                owner._concept_source_order(int(identity)) for identity in concept_ids])
        selected_requests = reference_requests(self, actions, leaf_orders=leaf_orders)
        if omit_empty and not selected_requests:
            return None, None
        refs = concept_ids.clone()
        orders = torch.full_like(refs, -1)
        recorded = False
        for leaf, (order, mode) in selected_requests.items():
            if interpreted is not None and not interpreted[leaf]:
                continue
            if order < 0:
                continue
            if order == 1 and mode != 'particular':
                # The token's identity is its location. Its derivation still
                # names the admitted kind; lowering changes order, not that
                # source reference. The close resolves the separate request.
                orders[leaf] = order
                recorded = True
                continue
            surface = owner.word_surface_for_row(int(word_rows[leaf]))
            if surface is None or not owner.word_concepts(surface):
                continue
            word_id = owner.definitions.word(form=surface)
            cid = owner.resolve_word_concept(surface, order=order, previous=int(refs[leaf]))
            associated = [identity for identity in owner.word_concepts(surface)
                          if owner._concept_source_order(identity) == order]
            if admit and cid is None and not associated and word_id is not None and order > 0:
                cid = owner.interpret.forward(word_id, order=order)
            # A trial can request a new symbolization order but may not mint
            # it. Its singleton has the source's point; retain that source
            # address until the winning host closing admits the new identity.
            if order == 0 and cid is None:
                # A word with no object stands for itself in both trials and
                # admission. An ambiguous reading stays unknown in both.
                objects = set(associated) - owner._word_definition_ids()
                refs[leaf] = -1 if objects else int(concept_ids[leaf])
            else:
                # Unavailable interpretations keep their source until one
                # exists; ambiguity stays open in both trial and admission.
                refs[leaf] = ((-1 if associated else int(concept_ids[leaf]))
                              if cid is None else cid)
            resolved_order = order if cid is None else owner._concept_source_order(cid)
            orders[leaf] = resolved_order
            recorded |= resolved_order >= 0
        return (None, None) if omit_empty and not recorded else (refs, orders)

    def program_meaning(self, entry, registry):
        """Recover one selected meaning from its owned compose program.

        A folded root is deliberately insufficient here: lossy compose faces
        such as ``part`` and ``whole`` erase one operand.  The answer program
        retains the actual signed leaf tensors and native *addresses* beside
        that root, so this host-boundary adapter rebuilds the canonical
        ``[NP1, VP, NP2]`` meaning without treating a row, concept ID, or word
        surface as semantic payload.  It only forms structure; it never calls
        ``registry.execute`` or writes memory.

        The adapter accepts a completed structural relation, an
        unreduced lexical ``[NP1, VP, NP2]`` whose middle leaf is an already
        registered native VP and whose frozen grammar-form provenance resolves
        any shared-VP converse, or a direct-leaf unary form whose declared
        operand is one full-width concept. Declared ``not``/``non`` wrappers
        carry polarity. Nested operands retain complete child meanings with
        local constituent references. The existing occurrence owner binds those
        references at the completed observation/thought boundary; pure recovery
        performs no durable write. A bare leaf cannot invent a description.
        """
        if not (hasattr(registry, "form") and entry is not None):
            return None
        actions = getattr(entry, "actions", None)
        leaves = getattr(entry, "leaves", None)
        concept_ids = getattr(entry, "concept_ids", None)
        if not (torch.is_tensor(actions) and torch.is_tensor(leaves)
                and torch.is_tensor(concept_ids)
                and actions.ndim == 2 and actions.shape[1] >= 3
                and leaves.ndim == 2 and concept_ids.ndim == 1
                and int(concept_ids.numel()) == int(leaves.shape[0])):
            return None
        # Action and address metadata are structural, so the boundary may
        # read their bounded host values.  Leaf payloads remain live tensors.
        action_rows = actions.detach().to("cpu").tolist()
        references = getattr(entry, 'reference_ids', None)
        references = concept_ids if references is None else references
        native_ids = references.detach().to("cpu").tolist()
        supplied_values = getattr(entry, 'reference_values', None) is not None
        if supplied_values:
            leaves = entry.reference_values
        elif bool((references != concept_ids).any()):
            values = list(leaves.unbind(0))
            store_reader = getattr(getattr(registry, 'space', None), '_closed_clause_store', None)
            store = store_reader() if callable(store_reader) else None
            for i in (references != concept_ids).nonzero().reshape(-1).tolist():
                identity = int(native_ids[i])
                if identity not in (-1, 0):
                    if store is not None and store.location(identity) is not None:
                        point = store.point_of_row(identity)
                        if point is None:
                            # A relative clause has no concept point. Its
                            # reference remains available to clause recovery;
                            # this concept-operand adapter cannot form it.
                            return None
                    else:
                        point = registry._payload(('sym', identity))
                    values[i] = point.to(leaves)
            leaves = torch.stack(values)
            supplied_values = True
        lexical_forms = getattr(entry, "lexical_forms", None)
        if lexical_forms is None:
            lexical_forms = (None,) * len(native_ids)
        else:
            try:
                lexical_forms = tuple(lexical_forms)
            except TypeError:
                return None
            if len(lexical_forms) != len(native_ids):
                return None
        stack = []
        for row in action_rows:
            kind, local, word = (int(row[0]), int(row[1]), int(row[2]))
            if kind < 0:                       # terminal action padding
                break
            if kind == 0:
                if not 0 <= word < int(leaves.shape[0]):
                    return None
                stack.append(("leaf", word))
                continue
            if kind == 3:
                if len(stack) < 2:
                    return None
                stack[-2:] = reversed(stack[-2:])
                continue
            if kind == 1:
                if 0 <= local < len(self._compose_binary_rules) and self._compose_binary_rules[local].method_name == 'bind':
                    if not stack:
                        return None
                    stack[-1] = ('unary',self._compose_binary_rules[local],stack[-1])
                    continue
                if not 0 <= local < len(self._compose_binary_rules) or len(stack) < 2:
                    return None
                # STM/derivation order is older-left, newer-right.
                right, left = stack.pop(), stack.pop()
                stack.append(("binary", self._compose_binary_rules[local], left, right))
                continue
            if kind == 2:
                if not 0 <= local < len(self._compose_unary_rules) or not stack:
                    return None
                position = len(stack)-1-max(0,word)
                stack[position] = ("unary", self._compose_unary_rules[local], stack[position])
                continue
            return None
        def relation(face, left_index, right_index, *, polarity,
                     expected_vp=None):
            """Recover one direct-leaf relation through its grammar form.

            ``face`` remains grammar metadata.  Native addresses select the
            registered VP and retain provenance, while only the two selected
            leaf tensors supply live semantic operand values.  The optional
            VP check is what makes an unreduced lexical middle word a native
            grammar identity rather than a token-name or numeric shortcut.
            """
            if not (0 <= left_index < len(native_ids)
                    and 0 <= right_index < len(native_ids)):
                return None
            left_id, right_id = (
                int(native_ids[left_index]), int(native_ids[right_index]))
            if left_id in (-1, 0) or right_id in (-1, 0):
                return None
            left_ref, right_ref = ("sym", left_id), ("sym", right_id)
            operation_form = getattr(registry, "operation_form", None)
            if not callable(operation_form):
                # Program recovery is a thought-grammar operation: it may
                # not reconstruct a question through the retired query alias
                # table.
                return None
            try:
                operation, form = operation_form(face)
            except ValueError:
                return None
            if len(operation.operand_roles) != 2:
                return None
            try:
                if not supplied_values:
                    canonical = registry.form(
                        face, left_ref, right_ref, polarity=polarity)
                else:
                    supplied = {'argin1': (leaves[left_index], left_ref),
                                'argin2': (leaves[right_index], right_ref)}
                    source = ConceptualMeaning.from_payload(leaves[left_index][None],
                        depth=1, layout='infix', polarity=polarity)
                    canonical = registry._form_candidate(operation,
                        registry.descriptors[operation.semantic_id],
                        dict(zip(operation.operand_roles, (supplied[role] for role in form.permutation))),
                        source=source)
            except RuntimeError:
                # A deliberately small ConceptualSpace may retain the
                # structural family while lacking room to reserve every native
                # thought VP.  That face is structural-only for this model; it
                # must not turn a normal answer boundary into a lazy allocation
                # or a crash.
                if operation.semantic_id in getattr(
                        registry, 'unavailable_operation_ids', ()):
                    return None
                raise
            if not isinstance(canonical, ConceptualMeaning):
                raise TypeError(
                    "grammatical thought registry returned no conceptual meaning")
            if expected_vp is not None and canonical.role_refs[1] != expected_vp:
                return None
            surface_values = {"argin1": leaves[left_index], "argin2": leaves[right_index]}
            source_by_canonical_role = dict(zip(
                operation.operand_roles, form.permutation))
            live_by_role = {
                role: surface_values[source_by_canonical_role[role]]
                for role in operation.operand_roles}
            canonical_roles = tuple(operation.operand_roles)
            live_operands = tuple(live_by_role[role] for role in canonical_roles)
            if any(value.shape != canonical.roles[0].shape for value in live_operands):
                return None
            roles = list(canonical.roles.unbind(0))
            for role, value in live_by_role.items():
                if role == "argin1":
                    roles[0] = value
                elif role == "argin2":
                    roles[2] = value
                else:
                    return None
            return ConceptualMeaning(
                torch.stack(roles), canonical.role_mask,
                polarity=canonical.polarity, role_refs=canonical.role_refs,
                bindings=canonical.bindings, scope=canonical.scope)

        def unary_concept_operation(face, operand_index, *, polarity):
            """Recover a direct-leaf unary operation with a concept operand.

            A selected unary form such as ``quantize`` has no physical middle
            VP word: its VP is the registry's one native grammar binding.
            The completed program nevertheless owns the actual signed operand
            leaf, which must remain the value supplied to the selected meaning
            and its policy path.  Description/reference unary forms stay
            deliberately unavailable here: their argument must be an existing
            owned occurrence, and an action tree alone cannot manufacture one.
            """
            if not 0 <= operand_index < int(leaves.shape[0]):
                return None
            operation_form = getattr(registry, "operation_form", None)
            if not callable(operation_form):
                return None
            try:
                operation, form = operation_form(face)
            except ValueError:
                return None
            if (len(operation.operand_roles) != 1
                    or len(getattr(form, "operand_roles", ())) != 1
                    or tuple(getattr(form, "permutation", ()))
                    != tuple(operation.operand_roles)):
                return None
            descriptor = getattr(registry, "descriptors", {}).get(
                operation.semantic_id)
            # Only a direct full-width concept can be recovered from one
            # leaf. A description/reference operation must wait for its real
            # occurrence owner instead of treating a concept ID as one.
            if (descriptor is None
                    or tuple(getattr(descriptor, "argument_kinds", ()))
                    != ("concept",)):
                return None
            try:
                canonical = registry.form(
                    face, leaves[operand_index], polarity=polarity)
            except RuntimeError:
                if operation.semantic_id in getattr(
                        registry, "unavailable_operation_ids", ()):
                    return None
                raise
            if not isinstance(canonical, ConceptualMeaning):
                raise TypeError(
                    "grammatical thought registry returned no conceptual meaning")
            # Validate the fully formed result too, in particular rejecting
            # a non-truth unary operation under an outer negation before the
            # controller could open an unexecutable episode.
            signature_for = getattr(registry, "signature_for", None)
            if not callable(signature_for):
                return None
            try:
                signature = signature_for(ConceptualMeaning(
                    canonical.roles, canonical.role_mask,
                    **canonical.metadata()))
            except (RuntimeError, ValueError):
                return None
            if tuple(getattr(signature, "argument_kinds", ())) != ("concept",):
                return None
            role = operation.operand_roles[0]
            slot = {"argin1": 0, "argin2": 2}.get(role)
            if slot is None or not canonical.role_mask_flags()[slot]:
                return None
            roles = list(canonical.roles.unbind(0))
            roles[slot] = leaves[operand_index]
            return ConceptualMeaning(
                torch.stack(roles), canonical.role_mask,
                polarity=canonical.polarity, role_refs=canonical.role_refs,
                bindings=canonical.bindings, scope=canonical.scope)

        if len(stack) == 3 and all(node[0] == "leaf" for node in stack):
            # A relative sentence can arrive as its native lexical infix
            # roles without a lossy binary fold.  The middle leaf must name a
            # registry-owned VP; arbitrary symbol IDs are not grammar aliases.
            left, middle, right = (int(node[1]) for node in stack)
            if not 0 <= middle < len(native_ids):
                return None
            vp_id = int(native_ids[middle])
            if vp_id <= 0:
                return None
            vp_ref = ("sym", vp_id)
            signature_for = getattr(registry, "signature_for", None)
            if not callable(signature_for):
                return None
            if not (0 <= left < len(native_ids) and 0 <= right < len(native_ids)):
                return None
            try:
                probe = ConceptualMeaning(
                    torch.stack((leaves[left], leaves[middle], leaves[right])),
                    (True, True, True),
                    role_refs=(("sym", int(native_ids[left])), vp_ref,
                               ("sym", int(native_ids[right]))))
                operation = signature_for(probe).operation
            except (RuntimeError, ValueError):
                return None
            form_id = lexical_forms[middle]
            if form_id is None:
                # A canonical VP may serve multiple grammar-spelled forms
                # (``part`` and its converse ``whole``).  Older captures have
                # no form provenance, so only an unambiguous family remains
                # safe; choosing declaration order would silently reverse
                # operands for a lexical converse.
                forms = tuple(getattr(operation, "forms", ()) or ())
                if len(forms) != 1:
                    return None
                form_id = forms[0].structural_id
            if not isinstance(form_id, str):
                return None
            form_lookup = getattr(registry, "operation_form", None)
            if not callable(form_lookup):
                return None
            try:
                form_operation, _form = form_lookup(form_id)
            except ValueError:
                return None
            if form_operation.semantic_id != operation.semantic_id:
                return None
            return relation(
                form_id, left, right,
                polarity=True, expected_vp=vp_ref)

        if len(stack) != 1:
            return None

        def semantic_tree(node):
            # Only a SELECTED surface rule licenses this projection. There is
            # no word list and no guessed head of lift/lower/verb/negation.
            # Keeping the entire right subtree preserves nested descriptions,
            # mode and scope instead of reducing every phrase to a noun index.
            # A legal configured sentence can make a left-deep tree longer
            # than Python's recursion limit. Preserve the same projection in
            # postorder without imposing another sentence-length bound.
            pending, projected = [(node, False)], []
            while pending:
                current, visited = pending.pop()
                kind = current[0]
                if kind == "leaf":
                    projected.append(current)
                elif kind == "binary" and getattr(current[1], 'head_role', 0) and getattr(current[1], 'clause_form', None) != 'VP':
                    pending.append((current[1 + current[1].head_role], False))
                elif visited:
                    if kind == "unary":
                        projected.append((kind, current[1], projected.pop()))
                    else:
                        right, left = projected.pop(), projected.pop()
                        projected.append((kind, current[1], left, right))
                else:
                    pending.append((current, True))
                    pending.extend((child, False) for child in reversed(current[2:]))
            return projected[0]

        def recover(node, level=0):
            if level > 64 or node[0] == "leaf":
                return None
            name = getattr(node[1], "method_name", None)
            if node[0] == "unary":
                child = recover(node[2], level + 1)
                polarity_effect = getattr(node[1], 'polarity_effect', None)
                if polarity_effect == 'exclude':
                    # Only closing owns the expressed evidence pole. A request
                    # adapter must not turn withdrawal into opposite truth.
                    return None
                if child is not None and (polarity_effect == 'invert' or name == 'ask'):
                    return replace(child, polarity=not child.polarity) if polarity_effect == 'invert' else child
                if node[2][0] == "leaf":
                    return unary_concept_operation(
                        name, int(node[2][1]), polarity=True)
                operands = (child,)
            else:
                if node[2][0] == node[3][0] == "leaf":
                    return relation(name, int(node[2][1]), int(node[3][1]),
                                    polarity=True)
                operands = tuple(
                    int(item[1]) if item[0] == "leaf" else recover(item, level + 1)
                    for item in node[2:])
            if any(item is None for item in operands):
                return None
            try:
                operation, form = registry.operation_form(name)
                descriptor = registry.descriptors[operation.semantic_id]
                vp = registry._reference((descriptor.domain, operation.semantic_id))
                vp_value = registry._payload(vp)
            except (KeyError, ValueError, RuntimeError):
                return None
            if len(operation.operand_roles) != len(operands):
                return None
            supplied = dict(zip(form.operand_roles, operands))
            sources = dict(zip(operation.operand_roles, form.permutation))
            values = [torch.zeros_like(vp_value), vp_value, torch.zeros_like(vp_value)]
            refs = [None, vp, None]
            children = []
            for role, kind in zip(operation.operand_roles, descriptor.argument_kinds):
                item = supplied[sources[role]]
                slot = {"argin1": 0, "argin2": 2}[role]
                if isinstance(item, ConceptualMeaning):
                    # The same bounded illumination summary as registry.form.
                    # The complete child, never this summary, owns its meaning.
                    values[slot] = item.roles.sum(0) / item.role_mask.sum().sqrt()
                    refs[slot] = ("constituent", len(children))
                    children.append(item)
                else:
                    if kind == "description" or native_ids[item] in (-1, 0):
                        return None
                    values[slot] = leaves[item]
                    refs[slot] = ("sym", int(native_ids[item]))
            result = ConceptualMeaning(
                torch.stack(values),
                ("argin1" in operation.operand_roles, True, "argin2" in operation.operand_roles),
                role_refs=tuple(refs), constituents=tuple(children))
            return result

        return recover(semantic_tree(stack[0]))





    # -- functional reverses (compiled reverse-loops plan, contract 2) ------
    #
    # The tied inverses of the reduce ops as fixed-shape tensor steps, so a
    # bounded ``torch.while_loop`` can replay a recorded derivation backward.
    # Only selected recorded operators execute. ``lift``/``lower`` reverse through their own
    # ``generate`` (the balanced split, tied to the compose weights),
    # ``chunk``/``sum`` through the residual against a retained constituent,
    # ``not``/``non`` through themselves. Lossy folds use a bounded, masked
    # compose-candidate search; a missing inverse reports unavailability.

    def reverse_binary_step(self, parent, op_local, valid, reference=None,
                            inverses=None, reference_side="right", ops=None,
                            basis=None, basis_valid=None, candidate_limit=16,
                            basis_priming=None, return_status=False, *, free=False,
                            left_basis=None, right_basis=None, case_bank=None,
                            left_valid=None, right_valid=None, whole_bank=None,action_candidates=None):
        """``(left, right)`` ``[B, D]`` of one recorded binary fold.

        ``parent`` is the folded slot; ``op_local`` ``[B]`` the recorded
        local op index; ``valid`` ``[B]`` whether the step happened on the
        row (an invalid row returns ``(parent, parent)``); ``reference``
        ``[B, D]`` (optional) the retained constituent reference of the
        newest operand (the dictionary row the word was pushed with), used
        by the residual reverses; ``inverses`` optional precomputed inverse matrices
        (computed here otherwise).
        """
        if ops is None:
            binary = self._tree_layer(2)
            if binary is None:
                raise RuntimeError("LanguageSpace requires a CS binary tree layer")
            ops = list(binary.ops)
        if not ops:
            return (parent, parent, valid.to(torch.bool)) if return_status else (parent, parent)
        if torch.compiler.is_compiling():
            # Concept width is a model setting, unlike the sentence length.
            # A symbolic width gives cond a Max(1, 2*D) stride for batch 1,
            # which its branch metadata merger cannot represent.
            torch._dynamo.mark_static(parent, -1)
        B, D = int(parent.shape[0]), int(parent.shape[-1])
        has_reference = torch.is_tensor(reference)
        ref = reference.detach() if has_reference else torch.zeros_like(parent)
        basis = basis if torch.is_tensor(basis) else None
        if isinstance(reference_side, tuple):
            right_side, known = reference_side
        else:
            right_side = torch.full_like(valid, reference_side == "right", dtype=torch.bool)
            known = torch.full_like(valid, has_reference, dtype=torch.bool)
        sides = torch.stack((right_side.reshape(B), known.reshape(B)), dim=1)
        operands = torch.stack((parent, ref), dim=1)
        raw_local = op_local.reshape(B)
        local = raw_local.clamp(0, len(ops) - 1)
        live = valid.reshape(B).to(torch.bool) & (raw_local >= 0) & (raw_local < len(ops))
        # A third plane carries availability through cond with the same
        # independent contiguous storage as the two children.
        result = torch.stack((parent, parent, torch.ones_like(parent)), dim=1)
        compiling = torch.compiler.is_compiling()
        indices = (range(len(ops)) if compiling else
                   sorted(set(local[live].detach().cpu().tolist())))
        for index in indices:
            op = ops[index]
            W_inv = inverses[index] if inverses is not None else None
            selected = live & (local == index)

            def apply(values, side, row_mask):
                # Mask before nonlinear/inverse work: a zero downstream
                # gradient does not rescue 0*NaN from an inactive row.
                values = torch.where(row_mask[:, None, None], values, torch.zeros_like(values))
                side = side & row_mask[:, None]
                candidate_valid = (basis_valid & row_mask[:, None]
                                   if basis_valid is not None else None)
                a, b, available = self._reverse_of_binary_op(
                    op, values[:, 0], values[:, 1] if has_reference else None,
                    W_inv, (side[:, 0], side[:, 1]), basis, candidate_valid,
                    candidate_limit, basis_priming=basis_priming, free=free,
                    left_basis=left_basis, right_basis=right_basis, case_bank=case_bank,
                    left_valid=left_valid, right_valid=right_valid, whole_bank=whole_bank,
                    action_candidates=action_candidates)
                return torch.stack((a, b, available[:, None].expand_as(a).to(a.dtype)), dim=1)

            if compiling:
                pair = torch.cond(
                    selected.any(), apply,
                    lambda values, side, row_mask: torch.stack(
                        (values[:, 0], values[:, 0], torch.ones_like(values[:, 0])), dim=1),
                    (operands, sides, selected))
            else:
                pair = apply(operands, sides, selected)
            result = torch.where(selected[:, None, None], pair, result)
        if return_status:
            unavailable = valid.reshape(B).bool() & (~live | (result[:, 2, 0] < .5))
            return result[:, 0], result[:, 1], unavailable
        return result[:, 0], result[:, 1]

    def _reverse_of_binary_op(self, op, parent, reference, W_inv=None,
                              reference_side="right", basis=None, basis_valid=None,
                              candidate_limit=16, *, basis_priming=None, free=False,
                              left_basis=None, right_basis=None, case_bank=None,
                              left_valid=None, right_valid=None, whole_bank=None,action_candidates=None):
        op = getattr(op, "gl", op)          # the reducer wraps grammar layers
        if hasattr(op, 'content_operand'):
            parent = op.content_operand(parent)
            reference = None if reference is None else op.content_operand(reference)
            basis = None if basis is None else op.content_operand(basis)
            left_basis = None if left_basis is None else op.content_operand(left_basis)
            right_basis = None if right_basis is None else op.content_operand(right_basis)
        sigma = getattr(op, "_sigma", None)
        pi = getattr(op, "_pi", None)
        inverse = getattr(op, "inverse_kind", None)
        B = parent.shape[0]
        yes = torch.ones(B, dtype=torch.bool, device=parent.device)
        on_right, known = reference_side
        ref = reference if reference is not None else torch.zeros_like(parent)

        if getattr(op, 'meaning_layout', None) is not None and parent.shape[-1] == op.meaning_layout[1]:
            # The old form-side inverse cannot invert a meaning-side map.
            if basis is None and left_basis is None and right_basis is None:
                has_kernel = getattr(op, 'meaning_kernel', None) is not None
                has_action = getattr(op, 'meaning_action', None) is not None
                has_basis = getattr(op, 'meaning_basis', None) is not None
                if (reference is not None and not callable(getattr(op, 'compose_case_meaning', None))
                        and (has_kernel or has_action or has_basis or op.meaning_rule == 'sum')):
                    right_known = has_action or op.meaning_head_role == 0
                    from Generative import candidate_action_context
                    left, right = op.reverse_blocks(parent, ref, reference_right=right_known,
                        action_context=candidate_action_context(op, ref, action_candidates))
                    valid = known & (on_right == right_known)
                    valid = valid & ((left >= 0) & (left <= 1) & (right >= 0) & (right <= 1)).all(-1)
                    return torch.where(valid[:, None], left, 0.), torch.where(valid[:, None], right, 0.), valid
            return self._bounded_binary_reconstruction(op, parent, ref, on_right, known,
                basis, basis_valid, candidate_limit, left_priming=basis_priming,
                right_priming=basis_priming, left_basis=left_basis, right_basis=right_basis,
                left_valid=left_valid, right_valid=right_valid,
                chooser=self.decomposition_chooser, require_progress=free, whole_bank=whole_bank,
                case_bank=case_bank,action_candidates=action_candidates)

        if inverse == 'case_search':
            if case_bank is None:
                return torch.zeros_like(parent), torch.zeros_like(parent), ~yes
            from CaseSelection import search_cases
            return search_cases(case_bank, parent)

        if reference is None and basis is not None and inverse is not None:
            # The input's free read-back has neither an occurrence operand
            # nor a balanced pseudo-split. Both children come from the same
            # primed bank used by its byte scorer and the reconstruction gate.
            return self._bounded_binary_reconstruction(
                op, parent, ref, on_right, known, basis, basis_valid, candidate_limit,
                left_priming=basis_priming, right_priming=basis_priming,
                left_basis=left_basis, right_basis=right_basis,
                left_valid=left_valid, right_valid=right_valid,
                chooser=self.decomposition_chooser, require_progress=free)

        def oriented(remainder):
            return (torch.where(on_right[:, None], remainder, ref),
                    torch.where(on_right[:, None], ref, remainder))

        def finish(left, right, available):
            return self._finish_binary_inverse(
                op, parent, ref, on_right, known, left, right, available,
                basis, basis_valid, candidate_limit, basis_priming=basis_priming)

        if inverse == "surface":
            # A reconstruction witness belongs only to this occurrence. Free
            # generation instead uses the operator's learned marker prior.
            generated_left, generated_right = op.generate(parent)
            if reference is None:
                return generated_left, generated_right, yes
            from_left = op.reconstruct(parent, ref, "left")
            from_right = op.reconstruct(parent, ref, "right")
            left = torch.where(on_right[:, None], from_right[0], from_left[0])
            right = torch.where(on_right[:, None], from_right[1], from_left[1])
            return (torch.where(known[:, None], left, generated_left),
                    torch.where(known[:, None], right, generated_right), yes)

        # These subclasses own inherited Sigma modules which are not their
        # compose operator. Only lift/lower use the affine inverse below.
        if inverse == "fold":
            inner = sigma if sigma is not None else pi
            if inner is not None and hasattr(inner, "generate_functional"):
                if not hasattr(inner.layer, "functional_reverse"):
                    return self._bounded_binary_reconstruction(
                        op, parent, ref, on_right, known, basis, basis_valid,
                        candidate_limit, left_priming=basis_priming, right_priming=basis_priming,
                chooser=self.decomposition_chooser)
                left, right = inner.generate_functional(
                    parent, W_inv=W_inv, reference=reference,
                    reference_side=(on_right, known))
                return left, right, yes
        if inverse == "chart_sum":
            left, right = oriented(cube_unchart(cube_chart(parent) - cube_chart(ref)))
            half = cube_unchart(cube_chart(parent) * .5)
            return (torch.where(known[:, None], left, half),
                    torch.where(known[:, None], right, half), yes)
        if inverse == "residual":
            scale = op.residual_scale
            left, right = oriented(parent * scale - ref)
            half = parent * (scale * .5)
            left = torch.where(known[:, None], left, half)
            right = torch.where(known[:, None], right, half)
            available = ((left >= 0) & (left <= 1) & torch.isfinite(left)
                         & (right >= 0) & (right <= 1) & torch.isfinite(right)).all(-1)
            # An impossible operand is an unavailable inverse, not content.
            return (torch.where(available[:, None], left, 0.),
                    torch.where(available[:, None], right, 0.), available)
        if inverse == "right":
            # The marker is the discarded LEFT operand.
            usable = known & ~on_right
            return finish(torch.where(usable[:, None], ref, torch.zeros_like(ref)), parent, usable)
        if inverse == "left":
            # A two-slot contextual bind passes its left operand. No live
            # binding context from a later sentence may enter this inverse.
            usable = known & on_right
            return finish(parent, torch.where(usable[:, None], ref, torch.zeros_like(ref)), usable)
        if inverse == "product":
            nonzero = ref.abs() > 1e-8
            remainder = parent / torch.where(nonzero, ref, torch.ones_like(ref))
            remainder = torch.where(nonzero, remainder, torch.zeros_like(remainder))
            left, right = oriented(remainder)
            return finish(left, right, known & nonzero.all(dim=-1))
        if inverse == "gain":
            usable = known & on_right
            left = getattr(op, op.witness_inverse)(parent, ref)
            # The spectral inverse requires the right operand. A missing
            # one is explicit; it is never the parent's inherited Sigma.
            return finish(torch.where(usable[:, None], left, torch.zeros_like(left)),
                          torch.where(usable[:, None], ref, torch.zeros_like(ref)), usable)
        if inverse == "search":
            return self._bounded_binary_reconstruction(
                op, parent, ref, on_right, known, basis, basis_valid, candidate_limit,
                left_priming=basis_priming, right_priming=basis_priming,
                chooser=self.decomposition_chooser)
        return torch.zeros_like(parent), torch.zeros_like(parent), ~yes

    def _finish_binary_inverse(self, op, parent, reference, on_right, known,
                               left, right, available, basis, basis_valid, limit, *, basis_priming=None):
        """Only rows missing sufficient witnesses need candidate search."""
        if basis is None or basis_valid is None:
            return left, right, available
        base = torch.stack((left, right, available[:, None].expand_as(left).to(left.dtype)), dim=1)
        operands = torch.stack((parent, reference), dim=1)
        sides = torch.stack((on_right, known), dim=1)

        def search(values, side):
            a, b, ready = self._bounded_binary_reconstruction(
                op, values[:, 0], values[:, 1], side[:, 0], side[:, 1],
                basis, basis_valid, limit, left_priming=basis_priming, right_priming=basis_priming,
                chooser=self.decomposition_chooser)
            return torch.stack((a, b, ready[:, None].expand_as(a).to(a.dtype)), dim=1)

        if torch.compiler.is_compiling():
            fallback = torch.cond((~available).any(), search,
                                  lambda values, side: base.clone(), (operands, sides))
        elif bool((~available).any()):
            fallback = search(operands, sides)
        else:
            return left, right, available
        result = torch.where(available[:, None, None], base, fallback)
        return result[:, 0], result[:, 1], result[:, 2, 0] > .5

    @staticmethod
    def _bounded_binary_reconstruction(op, parent, reference, on_right, known,
                                       basis, basis_valid, candidate_limit, *,
                                       left_valid=None, right_valid=None,
                                       left_priming=None, right_priming=None,
                                       left_basis=None, right_basis=None,
                                       chooser=None, return_details=False, require_progress=False, whole_bank=None,
                                       case_bank=None,action_candidates=None):
        """Fixed joint-residual hard pair; no straight-through search gradient.

        At most K constituents per side, with words snapped only at leaves.
        The search has
        at most K squared pairs, K=candidate_limit. Both evidence lanes are
        read independently only after the form has identified the words.
        Retrieval indices and any supplied reference are detached. Dictionary
        candidates are detached constants. Their folded codes are scored by
        absolute form MSE plus the mean error of the two meaning lanes.
        The trial comparison trains the compose chooser.
        This is an approximate reconstruction; recomposition and child fidelity
        must be measured separately. No candidate means unavailable, never an
        identity pseudo-inverse. Callers own the snapshot and its row masks.
        """
        B, D = parent.shape
        absent = torch.zeros(B, dtype=torch.bool, device=parent.device)
        if basis is None or basis_valid is None or int(basis.shape[1]) == 0:
            return torch.zeros_like(parent), torch.zeros_like(parent), absent
        K = min(max(1, int(candidate_limit)), int(basis.shape[1]))
        from SentenceUnderstanding import readback_scores
        layout = getattr(op, 'meaning_layout', None)
        form_width = layout[0] if layout is not None and layout[1] == D else None
        def shortlist(valid, priming, candidates):
            candidates = (basis if candidates is None else candidates).detach()
            valid = basis_valid if valid is None else basis_valid & valid
            priming = torch.ones_like(valid, dtype=parent.dtype) if priming is None else priming
            scores = readback_scores(parent.detach(), candidates, priming,
                                     meaning_start=form_width)
            indices = scores.masked_fill(~valid, -torch.inf).topk(K, dim=-1).indices
            # Top-k chooses the search set. Fixed joint residuals rank its
            # ordered pairs; no learned chooser weight determines orientation.
            indices = indices.sort(dim=-1).values
            candidates = candidates.gather(1, indices[:, :, None].expand(B, K, D))
            active = valid.gather(1, indices)
            return torch.where(active[:, :, None], candidates, 0.), active, indices
        left_candidates, left_active, left_indices = shortlist(left_valid, left_priming, left_basis)
        right_candidates, right_active, right_indices = shortlist(right_valid, right_priming, right_basis)
        K = left_candidates.shape[1]
        older = left_candidates[:, :, None, :].expand(B, K, K, D)
        newer = right_candidates[:, None, :, :].expand(B, K, K, D)
        # Pair ranking is discrete. Keep its values and masks, then replay
        # only the selected pair's live inverse below. Retaining all K² lane
        # recoveries would save candidate-by-code intermediates for backward
        # even though every unselected pair receives zero cotangent.
        with torch.no_grad():
            reference = reference.detach()
            older = torch.where((known & ~on_right)[:, None, None, None],
                                reference[:, None, None, :], older)
            newer = torch.where((known & on_right)[:, None, None, None],
                                reference[:, None, None, :], newer)
            allowed = left_active[:, :, None] & right_active[:, None, :]
            if require_progress:
                form = parent if form_width is None else parent[..., :form_width]
                lf = older if form_width is None else older[..., :form_width]
                rf = newer if form_width is None else newer[..., :form_width]
                from Generative import absolute_residual, EXACT_RESIDUAL_TOLERANCE
                left_error, _ = absolute_residual(form[:, None, None], lf, numeric=False)
                right_error, _ = absolute_residual(form[:, None, None], rf, numeric=False)
                progressing = (left_error > EXACT_RESIDUAL_TOLERANCE) & (right_error > EXACT_RESIDUAL_TOLERANCE)
                # Reject self-reproducing pairs before ranking, so a live whole
                # cannot hide a supported lexical split with the same residual.
                allowed = allowed & progressing
            counts, whole = None, None
            if form_width is not None:
                # A symbol bank is signless. Solve each candidate's two evidence
                # lanes before judging an exact logical fold, as the selected
                # inverse has always done. Its stored stance is not this reading.
                from MeaningCodes import recover_lanes
                recovered_left, recovered_right = recover_lanes(getattr(op, 'meaning_rule', None),
                    parent[:, None, None], older, newer, form_width)
                # A free inverse must leave a reading of each proposed
                # concept. Erasing a defined candidate's two lanes can fit
                # an empty parent algebraically, but leaves no conceptual
                # evidence for the common field decoder to say. An already
                # empty candidate or an explicit operand remains legal.
                left_readable = (~older[..., form_width:].ne(0).any(-1)
                    | recovered_left[..., form_width:].ne(0).any(-1)
                    | (known & ~on_right)[:, None, None])
                right_readable = (~newer[..., form_width:].ne(0).any(-1)
                    | recovered_right[..., form_width:].ne(0).any(-1)
                    | (known & on_right)[:, None, None])
                allowed = allowed & left_readable & right_readable
                older = torch.where((known & ~on_right)[:, None, None, None], older, recovered_left)
                newer = torch.where((known & on_right)[:, None, None, None], newer, recovered_right)
                domain = ((older >= 0) & (older <= 1) & (newer >= 0) & (newer <= 1)).all(-1)
                allowed = allowed & domain
                older, newer = (torch.where(domain[..., None], value, 0.) for value in (older, newer))
                # Free generation proposes two contents, not a saved tree. Fit the
                # centroid mixture from their forms; this is the count ratio.
                from FormCentroids import fit
                ratio, whole = fit(parent[:, None, None, :form_width], older, newer, whole_bank)
                # A child occupies at least one leaf; endpoints are not splits.
                allowed = allowed & (ratio > 0) & (ratio < 1)
                counts = (ratio, 1-ratio)
            case_view = (case_bank.for_values(newer, form_width=form_width)
                         if case_bank is not None and form_width is not None and
                         callable(getattr(op, 'compose_case_meaning', None)) else None)
            from Generative import candidate_action_context
            # The right shortlist is shared by every left hypothesis.
            # Match its forms once, rather than materializing K² bank reads.
            action_context = candidate_action_context(op, newer[:, 0], action_candidates)
            if action_context is not None:
                action_context = {name: value[:, None] for name, value in action_context.items()}
            folded = (op.compose_blocks(op.compose, older, newer, counts=counts, whole=whole, case_view=case_view,
                      action_context=action_context) if form_width is not None else
                      older if getattr(op, 'reconstructs_left', False) else op.compose(older, newer))
            if form_width is None and getattr(op, 'same_reference_idempotent', False):
                same = left_indices[:, :, None] == right_indices[:, None, :]
                # A known occurrence is not identified by an unrelated basis row.
                same = same & ~known[:, None, None] & (older == newer).all(-1)
                from MeaningCodes import repeated_symbol
                folded = torch.where(same[..., None], repeated_symbol(older, form_width), folded)
            form = parent if form_width is None else parent[..., :form_width]
            from Generative import absolute_residual
            form_error, lane_errors = absolute_residual(parent[:, None, None], folded, form_width, numeric=False)
            residual = form_error + lane_errors.mean(-1)
        # The shortlist and eligibility are unchanged. The fixed chooser
        # reads the joint residual; activation and priming stay diagnostic.
        def candidate_features(candidates, indices, priming, active):
            candidates = candidates if form_width is None else candidates[..., :form_width]
            energy = candidates.square().sum(-1)
            activation = (form.detach()[:, None] * candidates).sum(-1) / torch.where(
                energy > 0, energy, torch.ones_like(energy))
            count = active.sum(-1, keepdim=True).clamp_min(1)
            mean = torch.where(active, activation, 0.).sum(-1, keepdim=True) / count
            centered = torch.where(active, activation - mean, 0.)
            variance = centered.square().sum(-1, keepdim=True) / count
            activation = centered / variance.sqrt().clamp_min(torch.finfo(activation.dtype).eps)
            heat = (torch.ones_like(activation) if priming is None else
                    priming.detach().gather(1, indices))
            return activation, heat
        la, lp = candidate_features(left_candidates, left_indices, left_priming, left_active)
        ra, rp = candidate_features(right_candidates, right_indices, right_priming, right_active)
        features = torch.stack((-residual.detach(), la[:, :, None].expand_as(residual),
            ra[:, None, :].expand_as(residual), lp[:, :, None].expand_as(residual),
            rp[:, None, :].expand_as(residual)), -1)
        if chooser is None:
            selected = residual.masked_fill(~allowed, torch.inf).flatten(1).argmin(-1)
            logits = -residual.detach().masked_fill(~allowed, torch.inf).flatten(1)
            logits = torch.where(allowed.flatten(1).any(-1)[:, None], logits, 0.)
        else:
            selected, _, logits = chooser(features, allowed)
        # Any exact recomposition outranks an approximate one. Within the
        # unchanged tolerance the fixed joint residual argmin decides.
        fits = residual.detach().masked_fill(~allowed, torch.inf).flatten(1)
        exact_pairs = fits <= (8 * torch.finfo(parent.dtype).eps) ** 2
        exact = exact_pairs.any(-1)
        exact_choice = logits.masked_fill(~exact_pairs, -torch.inf).argmax(-1)
        selected = torch.where(exact, exact_choice, selected)
        gather = selected[:, None, None].expand(B, 1, D)
        hard_left = older.reshape(B, K * K, D).gather(1, gather).squeeze(1)
        hard_right = newer.reshape(B, K * K, D).gather(1, gather).squeeze(1)
        if form_width is not None:
            from MeaningCodes import recover_lanes
            # Reproduce the first lane recovery and its domain mask on the
            # chosen raw pair, before the original final recovery. The hard
            # indices carry no search gradient; parent/selected inverse
            # parameters retain exactly the native pullback.
            left_raw = left_candidates.gather(1, (selected // K)[:, None, None].expand(B, 1, D))[:, 0]
            right_raw = right_candidates.gather(1, (selected % K)[:, None, None].expand(B, 1, D))[:, 0]
            left_raw = torch.where((known & ~on_right)[:, None], reference, left_raw)
            right_raw = torch.where((known & on_right)[:, None], reference, right_raw)
            first_left, first_right = recover_lanes(getattr(op, 'meaning_rule', None),
                parent, left_raw, right_raw, form_width)
            hard_left = torch.where((known & ~on_right)[:, None], left_raw, first_left)
            hard_right = torch.where((known & on_right)[:, None], right_raw, first_right)
            domain = ((hard_left >= 0) & (hard_left <= 1) &
                      (hard_right >= 0) & (hard_right <= 1)).all(-1)
            hard_left, hard_right = (torch.where(domain[:, None], value, 0.)
                                     for value in (hard_left, hard_right))
            hard_left, hard_right = recover_lanes(getattr(op, 'meaning_rule', None),
                parent, hard_left, hard_right, form_width)
            if (not callable(getattr(op, 'compose_case_meaning', None)) and
                    (getattr(op, 'meaning_kernel', None) is not None or getattr(op, 'meaning_action', None) is not None
                     or getattr(op, 'meaning_basis', None) is not None)):
                fraction, selected_whole = fit(parent[..., :form_width], hard_left, hard_right, whole_bank)
                right_known = op.meaning_head_role == 0 or getattr(op, 'meaning_action', None) is not None
                left, right = op.reverse_blocks(parent, hard_right if right_known else hard_left,
                    counts=(fraction, 1-fraction), reference_right=right_known, whole=selected_whole,
                    action_context=candidate_action_context(op, hard_right, action_candidates))
                # The inverse recovers meaning; the selected symbol supplies
                # its exact form. No parameter lives on the centroid side.
                left = torch.cat((hard_left[..., :form_width], left[..., form_width:]), -1)
                right = torch.cat((hard_right[..., :form_width], right[..., form_width:]), -1)
                domain = ((left >= 0) & (left <= 1) & (right >= 0) & (right <= 1)).all(-1)
                hard_left = torch.where(domain[:, None], left, hard_left)
                hard_right = torch.where(domain[:, None], right, hard_right)
        available = allowed.flatten(1).any(-1)
        hard_left = torch.where(available[:, None], hard_left, 0.)
        hard_right = torch.where(available[:, None], hard_right, 0.)
        result = (hard_left.detach(), hard_right.detach(), available) if form_width is None else (hard_left, hard_right, available)
        if return_details:
            return (*result, dict(logits=logits, selected=selected, allowed=allowed,
                left_indices=left_indices, right_indices=right_indices, features=features,
                exact=exact, pair_residual=residual.detach()))
        return result

    @staticmethod
    def decoder_eligibility(parent, lefts, rights, available, binary_ops,
                            basis, basis_valid, *, case_bank=None,
                            terminal_basis=None, terminal_valid=None, whole_bank=None,
                            details=False, unary_ops=(),action_candidates=None):
        """A supported pair takes precedence over a single-symbol projection.

        Use the pair search's squared reconstruction residual, compared with
        the best one-code least-squares explanation (the activation used by
        readback_scores). There is no tunable purity cutoff. Equal fits prefer
        two readable, progressing children, including a known chunk's parts.
        An inverse that merely repeats its parent is not a decomposition.
        Nor is one stored code twice a decomposition of a one-code parent.
        A tie between different one-code explanations is not singular.
        """
        from Generative import absolute_residual, EXACT_RESIDUAL_TOLERANCE
        binary_count = len(binary_ops)
        singular = torch.zeros_like(parent[:, 0], dtype=torch.bool)
        pair_masks = []
        proposals, recomposed = [], []
        if basis is None or basis_valid is None or basis.shape[1] == 0:
            if details:
                from Generative import empty_menu
                return empty_menu(parent, lefts, rights, available)
            return torch.zeros_like(available)
        # Inverse kernels read content, so their eligibility must use the
        # same coordinates. Chunk location/time stamps are not unexplained
        # content and must not prevent a native symbol from being emitted.
        content = next((getattr(op, 'gl', op).content_operand for op in binary_ops
                        if getattr(getattr(op, 'gl', op), 'percept_band', None) is not None), None)
        if content is not None:
            parent, basis = content(parent), content(basis)
            terminal_basis = None if terminal_basis is None else content(terminal_basis)
            lefts, rights = [content(value) for value in lefts], [content(value) for value in rights]
        full_terminals = basis if terminal_basis is None else terminal_basis
        bank = basis.detach()
        value = parent.detach()
        layout = next((getattr(getattr(op, 'gl', op), 'meaning_layout', None)
                       for op in binary_ops
                       if getattr(getattr(op, 'gl', op), 'meaning_layout', None) is not None), None)
        form_width = layout[0] if layout is not None and layout[1] == bank.shape[-1] else None
        if form_width is not None:
            bank, value = bank[..., :form_width], value[..., :form_width]
        valid = basis_valid & bank.square().sum(-1).gt(0)
        terminals = bank if terminal_basis is None else terminal_basis.detach()
        if terminal_basis is not None and form_width is not None:
            terminals = terminals[..., :form_width]
        terminal_mask = valid if terminal_valid is None else terminal_valid & terminals.square().sum(-1).gt(0)
        denominator = terminals.square().sum(-1).clamp_min(torch.finfo(bank.dtype).tiny)
        activation = (value[:, None] * terminals).sum(-1) / denominator
        residual, _ = absolute_residual(value[:, None], activation[..., None] * terminals, numeric=False)
        residual = residual.masked_fill(~terminal_mask, torch.inf)
        best = residual.amin(-1)
        # One absolute RMS code tolerance (1e-4), independent of parent energy.
        tolerance = EXACT_RESIDUAL_TOLERANCE
        tied = terminal_mask & residual.eq(best[:, None])
        selected = terminals.gather(1, residual.argmin(-1)[:, None, None].expand(
            -1, 1, terminals.shape[-1]))
        # WORD and OBJECT snapshots may carry the very same code twice.
        # Copies are one explanation; different tied codes remain ambiguous.
        same_explanation = (terminals == selected).all(-1)
        singular = (tied.any(-1) & (~tied | same_explanation).all(-1)
                    & value.ne(0).any(-1) & (best <= tolerance))
        for index, wrapped in enumerate(binary_ops):
            op = getattr(wrapped, 'gl', wrapped)
            left, right = lefts[index].detach(), rights[index].detach()
            # Inverses may propose an unavailable pair outside their domain.
            # Reject it before asking the forward identity map to validate
            # recomposition; an unselected proposal is not an observation.
            in_domain = (torch.isfinite(left).all(-1) & torch.isfinite(right).all(-1)
                         & ((left >= 0) & (left <= 1)).all(-1)
                         & ((right >= 0) & (right <= 1)).all(-1))
            admissible = available[:, index] & in_domain
            left = torch.where(admissible[:, None], left, .5)
            right = torch.where(admissible[:, None], right, .5)
            lf = left if form_width is None else left[..., :form_width]
            rf = right if form_width is None else right[..., :form_width]
            left_readable = (valid & (bank == lf[:, None]).all(-1)).any(-1)
            right_readable = (valid & (bank == rf[:, None]).all(-1)).any(-1)
            progress = (((lf - value).square().mean(-1) > tolerance)
                        & ((rf - value).square().mean(-1) > tolerance))
            # A parent that is one terminal code is repeated, not decomposed,
            # by one stored code twice: a word's other snapshot can lie so
            # near it that a fold of the snapshot with itself (or the stored
            # whole form) lands on the word within the tolerance.
            progress = progress & ~(singular & (left == right).all(-1))
            proposals.append(admissible & left_readable & right_readable & progress)
            if form_width is not None:
                from FormCentroids import fit
                ratio, whole = fit(value, left, right, whole_bank)
                view = (case_bank.for_values(right, form_width=form_width) if case_bank is not None and
                        callable(getattr(op, 'compose_case_meaning', None)) else None)
                from Generative import candidate_action_context
                folded = op.compose_blocks(op.compose, left, right, counts=(ratio, 1-ratio), whole=whole, case_view=view,
                    action_context=candidate_action_context(op, right, action_candidates))
            elif getattr(op, 'inverse_kind', None) == 'case_search':
                if case_bank is None:
                    pair_masks.append(torch.zeros_like(singular))
                    proposals[-1] = torch.zeros_like(singular)
                    recomposed.append(parent)
                    continue
                from CaseSelection import select_cases, fold_cases
                codes = case_bank.codes if case_bank.codes.ndim == 3 else case_bank.codes[None]
                li = (codes - left[:, None]).square().sum(-1).argmin(-1)
                ri = (codes - right[:, None]).square().sum(-1).argmin(-1)
                folded = fold_cases(select_cases(case_bank, case_bank.ids[li], case_bank.ids[ri]))
            else:
                folded = left if getattr(op, 'reconstructs_left', False) else op.compose(left, right)
                if getattr(op, 'same_reference_idempotent', False):
                    from MeaningCodes import repeated_symbol
                    folded = torch.where(left.eq(right).all(-1)[:, None],
                                         repeated_symbol(left, form_width), folded)
            recomposed.append(folded)
            pair_error, lane_error = absolute_residual(parent.detach(), folded.detach(), form_width, numeric=False)
            pair_masks.append(admissible & left_readable & right_readable
                              & progress & (pair_error <= best + tolerance)
                              & (pair_error <= tolerance) & (lane_error <= tolerance).all(-1))
        pairs = (torch.stack(pair_masks, -1) if pair_masks else
                 available[:, :0])
        compound = pairs.any(-1)
        unaries = available[:, binary_count:-1] & (~compound & ~singular)[:, None]
        exact_legal = torch.cat((pairs, unaries, (singular & ~compound)[:, None]), -1)
        if not details:
            return exact_legal
        from Generative import eligibility_menu
        terminal = full_terminals.gather(1, residual.argmin(-1)[:, None, None].expand(
            -1, 1, parent.shape[-1]))[:, 0]
        return eligibility_menu(parent, lefts, rights, available, binary_ops, unary_ops,
            proposals, recomposed, pairs, singular, terminal, terminal_mask.any(-1),
            form_width, whole_bank=whole_bank, case_bank=case_bank,action_candidates=action_candidates)

    def generate_unary_step(self, x, op_local, valid, *, return_status=False, whole_bank=None,
                            case_bank=None, ops=None):
        """Decode a unary through its declared generate face, never its journal."""
        result = x.clone()
        available = torch.zeros_like(valid, dtype=torch.bool)
        for index, wrapped in enumerate(self._generate_unary_ops if ops is None else ops):
            selected = valid.bool() & (op_local == index)
            op = getattr(wrapped, 'gl', wrapped)
            content = op.content_operand(x) if hasattr(op, 'content_operand') else x
            if not getattr(op, 'reverse_dispatchable', True):
                continue
            source = content
            if (whole_bank is not None and getattr(op, 'meaning_layout', None) is not None
                    and not getattr(op, 'preserves_form', False)):
                from FormCentroids import unary
                source = unary(content, whole_bank)
            if getattr(op, 'meaning_layout', None) is not None and x.shape[-1] == op.meaning_layout[1] and getattr(op, 'meaning_kernel', None) is not None:
                width = op.meaning_layout[0]
                value = torch.cat((source[..., :width], op.meaning_kernel(source[..., width:],
                    inverse=not getattr(op, 'meaning_inverse', False))), -1)
            else:
                value = op.generate(source)
            result = torch.where(selected[:, None], value, result)
            available = available | selected
        return (result, valid.bool() & ~available) if return_status else result

    def reverse_unary_step(self, x, op_local, valid, ops=None, return_status=False):
        """Undo the selected unary, reporting unsupported operations explicitly.

        Declared CS identities preserve their value. An unknown operation also
        preserves the value, but is unavailable when ``return_status`` is true.
        """
        if ops is None:
            unary = self._tree_layer(1)
            ops = list(unary.unary_ops) if unary is not None else ()
        if not ops:
            return (x, valid.bool()) if return_status else x
        if torch.compiler.is_compiling():
            torch._dynamo.mark_static(x, -1)
        # A stack slice can carry an unrelated symbolic capacity stride,
        # including at batch 1. Cond requires matching branch metadata.
        x = x.clone(memory_format=torch.contiguous_format)
        B, D = int(x.shape[0]), int(x.shape[-1])
        local = op_local.reshape(B)
        live = valid.reshape(B).bool() & (local >= 0) & (local < len(ops))
        available = torch.zeros_like(live)
        result = x.clone()
        compiling = torch.compiler.is_compiling()
        indices = (range(len(ops)) if compiling else
                   sorted(set(local[live].detach().cpu().tolist())))
        for index in indices:
            op = getattr(ops[index], "gl", ops[index])
            selected = live & (local == index)
            inverse = getattr(op, "inverse_kind", None)
            if inverse == "identity":
                # These declared operators are tensor identities on opaque
                # concepts; replay retains that same CS value.
                available = available | selected
                continue
            if inverse != "unary":
                continue
            available = available | selected
            def apply(value):
                content = op.content_operand(value) if hasattr(op, 'content_operand') else value
                return op.reverse(content).clone()
            undone = (torch.cond(selected.any(), apply, lambda value: value.clone(), (x,))
                      if compiling else apply(x))
            result = torch.where(selected[:, None], undone, result)
        return (result, valid.reshape(B).bool() & ~available) if return_status else result

    def forward_binary_step(self, left, right, op_local, valid, *, grammar_context=None):
        """``[B, D]`` parent of one recorded binary fold applied forward:
        the reducer's candidate of the recorded local op on the (older,
        newer) pair, the value the forward's hard choice committed; an
        invalid row keeps ``right`` (the newest operand).

        The trace has already selected its rule. Evaluating every candidate
        here would retain every operator's transforms for backward at every
        replayed word. Execute only operators selected by at least one live
        row; compilation uses conditional branches with the same row masks.
        """
        binary = self._tree_layer(2)
        if binary is None:
            raise RuntimeError("LanguageSpace requires a CS binary tree layer")
        B, D = int(left.shape[0]), int(left.shape[-1])
        ops = list(binary.ops)
        local = op_local.reshape(B).clamp(0, len(ops) - 1)
        live = valid.reshape(B).to(dtype=torch.bool)
        window = torch.stack((left, right), dim=1)  # independent cond operand storage
        if grammar_context is None:
            grammar_context = self._structural_context(phase='compose', input_stream=window)
        result = right.clone()
        compiling = torch.compiler.is_compiling()
        indices = (range(len(ops)) if compiling else
                   sorted(set(local[live].detach().cpu().tolist())))
        for index in indices:
            op = ops[index]
            # Fullgraph traces every conditional body, including impossible
            # compound branches. A case-less replay has no eligible compound.
            if (getattr(getattr(op,'gl',op),'meaning_layout',None) is None
                    and bool(getattr(getattr(op,'gl',op),'case_head_role',0))) and (
                    grammar_context is None or grammar_context.selected_cases is None):
                continue
            selected = torch.logical_and(live, local == index)

            def apply(w, previous, row_mask):
                older, newer = w[:, :-1, :], w[:, 1:, :]
                parent = (op.forward_with_grammar_context(
                    older, newer, w, context=grammar_context)
                          if grammar_context is not None
                          and hasattr(op, "forward_with_grammar_context")
                          else op.forward_with_context(older, newer, w)
                          if hasattr(op, "forward_with_context")
                          else op(older, newer))
                return torch.where(
                    row_mask.reshape(B, 1), parent.reshape(B, D), previous).clone()

            if compiling:
                result = torch.cond(
                    selected.any(), apply,
                    lambda w, previous, row_mask: previous.clone(),
                    (window, result, selected))
            else:
                result = apply(window, result, selected)
        return result

    def forward_unary_step(self, x, op_local, valid, *, grammar_context=None, selected_only=False):
        """``[B, D]`` of one recorded unary rewrite applied forward (the
        unary candidate of the recorded local op); an invalid row
        keeps ``x``."""
        unary = self._tree_layer(1)
        if unary is None:
            return x
        ops = list(unary.unary_ops)
        if not ops:
            return x
        B, D = int(x.shape[0]), int(x.shape[-1])
        if grammar_context is None:
            grammar_context = self._structural_context(phase='compose', input_stream=x.unsqueeze(1))
        if selected_only:
            result = x.clone()
            live = valid.reshape(B).bool()
            local = op_local.reshape(B).clamp(0, len(ops)-1)
            compiling = torch.compiler.is_compiling()
            indices = range(len(ops)) if compiling else sorted(set(local[live].detach().cpu().tolist()))
            for index in indices:
                selected = live & (local == index)
                def apply(value, previous, mask):
                    candidate = unary._apply_op(ops[index], value.unsqueeze(1),
                        grammar_context=grammar_context).reshape(B,D)
                    return torch.where(mask[:,None], candidate, previous).clone()
                result = (torch.cond(selected.any(), apply, lambda value, previous, mask: previous.clone(),
                    (x, result, selected)) if compiling else apply(x, result, selected))
            return result

        outs = [unary._apply_op(
            op, x.unsqueeze(1), grammar_context=grammar_context).reshape(B, D)
                for op in ops]
        stacked = torch.stack(outs, dim=1)                            # [B, R1, D]
        R1 = len(ops)
        idx = op_local.reshape(B).clamp(0, R1 - 1).reshape(B, 1, 1).expand(B, 1, D)
        sel = stacked.gather(1, idx).reshape(B, D)
        gate = valid.reshape(B, 1).to(dtype=torch.bool)
        return torch.where(gate, sel, x)

    def decode_where_ids(self, event, content_width):
        """``(kind [B, N], rule_id [B, N])`` from an event slab's ``.where``
        stamp (tensor form of ``Grammar.decode_where``): kind 0 = empty,
        1 = terminal, 2 = rule; ``rule_id`` is valid where kind == 2."""
        grammar = getattr(self, "_grammar", None) or TheGrammar
        v_sym = int(getattr(grammar, "symbol_vocab_size", 0) or 0)
        wid = torch.round(event[..., int(content_width)]).to(torch.long)
        kind = torch.where(wid <= 0, torch.zeros_like(wid),
                           torch.where(wid <= v_sym, torch.ones_like(wid),
                                       torch.full_like(wid, 2)))
        rule_id = (wid - v_sym - 1).clamp_min(0)
        return kind, rule_id

    @staticmethod
    def local_op_from_rule_ids(rule_ids, rule_map):
        """``(local [B], known [B])``: invert the local-op -> global-rule
        map on recorded global ids (fixed shape)."""
        B = int(rule_ids.shape[0])
        if rule_map is None or int(rule_map.numel()) == 0:
            return (torch.zeros(B, dtype=torch.long, device=rule_ids.device),
                    torch.zeros(B, dtype=torch.bool, device=rule_ids.device))
        m = rule_map.to(device=rule_ids.device, dtype=torch.long).reshape(1, -1)
        hit = rule_ids.reshape(B, 1) == m
        known = hit.any(dim=1)
        local = hit.to(torch.long).argmax(dim=1)
        return local, known


    def relative_from_choices(self, rule_ids, valid, anchored=None):
        """Per-row relative evidence from a scoped hard trace, never a reparse."""
        relative = self._relative_cs_rule_ids.to(device=rule_ids.device)
        chosen = (rule_ids[..., None] == relative).any(-1)
        result = (chosen & valid).any(-1)
        return result if anchored is None else result & anchored

    @staticmethod
    def _scatter_rule_counts(base, rule_ids, counts):
        if (not torch.is_tensor(counts) or counts.dim() != 2
                or int(counts.shape[1]) == 0
                or int(rule_ids.numel()) == 0):
            return base
        width = min(int(counts.shape[1]), int(rule_ids.numel()))
        ids = rule_ids[:width].to(device=base.device)
        valid = torch.logical_and(ids >= 0, ids < int(base.shape[1]))
        safe = ids.clamp(0, max(0, int(base.shape[1]) - 1))
        columns = counts[:, :width] * valid.to(counts.dtype).reshape(1, width)
        return base.index_add(1, safe, columns.to(base.dtype))


    def compute_local_plan(self, symbolic_snapshot, depth):
        B = symbolic_snapshot.shape[0]
        n = min(2, symbolic_snapshot.shape[1])
        live = depth.clamp(0, n)
        source = (live[:, None] - 1 - torch.arange(n, device=depth.device)[None]).clamp_min(0)
        x = symbolic_snapshot.gather(1, source[..., None].expand(B, n, symbolic_snapshot.shape[-1]))
        layer = self.language_layer.operation_layer
        _, _, route = layer(x, depth=live, slots=torch.where(depth <= 1, n, 0))
        plan = x.new_zeros(B, self._n_rules)
        for name, ids in (('binary_probabilities', self._cs_binary_rule_ids),
                          ('unary_probabilities', self._cs_unary_rule_ids)):
            plan = self._scatter_rule_counts(plan, ids, route[name].sum(1))
        return plan / plan.sum(-1, keepdim=True).clamp_min(torch.finfo(plan.dtype).tiny)


    def feedback_from_local_choices(
            self, binary_ops, binary_valid, unary_op, unary_valid,
            *, like):
        """Convert the tree step's actual local choices to global feedback.

        No chooser is re-run here.  LanguageSpace owns the local-to-global
        grammar map and emits one normalized plan from the binary/unary
        decisions that actually built the tree.
        """
        B = int(like.shape[0])
        plan = like.new_zeros(B, int(self._n_rules))

        def add(local_op, valid, rule_ids, current):
            width = int(rule_ids.numel())
            if width < 1 or int(self._n_rules) < 1:
                return current
            local = local_op.reshape(B).to(
                device=current.device, dtype=torch.long)
            active = valid.reshape(B).to(
                device=current.device, dtype=torch.bool)
            active = torch.logical_and(active, local >= 0)
            active = torch.logical_and(active, local < width)
            safe = local.clamp(0, width - 1)
            global_ids = rule_ids.to(
                device=current.device, dtype=torch.long
            ).index_select(0, safe)
            in_range = torch.logical_and(
                global_ids >= 0, global_ids < int(self._n_rules))
            active = torch.logical_and(active, in_range)
            global_ids = global_ids.clamp(
                0, max(0, int(self._n_rules) - 1))
            values = active.to(dtype=current.dtype).reshape(B, 1)
            return current.scatter_add(
                1, global_ids.reshape(B, 1), values)

        for local_op, valid in zip(tuple(binary_ops), tuple(binary_valid)):
            plan = add(
                local_op, valid, self._cs_binary_rule_ids, plan)
        plan = add(unary_op, unary_valid, self._cs_unary_rule_ids, plan)
        mass = plan.sum(dim=1, keepdim=True)
        valid = mass > 0
        return (
            plan / mass.clamp_min(torch.finfo(plan.dtype).tiny),
            valid)

    def forward(self, symbolic_snapshot):
        """The symbolic loop's compose step: run the grammar over the STM
        snapshot (``SymbolSpace.forward``) and return the reduction plan.
        Called as ``forward()`` like every other Space (meronomy fold-ladder
        plan, "Loop placement")."""
        self._symbol_space.forward(symbolic_snapshot)
        return self.reduction_plan()

    def reverse(self, symbolic_snapshot):
        """The symbolic loop's generate step (``SymbolSpace.reverse``);
        returns the reduction plan."""
        self._symbol_space.reverse(symbolic_snapshot)
        return self.reduction_plan()

    # Legacy spellings of the two entries above (kept for older callers;
    # the model calls ``forward`` / ``reverse``).
    def compose(self, symbolic_snapshot):
        return self.forward(symbolic_snapshot)

    def generate(self, symbolic_snapshot):
        return self.reverse(symbolic_snapshot)

    @staticmethod
    def _snapshot_plan_value(value):
        """Detach the small grammar-plan surface from later C-stage writes."""
        if torch.is_tensor(value):
            return value.detach().clone()
        if isinstance(value, RoutingState):
            return RoutingState(
                rules_by_space_role=LanguageSpace._snapshot_plan_value(
                    value.rules_by_space_role),
                selected_rules=LanguageSpace._snapshot_plan_value(
                    value.selected_rules),
                rule_probs=LanguageSpace._snapshot_plan_value(
                    value.rule_probs),
            )
        if isinstance(value, dict):
            return {key: LanguageSpace._snapshot_plan_value(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [LanguageSpace._snapshot_plan_value(item)
                    for item in value]
        if isinstance(value, tuple):
            return tuple(LanguageSpace._snapshot_plan_value(item)
                         for item in value)
        return value

    def reduction_plan(self):
        """Immutable description of the grammar result for a CS-owned commit."""
        coordinator = self._symbol_space.subspace
        return {
            "rules": self._snapshot_plan_value(coordinator.current_rules),
            "routing": self._snapshot_plan_value(coordinator.routing_state),
            "generation": int(getattr(coordinator, "_compose_generation", 0)),
        }


class SymbolSpace(Space):
    """The unified grammar/symbol container (2026-06-21 SymbolSpace refactor,
    Stage 3).

    Relevance: SYMBOLIC HISTORY -- the QUADRATIC priming heat
    (``build_semantic_heat`` / ``topk_heat``: activation spreading among
    taxonomy peers; cog-psych selection history), which ALSO spreads
    downward into the mereological level: intent priming and
    readingAttention are this basis's downward projections (symbols
    mapping onto the wholes that isolate words -- Architecture sec C).
    ``relevance_weights()`` returns None until the heat rows are
    projected into the CS inventory (open spec).

    OWNS the ``SymbolSubSpace`` coordinator (the typed-STM stack + grammar
    dispatch carrier) and is the home for the per-space_role SyntacticLayers and (Stage
    4) the symbol tables. It is a transparent CONTAINER: every ``symbolSpace.X``
    call site keeps working by FORWARDING to the held coordinator -- reads fall
    through ``__getattr__``, and the plain-attr writes the coordinator reads back
    internally (``_SYMBOLSPACE_FORWARD_WRITES`` + anything it already owns)
    forward through ``__setattr__``. Registered submodules / parameters stay on
    SymbolSpace.

    It SUBCLASSES ``Space`` (SS is a peer perceptual tower alongside
    PartSpace/WholeSpace, the third ``.what``/``.where`` carrier) but constructs
    via ``nn.Module.__init__``, deliberately SKIPPING ``Space.__init__``'s
    object/what/where/when VQ-basis construction this coordinator must not own.
    The eight Space-contract members defined on BOTH ``Space`` and the held
    ``SymbolSubSpace`` (``Reset`` / ``Start`` / ``End`` / ``paramUpdate`` /
    ``set_sigma`` / ``getParameters``) are
    EXPLICITLY overridden below to delegate to the coordinator -- the inherited
    ``Space`` versions would otherwise SHADOW it (``__getattr__`` only catches
    *missing* attrs), breaking e.g. ``ss.Reset()``'s STM re-arm. Transparent
    forwarding is byte-identical to the pre-refactor behaviour where
    ``m.symbolSpace`` *was* the coordinator.
    """

    config_section = "SymbolSpace"

    def priming_weights(self, *, batch=None):
        # This coordinator constructs no codebook inventory. Native concept
        # heat belongs to ConceptualSpace; there is no surface to allocate here.
        return None

    relevance_weights = priming_weights

    def __init__(self, perceptualSpace, conceptualSpace, wholeSpace,
                 nPercepts, nConcepts, nSymbols, concept_dim, symbol_dim,
                 ltm_store=None, stm=None):
        nn.Module.__init__(self)
        self._codebook_parameter_version = 0
        self._codebook_structure_versions = {}
        self._codebook_owner_path = None
        self.subspace = SymbolSubSpace(
            perceptualSpace=perceptualSpace,
            conceptualSpace=conceptualSpace,
            wholeSpace=wholeSpace,
            nPercepts=nPercepts,
            nConcepts=nConcepts,
            nSymbols=nSymbols,
            concept_dim=concept_dim,
            symbol_dim=symbol_dim,
            ltm_store=ltm_store,
        )
        # The coordinator owns grammar/STM state; its durable slot Bases and
        # Encodings are registered exactly once on this Space.
        self._adopt_subspace_modules()
        # First-class scheduling boundary.  It holds a non-registering
        # reference to this SymbolSpace, so LanguageLayer parameters and state
        # remain registered exactly once under SymbolSubSpace.
        self.languageSpace = LanguageSpace(self, stm=stm)
        # LanguageSpace is held by SymbolSpace, not listed in model.spaces.
        # Its generate walk's choices are rows of the operation layer's
        # chooser, whose parameters this Space already owns.
        # SymbolSubSpace.__init__ pointed the home spaces' ``.symbolSpace``
        # back-ref at ITSELF (the coordinator); re-point them at THIS container so
        # ``perceptualSpace.symbolSpace is model.symbolSpace`` holds (the pipeline
        # carry contract). ``attach_symbolSpace`` uses object.__setattr__ -> no
        # nn.Module cycle.
        for _sp in (perceptualSpace, conceptualSpace, wholeSpace):
            if (_sp is not None and (not isinstance(_sp, WholeSpace)) and hasattr(_sp, 'attach_symbolSpace')):
                _sp.attach_symbolSpace(self)

    # ``forward_concept_to_symbol`` below reads the symbols' two lanes from
    # the concepts' activations; a symbol has no codebook row.

    # -- attribute forwarding to the held coordinator --------------------
    def __getattr__(self, name):
        # nn.Module.__getattr__ resolves registered submodules / params /
        # buffers and real instance attrs first; everything else (the
        # coordinator's API + Space-contract fields) forwards to the held
        # SymbolSubSpace. Guarded so a lookup before ``subspace`` is
        # registered raises cleanly instead of recursing.
        try:
            return super().__getattr__(name)
        except AttributeError:
            sub = self.__dict__.get('_modules', {}).get('subspace')
            if sub is not None:
                return getattr(sub, name)
            raise

    def __setattr__(self, name, value):
        # Submodules / parameters register on SymbolSpace. Plain-attr writes the
        # coordinator already owns (or in the explicit forward set) forward to it
        # so the coordinator's internal reads observe the external write.
        if not isinstance(value, (nn.Module, nn.Parameter)):
            sub = self.__dict__.get('_modules', {}).get('subspace')
            if (sub is not None and name != 'subspace'
                    and (name in _SYMBOLSPACE_FORWARD_WRITES
                         or (hasattr(sub, name)
                             and not hasattr(type(self), name)))):
                # Forward DATA writes the subspace owns -- but NOT assignments to
                # names SymbolSpace itself defines (its override methods /
                # properties), so e.g. a test spying ``ss.Reset = fn`` replaces
                # SymbolSpace's Reset rather than looping through the subspace.
                setattr(sub, name, value)
                return
        super().__setattr__(name, value)

    def __delattr__(self, name):
        # The mirror of __setattr__'s forwarding. A plain attribute the
        # coordinator owns is deleted there, so a write that was forwarded to
        # it can be undone the same way; pytest's monkeypatch restores a
        # patched attribute by deleting it when this instance's own dict never
        # held it. Submodules, parameters and buffers registered here, and
        # names SymbolSpace itself defines, are deleted here as before.
        own = (name in self.__dict__ or name in self._parameters
               or name in self._buffers or name in self._modules)
        sub = self.__dict__.get('_modules', {}).get('subspace')
        if (not own and sub is not None and name != 'subspace'
                and not hasattr(type(self), name)):
            try:
                delattr(sub, name)
                return
            except AttributeError:
                pass
        super().__delattr__(name)

    # -- Space-method OVERLAP: explicit overrides delegating to the subspace --
    # These 8 members are defined on BOTH ``Space`` and the SymbolSubSpace; the
    # inherited ``Space`` versions would shadow the subspace's (``__getattr__``
    # only catches MISSING attrs), so we override them to run the subspace's
    # implementation. (Step 2 of the decomposition migrates the grammar half UP
    # into this Space; these delegations shrink as that lands.)
    def configure_symbol_entries(self, streams, words, prepend, width):
        from PrependedSymbols import SymbolEntries
        self.symbol_entries = SymbolEntries(streams, words, prepend, width)

    @property
    def where_registry(self):
        override = self.__dict__.get('_where_registry_override')
        if override is not None:
            return override
        ref = self.__dict__.get('_address_model')
        model = None if ref is None else ref()
        if model is None:
            return None
        ps = getattr(model, 'perceptualSpace', None)
        return None if ps is None else getattr(ps, 'where_registry', None)

    def _clear_word_references(self, batch=None):
        """Word references belong to one forward; hard reset also clears a row."""
        for name in ('rows', 'orders', 'mask', 'presences', 'evidence'):
            attribute = '_word_reference_' + name
            value = getattr(self, attribute, None)
            if batch is None or value is None:
                object.__setattr__(self, attribute, None)
            else:
                selected = torch.arange(value.shape[0], device=value.device) == int(batch)
                selected = selected.reshape(-1, *((1,) * (value.ndim - 1)))
                fill = -1 if name in ('rows', 'orders') else 0
                object.__setattr__(self, attribute, torch.where(selected, fill, value))

    def Reset(self, batch=None, hard=True):
        store = getattr(self, 'ltm_store', None)
        if store is not None and hasattr(store, 'flush_pending_writes'):
            store.flush_pending_writes()
        if hard:
            self._clear_word_references(batch)
        return self.subspace.Reset(batch=batch, hard=hard)

    def Start(self, *a, **k):
        self._clear_word_references()
        return self.subspace.Start(*a, **k)

    def End(self, *a, **k):
        return self.subspace.End(*a, **k)

    def paramUpdate(self, *a, **k):
        return self.subspace.paramUpdate(*a, **k)

    def set_sigma(self, *a, **k):
        return self.subspace.set_sigma(*a, **k)

    def getParameters(self, *a, **k):
        return self.subspace.getParameters(*a, **k)



    # -- the CS coupling interface: forward / reverse ---------------------
    # CS interacts with SymbolSpace ONLY through these (the grammar compose /
    # generate dispatch over a CS-space_role STM snapshot CS provides). Default-only
    # grammars run inline (traceable under fullgraph=True); full-router grammars
    # run in a @torch.compiler.disable eager island (their per-row rule-id
    # bookkeeping is data-dependent host control flow dynamo cannot guard on; the
    # products are host dicts read before captured regions, so the island changes
    # no numerics). Moved here from Models._chart_compose_at_C / _ss_*_eager.
    def forward(self, snap):
        """Grammar COMPOSE over the STM snapshot (populates current_rules)."""
        if snap is None:
            return
        if getattr(self, '_grammar_is_default_only', True):
            self.compose(snap)
        else:
            self._compose_eager(snap)

    def reverse(self, snap):
        """Explicit legacy grammar report; absent from the live reverse chain."""
        if snap is None:
            return
        if getattr(self, '_grammar_is_default_only', True):
            self.generate(snap)
        else:
            self._generate_eager(snap)

    @torch.compiler.disable
    def _compose_eager(self, snap):
        self.compose(snap)

    @torch.compiler.disable
    def _generate_eager(self, snap):
        self.generate(snap)

    # -- CS -> SS: the .forward()-mediated symbol leg --------------------------
    def compute_symbolic_reference(
            self, concept_event, concept_row, concept_activations,
            concept_orders, active_rows, *, n_what):
        """Expose one completed CS concept as a zero-dimensional reference.

        SymbolSpace owns reference interpretation but no duplicate continuous
        concept dictionary.  Its compiler-visible output is consequently the
        row identity, signed activation, derivation order, and the positional
        band that must survive the round trip.  ConceptualSpace alone decodes
        that reference and commits the promoted conceptual event.
        """
        if not torch.is_tensor(concept_event) or concept_event.dim() != 3:
            raise ValueError(
                "symbolic reference expects concept event [B,N,D]")
        B, N = int(concept_event.shape[0]), int(concept_event.shape[1])
        if (not torch.is_tensor(concept_row)
                or tuple(concept_row.reshape(B).shape) != (B,)
                or not torch.is_tensor(concept_activations)
                or tuple(concept_activations.shape) != (B, N)
                or not torch.is_tensor(concept_orders)
                or tuple(concept_orders.shape) != (B, N)):
            raise ValueError(
                "symbolic reference identity/order tensors do not align")
        active = active_rows.reshape(B).to(
            device=concept_event.device, dtype=torch.bool)
        rows = concept_row.reshape(B, 1).expand(B, N).to(
            device=concept_event.device, dtype=torch.long)
        valid = torch.logical_and(active.reshape(B, 1), rows >= 0)
        rows = torch.where(valid, rows, torch.full_like(rows, -1))
        activations = torch.where(
            valid, concept_activations,
            torch.zeros_like(concept_activations))
        band_start = int(n_what)
        bands = concept_event[..., band_start:]
        bands = torch.where(
            valid.unsqueeze(-1), bands, torch.zeros_like(bands))
        orders = torch.where(
            valid, concept_orders, torch.full_like(concept_orders, -1))
        return rows, activations, bands, orders, valid

    def commit_word_reference_slab(
            self, rows, presences, active_rows, *, orders=None, evidence=None):
        """Own the word-aligned, quantized CSLang -> SymbolSpace handoff.

        ConceptualSpace retains continuous ideas only in its eight-slot STM.
        A completed word crosses into SymbolSpace as a sparse reference:
        identity ``rows``, signless form presence and an evidence pair. Keeping this owner API
        explicit prevents callers from replacing that compact representation
        with a duplicate ``[B,W,concept_dim]`` concept history.
        """
        if (not torch.is_tensor(rows) or rows.dim() != 2
                or not torch.is_tensor(presences)
                or presences.dim() != 3
                or int(presences.shape[-1]) != 1
                or tuple(rows.shape) != tuple(presences.shape[:2])
                or not torch.is_tensor(active_rows)
                or tuple(active_rows.shape) != tuple(rows.shape)):
            raise ValueError(
                "word references require rows [B,W], presences [B,W,1], "
                "and an aligned activity mask")
        valid = active_rows.to(device=rows.device, dtype=torch.bool)
        valid = torch.logical_and(valid, rows >= 0)
        committed_rows = torch.where(
            valid, rows, torch.full_like(rows, -1))
        torch._assert_async((torch.isfinite(presences) & (presences >= 0)).all(),
                            'word form presence must be finite and nonnegative')
        committed_presences = torch.where(
            valid.unsqueeze(-1), presences,
            torch.zeros_like(presences))
        # Keep both lanes intact. Without a conceptual walk, native positive
        # identification supplies the initial pair before any pole operation.
        if evidence is None:
            from Interpret import positive_evidence
            evidence = positive_evidence(committed_presences.squeeze(-1))
        if not torch.is_tensor(evidence) or evidence.shape != (*rows.shape, 2):
            raise ValueError('word reference evidence requires an aligned pair')
        torch._assert_async((torch.isfinite(evidence) & (evidence >= 0) & (evidence <= 1)).all(),
                            'word reference evidence requires finite poles in [0, 1]')
        committed_evidence = torch.where(valid[..., None], evidence.detach(), torch.zeros_like(evidence))
        if orders is not None:
            if (not torch.is_tensor(orders)
                    or tuple(orders.shape) != tuple(rows.shape)):
                raise ValueError(
                    "word reference orders must align with rows [B,W]")
            committed_orders = torch.where(valid, orders, torch.full_like(orders, -1))
        else:
            committed_orders = None
        # Publish the complete handoff only after every column is validated.
        for name, value in (('rows', committed_rows), ('presences', committed_presences),
                            ('mask', valid), ('evidence', committed_evidence), ('orders', committed_orders)):
            object.__setattr__(self, '_word_reference_' + name, value)
        return committed_presences

    def _publish_symbol_snapshot(self, event, *,
                                 prior_symbolic=None, language_plan=None):
        """Return an SS-owned transient result carrier for one peer tick.

        The carrier has no parameters and is intentionally not registered as a
        second state path.  Its event is a zero-copy reference to ``event``,
        the symbols' lanes ``[B, T, 2]``: no place or time is copied to it.
        """
        if not torch.is_tensor(event):
            return None
        payload = event.unsqueeze(1) if event.dim() == 2 else event
        if payload.dim() != 3:
            return None
        sub = SubSpace(
            inputShape=(int(payload.shape[1]), int(payload.shape[-1])),
            outputShape=(int(payload.shape[1]), int(payload.shape[-1])),
            nInputDim=int(payload.shape[-1]), nOutputDim=int(payload.shape[-1]))
        object.__setattr__(sub, "_owner_space", self)
        sub.commit_event(self, payload)
        if prior_symbolic is not None:
            prior = (prior_symbolic.materialize(mode="event")
                     if hasattr(prior_symbolic, "materialize")
                     else prior_symbolic)
            object.__setattr__(sub, "_prior_symbolic_snapshot", prior)
        if language_plan is not None:
            object.__setattr__(sub, "_language_plan", language_plan)
        return sub

    def forward_concept_to_symbol(self, concept_sub, *, prior_symbolic=None,
                                  language_plan=None):
        """The symbols' two lanes, ``[B, T, 2]``, read from a concept field.

        The carrier's field ``_concept_activations`` (``[S, B, L, 2]``) is
        read by the symbols' Pi (:meth:`ConceptualSpace.symbol_lanes`): each
        symbol's lanes are the product of its members' lanes. The leg holds
        no code, place or time (a symbol has no dimensions), and the
        gradient flows through the field. ``leg._symbol_ids`` (``[B, T]``,
        ``-1`` for none) names each row's symbol. A carrier with no field,
        or a field that holds no symbol, gives no leg.
        """
        if concept_sub is None or torch.is_tensor(concept_sub):
            return None
        acts = getattr(concept_sub, '_concept_activations', None)
        owner = getattr(self, 'conceptualSpace', None)
        if not torch.is_tensor(acts) or owner is None:
            return None
        lanes, ids = owner.symbol_lanes(
            acts, getattr(concept_sub, '_concept_inventory_rows', None),
            when=getattr(concept_sub, '_concept_when', None))
        if not lanes.shape[1]:
            return None
        leg = self._publish_symbol_snapshot(
            lanes, prior_symbolic=prior_symbolic, language_plan=language_plan)
        object.__setattr__(leg, '_symbol_ids', ids)
        return leg


# The historical ``SymbolSpace = SymbolSubSpace`` alias (retired Phase G of
# doc/specs/2026-05-21-wordsubspace-stm-layer-refactor.md) is now a REAL
# container Space (``SymbolSpace`` above) that OWNS the SymbolSubSpace. The XML
# config section name ``<SymbolSpace>`` is preserved unchanged.


class ChunkLayer(SynthesizeLayer):
    """One-release diagnostic alias for the structural operation."""
    def __init__(self, *args, **kwargs):
        raise ValueError('ChunkLayer is retired; use SynthesizeLayer and analyze')

    @staticmethod
    def peel(*args, **kwargs):
        raise ValueError('ChunkLayer.peel is retired; use SynthesizeLayer.peel')


class WhatLayer(AskLayer):
    """One-release diagnostic alias; lexical wh words keep their spelling."""
    def __init__(self, *args, **kwargs):
        raise ValueError('WhatLayer is retired; use AskLayer')
