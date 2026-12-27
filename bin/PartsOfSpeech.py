"""Formal argument concepts learned from kept word members in conceptual space."""

from collections.abc import Mapping
from contextlib import contextmanager
import math

import torch
from torch import nn

FIXED_OPERATIONS = frozenset(('symbolize', 'interpret', 'sign', 'bind', 'part', 'whole',
    'equal', 'generic', 'implies', 'assertPart'))
CLASS_CONTIGUITY_COSINE = math.cos(math.radians(15.))


def operation_name(rule):
    return getattr(rule, 'surface_name', None) or getattr(rule, 'method_name', None)


def operation_names(rules):
    return tuple(dict.fromkeys(operation_name(rule) for rule in rules if operation_name(rule)))


def formal_arguments(rules):
    arguments = set()
    for rule in rules:
        name = operation_name(rule)
        if not name:
            continue
        outputs = tuple(part.strip() for part in rule.lhs.split(',') if part.strip())
        for face, symbols in (('argin', rule.rhs_symbols), ('argout', outputs)):
            arguments.update(f'{name}_{face}{i+1}' for i in range(len(symbols)))
    return tuple(sorted(arguments))


def order_reservations(grammar):
    """The fixed declared seats, grouped by their declared concept order: the
    thought operations at zero; the grammar's formal arguments at one; the
    operators at two."""
    return (sum(operation.predicate_identity is None for operation in grammar.thought_operations),
            len(formal_arguments(grammar.rules_upward)),
            len(operation_names(grammar.rules_upward)))


def flow_mask(rule):
    """§2b: input-role bits whose words occupy a single result.

    Heads select an operand, not a word within that operand. Symmetric
    results retain every lexical occurrence; clauses retain none.
    """
    name = rule.method_name
    if name in ('intersection', 'union', 'conjunction', 'disjunction', 'product', 'sum',
                'add', 'subtract', 'multiply', 'divide'):
        return 3
    if name in ('not', 'non', 'measure', 'is', 'is_not', 'measure_rel', 'measure_lp', 'collapse'):
        return 1
    if (name in ('equal', 'part', 'whole', 'implies', 'generic',
                 'assertPart')
            or getattr(rule, 'clause_form', None) in ('S', 'implies')):
        return 0
    head = int(getattr(rule, 'head_role', 0) or 0)
    return 1 << (head - 1) if head else 0


class ArgumentIndex(Mapping):
    """Read-only catalogue positions, derived from the grammar's tuple."""

    def __init__(self, names):
        self.names = names

    def __getitem__(self, name):
        try:
            return self.names.index(name)
        except ValueError:
            raise KeyError(name) from None

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


class ArgumentSeats(Mapping):
    """Read-only grammar-order view of the allocator's formal arguments."""

    def __init__(self, names, space):
        self.names = names
        self.space = space

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(name)
        return self.space()._concept_allocator.formal_arguments[name]

    def __iter__(self):
        return iter(self.names)

    def __len__(self):
        return len(self.names)


class OperationCounts(Mapping):
    """Reporting view of the grammar-aligned counter column."""

    def __init__(self, names, counts):
        self.names = names
        self.counts = counts

    def __getitem__(self, name):
        return int(self.counts[self.names.index(name)]) if name in self.names else 0

    def __setitem__(self, name, value):
        if type(value) is not int or value < 0:
            raise ValueError('invalid kept operation count')
        self.counts[self.names.index(name)] = value

    def __iter__(self):
        return (name for name, n in zip(self.names, self.counts.tolist()) if n)

    def __len__(self):
        return int(self.counts.count_nonzero())


class PartsOfSpeech(nn.Module):
    """Declared argument concepts in the native concept hierarchy.

    Kept members teach centroids and confidence. There is no word-by-role
    frequency table, probability simplex, or exclusive category assignment.
    """
    VERSION = 4

    def __init__(self, arguments, space=None):
        super().__init__()
        self.arguments = tuple(arguments)
        if len(set(self.arguments)) != len(self.arguments):
            raise ValueError('formal argument names must be unique')
        self.index = ArgumentIndex(self.arguments)
        self.operations = tuple(dict.fromkeys(name.rsplit('_argin', 1)[0]
            for name in self.arguments if '_argin' in name))
        # Reporting only. Occupation, fit and chooser reads use native seats.
        self.register_buffer('_usage', torch.zeros(len(self.operations), dtype=torch.long), persistent=False)
        self.register_buffer('_unbound_ids', torch.empty(0, dtype=torch.long), persistent=False)
        self._space = None
        self._revision = 0
        self.frozen = False
        self.register_buffer('_value_arguments', torch.empty(0, 0), persistent=False)
        self.register_buffer('_argument_rows', torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer('_operation_symbols', torch.empty(0, dtype=torch.long), persistent=False)
        self._value_start = self._value_width = 0
        if space is not None:
            self.bind(space)

    @property
    def uses(self):
        return OperationCounts(self.operations, self._usage)

    @property
    def concepts(self):
        if self._space is not None:
            return ArgumentSeats(self.arguments, self._space)
        return dict(zip(self.arguments, self._unbound_ids.tolist()))

    @concepts.setter
    def concepts(self, values):
        if self._space is not None or set(values) != set(self.arguments):
            raise ValueError('only unbound grammar seats may be initialized')
        self._unbound_ids = self._usage.new_tensor([values[name] for name in self.arguments])

    def bind(self, space):
        import weakref
        previous = None if self._space is None else self._space()
        if previous is space:
            return
        if previous is not None:
            from Spaces import _concept_alloc_of
            if _concept_alloc_of(previous) is not _concept_alloc_of(space):
                saved = _concept_alloc_of(space).formal_arguments
                if any(saved.get(name) != cid for name, cid in self.concepts.items()):
                    raise ValueError('argument concepts cannot move between unrelated concept owners')
        # Construction reserves the grammar's seats in their order blocks.
        # Binding fills those fixed slices without moving their boundaries.
        space.prebuild_formal_arguments(self.arguments)
        self._space = weakref.ref(space)
        self._argument_rows = torch.tensor([space._concept_row_of(self.concepts[name])
            for name in self.arguments], device=space.similarity_codebook.W.device, dtype=torch.long)
        from OperationSeats import OperationSeats
        self.seats = OperationSeats(space, self.operations)
        self._operation_symbols = torch.tensor([self.seats[name].concept for name in self.operations],
            device=space.similarity_codebook.W.device, dtype=torch.long)
        self._revision += 1
        self.prepare_values()

    @torch.no_grad()
    def prepare_values(self):
        """Stage the arguments' extensions in the words' space."""
        if torch.compiler.is_compiling() and getattr(self, '_value_arguments', None) is not None:
            return
        if self._space is None or self._space() is None or not self.arguments:
            return
        owner = self.owner
        bank = owner.similarity_codebook
        derived = getattr(bank, 'mereology', None)
        value_start = 0 if derived is None else derived.percept_event_width
        alloc = owner._concept_allocator
        parts = getattr(alloc, 'parts', None)
        positions = bank.W if derived is None else derived.placement
        lengths = bank.trust.lengths
        layer = alloc.layer() if hasattr(alloc, 'layer') else None
        key = (
            self.revision,
            None if parts is None else parts.symbol_revision,
            None if parts is None else parts._topology_revision,
            None if parts is None else id(parts.truth_plus),
            None if parts is None else parts.truth_plus._version,
            None if layer is None else getattr(layer, '_record_revision', 0),
            id(lengths), getattr(lengths, '_version', None),
            id(positions), getattr(positions, '_version', None),
            value_start,
        )
        if (self.__dict__.get('_value_arguments_cache_key') == key
                and getattr(self, '_value_arguments', None) is not None):
            return
        self._value_start = value_start
        from ConceptHierarchy import extension
        self._value_arguments = torch.stack([extension(owner, self.concepts[name])
            for name in self.arguments]) * self.radii()[:, None]
        self._value_width = self._value_arguments.shape[-1]
        self.__dict__['_value_arguments_cache_key'] = key

    def value_scores(self, values):
        """Candidate coverage in the same normalized meaning coordinates."""
        if not self._value_width:
            return values.new_zeros(*values.shape[:-1], len(self.arguments))
        direction = torch.nn.functional.normalize(
            values[..., self._value_start:self._value_start+self._value_width], dim=-1)
        args = self._value_arguments
        if torch.compiler.is_compiling():
            args_dev = args.to(values)
        else:
            key = (id(args), getattr(args, '_version', None), values.device, values.dtype)
            cached = self.__dict__.get('_value_arguments_dev_cache')
            if cached is not None and cached[0] == key:
                args_dev = cached[2]
            else:
                args_dev = args.to(values)
                self.__dict__['_value_arguments_dev_cache'] = (key, args, args_dev)
        # Keep each width reduction intact, but limit the broadcast to a
        # fixed number of seats at a time. Tree reads have padded STM capacity
        # and occupancy can change on every compiled round.
        width = min(direction.shape[-1], args_dev.shape[-1])
        rows = direction[..., :width].reshape(math.prod(direction.shape[:-1]), width)
        arguments = args_dev[..., :width]
        meet = torch.cat([
            torch.minimum(block[:, None, :], arguments).sum(-1)
            for block in rows.split(128)
        ], dim=0)
        mass = arguments.sum(-1)
        scores = torch.where(mass > 0, meet / torch.where(mass > 0, mass, 1.), 0.)
        return scores.reshape(*direction.shape[:-1], arguments.shape[0])

    @property
    def owner(self):
        space = None if self._space is None else self._space()
        if space is None:
            raise ValueError('formal argument concepts require their native concept owner')
        return space

    def members(self, argument):
        if argument not in self.arguments:
            raise ValueError(f'undeclared formal argument: {argument}')
        from ConceptHierarchy import members
        return members(self.owner, self.concepts[argument])

    def order_of(self, word):
        return self.owner._concept_allocator.order_of(int(word))

    def _direction(self, identity):
        from ConceptHierarchy import direction
        return direction(self.owner, identity)

    def radii(self):
        bank = self.owner.similarity_codebook
        rows = [self.owner._concept_row_of(self.concepts[name]) for name in self.arguments]
        return bank.trust.lengths[rows, 0]

    def similarities(self, word):
        if not self.arguments or int(word) < 0 or self.owner._concept_row_of(int(word)) is None:
            return self.owner.similarity_codebook.W.new_zeros(len(self.arguments))
        from ConceptHierarchy import fit
        return torch.stack([fit(self.owner, int(word), self.concepts[name]) for name in self.arguments])

    def argument_scores(self, words, like):
        if not self.arguments or not words.numel():
            return like.new_zeros(*words.shape, len(self.arguments))
        from ConceptHierarchy import extension
        from IdentityRows import meet_ratios
        owner = self.owner
        bank = owner.similarity_codebook
        derived = getattr(bank, 'mereology', None)
        positions = bank.W if derived is None else derived.placement
        parts = getattr(owner._concept_allocator, 'parts', None)
        if torch.compiler.is_compiling():
            rows_arg = self._argument_rows.to(bank.trust.lengths.device)
            arg_values = (
                torch.stack([extension(owner, self.concepts[name]) for name in self.arguments])
                * bank.trust.lengths[rows_arg, 0][:, None]
            ).to(device=like.device, dtype=like.dtype)
        else:
            lengths = bank.trust.lengths
            key = (
                self.revision,
                None if parts is None else parts.symbol_revision,
                id(lengths), getattr(lengths, '_version', None),
                id(positions), getattr(positions, '_version', None),
                like.device, like.dtype,
            )
            cached = self.__dict__.get('_argument_fit_dev_cache')
            if cached is not None and cached[0] == key:
                arg_values = cached[3]
            else:
                rows_arg = self._argument_rows.to(lengths.device)
                arg_values = (
                    torch.stack([extension(owner, self.concepts[name]) for name in self.arguments])
                    * lengths[rows_arg, 0][:, None]
                ).to(device=like.device, dtype=like.dtype)
                self.__dict__['_argument_fit_dev_cache'] = (key, lengths, positions, arg_values)
        flat = words.reshape(-1)
        ids_dev = flat.to(device=positions.device, dtype=torch.long)
        rows = owner._concept_allocator.layer(0).concept_rows(ids_dev.clamp_min(0))
        valid = (ids_dev >= 0) & (rows >= 0)
        vecs = positions.index_select(0, rows.clamp_min(0)).detach().to(device=like.device, dtype=like.dtype)
        dirs = torch.nn.functional.normalize(vecs, dim=-1)
        scores = meet_ratios(dirs[:, None, :], arg_values[None, :, :])[0]
        scores = torch.where(valid.to(like.device)[:, None], scores, 0.)
        return scores.reshape(*words.shape, len(self.arguments))

    def expected_arguments(self, read, like):
        """Positive presence of each argument in this place's causal forecast."""
        if read is None or read.identities is None:
            return like.new_zeros(like.shape[0], len(self.arguments))
        rows = self._argument_rows.to(read.identities)
        addresses = read.identities
        if addresses.ndim == 1:
            addresses = addresses[None].expand(read.expected.shape[0], -1)
        matches = rows[None, :, None] == addresses[:, None, :]
        return (read.expected[..., 0][:, None] * matches).sum(-1).detach().to(like)

    def add(self, word, argument, order=None):
        if self.frozen or int(word) <= 0:
            return
        if argument not in self.arguments:
            raise ValueError(f'undeclared formal argument: {argument}')
        # The flat chart still counts kept operation uses. Its formal seats
        # share order zero with the words and cannot collect lower members.
        if self.owner._zero_order_only:
            return
        from ConceptHierarchy import observe_member
        observe_member(self.owner, self.concepts[argument], int(word))
        self._revision += 1

    @property
    def revision(self):
        owner = None if self._space is None else self._space()
        bank = None if owner is None else owner.similarity_codebook
        derived = None if bank is None else getattr(bank, 'mereology', None)
        return (id(self), self._revision, None if bank is None else (bank.trust.revision,
            bank.trust.views._version, bank.W._version if derived is None else derived.placement._version))

    def operation(self, name):
        """Definiteness is separability times evidence; tightness remains radius."""
        from ConceptHierarchy import can_observe
        key = self.revision
        if getattr(self, '_measurement_revision', None) != key:
            self._measurement_cache = {}
            self._measurement_revision = key
        if name in self._measurement_cache:
            return self._measurement_cache[name]
        fixed = self.seats[name].fixed if self._space is not None else name in FIXED_OPERATIONS
        arguments = tuple(arg for arg in self.arguments if arg.startswith(name+'_argin'))
        if not arguments and not fixed:
            raise ValueError(f'operation has no declared formal arguments: {name}')
        measurable = self._space is not None and can_observe(self.owner)
        details = {}
        for argument in arguments:
            members = self.members(argument) if self._space is not None else ()
            views = (int(self.owner.similarity_codebook.trust.views[
                self.owner._concept_row_of(self.concepts[argument])]) if self._space is not None else 0)
            separation = 0.
            if measurable and members:
                direction = self._direction(self.concepts[argument])
                competitors = [self.index[other] for other in self.arguments
                    if other != argument and self.members(other) and
                    float(direction @ self._direction(self.concepts[other])) < CLASS_CONTIGUITY_COSINE]
                scores = torch.stack([self.similarities(member) for member in members])
                own = scores[:, self.index[argument]]
                wins = ((own[:, None] > scores[:, competitors]).all(-1) if competitors
                        else torch.ones_like(own, dtype=torch.bool))
                if float(own.sum()) > 0:
                    separation = float(own[wins].sum() / own.sum())
            evidence = -math.expm1(-views/self.owner.similarity_codebook.trust.trust_views) if measurable else 0.
            details[argument] = dict(d_j=separation, views_j=views,
                definiteness_j=separation*evidence if measurable else None)
        definiteness = tuple(details[arg]['definiteness_j'] for arg in arguments)
        result = dict(uses=self.uses[name], arguments=arguments, definiteness=definiteness,
                    argument_measurements=details, measurable=measurable)
        self._measurement_cache[name] = result
        return result

    def operation_index(self, name):
        if name not in self.operations:
            raise ValueError(f'operation absent from argument catalogue: {name}')
        return self.operations.index(name)

    def observe_use(self, name, operands):
        if self.frozen:
            return
        if name not in self.operations:
            raise ValueError(f'undeclared kept operation: {name}')
        for i, carried in enumerate(operands):
            argument = f'{name}_argin{i+1}'
            if argument not in self.arguments:
                raise ValueError(f'undeclared formal argument: {argument}')
            for word in carried:
                self.add(word, argument)
        self._usage[self.operation_index(name)].add_(1)
        self._revision += 1

    @contextmanager
    def batch_word_ids(self, programs):
        """Transfer kept programs' word_ids once across a batch when not frozen."""
        if self.frozen:
            yield
            return
        sources = [p.word_ids for p in programs
                   if p is not None and p.word_ids is not None and not getattr(p, 'empty_lexicon', False)]
        if len(sources) < 2 or all(t.device.type == 'cpu' for t in sources):
            yield
            return
        lengths = [int(t.numel()) for t in sources]
        flat = torch.cat([t.detach().reshape(-1) for t in sources]).cpu().tolist()
        cached = {}
        offset = 0
        for tensor, length in zip(sources, lengths, strict=True):
            version = None if torch.compiler.is_compiling() or tensor.is_inference() else tensor._version
            cached[id(tensor)] = (tensor, version, flat[offset:offset + length])
            offset += length
        previous = getattr(self, '_cached_word_ids', None)
        self._cached_word_ids = cached
        try:
            yield
        finally:
            self._cached_word_ids = previous

    def observe_kept(self, program, binary_rules, unary_rules, *, field=None, stream=0, placements=None,
                     nodes=(), preview=False):
        """Teach the argument concepts from a kept program. ``nodes`` are
        the leaf positions that stand for a fragment (``FragmentRead``): no
        word fills a seat there."""
        if self.frozen or program is None:
            return field
        occupied = {}
        if program.word_ids is None:
            words = [None] * len(program.leaves)
        elif getattr(program, 'empty_lexicon', False):
            words = [-1] * len(program.leaves)
        else:
            cached = getattr(self, '_cached_word_ids', None)
            entry = None if cached is None else cached.get(id(program.word_ids))
            if (not torch.compiler.is_compiling() and entry is not None and entry[0] is program.word_ids
                    and (program.word_ids.is_inference() or entry[1] == program.word_ids._version)):
                words = entry[2]
            else:
                words = program.word_ids.detach().cpu().tolist()
        if nodes:
            words = [None if position in nodes else word for position, word in enumerate(words)]
        stack = []
        operators = []
        from ParseForest import native, visits
        parse = native(program)
        carried_words, carried_operators = {}, {}
        for site, (kind, local, position) in visits(program):
            if kind < 0:
                break
            if kind == 0:
                if not 0 <= position < len(words):
                    raise ValueError('occupation journal has an invalid leaf')
                stack.append(() if words[position] is None else (position,))
                operators.append(set())
                carried_words[site], carried_operators[site] = stack[-1], operators[-1]
                continue
            if kind not in (1, 2, 3):
                raise ValueError('occupation journal has an invalid operation kind')
            rules = unary_rules if kind == 2 else binary_rules
            if not 0 <= local < len(rules):
                raise ValueError('occupation journal has an invalid operation')
            rule = rules[local]
            field_bind = kind == 1 and rule.method_name == 'bind'
            if field_bind:
                position = 0
            if parse is not None:
                children = parse.operands[site]
                operands = [carried_words[child] for child in children]
            elif kind == 2 or field_bind:
                if not 0 <= position < len(stack):
                    raise ValueError('occupation journal has an invalid unary position')
                at = len(stack) - 1 - position
                operands = [stack[at]]
            else:
                if len(stack) < 2:
                    raise ValueError('occupation journal underflows')
                operands = stack[-2:]
            name = operation_name(rule)
            descendants = (set().union(*(carried_operators[child] for child in children)) if parse is not None else
                           operators[at] if kind == 2 or field_bind else set().union(*operators[-2:]))
            current = descendants | {name}
            word_operands = [tuple(words[position] for position in carried) for carried in operands]
            if not preview:
                self.observe_use(name, word_operands)
                self.observe_seat(name, word_operands)
            for i, carried in enumerate(operands):
                for position in carried:
                    occupied.setdefault(position, set()).add(f'{name}_argin{i+1}')
            mask = flow_mask(rule)
            results = operands[::-1] if kind == 3 else [tuple(
                word for i, carried in enumerate(operands) if mask & (1 << i)
                for word in carried)]
            for i, carried in enumerate(results):
                for position in carried:
                    if not preview:
                        self.add(words[position], f'{name}_argout{i+1}')
                    occupied.setdefault(position, set()).add(f'{name}_argout{i+1}')
            if parse is not None:
                carried_words[site], carried_operators[site] = results[0], current
            elif kind == 2 or field_bind:
                stack[at] = results[0]
                operators[at] = current
            else:
                stack[-2:] = results
                operators[-2:] = [set(current) for _ in results]

        if not preview:
            if placements is None:
                self._place_groups(words, occupied)
            elif placements is not False:
                placements.append((words, occupied))
        return self._occupied_field(field, program, words, occupied, stream, preview=preview) if field is not None else None

    def _place_groups(self, words, occupied):
        owner = self.owner
        derived = getattr(owner.similarity_codebook, 'mereology', None)
        if derived is None:
            return
        groups, present = [], {}
        for position, arguments in occupied.items():
            word = words[position]
            if word < 0:
                continue
            all_arguments = [self.concepts[name] for name in self.arguments if word in self.members(name)]
            groups.append((tuple(owner._concept_row_of(self.concepts[name]) for name in sorted(arguments)),
                           tuple(owner._concept_row_of(cid) for cid in all_arguments),
                           ('word',owner._concept_row_of(word))))
            for name in arguments:
                present.setdefault(name, set()).add(word)
        for name, members in present.items():
            groups.append((tuple(owner._concept_row_of(cid) for cid in sorted(members)),
                           tuple(owner._concept_row_of(cid) for cid in self.members(name)),
                           ('class',owner._concept_row_of(self.concepts[name]))))
        from Occurrence import sentence_key
        rows = [owner._concept_row_of(words[position]) for position in occupied if words[position] >= 0]
        key = sentence_key([derived.content_key(row) for row in rows if row is not None])
        derived.place_groups(groups, key)


    def _occupied_field(self, field, program, words, occupied, stream, *, preview=False):
        """Keep the word evidence and place; only the concept address changes."""
        from Understanding import ConceptualField
        from Extension import _coordinates, _resident
        source = field.concept_ids
        classes = source.new_tensor(tuple(self.concepts.values()))
        if not torch.compiler.is_compiling():
            live = source >= 0
            live_source = source[live]
            live_evidence = field.evidence[live]
            ids, inverse = torch.cat((live_source, classes)).unique(sorted=True, return_inverse=True)
            rows = inverse[:len(live_source)]
            index = rows[:, None, None, None].expand_as(live_evidence)
            evidence = live_evidence.new_zeros(len(ids), *live_evidence.shape[1:]).scatter_reduce(
                0, index, live_evidence, 'amax', include_self=False)
            lookup = dict(zip(self.concepts, inverse[len(live_source):].split(1)))
        else:
            ids, inverse = _coordinates(torch.cat((source, classes)))
            # A negative id is a vacant seat. Repeated vacancies never compete
            # with evidence at an occupied concept.
            rows = inverse[:len(source)]
            index = rows[:, None, None, None].expand_as(field.evidence)
            evidence = field.evidence.new_zeros(len(ids), *field.evidence.shape[1:]).scatter_reduce(
                0, index, field.evidence, 'amax', include_self=False)
            lookup = dict(zip(self.concepts, inverse[len(source):].split(1)))
        places, times = field.where.clone(), field.when.clone()
        resident = _resident()
        for position, arguments in occupied.items():
            if words[position] is None or words[position] < 0:
                continue
            if program.word_extents is None:
                raise ValueError('kept argument evidence requires the word input extents')
            where = program.word_extents[position].to(places)
            matches = (places[stream] == where).all(-1)
            missing = ~matches.any()
            # First match wins. The last seat is reserved for a new
            # extent, and remains empty when the extent already exists.
            at = torch.cat((matches, matches.new_ones(1))).int().argmax().reshape(1)
            if resident or bool(missing):
                place = places.new_zeros(len(places), 1, 2)
                time = times.new_zeros(len(times), 1, 2)
                place[stream, 0] = torch.where(missing, where, 0)
                if program.symbol_when is not None:
                    from RowTime import encoder
                    tick = encoder().decode_index(program.symbol_when[position])
                    time[stream, 0] = torch.where(missing, torch.stack((tick, tick+1)).to(time), 0)
                places, times = torch.cat((places, place), 1), torch.cat((times, time), 1)
                evidence = torch.nn.functional.pad(evidence, (0, 0, 0, 1))
            pair = program.leaf_evidence[position].detach().to(evidence)
            for name in arguments:
                row = lookup[name]
                # The read is a copy: a view saved for backward and then
                # overwritten would tie the graph to itself, never freed.
                evidence[row, stream, at] = torch.maximum(evidence[row, stream, at].clone(), pair)
                if not preview:
                    address = self.owner._concept_row_of(self.concepts[name])
                    observed = self.owner._observed_knowing
                    observed[stream, address] = torch.maximum(observed[stream, address], pair)
        return ConceptualField(ids, evidence, places, times, field.percepts)

    @torch.no_grad()
    def observe_seat(self, name, operands):
        if self.frozen or self._space is None or self.owner._zero_order_only:
            return
        if any(word is not None and word > 0 for words in operands for word in words):
            concept = self.seats[name].concept
            for argument in self.arguments:
                if argument.startswith(name+'_'):
                    from ConceptHierarchy import observe_member
                    observe_member(self.owner, concept, self.concepts[argument])

    def collapse(self):
        directions = [self._direction(self.concepts[name]) for name in self.arguments]
        return [dict(left=a, right=b, cosine=float(directions[i] @ directions[j]))
                for i, a in enumerate(self.arguments) for j, b in enumerate(self.arguments) if j > i]

    def get_extra_state(self):
        from IndependentComponents import _pack_state
        from sys import intern
        # Pickle records string aliases. Canonical names make this tensor
        # depend on the grammar and counts, not how a restore allocated its
        # equal strings. The existing checkpoint schema stays unchanged.
        return _pack_state(dict(version=self.VERSION,
            arguments=tuple(intern(name) for name in self.arguments),
            concepts={intern(name): value for name, value in sorted(self.concepts.items())},
            operations=tuple(intern(name) for name in self.operations),
            uses={intern(name): count for name, count in sorted(zip(self.operations, self._usage.tolist())) if count}))

    def set_extra_state(self, value):
        from IndependentComponents import _unpack_state
        state = _unpack_state(value)
        if state['version'] != self.VERSION or tuple(state['arguments']) != self.arguments:
            raise ValueError('argument concept checkpoint schema does not match the grammar; replay its producer')
        if tuple(state['operations']) != self.operations or state['concepts'] != self.concepts:
            raise ValueError('argument concept identities differ from construction')
        if any(name not in self.operations or type(count) is not int or count < 0
               for name, count in state['uses'].items()):
            raise ValueError('invalid kept operation counts')
        self._usage.copy_(self._usage.new_tensor([state['uses'].get(name, 0) for name in self.operations]))
        self._revision += 1


def update_flow(words, choice, binary_flow, unary_flow):
    """Carry sums of word-to-argument scores with the newest-first STM.

    The sum preserves one direct score contribution per carried occurrence;
    it is not renormalized into a new phrase class.
    """
    _, K, _ = words.shape
    result = words
    # The flows are the grammar's tables, already on the device.
    binary_flow = torch.as_tensor(binary_flow, dtype=torch.long, device=words.device)
    unary_flow = torch.as_tensor(unary_flow, dtype=torch.long, device=words.device)
    if len(binary_flow) and K >= 2:
        mask = binary_flow[choice.local_op.clamp(0, len(binary_flow)-1)]
        selected = (words[:, 1:2] * ((mask & 1) != 0)[:, None, None]
                    + words[:, :1] * ((mask & 2) != 0)[:, None, None])
        folded = torch.cat((selected, words[:, 2:], torch.zeros_like(words[:, :1])), 1)[:, :K]
        result = torch.where((choice.applied & (choice.kind == 1) & (choice.stack_arity != 1 if choice.stack_arity is not None else True))[:, None, None], folded, words)
        swapped = torch.cat((words[:, :2].flip(1), words[:, 2:]), 1)
        result = torch.where((choice.applied & (choice.kind == 3))[:, None, None], swapped, result)
    if len(unary_flow):
        mask = unary_flow[choice.local_op.clamp(0, len(unary_flow)-1)]
        clear = choice.applied & (choice.kind == 2) & (mask == 0)
        position = torch.arange(K, device=words.device)[None] == choice.position[:, None]
        result = torch.where(clear[:, None, None] & position[..., None], 0., result)
    return result
