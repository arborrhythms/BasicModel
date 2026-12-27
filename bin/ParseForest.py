"""The close's single host view of chooser-written STM pair heads.

The operation journal labels a pair's execution interface and numerical
column. Only the pair references determine its operands and roots; no
shift/reduce stack is replayed to discover a parse.
"""
from Memory import OCCURRENCE, SYMBOL, RELATION


def validate_catalog(binary, unary):
    """Validate immutable execution interfaces when the catalogs are attached."""
    from PartsOfSpeech import operation_name
    interfaces = set()
    for rules in (binary, unary):
        for rule in rules:
            key = operation_name(rule), rule.canonical, rule.kernel_index
            if key in interfaces:
                raise ValueError('the operator seat has no unique declared execution interface')
            interfaces.add(key)
    return binary, unary


def held(run):
    """The delimiter units of one held run, by their percept rows."""
    return tuple(row for row in run if row >= 0)


class ParseForest:
    """``runs``: by unit, the delimiter units read after it (slot ``u + 1``)
    and before the first (slot 0), as ``unit_runs`` holds them. A composed
    node holds the runs between its children (``between``). A delimiter
    read as a leaf contributes its own percept at its traversal position.
    The sentence holds the runs before its first leaf, after its last
    and between roots.

    A leaf is named by its reading (``words[word]``), whatever was read
    there: a word, or beyond the words a place of the scene. Only where
    it lies tells them apart. A place of the scene is an operand like any
    other; it stands in no run of delimiters, which are read between
    words, so it has no extent among them."""
    def __init__(self, actions, records, words, pairs, roots, columns, language, runs=None, *, depths=None):
        from PartsOfSpeech import operation_name
        self.actions = actions
        self.steps = [tuple(row) for row in records]
        self.columns = columns
        self.depths = depths
        self.word_actions = {word: at for at, (kind, _, word) in enumerate(self.steps) if kind == 0}
        self.operands = [()] * len(self.steps)
        self.parents = [None] * len(self.steps)
        self.visits = tuple(at for at, (kind, _, _) in enumerate(self.steps) if kind in (0, 1, 2))
        # A later fixation can revisit a source position. Resolve a pair
        # against the occurrence available when its operator was written.
        sites = {}
        if len(self.word_actions) != len(words):
            raise ValueError('a parse must contain every read occurrence exactly once')
        catalogs = {1: language._compose_binary_rules, 2: language._compose_unary_rules}
        for at in self.visits:
            kind, local, word = self.steps[at]
            if kind == 0:
                sites[OCCURRENCE, words[word]] = at
                continue
            column = self.columns[at]
            parent = pairs[2 * column + 1]
            expected = language.parts_of_speech.seats[operation_name(catalogs[kind][local])].concept
            if tuple(parent[0]) != (SYMBOL, expected):
                raise ValueError('parse operator does not match its numerical journal')
            operand = parent[1]
            children = pairs[2 * column] if tuple(operand) == (RELATION, 2 * column) else [operand]
            self.operands[at] = tuple(sites[tuple(child)] for child in children)
            for child in self.operands[at]:
                self.parents[child] = at
            sites[RELATION, 2 * column + 1] = at
        self.roots = tuple(sites[tuple(root)] for root in roots if root[0])
        self.units = tuple(words)
        self.runs = None if runs is None else tuple(map(held, runs))
        self.between, self.before, self.after, self.between_roots = {}, (), (), ()
        # The runs are held by unit of the text; a reading past them is not one.
        self.spoken = tuple(words) if self.runs is None else tuple(
            unit for unit in words if unit + 1 < len(self.runs))
        if self.runs is not None and self.spoken:
            self._hold_runs(self.runs)

    def _hold_runs(self, runs):
        # Slot u holds the run starting at source unit u. A pushed
        # delimiter travels with its leaf, even across a transposition.
        # Runs without pushed leaves retain their original edge placement.
        units = set(self.spoken)
        self._leaf_runs = {}
        edges = []
        for start, run in enumerate(runs):
            edge = []
            for offset, percept in enumerate(run):
                unit = start + offset
                if unit in units:
                    self._leaf_runs[unit] = (percept,)
                else:
                    edge.append(percept)
            edges.append(tuple(edge))
        self._edges = edges
        extent = {}
        for at in self.visits:
            kind, _, word = self.steps[at]
            if kind == 0:
                if self.units[word] in units:
                    extent[at] = (self.units[word],) * 2
                continue
            children = [extent[child] for child in self.operands[at] if child in extent]
            if children:
                extent[at] = (children[0][0], children[-1][1])
            self.between[at] = self._joined(children)
        roots = [extent[root] for root in self.roots if root in extent]
        self.between_roots = self._joined(roots)
        self.before = edges[0] + (self._leaf_runs.get(roots[0][0], ()) if roots else ())
        self.after = edges[max(units) + 1]

    def _joined(self, children):
        """Use traversal endpoints, including the right child's leading delimiter."""
        return tuple((self._edges[left[1] + 1] if right[0] > left[1] else ())
                     + self._leaf_runs.get(right[0], ())
                     for left, right in zip(children, children[1:]))

    def pair_runs(self, pairs, units):
        """The run each of ``pairs`` holds, written in order (a relation
        operand indexes an earlier pair; ``units`` maps an occurrence's name
        to its unit). Use the same joins as the surface walk. An operator
        symbol contributes no surface run."""
        extent, out = [], []
        spoken = set(self.spoken)
        def span(ref):
            kind, value = ref
            if kind == RELATION:
                return extent[value]
            return (units[value],) * 2 if kind == OCCURRENCE and units.get(value) in spoken else None
        for left, right in pairs:
            a, b = span(left), span(right)
            out.append(self._joined((a, b))[0] if a and b else ())
            found = [x for x in (a, b) if x]
            extent.append((found[0][0], found[-1][1]) if found else None)
        return out

    @property
    def forest(self):
        nodes = {}
        for at in self.visits:
            kind, local, word = self.steps[at]
            nodes[at] = ((kind, word) if kind == 0 else
                         (kind, local, at, *(nodes[child] for child in self.operands[at])))
        return tuple(nodes[at] for at in self.roots)

    def validate_interfaces(self, language):
        catalogs = language._compose_binary_rules, language._compose_unary_rules
        checked = getattr(language, '_parse_interfaces', None)
        if checked is None or any(a is not b for a, b in zip(checked, catalogs)):
            # Small independent fixtures can attach their own catalogs.
            validate_catalog(*catalogs)
        for kind, local, _ in self.steps:
            if kind == 3 and len(catalogs[0][local].lhs.split(',')) != 2:
                raise ValueError('an unconsumed operator must be a declared transposition')


def native(program):
    index = getattr(program, 'action_index', program)
    return index if isinstance(index, ParseForest) else None


def visits(program):
    """Native pair traversal; isolated legacy fixtures keep their old records."""
    index = native(program)
    if index is not None:
        return ((at, index.steps[at]) for at in index.visits)
    from ReadingIndex import steps
    return enumerate(steps(program))
