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
    node holds, between each two children, the run read after the left one
    (``between``); the sentence holds the runs before its first leaf and
    after its last (``before``, ``after``), and between its roots."""
    def __init__(self, actions, records, words, pairs, roots, columns, language, runs=None):
        from PartsOfSpeech import operation_name
        self.actions = actions
        self.steps = [tuple(row) for row in records]
        self.columns = columns
        self.word_actions = {word: at for at, (kind, _, word) in enumerate(self.steps) if kind == 0}
        self.operands = [()] * len(self.steps)
        self.parents = [None] * len(self.steps)
        self.visits = tuple(at for at, (kind, _, _) in enumerate(self.steps) if kind in (0, 1, 2))
        sites = {(OCCURRENCE, words[word]): at for word, at in self.word_actions.items()}
        if len(self.word_actions) != len(words):
            raise ValueError('a parse must contain every read occurrence exactly once')
        catalogs = {1: language._compose_binary_rules, 2: language._compose_unary_rules}
        for at in self.visits:
            kind, local, _ = self.steps[at]
            if kind == 0:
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
        if self.runs is not None and self.word_actions:
            self._hold_runs(self.runs)

    def _hold_runs(self, runs):
        extent = {}
        for at in self.visits:
            kind, _, word = self.steps[at]
            if kind == 0:
                extent[at] = (self.units[word],) * 2
                continue
            children = [extent[child] for child in self.operands[at] if child in extent]
            if children:
                extent[at] = (min(lo for lo, _ in children), max(hi for _, hi in children))
            self.between[at] = self._joined(runs, children)
        self.between_roots = self._joined(runs, [extent[root] for root in self.roots if root in extent])
        self.before = runs[0]
        self.after = runs[max(self.units) + 1]

    @staticmethod
    def _joined(runs, children):
        """The run read after each child where the next begins after it."""
        return tuple(runs[left[1] + 1] if right[0] > left[1] else ()
                     for left, right in zip(children, children[1:]))

    def pair_runs(self, pairs, units):
        """The run each of ``pairs`` holds, written in order (a relation
        operand indexes an earlier pair; ``units`` maps an occurrence's name
        to its unit): between two constituents the run read after the left
        where the right begins after it; none beside an operator."""
        extent, out = [], []
        def span(ref):
            kind, value = ref
            if kind == RELATION:
                return extent[value]
            return (units[value],) * 2 if kind == OCCURRENCE and value in units else None
        for left, right in pairs:
            a, b = span(left), span(right)
            out.append(self.runs[a[1] + 1] if a and b and b[0] > a[1] else ())
            found = [x for x in (a, b) if x]
            extent.append((min(x[0] for x in found), max(x[1] for x in found)) if found else None)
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
