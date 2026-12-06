"""Execution phases declared by the grammar, independent of model sizes."""
from dataclasses import dataclass

FIELD = frozenset(('intersection', 'union', 'not'))
# These are per-space substrate folds, not symbolic choices. The default
# dense numeric body still dispatches its declared pi/sigma layers.
SUBSTRATE = frozenset(('pi', 'sigma'))


@dataclass(frozen=True)
class GrammarPhases:
    vector: bool
    interpret: bool
    operators: frozenset

    @property
    def per_word(self):
        return self.vector

    @classmethod
    def configured(cls):
        from Language import TheGrammar, is_reference_rule
        TheGrammar._ensure_configured()
        # Naming fires no host layer: its rule declares no phase.
        names = frozenset(rule.method_name for rule in TheGrammar.rules
                          if rule.method_name and not is_reference_rule(TheGrammar, rule))
        return cls(bool(names - FIELD - SUBSTRATE),
                   'interpret' in names, names)
