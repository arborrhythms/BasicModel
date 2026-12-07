"""Standing order (Alec, 2026-12-07): what is outside the conceptual space
reaches a concept by its symbol or its percept, each of which has a
``.where``, the place of its own activation on the subjective field, and
never by the concept itself.

Two things are held here. Every symbol and every basic percept has a place
in the model's where registry. And the code outside the conceptual space
that still turns a concept's name into its row (``_concept_row_of``) is
counted file by file against the count of the day the order was given: a
file may fall and none may rise, and a file that falls is lowered here in
the same commit, so the count only goes down."""
import glob
import os
import re

import torch

#: The modules of the conceptual space itself, which hold the concepts.
CONCEPTUAL = {'Spaces.py', 'Layers.py', 'Symbols.py', 'SigmaPi4.py'}

#: Uses of ``_concept_row_of`` outside them, at ``6d13d1f581`` (2026-12-07), with
#: the three item 1.3 brought in its merge of that day (``Extension.py`` two,
#: ``FieldProjection.py`` one), written before the order.
HELD = {
    'Assessment.py': 2,
    'BindingAnswers.py': 1,
    'Comprehension.py': 2,
    'ConceptHierarchy.py': 5,
    'ConceptIndex.py': 1,
    'ConceptLessons.py': 1,
    'ConceptPlacement.py': 7,
    'ConceptTrust.py': 8,
    'DefinitionFold.py': 2,
    'ExtendedRecall.py': 2,
    'Extension.py': 2,
    'FamiliarTier.py': 10,
    'FieldProjection.py': 4,
    'Generative.py': 1,
    'GroundedSequence.py': 3,
    'IdentityRows.py': 3,
    'IndependentComponents.py': 1,
    'Interpret.py': 11,
    'Intuition.py': 4,
    'MemberRead.py': 2,
    'Memory.py': 3,
    'MereologicalCodes.py': 3,
    'ModelAttention.py': 1,
    'Models.py': 13,
    'NumericPercepts.py': 1,
    'Output.py': 2,
    'OutputOccurrences.py': 1,
    'PartClosing.py': 3,
    'PartsOfSpeech.py': 12,
    'PerceptCollections.py': 3,
    'PrependedSymbols.py': 2,
    'Priming.py': 3,
    'ReadingMemory.py': 1,
    'ReferenceClose.py': 4,
    'ScalarPercepts.py': 4,
    'StructureRead.py': 2,
    'SymbolCone.py': 2,
    'WordConceptPool.py': 1,
}


def test_no_file_outside_the_conceptual_space_gains_an_access_by_concept():
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bin')
    found = {}
    for path in sorted(glob.glob(os.path.join(here, '*.py'))):
        name = os.path.basename(path)
        if name in CONCEPTUAL:
            continue
        with open(path) as source:
            count = len(re.findall(r'_concept_row_of\(', source.read()))
        if count:
            found[name] = count
    assert found == HELD, {name: (HELD.get(name, 0), found.get(name, 0))
                           for name in sorted(set(found) | set(HELD)) if found.get(name, 0) != HELD.get(name, 0)}


def test_every_symbol_and_every_basic_percept_has_a_where(tmp_path, monkeypatch):
    from test_item17_places import model_for
    model = model_for(tmp_path, monkeypatch)
    try:
        registry = model.where_registry
        owner = model._concept_owner()
        rows = torch.arange(owner.nVectors)
        for name, indices in (('symbols', rows), ('parts', torch.arange(1)), ('wholes', torch.arange(1))):
            lo, hi = registry.slices[name][:2]
            assert hi - lo >= len(indices), name
            where = registry.encode(name, indices)
            # Each has a place of its own: decoded, its address is in its range and no two share one.
            address = registry.decode(where).reshape(-1)
            assert bool(((address >= lo) & (address < hi)).all()), name
            assert len(set(address.tolist())) == len(indices), name
    finally:
        model.End()
