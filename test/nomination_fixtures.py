"""A word read until MTM nominates it (sigma-pi §21, rule 20).

A form becomes a word only on its ``concept_mint_count``-th reading. A
fixture that needs a word reads its form that many times.
"""


def recurrent_word(interpret, *args, **kwargs):
    """``InterpretLayer.lookup_word`` read until MTM nominates the form."""
    owner = interpret.owner
    word = None
    for reading in range(owner.concept_mint_count):
        word = interpret.lookup_word(*args, reading=('fixture', reading), **kwargs)
    return word


def short_of_nomination(interpret, *args, **kwargs):
    """``InterpretLayer.lookup_word`` read ``concept_mint_count - 1`` times,
    so that the next reading of the form, by whichever reader, nominates it."""
    for reading in range(interpret.owner.concept_mint_count - 1):
        word = interpret.lookup_word(*args, reading=('fixture', reading), **kwargs)
        assert word is None, 'a form read short of nomination is not a word'


def lexical_forms(model, texts):
    """``(raw, parts)`` for each lexical form of ``texts``: admitted to
    perception by ``Corpus.admit_training_forms`` where the percept store
    keeps word identities, else spelled out by the store, as reading does."""
    store = model.perceptualSpace.percept_store
    if getattr(store, 'identity', None) is not None:
        from Corpus import admit_training_forms
        return tuple(admit_training_forms(model, texts))
    from WordSurfaces import is_lexical_form
    # The forms are the units of the model's own cut; a delimiter is none.
    units = model.wholeSpace.unit_spans_of_bytes
    delimiter = model.wholeSpace.delimiter_values('cpu').tolist()
    forms = set()
    for text in texts:
        raw = text.encode('ascii', errors='replace')
        forms.update(raw[start:end] for start, end in units(raw)
                     if end > start and not delimiter[raw[start]] and is_lexical_form(raw[start:end]))
    return tuple((raw, tuple(store.spell_out(raw))) for raw in sorted(forms))


def nominated_forms(model, texts):
    """Admit the forms of ``texts`` and read each until MTM nominates it:
    ``(raw, word)`` for each lexical form."""
    owner = model._concept_owner()
    result = []
    for raw, parts in lexical_forms(model, texts):
        wholes = model.wholeSpace.property_rows_for_bytes(raw)
        result.append((raw, recurrent_word(owner.interpret, parts, wholes, form=raw)))
    return tuple(result)


def nominated_sentences(model, texts):
    """:func:`nominated_forms` for sentences given as a test reads them: a
    list of sentences, or of streams packed with several sentences each."""
    flat = [text for item in texts for text in ((item,) if isinstance(item, str) else item)]
    words = nominated_forms(model, flat)
    unknown = [raw for raw, word in words if word is None]
    assert words and not unknown, f'forms read until nomination and not words: {unknown}'
    return words


def forms_short_of_nomination(model, texts):
    """Read each lexical form of ``texts`` ``concept_mint_count - 1`` times,
    so that the next reading that holds it is the one in which MTM nominates
    it: the reading of its first encounter as a word."""
    owner = model._concept_owner()
    for raw, parts in lexical_forms(model, texts):
        wholes = model.wholeSpace.property_rows_for_bytes(raw)
        short_of_nomination(owner.interpret, parts, wholes, form=raw)


def readings_before_nomination(model, read):
    """The model's own readings that come before the one in which its forms
    are found: ``read()`` (one reading of the text) ``concept_mint_count - 1``
    times, each closed by ``model.End()``. The caller's next reading of the
    same text is the ``concept_mint_count``-th, in which MTM nominates the
    forms read in each one."""
    import torch
    for _ in range(model._concept_owner().concept_mint_count - 1):
        with torch.no_grad():
            read()
        model.End()


def recurrent_interpretation(owner, *args, **kwargs):
    """``ConceptualSpace.interpret_word`` read until MTM nominates the form."""
    last = kwargs.pop('occurrence', ('fixture', owner.concept_mint_count, 0))
    result = None
    for reading in range(owner.concept_mint_count):
        occurrence = last if reading == owner.concept_mint_count - 1 else (('fixture', reading), 0, 0)
        result = owner.interpret_word(*args, occurrence=occurrence, **kwargs)
    return result
