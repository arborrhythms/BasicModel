"""Explicit lexical premises and unnamed sensory observations for mechanism tests."""


def recurrent_word(interpret, *args, **kwargs):
    """Declare the fixture's supplied word, leaving its denotation open."""
    return interpret.declare_word(*args, **kwargs)


def short_of_nomination(interpret, *args, **kwargs):
    """Observe an unnamed form without declaring a lexical premise."""
    assert interpret.lookup_word(*args, **kwargs) is None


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
    ws = model.propertySpace
    if ws is not None:
        units = ws.unit_spans_of_bytes
        delimiter = ws.delimiter_values('cpu').tolist()
    else:
        from Meronomy import default_delimiter_values, percept_spans as units
        delimiter = default_delimiter_values('cpu').tolist()
    forms = set()
    for text in texts:
        raw = text.encode('ascii', errors='replace')
        forms.update(raw[start:end] for start, end in units(raw)
                     if end > start and not delimiter[raw[start]] and is_lexical_form(raw[start:end]))
    return tuple((raw, tuple(store.spell_out(raw))) for raw in sorted(forms))


def nominated_forms(model, texts):
    """Declare the specified lexical forms and return each form with its symbol."""
    owner = model._concept_owner()
    result = []
    for raw, parts in lexical_forms(model, texts):
        ws = model.propertySpace
        wholes = (ws.property_rows_for_bytes(raw) if ws is not None
                  else model.perceptualSpace.enclosing_wholes(parts))
        result.append((raw, recurrent_word(owner.interpret, parts, wholes, form=raw)))
    return tuple(result)


def nominated_sentences(model, texts):
    """:func:`nominated_forms` for sentences given as a test reads them: a
    list of sentences, or of streams packed with several sentences each."""
    flat = [text for item in texts for text in ((item,) if isinstance(item, str) else item)]
    words = nominated_forms(model, flat)
    unknown = [raw for raw, word in words if word is None]
    assert words and not unknown, f'undeclared fixture words: {unknown}'
    return words


def forms_short_of_nomination(model, texts):
    """Expose the native forms without declaring any symbols."""
    owner = model._concept_owner()
    for raw, parts in lexical_forms(model, texts):
        ws = model.propertySpace
        wholes = (ws.property_rows_for_bytes(raw) if ws is not None
                  else model.perceptualSpace.enclosing_wholes(parts))
        short_of_nomination(owner.interpret, parts, wholes, form=raw)


def readings_before_nomination(model, read):
    """Give the model a complete prior observation without lexical supervision."""
    import torch
    try:
        with torch.no_grad():
            read()
    finally:
        model.End()


def recurrent_interpretation(owner, word_parts, word_whole, key=None, *, occurrence=None):
    """Interpret a fixture's explicitly declared form through the ordinary reader."""
    from WordSurfaces import is_lexical_form
    if is_lexical_form(key):
        owner.interpret.declare_word(word_parts, word_whole, form=key)
    return owner.interpret_word(word_parts, word_whole, key, occurrence=occurrence)
