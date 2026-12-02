"""A fold of a whole thought history, for tests only.

The memory holds each row's progress and advances it by each record it
stores (``Thoughts.advance``). A test compares that held progress, or checks
a history it built, against this fold from the first record.
"""
from Thoughts import ThoughtProgress, ThoughtRecord, advance, settled


def fold(records, *, chunks_state=None, row=0):
    """The state after every record of ``records`` in turn, from nothing.
    With ``chunks_state``, each addressed record's chunk must be present in
    STM at its ``.when`` address in row ``row``."""
    progress = ThoughtProgress()
    for record in records:
        if not isinstance(record, ThoughtRecord):
            continue
        if chunks_state is not None and record.address is not None:
            from Memory import STMChunks
            if int(STMChunks.locate(chunks_state, record.address, band=STMChunks.WHEN)[row]) < 0:
                raise ValueError('replay chunk is absent at its .when address')
        progress = advance(progress, record)
    return settled(progress).state
