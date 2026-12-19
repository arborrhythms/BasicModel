import pytest
import torch


@pytest.mark.usefixtures('serial_loop')
def test_supplied_reading_interprets_each_word_of_the_sentence(tmp_path, eager_reading, monkeypatch):
    from test_packed_reconstruction_parity import build_model
    from reading_fixtures import read_in_source_order
    model=build_model(tmp_path,word_capacity=8)
    # A word is read when grammar interprets it at a look, inside the
    # sentence. Read the sentence with its reading supplied.
    read_in_source_order(model, monkeypatch)
    # MTM nominates a form on recurrence (sigma-pi §21, rule 20).
    from nomination_fixtures import nominated_sentences; nominated_sentences(model, ['first last'])
    raw=model.inputSpace.prepInput(['first last'])
    with torch.no_grad():model.understand(raw)
    reading=model._attention_words
    live=model._attention_spans[...,1]>model._attention_spans[...,0]
    assert reading.accepted[live].all() and int(reading.looks[0])==int(live.sum())
    assert not hasattr(model.conceptualSpace,'_passback_scope_where')

