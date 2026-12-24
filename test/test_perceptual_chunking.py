"""Byte chunking preserves orthography independently of semantic identity."""
import torch

from FormLinks import FormLinks


def test_ordered_links_reconstruct_bytes_without_an_input_or_lexicon():
    units = [b'a', b'aba', b'baa', b'ababa', b'\x00\xff', 'café!'.encode()]
    width = max(map(len, units))
    data = torch.tensor([list(raw.ljust(width, b'\0')) for raw in units])
    sizes = torch.tensor(list(map(len, units)))
    table = FormLinks(1024, width, passes=0)
    roots = table.insert(data, sizes)
    assert roots.unique().numel() == len(units)
    data.zero_()
    restored = FormLinks(1024, width, passes=0)
    restored.load_state_dict(table.state_dict())
    spelled, lengths = restored.spell(roots)
    assert torch.equal(lengths, sizes)
    assert [bytes(row[:n].tolist()) for row, n in zip(spelled, lengths)] == units


def test_part_space_has_one_chunking_path():
    from test_autobind_from_cs import _make_radix_model
    ps = _make_radix_model().perceptualSpace
    assert ps.vocabulary is ps.percept_store
    assert callable(ps.chunk_parts)
    assert not hasattr(ps, 'synthesis_mode')


def test_reader_reuses_chunk_rows_and_never_exposes_hidden_bytes():
    from types import SimpleNamespace
    from test_word_concept_pool import form_index
    inventory = form_index(512, device='cpu')
    inventory.labels = {}
    inventory.form_names[300] = 71
    inventory.form_seats[300] = 17
    # The structural address already exists. No second spelling table
    # is available to the reader. A stale address cannot reveal a mask.
    model = SimpleNamespace(wholeSpace=None, perceptualSpace=SimpleNamespace())
    fi = dict(form_rows=torch.tensor([[300, 300, -1, 300]]),
              unit_spans=torch.tensor([[[0, 2], [2, 4], [4, 5], [5, 5]]]),
              unit_longest=2, sentence_bytes=torch.tensor([[97, 98, 97, 0, 99]]))
    assert inventory.stage_forms(model, fi)
    assert fi['pool_form_rows'].tolist() == [[300, -1, -1, -1]]
    assert fi['pool_visible'].tolist() == [[True, False, True, False]]
    assert fi['pool_word_ids'].tolist() == [[71, -1, -1, -1]]
    assert fi['pool_concept_rows'].tolist() == [[17, -1, -1, -1]]


def test_native_extents_use_complete_ordered_parts_without_decoding():
    from types import SimpleNamespace
    from ReadingMemory import named_extents

    def resolve(*, unit):
        return {(8, 9): 21, (9, 8): 22}.get(unit)

    owner = SimpleNamespace(definitions=SimpleNamespace(word=resolve))
    ps = SimpleNamespace(_forward_input={'word_intervals': [[(0, 2), (2, 4), (4, 7)]]})
    model = SimpleNamespace(perceptualSpace=ps, _concept_owner=lambda: owner)
    ids = torch.tensor([[8, 9, 9, 8, 8, 9]])
    spans = torch.tensor([[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [6, 7]]])
    extents, names = named_extents(model, (ids, spans))
    assert extents.tolist() == [[[0, 2], [2, 4]]]
    assert names.tolist() == [[21, 22]]
