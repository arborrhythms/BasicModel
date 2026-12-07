"""Stage 3 tests: STM tree-indexed parse table, O(1) MTM identity cursor, and trial overlay."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "bin") not in sys.path:
    sys.path.insert(0, str(ROOT / "bin"))


def test_mtm_pack_free_transient_ids_and_o1_cursor_overflow():
    from Memory import MediumTermMemory, STMChunks
    from ChunkJournal import RECORD_WIDTH, fresh_identity

    mtm = MediumTermMemory(capacity=8, n_vectors=16)
    # Mark slots 0, 2, 5 used in MTM so 5 free IDs remain: [17, 19, 20, 22, 23].
    mtm.transient_used[0] = True
    mtm.transient_used[2] = True
    mtm.transient_used[5] = True

    packed, n_free = mtm.pack_free_transient_ids()
    assert n_free == 5
    assert packed.shape == (8,)
    assert packed[:5].tolist() == [17, 19, 20, 22, 23]
    assert (packed[5:] == -1).all()

    state = STMChunks.empty(2, 4, 8)
    records = torch.full((2, 4, RECORD_WIDTH), -1, dtype=torch.long)

    # Cursor 0..4 resolves straight from packed pool; >=5 overflows to [trial_base, trial_limit).
    out0 = fresh_identity(state, records, packed, trial_base=100, trial_limit=104,
                          cursor=torch.tensor([0, 4]), free_count=n_free)
    assert out0.tolist() == [17, 23]

    out1 = fresh_identity(state, records, packed, trial_base=100, trial_limit=102,
                          cursor=torch.tensor([5, 6]), free_count=n_free)
    assert out1.tolist() == [100, 101]

    out_exhausted = fresh_identity(state, records, packed, trial_base=100, trial_limit=102,
                                   cursor=torch.tensor([7, 8]), free_count=n_free)
    assert out_exhausted.tolist() == [-1, -1]


def test_chunk_push_cursor_advances_only_on_non_pending_named():
    from Memory import MediumTermMemory, STMChunks
    from ChunkJournal import RECORD_WIDTH, empty_scope, push

    mtm = MediumTermMemory(capacity=8, n_vectors=16)
    packed, n_free = mtm.pack_free_transient_ids()

    state = list(STMChunks.empty(2, 4, 8))
    # Push leaf at node 0 for both rows; row 0 is order 1 (named), row 1 is order 0 (unnamed).
    gate = torch.tensor([True, True])
    state[STMChunks.STACK] = state[STMChunks.STACK].clone()
    state[STMChunks.STACK][:, 0] = 0
    state[STMChunks.DEPTH] = torch.tensor([1, 1])
    state[STMChunks.ORDERS] = torch.tensor([[1, -1, -1, -1, -1, -1, -1, -1],
                                            [0, -1, -1, -1, -1, -1, -1, -1]])
    state = tuple(state)

    scope = empty_scope(state[0])
    records = torch.full((2, 4, RECORD_WIDTH), -1, dtype=torch.long)
    word = torch.tensor([5, 6])
    resolved = torch.tensor([True, True])

    # Legacy call (no id_cursor) keeps 2-tuple return.
    legacy_out = push(state, scope, gate, word=word, index=torch.tensor([0, 0]), resolved=resolved,
                      free_ids=packed, records=records, trial_base=100, trial_limit=108)
    assert len(legacy_out) == 2

    # O(1) cursor call returns next_cursor incremented only for row 0.
    cursor = torch.tensor([0, 0])
    res_state, _, next_cursor = push(
        state, scope, gate, word=word, index=torch.tensor([0, 0]), resolved=resolved,
        free_ids=packed, records=records, trial_base=100, trial_limit=108,
        id_cursor=cursor, free_count=n_free,
    )
    assert next_cursor.tolist() == [1, 0]
    assert int(res_state[STMChunks.IDENTITY][0, 0]) == int(packed[0])
    assert int(res_state[STMChunks.IDENTITY][1, 0]) == -1


def test_stm_parse_table_and_mtm_trial_overlay_isolation():
    from Memory import MediumTermMemory, STMChunks

    state = STMChunks.empty(2, 4, 8)
    parse = STMChunks.parse_table_empty(state, 3)
    assert parse.shape == (2, STMChunks.nodes(STMChunks.entries(state)), 3)

    values = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    physical = torch.tensor([2, -1])
    gate = torch.tensor([True, False])
    parse = STMChunks.parse_write(parse, physical, values, gate)
    read_back = STMChunks.parse_read(parse, physical)
    assert torch.equal(read_back[0], values[0])
    assert torch.equal(read_back[1], torch.zeros(3))

    mtm = MediumTermMemory(capacity=8, n_vectors=16)
    token = mtm.open((0, 0), kind=1, when=1, value=torch.zeros(4))
    assigned_id = mtm.entries[token].transient

    overlay = mtm.trial_overlay()
    explore = overlay.fork()
    exploit = overlay.fork()

    explore.bind(assigned_id, value=torch.ones(4), kind=2, when=5, occurrence=(0, 1))
    # Neither sibling nor MTM saw explore's mid-sentence mutation.
    assert mtm.entries[token].kind == 1
    assert mtm.entries[token].when == 1
    assert exploit.lookup(assigned_id)["kind"] == 1
    assert explore.lookup(assigned_id)["kind"] == 2

    committed = explore.commit(mtm, when=7)
    assert committed == 1
    assert mtm.entries[token].kind == 2
    assert mtm.entries[token].when == 7
