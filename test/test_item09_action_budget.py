"""Stage 5 work accounting counts executed and refused decisions separately."""
from stage5_round_trace import action_budget


def test_work_partition_preserves_column_identity_and_refusals():
    layout = ['look', 'done', 'bind', 'marker', 'marker', 'enqueue']
    calls = [dict(lanes=[
        dict(actions=[5, 2, 3, 4, 1], failed=[0, 0, 1, 0, 0]),
        dict(actions=[2, 5, 2, 2], failed=[1, 0, 0, 1]),
        dict(actions=[5, 3], failed=[0, 0])])]
    work = action_budget(layout, calls)
    assert work['turns'] == 11
    assert work['done'] == 1 and work['without_done'] == 2
    assert work['successful_bind_lanes'] == 2
    assert work['after_successful_bind'] == 4
    assert work['failed'] == 3 and work['failed_after_successful_bind'] == 2
    assert work['columns']['3:marker'] == 2
    assert work['columns']['4:marker'] == 1
    assert work['tail_columns'] == {'3:marker': 1, '4:marker': 1, '1:done': 1, '2:bind': 1}


def test_older_trace_with_an_unnamed_column_and_padding():
    held = [dict(lanes=[dict(actions=[3, 2, 3, -1, 1], failed=[0, 0, 0, 0, 0])])]
    work = action_budget(['look', 'done', 'bind'], held)
    assert work['turns'] == 3 and work['without_done'] == 1
    assert work['columns'] == {'3:unlabelled': 2, '2:bind': 1}
    assert work['tail_columns'] == {'3:unlabelled': 1}


def test_bind_margin_is_read_at_the_choice_after_delayed_joins():
    from stage5_round_trace import bind_choice_lead
    calls = [dict(lanes=[dict(actions=[0, 2, 2, 2, 1], logits=[
        [1, 0, 0], [0, 0, 1], [0, -1, 1], [0, 0, 1], [0, .75, .5]])])]
    assert bind_choice_lead(calls, 1) == [.25, .25]
    assert bind_choice_lead(calls, 3) is None
