"""Local Python 3.12 events for synchronous round accounting, outside model code."""

from collections import Counter
import sys
from time import perf_counter
from types import CodeType


def measure(invoke, *, synchronize=None, single_pump=False):
    """Time disjoint forward stages, including the initial choice.

    Charge unclassified body work (grammar, STM and loop bookkeeping) to
    Cognition. Track descents even through imported aliases. Synchronizing
    accelerator stage boundaries deliberately serializes this measurement.
    Use an uninstrumented device trace to check kernel overlap separately.
    """
    from SentenceAttends import Attends
    from LookForecast import OccurrenceCredit
    import Salience

    body = next(c for c in Attends._run_compose_loop_body.__code__.co_consts
                if isinstance(c, CodeType) and c.co_name == "_body_step")
    stages = {body: "Cognition", Attends._choose_round.__code__: "Attention",
              Attends._step_round.__code__: "Sensation", Attends._act.__code__: "Action"}
    if single_pump:
        import GraphPump
        from Spaces import ConceptualSpace
        # Keep the old aggregate for other schedules. These stages are
        # exclusive, so Action time is removed from Descent.
        import GraphTree
        stages[GraphPump.act.__code__] = "Action"
        rule = GraphTree.attach.__code__
        stages.update({Attends._pump_up.__code__: "Ascent",
                       ConceptualSpace.descend.__code__: "Descent",
                       GraphPump.enqueue.__code__: "Enqueue",
                       rule: "Rule",
                       Attends._field_step.__code__: "Field",
                       GraphPump.register.__code__: "Feedback"})
    forecast = OccurrenceCredit.forecast.__code__
    descents = (Salience.descend_orders.__code__, Salience.reverse.__code__, Salience.rows_asked_lanes.__code__)
    seconds, calls, traversals = Counter(), Counter(), Counter()
    stack = []
    masks = []
    completed = Attends._run_compose_loop_body.__code__
    activity = []
    retired = []

    def enter(code, offset):
        if code is completed:
            masks.clear()
            return
        if code is body:
            scheduled = sys._getframe(1).f_locals['loop_state'][0]
            if len(scheduled) > 2:
                masks.append((scheduled[3], scheduled[10], scheduled[7]))
        if code in descents:
            purpose = stack[-1][0] if stack else "outside rounds"
            caller = sys._getframe(2).f_code
            traversals[f"{purpose}/{caller.co_qualname}/{code.co_name}"] += 1
            return
        stage = stages.get(code, "OccurrenceCredit")
        if synchronize is not None and code in stages:
            synchronize()
        calls[stage] += 1
        stack.append((stage, perf_counter()))

    def leave(code, offset, result):
        if synchronize is not None and code in stages:
            synchronize()
        if code is Attends._choose_round.__code__ and result is not None:
            if getattr(sys._getframe(1).f_locals['self'].model, 'single_pump', False):
                masks.append((result[3], result[10], result[7]))
        if code is completed:
            owner = sys._getframe(1).f_locals['self']
            count = owner._decision_count
            activity.extend(masks[:count])
            history = owner._compose_rounds.stages
            if history is not None:
                retired.append(history.failed[:count])
            return
        stage, start = stack.pop()
        duration = perf_counter() - start
        if code in stages:
            seconds[stage] += duration
            if stack:
                seconds[stack[-1][0]] -= duration

    monitor = sys.monitoring
    tool = monitor.PROFILER_ID
    events = monitor.events
    codes = (completed, *stages, forecast, *descents)
    monitor.use_tool_id(tool, "rounds")
    try:
        monitor.register_callback(tool, events.PY_START, enter)
        monitor.register_callback(tool, events.PY_RETURN, leave)
        for code in codes:
            flags = events.PY_START
            if code not in descents:
                flags |= events.PY_RETURN
            monitor.set_local_events(tool, code, flags)
        result = invoke()
    finally:
        for code in codes:
            monitor.set_local_events(tool, code, 0)
        for event in (events.PY_START, events.PY_RETURN):
            monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)
    total = sum(seconds.values())
    if stack or total <= 0 or min(seconds.values()) < 0:
        raise RuntimeError("Round boundaries unavailable or incomplete. Use a device trace for captured loops.")
    # Reduce once outside timing, excluding fixed-schedule padding.
    overlap = sum((look & (stroke > 0)).long().sum() for look, stroke, _ in activity if stroke is not None)
    failed = (sum(f.long().sum() for f in retired) if retired else
              sum(f.long().sum() for _, _, f in activity))
    return result, dict(look_strokes=int(overlap), failed_commands=int(failed), seconds=total, synchronized=synchronize is not None, traversals=dict(traversals),
                        networks={name: dict(seconds=seconds[name], calls=calls[name],
                                             share=seconds[name] / total) for name in stages.values()})


def measure_work(invoke, synchronize):
    """Record issued masks without inspecting their values until the brick ends.

    The MPS fallback is a fixed-width walk. Each turn offers one slot per
    lane, including closed streams and commands that fail validation.
    """
    import GradientProjection
    from SentenceAttends import Attends

    body = next(c for c in Attends._run_compose_loop_body.__code__.co_consts
                if isinstance(c, CodeType) and c.co_name == '_body_step')
    masks = []
    splits = []
    monitor = sys.monitoring
    tool = monitor.PROFILER_ID

    def enter(code, offset):
        if code is body:
            frame = sys._getframe(1).f_locals
            scheduled = frame['loop_state'][0]
            if len(scheduled) > 2:
                record(scheduled)
        else:
            synchronize()
            splits.append([perf_counter()])

    def record(scheduled, extra=()):
        masks.append(tuple(scheduled[i] for i in (3, 4, 5, 6, 7, 8, 10)) + extra)

    def leave(code, offset, result):
        if code is choice:
            if result is not None and getattr(sys._getframe(1).f_locals['self'].model, 'single_pump', False):
                frame = sys._getframe(1).f_locals
                record(result, (frame['open_rows'], result[0].closed))
            return
        synchronize()
        splits[-1].append(perf_counter())

    choice = Attends._choose_round.__code__
    backward = GradientProjection.backward.__code__
    events = monitor.events
    monitor.use_tool_id(tool, 'brick work')
    try:
        monitor.register_callback(tool, events.PY_START, enter)
        monitor.register_callback(tool, events.PY_RETURN, leave)
        monitor.set_local_events(tool, body, events.PY_START)
        monitor.set_local_events(tool, choice, events.PY_RETURN)
        monitor.set_local_events(tool, backward, events.PY_START | events.PY_RETURN)
        start = perf_counter()
        result = invoke()
        synchronize()
        stop = perf_counter()
    finally:
        for code in (body, choice, backward):
            monitor.set_local_events(tool, code, 0)
        for event in (events.PY_START, events.PY_RETURN):
            monitor.register_callback(tool, event, None)
        monitor.free_tool_id(tool)
    return result, (masks, splits, start, stop)


def work_report(measured):
    """Summarize the measured stage outside timing and the device census."""
    import torch
    masks, splits, start, stop = measured
    if not masks or not splits:
        raise RuntimeError('work mode requires an eager or region-compiled training walk')
    look, rule, push, tree, failed, reverse, stroke, *pump = zip(*masks)
    active = torch.stack((torch.stack(look), torch.stack(rule) >= 0,
                          torch.stack(push), torch.stack(tree) >= 0,
                          torch.stack(reverse) >= 0, torch.stack([
                              torch.zeros_like(l) if a is None else a.bool()
                              for l, a in zip(look, stroke, strict=True)])), -1)
    details = {}
    if pump:
        # Failed attempts can coincide with successful sibling commands.
        # Partition open lanes once, giving executed work precedence.
        opened, closed = map(torch.stack, pump)
        completed = opened & closed
        quiet = opened & ~closed & ~active.any(-1)
        attempted = torch.stack(failed) > 0
        details = dict(open_slots=int(opened.sum()), done=int(completed.sum()),
                       failed_only=int((quiet & attempted).sum()),
                       commandless=int((quiet & ~attempted).sum()))
    return dict(**details, turns=len(masks), lane_slots=active.shape[0] * active.shape[1],
                lane_turns_with_command=int(active.any(-1).sum()),
                turns_with_command=int(active.any(-1).any(-1).sum()),
                failed=int(torch.stack(failed).sum()),
                issued=dict(zip(('look', 'rule', 'push', 'tree', 'reverse', 'stroke'),
                                active.sum((0, 1)).tolist(), strict=True)),
                forward_s=splits[0][0] - start + sum(a - b for (_, b), (a, _) in zip(splits, splits[1:])),
                backward_s=sum(b - a for a, b in splits),
                tail_s=stop - splits[-1][1])
