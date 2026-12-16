"""Local Python 3.12 events for synchronous round accounting, outside model code."""

from collections import Counter
import sys
from time import perf_counter
from types import CodeType


def measure(invoke, *, synchronize=None):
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
    forecast = OccurrenceCredit.forecast.__code__
    descents = (Salience.above.__code__, Salience.reverse.__code__, Salience.rows_asked_lanes.__code__)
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
    overlap = sum((look & stroke).long().sum() for look, stroke, _ in activity if stroke is not None)
    failed = (sum(f.long().sum() for f in retired) if retired else
              sum(f.long().sum() for _, _, f in activity))
    return result, dict(look_strokes=int(overlap), failed_commands=int(failed), seconds=total, synchronized=synchronize is not None, traversals=dict(traversals),
                        networks={name: dict(seconds=seconds[name], calls=calls[name],
                                             share=seconds[name] / total) for name in stages.values()})
