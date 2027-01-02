# Temporal field inventory at 2009dff17d

| Owner | Paired path | Compact migration |
| --- | --- | --- |
| CognitiveState.temporal, advance, detached | Allocates, writes and detaches trace_bank, focus_bank, cursor, syntax_bank and trace_summary. _index, _ordered, trace, focus, _read, extension_at, points_at, at_delay, recency, syntax_at, linked, nearest, has_focus, activate, storable, prepare_recall and contract consume them. | Forest, transient heads and live field. No ordered expansion over V. |
| Spaces.ConceptualSpace._make_delay, _delay_state, clear_delay | Nonpersistent _concept_ring, current/previous aliases, kept trace and post. | Keep only the two graph unit-delay buffers. |
| SentenceAttends.Attends | Open temporal carry, pre-step nearest/linked selection, _field_step operands, parser and recall staging, grammar legality, _pump_up proprioception, trace key, rollover/reset, keep and _commit publication. | Select by content and grammar. Commit before world rollover and clear on hard reset. |
| GraphPump | linked_operands, unroll, issue, concentrate, intent and _request read syntax, operand points and saved fields. advance shifts the graph delay. | Reproject selected points and use occurrence evidence. |
| Attention and Proprioception | Attention encodes temporal availability and previous heads for Summit. summit_record receives the latest points. | Keep transient heads outside Cortex. No historical vector features. |
| Valuation.open_bank, exchange, advance_bank and Ledger | Optional sixth archive cell stores a dense closing field. Ledger.save/load/reset and Models checkpoint and row reset manage archive lifetime. | Use compact root and evidence for closing state. Keep UCS separate. |
| NativeScan, packed loop and local learning | The nested input carry crosses the scan boundary. No direct bank indexing by native kernels. Viterbi chain observes committed current field and grammar. Motor credit keeps pre-feedback witnesses. Summit rehearsal consumes graph responses. | Flatten tensor-only state with the other scan leaves. Keep only detached working state across presentations. |
| Comprehension.extension_at | Reads an action-indexed program extension, independent of the temporal ring. | No migration. |

## Scan and snapshot boundaries

- `SentenceAttends._reset_lane_inputs` clears a pending basic result at rollover.
  The packed step calls `Forest.finish` with the existing live and hard masks.
  A padded lane keeps its previous generation and clock. `Forest.check` runs
  at the scan boundary, outside the traced round.
- `TreeRead.compact_prefix` uses `PrefixWalk.walk` to resolve binary edges in
  occurrence order. `NativeScan._lower` dispatches the integer stack walk
  to the MLX kernel. The same gathers then read points and poles. All graph
  consumers see the live field. No native history port contains eight fields.
- `GraphPump.cognize` replaces only the conceptual reading of the percept
  field before `ConceptualSpace.bound_content`. The sensory event record,
  proprioception and the single order-zero learning sample retain their
  existing owners. `GraphPump.unroll` reads live operands or generation and
  prefix offsets for historical operands. A nested branch can supply a new
  activation on a later pump.
- `Models.save_weights`, restore and hard reset use the valuation ledger
  for compact snapshots even when event tracing is off. The first five
  automatic archive arrays have the same meaning in both modes. A sixth
  paired closing field or a compact forest requires matching in-flight
  resume. A weights-only load discards both forms of runtime state.
