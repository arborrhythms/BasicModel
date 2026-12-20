# Attention as a Sparse Read and Write on Cognitive State

Status: **discussion, begun 2026-12-20. Nothing here is approved for implementation.** Alec is discussing it with Gemini; the next work comes from that. Branch: `claude/attention-cognitive-state`.

## 1. Where this started

Removing the scan prior left reading order untaught (the reading certificate fell from `122/122` to `6/122`). Alec's rulings of 2026-12-20:

> "reading order should be taught by past attention. Past attention should still be present in the graph, which means that we should not be resetting neural activation between rounds, but just cutting it exponentially. … My guess is that we should keep attention within the graph. We probably need a way to expose conceptual content to attention, and let attention express as an idea (i.e. the conceptual vector at some order that will focus the .where via its opaque, trained content)."

> "sequence learning might happen if attention is allowed to apply verbs, which can preserved delayed information by bringing delayed activation into Z^0. That suggests that attention really may need to project onto the entire graph; how expensive would that wiring be, and is there any way that attention itself is defined by pumping the graph?"

> "Attention should be reading Conceptual State, just like everything else, which is the activation of the symbol codebook."

> "atttention might be limited to a "cognitive budget" that let it select high-order neurons. Then it gets the top parts of the graph to direct various subconscious operations. It seems reasonable to stage attention this way, although as an STM-controller it currently needs to apply() operators on the way up as well as the way down, so lets keep thinking of it as a parallel structure which is tightly integrated. My guess is we want a sparse read/write on the cognitive state, exactly the same way we are doing the other layers. Perhaps implementing that will let us see how it can be a part of the graph."

## 2. What exists now

- **Attention is a dense side network.** `AttentionNetwork.forward` reads a summary of the fields, proprioception and the STM tree into one hidden vector and scores the operator menu from it ([Attention](../Attention.md#attention)). With `attentionDownward` its `downward` head emphasises admitted concept rows, and the ordinary descent carries that to percepts and places ([plan](2026-12-19-attention-downward-pass.md)).
- **Activation stays on the graph.** A pump adds evidence and resets none; it fades at the delay copy; the clock counts pumps (`0a0ed5424f`).
- **A first, unapproved turn.** `3e102107ed` adds `GraphPump.turn` ([Attention's turn](../Attention.md#attentions-turn)): a Sigma/Pi stack from the `.where` of the newest tree root to an idea of the next place, taught by readings shown in `Teacher.train_reader`. It was built before the design was discussed, and it departs from the statements above:
  - it reads a `.where` stored on the tree, not Conceptual State;
  - it is a second path beside Attention, not part of the graph;
  - it teaches reading order at model age 1, where reading is expected at 5 or 6;
  - its weights moved slowly (about `0.4` in total over three epochs), and a hand-set range of `128` hides that.

  It reads `122/122` unsampled and `119–121/122` sampled ([receipt](../Testing.md#rulings-of-2026-12-20-operand-order-persistence-the-pump-clock-and-attentions-turn)). Whether it stays, is replaced by this design, or is reverted is open (§5).

## 3. The proposal, as understood

Attention reads and writes Cognitive State under a budget, with the same sparse links and the same local learner as a conceptual order.

- **Read.** A budgeted set of high-order rows of Conceptual State, selected by activation.
- **Write.** The same budget downward: Attention raises a few high-order rows, and the existing descent directs the "subconscious operations" below, the focus of `.where` among them. No path works on `.where` directly.
- **Operators.** Attention stays the controller of STM and applies operators on the way up and on the way down. One reading: each operator is a row of the same layer, so choosing `apply` is lighting a row. Proprioception already gives each operator a row.
- **Structure.** A parallel structure, tightly integrated with the graph, and not yet one more order of it. Building the sparse read and write is meant to show how far it can become part of the graph.

## 4. `.where` needs its own pre-training

Alec, on the slow turn: "That suggests that the .where processing is very slow to evolve. We probably need pre-training that works exclusively on that; placing an object at various locations, or successive locations, prior to reading behavior (which, again, we expect to happen only at age 5 or 6, and our model is 1)."

So: lessons that place one object at various places, then at successive places, before any reading lesson; and reading order moves to its developmental place in the curriculum ([Training](../Training.md), [ModelAge](../ModelAge.md)).

## 5. Open questions

1. **The budget.** A fixed number of rows in total, or per order? A fixed total keeps the cost flat as the codebook grows (99 rows in `XOR_grammar`, about 7,500 in `MM_early`).
2. **Timing.** The dense Attention decides within a round. A layer in the graph sees its own write one pump later, unless it is evaluated on the way up and again on the way down.
3. **Operators as rows.** Do the operator rows live in Conceptual State, in proprioception, or in a layer of Attention's own?
4. **Learning.** The same local learner means the same slow start seen on `.where`. What does the pre-training of §4 have to reach before Attention is taught anything?
5. **The first turn.** Keep `3e102107ed` until this design replaces it, or revert it now and accept `6/122` until then? Reverting on `claude/graph-state-and-biases` also brings back the hand-written reading rule unless that removal is kept apart.
6. **Verbs and delayed activation.** How Attention applying a verb brings delayed activation into the present, and whether that needs the write to reach every order.
7. **The reading lesson.** `Teacher.train_reader` now shows source order in training. Does that stay once reading is taught at its own age?

## 6. A possible first step (not approved)

Only the sparse read: replace the dense field summary with a budgeted read of Conceptual State, leave the operator head and the write as they are, and measure against the current Attention on the same lessons.
