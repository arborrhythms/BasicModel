# Order zero is an event space

**Item 1.0 design, 2026-12-17.** This specifies the perceptual boundary of
[single-pump cognition](2026-12-16-single-pump-cognition.md) and clarifies
the timing of the [attention stamp](2026-12-15-state-and-attention.md).
The single-pump text implementation is described below.

**Basic Sigma’s output vector has the full width of conceptual space.**
The ascent defines the layout by muxing the modalities of one event.
On the way back, demux reads the inverse Sigma output using exactly
the same coordinate ranges.

## One layout in both directions

Let \(D\) be the width of order-zero conceptual space.

\[
D=d_{what}+d_{where}+d_{when}+d_{state}.
\]

**Ascent.** The modal Pi operations select content, location and time
for the same encounter. Mux places those vectors together and reserves
zero-filled coordinates for attention.

\[
x=\operatorname{mux}(p_{what},p_{where},p_{when},0)\in[0,1]^D.
\]

Sigma integrates across or within those modalities. At selection, stamp
the attention vector into the reserved `.state` coordinates of the
selected event. This is the only top-down value written directly into
the event. It belongs to this occurrence and leaves the shared concept
prototype unchanged.

**Reconstruction.** The inverse of the
[shared Sigma operator](2026-12-17-unified-sigma-pi.md) returns a vector
\(\hat x\) in that same \(D\)-dimensional layout. Demux it directly.

\[
(\hat p_{what},\hat p_{where},\hat p_{when},\hat p_{state})
=\operatorname{demux}(\hat x).
\]

The coordinate ranges that received content and location on ascent
supply content and location on descent. The original attention stamp
belongs to the event being reconstructed. Descent adds no new stamp.

Each modal coordinate lies in `[0, 1]`. Zero is a valid coordinate.
Every event has a definite location, which may be a point, a region
or everywhere. Silence produces no event to demux.

## Binding through cognition and memory

For simultaneous observations of red on the left and blue on the right,
keep two event columns through recognition and reconstruction. Swapping
their locations must change the recovered pairings even though the pooled
colors and pooled locations remain identical.

`enqueue()` admits the selected concept with its muxed event vector.
STM reads its coordinates by demuxing that vector. LTM can distinguish
a later encounter with the same content at the same place through `.when`.
Neither read requires another search of the sensory buffer. A list of
percept activations or a residual obtained by subtracting a whole's parts
cannot substitute for the event.

## Implementation boundary

[EventSigma](../../bin/OrderZero.py) applies the shared operator to the
content, space and time block. The state block passes through unchanged.
The physical output uses the conceptual vector width, with zero padding
beyond the four modal ranges where the model has additional capacity.
For `MM_early.xml` these ranges occupy 128, 12, 4 and 2 coordinates of a
176-coordinate vector. Learned concept prototypes retain their own meaning
coordinates. The STM event carries the concept row separately.

The single-pump text reader forms this vector before scoring the addressed
percept rows that feed the sparse conceptual inventory. The downward
graph reads the inverse of that address map and then the inverse of
the event Sigma. The motor reads the selected event directly from STM,
using the same inverse and layout to recover its content and address.
A form-only STM with no spare coordinates uses its existing two state
wires as the end of the logical event. A form-only persistent store
cannot hold those extra wires in its vector.

[The tests](../../test/test_order_zero_event.py) exercise the event
inverse, modal binding, a nontrivial cross-coordinate weight and the
full-width idea store. Mixed image/text banks, numeric banks and the
legacy multi-pass reader retain their existing representations.

## Acceptance tests

- Swap the locations of two simultaneous colors. Recover both pairings
  from the conceptual representation alone.
- Repeat one content at two places and at two times. Release the sensory
  buffer and recover each event's place, time and stamp through STM and LTM.
- Verify Sigma’s output width against the mux layout. Check that demux
  reads the inverse output directly at the original offsets and all modal
  coordinates lie in `[0, 1]`. Exercise both endpoints.
- Recover the expected spatial values for a point, a region and everywhere.
  Silence yields no event.
- Hold the three selected Pi outputs fixed and vary the stamp. Order-zero
  queries and scores must agree. Stored states must differ.
- Check first-sight echo of “three” and “there” and reload-certified age
  1.00 separately as behavioral regressions.
