#!/usr/bin/env python3
"""Draw the default single-pump cognitive round sequence and timing diagram.

Run standalone with ``python3 doc/diagrams/fig_single_pump_round.py`` or via
``python3 doc/diagrams/gen_diagrams.py single_pump_round.svg``.
"""
from html import escape

from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRN_DK, GRN_L, GRY, GRY_L, GRY_MID, MARKERS,
    ORG, ORG_L, PURP, PURP_L, RED, RED_DK, RED_L, TEAL, TEAL_L,
    figure, line, ortho, rect, txt, write,
)

FILENAME = "single_pump_round.svg"
MONO = "ui-monospace, SFMono-Regular, Menlo, monospace"


def _badge(x, y, w, h, top, sub, fill, stroke):
    return "\n".join((
        rect(x, y, w, h, fill, stroke=stroke, sw=1.4, rx=6),
        txt(x + w / 2, y + 19, escape(top), fs=12.5, fill=stroke, bold=True, ff=MONO),
        txt(x + w / 2, y + 35, escape(sub), fs=10.5, fill=GRY),
    ))


def _label(x, y, text, color=BLUE_DK, anchor="middle", fs=11, bold=False, mono=False):
    return txt(x, y, escape(text), anchor=anchor, fs=fs, fill=color,
               bold=bold, ff=MONO if mono else None)


def _msg(x1, x2, y, label, color=BLUE_DK, mid="arrd", dash="", sub=None):
    parts = [ortho([(x1, y), (x2, y)], color=color, mid=mid, sw=1.8, dash=dash)]
    cx = (x1 + x2) / 2
    parts.append(_label(cx, y - 7, label, color=color, fs=11, bold=True, mono=True))
    if sub:
        parts.append(_label(cx, y + 15, sub, color=GRY, fs=10.2))
    return "\n".join(parts)


def make():
    W, H = 1440, 1004
    lane_w = 152
    lanes = [
        ("Host / Workers", "CPU", 102, GRY_L, GRY),
        ("SensoryCortex (PS)", "GPU · cap 64", 278, BLUE_L, BLUE),
        ("SparseGraph (CS)", "GPU · Π/Σ K=8", 460, TEAL_L, TEAL),
        ("Attention & Critic", "GPU · σ/π", 646, PURP_L, PURP),
        ("STM / Grammar", "GPU · roots", 830, ORG_L, ORG),
        ("MotorCortex", "GPU · canvas", 1006, RED_L, RED_DK),
        ("LocalLearning", "GPU → Packet", 1178, GRN_L, GRN_DK),
    ]
    xs = [c[2] for c in lanes]
    bx, bw = 1276, 140
    body = []

    # Swimlane headers + vertical dashed lifelines
    for title, tag, cx, fill, stroke in lanes:
        body.append(rect(cx - lane_w / 2, 86, lane_w, 48, fill, stroke=stroke, sw=1.6, rx=7))
        body.append(txt(cx, 107, escape(title), fs=12.5, fill=stroke, bold=True))
        body.append(txt(cx, 124, escape(tag), fs=10.5, fill=GRY))
        body.append(line(cx, 134, cx, 934, stroke=GRY_MID, sw=1.2, dash="5 5"))

    # Brick open band (CPU -> GPU)
    body.append(rect(22, 148, 1236, 56, "#f7f9fb", stroke=GRY_MID, sw=1.2, rx=7))
    body.append(_label(34, 166, "BRICK OPEN (once / sentence)", color=GRY, anchor="start", fs=10.5, bold=True))
    body.append(_msg(xs[0], xs[1], 184, "async H2D", color=BLUE, mid="arrb",
                     sub="2 InputRows workers"))
    body.append(rect(xs[1] + 18, 161, 412, 34, BLUE_L, stroke=BLUE, sw=1.2, rx=6))
    body.append(_label(xs[1] + 224, 182, "open_look() · index_input · slice_stream_bank (cap 64 occ/lane)",
                       color=BLUE_DK, fs=10.8, mono=True))
    body.append(_badge(bx, 155, bw, 44, "once / sent", "no mask / no forget", "#f7f9fb", GRY))

    # Main GPU round enclosure
    body.append(rect(184, 218, 1074, 622, "#ffffff", stroke=TEAL, sw=1.8, rx=10, op=0.88, dash="8 5"))
    body.append(rect(198, 207, 468, 22, TEAL, rx=4))
    body.append(_label(432, 222, "ONE PUMP ROUND (tick t · MPS bf16 Inductor · 0/0/0 host reads)",
                       color="white", fs=11, bold=True))

    # Stage 1: Ascent
    body.append(rect(196, 240, 1050, 148, "#f0fbf8", stroke=TEAL, sw=1.1, rx=7, op=0.75))
    body.append(_label(208, 259, "1. ASCENT  _pump_up()", color=TEAL, anchor="start", fs=12, bold=True))
    body.append(_msg(xs[1], xs[2], 292, "select + gather", color=TEAL, mid="arrt",
                     sub="2.19 ms · gate(expected)"))
    body.append(rect(xs[2] - 66, 308, 412, 46, TEAL_L, stroke=TEAL, sw=1.5, rx=6))
    body.append(_label(xs[2] + 140, 327, "concept[k] → Π[k] → sym[k] → Σ[k] → concept[k+1]",
                       color=BLUE_DK, fs=11, bold=True, mono=True))
    body.append(_label(xs[2] + 140, 345, "narrow K=8 + norm: 13.39 ms  ·  restore: 2.37 ms  ·  symbols: 0.41 ms",
                       color=GRY, fs=10.2, mono=True))
    body.append(_msg(xs[2], xs[6], 373, "opt: PumpPlacement.observe(symbols, active)",
                     color=GRN_DK, mid="arrg", dash="6 4"))
    body.append(_badge(bx, 290, bw, 46, "17.89 ms/rd*", "36.7% of diag", TEAL_L, TEAL))

    # Stage 2: Attention & Proposal
    body.append(rect(196, 398, 1050, 110, "#faf5fc", stroke=PURP, sw=1.1, rx=7, op=0.75))
    body.append(_label(208, 417, "2. ATTENTION & PROPOSAL", color=PURP, anchor="start", fs=12, bold=True))
    body.append(_msg(xs[2], xs[3], 446, "select_concept", color=PURP, mid="arrp",
                     sub="1.43 ms · roots + proprio"))
    body.append(rect(xs[3] - 68, 460, 410, 38, PURP_L, stroke=PURP, sw=1.5, rx=6))
    body.append(_label(xs[3] + 137, 476, "propose leaf (0.40 ms) · _choose_round (4.64 ms)",
                       color=BLUE_DK, fs=10.8, bold=True, mono=True))
    body.append(_label(xs[3] + 137, 491, "OperatorCritic (0.30 ms) · policy sample · CostTape record",
                       color=GRY, fs=10.1))
    body.append(_badge(bx, 430, bw, 46, "6.46 ms/rd", "13.3% of diag", PURP_L, PURP))

    # Stage 3: Action & Edits
    body.append(rect(196, 518, 1050, 106, "#fff8f1", stroke=ORG, sw=1.1, rx=7, op=0.75))
    body.append(_label(208, 537, "3. ACTION & EDITS  (pre-edit snapshot committed_inputs)",
                       color=ORG, anchor="start", fs=12, bold=True))
    body.append(_msg(xs[3], xs[5], 564, "acting_now → GraphPump.act", color=RED_DK, mid="arrr",
                     sub="0.15 ms off / 1.76 ms on · direct stroke to canvas"))
    body.append(_msg(xs[3], xs[4], 600, "rule / swap / leaf", color=ORG, mid="arro",
                     sub="attach (3.60 ms) · enqueue (3.72 ms)"))
    body.append(rect(xs[4] + 18, 582, 344, 30, ORG_L, stroke=ORG, sw=1.2, rx=5))
    body.append(_label(xs[4] + 190, 601, "opt: parallelWff → GraphPump.apply(request)",
                       color=BLUE_DK, fs=10.3, mono=True))
    body.append(_badge(bx, 548, bw, 46, "~7.47 ms/rd", "act + STM + push", ORG_L, ORG))

    # Stage 4: Opt-in Spec Hook (attentionDownward)
    body.append(rect(196, 634, 1050, 56, "#f5eef8", stroke=PURP, sw=1.4, rx=7, dash="6 4"))
    body.append(_label(208, 653, "4. OPT-IN SPEC HOOK  architecture.attentionDownward=false",
                       color=PURP, anchor="start", fs=11.5, bold=True))
    body.append(_msg(xs[3], xs[2], 672, "GraphPump.attend(current, emphasis, issuing)",
                     color=PURP, mid="arrp", dash="6 4",
                     sub="rides single descent below · currently GraphTree.attach-only"))
    body.append(_badge(bx, 639, bw, 46, "opt-in spec", "0 extra pumps", PURP_L, PURP))

    # Stage 5: Single Descent
    body.append(rect(196, 700, 1050, 94, "#f0fbf8", stroke=TEAL, sw=1.1, rx=7, op=0.75))
    body.append(_label(208, 719, "5. SINGLE DESCENT  model.reverse(command)  [SS → CS → PS]",
                       color=TEAL, anchor="start", fs=12, bold=True))
    body.append(_msg(xs[4], xs[2], 742, "GraphPump.intent", color=TEAL, mid="arrt",
                     sub="yields to visualize / extend root"))
    body.append(_msg(xs[2], xs[1], 774, "Salience.above + manifest", color=BLUE, mid="arrb",
                     sub="expected, focus → tick t+1"))
    body.append(_msg(xs[2], xs[6], 768, "order_zero receipt (pre-attend input)",
                     color=GRN_DK, mid="arrg", dash="6 4"))
    body.append(_badge(bx, 724, bw, 46, "9.07 ms/rd", "18.6% of diag", TEAL_L, TEAL))

    # Stage 6: Rollover & Register
    body.append(rect(xs[2] - 74, 804, 622, 28, GRY_L, stroke=GRY, sw=1.3, rx=5))
    body.append(_label(xs[2] + 237, 822,
                       "6. ROLLOVER & REGISTER · reset closed lanes · seal canvas · GraphPump.register",
                       color=BLUE_DK, fs=10.6, bold=True, mono=True))
    body.append(_badge(bx, 800, bw, 36, "~1–3 ms/rd", "carry → t+1", GRY_L, GRY))

    # Brick End (Single Async Host Barrier)
    body.append(rect(22, 856, 1236, 62, GRN_L, stroke=GRN_DK, sw=1.6, rx=7))
    body.append(_label(34, 875, "BRICK END — SINGLE ASYNC HOST BARRIER (0/0/0 producer reads before / at / after)",
                       color=GRN_DK, anchor="start", fs=11, bold=True))
    body.append(_msg(xs[6], xs[0], 898,
                     "LocalLearning.commit() + PumpPlacement.stage() + SparseGraph.adopt()  ·  1 BreakPacket",
                     color=GRN_DK, mid="arrg",
                     sub="atomic check: reject entire brick on non-finite / invalid proposal"))
    body.append(_badge(bx, 864, bw, 46, "0.03 ms", "~33–37 KB packet", GRN_L, GRN_DK))

    # Footer notes
    body.append(txt(W / 2, 956,
                    "* Synchronized diagnostic on ArborStudio B=48 S=4 (48.70 ms/rd total, pre-SensoryCortex index). "
                    "Uninstrumented steady with 64-seat cortex: 110–115 words/s (0 steady graphs, ~97% GPU).",
                    fs=12, fill=BLUE_DK))
    body.append(txt(W / 2, 980,
                    "Spec: doc/ModelLoop.md · doc/plans/2026-12-19-attention-downward-pass.md  |  "
                    "Regenerate: python3 doc/diagrams/gen_diagrams.py single_pump_round.svg",
                    fs=11.5, fill=GRY, italic=True))

    drawing = figure(
        W, H,
        "Single-Pump Cognitive Round",
        "Defaults: singlePump=true · sparseGraph=true · columnNormalizedSigmaPi=true · sensoryCortex=64 · MPS bf16 Inductor",
        body, MARKERS,
    )
    return drawing.replace("<svg ", f'<svg viewBox="0 0 {W} {H}" ', 1)


if __name__ == "__main__":
    write(FILENAME, make())
