#!/usr/bin/env python3
"""Draw the single-pump cognitive round sequence diagram (Appendix C of FormalSpec)."""
from html import escape

from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRN_DK, GRN_L, GRY, GRY_L, GRY_MID, MARKERS,
    ORG, ORG_L, PURP, PURP_L, RED_DK, RED_L, TEAL, TEAL_L,
    figure, line, ortho, rect, txt, write,
)

FILENAME = "single_pump_round.svg"


def _label(x, y, text, color=BLUE_DK, anchor="middle", fs=19, bold=False):
    return txt(x, y, escape(text), anchor=anchor, fs=fs, fill=color, bold=bold)


def _msg(x1, x2, y, label, color=BLUE_DK, mid="arrd", dash="", sub=None):
    parts = [ortho([(x1, y), (x2, y)], color=color, mid=mid, sw=2.2, dash=dash)]
    cx = (x1 + x2) / 2
    parts.append(_label(cx, y - 9, label, color=color, fs=18.5, bold=True))
    if sub:
        parts.append(_label(cx, y + 21, sub, color=GRY, fs=16))
    return "\n".join(parts)


def make():
    W, H = 1440, 1010
    lane_w = 196
    lanes = [
        ("Input", 122, GRY_L, GRY),
        ("Percepts (PS)", 344, BLUE_L, BLUE),
        ("Graph (CS)", 566, TEAL_L, TEAL),
        ("Attention / Q", 788, PURP_L, PURP),
        ("STM / Grammar", 1010, ORG_L, ORG),
        ("Motor / Memory", 1232, RED_L, RED_DK),
    ]
    xs = [c[1] for c in lanes]
    body = []

    # Swimlane headers + lifelines
    for title, cx, fill, stroke in lanes:
        body.append(rect(cx - lane_w / 2, 104, lane_w, 48, fill, stroke=stroke, sw=2.0, rx=8))
        body.append(txt(cx, 136, escape(title), fs=21, fill=stroke, bold=True))
        body.append(line(cx, 152, cx, 948, stroke=GRY_MID, sw=1.4, dash="6 6"))

    # Opening Look
    body.append(rect(24, 170, 1392, 74, "#f7f9fb", stroke=GRY_MID, sw=1.6, rx=8))
    body.append(_label(40, 196, "OPENING LOOK (once per sentence)", color=GRY, anchor="start", fs=18, bold=True))
    body.append(_msg(xs[0], xs[1], 218, "unmasked input", color=BLUE, mid="arrb"))
    body.append(rect(xs[1] + 24, 188, 560, 42, BLUE_L, stroke=BLUE, sw=1.5, rx=7))
    body.append(_label(xs[1] + 304, 216, "Index occurrences & opening field (no forgetting)", color=BLUE_DK, fs=18))

    # Main Round Box
    body.append(rect(236, 264, 1180, 564, "#ffffff", stroke=TEAL, sw=2.2, rx=12, dash="10 6"))
    body.append(rect(256, 248, 430, 30, TEAL, rx=6))
    body.append(_label(471, 270, "ONE COGNITIVE ROUND (tick t)", color="white", fs=19, bold=True))

    # Stage 1: Ascent
    body.append(rect(252, 290, 1148, 102, "#f0fbf8", stroke=TEAL, sw=1.4, rx=8))
    body.append(_label(268, 316, "1. ASCENT", color=TEAL, anchor="start", fs=19, bold=True))
    body.append(_msg(xs[1], xs[2], 350, "≤ 64 gated", color=TEAL, mid="arrt", sub="by expected"))
    body.append(rect(xs[2] + 22, 316, 610, 52, TEAL_L, stroke=TEAL, sw=1.8, rx=7))
    body.append(_label(xs[2] + 327, 349, "concept[k] → Π[k] → symbol[k] → Σ[k] → concept[k+1]",
                       color=BLUE_DK, fs=19, bold=True))

    # Stage 2: Attention & Q-Learning
    body.append(rect(252, 404, 1148, 86, "#faf5fc", stroke=PURP, sw=1.4, rx=8))
    body.append(_label(268, 430, "2. ATTENTION & PROPOSAL", color=PURP, anchor="start", fs=19, bold=True))
    body.append(_msg(xs[2], xs[3], 456, "peak concept", color=PURP, mid="arrp"))
    body.append(rect(xs[3] + 22, 424, 520, 48, PURP_L, stroke=PURP, sw=1.8, rx=7))
    body.append(_label(xs[3] + 282, 455, "propose leaf · Q-critic · sample operator", color=BLUE_DK, fs=19))

    # Stage 3: Action & Edits
    body.append(rect(252, 502, 1148, 104, "#fff8f1", stroke=ORG, sw=1.4, rx=8))
    body.append(_label(268, 528, "3. ACTION & EDITS", color=ORG, anchor="start", fs=19, bold=True))
    body.append(_msg(xs[3], xs[4], 556, "rule / swap / leaf", color=ORG, mid="arro", sub="update STM roots"))
    body.append(_msg(xs[3], xs[5], 586, "act stroke", color=RED_DK, mid="arrr"))

    # Stage 4: Opt-in emphasis
    body.append(rect(252, 618, 1148, 66, "#f5eef8", stroke=PURP, sw=1.6, rx=8, dash="7 5"))
    body.append(_label(268, 646, "4. TOP-DOWN EMPHASIS (opt-in)", color=PURP, anchor="start", fs=18, bold=True))
    body.append(_msg(xs[3], xs[2], 662, "add emphasis before descent", color=PURP, mid="arrp", dash="7 5"))

    # Stage 5: Single Descent
    body.append(rect(252, 696, 1148, 116, "#f0fbf8", stroke=TEAL, sw=1.4, rx=8))
    body.append(_label(268, 722, "5. SINGLE DESCENT  (SS → CS → PS)", color=TEAL, anchor="start", fs=19, bold=True))
    body.append(_msg(xs[4], xs[2], 752, "intent / root", color=TEAL, mid="arrt"))
    body.append(_msg(xs[2], xs[1], 784, "expected & focus → t+1", color=BLUE, mid="arrb"))
    body.append(_msg(xs[2], xs[5], 768, "order-0 receipt", color=GRN_DK, mid="arrg", dash="7 5"))

    # Brick end
    body.append(rect(24, 846, 1392, 84, GRN_L, stroke=GRN_DK, sw=2.0, rx=8))
    body.append(_label(40, 874, "6. ROLLOVER & BRICK-END COMMIT", color=GRN_DK, anchor="start", fs=19, bold=True))
    body.append(_msg(xs[5], xs[0], 904, "local frame update · atomic commit check (forgetting runs only in Sleep)",
                     color=GRN_DK, mid="arrg"))

    body.append(txt(W / 2, H - 16, "One matched ascent and descent per cognitive tick; no separate thinking loop.",
                    fs=18.5, fill=GRY, italic=True))

    drawing = figure(
        W, H,
        "Single-Pump Cognitive Round",
        "Matched bottom-up perception and top-down expectation on one sparse graph",
        body, MARKERS,
    )
    drawing = drawing.replace("height='44'", "height='54'", 1)
    drawing = drawing.replace("y='29' text-anchor='middle' font-size='18'", "y='37' text-anchor='middle' font-size='26'", 1)
    drawing = drawing.replace("y='66' text-anchor='middle' font-size='13'", "y='80' text-anchor='middle' font-size='19'", 1)
    return drawing.replace("<svg ", f'<svg viewBox="0 0 {W} {H}" ', 1)


if __name__ == "__main__":
    write(FILENAME, make())
