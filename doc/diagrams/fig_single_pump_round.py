#!/usr/bin/env python3
"""Draw the single-pump cognitive round for FormalSpec."""
from html import escape

from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRN_DK, GRN_L, GRY, GRY_L, GRY_MID,
    ORG, ORG_L, PURP, PURP_L, RED_DK, TEAL_L,
    line, ortho, rect, spec_figure, txt, write,
)

DARK_TEAL = "#12695d"
FILENAME = "single_pump_round.svg"


def make():
    width, height = 1180, 924
    lanes = ("Sensory", "Concepts", "Attn Cortex", "Attention", "STM / MTM", "Motor")
    centers = [232, 326, 432, 536, 636, 728]
    body = []

    def label(x, y, text, color=BLUE_DK, *, size=20, bold=False, anchor="start"):
        body.append(txt(x, y, escape(text), anchor=anchor, fs=size, fill=color, bold=bold))

    def message(start, end, y, text, color, marker, *, size=13.5):
        left, right = centers[start], centers[end]
        body.append(ortho([(left, y), (right, y)], color, marker, sw=2.3))
        label((left + right) / 2, y - 8, text, color, size=size, bold=True, anchor="middle")

    def stage(top, h, name, subtitles, fill, color, lines):
        body.append(rect(24, top, width - 48, h, fill, stroke=color, sw=1.5, rx=9))
        mid = top + h / 2
        if subtitles:
            total = len(subtitles)
            title_y = mid - 9 * total + 4
            label(40, title_y, name, color, size=20, bold=True)
            for i, sub in enumerate(subtitles):
                label(40, title_y + 20 + 18 * i, sub, color, size=13)
        else:
            label(40, mid + 7, name, color, size=20, bold=True)
        for x in centers:
            body.append(line(x, top, x, top + h, stroke=GRY_MID, sw=1.3, dash="5 5"))
        for i, text in enumerate(lines):
            label(774, mid + 5 + 26 * (i - (len(lines) - 1) / 2), text, size=15.5)

    body.append(rect(24, 110, width - 48, 64, BLUE_L, stroke=BLUE, rx=9))
    label(40, 150, "Opening", BLUE_DK, size=20, bold=True)
    label(208, 149,
          "Initial Ascent runs with open-awareness Descent (O = (1, 1)), avoiding over-constraint.",
          size=19)

    label(40, 218, "Stage", GRY, size=19, bold=True)
    for x, name in zip(centers, lanes):
        label(x, 218, name, GRY, size=16, bold=True, anchor="middle")
    label(774, 218, "Effect on the lane", GRY, size=19, bold=True)

    stage(238, 136, "1   Ascent", ("Perception / Conception", "Symbolization"), TEAL_L, DARK_TEAL, (
        "Bottom-up reading / stimulus (cognition).",
        "Percepts + proprio lift via Π and Σ.",
        "Writes co-emergent state to Attention Cortex."))
    message(0, 1, 294, "percepts + proprio", DARK_TEAL, "arrt")
    message(1, 2, 342, "CS (TD/BU) + surprise", DARK_TEAL, "arrt")

    stage(388, 270, "2   Descent", ("Summit Attention:", "Heads, Op, Act"), PURP_L, PURP, (
        "Summit: single unconditional Attention net.",
        "Emits H heads → CS, Language op, Motor act.",
        "look & act retired from discrete menu.",
        "Descent extends heads; error ties in at C."))
    message(2, 3, 438, "cortex", PURP, "arrp")
    message(4, 3, 438, "STM / MTM", PURP, "arrp")
    message(3, 1, 486, "H heads (idea, order) [0 = open]", PURP, "arrp", size=12.5)
    message(3, 4, 534, "Language op (Operator*)", ORG, "arro", size=12.5)
    message(3, 5, 582, "Motor write (non-blocking, 0 = silence)", RED_DK, "arrr", size=12)
    message(1, 0, 630, "extend() / expectation (reconstructs A)", DARK_TEAL, "arrt", size=12)

    stage(672, 108, "3   Rollover", ("Proprioception & reset",), GRY_L, BLUE, (
        "Attention outputs enter proprioception.",
        "Seal output; reset only finished lanes."))
    message(5, 0, 734, "proprioception (heads, op choice, stroke) for t + 1", BLUE, "arrb", size=14.5)

    body.append(rect(24, 802, width - 48, 64, GRN_L, stroke=GRN_DK, rx=9))
    label(40, 842, "Brick boundary", GRN_DK, size=20, bold=True)
    label(246, 841, "Check the transaction before updating weights and memory.", size=19)

    label(width / 2, 900,
          "twoWayPump: A (Ascent ∥ Descent, Tick 0 open) → B (Summit: world + mind) → C (Descent ∥ Ascent, error tie-in; C(t) = A(t+1))",
          GRY, size=15.5, anchor="middle")
    return spec_figure(width, height, "Single-pump cognitive round",
                       "A/B/C twoWayPump with unconditional Summit Attention over Attention Cortex",
                       body)


if __name__ == "__main__":
    write(FILENAME, make())
