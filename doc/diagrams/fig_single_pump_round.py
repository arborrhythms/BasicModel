#!/usr/bin/env python3
"""Draw the single-pump cognitive round for FormalSpec."""
from html import escape

from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRN_DK, GRN_L, GRY, GRY_L, GRY_MID,
    ORG, PURP, PURP_L, RED_DK, TEAL_L,
    line, ortho, rect, spec_figure, txt, write,
)

DARK_TEAL = "#12695d"
FILENAME = "single_pump_round.svg"


def make():
    width, height = 1180, 1020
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

    stage(238, 132, "1   Ascent", ("Perception / Conception", "Symbolization"), TEAL_L, DARK_TEAL, (
        "Phase A: bottom-up world → mind (cognition).",
        "Percepts + proprio lift via Π and Σ.",
        "Writes co-emergent state to Attention Cortex."))
    message(0, 1, 292, "percepts + proprio", DARK_TEAL, "arrt")
    message(1, 2, 340, "CS (TD/BU) + surprise", DARK_TEAL, "arrt")

    stage(384, 224, "2   Summit", ("World + Mind Update:", "Heads, Op, Act"), PURP_L, PURP, (
        "Phase B: world update cached per sentence.",
        "Single unconditional Attention network.",
        "Emits H heads → CS, Language op, Motor act.",
        "look & act retired from discrete menu."))
    message(2, 3, 432, "cortex", PURP, "arrp")
    message(4, 3, 432, "STM / MTM", PURP, "arrp")
    message(3, 1, 480, "H heads (idea, order) [0 = open]", PURP, "arrp", size=12.5)
    message(3, 4, 528, "Language op (Operator*)", ORG, "arro", size=12.5)
    message(3, 5, 576, "Motor write (non-blocking, 0 = silence)", RED_DK, "arrr", size=12)

    stage(622, 132, "3   Descent", ("Apply Ops & extend()", "Error Tie-In"), TEAL_L, DARK_TEAL, (
        "Phase C: top-down mind → world (imagination).",
        "Applies ops and extend()s active heads.",
        "Reconstructs A; ties in mind & world error."))
    message(4, 1, 676, "apply operators", DARK_TEAL, "arrt", size=13)
    message(1, 0, 724, "extend() / expectation (reconstructs A)", DARK_TEAL, "arrt", size=12)

    stage(768, 108, "4   Rollover", ("Proprioception & reset",), GRY_L, BLUE, (
        "Summit outputs enter proprioception.",
        "Seal output; reset only finished lanes."))
    message(5, 0, 830, "proprioception (heads, op choice, stroke) for t + 1", BLUE, "arrb", size=14.5)

    body.append(rect(24, 898, width - 48, 64, GRN_L, stroke=GRN_DK, rx=9))
    label(40, 938, "Brick boundary", GRN_DK, size=20, bold=True)
    label(246, 937, "Check the transaction before updating weights and memory.", size=19)

    label(width / 2, 996,
          "twoWayPump: A (Ascent ∥ Descent, Tick 0 open) → B (Summit: world + mind) → C (Descent ∥ Ascent, error tie-in; C(t) = A(t+1))",
          GRY, size=15.5, anchor="middle")
    return spec_figure(width, height, "Single-pump cognitive round",
                       "A/B/C twoWayPump: Ascent, Summit (unconditional Attention), Descent, and Rollover",
                       body)


if __name__ == "__main__":
    write(FILENAME, make())
