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
    width, height = 1120, 876
    lanes = ("Perception", "Concepts", "Attention", "STM", "Motor")
    centers = [255 + 100 * i for i in range(len(lanes))]
    body = []

    def label(x, y, text, color=BLUE_DK, *, size=20, bold=False, anchor="start"):
        body.append(txt(x, y, escape(text), anchor=anchor, fs=size, fill=color, bold=bold))

    def message(start, end, y, text, color, marker, *, size=14):
        left, right = centers[start], centers[end]
        body.append(ortho([(left, y), (right, y)], color, marker, sw=2.4))
        label((left + right) / 2, y - 9, text, color, size=size, bold=True, anchor="middle")

    def stage(top, h, name, subtitles, fill, color, lines):
        body.append(rect(24, top, 1072, h, fill, stroke=color, sw=1.5, rx=9))
        mid = top + h / 2
        if subtitles:
            total = len(subtitles)
            title_y = mid - 9 * total + 4
            label(44, title_y, name, color, size=21, bold=True)
            for i, sub in enumerate(subtitles):
                label(44, title_y + 20 + 18 * i, sub, color, size=13.5)
        else:
            label(44, mid + 7, name, color, size=21, bold=True)
        for x in centers:
            body.append(line(x, top, x, top + h, stroke=GRY_MID, sw=1.3, dash="5 5"))
        for i, text in enumerate(lines):
            label(706, mid + 5 + 26 * (i - (len(lines) - 1) / 2), text, size=16)

    body.append(rect(24, 110, 1072, 64, BLUE_L, stroke=BLUE, rx=9))
    label(44, 150, "Opening", BLUE_DK, size=21, bold=True)
    label(210, 149, "Initial Ascent runs with open-awareness Descent (O = (1, 1)), avoiding over-constraint.",
          size=19)

    label(44, 218, "Stage", GRY, size=20, bold=True)
    for x, name in zip(centers, lanes):
        label(x, 218, name, GRY, size=17, bold=True, anchor="middle")
    label(706, 218, "Effect on the lane", GRY, size=19, bold=True)

    stage(238, 136, "1   Ascent", ("Perception / Conception", "Symbolization"), TEAL_L, DARK_TEAL, (
        "Bottom-up reading / stimulus (cognition).",
        "Percepts + proprio lift via Π and Σ.",
        "Parallel with Descent from tick t ≥ 1."))
    message(0, 1, 294, "percepts + proprio", DARK_TEAL, "arrt")
    message(1, 2, 342, "graph + surprise", DARK_TEAL, "arrt")

    stage(388, 224, "2   Descent", ("Attention: Look, Act,", "Operator*"), PURP_L, PURP, (
        "Top-down writing / response (imagination).",
        "Look: (idea, order) → .what / .where.",
        "Act: prepared strokes to Motor Cortex.",
        "Operator*: edits STM / MTM on cortices."))
    message(2, 1, 436, "Look: (idea, order)", PURP, "arrp")
    message(1, 0, 482, "expectation", DARK_TEAL, "arrt")
    message(2, 4, 528, "Act: motor write", RED_DK, "arrr")
    message(2, 3, 574, "Operator*: STM / MTM", ORG, "arro")

    stage(626, 108, "3   Rollover", ("Proprioception & reset",), GRY_L, BLUE, (
        "Write Attention outputs to proprioception.",
        "Seal output; reset only finished lanes."))
    message(4, 0, 688, "proprioceptive feedback for round t + 1", BLUE, "arrb", size=15)

    body.append(rect(24, 756, 1072, 64, GRN_L, stroke=GRN_DK, rx=9))
    label(44, 796, "Brick boundary", GRN_DK, size=20, bold=True)
    label(250, 795, "Check the transaction before updating weights and memory.", size=19)

    label(width / 2, 852,
          "Ascent (cognition) and Descent (imagination) run in parallel from t ≥ 1   ·   Tick 0 Descent is open awareness",
          GRY, size=17, anchor="middle")
    return spec_figure(width, height, "Single-pump cognitive round",
                       "Ascent (cognition) and Descent (imagination) share the same sparse graph and weight version",
                       body)


if __name__ == "__main__":
    write(FILENAME, make())
