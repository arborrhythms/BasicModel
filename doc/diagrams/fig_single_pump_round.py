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
    width, height = 1120, 1010
    lanes = ("Perception", "Concepts", "Attention", "STM", "Motor")
    centers = [237 + 115 * i for i in range(len(lanes))]
    body = []

    def label(x, y, text, color=BLUE_DK, *, size=21, bold=False, anchor="start"):
        body.append(txt(x, y, escape(text), anchor=anchor, fs=size, fill=color, bold=bold))

    def message(start, end, y, text, color, marker):
        left, right = centers[start], centers[end]
        body.append(ortho([(left, y), (right, y)], color, marker, sw=2.4))
        label((left + right) / 2, y - 11, text, color, size=18, bold=True, anchor="middle")

    def stage(top, h, name, fill, color, lines):
        body.append(rect(24, top, 1072, h, fill, stroke=color, sw=1.5, rx=9))
        label(44, top + h / 2 + 7, name, color, size=21, bold=True)
        for x in centers:
            body.append(line(x, top, x, top + h, stroke=GRY_MID, sw=1.3, dash="5 5"))
        for i, text in enumerate(lines):
            label(747, top + h / 2 + 6 + 28 * (i - (len(lines) - 1) / 2), text, size=20)

    body.append(rect(24, 110, 1072, 64, BLUE_L, stroke=BLUE, rx=9))
    label(44, 150, "Opening look", BLUE_DK, size=21, bold=True)
    label(310, 150, "Index occurrences and open the sensory gate for the new lane.")
    label(44, 218, "Tick", GRY, bold=True)
    for x, name in zip(centers, lanes):
        label(x, 218, name, GRY, size=20, bold=True, anchor="middle")
    label(747, 218, "Effect on the lane", GRY, bold=True)

    stage(238, 90, "1   Ascent", TEAL_L, DARK_TEAL, (
        "Π forms symbols in one order.",
        "Σ lifts them to the next order."))
    message(0, 1, 294, "evidence", DARK_TEAL, "arrt")
    message(1, 2, 294, "field", DARK_TEAL, "arrt")

    stage(340, 90, "2   Proposal", PURP_L, PURP, (
        "Read roots, field and feedback.",
        "Propose a leaf. Choose an action."))
    message(1, 2, 397, "peak", PURP, "arrp")
    message(3, 2, 397, "roots", PURP, "arrp")

    stage(442, 114, "3   Act / edit", ORG_L, ORG, (
        "act() reads the pre-edit state.",
        "enqueue() accepts a proposed leaf.",
        "Unused proposals expire."))
    message(2, 4, 486, "optional stroke", RED_DK, "arrr")
    message(2, 3, 538, "edits", ORG, "arro")

    stage(568, 88, "4   Emphasis", PURP_L, PURP, (
        "Focus on live concepts.",
        "Preserve the observation."))
    message(2, 1, 624, "focus", PURP, "arrp")

    stage(668, 90, "5   Descent", TEAL_L, DARK_TEAL, (
        "Restore the scale from ascent.",
        "Return a sensory expectation."))
    message(2, 1, 725, "intent", DARK_TEAL, "arrt")
    message(1, 0, 725, "expectation", DARK_TEAL, "arrt")

    stage(770, 88, "6   Rollover", GRY_L, BLUE, (
        "Seal the completed output.",
        "Reset only finished lanes."))
    message(4, 0, 826, "feedback for the next encounter", BLUE, "arrb")

    body.append(rect(24, 882, 1072, 64, GRN_L, stroke=GRN_DK, rx=9))
    label(44, 922, "Brick boundary", GRN_DK, size=21, bold=True)
    label(310, 922, "Check the transaction before updating weights and memory.")
    label(width / 2, 986, "Standard return at t + 1   ·   Optional two-way return at t + 2 within the same sentence",
          GRY, anchor="middle")
    return spec_figure(width, height, "Single-pump cognitive round",
                       "One ascent and one descent share the same sparse graph and weight version", body)


if __name__ == "__main__":
    write(FILENAME, make())
