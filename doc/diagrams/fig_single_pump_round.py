#!/usr/bin/env python3
"""Draw the single-pump cognitive round for FormalSpec."""
from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRN_DK, GRN_L, GRY_L, PURP, PURP_L,
    RED_DK, TEAL_L, ortho, rect, spec_figure, txt, write,
)

FILENAME = "single_pump_round.svg"


def make():
    body = []

    def stage(top, number, name, fill, color, lines):
        body.append(rect(88, top, 984, 132, fill, stroke=color, sw=1.8, rx=12))
        body.append(txt(117, top+48, number, anchor="start", fs=20, fill=color, bold=True))
        body.append(txt(117, top+88, name, anchor="start", fs=24, fill=color, bold=True))
        for i, text in enumerate(lines):
            body.append(txt(315, top+42+30*i, text, anchor="start", fs=19))

    stage(108, "01", "Ascent", TEAL_L, "#12695d", (
        "Start a fresh lane with an open request.",
        "Combine sensation with the preceding expectation and proprioception.",
        "Lift evidence through Π and Σ to Attention Cortex."))
    stage(278, "02", "Summit", PURP_L, PURP, (
        "Select H points of concentration and a legal grammar operation.",
        "Pair the active extension with its focus in the eight-round ring.",
        "Issue motor intent with pressure and cursor displacement."))
    stage(448, "03", "Descent", BLUE_L, BLUE, (
        "Unroll one resident clause into ordered terminals in SymbolSpace.",
        "Reverse Σ and Π once for the current field. Cache older extensions.",
        "Route motor-addressed terminals onto the order-zero percept basis."))
    stage(618, "04", "Motor commit", "#fbeae8", RED_DK, (
        "Continuous pressure gates the returned concept/percept points.",
        "Disjoint .where boxes keep input looks separate from motor strokes.",
        "A quiet round leaves the canvas intact and emits zero feedback."))
    stage(788, "05", "Feedback", GRY_L, BLUE_DK, (
        "Return the last stroke location, fill and round record at order zero.",
        "Proprioception retains the stroke record ahead of the 16 latches.",
        "Decode accumulated percept points and reset only completed lanes."))
    for y in (240, 410, 580, 750):
        body.append(ortho([(580, y), (580, y+38)], BLUE_DK, "arrd", sw=2.6))
    body.append(ortho([(88, 854), (38, 854), (38, 174), (88, 174)], BLUE, "arrb", sw=2.8))
    body.append(txt(580, 952, "Continuing lanes return to Ascent at t + 1.",
                    fs=19, fill=BLUE, italic=True))
    body.append(rect(88, 976, 984, 72, GRN_L, stroke=GRN_DK, sw=1.8, rx=12))
    body.append(txt(117, 1019, "Brick boundary", anchor="start", fs=21, fill=GRN_DK, bold=True))
    body.append(txt(315, 1019, "Validate the transaction before publishing weight and memory updates.",
                    anchor="start", fs=19))
    return spec_figure(1100, 1072, "Single-pump cognitive round",
                       "One Ascent and one Descent per active lane. Motor commit follows Descent.", body)


if __name__ == "__main__":
    write(FILENAME, make())
