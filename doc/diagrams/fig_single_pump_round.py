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
        "Start a fresh lane with an open request (x = 0 central sulcus).",
        "Join Sensory (x &gt; 0), Motor (x &lt; 0) via dorsal .where, and proprio.",
        "Lift unified evidence through Π and Σ into Attention Cortex."))
    stage(278, "02", "Summit", PURP_L, PURP, (
        "Emit H undivided (idea, order) points and a legal grammar operation.",
        "Read Attention Cortex from the graph alone (no direct focus wire).",
        "Pair the active extension with its focus in the eight-round ring."))
    stage(448, "03", "Descent", BLUE_L, BLUE, (
        "Unroll one resident clause into ordered terminals in SymbolSpace.",
        "Reverse Σ and Π once in general descent; keep concepts opaque.",
        "Illuminate Sensory (x &gt; 0) and Motor (x &lt; 0); demux at the boundary."))
    stage(618, "04", "Motor commit", "#fbeae8", RED_DK, (
        "Accumulate illuminated x &lt; 0 pre-stamped slots in Motor Cortex.",
        "Decode at close onto basic_percepts by norm-invariant .what match.",
        "A quiet round leaves the canvas intact; outputs stay in [0, 1]."))
    stage(788, "05", "Feedback", GRY_L, BLUE_DK, (
        "Motor Cortex retains written strokes for the next Ascent.",
        "Proprioception carries operator, progress, clock and 16 latches.",
        "Seal completed outputs and reset only lanes that roll over."))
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
