#!/usr/bin/env python3
"""Draw the ramified orders ladder for FormalSpec."""
from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRY_L, ORG, ORG_L, PURP, RED,
    spec_figure, ortho, rect, txt, write,
)

FILENAME = "orders_ladder.svg"


def chip(x, y, label, fill, stroke):
    fs = 21
    w = max(84, int(len(label) * fs * 0.56) + 26)
    return (rect(x, y, w, 38, fill, stroke=stroke, sw=1.6, rx=18) +
            txt(x + w / 2, y + 26, label, fs=fs, fill=BLUE_DK, bold=True)), w


def make():
    W, H = 1040, 814
    b = []
    # Grammatical levels are distinct from physical graph rows.
    bands = [
        ("Order 2 · Kinds of kinds", 118, ORG_L, ORG, ["N2", "V2", "E2"]),
        ("Order 1 · First kinds and predicates", 258, "#f5eef8", PURP, ["cat", "runs", "E1"]),
        ("Order 0 · Individuals and events", 398, BLUE_L, BLUE, ["Felix", "a cat", "E0"]),
    ]
    for label, y, fill, stroke, chips in bands:
        b.append(rect(277, y, 486, 118, fill, stroke=stroke, sw=2.2, rx=14))
        b.append(txt(297, y + 36, label, anchor="start", fs=22, fill=stroke, bold=True))
        x = 297
        for c in chips:
            svg_c, w = chip(x, y + 58, c, "#fff", stroke)
            b.append(svg_c)
            x += w + 16

    for y in (196, 336):
        b.append(ortho([(258, y+92), (258, y)], PURP, "arrp", sw=2.8))
        b.append(ortho([(782, y), (782, y+92)], RED, "arrr", sw=2.8))
    b.append(txt(134, 143, "RAISE", fs=19, fill=PURP, bold=True))
    b.append(txt(906, 143, "LOWER", fs=19, fill=RED, bold=True))
    for y, left, right in [
            (230, "Group first kinds", "Select a first kind"),
            (257, "into a higher kind.", "from a higher kind."),
            (368, "Group individuals", "“cat” → “a cat”"),
            (395, "under “cat”.", "N1 → N0")]:
        b.append(txt(238, y, left, anchor="end", fs=19))
        b.append(txt(802, y, right, anchor="start", fs=19))

    cards = [
        ("Ideas", ["N denotes a nominal.", "V denotes a predicate.", "E denotes an event.", "A verb spans ≥ 2 moments."], PURP),
        ("One step at a time", ["A determiner lowers", "its argument once.", "An individual cannot", "be lowered again."], BLUE_DK),
        ("Judgments", ["“Felix is a cat” relates", "N0 to N1 by inclusion.", "The judgment R has", "no grammatical order."], BLUE_DK),
    ]
    for i, (title, rows, color) in enumerate(cards):
        x = 16 + 340 * i
        b.append(rect(x, 552, 328, 230, GRY_L, stroke=color, sw=1.8, rx=10))
        b.append(txt(x + 18, 594, title, anchor="start", fs=23, fill=color, bold=True))
        for j, row in enumerate(rows):
            b.append(txt(x + 18, 638 + 34 * j, row, anchor="start", fs=21))

    return spec_figure(W, H, "Ramified orders of concepts",
                       "An idea carries an order through memory. A judgment relates ideas across orders.", b)


if __name__ == "__main__":
    write(FILENAME, make())
