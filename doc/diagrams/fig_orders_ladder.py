#!/usr/bin/env python3
"""Draw the ramified orders ladder for FormalSpec."""
from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRY, GRY_L, ORG, ORG_L, PURP, RED,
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
    bands = [
        (2, "Order 2 · Kinds", 118, ORG_L, ORG, ["cat", "dodo", "animal"]),
        (1, "Order 1 · Individuals", 258, "#f5eef8", PURP, ["Felix", "Ciao", "word types"]),
        (0, "Order 0 · Occurrences", 398, BLUE_L, BLUE, ["'this'", "'Felix runs'", "sign / no-op"]),
    ]
    X0, X1 = 277, 763
    for order, label, y, fill, stroke, chips in bands:
        b.append(rect(X0, y, X1 - X0, 118, fill, stroke=stroke, sw=2.2, rx=14))
        b.append(txt(X0 + 20, y + 36, label, anchor="start", fs=23, fill=stroke, bold=True))
        x = X0 + 20
        for c in chips:
            svg_c, w = chip(x, y + 58, c, "#fff", stroke)
            b.append(svg_c)
            x += w + 16

    # Raise arrows (left)
    b.append(ortho([(258, 428), (258, 336)], PURP, "arrp", sw=2.8))
    b.append(ortho([(258, 288), (258, 196)], ORG, "arro", sw=2.8))
    b.append(txt(134, 128, "DEFINITIONS RAISE", fs=19, fill=PURP, bold=True))
    b.append(txt(240, 212, "“Felix is a cat.”", anchor="end", fs=21, fill=BLUE_DK, italic=True))
    b.append(txt(240, 238, "“Ciao is a cat.”", anchor="end", fs=21, fill=BLUE_DK, italic=True))
    b.append(txt(240, 264, "cat: a kind", anchor="end", fs=19, fill=GRY))
    b.append(txt(240, 352, "“This is Felix.”", anchor="end", fs=21, fill=BLUE_DK, italic=True))
    b.append(txt(240, 378, "“That is Felix.”", anchor="end", fs=21, fill=BLUE_DK, italic=True))
    b.append(txt(240, 404, "repeated sightings", anchor="end", fs=19, fill=GRY))

    # Lower arrows (right)
    b.append(ortho([(782, 196), (782, 288)], RED, "arrr", sw=2.8))
    b.append(ortho([(782, 336), (782, 428)], RED, "arrr", sw=2.8))
    b.append(txt(906, 128, "CLAUSES LOWER", fs=19, fill=RED, bold=True))
    b.append(txt(800, 218, "“Dodos died out.”", anchor="start", fs=21, fill=BLUE_DK, italic=True))
    b.append(txt(800, 246, "change in a kind", anchor="start", fs=19, fill=GRY))
    b.append(txt(800, 358, "“Felix runs.”", anchor="start", fs=21, fill=BLUE_DK, italic=True))
    b.append(txt(800, 386, "an occurrence", anchor="start", fs=19, fill=GRY))

    cards = [
        ("Raising an order", ["Sightings identify Felix.",
         "Felix and Ciao support", "the kind named by", "the word “cat”."], PURP),
        ("Selecting a member", ["“The cat” selects one", "member of a kind.",
         "“Felix might run” leaves", "the event possible."], BLUE_DK),
        ("Comparing parts", ["Express both concepts", "in the lower basis.",
         "Then apply part() to", "the aligned codes."], BLUE_DK),
    ]
    for i, (title, rows, color) in enumerate(cards):
        x = 16 + 340 * i
        b.append(rect(x, 552, 328, 230, GRY_L, stroke=color, sw=1.8, rx=10))
        b.append(txt(x + 18, 594, title, anchor="start", fs=23, fill=color, bold=True))
        for j, row in enumerate(rows):
            b.append(txt(x + 18, 638 + 34 * j, row, anchor="start", fs=21))

    return spec_figure(W, H, "Ramified orders of concepts",
                       "An example of how definitions can raise an order and clauses can lower one", b)


if __name__ == "__main__":
    write(FILENAME, make())
