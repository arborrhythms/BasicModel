#!/usr/bin/env python3
"""Draw the ramified orders ladder (Appendix A of FormalSpec)."""
from gen_diagrams import (
    BLUE, BLUE_DK, BLUE_L, GRY, GRY_L, MARKERS, ORG, ORG_L, PURP, RED,
    card, figure, ortho, rect, txt, write,
)

FILENAME = "orders_ladder.svg"


def chip(x, y, label, fill, stroke):
    fs = 19
    w = max(84, int(len(label) * fs * 0.56) + 26)
    return (rect(x, y, w, 38, fill, stroke=stroke, sw=1.6, rx=18) +
            txt(x + w / 2, y + 26, label, fs=fs, fill=BLUE_DK, bold=True)), w


def make():
    W, H = 1320, 820
    b = []
    bands = [
        (2, "Order 2 · Kinds", 118, ORG_L, ORG, ["cat", "dodo", "animal"]),
        (1, "Order 1 · Individuals", 258, "#f5eef8", PURP, ["Felix", "Ciao", "word types"]),
        (0, "Order 0 · Occurrences", 398, BLUE_L, BLUE, ["'this'", "'Felix runs'", "sign / no-op"]),
    ]
    X0, X1 = 365, 955
    for order, label, y, fill, stroke, chips in bands:
        b.append(rect(X0, y, X1 - X0, 118, fill, stroke=stroke, sw=2.2, rx=14))
        b.append(txt(X0 + 20, y + 36, label, anchor="start", fs=23, fill=stroke, bold=True))
        x = X0 + 20
        for c in chips:
            svg_c, w = chip(x, y + 58, c, "#fff", stroke)
            b.append(svg_c)
            x += w + 16

    # Raise arrows (left)
    b.append(ortho([(342, 428), (342, 336)], PURP, "arrp", sw=2.8))
    b.append(ortho([(342, 288), (342, 196)], ORG, "arro", sw=2.8))
    b.append(txt(180, 102, "DEFINITIONS RAISE", fs=21, fill=PURP, bold=True))
    b.append(txt(322, 212, "“Felix is a cat.”", anchor="end", fs=19, fill=BLUE_DK, italic=True))
    b.append(txt(322, 238, "“Ciao is a cat.”", anchor="end", fs=19, fill=BLUE_DK, italic=True))
    b.append(txt(322, 264, "cat: a kind", anchor="end", fs=17.5, fill=GRY))
    b.append(txt(322, 352, "“This is Felix.”", anchor="end", fs=19, fill=BLUE_DK, italic=True))
    b.append(txt(322, 378, "“That is Felix.”", anchor="end", fs=19, fill=BLUE_DK, italic=True))
    b.append(txt(322, 404, "class of occurrences", anchor="end", fs=17.5, fill=GRY))

    # Lower arrows (right)
    b.append(ortho([(978, 196), (978, 288)], RED, "arrr", sw=2.8))
    b.append(ortho([(978, 336), (978, 428)], RED, "arrr", sw=2.8))
    b.append(txt(1140, 102, "NP + VP LOWERS", fs=21, fill=RED, bold=True))
    b.append(txt(998, 218, "“Dodos died out.”", anchor="start", fs=19, fill=BLUE_DK, italic=True))
    b.append(txt(998, 246, "change across members", anchor="start", fs=17.5, fill=GRY))
    b.append(txt(998, 358, "“Felix runs.”", anchor="start", fs=19, fill=BLUE_DK, italic=True))
    b.append(txt(998, 386, "occurrence at order 0", anchor="start", fs=17.5, fill=GRY))

    # Bottom summary cards
    b.append(card(30, 558, 404, 224, "The Raise", [
        "Shared side gathers distinct",
        "members above evidence",
        "threshold, forming a class",
        "one order higher; the word",
        "denotes that new kind.",
    ], "#f5eef8", PURP, title_fs=22, fs=18.5, step=30))
    b.append(card(458, 558, 404, 224, "Selection vs Lowering", [
        "Determiner picks an element",
        "(“the cat” = individual).",
        "Modal withholds lowering,",
        "keeping the clause above",
        "order 0 as an alternative.",
    ], GRY_L, BLUE_DK, title_fs=22, fs=18.5, step=30))
    b.append(card(886, 558, 404, 224, "Raises Nothing", [
        "Identity statements:",
        "  “Paris is the capital.”",
        "Sign and no-op tokens stay",
        "at order 0 forever.",
        "Null concept has no order.",
    ], GRY_L, BLUE_DK, title_fs=22, fs=18.5, step=30))

    head_svg = figure(W, H, "Ramified Orders Ladder: Definitions Raise, Clauses Lower",
                      "Orders live in concepts, not in the grammar; parts of speech stay order-free",
                      b, MARKERS)
    # Bump title bar & subtitle fonts in header
    head_svg = head_svg.replace("height='44'", "height='54'", 1)
    head_svg = head_svg.replace("y='29' text-anchor='middle' font-size='18'", "y='37' text-anchor='middle' font-size='26'", 1)
    head_svg = head_svg.replace("y='66' text-anchor='middle' font-size='13'", "y='80' text-anchor='middle' font-size='19'", 1)
    return head_svg.replace("<svg ", f'<svg viewBox="0 0 {W} {H}" ', 1)


if __name__ == "__main__":
    write(FILENAME, make())
