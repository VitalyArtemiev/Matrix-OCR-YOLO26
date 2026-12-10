"""The coverage corpus: a fixed list of scenes that together exercise every
class and every variation we agreed on.

Each scene is seeded from its own name, so it is repeatable, and adding or
reordering scenes does not change the others.
"""
from __future__ import annotations

import itertools
import random
import zlib
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from . import other_content as oc
from .matrix_spec import (
    MISALIGNED_PERSPECTIVE, MISALIGNED_ROTATION_DEG, NORMAL_PERSPECTIVE, NORMAL_ROTATION_DEG, PAPER_WEIGHTS,
    RULING_WEIGHTS, TEXT_FONTS, Bracket, Camera, Cell, Matrix, Scene, float_cell, frac_cell, int_cell, is_misaligned,
)

BRACKETS = (Bracket.PAREN, Bracket.BRACKET, Bracket.PLAIN, Bracket.BARS, Bracket.DOUBLE_BARS)


# ---------------------------------------------------------------------------
# Builders.
# ---------------------------------------------------------------------------

def ints(rows: int, cols: int, seed: int) -> list[list[Cell]]:
    rng = random.Random(seed)
    return [[int_cell(rng.randint(-99, 499)) for _ in range(cols)] for _ in range(rows)]


def fractions(rows: int, cols: int, seed: int, display: bool = True) -> list[list[Cell]]:
    rng = random.Random(seed)
    return [[frac_cell(rng.randint(0, 19), rng.choice((2, 3, 4, 5, 7, 8)), display) for _ in range(cols)]
            for _ in range(rows)]


def mixed(rows: int, cols: int, seed: int, display: bool = True) -> list[list[Cell]]:
    rng = random.Random(seed)
    return [[frac_cell(rng.randint(0, 19), rng.choice((2, 3, 4, 5, 7)), display) if rng.random() < 0.4
             else int_cell(rng.randint(-99, 499)) for _ in range(cols)] for _ in range(rows)]


def grid(bracket: Bracket, cells: list[list[Cell]], vseps: Sequence[int] = (),
         hseps: Sequence[int] = (), gap: float = 0.0, row_gap: float | None = None) -> Matrix:
    """A matrix from ready cells. Rows of fractions get room between them unless
    the caller says how much."""
    if row_gap is None:
        row_gap = 0.5 if any(cell.kind == "frac" for row in cells for cell in row) else 0.0
    return Matrix(bracket, cells, list(vseps), list(hseps), gap, row_gap)


def _draw(rng: np.random.Generator, weights: dict[str, int]) -> str:
    return str(rng.choice(list(weights), p=np.array(list(weights.values()), float) / sum(weights.values())))


def camera_in_normal_range(rng: np.random.Generator, **overrides) -> Camera:
    """A hand-held shot inside the normal framing range, with mild camera effects."""
    base = Camera(
        fill=float(rng.uniform(0.62, 0.90)),
        rotation=float(rng.uniform(-0.8, 0.8) * NORMAL_ROTATION_DEG),
        perspective=float(rng.uniform(0.005, 0.035)),
        offset=(float(rng.uniform(-0.02, 0.02)), float(rng.uniform(-0.02, 0.02))),
        blur=float(rng.choice((0.0, 0.0, 0.6, 1.0))),
        noise=float(rng.uniform(0, 4)),
        brightness=float(rng.uniform(0.92, 1.06)),
        contrast=float(rng.uniform(0.94, 1.06)),
        gamma=float(rng.uniform(0.9, 1.1)),
        cast=(float(rng.uniform(0.97, 1.03)), 1.0, float(rng.uniform(0.97, 1.03))),
        shadow=float(rng.uniform(0, 0.15)),
        jpeg_quality=int(rng.integers(90, 101)),
        paper=_draw(rng, PAPER_WEIGHTS),
        ruling=_draw(rng, RULING_WEIGHTS),
        text_font=str(rng.choice(TEXT_FONTS)),
    )
    return replace(base, **overrides)


def scene(name: str, group: str, font: str, matrix: Matrix | None = None,
          distractors: Sequence[oc.Distractor] = (), misaligned: bool = False, **overrides) -> Scene:
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    camera = camera_in_normal_range(rng, **overrides)
    # A scene must sit clearly on one side of the line between normal and misaligned.
    if misaligned != is_misaligned(camera):
        raise ValueError(f"{name}: its framing does not match misaligned={misaligned}")
    return Scene(name=name, group=group, font=font, camera=camera, matrix=matrix,
                 distractors=list(distractors), misaligned=misaligned)


# ---------------------------------------------------------------------------
# The corpus.
# ---------------------------------------------------------------------------

def corpus(available_fonts: Sequence[str]) -> list[Scene]:
    """Every coverage scene, using the fonts that work on this machine."""
    if not available_fonts:
        raise ValueError("no fonts available")
    fonts = itertools.cycle(available_fonts)
    scenes: list[Scene] = []
    o, u, d = oc.other, oc.unclear, oc.distractor
    symbol, expression, number = oc.OtherKind.SYMBOL, oc.OtherKind.EXPRESSION, oc.OtherKind.NUMBER_FORM
    stacked, scribble, blur, struck = (oc.UnclearStyle.STACKED, oc.UnclearStyle.SCRIBBLE,
                                       oc.UnclearStyle.BLUR, oc.UnclearStyle.STRUCK)

    # 1. Every bracket type with four kinds of content, a different font each time.
    #    (label, content builder, rows, columns)
    contents = (
        ("ints", ints, 3, 3), ("mixed", mixed, 3, 4), ("fracs", fractions, 2, 3), ("small", ints, 2, 2),
    )
    for index, bracket in enumerate(BRACKETS):
        for kind, (label, make, rows, cols) in enumerate(contents):
            order = 4 * index + kind
            # Every other scene has a comma list next to it that must be ignored.
            comma_list = [d(r"\left(1, 2, 3\right)", "below")] if order % 2 == 0 else []
            scenes.append(scene(f"{bracket.value}-{label}", "brackets", next(fonts),
                                grid(bracket, make(rows, cols, 100 + order)), comma_list))

    # 2. Separator rules, in every bracket type that can carry them.
    separators = (
        ("paren-vsep", Bracket.PAREN, ints(3, 3, 110), (1,), (), 0.0),
        ("bracket-vsep", Bracket.BRACKET, ints(3, 4, 111), (2,), (), 0.0),
        ("plain-vsep", Bracket.PLAIN, ints(3, 3, 112), (1,), (), 0.0),
        ("paren-vsep-two", Bracket.PAREN, ints(3, 5, 113), (1, 3), (), 0.0),
        ("paren-hsep", Bracket.PAREN, ints(4, 3, 114), (), (2,), 0.0),
        ("bracket-hsep-gapped", Bracket.BRACKET, ints(3, 3, 115), (), (1,), 0.18),
        ("plain-hsep-gapped", Bracket.PLAIN, ints(4, 2, 116), (), (1,), 0.25),
        ("paren-both", Bracket.PAREN, mixed(4, 4, 117), (2,), (2,), 0.15),
        ("bracket-vsep-fracs", Bracket.BRACKET, fractions(2, 3, 118), (1,), (), 0.0),
        ("plain-both-tight", Bracket.PLAIN, ints(3, 4, 119), (2,), (1,), 0.0),
    )
    scenes += [scene(name, "separators", next(fonts), grid(bracket, cells, vseps, hseps, gap))
               for name, bracket, cells, vseps, hseps, gap in separators]

    # 3. Shapes: row and column matrices, a dense one, and rectangles.
    #    A column matrix is tall: with the tuple beside it at the same font size
    #    it only fits below, and only when the matrix is not too large.
    shapes = (
        ("row-1x2-paren", Bracket.PAREN, ints(1, 2, 120), [d(r"\left[7, 8\right]", "below")], {}),
        ("row-1x3-bracket", Bracket.BRACKET, ints(1, 3, 121), [], {}),
        ("row-1x4-bars", Bracket.BARS, ints(1, 4, 122), [], {}),
        ("row-1x5-double-bars", Bracket.DOUBLE_BARS, ints(1, 5, 123), [], {}),
        ("row-1x6-paren-fracs", Bracket.PAREN, fractions(1, 6, 124), [], {}),
        ("col-4x1-bracket", Bracket.BRACKET, ints(4, 1, 125), [d(r"\left(a, b\right)", "right")], {"fill": 0.55}),
        ("col-6x1-paren", Bracket.PAREN, ints(6, 1, 126), [], {}),
        ("dense-6x6-paren", Bracket.PAREN, ints(6, 6, 127), [], {}),
        ("rect-4x5-paren-mixed", Bracket.PAREN, mixed(4, 5, 128), [], {}),
        ("rect-5x4-bracket-fracs", Bracket.BRACKET, fractions(5, 4, 129), [], {}),
        ("wide-2x6-plain", Bracket.PLAIN, ints(2, 6, 130), [], {}),
    )
    scenes += [scene(name, "shapes", next(fonts), grid(bracket, cells), others, **overrides)
               for name, bracket, cells, others, overrides in shapes]

    # 4. `other_member`: one scene per kind of content and per unclear effect.
    others = (
        ("other-symbol", Bracket.PAREN, [[o("a"), o("b")], [o("c"), o("d")]]),
        ("other-subscript", Bracket.BRACKET, [[o("x_1"), int_cell(2), o("y_n")],
                                              [o("a_{ij}"), frac_cell(1, 2), o("b_k")]]),
        ("other-greek", Bracket.BARS, [[o(r"\alpha"), o(r"\beta")], [o(r"\theta"), o(r"\lambda")]]),
        ("other-styles", Bracket.PAREN, [[o(r"\mathcal{A}"), o(r"\mathfrak{m}"), o(r"\mathbb{R}")],
                                         [o(r"\mathsf{M}"), int_cell(7), o(r"\mathtt{T}")],
                                         [o(r"\mathcal{B}"), o(r"\mathfrak{g}"), o(r"\mathbb{N}")]]),
        ("other-expression", Bracket.PAREN, [[o("1+2", expression), o("2x-1", expression)],
                                             [o("x+y", expression), o("-3a", expression)]]),
        ("other-function", Bracket.BRACKET, [[o(r"\sin x", expression), o(r"\cos\theta", expression)],
                                             [o(r"\tan x", expression), o(r"\ln x", expression)]]),
        ("other-number-form", Bracket.PAREN, [[o("7/8", number), o(r"1\,000", number), o("12345", number)],
                                              [o("-5/7", number), o(r"\pm 5", number), o("2468", number)]]),
        ("other-mixed", Bracket.BRACKET, [[int_cell(1), o("a"), frac_cell(2, 3)],
                                          [o("x+1", expression), int_cell(5), o("b_2")],
                                          [int_cell(7), int_cell(-4), o("y")]]),
        ("unclear-stacked", Bracket.PAREN, [[int_cell(12), u("34", stacked), int_cell(5)],
                                            [int_cell(-7), int_cell(8), u("91", stacked)],
                                            [frac_cell(3, 4), int_cell(0), int_cell(2)]]),
        ("unclear-scribble", Bracket.BRACKET, [[int_cell(23), u("45", scribble), int_cell(6)],
                                               [frac_cell(1, 2), int_cell(8), u("-9", scribble)]]),
        ("unclear-blur", Bracket.PAREN, [[frac_cell(2, 3), u("17", blur)], [int_cell(4), int_cell(-5)]]),
        ("unclear-struck", Bracket.DOUBLE_BARS, [[int_cell(31), u("42", struck)], [int_cell(6), u("5", struck)],
                                                 [int_cell(-8), int_cell(9)]]),
    )
    scenes += [scene(name, "other", next(fonts), grid(bracket, cells)) for name, bracket, cells in others]

    # 5. How documents space rows of fractions: full-size with room, full-size
    #    as LaTeX sets them by default (one row right on top of the next), and
    #    the small style a LaTeX array gives unless asked otherwise.
    spacing = (
        ("frac-display-roomy", fractions(3, 3, 140), 0.6),
        ("frac-display-touching", fractions(3, 3, 141), 0.0),
        ("frac-text-style", fractions(3, 3, 142, display=False), 0.3),
    )
    scenes += [scene(name, "spacing", next(fonts), grid(Bracket.PAREN, cells, row_gap=gap))
               for name, cells, gap in spacing]

    # 6. Negatives: things that must not be detected. There is no matrix here;
    #    the items are only things to leave unlabelled.
    negatives = (
        ("neg-comma-numbers-paren", [d(r"\left(1, 2, 3\right)", "below")]),
        ("neg-comma-numbers-bracket", [d(r"\left[4, 5, 6\right]", "below")]),
        ("neg-letters-paren", [d(r"\left(a, b, c\right)", "below")]),
        ("neg-letters-bracket", [d(r"\left[x, y\right]", "below")]),
        ("neg-subscripts", [d(r"\left(x_1, x_2, x_3\right)", "below")]),
        ("neg-letters-nocomma", [d(r"\left(a b c\right)", "below")]),
        ("neg-set-numbers", [d(r"\{1, 2, 3\}", "below")]),
        ("neg-set-letters", [d(r"\{a, b\}", "below")]),
        ("neg-abs", [d(r"\left|x\right|", "below")]),
        ("neg-expression-paren", [d(r"\left(a+b\right)^2", "below")]),
        ("neg-text-only", []),
        ("neg-mixed", [d(r"\left(a, b\right)", "above"), d(r"\left|A\right|", "right")]),
    )
    scenes += [scene(name, "negatives", next(fonts), distractors=items, fill=0.5)
               for name, items in negatives]

    # 7. Misaligned: too far, too crooked, or cut off by the frame.
    misaligned = (
        ("mis-far-045", dict(fill=0.45)),
        ("mis-far-030", dict(fill=0.30)),
        ("mis-far-018", dict(fill=0.18)),
        ("mis-rot-06", dict(rotation=MISALIGNED_ROTATION_DEG[0])),
        ("mis-rot-20", dict(rotation=-20.0)),
        ("mis-rot-40", dict(rotation=MISALIGNED_ROTATION_DEG[1])),
        ("mis-persp-08", dict(perspective=MISALIGNED_PERSPECTIVE[0])),
        ("mis-persp-18", dict(perspective=MISALIGNED_PERSPECTIVE[1])),
        ("mis-cutoff-right", dict(cut_off=True, offset=(0.34, 0.0))),
        ("mis-cutoff-corner", dict(cut_off=True, offset=(0.30, 0.28), rotation=12.0)),
        ("mis-far-rotated", dict(fill=0.32, rotation=-20.0)),
    )
    for index, (name, overrides) in enumerate(misaligned):
        bracket = BRACKETS[index % len(BRACKETS)]
        cells = (ints, fractions, mixed)[index % 3](3, 3, 200 + index)
        scenes.append(scene(name, "misaligned", next(fonts), grid(bracket, cells), misaligned=True, **overrides))

    # 8. The camera and the paper, each taken to an extreme of the normal range.
    extreme = (
        ("cam-defocus", dict(blur=3.0)),
        ("cam-low-light", dict(brightness=0.55, contrast=0.9, noise=14, gamma=1.25)),
        ("cam-glare", dict(glare=0.3)),
        ("cam-noise", dict(noise=25)),
        ("cam-shadow", dict(shadow=0.55)),
        ("cam-ruled", dict(ruling="ruled", paper="white")),
        ("cam-grid", dict(ruling="grid", paper="cream")),
        ("cam-cast", dict(cast=(1.08, 1.0, 0.9))),
        ("cam-motion", dict(motion=15)),
        ("cam-tilt-limit", dict(rotation=NORMAL_ROTATION_DEG, perspective=NORMAL_PERSPECTIVE, fill=0.6)),
    )
    for index, (name, overrides) in enumerate(extreme):
        scenes.append(scene(name, "camera", next(fonts), grid(Bracket.PAREN, mixed(3, 3, 300 + index)), **overrides))

    # 9. The same matrix in every font that works here, with one of every kind
    #    of number, so that each font shows its point and its comma.
    same = [[int_cell(1), frac_cell(2, 3), float_cell(-12, "5")],
            [o("x_1"), float_cell(1, "25", comma=True), frac_cell(7, 8)]]
    scenes += [scene(f"font-{font}", "fonts", font, grid(Bracket.PAREN, same)) for font in available_fonts]

    # 10. `float_member`: decimal numbers with a dot and with a comma, from one
    #     digit after the point to the limit of three, and beside integers and
    #     fractions in rows that touch. This group comes last, so that the scenes
    #     above it keep the font they were given.
    figures = (
        ((5, "5"), (123, "4"), (12, "34"), (0, "75")),
        ((9, "125"), (48, "2"), (-3, "6"), (100, "05")),
        ((123, "45"), (12, "345"), (1, "234"), (-99, "999")),
    )
    for label, comma in (("dot", False), ("comma", True)):
        cells = [[float_cell(whole, digits, comma) for whole, digits in row] for row in figures]
        scenes.append(scene(f"float-{label}", "floats", next(fonts), grid(Bracket.PAREN, cells, vseps=(1,))))
    scenes.append(scene("float-mixed", "floats", next(fonts), grid(Bracket.BRACKET, [
        [float_cell(12, "5", True), int_cell(3), frac_cell(1, 2)],
        [int_cell(-40), float_cell(-3, "75", True), int_cell(7)],
        [frac_cell(2, 3), int_cell(15), float_cell(0, "125", True)],
    ], row_gap=0.0)))

    names = [item.name for item in scenes]
    if len(set(names)) != len(names):
        raise AssertionError("two scenes share a name")
    return scenes
