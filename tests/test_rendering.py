"""Tests that typeset. They are skipped when LaTeX is not installed."""
import itertools
import random
import tempfile
from pathlib import Path

import numpy as np
import pytest

from tools.check_tex import working_fonts
from tools.corpus import corpus
from tools.make_dataset import build_scene, scene_seed, yolo_lines
from tools.matrix_spec import IMAGE_SIZE, Bracket, Matrix, float_cell, frac_cell, int_cell, random_scene
from tools.other_content import other
from tools.render_tex import TRACE_EM, clear_of_neighbours, measure_matrix, render_matrix
from tools.tex_fonts import FONTS, get_font

# One scene from each group, and the ones most likely to go wrong.
TRICKY = (
    "paren-ints", "bracket-vsep-fracs", "plain-hsep-gapped", "row-1x6-paren-fracs", "dense-6x6-paren",
    "col-6x1-paren", "float-dot", "float-comma", "float-mixed", "other-styles", "other-number-form",
    "unclear-stacked", "unclear-blur",
    "neg-comma-numbers-paren", "neg-text-only", "mis-cutoff-corner", "mis-rot-40", "cam-motion", "cam-ruled",
)


@pytest.fixture(scope="session")
def fonts(tex_bin):
    fonts = working_fonts(tex_bin, report=lambda line: None)
    assert fonts, "no font can be typeset here"
    return fonts


def test_every_font_is_a_different_typesetting():
    assert len({font.name for font in FONTS}) == len(FONTS)
    assert len({(font.setup, font.preamble, font.engine) for font in FONTS}) == len(FONTS)


def test_member_boxes_are_tight_around_their_ink(tex_bin, fonts):
    matrix = Matrix(Bracket.PAREN, [[int_cell(12), other("a")], [frac_cell(1, 2), int_cell(0)]], vseps=[0])
    with tempfile.TemporaryDirectory() as tmp:
        plate = render_matrix(matrix, get_font(fonts[0]), tex_bin, Path(tmp), 700.0, random.Random(0))
    ink = plate.ink
    assert plate.em_px > 20
    x0, y0, x1, y1 = plate.box
    outside = np.ones(ink.shape, bool)
    outside[y0:y1, x0:x1] = False
    assert not outside.any() or ink[outside].max() == 0, "the plate's box must hold all the ink"
    for (r, c), (x0, y0, x1, y1) in plate.members.items():
        # The box touches ink as dark as ink_bbox accepts, and holds nothing fainter on its edge.
        assert ink[y0, x0:x1].max() > 0.1 and ink[y1 - 1, x0:x1].max() > 0.1, f"member {r, c} does not touch its box"
        assert ink[y0:y1, x0].max() > 0.1 and ink[y0:y1, x1 - 1].max() > 0.1, f"member {r, c} does not touch its box"
    for (a, box_a), (b, box_b) in itertools.combinations(plate.members.items(), 2):
        apart = (box_a[2] <= box_b[0] or box_b[2] <= box_a[0] or box_a[3] <= box_b[1] or box_b[3] <= box_a[1])
        assert apart, f"the boxes of {a} and {b} overlap, so one of them holds its neighbour's ink"
    (x0, y0, x1, y1) = plate.vrules[0]
    # A rule is 0.4 pt thick: thinner than a twentieth of the font size, even with its faint edge.
    assert x1 - x0 <= 0.06 * plate.em_px and y1 - y0 >= 0.8 * ink.shape[0], "the rule is a long thin run"
    for (mx0, my0, mx1, my1) in plate.members.values():
        assert mx1 <= x0 or mx0 >= x1, "a member box covers the rule"


@pytest.mark.parametrize("whole, digits, comma", [(123, "45", False), (12, "345", True), (-3, "7", True), (0, "05", False)])
def test_a_decimal_number_gets_one_tight_box_in_every_font(tex_bin, fonts, whole, digits, comma):
    """The point or the comma and a leading minus belong to the number, and its box
    reaches neither the integer beside it nor the row under it."""
    number = float_cell(whole, digits, comma)
    matrix = Matrix(Bracket.PAREN, [[number, int_cell(7), frac_cell(1, 2)], [int_cell(8), frac_cell(3, 4), number]])
    for font in fonts:
        with tempfile.TemporaryDirectory() as tmp:
            plate = render_matrix(matrix, get_font(font), tex_bin, Path(tmp), 700.0, random.Random(0))
        ink = plate.ink
        for (r, c), (x0, y0, x1, y1) in plate.members.items():
            assert ink[y0, x0:x1].max() > 0.1 and ink[y1 - 1, x0:x1].max() > 0.1, f"{font}: member {r, c} does not touch its box"
            assert ink[y0:y1, x0].max() > 0.1 and ink[y0:y1, x1 - 1].max() > 0.1, f"{font}: member {r, c} does not touch its box"
        for (a, box_a), (b, box_b) in itertools.combinations(plate.members.items(), 2):
            apart = (box_a[2] <= box_b[0] or box_b[2] <= box_a[0] or box_a[3] <= box_b[1] or box_b[3] <= box_a[1])
            assert apart, f"{font}: the boxes of {a} and {b} overlap, so one of them holds its neighbour's ink"
        if len(digits) >= 2:
            wide, narrow = plate.members[(0, 0)], plate.members[(1, 0)]
            assert wide[2] - wide[0] > 2.5 * (narrow[2] - narrow[0]), f"{font}: the box leaves out part of {number.text}"


def test_a_rule_is_never_part_of_a_member_box(tex_bin, fonts):
    for gap in (0.0, 0.3):
        matrix = Matrix(Bracket.BRACKET, [[int_cell(12), frac_cell(1, 2)], [int_cell(-7), int_cell(0)],
                                          [frac_cell(3, 4), int_cell(5)]], vseps=[0], hseps=[1], hsep_gap=gap)
        with tempfile.TemporaryDirectory() as tmp:
            plate = render_matrix(matrix, get_font(fonts[0]), tex_bin, Path(tmp), 700.0, random.Random(0))
        assert len(plate.hrules) == len(plate.vrules) == 1
        rule, vertical = plate.hrules[0], plate.vrules[0]
        for (r, c), (x0, y0, x1, y1) in plate.members.items():
            if r <= 1:
                assert y1 <= rule[1], f"row {r} reaches into the rule (gap {gap})"
            else:
                assert y0 >= rule[3], f"row {r} reaches into the rule (gap {gap})"
            assert x1 <= vertical[0] or x0 >= vertical[2], f"member {r, c} covers the vertical rule"
        if gap == 0.3:
            # The extra space was asked for on both sides of the rule.
            above = max(plate.members[(1, c)][3] for c in range(2))
            below = min(plate.members[(2, c)][1] for c in range(2))
            assert rule[1] - above > 0.2 * plate.em_px, "no room above the rule"
            assert below - rule[3] > 0.2 * plate.em_px, "no room below the rule"


@pytest.mark.parametrize("name", TRICKY)
def test_a_scene_comes_out_as_defined(tex_bin, fonts, name):
    scene = next(item for item in corpus(fonts) if item.name == name)
    example = build_scene(scene, tex_bin, scene_seed(name))  # raises when a box is wrong
    assert example.image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    labels = yolo_lines(example)
    assert len(labels) == len(example.instances)
    assert all(0 <= float(value) <= 1 for line in labels for value in line.split()[1:])


def _plate(cells, mark):
    """Ink and position marks for a 2x2 matrix, drawn as blocks.

    `cells` maps a cell to its blocks of solid ink, each a pair of half-open
    ranges (rows, columns). `mark` is the y of the mark under the first row.
    Rows grow downwards.
    """
    ink = np.zeros((200, 200), np.float32)
    for blocks in cells.values():
        for rows, columns in blocks:
            ink[rows, columns] = 1.0
    marks = {}
    for r in range(2):
        for c in range(2):
            marks[f"r{r}c{c}:L"] = (18.0 if c == 0 else 118.0, 60.0 + 90.0 * r)
            marks[f"r{r}c{c}:R"] = (82.0 if c == 0 else 182.0, 60.0 + 90.0 * r)
    marks["b0"] = (0.0, mark)
    return ink, marks


def _fraction(numerator, bar, denominator, column=0):
    """The three blocks of a fraction, from half-open row ranges; it is 48 columns wide."""
    shift = 100 * column
    return [(numerator, slice(30 + shift, 70 + shift)), (bar, slice(22 + shift, 78 + shift)),
            (denominator, slice(30 + shift, 70 + shift))]


FRACTION_OVER_INTEGER = Matrix(Bracket.PAREN, [[frac_cell(5, 4), int_cell(260)], [int_cell(372), int_cell(133)]])
EM = 50.0  # the font size of the drawn plates, in pixels


def test_a_trace_of_the_row_above_does_not_pad_the_box_under_it():
    """The round bottom of a denominator reaches the mark under its row, and the
    mark is rounded to a whole pixel row. So the first row of the band below can
    hold ink of the row above, and a box that reaches up to it is too tall."""
    ink, marks = _plate({
        (0, 0): _fraction(slice(10, 30), slice(38, 41), slice(50, 71)),
        (0, 1): [(slice(52, 70), slice(128, 172))],
        (1, 0): [(slice(95, 115), slice(24, 76))],
        (1, 1): [(slice(95, 115), slice(124, 176))],
    }, mark=71.4)
    ink[71, 34:66] = 0.6  # what the denominator leaves in the row the mark is rounded to
    members = measure_matrix(ink, marks, FRACTION_OVER_INTEGER, EM)["members"]
    assert members[(1, 0)] == (24, 95, 76, 115), "the entry under the fraction starts where its own ink does"
    assert members[(1, 1)] == (124, 95, 176, 115)
    assert members[(0, 0)] == (22, 10, 78, 71), "the fraction keeps its whole box"
    assert members[(0, 1)] == (128, 52, 172, 70)


def test_a_trace_of_the_row_below_does_not_pad_the_box_above_it():
    """Rows that touch: the top of a fraction in the lower row can show in the
    last row of the band of the row above."""
    ink, marks = _plate({
        (0, 0): _fraction(slice(10, 30), slice(38, 41), slice(50, 110)),
        (0, 1): [(slice(52, 70), slice(128, 172))],
        (1, 0): [(slice(130, 150), slice(24, 76))],
        (1, 1): _fraction(slice(111, 135), slice(143, 146), slice(155, 180), column=1),
    }, mark=110.6)
    ink[110, 34:66] = 0.6  # the last row of the denominator above
    ink[110, 134:166] = 0.4  # the first row of the numerator underneath
    members = measure_matrix(ink, marks, FRACTION_OVER_INTEGER, EM)["members"]
    assert members[(0, 1)] == (128, 52, 172, 70), "the entry over the fraction ends where its own ink does"
    assert members[(0, 0)] == (22, 10, 78, 111), "the fraction keeps its whole box"
    assert members[(1, 0)] == (24, 130, 76, 150)
    # The row the boundary falls in belongs to the band above, so the fraction
    # underneath starts one row lower, as it did before.
    assert members[(1, 1)] == (122, 111, 178, 180)


def _profile(*runs: tuple[int, int], length: int = 80) -> np.ndarray:
    """Ink along rows: 1 inside each half-open interval, 0 elsewhere."""
    profile = np.zeros(length, np.float32)
    for start, end in runs:
        profile[start:end] = 1.0
    return profile


def test_only_a_trace_of_a_neighbour_is_left_out():
    """`clear_of_neighbours` gets the ink of one cell's columns and the band it may
    use, and hands back the band without the traces. A box is then tightened to
    the ink inside it.

    The band is rows 20 to 60. The row above reaches down to it, the row below
    starts right at its end, and the cell's own ink is rows 40 to 55.
    """
    em = 40.0
    trace = int(1 + TRACE_EM * em)  # rows a trace may have at this font size
    top, bottom = 20, 60
    # A trace of the row above: joined on to its ink, cut off from the cell's own.
    assert clear_of_neighbours(_profile((0, top), (top, top + trace), (40, 55)), top, bottom, em) == (top + trace, bottom)
    # The cell's own ink starts right at the top of its band, as touching rows do.
    assert clear_of_neighbours(_profile((0, top), (top, 55)), top, bottom, em) == (top, bottom)
    # Thin, but the row above does not reach it: the cell's own.
    assert clear_of_neighbours(_profile((0, 14), (top, top + 2), (40, 55)), top, bottom, em) == (top, bottom)
    # Joined on to the row above, but thicker than a trace can be: left alone.
    assert clear_of_neighbours(_profile((0, top), (top, top + trace + 1), (40, 55)), top, bottom, em) == (top, bottom)
    # The same at the bottom edge, with the row underneath.
    assert clear_of_neighbours(_profile((25, 40), (bottom - trace, bottom), (bottom, 80)), top, bottom, em) == (top, bottom - trace)
    assert clear_of_neighbours(_profile((25, bottom), (bottom, 80)), top, bottom, em) == (top, bottom)
    assert clear_of_neighbours(_profile((25, 40), (bottom - 2, bottom), (66, 80)), top, bottom, em) == (top, bottom)
    assert clear_of_neighbours(_profile((25, 40), (bottom - trace - 1, bottom), (bottom, 80)), top, bottom, em) == (top, bottom)
    # Traces at both ends.
    assert clear_of_neighbours(_profile((0, top), (top, top + trace), (38, 50), (bottom - trace, bottom), (bottom, 80)),
                               top, bottom, em) == (top + trace, bottom - trace)
    # The top and the bottom of the plate have no neighbour.
    assert clear_of_neighbours(_profile((0, 4), (8, 12)), 0, 12, em) == (0, 12)
    # Nothing to trim.
    assert clear_of_neighbours(_profile((0, top), (top, 40)), top, 40, em) == (top, 40)
    # The larger the font, the thicker a trace can be.
    thick = int(1 + TRACE_EM * 100.0)
    assert clear_of_neighbours(_profile((0, top), (top, top + thick), (40, 55)), top, bottom, 100.0) == (top + thick, bottom)


def _spread(members, row, edge):
    """How far apart the tops (or the bottoms) of the three integers of a row lie."""
    values = [members[(row, c)][edge] for c in range(3)]
    return max(values) - min(values)


# A row of three equal integers, with a fraction beside it in the row under
# ("under") or in the row over ("over"). The font and the size are ones where
# the mark under a row falls so that its rounding takes in the row's last ink.
UNEQUAL_NEIGHBOURS = (
    ("computer_modern", 460.0, "under"), ("palatino", 300.0, "under"), ("times", 540.0, "under"),
    ("computer_modern", 300.0, "over"), ("libertine", 460.0, "over"), ("stix_two", 460.0, "over"),
)


@pytest.mark.parametrize("font, target, beside", UNEQUAL_NEIGHBOURS)
def test_equal_entries_of_one_row_get_equal_boxes(tex_bin, fonts, font, target, beside):
    """Three integers of one row must get boxes with the same top and the same
    bottom. The one beside the fraction used to be stretched towards it, by up
    to 88 pixels under a fraction and 38 over one."""
    if font not in fonts:
        pytest.skip(f"{font} cannot be typeset here")
    integers = [int_cell(value) for value in (372, 133, 88)]
    if beside == "under":
        matrix = Matrix(Bracket.BRACKET, [[frac_cell(5, 4), *integers[1:]], integers], row_gap=0.5)
    else:
        matrix = Matrix(Bracket.BRACKET, [integers, [frac_cell(5, 4), *integers[1:]]])
    with tempfile.TemporaryDirectory() as tmp:
        plate = render_matrix(matrix, get_font(font), tex_bin, Path(tmp), target, random.Random(0))
    row, edge = (1, 1) if beside == "under" else (0, 3)
    assert _spread(plate.members, row, edge) <= 1, f"{font}, {target} px: the box of an integer reaches towards the fraction"


def test_random_scenes_build_cleanly(tex_bin, fonts):
    for seed in range(12):
        build_scene(random_scene(random.Random(seed), fonts), tex_bin, seed)
