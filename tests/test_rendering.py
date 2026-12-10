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
from tools.matrix_spec import IMAGE_SIZE, Bracket, Matrix, frac_cell, int_cell, random_scene
from tools.other_content import other
from tools.render_tex import render_matrix
from tools.tex_fonts import FONTS, get_font

# One scene from each group, and the ones most likely to go wrong.
TRICKY = (
    "paren-ints", "bracket-vsep-fracs", "plain-hsep-gapped", "row-1x6-paren-fracs", "dense-6x6-paren",
    "col-6x1-paren", "other-styles", "other-number-form", "unclear-stacked", "unclear-blur",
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


def test_random_scenes_build_cleanly(tex_bin, fonts):
    for seed in range(12):
        build_scene(random_scene(random.Random(seed), fonts), tex_bin, seed)
