import random
import re

import numpy as np
import pytest

from tools import other_content as oc
from tools.matrix_spec import (
    CAMERA_BLUR_PX, CAMERA_DEFOCUS_PX, int_cell, random_float, random_numeric_cell,
)


def _numeric(rng):
    return random_numeric_cell(rng, 0.4)


def test_every_other_cell_is_labelled_other_member():
    for seed in range(300):
        cell = oc.random_other(random.Random(seed), _numeric)
        assert cell.class_name == "other_member"
        assert cell.kind == "other"
        assert cell.latex and cell.text


def test_unclear_cells_start_from_an_ordinary_entry_and_carry_a_style():
    for seed in range(300):
        rng = random.Random(seed)
        ordinary = int_cell(42)
        cell = oc.random_other(rng, lambda _: ordinary)
        if cell.other is oc.OtherKind.UNCLEAR:
            assert cell.unclear is not None
            assert cell.latex == "42", "the entry is blurred or crossed out, not replaced"
        else:
            assert cell.unclear is None
            assert cell.other in (oc.OtherKind.SYMBOL, oc.OtherKind.EXPRESSION, oc.OtherKind.NUMBER_FORM)


@pytest.mark.parametrize("latex, text", [
    (r"x_1", "x_1"), (r"\sin x", "sin x"), (r"\alpha\beta", "αβ"), (r"1{,}000", "1,000"),
    (r"\mathbb{R}", "R"), (r"\sqrt{2}", "√(2)"), (r"\pm 5", "±5"), (r"e^{t}", "e^t"),
    (r"\frac{a+b}{2}", "a+b/2"), (r"\left|x\right|", "|x|"), (r"\{1, 2\}", "{1, 2}"), (r"1\,000", "1 000"),
])
def test_plain_text_strips_latex(latex, text):
    assert oc.plain(latex) == text


def test_a_cell_only_counts_as_unclear_when_its_blur_far_outdoes_the_camera():
    strongest = max(*CAMERA_BLUR_PX, *CAMERA_DEFOCUS_PX)
    assert not oc.unclear_blur_is_strong_enough(strongest)
    for em_px in (4.0, 12.0, 40.0, 160.0):
        for seed in range(20):
            sigma = oc.unclear_blur_px(em_px, random.Random(seed))
            assert oc.unclear_blur_is_strong_enough(sigma)
            assert sigma >= oc.UNCLEAR_BLUR_FACTOR * strongest


def _plate_with_a_cell():
    ink = np.zeros((100, 100), np.float32)
    ink[28:52, 40:44] = 1.0
    ink[28:52, 48:52] = 1.0
    ink[38:42, 40:52] = 1.0
    return ink


@pytest.mark.parametrize("style", list(oc.UnclearStyle))
def test_an_unclear_effect_stays_inside_its_window(style):
    ink = _plate_with_a_cell()
    before = ink.copy()
    window, cell_box = (20, 20, 80, 80), (40, 28, 52, 52)
    box = oc.apply_unclear(style, ink, window, cell_box, 10.0, random.Random(0))

    outside = np.ones(ink.shape, bool)
    outside[20:80, 20:80] = False
    assert np.array_equal(ink[outside], before[outside])
    assert np.any(ink[20:80, 20:80] != before[20:80, 20:80]), "the effect changed nothing"
    assert window[0] <= box[0] and window[1] <= box[1] and box[2] <= window[2] and box[3] <= window[3]


def test_ink_box_ignores_faint_smudges_and_outside_area():
    ink = np.zeros((50, 50), np.float32)
    ink[10:20, 30:35] = 0.8
    ink[40:45, 5:9] = 0.9
    ink[0:3, 0:3] = 0.05
    assert oc.ink_bbox(ink, (20, 0, 50, 50)) == (30, 10, 35, 20)
    assert oc.ink_bbox(ink, (0, 0, 10, 10)) is None


def test_distractors_are_never_matrices():
    """They are single-row lists, sets, a modulus or an expression, in any position."""
    for seed in range(200):
        item = oc.random_distractor(random.Random(seed))
        assert item.where in ("above", "below", "left", "right")
        assert r"\\" not in item.latex and item.text


def test_the_font_check_asks_for_every_command_the_generator_can_write():
    """A font is trusted once it has typeset the check's matrix. So that matrix
    must use every command the generator can put into a cell. Otherwise a font
    that lacks one of them passes the check and fails later on a scene, as the
    typewriter face of Times did."""
    from tools.check_tex import probe_matrix

    def asked_for(latex):
        return set(re.findall(r"\\[A-Za-z,;]+", latex)) | {sign for sign in "^_./," if sign in latex}

    asked = set()
    for _, _, cell in probe_matrix().cells():
        asked |= asked_for(cell.latex)
    for seed in range(2000):
        cells = [oc.random_other(random.Random(seed), _numeric), random_float(random.Random(seed), comma=bool(seed % 2))]
        for cell in cells:
            missing = asked_for(cell.latex) - asked
            assert not missing, f"'{cell.latex}' uses {sorted(missing)}, which the font check never typesets"


def test_an_other_member_is_never_a_decimal_number():
    """A decimal number is `float_member`. A cell that reads like one could not be
    told from it, so it must not be labelled `other_member`."""
    for seed in range(3000):
        cell = oc.random_other(random.Random(seed), _numeric)
        if cell.unclear is None:  # an unclear cell hides an ordinary entry of any kind
            assert not re.search(r"\d(\.|\{,\})\d", cell.latex), cell.latex
