"""Tests of writing by hand: digits, marks, numbers and whole matrices.

They are skipped when MNIST is not downloaded.
"""
import numpy as np
import pytest

from tools import handwriting
from tools.handwriting import (
    NIB_RANGE, SMALL_FRACTION, Pen, bracket, comma, digit, dot, fraction, listed, number, outlined, stacked, typeset,
)
from tools.matrix_spec import Bracket, Matrix, float_cell, frac_cell, int_cell

EM = 40.0  # the height of a digit, in pixels


def pen(nib=0.09):
    """A steady hand with a pen `nib` em thick."""
    return Pen(nib=nib, gap=0.08, wobble=0.012, lean=3.0)


def ink(alpha):
    """How much is written: the pixels more than half full."""
    return float((alpha > 0.5).sum())


def height_of(alpha):
    """From the topmost row with ink to the lowest."""
    rows = np.flatnonzero((alpha > 0.5).any(axis=1))
    return int(rows.max() - rows.min() + 1)


def test_a_digit_is_taken_from_the_asked_part_of_mnist_and_has_the_asked_label(marks):
    rng = np.random.default_rng(0)
    for part in ("train", "test"):
        for value in range(10):
            index = marks.digits.pick(value, rng, part)
            assert marks.digits.labels[index] == value
            assert (index < marks.digits.train_count) == (part == "train")


def test_pens_are_mostly_fine_and_never_outside_their_range(marks):
    rng = np.random.default_rng(0)
    nibs = [marks.digits.nib(rng) for _ in range(2000)]
    assert NIB_RANGE[0] <= min(nibs) and max(nibs) <= NIB_RANGE[1]
    # Drawn by a square law, so most of them are in the finer half of the range.
    assert sum(nib < sum(NIB_RANGE) / 2 for nib in nibs) / len(nibs) > 0.6


def test_thickening_and_thinning_move_the_edge_of_a_digit_and_never_rub_it_out(marks):
    rng = np.random.default_rng(1)
    for nib in (*NIB_RANGE, 0.09):
        for value in range(10):
            image = marks.digits.images[marks.digits.pick(value, rng)]
            plain, broader, finer = outlined(image, EM), outlined(image, EM, nib=1.5), outlined(image, EM, nib=-1.5)
            assert plain.shape == broader.shape == finer.shape, "the edge moves, the digit does not"
            assert 0.9 * EM < height_of(plain) < 1.1 * EM, "a digit is as tall as asked"
            assert ink(finer) < ink(plain) < ink(broader)
            # What the pen leaves is the digit, thinned or thickened, and never a few specks of it.
            assert ink(digit(marks, value, EM, pen(nib), rng)) > 0.5 * ink(plain)


def test_a_minus_sign_is_a_short_line_at_the_axis_to_the_left_of_a_number(marks):
    written = number(marks, "-7", EM, pen(), np.random.default_rng(3))
    rows = np.flatnonzero((written.alpha[:, :int(0.2 * EM)] > 0.5).any(axis=1))
    assert len(rows) > 0 and np.all(np.abs(rows - written.axis) < 0.15 * EM)
    assert written.width > 0.5 * EM and 0 < written.axis < written.height


def test_a_fraction_has_its_bar_at_the_axis_and_a_number_on_each_side(marks):
    rng = np.random.default_rng(4)
    for scale in (1.0, SMALL_FRACTION):
        written = fraction(marks, "12", "7", EM, pen(), rng, scale)
        full = written.alpha > 0.5
        assert written.axis > 0.7 * EM * scale and written.height - written.axis > 0.7 * EM * scale
        at_axis = full[int(written.axis - 0.12 * EM):int(written.axis + 0.12 * EM) + 1]
        assert max(row.sum() for row in at_axis) > 0.8 * written.width, "the bar is the widest thing in a fraction"


def test_a_point_and_a_comma_are_smaller_than_a_digit(marks):
    rng = np.random.default_rng(5)
    point, mark = dot(EM, pen(), rng), comma(EM, pen(), rng)
    assert 0 < point.shape[1] < 0.3 * EM and 0 < point.shape[0] < 0.3 * EM
    assert mark.shape[1] < 0.3 * EM and mark.shape[0] > 0.2 * EM, "a comma has a tail below the line"


def test_numbers_go_in_a_row_and_in_a_column(marks):
    texts = ["12", "-4", "305"]
    row = listed(marks, texts, EM, pen(), np.random.default_rng(6), commas=False)
    with_commas = listed(marks, texts, EM, pen(), np.random.default_rng(6), commas=True)
    column = stacked(marks, texts, EM, pen(), np.random.default_rng(6))
    assert row.width > 2.5 * row.height and with_commas.width > 2.5 * with_commas.height
    assert column.height > column.width and column.height > 2.5 * EM and column.height > row.height
    assert row.axis > 0 and row.height - row.axis > 0 and column.axis > 0


def test_a_number_must_hold_what_is_written_by_hand(marks):
    with pytest.raises(ValueError, match="not written by hand"):
        number(marks, "x2", EM, pen(), np.random.default_rng(0))


def test_a_matrix_is_written_with_a_box_for_every_cell_and_its_rules(marks):
    matrix = Matrix(Bracket.PAREN, [[int_cell(12), frac_cell(1, 2), float_cell(3, "5")],
                                    [int_cell(-4), frac_cell(1, 3, False), float_cell(2, "75", True)]], vseps=[1], hseps=[0])
    hand = typeset(matrix, marks, EM, pen(), np.random.default_rng(7))
    assert set(hand.members) == {(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)}
    assert len(hand.vrules) == 1 and len(hand.hrules) == 1
    assert hand.em_px == EM
    width, height = hand.size
    for box in [*hand.members.values(), *hand.vrules, *hand.hrules]:
        assert 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
    assert hand.vrules[0][3] - hand.vrules[0][1] > 2 * EM, "a vertical rule runs down the cells"
    assert hand.hrules[0][2] - hand.hrules[0][0] > 3 * EM, "a horizontal rule runs across them"
    # Every cell lies between the edges of its column and of its row.
    assert hand.columns == sorted(hand.columns) and hand.rows == sorted(hand.rows)
    assert 0 < hand.columns[0] and hand.columns[-1] < width and 0 < hand.rows[0] and hand.rows[-1] < height
    for (r, c), (x0, y0, x1, y1) in hand.members.items():
        assert hand.columns[c] <= x0 and x1 <= hand.columns[c + 1], (r, c)
        assert hand.rows[r] <= y0 and y1 <= hand.rows[r + 1], (r, c)


def test_on_squared_paper_every_column_and_row_takes_whole_half_squares(marks):
    matrix = Matrix(Bracket.BRACKET, [[int_cell(1), int_cell(-128), frac_cell(15, 7)],
                                      [int_cell(2), int_cell(3), frac_cell(1, 2, False)]], vseps=[1])
    square = 1.5 * EM
    seated = typeset(matrix, marks, EM, pen(), np.random.default_rng(8), square=square)
    lengths = [seated.columns[c + 1] - seated.columns[c] for c in range(3)] + [seated.rows[r + 1] - seated.rows[r] for r in range(2)]
    for length in lengths:
        assert abs(length / (square / 2) - round(length / (square / 2))) < 1e-6, length
    free = typeset(matrix, marks, EM, pen(), np.random.default_rng(8))
    assert any(abs(length / (square / 2) - round(length / (square / 2))) > 0.01
               for length in (free.columns[c + 1] - free.columns[c] for c in range(3)))


def test_delimiters_come_in_mirrored_pairs_tall_enough_for_the_cells(marks):
    rng = np.random.default_rng(9)
    widths = {"bars": [], "double": []}
    for _ in range(6):
        for kind in ("paren", "bracket", "bars", "double"):
            for closing in (False, True):
                alpha, beside, cells_top = bracket(kind, 300.0, pen(), rng, EM, closing=closing)
                assert alpha.shape[0] - cells_top >= 300, "the cells fit between the tips"
                assert 0 <= cells_top <= 0.5 * EM + 2, "the ink does not pass the cells by more than it should"
                assert 0 <= beside <= alpha.shape[1]
                if kind in widths:
                    widths[kind].append(alpha.shape[1])
    assert sum(widths["double"]) > 1.5 * sum(widths["bars"]), "two bars are wider than one"


def test_mnist_is_fetched_only_into_an_empty_folder(tmp_path):
    (tmp_path / "note.txt").write_text("something", encoding="utf-8")
    with pytest.raises(RuntimeError, match="not empty"):
        handwriting.fetch_mnist(tmp_path)
    assert handwriting.main(["fetch", "--mnist", str(tmp_path)]) == 1
