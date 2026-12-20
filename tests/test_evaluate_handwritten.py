import random
import re

import cv2
import numpy as np
import pytest

from tools.evaluate_handwritten import (
    Detector, _groups, _inside, _overlap_ratio, cell_class, cells_by_text, matrices_in, photograph,
)


def test_a_transcription_tells_its_matrices_their_cells_and_their_rules():
    latex = (r"\begin {pmatrix} 1 & 2 \\ 3 & \frac{1}{2} \end{pmatrix}"
             r"+\begin{array}{|c|c|} 1.5 & x \\ \hline -2 & 0 \end{array}")
    first, second = matrices_in(latex)
    assert (first["brackets"], first["rows"], first["cols"]) == ("matrix_paren", 2, 2)
    assert first["texts"] == ["1", "2", "3", r"\frac{1}{2}"]
    assert first["members"] == {"int_member": 3, "frac_member": 1}
    assert (first["vseps"], first["hseps"]) == (0, 0)
    assert (second["brackets"], second["vseps"], second["hseps"]) == ("matrix_bars", 3, 1)
    assert second["members"] == {"float_member": 1, "other_member": 1, "int_member": 2}


def test_the_class_of_a_cell_by_what_it_says():
    assert cell_class(" -12 ") == "int_member"
    assert cell_class("0.75") == "float_member"
    assert cell_class("12{,}345") == "float_member"
    assert cell_class(r"\frac{3}{4}") == "frac_member"
    assert cell_class("1/2") == "other_member"
    assert cell_class("x_1") == "other_member"
    assert cell_class("- 1") == "int_member"  # TeX ignores spaces in mathematics
    assert cell_class("1 / 2") == "other_member"


def test_a_crop_is_photographed_like_a_training_scene():
    canvas = np.full((64, 64, 3), 255, np.uint8)
    cv2.rectangle(canvas, (10, 10), (50, 50), (0, 0, 0), -1)
    first = photograph(canvas, random.Random(1))
    assert first.shape == canvas.shape and first.dtype == np.uint8
    assert first[30, 30].max() < 100  # the ink stays dark
    assert first[2, 2].min() > 60  # the paper stays light
    assert np.array_equal(first, photograph(canvas, random.Random(1)))


def test_the_overlap_of_two_boxes():
    assert _overlap_ratio((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert _overlap_ratio((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert _overlap_ratio((0, 0, 10, 10), (10, 10, 20, 20)) == 0.0


def test_whether_a_box_lies_within_another():
    assert _inside((0, 0, 10, 10), (0, 0, 10, 20))
    assert not _inside((0, 0, 10, 10), (5, 0, 15, 20))
    assert _inside((0, 0, 10, 10), (5, 0, 15, 20), 0.5)


def test_boxes_that_overlap_a_better_one_are_dropped():
    boxes = np.array([[0, 0, 10, 10], [0.5, 0.5, 10.5, 10.5], [20, 20, 30, 30]], dtype=float)
    assert Detector._keep(boxes, np.array([0.9, 0.8, 0.3]), 0.25, 0.7) == [0, 2]
    assert Detector._keep(boxes, np.array([0.9, 0.8, 0.3]), 0.5, 0.7) == [0]
    assert Detector._keep(boxes, np.array([0.9, 0.8, 0.3]), 0.25, 1.0) == [0, 1, 2]


def test_points_are_sorted_into_the_rows_they_belong_to():
    assert _groups([10, 12, 40, 41, 70], 3) == [0, 0, 1, 1, 2]
    assert _groups([10, 70], 3) == [0, 2]
    assert _groups([10, 12], 1) == [0, 0]
    assert _groups([], 3) == []


def test_cells_are_counted_by_what_the_transcription_says():
    results = [{"name": "a", "cells": [
        {"text": "1", "class": "int_member", "found": ["int_member"]},
        {"text": "1", "class": "int_member", "found": ["other_member"]},
        {"text": "x", "class": "other_member", "found": []},
    ]}, {"name": "b", "cells": []}]
    lines = cells_by_text(results)

    def numbers(start):
        row = next(line for line in lines if line.strip().startswith(start)).strip()
        return [int(value) for value in re.findall(r"\d+", row[len(start):])]

    assert numbers("1 ") == [2, 1, 1, 0]
    assert numbers("x ") == [1, 0, 0, 1]
    assert numbers("all cells") == [3, 1, 1, 1]
