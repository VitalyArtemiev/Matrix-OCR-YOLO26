import random
from collections import Counter

import pytest

from tools.matrix_spec import (
    MISALIGNED_FILL, MISALIGNED_PERSPECTIVE, MISALIGNED_ROTATION_DEG, NORMAL_FILL, NORMAL_PERSPECTIVE,
    NORMAL_ROTATION_DEG, CLASSES, Bracket, Camera, Matrix, float_cell, int_cell, is_misaligned, random_matrix,
    random_scene,
)

MEMBER_CLASSES = {"int_member", "frac_member", "float_member", "other_member"}


def grid(bracket, rows, cols, **rules):
    return Matrix(bracket, [[int_cell(1) for _ in range(cols)] for _ in range(rows)], **rules)


def test_normal_and_misaligned_ranges_do_not_touch():
    """Nothing is generated just around a threshold, where the two classes look alike."""
    assert MISALIGNED_FILL[1] < NORMAL_FILL[0]
    assert MISALIGNED_ROTATION_DEG[0] > NORMAL_ROTATION_DEG
    assert MISALIGNED_PERSPECTIVE[0] > NORMAL_PERSPECTIVE


@pytest.mark.parametrize("camera, misaligned", [
    (dict(rotation=NORMAL_ROTATION_DEG), False),
    (dict(rotation=-NORMAL_ROTATION_DEG), False),
    (dict(rotation=MISALIGNED_ROTATION_DEG[0]), True),
    (dict(rotation=-MISALIGNED_ROTATION_DEG[0]), True),
    (dict(fill=NORMAL_FILL[0]), False),
    (dict(fill=MISALIGNED_FILL[1]), True),
    (dict(perspective=NORMAL_PERSPECTIVE), False),
    (dict(perspective=MISALIGNED_PERSPECTIVE[0]), True),
    (dict(cut_off=True), True),
])
def test_the_line_between_a_normal_and_a_misaligned_shot(camera, misaligned):
    assert is_misaligned(Camera(**camera)) is misaligned


def test_every_class_has_its_own_id():
    assert len(set(CLASSES)) == len(CLASSES)
    assert CLASSES[:5] == [f"matrix_{bracket.value}" for bracket in Bracket]
    assert CLASSES[8:] == ["int_member", "frac_member", "float_member", "other_member"]


def test_all_rows_must_have_the_same_length():
    with pytest.raises(ValueError, match="same number"):
        Matrix(Bracket.PAREN, [[int_cell(1)], [int_cell(1), int_cell(2)]])


def test_rules_go_between_rows_and_columns():
    grid(Bracket.PAREN, 3, 3, vseps=[0, 1], hseps=[1])
    for rules in ({"vseps": [2]}, {"vseps": [-1]}, {"hseps": [2]}, {"hseps": [-1]}):
        with pytest.raises(ValueError, match="between"):
            grid(Bracket.PAREN, 3, 3, **rules)


def test_a_matrix_without_delimiters_needs_two_rows_and_two_columns():
    grid(Bracket.PAREN, 1, 3)
    grid(Bracket.PAREN, 3, 1)
    with pytest.raises(ValueError, match="without delimiters"):
        grid(Bracket.PLAIN, 1, 3)
    with pytest.raises(ValueError, match="without delimiters"):
        grid(Bracket.PLAIN, 3, 1)


def test_bars_carry_no_vertical_rule():
    grid(Bracket.BARS, 2, 2)
    with pytest.raises(ValueError, match="no vertical rule"):
        grid(Bracket.BARS, 2, 2, vseps=[0])


def test_a_row_or_a_column_alone_needs_delimiters():
    for seed in range(500):
        matrix = random_matrix(random.Random(seed))
        if matrix.bracket is Bracket.PLAIN:
            assert matrix.nrows >= 2 and matrix.ncols >= 2


def test_random_matrices_are_well_formed():
    for seed in range(500):
        matrix = random_matrix(random.Random(seed))
        assert 1 <= matrix.nrows <= 6 and 1 <= matrix.ncols <= 6
        assert matrix.vseps == sorted(matrix.vseps) and len(set(matrix.vseps)) == len(matrix.vseps)
        for _, _, cell in matrix.cells():
            assert cell.class_name in MEMBER_CLASSES
            assert cell.kind in {"int", "frac", "float", "other"}
            assert (cell.kind == "other") == (cell.class_name == "other_member")


def test_every_bracket_type_is_equally_likely():
    counts = Counter(random_matrix(random.Random(seed)).bracket for seed in range(1000))
    assert set(counts) == set(Bracket)
    assert max(counts.values()) < 1.5 * min(counts.values())


def test_about_a_fifth_of_the_matrices_hold_another_kind_of_member():
    with_other = sum(
        any(cell.kind == "other" for _, _, cell in random_matrix(random.Random(seed)).cells())
        for seed in range(1000)
    )
    assert 0.15 * 1000 < with_other < 0.25 * 1000


def test_a_decimal_member_keeps_its_zeros_and_its_point():
    assert float_cell(12, "50").latex == "12.50" and float_cell(12, "50").text == "12.50"
    assert float_cell(-3, "05", comma=True).latex == "-3{,}05"
    assert float_cell(-3, "05", comma=True).text == "-3,05"
    assert float_cell(0, "5").class_name == "float_member"


@pytest.mark.parametrize("whole, decimals", [(1234, "5"), (123, "456"), (12, "3456"), (12, ""), (12, "x5"), (12, "1,5")])
def test_a_decimal_member_stays_inside_the_agreed_limits(whole, decimals):
    """At most three digits before the point and after it, and at most five in all."""
    with pytest.raises(ValueError):
        float_cell(whole, decimals)


def test_random_decimal_members_obey_the_agreed_limits():
    """One to three digits after the point, at most three before it and at most five
    in all; most have one or two after the point; a matrix writes them one way."""
    after_point, points = Counter(), Counter()
    matrices_with_floats = 0
    for seed in range(2000):
        matrix = random_matrix(random.Random(seed))
        notations = set()
        for _, _, cell in matrix.cells():
            if cell.kind != "float":
                continue
            whole, decimals = cell.text.lstrip("-").replace(",", ".").split(".")
            assert whole.isdecimal() and decimals.isdecimal(), cell.text
            assert 1 <= len(whole) <= 3 and 1 <= len(decimals) <= 3, cell.text
            assert len(whole) + len(decimals) <= 5, cell.text
            assert whole == "0" or not whole.startswith("0"), cell.text
            after_point[len(decimals)] += 1
            notation = "," if "," in cell.text else "."
            notations.add(notation)
            points[notation] += 1
        assert len(notations) <= 1, "a document writes its decimal points one way"
        matrices_with_floats += bool(notations)
    assert after_point[1] + after_point[2] > 2.5 * after_point[3], "one or two digits after the point in most"
    assert 0.35 < points[","] / sum(points.values()) < 0.65, "about as many with a comma as with a dot"
    assert 0.12 * 2000 < matrices_with_floats < 0.19 * 2000, "about one matrix in seven holds a decimal number"


def test_normal_scenes_stay_inside_the_normal_range():
    seen = 0
    for seed in range(300):
        scene = random_scene(random.Random(seed), ["computer_modern"])
        assert scene.misaligned == is_misaligned(scene.camera)
        if scene.misaligned or scene.matrix is None:
            continue
        seen += 1
        camera = scene.camera
        assert NORMAL_FILL[0] <= camera.fill <= NORMAL_FILL[1]
        assert abs(camera.rotation) <= NORMAL_ROTATION_DEG
        assert camera.perspective <= NORMAL_PERSPECTIVE
        assert not camera.cut_off
    assert seen > 100


def test_misaligned_scenes_are_clearly_outside():
    seen = 0
    for seed in range(300):
        scene = random_scene(random.Random(seed), ["computer_modern"])
        if not scene.misaligned:
            continue
        seen += 1
        camera = scene.camera
        assert (camera.cut_off or camera.fill <= MISALIGNED_FILL[1] or abs(camera.rotation) >= MISALIGNED_ROTATION_DEG[0]
                or camera.perspective >= MISALIGNED_PERSPECTIVE[0])
        assert scene.matrix is not None
    assert seen > 10


def test_the_tilt_of_misaligned_matrices_piles_up_just_past_the_limit():
    """Drawn evenly over 6 to 40 degrees, hardly any would sit near the line
    between normal and misaligned, which is where the detector has to learn it."""
    low, high = MISALIGNED_ROTATION_DEG
    tilts = []
    for seed in range(6000):
        scene = random_scene(random.Random(seed), ["computer_modern"])
        camera = scene.camera
        if scene.misaligned and not camera.cut_off and camera.fill > MISALIGNED_FILL[1] and camera.perspective < MISALIGNED_PERSPECTIVE[0]:
            tilts.append(abs(camera.rotation))
    assert len(tilts) > 100
    assert all(low <= tilt <= high for tilt in tilts)
    near = sum(tilt < low + 3 for tilt in tilts) / len(tilts)
    assert 0.2 < near < 0.4, "about 30% within 3 degrees of the limit; drawn evenly it would be 9%"


def test_negative_scenes_have_no_matrix():
    for seed in range(300):
        scene = random_scene(random.Random(seed), ["computer_modern"])
        if scene.matrix is None:
            assert not scene.misaligned
            assert scene.distractors, "a negative scene must show something"
