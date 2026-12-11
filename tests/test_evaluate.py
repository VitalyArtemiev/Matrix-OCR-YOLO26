import re

from tools.evaluate import (
    CONFS, MAIN_CONF, MISALIGNED, MISALIGNED_ID, NEGATIVE, WELL_FRAMED, Found, Scene, judge, mistake_tables,
)

PLAIN, PAREN, INT = 0, 1, 8


def scene(group, name="matrix_000000"):
    """A scene whose matrix fills the middle of the frame."""
    return Scene(name, group, [Found(PLAIN, 100, 100, 700, 700)], 0.0, 0.7)


def numbers(table, name):
    """The numbers on the row of a table that starts with `name`."""
    row = next(line for line in table.splitlines() if line.strip().startswith(name))
    return [int(value) for value in re.findall(r"\d+", row.split(name)[1])]


def test_a_matrix_that_is_found_right_has_no_mistake():
    found = [Found(PLAIN, 100, 100, 700, 700, 0.9), Found(INT, 110, 110, 190, 190, 0.9)]
    assert not judge(scene(WELL_FRAMED), found, MAIN_CONF).wrong.total()


def test_a_well_framed_matrix_taken_for_misaligned():
    judgement = judge(scene(WELL_FRAMED), [Found(MISALIGNED_ID, 100, 100, 700, 700, 0.9)], MAIN_CONF)
    assert judgement.verdict == MISALIGNED_ID
    assert judgement.wrong["well-framed taken for misaligned"] == 1


def test_a_misaligned_matrix_taken_for_well_framed():
    judgement = judge(scene(MISALIGNED, "misaligned_000000"), [Found(PLAIN, 100, 100, 700, 700, 0.9)], MAIN_CONF)
    assert judgement.wrong["misaligned taken for well-framed"] == 1


def test_a_misaligned_matrix_has_one_box_and_no_other():
    found = [Found(MISALIGNED_ID, 100, 100, 700, 700, 0.9), Found(INT, 110, 110, 190, 190, 0.9)]
    judgement = judge(scene(MISALIGNED, "misaligned_000000"), found, MAIN_CONF)
    assert not judgement.wrong["misaligned taken for well-framed"]
    assert judgement.wrong["member boxes in a misaligned scene"] == 1


def test_nothing_may_be_found_in_a_scene_without_a_matrix():
    judgement = judge(scene(NEGATIVE, "negative_000000"), [Found(PAREN, 10, 10, 30, 30, 0.6)], MAIN_CONF)
    assert judgement.wrong["box in a scene without a matrix"] == 1


def test_a_member_box_outside_its_matrix():
    inside = [Found(PLAIN, 100, 100, 700, 700, 0.9), Found(INT, 110, 110, 190, 190, 0.9)]
    outside = [Found(PLAIN, 100, 100, 700, 700, 0.9), Found(INT, 715, 110, 790, 190, 0.9)]
    assert judge(scene(WELL_FRAMED), inside, MAIN_CONF).wrong["member box outside its matrix"] == 0
    assert judge(scene(WELL_FRAMED), outside, MAIN_CONF).wrong["member box outside its matrix"] == 1


def test_the_wrong_bracket_type_is_a_mistake():
    assert judge(scene(WELL_FRAMED), [Found(PAREN, 100, 100, 700, 700, 0.9)], MAIN_CONF).wrong["wrong bracket type"] == 1


def test_boxes_below_the_confidence_do_not_count():
    found = [Found(MISALIGNED_ID, 100, 100, 700, 700, 0.2)]
    assert judge(scene(WELL_FRAMED), found, MAIN_CONF).verdict is None
    assert judge(scene(WELL_FRAMED), found, CONFS[0]).verdict == MISALIGNED_ID


def test_the_tables_count_only_the_scenes_of_that_kind():
    scenes = [scene(WELL_FRAMED, "matrix_000010"), scene(MISALIGNED, "misaligned_000000"),
              scene(NEGATIVE, "negative_000000")]
    # The well-framed matrix is taken for misaligned; the misaligned one is judged right.
    found = {each.name: [Found(MISALIGNED_ID, 100, 100, 700, 700, 0.9)] for each in scenes}
    judged = {conf: [judge(each, found[each.name], conf) for each in scenes] for conf in CONFS}
    table = "\n".join(mistake_tables(judged))
    assert numbers(table, "well-framed taken for misaligned") == [1, 1, 1, 1]
    assert numbers(table, "misaligned taken for well-framed") == [1, 0, 0, 0]
    assert numbers(table, "well-framed matrix not found") == [1, 0, 0, 0]
