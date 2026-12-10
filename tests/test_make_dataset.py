import numpy as np
import pytest

from tools import compose
from tools.compose import Example, Instance
from tools.corpus import corpus
from tools.make_dataset import CLASS_COLOURS, class_key, contact_sheet, overlay, verify_example, yolo_lines
from tools.matrix_spec import (
    CLASSES, CLASS_ID, MISALIGNED_ROTATION_DEG, NORMAL_PERSPECTIVE, NORMAL_ROTATION_DEG, Bracket, Camera, Matrix,
    Scene, frac_cell, int_cell,
)


def image():
    return np.zeros((832, 832, 3), np.uint8)


def scene(matrix=None, misaligned=False, **camera):
    return Scene("test", "test", "computer_modern", Camera(**camera), matrix, [], misaligned)


def well_built():
    """A scene and the instances a correct build of it would produce."""
    matrix = Matrix(Bracket.PAREN, [[int_cell(1), frac_cell(1, 2)], [int_cell(-3), int_cell(4)]],
                    vseps=[0], hseps=[0])
    instances = [
        Instance(CLASS_ID["matrix_paren"], (100, 100, 700, 500)),
        Instance(CLASS_ID["int_member"], (120, 120, 300, 230), (0, 0)),
        Instance(CLASS_ID["frac_member"], (420, 110, 600, 240), (0, 1)),
        Instance(CLASS_ID["int_member"], (120, 300, 300, 410), (1, 0)),
        Instance(CLASS_ID["int_member"], (420, 300, 600, 410), (1, 1)),
        Instance(CLASS_ID["vsep"], (384, 100, 416, 500)),
        Instance(CLASS_ID["hsep"], (100, 254, 700, 286)),
    ]
    return scene(matrix), Example(image(), instances)


def test_yolo_lines_give_the_class_then_the_box_relative_to_the_image():
    example = Example(image(), [Instance(3, (100, 200, 300, 700)), Instance(9, (10, 20, 30, 60))])
    assert yolo_lines(example, size=1000) == [
        "3 0.200000 0.450000 0.200000 0.500000",
        "9 0.020000 0.040000 0.020000 0.040000",
    ]


def test_a_well_built_scene_passes():
    assert verify_example(*well_built()) == []


def test_a_scene_without_a_matrix_must_not_be_labelled():
    assert verify_example(scene(), Example(image())) == []
    assert verify_example(scene(), Example(image(), [Instance(0, (1, 1, 5, 5))]))


def test_a_misaligned_scene_is_labelled_as_a_whole_and_nothing_more():
    misaligned = scene(Matrix(Bracket.PAREN, [[int_cell(1)]] * 2), misaligned=True, rotation=20)
    whole = [Instance(CLASS_ID["misaligned_matrix"], (100, 100, 700, 700))]
    assert verify_example(misaligned, Example(image(), whole)) == []
    assert verify_example(misaligned, Example(image(), whole[:0]))
    with_member = whole + [Instance(CLASS_ID["int_member"], (200, 200, 300, 300), (0, 0))]
    assert verify_example(misaligned, Example(image(), with_member))


def damage(member_index, **changes):
    def apply(instances):
        instances[member_index].__dict__.update(changes)
    return apply


@pytest.mark.parametrize("spoil, message", [
    (lambda instances: instances.pop(1), "do not match the cells"),
    (lambda instances: instances.pop(0), "one matrix box"),
    (damage(1, class_id=CLASS_ID["frac_member"]), "not int_member"),
    (damage(1, box=(90, 120, 300, 230)), "outside the matrix box"),
    (damage(2, box=(250, 110, 600, 240)), "overlap"),
    (damage(3, box=(10, 900, 30, 950)), "not inside the image"),
    (lambda instances: instances.pop(), "hsep boxes"),
    (damage(5, box=(380, 100, 390, 500)), "long, padded line"),
])
def test_a_damaged_scene_is_reported(spoil, message):
    scene_, example = well_built()
    spoil(example.instances)
    assert message in "; ".join(verify_example(scene_, example))


def test_the_corpus_covers_every_class():
    scenes = corpus(["font_a", "font_b", "font_c"])
    assert 50 <= len(scenes) <= 100
    classes = set()
    for item in scenes:
        if item.matrix is None:
            continue
        if item.misaligned:
            classes.add("misaligned_matrix")
            continue
        classes.add(item.matrix.class_name)
        classes.update(cell.class_name for _, _, cell in item.matrix.cells())
        classes.update(("vsep",) * bool(item.matrix.vseps))
        classes.update(("hsep",) * bool(item.matrix.hseps))
    assert classes == set(CLASSES)


def test_the_corpus_shows_the_agreed_variations():
    scenes = corpus(["font_a", "font_b", "font_c"])
    assert sum(item.group == "fonts" for item in scenes) == 3, "one scene per font"
    assert any(item.matrix is None for item in scenes), "scenes that must stay unlabelled"
    assert all(item.font in ("font_a", "font_b", "font_c") for item in scenes)
    normal = [item.camera for item in scenes if item.matrix is not None and not item.misaligned]
    assert all(abs(camera.rotation) <= NORMAL_ROTATION_DEG for camera in normal)
    assert any(abs(camera.rotation) == NORMAL_ROTATION_DEG for camera in normal), "tilted to the normal limit"
    assert any(camera.perspective >= NORMAL_PERSPECTIVE for camera in normal), "perspective at the normal limit"
    far = [item.camera.fill for item in scenes if item.name.startswith("mis-far")]
    assert len(far) == 4 and min(far) <= 0.2 and max(far) <= 0.45
    crooked = [abs(item.camera.rotation) for item in scenes if item.name.startswith("mis-rot")]
    assert len(crooked) == 3, "just past the limit, in the middle, and at the far end"
    assert min(crooked) == MISALIGNED_ROTATION_DEG[0] and max(crooked) == MISALIGNED_ROTATION_DEG[1]
    assert any(item.camera.cut_off for item in scenes if item.group == "misaligned")


def _same_box(found, expected, tolerance=1):
    return all(abs(a - b) <= tolerance for a, b in zip(found, expected))


def test_the_camera_sees_the_middle_of_the_sheet():
    size = 832
    world = int(round(size * compose.WORLD_SCALE))
    half = size / 2
    sheet = (half, half, world - half, world - half)
    middle = (world / 2, world / 2, world / 2, world / 2)
    level = compose.homography(world, size, 0.0, 0.0, np.random.default_rng(0))
    assert compose.map_box(level, sheet) == (0, 0, size, size)
    for rotation in (10.0, 40.0, 90.0):
        tilted = compose.homography(world, size, rotation, 0.0, np.random.default_rng(0))
        assert _same_box(compose.map_box(tilted, middle), (half, half, half, half)), rotation
    assert world >= size * (2 ** 0.5), "a square turned by 45 degrees must still cover the photo"


def test_a_zone_too_small_for_a_line_of_text_gets_none():
    zones = compose.text_zones(1331, [(600.0, 300.0, 731.0, 1100.0)])
    assert all(x1 - x0 >= 0.2 * 832 for x0, _, x1, _ in zones)
    assert compose.text_zones(1331, [(0.0, 0.0, 1331.0, 1331.0)]) == []


def test_an_overlay_draws_each_box_in_the_colour_of_its_class():
    box = (100, 100, 700, 500)
    drawing = overlay(Example(image(), [Instance(CLASS_ID["matrix_paren"], box)]))
    assert drawing.shape == image().shape
    x0, y0, x1, y1 = box
    for x, y in ((x0, y0), (x1 - 1, y0), (x0, y1 - 1), (x1 - 1, y1 - 1)):
        assert all(drawing[y, x] == CLASS_COLOURS["matrix_paren"]), (x, y)


def test_every_contact_sheet_ends_with_a_key_to_the_colours():
    sheet = contact_sheet([("one", image())], columns=2, tile=100)
    key = class_key(sheet.shape[1])
    assert key.width == sheet.shape[1]
    assert key.height >= 3 * 28, "eleven classes and the grey boxes, four to a row"
    assert sheet.shape[0] > 100 + key.height, "the grid, then the key"
