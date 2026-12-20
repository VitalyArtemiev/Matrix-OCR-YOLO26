import json
import re
from pathlib import Path

import numpy as np
import pytest

from tools import compose
from tools import make_dataset
from tools.compose import Example, Instance
from tools.corpus import corpus
from tools.make_dataset import (
    CLASS_COLOURS, build_random, class_key, contact_sheet, numbered_scene, number_of, overlay, split_of,
    verify_example, yolo_lines,
)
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


def test_a_normal_scene_keeps_every_box_clear_of_the_edge_of_the_image():
    scene_, example = well_built()
    example.instances[1].box = (0, 120, 300, 230)
    assert "int_member box (0, 120, 300, 230) reaches the edge of the image" in "; ".join(verify_example(scene_, example))


def test_a_matrix_meant_to_be_cut_off_must_reach_the_edge_of_the_image():
    misaligned = scene(Matrix(Bracket.PAREN, [[int_cell(1)]] * 2), misaligned=True, cut_off=True)
    inside = Example(image(), [Instance(CLASS_ID["misaligned_matrix"], (100, 100, 700, 700))])
    assert verify_example(misaligned, inside) == ["a matrix meant to be cut off does not reach the edge of the image"]
    cut = Example(image(), [Instance(CLASS_ID["misaligned_matrix"], (500, 100, 832, 700))])
    assert verify_example(misaligned, cut) == []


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


def test_decimal_numbers_are_their_own_class_in_the_corpus():
    """With a dot and with a comma. No `other_member` may read like one, because
    the same pixels cannot carry two classes."""
    points = set()
    for item in corpus(["font_a", "font_b", "font_c"]):
        if item.matrix is None:
            continue
        for _, _, cell in item.matrix.cells():
            if cell.class_name == "float_member":
                points.update(sign for sign in cell.text if sign in ".,")
            elif cell.class_name == "other_member" and cell.unclear is None:
                assert not re.search(r"\d(\.|\{,\})\d", cell.latex), (item.name, cell.latex)
    assert points == {".", ","}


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
    assert key.height >= 4 * 28, "twelve classes and the grey boxes, four to a row"
    assert sheet.shape[0] > 100 + key.height, "the grid, then the key"


def _no_tex(monkeypatch, failing=()):
    """Stand-ins for the part of a build that needs LaTeX. Returns the names of the scenes it built."""
    built = []

    def build_scene(scene, tex_bin, seed):
        built.append(scene.name)
        if scene.name in failing:
            raise RuntimeError("no ink in cell r0c0")
        photo = image()
        photo[100:200, 100:200] = 200
        if scene.misaligned:
            instances = [Instance(CLASS_ID["misaligned_matrix"], (100, 100, 200, 200))]
        else:
            instances = [Instance(CLASS_ID["int_member"], (100, 100, 200, 200), (0, 0))] if scene.matrix else []
        return Example(photo, instances)

    monkeypatch.setattr(make_dataset, "find_tex_bin", lambda: Path("."))
    monkeypatch.setattr(make_dataset, "working_fonts", lambda tex_bin, report: ["font_a", "font_b"])
    monkeypatch.setattr(make_dataset, "build_scene", build_scene)
    return built


def _files(out, folder):
    """Every file under a folder of a dataset, as a path from that folder."""
    return sorted(path.relative_to(out / folder).as_posix() for path in (out / folder).rglob("*") if path.is_file())


def test_scenes_are_named_and_split_by_their_number():
    assert number_of("misaligned_000123") == 123
    assert [split_of(number) for number in (0, 1, 9, 10, 11, 20)] == ["val", "train", "train", "val", "train", "val"]
    assert split_of(10, 0) == "train"


def test_a_random_dataset_is_numbered_from_its_first_scene_and_split_into_parts(tmp_path, monkeypatch):
    _no_tex(monkeypatch)
    out = tmp_path / "train"
    assert build_random(out, count=6, first_seed=10, jobs=2, report=lambda line: None) == []
    kinds = {"random": "matrix", "random_misaligned": "misaligned", "random_negative": "negative"}
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    numbers = [entry["number"] for entry in index]
    assert numbers == list(range(10, 16))
    assert [entry["name"] for entry in index] == [f"{kinds[entry['group']]}_{number:06d}" for number, entry in zip(numbers, index)]
    assert [entry["split"] for entry in index] == ["val", "train", "train", "train", "train", "train"]
    names = [entry["name"] for entry in index]
    places = [entry["split"] for entry in index]
    for folder, ending in (("images", ".jpg"), ("labels", ".txt"), ("overlays", ".jpg")):
        assert _files(out, folder) == sorted(f"{part}/{name}{ending}" for name, part in zip(names, places)), folder
    assert _files(out, "json") == [name + ".json" for name in names]
    # A misaligned matrix is one box; a scene that must stay unlabelled has no label.
    expected = {
        "random": (["int_member"], ["8 0.180288 0.180288 0.120192 0.120192"]),
        "random_misaligned": (["misaligned_matrix"], ["5 0.180288 0.180288 0.120192 0.120192"]),
        "random_negative": ([], []),
    }
    for entry in index:
        assert entry["classes"] == expected[entry["group"]][0]
        labels = (out / "labels" / entry["split"] / f"{entry['name']}.txt").read_text().splitlines()
        assert labels == expected[entry["group"]][1]
        assert (out / entry["file"]).is_file()
    summary = (out / "summary.txt").read_text(encoding="utf-8")
    assert summary.startswith("6 of 6 scenes generated.\nPart train: 5 scenes.\nPart val: 1 scenes.\n")
    assert (out / "classes.txt").read_text(encoding="utf-8").split() == CLASSES
    dataset = (out / "dataset.yaml").read_text(encoding="utf-8")
    assert "train: images/train\nval: images/val\n" in dataset and dataset.index("names:") < dataset.index("0: matrix_plain")
    assert len(list((out / "sheets").iterdir())) == 1, "a small set fits on one sample sheet"


def test_a_set_can_do_without_a_validation_part(tmp_path, monkeypatch):
    _no_tex(monkeypatch)
    out = tmp_path / "train"
    assert build_random(out, count=12, jobs=2, validation_every=0, report=lambda line: None) == []
    names = [numbered_scene(number, ["font_a", "font_b"]).name for number in range(12)]
    assert _files(out, "images") == sorted(f"train/{name}.jpg" for name in names)
    assert not (out / "dataset.yaml").exists()


def test_a_run_that_was_cut_short_is_finished_where_it_stopped(tmp_path, monkeypatch):
    built = _no_tex(monkeypatch)
    out = tmp_path / "train"
    quiet = lambda line: None
    build_random(out, count=3, jobs=1, report=quiet)
    built.clear()
    assert build_random(out, count=5, jobs=1, resume=True, report=quiet) == []
    assert sorted(built) == [numbered_scene(number, ["font_a", "font_b"]).name for number in (3, 4)]
    assert len(_files(out, "images")) == 5
    assert len(json.loads((out / "index.json").read_text(encoding="utf-8"))) == 5, "the index covers the earlier scenes too"
    with pytest.raises(RuntimeError, match="not empty"):
        build_random(out, count=5, jobs=1, report=quiet)


def test_a_scene_that_fails_is_replaced_by_the_next_number(tmp_path, monkeypatch):
    rejected = numbered_scene(1, ["font_a", "font_b"]).name
    built = _no_tex(monkeypatch, failing=(rejected,))
    out = tmp_path / "train"
    assert build_random(out, count=3, jobs=1, report=lambda line: None) == [(rejected, "no ink in cell r0c0")]
    kept = [numbered_scene(number, ["font_a", "font_b"]).name for number in (0, 2, 3)]
    assert sorted(built) == sorted(kept + [rejected])
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in index] == kept, "number 1 is missing and 3 takes its place"
    assert _files(out, "images") == sorted(f"{entry['split']}/{entry['name']}.jpg" for entry in index)
    summary = (out / "summary.txt").read_text(encoding="utf-8")
    assert "3 of 3 scenes generated." in summary
    assert f"Replaced: 1 scenes were not built, and the next number took their place:\n  {rejected}: no ink in cell r0c0" in summary


def test_a_set_that_cannot_be_completed_is_an_error(tmp_path, monkeypatch):
    names = [numbered_scene(number, ["font_a", "font_b"]).name for number in range(7)]
    _no_tex(monkeypatch, failing=names)
    out = tmp_path / "train"
    with pytest.raises(RuntimeError, match="only 0 of 3 scenes"):
        build_random(out, count=3, jobs=1, report=lambda line: None)
    assert _files(out, "images") == []


def test_overlays_can_be_left_out(tmp_path, monkeypatch):
    _no_tex(monkeypatch)
    out = tmp_path / "train"
    build_random(out, count=2, jobs=1, overlays=False, report=lambda line: None)
    assert _files(out, "images") and not _files(out, "overlays") and not _files(out, "sheets")


def test_the_random_command_exit_code_tells_whether_the_set_is_complete(tmp_path, monkeypatch):
    _no_tex(monkeypatch)
    out = tmp_path / "train"
    assert make_dataset.main(["random", "--count", "2", "--out", str(out)]) == 0
    assert make_dataset.main(["random", "--count", "2", "--out", str(out)]) == 1, "the folder is not empty"
    assert make_dataset.main(["random", "--count", "3", "--out", str(out), "--resume"]) == 0
    assert make_dataset.main(["random", "--count", "3", "--out", str(tmp_path / "other"), "--val-every", "-1"]) == 1


def test_the_corpus_command_exit_code_tells_whether_the_folder_was_free(tmp_path, monkeypatch):
    _no_tex(monkeypatch)
    out = tmp_path / "corpus"
    assert make_dataset.main(["corpus", "--out", str(out)]) == 0
    assert make_dataset.main(["corpus", "--out", str(out)]) == 1, "the folder is not empty"


def _no_latex(monkeypatch):
    """Make printed matrices impossible, to show that another source needs no LaTeX."""
    monkeypatch.setattr(make_dataset, "find_tex_bin", lambda: None)


def _written_by_hand():
    """A stand-in for handwriting: pages with a pen for a font, and a build that needs no LaTeX."""
    def page(number: int) -> make_dataset.Scene:
        return make_dataset.Scene(f"page_{number:06d}", "pages", "blue pen",
                                  matrix=Matrix(Bracket.PAREN, [[int_cell(1), int_cell(2)]]))

    def build(scene, seed):
        photo = image()
        photo[100:200, 100:300] = 200
        return Example(photo, [Instance(CLASS_ID["matrix_paren"], (100, 100, 300, 200)),
                               Instance(CLASS_ID["int_member"], (120, 120, 180, 180), (0, 0)),
                               Instance(CLASS_ID["int_member"], (220, 120, 280, 180), (0, 1))])

    return make_dataset.Source(build, page, "Pens: blue."), [page(number) for number in range(3)]


def test_a_source_that_needs_no_latex_builds_both_kinds_of_set(tmp_path, monkeypatch):
    _no_latex(monkeypatch)
    source, pages = _written_by_hand()
    corpus = tmp_path / "corpus"
    report = lambda line: None
    assert make_dataset.build_corpus(corpus, jobs=2, report=report, source=source, scenes=pages) == []
    assert _files(corpus, "images") == sorted(f"page_{number:06d}.jpg" for number in range(3))
    assert "Pens: blue." in (corpus / "summary.txt").read_text(encoding="utf-8")

    out = tmp_path / "train"
    assert build_random(out, count=4, jobs=2, report=report, source=source) == []
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert [entry["name"] for entry in index] == [f"page_{number:06d}" for number in range(4)]
    assert [entry["split"] for entry in index] == ["val", "train", "train", "train"], "every tenth number goes to val"
    assert {entry["font"] for entry in index} == {"blue pen"}
    assert "Pens: blue." in (out / "summary.txt").read_text(encoding="utf-8")
    assert "Fonts:" not in (out / "summary.txt").read_text(encoding="utf-8")


def test_the_handwritten_commands_say_when_mnist_is_missing(tmp_path, monkeypatch):
    _no_latex(monkeypatch)
    nowhere = tmp_path / "nowhere"
    corpus = ["handwritten", "corpus", "--out", str(tmp_path / "corpus"), "--mnist", str(nowhere)]
    training = ["handwritten", "random", "--count", "2", "--out", str(tmp_path / "train"), "--mnist", str(nowhere)]
    assert make_dataset.main(corpus) == 1
    assert make_dataset.main(training) == 1
    assert not (tmp_path / "corpus").exists() and not (tmp_path / "train").exists()
