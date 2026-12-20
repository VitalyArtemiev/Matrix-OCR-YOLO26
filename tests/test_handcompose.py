"""Tests of handwritten pages: what they hold, and how they come out in the photo.

They are skipped when MNIST is not downloaded.
"""
import json
import random
from pathlib import Path

import numpy as np
import pytest

from tools import handcompose, handwriting, make_dataset
from tools.handcompose import handwritten_corpus, numbered_hand_scene, random_hand_scene, write_hand_scene
from tools.make_dataset import KIND, MATRIX_IDS, scene_record, split_of, verify_example
from tools.matrix_spec import CLASSES, CLASS_ID, IMAGE_SIZE, Bracket, is_misaligned

MNIST = Path(__file__).resolve().parents[1] / "data" / "downloads" / "mnist"
GROUPS = {"brackets", "numbers", "shapes", "separators", "pens", "paper", "misaligned", "negative", "sizes"}


def named(name):
    return next(scene for scene in handwritten_corpus() if scene.name == name)


def share_of(box):
    """The larger side of a box, as a share of the side of the image."""
    return max(box[2] - box[0], box[3] - box[1]) / IMAGE_SIZE


def test_the_coverage_list_covers_every_class_and_every_variation():
    scenes = handwritten_corpus()
    names = [scene.name for scene in scenes]
    assert len(set(names)) == len(names), "a name names one page"
    assert {scene.group for scene in scenes} == GROUPS
    matrices = [scene.matrix for scene in scenes if scene.matrix is not None]
    assert {matrix.bracket for matrix in matrices} == set(Bracket)
    assert any(matrix.nrows == 1 for matrix in matrices) and any(matrix.ncols == 1 for matrix in matrices)
    assert any(matrix.nrows == matrix.ncols == 6 for matrix in matrices)
    assert any(matrix.vseps for matrix in matrices) and any(matrix.hseps for matrix in matrices)
    cells = [cell for matrix in matrices for _, _, cell in matrix.cells()]
    assert {cell.kind for cell in cells} == {"int", "frac", "float"}, "nothing unclear is written by hand"
    fractions = [cell for cell in cells if cell.kind == "frac"]
    assert {r"\dfrac" in cell.latex for cell in fractions} == {True, False}, "fractions in both looks"
    decimals = [cell for cell in cells if cell.kind == "float"]
    assert {"," in cell.text for cell in decimals} == {True, False}, "decimals in both notations"
    assert any(cell.text.startswith("-") for cell in cells)
    assert {scene.pen for scene in scenes} == set(handcompose.PEN_WEIGHTS)
    assert {scene.ruling for scene in scenes} == set(handcompose.PAPER_WEIGHTS)
    assert any(scene.seated for scene in scenes), "digits set in the squares"
    assert any(scene.matrix is not None and not scene.seated for scene in scenes), "and digits set freely"
    assert {scene.nib for scene in scenes if scene.nib is not None} == set(handwriting.NIB_RANGE), "the finest and the broadest pen"
    for scene in scenes:
        assert (scene.listing is not None) == (scene.group == "negative")
        assert (scene.matrix is None) == (scene.group == "negative")
        assert scene.misaligned == (scene.group == "misaligned")
        assert is_misaligned(scene.camera) == scene.misaligned
    assert any(scene.camera.cut_off for scene in scenes), "a matrix cut off by the edge of the frame"


def test_random_pages_keep_to_the_proportions_of_the_printed_set():
    rng = random.Random(0)
    scenes = [random_hand_scene(rng) for _ in range(600)]
    groups = [scene.group for scene in scenes]
    assert 0.60 < groups.count("random") / 600 < 0.85
    assert 0.05 < groups.count("random_misaligned") / 600 < 0.20
    assert 0.08 < groups.count("random_negative") / 600 < 0.25
    for scene in scenes:
        assert scene.misaligned == (scene.group == "random_misaligned")
        assert is_misaligned(scene.camera) == scene.misaligned
        assert (scene.listing is not None) == (scene.group == "random_negative")
        assert (scene.matrix is not None) == (scene.group != "random_negative")
        assert not scene.camera.context_text, "nothing is printed on the page"
        assert scene.pen in handcompose.PEN_WEIGHTS and scene.ruling in handcompose.PAPER_WEIGHTS
        assert not scene.seated or (scene.matrix is not None and scene.ruling in handcompose.LINES)
        if scene.matrix is not None:
            assert all(cell.kind != "other" for _, _, cell in scene.matrix.cells())
    assert any(scene.seated for scene in scenes) and any(scene.matrix is not None and not scene.seated for scene in scenes)
    assert {scene.pen for scene in scenes} == set(handcompose.PEN_WEIGHTS)
    assert {scene.ruling for scene in scenes} == set(handcompose.PAPER_WEIGHTS)


def test_pages_are_named_and_split_by_their_number():
    for number in (0, 7, 10, 11, 20, 123):
        scene = numbered_hand_scene(number)
        assert scene.name == f"{KIND[scene.group]}_{number:06d}"
        assert scene.part == ("test" if split_of(number) == "val" else "train")
    assert numbered_hand_scene(10, 0).part == "train", "without a validation part every page is a training page"
    assert numbered_hand_scene(5).matrix == numbered_hand_scene(5).matrix, "the number is the seed"


@pytest.fixture(scope="module")
def pages(marks):
    """Every page of the coverage list, written and photographed."""
    return {scene.name: (scene, write_hand_scene(scene, marks, 1)) for scene in handwritten_corpus()}


def test_every_page_of_the_coverage_list_passes_its_checks(pages):
    for name, (scene, example) in pages.items():
        assert verify_example(scene, example) == [], name


def test_every_class_but_other_member_is_written_by_hand(pages):
    written = {CLASSES[instance.class_id] for _, example in pages.values() for instance in example.instances}
    assert written == {name for name in CLASSES if name != "other_member"}


def test_a_page_is_a_photo_of_paper_with_ink_inside_every_box(pages):
    for name, (scene, example) in pages.items():
        assert example.image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3) and example.image.dtype == np.uint8, name
        paper = int(np.median(example.image.reshape(-1, 3)))
        assert paper > 150, (name, "the paper is light, whatever the light")
        for instance in example.instances:
            x0, y0, x1, y1 = (int(value) for value in instance.box)
            dark = example.image[y0:y1, x0:x1].min(axis=2)
            assert np.percentile(dark, 2) < paper - 60, (name, instance, "there is ink in the box")
        assert example.em_px > 0


def test_a_well_framed_matrix_takes_the_share_of_the_frame_that_was_asked(pages):
    for name, (scene, example) in pages.items():
        if scene.misaligned or scene.matrix is None:
            continue
        box = next(i.box for i in example.instances if i.class_id in MATRIX_IDS)
        assert scene.camera.fill - 0.04 <= share_of(box) <= scene.camera.fill + 0.05, (name, share_of(box))


def test_a_misaligned_page_has_one_box_for_the_whole_matrix(pages):
    for name, (scene, example) in pages.items():
        if not scene.misaligned:
            continue
        assert [CLASSES[i.class_id] for i in example.instances] == ["misaligned_matrix"], name
        x0, y0, x1, y1 = example.instances[0].box
        if scene.camera.cut_off:
            assert x0 <= 0 or y0 <= 0 or x1 >= IMAGE_SIZE or y1 >= IMAGE_SIZE, (name, "it reaches the edge")
        elif scene.camera.fill <= 0.45:
            assert share_of(example.instances[0].box) < 0.5, (name, "a matrix seen from too far stays small")


def test_a_page_without_a_matrix_has_no_labels_and_one_box_to_ignore(pages):
    for name, (scene, example) in pages.items():
        if scene.matrix is not None:
            continue
        assert example.instances == [], name
        assert len(example.ignored) == 1, name
        assert 0.4 < share_of(example.ignored[0]), (name, "the numbers were framed like a matrix would be")


def test_the_record_of_a_page_tells_of_its_pen_and_its_paper(pages):
    for name, (scene, example) in pages.items():
        record = scene_record(scene, example)
        assert record["font"] == f"{scene.pen} pen"
        written = record["handwriting"]
        assert written["pen"] == scene.pen and written["ruling"] == scene.ruling and written["seated"] == scene.seated
        assert written["digits"] == f"MNIST, {scene.part} part"
        assert handwriting.NIB_RANGE[0] <= written["nib_em"] <= handwriting.NIB_RANGE[1] and written["square_px"] > 0
        assert record["camera"]["ruling"] == handcompose.RULING[scene.ruling]
        assert ("listing" in record) == (scene.listing is not None)
        json.dumps(record), "the record can be written as JSON"


def test_a_page_comes_out_the_same_from_the_same_seed(marks):
    def photo(seed):
        return write_hand_scene(named("pen-blue"), marks, seed)

    first, again, other = photo(5), photo(5), photo(6)
    assert np.array_equal(first.image, again.image) and first.instances == again.instances
    assert not np.array_equal(first.image, other.image)


def test_the_handwritten_command_builds_a_set_without_latex(tmp_path, marks, monkeypatch):
    monkeypatch.setattr(make_dataset, "find_tex_bin", lambda: None)  # printed matrices could not be made here
    out = tmp_path / "train"
    command = ["handwritten", "random", "--count", "3", "--out", str(out), "--jobs", "2", "--mnist", str(MNIST)]
    assert make_dataset.main(command) == 0
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert [entry["number"] for entry in index] == [0, 1, 2]
    assert [entry["split"] for entry in index] == ["val", "train", "train"]
    assert all(entry["font"].endswith(" pen") for entry in index)
    for entry in index:
        record = json.loads((out / "json" / f"{entry['name']}.json").read_text(encoding="utf-8"))
        part = "test" if entry["split"] == "val" else "train"
        assert record["handwriting"]["digits"] == f"MNIST, {part} part", "the two parts are written with different digits"
        assert (out / entry["file"]).is_file()
    assert any(line.startswith("Handwriting: ") for line in (out / "summary.txt").read_text(encoding="utf-8").splitlines())
