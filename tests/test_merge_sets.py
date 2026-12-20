"""Tests of the description that puts several training sets in one."""
import pytest

from tools import merge_sets
from tools.matrix_spec import CLASSES

quiet = lambda line: None


def make_set(folder, images: int = 2, classes=None, parts=("train", "val")):
    """A stand-in for a training set: its class names, and as many images with labels in each of its parts."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "classes.txt").write_text("\n".join(classes or CLASSES) + "\n", encoding="utf-8")
    for part in parts:
        for kind in ("images", "labels"):
            (folder / kind / part).mkdir(parents=True, exist_ok=True)
        for number in range(images):
            (folder / "images" / part / f"scene_{number}.jpg").write_bytes(b"not a photograph")
            (folder / "labels" / part / f"scene_{number}.txt").write_text("", encoding="utf-8")


def test_one_description_names_both_parts_of_every_set(tmp_path):
    printed, written = tmp_path / "train_v0", tmp_path / "handwritten_v0"
    make_set(printed, images=3)
    make_set(written)
    said: list[str] = []
    out = tmp_path / "both_v0" / "dataset.yaml"
    assert merge_sets.merge_sets(out, [printed, written], report=said.append) == out
    lines = out.read_text(encoding="utf-8").splitlines()
    assert all(line.startswith("#") for line in lines[:3])
    assert lines[3:] == [
        "train:",
        f"  - {(printed / 'images' / 'train').resolve().as_posix()}",
        f"  - {(written / 'images' / 'train').resolve().as_posix()}",
        "val:",
        f"  - {(printed / 'images' / 'val').resolve().as_posix()}",
        f"  - {(written / 'images' / 'val').resolve().as_posix()}",
        "names:",
        *(f"  {class_id}: {name}" for class_id, name in enumerate(CLASSES)),
    ]
    assert said == ["train: 5 images in 2 folders.", "val: 5 images in 2 folders."]


def test_a_set_that_cannot_be_trained_on_with_the_others_is_refused(tmp_path):
    printed = tmp_path / "printed"
    make_set(printed)
    out = tmp_path / "dataset.yaml"
    other_classes, one_part = tmp_path / "other_classes", tmp_path / "one_part"
    make_set(other_classes, classes=CLASSES[::-1])
    make_set(one_part, parts=("train",))
    with pytest.raises(RuntimeError, match="does not name the classes"):
        merge_sets.merge_sets(out, [printed, other_classes], report=quiet)
    with pytest.raises(RuntimeError, match="no images/val and labels/val"):
        merge_sets.merge_sets(out, [printed, one_part], report=quiet)
    with pytest.raises(RuntimeError, match="at least two sets"):
        merge_sets.merge_sets(out, [printed], report=quiet)
    with pytest.raises(RuntimeError, match="is not a folder"):
        merge_sets.merge_sets(out, [printed, tmp_path / "nowhere"], report=quiet)
    assert not out.exists(), "nothing is written when a set is refused"


def test_an_existing_description_is_not_overwritten(tmp_path):
    printed, written = tmp_path / "a", tmp_path / "b"
    make_set(printed)
    make_set(written)
    out = tmp_path / "dataset.yaml"
    out.write_text("the old one", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exists"):
        merge_sets.merge_sets(out, [printed, written], report=quiet)
    assert out.read_text(encoding="utf-8") == "the old one"


def test_the_command_says_how_many_images_it_found_and_refuses_what_cannot_be_used(tmp_path, capsys):
    printed, written = tmp_path / "a", tmp_path / "b"
    make_set(printed)
    make_set(written)
    out = tmp_path / "both_v0" / "dataset.yaml"
    assert merge_sets.main(["--out", str(out), str(printed), str(tmp_path / "nowhere")]) == 1
    assert "is not a folder" in capsys.readouterr().err
    assert not out.exists()
    assert merge_sets.main(["--out", str(out), str(printed), str(written)]) == 0
    assert capsys.readouterr().out == f"train: 4 images in 2 folders.\nval: 4 images in 2 folders.\n{out} describes 2 sets.\n"
    assert out.is_file()
