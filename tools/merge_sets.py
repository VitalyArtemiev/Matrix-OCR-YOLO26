"""Write one description for several training sets, so that they can be trained on together.

    python -m tools.merge_sets --out ~/data/both_v0/dataset.yaml ~/data/train_v0 ~/data/handwritten_v0

The detector has two sets of training images: printed matrices and handwritten
ones. Training on both together takes one description file that names the
folders of both. Ultralytics accepts a list of image folders for `train` and
for `val`, and finds the labels of an image by replacing `images` with `labels`
in its path, so the sets stay where they are and nothing is copied.

Every set must hold the classes of this repository, in their order, and both of
its parts. The folders are written as absolute paths, so that the description
works from any working directory; write it again if the sets move. It needs
nothing beyond Python, so it runs in either training environment.
"""
from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from .matrix_spec import CLASSES

PARTS = ("train", "val")


def merge_sets(out: Path, sets: Sequence[Path], report: Callable[[str], None] = print) -> Path:
    """Write the description of all `sets` to the new file `out`. Returns `out`.

    A set is the folder that holds its `images/`, `labels/` and `classes.txt`.
    Nothing is written when a set cannot be used.
    """
    sets = [Path(folder) for folder in sets]
    if len(sets) < 2:
        raise RuntimeError("give at least two sets.")
    if out.exists():
        raise RuntimeError(f"{out} exists. Remove it first, so that nothing stale is left behind.")
    folders: dict[str, list[Path]] = {part: [] for part in PARTS}
    for folder in sets:
        if not folder.is_dir():
            raise RuntimeError(f"{folder} is not a folder.")
        names = (folder / "classes.txt").read_text(encoding="utf-8").split()
        if names != CLASSES:
            raise RuntimeError(f"{folder} does not name the classes of this repository in their order.")
        for part in PARTS:
            images, labels = folder / "images" / part, folder / "labels" / part
            if not images.is_dir() or not labels.is_dir():
                raise RuntimeError(f"{folder} has no images/{part} and labels/{part}.")
            folders[part].append(images.resolve())

    lines = [
        "# Several training sets in one, for Ultralytics YOLO trainers. Written by tools/merge_sets.py.",
        "# train and val are lists of image folders. The labels of an image are in labels/, at the same",
        "# path with images/ replaced by labels/. The class names are those of every set.",
    ]
    for part in PARTS:
        lines.append(f"{part}:")
        lines += [f"  - {folder.as_posix()}" for folder in folders[part]]
    lines.append("names:")
    lines += [f"  {class_id}: {name}" for class_id, name in enumerate(CLASSES)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for part in PARTS:
        count = sum(sum(1 for _ in folder.glob("*.jpg")) for folder in folders[part])
        report(f"{part}: {count} images in {len(sets)} folders.")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write one description file for several training sets.")
    parser.add_argument("--out", type=Path, required=True, help="the description file to write, as dataset.yaml of a set")
    parser.add_argument("sets", type=Path, nargs="+", metavar="SET", help="the folder of a training set: at least two")
    args = parser.parse_args(argv)
    try:
        written = merge_sets(args.out, args.sets)
    except (RuntimeError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{written} describes {len(args.sets)} sets.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
