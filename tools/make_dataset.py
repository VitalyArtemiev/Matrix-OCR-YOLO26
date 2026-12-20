"""Build a dataset from scenes: images, YOLO labels, JSON records and overlays.

    python -m tools.make_dataset corpus --out data/generated/corpus_v0
    python -m tools.make_dataset random --count 6000 --out data/generated/train_v0
    python -m tools.make_dataset handwritten corpus --out data/generated/handwritten_corpus_v0
    python -m tools.make_dataset handwritten random --count 6000 --out data/generated/handwritten_v0

A scene that comes out wrong is never written: its boxes are checked against
its definition first. In a training set, the next numbered scene is built in
its place.

A training set has two parts, train and val: images/train, images/val, and their
labels in labels/train and labels/val, as `dataset.yaml` says.

Printed matrices need LaTeX. Handwritten ones need the digits of MNIST, which
`python -m tools.handwriting fetch` downloads, and nothing else.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import tempfile
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import handcompose, handwriting
from .check_tex import working_fonts
from .compose import FONT_DIR, Example, compose
from .corpus import corpus
from .matrix_spec import (
    CLASSES, CLASS_ID, IMAGE_SIZE, LINE_BOX_PX_AT_416, MATRIX_CLASS, NO_MATRIX_EM, Scene, random_scene,
)
from .other_content import Box
from .render_tex import FONT_PT, find_tex_bin, render_matrix, render_snippet
from .tex_fonts import get_font

MATRIX_IDS = {CLASS_ID[name] for name in MATRIX_CLASS.values()}

FOLDERS = ("images", "labels", "json", "overlays", "sheets")
SPLIT_FOLDERS = ("images", "labels", "overlays")  # these have a subfolder for every part of a training set

# BGR colours of the classes on the overlays.
CLASS_COLOURS = {
    "matrix_plain": (40, 60, 230),
    "matrix_paren": (30, 130, 245),
    "matrix_bracket": (40, 200, 230),
    "matrix_bars": (90, 70, 225),
    "matrix_double_bars": (150, 60, 215),
    "misaligned_matrix": (30, 30, 150),
    "vsep": (70, 200, 60),
    "hsep": (60, 200, 170),
    "int_member": (230, 130, 50),
    "frac_member": (220, 210, 60),
    "float_member": (235, 60, 120),
    "other_member": (220, 70, 200),
}
IGNORED_COLOUR = (150, 150, 150)
# Size of the class id written at the top-left corner of every box.
LABEL_SCALE = 0.7


class SceneError(RuntimeError):
    """A built scene does not match its definition."""

    def __init__(self, name: str, problems: Sequence[str]):
        super().__init__(f"{name}: " + "; ".join(problems))
        self.name, self.problems = name, list(problems)


def scene_seed(name: str) -> int:
    return zlib.crc32(name.encode())


def build_scene(scene: Scene, tex_bin: Path, seed: int) -> Example:
    """Render one scene and photograph it."""
    tex_rng, compose_rng = random.Random(seed), np.random.default_rng(seed)
    font = get_font(scene.font)
    with tempfile.TemporaryDirectory(prefix="matrix-tex-", ignore_cleanup_errors=True) as tmp:
        workdir = Path(tmp)
        main = None
        if scene.matrix is not None:
            main = render_matrix(scene.matrix, font, tex_bin, workdir, scene.camera.fill * IMAGE_SIZE, tex_rng)
        # Anything else is drawn at the matrix's font size or, with no matrix,
        # at the size compose() assumes for such a scene.
        zoom = main.px_per_pt if main is not None else NO_MATRIX_EM * IMAGE_SIZE / FONT_PT
        others = [(render_snippet(item.latex, font, tex_bin, workdir, zoom=zoom), item.where)
                  for item in scene.distractors]
    example = compose(scene, main, others, compose_rng)
    problems = verify_example(scene, example)
    if problems:
        raise SceneError(scene.name, problems)
    return example


# ---------------------------------------------------------------------------
# Checks and output formats.
# ---------------------------------------------------------------------------

def _contains(outer: Box, inner: Box) -> bool:
    return outer[0] <= inner[0] and outer[1] <= inner[1] and inner[2] <= outer[2] and inner[3] <= outer[3]


def _overlaps(a: Box, b: Box) -> bool:
    """Whether two boxes share more than a thin strip. Once the camera has
    tilted a matrix, the upright boxes of two neighbours can touch a little."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return False
    thinnest = min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return min(width, height) > 0.25 * thinnest


def _on_edge(box: Box, size: int) -> bool:
    """Whether a box reaches the border of the image."""
    x0, y0, x1, y1 = box
    return x0 <= 0 or y0 <= 0 or x1 >= size or y1 >= size


def verify_example(scene: Scene, example: Example, size: int = IMAGE_SIZE) -> list[str]:
    """What is wrong with a built example. An empty list means nothing is."""
    problems = []
    for instance in example.instances:
        x0, y0, x1, y1 = instance.box
        if not (0 <= x0 < x1 <= size and 0 <= y0 < y1 <= size):
            problems.append(f"a {CLASSES[instance.class_id]} box {instance.box} is not inside the image")
    for box in example.ignored:
        if not (0 <= box[0] < box[2] <= size and 0 <= box[1] < box[3] <= size):
            problems.append(f"an ignored box {box} is not inside the image")

    matrix = scene.matrix
    if matrix is None:
        if example.instances:
            problems.append("a scene without a matrix has labels")
        return problems

    if scene.misaligned:
        # A misaligned matrix is one box for the whole of it, and nothing else.
        if [i.class_id for i in example.instances] != [CLASS_ID["misaligned_matrix"]]:
            problems.append("a misaligned scene must have exactly one label, the whole matrix")
        elif scene.camera.cut_off and not _on_edge(example.instances[0].box, size):
            # Then it was placed too far inside, or so far outside that nothing is left of it.
            problems.append("a matrix meant to be cut off does not reach the edge of the image")
        return problems

    whole = [i for i in example.instances if i.class_id in MATRIX_IDS]
    if len(whole) != 1:
        problems.append(f"expected one matrix box, found {len(whole)}")
        return problems
    for instance in example.instances:
        if _on_edge(instance.box, size):
            # Only a misaligned matrix may run over the edge; a normal one is shrunk to stay clear of it.
            problems.append(f"a {CLASSES[instance.class_id]} box {instance.box} reaches the edge of the image")

    members = {i.cell: i for i in example.instances if i.cell is not None}
    expected = {(r, c): cell for r, c, cell in matrix.cells()}
    if set(members) != set(expected):
        problems.append(f"member boxes {sorted(members)} do not match the cells {sorted(expected)}")
    for key, cell in expected.items():
        instance = members.get(key)
        if instance is None:
            continue
        if instance.class_id != CLASS_ID[cell.class_name]:
            problems.append(f"member {key} is labelled {CLASSES[instance.class_id]}, not {cell.class_name}")
        if not _contains(whole[0].box, instance.box):
            problems.append(f"member {key} lies outside the matrix box")
    for a, b in itertools.combinations(sorted(members), 2):
        if _overlaps(members[a].box, members[b].box):
            problems.append(f"members {a} and {b} overlap")

    for name, count in (("vsep", len(matrix.vseps)), ("hsep", len(matrix.hseps))):
        found = [i for i in example.instances if i.class_id == CLASS_ID[name]]
        if len(found) != count:
            problems.append(f"expected {count} {name} boxes, found {len(found)}")
        for instance in found:
            width, height = instance.box[2] - instance.box[0], instance.box[3] - instance.box[1]
            long_side, short_side = (height, width) if name == "vsep" else (width, height)
            if short_side < LINE_BOX_PX_AT_416 * size / 416.0 - 2 or long_side <= short_side:
                problems.append(f"a {name} box {instance.box} is not a long, padded line")
    return problems


def yolo_lines(example: Example, size: int = IMAGE_SIZE) -> list[str]:
    """One line per instance for a YOLO label file: class, then the centre and
    the size of the box, all relative to the image."""
    lines = []
    for instance in example.instances:
        x0, y0, x1, y1 = instance.box
        lines.append(f"{instance.class_id} {(x0 + x1) / 2 / size:.6f} {(y0 + y1) / 2 / size:.6f} "
                     f"{(x1 - x0) / size:.6f} {(y1 - y0) / size:.6f}")
    return lines


def _fraction_style(matrix) -> str | None:
    """How a matrix writes its fractions: "display" for full-size ones, "text"
    for the small ones a LaTeX array gives by default, None when it has none."""
    fractions = [cell.latex for _, _, cell in matrix.cells() if cell.kind == "frac"]
    if not fractions:
        return None
    return "display" if r"\dfrac" in fractions[0] else "text"


def _matrix_record(matrix) -> dict:
    return {
        "class": matrix.class_name,
        "bracket": matrix.bracket.value,
        "rows": matrix.nrows,
        "cols": matrix.ncols,
        "vseps": matrix.vseps,
        "hseps": matrix.hseps,
        "hsep_gap": matrix.hsep_gap,
        "row_gap": matrix.row_gap,
        "fraction_style": _fraction_style(matrix),
        "cells": [
            {"row": r, "col": c, "latex": cell.latex, "text": cell.text, "class": cell.class_name,
             "other": cell.other.value if cell.other else None,
             "unclear": cell.unclear.value if cell.unclear else None}
            for r, c, cell in matrix.cells()
        ],
    }


def scene_record(scene: Scene, example: Example) -> dict:
    """Everything known about a built scene, for its ground-truth JSON file."""
    record = {
        "name": scene.name,
        "group": scene.group,
        "font": scene.font,
        "misaligned": scene.misaligned,
        "camera": asdict(scene.camera),
        "matrix": _matrix_record(scene.matrix) if scene.matrix is not None else None,
        "distractors": [{"latex": d.latex, "text": d.text, "where": d.where} for d in scene.distractors],
        "instances": [
            {"class_id": i.class_id, "class": CLASSES[i.class_id], "box": list(i.box),
             "cell": list(i.cell) if i.cell else None}
            for i in example.instances
        ],
        "ignored": [list(box) for box in example.ignored],
        "em_px": round(example.em_px, 1),
    }
    record.update(getattr(scene, "details", {}))  # a handwritten page tells of its pen and its paper
    return record


# ---------------------------------------------------------------------------
# Pictures for review.
# ---------------------------------------------------------------------------

def overlay(example: Example) -> np.ndarray:
    """The final image with every box drawn in its class colour and its class id at the top-left corner."""
    image = example.image.copy()
    for x0, y0, x1, y1 in example.ignored:
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), IGNORED_COLOUR, 1)
    # Large boxes first, so that the small ones stay visible on top of them.
    order = sorted(example.instances, key=lambda i: -(i.box[2] - i.box[0]) * (i.box[3] - i.box[1]))
    for instance in order:
        colour = CLASS_COLOURS[CLASSES[instance.class_id]]
        x0, y0, x1, y1 = instance.box
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), colour, 3 if instance.class_id in MATRIX_IDS else 2)
        # The id sits just above the corner. There it can fall on ink, or on the cell
        # above when two rows touch, so it is written over a white outline.
        at = (x0, max(y0 - 4, 20))
        text = str(instance.class_id)
        cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, (255, 255, 255), 5, cv2.LINE_AA)
        cv2.putText(image, text, at, cv2.FONT_HERSHEY_SIMPLEX, LABEL_SCALE, colour, 2, cv2.LINE_AA)
    return image


def _caption_font():
    try:  # the captions need no particular font
        return ImageFont.truetype(str(FONT_DIR / "arial.ttf"), 18)
    except OSError:
        return ImageFont.load_default(size=18)


def class_key(width: int) -> Image.Image:
    """A white strip that names the colour of every class, for the foot of a contact sheet."""
    entries = [(CLASS_COLOURS[name], f"{class_id} {name}") for class_id, name in enumerate(CLASSES)]
    entries.append((IGNORED_COLOUR, "not to be detected"))
    line = 28
    key = Image.new("RGB", (width, -(-len(entries) // 4) * line), "white")
    draw = ImageDraw.Draw(key)
    for index, (colour, text) in enumerate(entries):
        x, y = 8 + (index % 4) * (width // 4), (index // 4) * line
        draw.rectangle((x, y + 4, x + 18, y + 22), fill=colour[::-1])
        draw.text((x + 26, y), text, font=_caption_font(), fill="black")
    return key


def contact_sheet(items: Sequence[tuple[str, np.ndarray]], columns: int = 3, tile: int = 624) -> np.ndarray:
    """Overlays shrunk to `tile`, each under its name, in a grid, with the key to the colours underneath."""
    pad, caption = 8, 26
    rows = max(1, -(-len(items) // columns))
    key = class_key(columns * tile + (columns + 1) * pad)
    sheet = Image.new("RGB", (key.width, rows * (tile + caption + pad) + pad + key.height), "white")
    draw = ImageDraw.Draw(sheet)
    font = _caption_font()
    for index, (label, image) in enumerate(items):
        x = pad + (index % columns) * (tile + pad)
        y = pad + (index // columns) * (tile + caption + pad)
        thumb = Image.fromarray(image[:, :, ::-1]).resize((tile, tile), Image.LANCZOS)
        sheet.paste(thumb, (x, y))
        draw.text((x, y + tile + 3), label, font=font, fill="black")
    sheet.paste(key, (0, rows * (tile + caption + pad) + pad))
    return cv2.cvtColor(np.asarray(sheet), cv2.COLOR_RGB2BGR)


def _write_jpg(path: Path, image: np.ndarray, quality: int) -> None:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError(f"could not encode {path.name}")
    path.write_bytes(encoded.tobytes())


def _write_scene(out: Path, scene: Scene, example: Example, with_overlay: bool = True,
                 part: str = "") -> tuple[np.ndarray | None, dict]:
    """Write one built scene: image, labels, overlay and JSON. The image, the labels
    and the overlay go into the part `part` of the set; the JSON records stay together.
    Returns the overlay and the JSON record.

    The JSON file comes last: while it is missing, the scene is not done.
    """
    name = scene.name
    stem = f"{part}/{name}" if part else name

    _write_jpg(out / "images" / f"{stem}.jpg", example.image, 97)
    lines = yolo_lines(example)
    (out / "labels" / f"{stem}.txt").write_text("".join(line + "\n" for line in lines), encoding="ascii")
    drawing = None
    if with_overlay:
        drawing = overlay(example)
        _write_jpg(out / "overlays" / f"{stem}.jpg", drawing, 92)
    record = scene_record(scene, example)
    (out / "json" / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    return drawing, record


def _summary_text(records: dict[str, dict], expected: int, origin: str, failed: dict[str, str],
                  parts: Sequence[tuple[str, int]] = (), replaced: Sequence[tuple[str, str]] = ()) -> str:
    """What a dataset holds: scenes, and instances per class and per group.

    `origin` is the line that says what the scenes were made with.
    """
    counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    for record in records.values():
        counts.update(instance["class"] for instance in record["instances"])
        group_counts[record["group"]] += len(record["instances"])
    text = [
        f"{len(records)} of {expected} scenes generated.",
        *(f"Part {name}: {total} scenes." for name, total in parts),
        origin,
        "",
        "Instances per class:",
        *(f"  {class_id:2d}  {name:<18} {counts.get(name, 0)}" for class_id, name in enumerate(CLASSES)),
        "",
        "Instances per group:",
        *(f"  {group:<18} {total}" for group, total in group_counts.items()),
    ]
    if replaced:
        text += ["", f"Replaced: {len(replaced)} scenes were not built, and the next number took their place:"]
        text += [f"  {name}: {message}" for name, message in replaced]
    if failed:
        text += ["", "Failed:"] + [f"  {name}: {message}" for name, message in failed.items()]
    return "\n".join(text) + "\n"


# ---------------------------------------------------------------------------
# The corpus.
# ---------------------------------------------------------------------------

def build_corpus(out: Path, jobs: int, report: Callable[[str], None] = print, *,
                 source: Source | None = None, scenes: Sequence[Scene] | None = None) -> list[str]:
    """Write the coverage corpus to `out`. Returns the names of the scenes that failed.

    Without a `source`, the scenes are printed matrices, and LaTeX is needed.
    """
    if source is None:
        source, scenes = printed_source(report)
    scenes = list(scenes or [])
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not empty. Remove it first, so that no stale files are left behind.")
    for folder in FOLDERS:
        (out / folder).mkdir(parents=True, exist_ok=True)

    report(f"\nBuilding {len(scenes)} scenes, {jobs} at a time:")
    built: dict[str, Example | BaseException] = {}
    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the scenes already run in parallel
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(source.build, scene, scene_seed(scene.name)): scene for scene in scenes}
            for future in as_completed(futures):
                scene = futures[future]
                try:
                    built[scene.name] = future.result()
                except Exception as exc:
                    built[scene.name] = exc
                    report(f"FAILED  {scene.name}: {exc}")
                else:
                    report(f"ok      {scene.name}")
    finally:
        cv2.setNumThreads(opencv_threads)

    failed, index, records = [], [], {}
    by_group: dict[str, list[tuple[str, np.ndarray]]] = {}
    for scene in scenes:
        result = built[scene.name]
        if isinstance(result, BaseException):
            failed.append(scene.name)
            continue
        drawing, record = _write_scene(out, scene, result)
        by_group.setdefault(scene.group, []).append((scene.name, drawing))
        records[scene.name] = record
        index.append({"name": scene.name, "group": scene.group, "font": scene.font,
                      "file": f"images/{scene.name}.jpg", "instances": len(result.instances)})
    for group, items in by_group.items():
        _write_jpg(out / "sheets" / f"{group}.jpg", contact_sheet(items), 90)

    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    text = _summary_text(records, len(scenes), source.origin, {name: str(built[name]) for name in failed})
    (out / "summary.txt").write_text(text, encoding="utf-8")
    report("\n" + text.rstrip())
    return failed


# ---------------------------------------------------------------------------
# The training set.
# ---------------------------------------------------------------------------

# Sample sheets, for browsing a large set: this many, with this many scenes each.
SAMPLE_SHEETS, SCENES_PER_SHEET = 10, 12
# The parts of a set, and the scenes that go to the second: every scene whose
# number is a multiple of this.
PARTS = ("train", "val")
VALIDATION_EVERY = 10
KIND = {"random": "matrix", "random_misaligned": "misaligned", "random_negative": "negative"}


def numbered_scene(number: int, fonts: Sequence[str]) -> Scene:
    """The random scene number `number`.

    The number is the seed, so every scene can be built again on its own. It
    also ends the name of its files: matrix_000123, misaligned_000123, negative_000123.
    """
    scene = random_scene(random.Random(number), fonts)
    scene.name = f"{KIND[scene.group]}_{number:06d}"
    return scene


def number_of(name: str) -> int:
    """The number in the name of a numbered scene."""
    return int(name.rsplit("_", 1)[1])


def split_of(number: int, validation_every: int = VALIDATION_EVERY) -> str:
    """The part of a set that scene number `number` goes to."""
    return "val" if validation_every > 0 and number % validation_every == 0 else "train"


def _write_class_files(out: Path, validation_every: int = VALIDATION_EVERY) -> None:
    """The names of the classes, as a trainer or a tool that shows labels wants them."""
    (out / "classes.txt").write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    if validation_every <= 0:
        return  # without a validation part there is nothing a trainer could check its progress against
    names = "\n".join(f"  {class_id}: {name}" for class_id, name in enumerate(CLASSES))
    (out / "dataset.yaml").write_text(
        "# For Ultralytics YOLO trainers. The folder of this file is the dataset.\n"
        "# The labels of an image are in labels/, under the same name and in the same part.\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n" + names + "\n", encoding="utf-8")


def build_random(out: Path, count: int, first_seed: int = 0, jobs: int | None = None, overlays: bool = True,
                 resume: bool = False, validation_every: int = VALIDATION_EVERY,
                 report: Callable[[str], None] = print, *, source: Source | None = None) -> list[tuple[str, str]]:
    """Write `count` random scenes to `out`: a training set. Returns the scenes that
    could not be built and were replaced, each with the reason.

    Without a `source`, the scenes are printed matrices, and LaTeX is needed.
    The scenes are numbered from `first_seed`, and every `validation_every`-th
    goes to the validation part. A scene that does not pass its checks is not
    written, and the next number is built in its place: that is where numbers
    are missing. A scene is complete when its JSON file is there. So a run that
    was cut short goes on where it stopped when it is called again with `resume`.
    """
    if source is None:
        source, _ = printed_source(report)
    if out.exists() and any(out.iterdir()):
        if not (resume and (out / "json").is_dir()):
            raise RuntimeError(f"{out} is not empty. Remove it first, so that no stale files are left behind, "
                               "or run again with --resume to finish it.")
    parts = [part for part in PARTS if validation_every > 0 or part == "train"]
    for folder in FOLDERS:
        for part in parts if folder in SPLIT_FOLDERS else ("",):
            (out / folder / part).mkdir(parents=True, exist_ok=True)
    jobs = default_jobs() if jobs is None else jobs

    def complete() -> list[tuple[int, str]]:
        """The number and the name of every scene that is complete, in the order of the numbers."""
        return sorted((number_of(path.stem), path.stem) for path in (out / "json").glob("*.json"))

    written = complete()
    number = written[-1][0] + 1 if written else first_seed
    # Numbers go missing where a scene is replaced, so more are tried than are wanted.
    last_number = number + 2 * max(count - len(written), 0)
    report(f"\nBuilding {count - len(written)} of {count} scenes, {jobs} at a time:")
    replaced: list[tuple[str, str]] = []
    step = max(1, (count - len(written)) // 50)
    opencv_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # the scenes already run in parallel
    try:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            pending: dict[Future, Scene] = {}

            def feed() -> None:
                # Enough scenes in hand to keep every worker busy, and never more than the set still needs.
                nonlocal number
                while len(pending) < 2 * jobs and len(written) + len(pending) < count and number <= last_number:
                    scene = source.make(number)
                    pending[pool.submit(source.build, scene, number)] = scene
                    number += 1

            feed()
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    scene = pending.pop(future)
                    built = number_of(scene.name)
                    try:
                        example = future.result()
                    except Exception as exc:
                        replaced.append((scene.name, str(exc)))
                        report(f"REJECTED {scene.name}: {exc}")
                        continue
                    _write_scene(out, scene, example, overlays, split_of(built, validation_every))
                    written.append((built, scene.name))
                    if len(written) % step == 0 or len(written) == count:
                        report(f"  {len(written)} of {count}")
                feed()
    finally:
        cv2.setNumThreads(opencv_threads)

    # The index and the summary are made from what is on disk, so they also
    # cover the scenes an earlier run wrote.
    records, index = {}, []
    for scene_number, name in complete():
        part = split_of(scene_number, validation_every)
        records[name] = json.loads((out / "json" / f"{name}.json").read_text(encoding="utf-8"))
        index.append({"name": name, "number": scene_number, "split": part, "group": records[name]["group"],
                      "font": records[name]["font"], "file": f"images/{part}/{name}.jpg",
                      "instances": len(records[name]["instances"]),
                      "classes": sorted({item["class"] for item in records[name]["instances"]})})
    if overlays and index:
        # Sample sheets spread over the whole set, to browse it.
        spread = SAMPLE_SHEETS * SCENES_PER_SHEET
        places = sorted({place * (len(index) - 1) // (spread - 1) for place in range(spread)})
        for sheet, start in enumerate(range(0, len(places), SCENES_PER_SHEET), start=1):
            items = []
            for place in places[start:start + SCENES_PER_SHEET]:
                entry = index[place]
                drawing = cv2.imread(str(out / "overlays" / entry["split"] / f"{entry['name']}.jpg"))
                if drawing is not None:
                    items.append((entry["name"], drawing))
            if items:
                _write_jpg(out / "sheets" / f"sample_{sheet:02d}.jpg", contact_sheet(items), 90)

    _write_class_files(out, validation_every)
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    part_totals = [(part, sum(entry["split"] == part for entry in index)) for part in parts]
    text = _summary_text(records, count, source.origin, {}, part_totals, replaced)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    report("\n" + text.rstrip())
    if len(index) < count:
        raise RuntimeError(f"only {len(index)} of {count} scenes could be built from numbers up to {last_number}. "
                           "The reasons are in the summary.")
    return replaced


# ---------------------------------------------------------------------------
# Where the scenes of a dataset come from.
# ---------------------------------------------------------------------------

@dataclass
class Source:
    """What a dataset is made of.

    `build` writes one scene and photographs it, and checks its boxes on the
    way; `make` gives the scene of a number, for a training set; `origin` is
    the line of the summary that says what the scenes were made with.
    """

    build: Callable[[Scene, int], Example]
    make: Callable[[int], Scene] | None = None
    origin: str = ""


def printed_source(report: Callable[[str], None]) -> tuple[Source, list[Scene]]:
    """Matrices typeset with LaTeX, which must be installed. Gives the source, and the list of coverage scenes."""
    tex_bin = find_tex_bin()
    if tex_bin is None:
        raise RuntimeError("LaTeX was not found. Install TinyTeX or set TEXBIN.")
    report("Checking which fonts can be typeset here:")
    fonts = working_fonts(tex_bin, report=report)
    if not fonts:
        raise RuntimeError("no font could be typeset, so nothing can be generated.")
    return (Source(lambda scene, seed: build_scene(scene, tex_bin, seed),
                   lambda number: numbered_scene(number, fonts),
                   f"Fonts: {', '.join(fonts)}."),
            corpus(fonts))


def handwritten_source(mnist: Path, validation_every: int = VALIDATION_EVERY,
                       report: Callable[[str], None] = print) -> tuple[Source, list]:
    """Matrices written by hand, from the digits of MNIST in `mnist`. LaTeX is not needed.

    The pages of the validation part are written with the test digits of MNIST
    and the others with its training digits, so the two parts share no writing.
    """
    missing = [name for pair in handwriting.MNIST_FILES for name in pair if not (mnist / name).is_file()]
    if missing:
        raise RuntimeError(f"{mnist} does not hold MNIST: {', '.join(missing)} is missing. "
                           "Fetch it with: python -m tools.handwriting fetch")
    report(f"Reading MNIST from {mnist}:")
    marks = handwriting.Marks.load(mnist)

    def build(scene, seed: int) -> Example:
        example = handcompose.write_hand_scene(scene, marks, seed)
        problems = verify_example(scene, example)
        if problems:
            raise SceneError(scene.name, problems)
        return example

    return (Source(build, lambda number: handcompose.numbered_hand_scene(number, validation_every),
                   f"Handwriting: {len(marks.digits)} MNIST digits; {', '.join(handcompose.PEN_WEIGHTS)} pens; "
                   f"{', '.join(handcompose.PAPER_WEIGHTS)} paper."),
            handcompose.handwritten_corpus())


def default_jobs() -> int:
    return max(1, min(os.cpu_count() or 1, 8))


def _random_flags(command: argparse.ArgumentParser) -> None:
    """The flags of a command that builds a training set."""
    command.add_argument("--count", type=int, required=True, help="how many scenes")
    command.add_argument("--out", type=Path, required=True)
    command.add_argument("--seed", type=int, default=0, help="number of the first scene; they are numbered on from it")
    command.add_argument("--jobs", type=int, default=default_jobs(), help="scenes built at once")
    command.add_argument("--no-overlays", action="store_true", help="write no overlay images and no sample sheets")
    command.add_argument("--resume", action="store_true", help="finish a folder that holds part of the set")
    command.add_argument("--val-every", type=int, default=VALIDATION_EVERY,
                        help="every n-th scene goes to the validation part; 0 for none")


def _mnist_flag(command: argparse.ArgumentParser) -> None:
    command.add_argument("--mnist", type=Path, default=handwriting.DEFAULT_MNIST,
                        help="the folder with the four files of MNIST; python -m tools.handwriting fetch fills it")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate training images for the matrix detector.")
    commands = parser.add_subparsers(dest="command", required=True)
    corpus_command = commands.add_parser("corpus", help="the fixed list of scenes that covers every class")
    corpus_command.add_argument("--out", type=Path, default=Path("data/generated/corpus_v0"))
    corpus_command.add_argument("--jobs", type=int, default=default_jobs(), help="scenes built at once")
    _random_flags(commands.add_parser("random", help="random scenes, as many as asked for: the training set"))

    handwritten = commands.add_parser("handwritten", help="matrices written by hand, from the digits of MNIST; "
                                                          "needs no LaTeX")
    sets = handwritten.add_subparsers(dest="set", required=True)
    handwritten_corpus = sets.add_parser("corpus", help="the fixed list of pages that covers every class")
    handwritten_corpus.add_argument("--out", type=Path, default=Path("data/generated/handwritten_corpus_v0"))
    handwritten_corpus.add_argument("--jobs", type=int, default=default_jobs(), help="scenes built at once")
    _mnist_flag(handwritten_corpus)
    handwritten_random = sets.add_parser("random", help="random pages, as many as asked for: a training set")
    _random_flags(handwritten_random)
    _mnist_flag(handwritten_random)

    args = parser.parse_args(argv)
    try:
        if args.command == "handwritten" and args.set == "corpus":
            source, scenes = handwritten_source(args.mnist)
            return 1 if build_corpus(args.out, args.jobs, source=source, scenes=scenes) else 0
        if args.command == "corpus":
            return 1 if build_corpus(args.out, args.jobs) else 0
        if args.val_every < 0:
            raise RuntimeError("--val-every cannot be negative.")
        if args.command == "handwritten":
            source, _ = handwritten_source(args.mnist, args.val_every)
            build_random(args.out, args.count, args.seed, args.jobs, not args.no_overlays, args.resume,
                         args.val_every, source=source)
            return 0
        build_random(args.out, args.count, args.seed, args.jobs, not args.no_overlays, args.resume, args.val_every)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
