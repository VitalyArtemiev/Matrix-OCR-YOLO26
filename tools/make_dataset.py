"""Build a dataset from scenes: images, YOLO labels, JSON records and overlays.

    python -m tools.make_dataset corpus --out data/generated/corpus_v0

A scene that comes out wrong is never written: `build_scene` checks its boxes
against the scene's definition first.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .check_tex import working_fonts
from .compose import FONT_DIR, Example, compose
from .corpus import corpus
from .matrix_spec import (CLASSES, CLASS_ID, IMAGE_SIZE, LINE_BOX_PX_AT_416, MATRIX_CLASS, NO_MATRIX_EM, Scene)
from .other_content import Box
from .render_tex import FONT_PT, find_tex_bin, render_matrix, render_snippet
from .tex_fonts import get_font

MATRIX_IDS = {CLASS_ID[name] for name in MATRIX_CLASS.values()}

FOLDERS = ("images", "labels", "json", "overlays", "sheets")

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
        return problems

    whole = [i for i in example.instances if i.class_id in MATRIX_IDS]
    if len(whole) != 1:
        problems.append(f"expected one matrix box, found {len(whole)}")
        return problems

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
    return {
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


# ---------------------------------------------------------------------------
# The corpus.
# ---------------------------------------------------------------------------

def build_corpus(out: Path, jobs: int, report: Callable[[str], None] = print) -> list[str]:
    """Write the coverage corpus to `out`. Returns the names of the scenes that failed."""
    tex_bin = find_tex_bin()
    if tex_bin is None:
        raise RuntimeError("LaTeX was not found. Install TinyTeX or set TEXBIN.")
    report("Checking which fonts can be typeset here:")
    fonts = working_fonts(tex_bin, report=report)
    if not fonts:
        raise RuntimeError("no font could be typeset, so nothing can be generated.")
    scenes = corpus(fonts)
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
            futures = {pool.submit(build_scene, scene, tex_bin, scene_seed(scene.name)): scene for scene in scenes}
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

    failed, index = [], []
    by_group: dict[str, list[tuple[str, np.ndarray]]] = {}
    counts: Counter[str] = Counter()
    group_counts: Counter[str] = Counter()
    for scene in scenes:
        result = built[scene.name]
        if isinstance(result, BaseException):
            failed.append(scene.name)
            continue
        name = scene.name
        _write_jpg(out / "images" / f"{name}.jpg", result.image, 97)
        lines = yolo_lines(result)
        (out / "labels" / f"{name}.txt").write_text("".join(line + "\n" for line in lines), encoding="ascii")
        record = scene_record(scene, result)
        (out / "json" / f"{name}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        drawing = overlay(result)
        _write_jpg(out / "overlays" / f"{name}.jpg", drawing, 92)
        by_group.setdefault(scene.group, []).append((name, drawing))
        counts.update(CLASSES[i.class_id] for i in result.instances)
        group_counts[scene.group] += len(result.instances)
        index.append({"name": name, "group": scene.group, "font": scene.font,
                      "file": f"images/{name}.jpg", "instances": len(result.instances)})
    for group, items in by_group.items():
        _write_jpg(out / "sheets" / f"{group}.jpg", contact_sheet(items), 90)

    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    summary = [
        f"{len(scenes) - len(failed)} of {len(scenes)} scenes generated.",
        f"Fonts: {', '.join(fonts)}.",
        "",
        "Instances per class:",
        *(f"  {class_id:2d}  {name:<18} {counts.get(name, 0)}" for class_id, name in enumerate(CLASSES)),
        "",
        "Instances per group:",
        *(f"  {group:<18} {total}" for group, total in group_counts.items()),
    ]
    if failed:
        summary += ["", "Failed:"] + [f"  {name}: {built[name]}" for name in failed]
    text = "\n".join(summary) + "\n"
    (out / "summary.txt").write_text(text, encoding="utf-8")
    report("\n" + text.rstrip())
    return failed


def default_jobs() -> int:
    return max(1, min(os.cpu_count() or 1, 8))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate training images for the matrix detector.")
    commands = parser.add_subparsers(dest="command", required=True)
    corpus_command = commands.add_parser("corpus", help="the fixed list of scenes that covers every class")
    corpus_command.add_argument("--out", type=Path, default=Path("data/generated/corpus_v0"))
    corpus_command.add_argument("--jobs", type=int, default=default_jobs(), help="scenes built at once")
    args = parser.parse_args(argv)
    try:
        failed = build_corpus(args.out, args.jobs)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
