"""Evaluate an exported detector: first on the synthetic validation part, then on the handwritten crops.

    python -m tools.evaluate_handwritten check --model weights/YOLO26/best.tflite
    python -m tools.evaluate_handwritten run --model weights/YOLO26/best.tflite --out runs/handwritten-yolo26n-416

`check` runs the model on the validation part of a training set and counts the
mistakes, to show that the model is read and decoded correctly here.

`run` runs it on the handwritten crops in data/handwritten. Each carries a LaTeX
transcription and no boxes, so the comparison is by counts: is a matrix found, with
the right kind of brackets, and with the right number of members of the right kinds.
It cannot say how exact the boxes are.

The models are the TFLite files Ultralytics exports: a float32 input of
[1, 3, size, size] holding RGB from 0 to 1, and an output of
[1, 4 + classes, anchors] that gives every anchor a box as centre and size relative
to the input, then a score per class. Anchors that overlap a lot are reduced to one
per class.

Evaluation needs the LiteRT runtime, which the generator does not: pip install ai-edge-litert
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .compose import Example, Instance, degrade, paper_background
from .make_dataset import MATRIX_IDS, contact_sheet
from .make_dataset import overlay as draw_boxes
from .matrix_spec import CLASSES, CLASS_ID, Camera, random_camera_degradation

HANDWRITTEN = Path("data/handwritten")
FRAMED = tuple(CLASS_ID[f"matrix_{name}"] for name in ("plain", "paren", "bracket", "bars", "double_bars"))
MISALIGNED = CLASS_ID["misaligned_matrix"]
MEMBERS = tuple(CLASS_ID[f"{kind}_member"] for kind in ("int", "frac", "float", "other"))
SEPARATORS = (CLASS_ID["vsep"], CLASS_ID["hsep"])
INK = 160  # below this a pixel counts as ink


# ---------------------------------------------------------------------------
# The model.
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels of the input


def _overlap_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def _inside(inner: Sequence[float], outer: Sequence[float], share: float = 0.9) -> bool:
    """Whether at least `share` of one box lies within another."""
    width = min(inner[2], outer[2]) - max(inner[0], outer[0])
    height = min(inner[3], outer[3]) - max(inner[1], outer[1])
    return max(width, 0) * max(height, 0) >= share * (inner[2] - inner[0]) * (inner[3] - inner[1])


class Detector:
    """A TFLite detector as Ultralytics exports it, run on the CPU."""

    def __init__(self, path: Path, threads: int = 8):
        from ai_edge_litert.interpreter import Interpreter  # only evaluation needs the runtime

        self.path = path
        self.interpreter = Interpreter(model_path=str(path), num_threads=threads)
        self.interpreter.allocate_tensors()
        source, sink = self.interpreter.get_input_details()[0], self.interpreter.get_output_details()[0]
        self.size = int(source["shape"][-1])
        classes = sink["shape"][1] - 4
        if classes != len(CLASSES):
            raise RuntimeError(f"{path} tells {classes} classes apart, not {len(CLASSES)}")
        self.source, self.sink = source["index"], sink["index"]

    def __call__(self, image: np.ndarray, confidence: float, overlap: float = 0.7) -> list[Detection]:
        """Detect in a square image of any size. It is brought to the model's size first."""
        resized = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        tensor = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        self.interpreter.set_tensor(self.source, tensor)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.sink)[0]
        # Every anchor gives the centre and the size of its box, relative to the input; make them corners.
        middle_x, middle_y, width, height = (row * self.size for row in output[:4])
        boxes = np.clip(np.stack([middle_x - width / 2, middle_y - height / 2,
                                 middle_x + width / 2, middle_y + height / 2], axis=1), 0, self.size)
        found = []
        for class_id in range(output.shape[0] - 4):
            found += [Detection(class_id, float(output[4 + class_id][index]), tuple(float(value) for value in boxes[index]))
                      for index in self._keep(boxes, output[4 + class_id], confidence, overlap)]
        return sorted(found, key=lambda detection: -detection.confidence)

    @staticmethod
    def _keep(boxes: np.ndarray, scores: np.ndarray, confidence: float, overlap: float) -> list[int]:
        """The anchors that score high enough, without those that overlap a better one too much."""
        kept = []
        for index in np.argsort(-scores):
            if scores[index] < confidence:
                break
            if all(_overlap_ratio(boxes[index], boxes[other]) <= overlap for other in kept):
                kept.append(int(index))
        return kept


# ---------------------------------------------------------------------------
# What a transcription says.
# ---------------------------------------------------------------------------

MATRIX = re.compile(r"\\begin\s*\{([A-Za-z*]+)\}(?:\s*\{([^{}]*)\})?(.*?)\\end\s*\{\1\}", re.S)
BRACKETS = {"matrix": "matrix_plain", "pmatrix": "matrix_paren", "bmatrix": "matrix_bracket",
            "vmatrix": "matrix_bars", "Vmatrix": "matrix_double_bars"}
DECIMAL = re.compile(r"[-+]?\d+(?:[.,]|\{,\})\d+")
INTEGER = re.compile(r"[-+]?\d+")


def squeezed(cell: str) -> str:
    """A cell without its spaces and rules. TeX ignores spaces in mathematics, and a rule is no number."""
    return re.sub(r"\\hline|\\cline\{[^}]*\}|\s+", "", cell)


def cell_class(cell: str) -> str:
    """The class of a member by what its LaTeX holds, by the generator's rules."""
    text = squeezed(cell)
    if "frac" in text:
        return "frac_member"
    if DECIMAL.fullmatch(text):
        return "float_member"
    if INTEGER.fullmatch(text):
        return "int_member"
    return "other_member"


def matrices_in(latex: str) -> list[dict]:
    """Every matrix a transcription holds: its brackets, its size, its members and its separators."""
    found = []
    for name, spec, body in MATRIX.findall(latex):
        rows = [row for row in re.split(r"\\\\\s*(?:\[[^\]]*\])?", body) if row.strip()]
        cells = [[squeezed(cell) for cell in row.split("&")] for row in rows]
        brackets, vseps = BRACKETS.get(name), 0
        if name == "array":
            brackets, vseps = ("matrix_bars" if "|" in spec else "matrix_plain"), spec.count("|")
        found.append({
            "brackets": brackets,
            "rows": len(rows),
            "cols": max((len(row) for row in cells), default=0),
            "members": dict(Counter(cell_class(cell) for row in cells for cell in row if cell)),
            "texts": [cell for row in cells for cell in row if cell],  # row by row, from left to right
            "vseps": vseps,
            "hseps": body.count("\\hline"),
        })
    return found


def _groups(centres: Sequence[float], count: int) -> list[int]:
    """Which of `count` groups along one axis each centre belongs to, by a k-means that starts from even shares."""
    if not centres or count <= 0:
        return []
    values = np.asarray(centres, dtype=np.float32)
    if len(values) < count:  # too few to cluster: spread the groups over the range there is
        middles = np.linspace(values.min(), values.max(), count) if count > 1 else np.array([values.mean()])
    else:
        middles = np.quantile(values, (np.arange(count) + 0.5) / count)
        for _ in range(20):
            labels = np.abs(values[:, None] - middles[None, :]).argmin(axis=1)
            updated = np.array([values[labels == group].mean() if np.any(labels == group) else middles[group]
                                for group in range(count)])
            done = np.allclose(updated, middles, atol=1e-3)
            middles = updated
            if done:
                break
    return np.abs(values[:, None] - middles[None, :]).argmin(axis=1).tolist()


# ---------------------------------------------------------------------------
# The synthetic validation part.
# ---------------------------------------------------------------------------

MISTAKES = ("well-framed taken for misaligned", "misaligned taken for well-framed", "well-framed matrix not found",
            "misaligned matrix not found", "wrong bracket type", "matrix box misplaced", "a second matrix box",
            "member box outside its matrix", "member boxes in a misaligned scene", "boxes in those scenes",
            "something in a scene without a matrix")


def check(model: Path, dataset: Path, confidence: float, overlap: float) -> None:
    """Count the mistakes on the validation part of a training set, scene by scene."""
    detector = Detector(model)
    index = json.loads((dataset / "index.json").read_text(encoding="utf-8"))
    scenes: Counter[str] = Counter()
    mistakes: Counter[str] = Counter()
    true_boxes = found_boxes = matched = 0
    for entry in index:
        if entry["split"] != "val":
            continue
        record = json.loads((dataset / "json" / f"{entry['name']}.json").read_text(encoding="utf-8"))
        image = cv2.imread(str(dataset / entry["file"]))
        found = detector(image, confidence, overlap)
        scale = detector.size / image.shape[1]
        truth = [(item["class_id"], [value * scale for value in item["box"]]) for item in record["instances"]]
        kind = "negative" if record["matrix"] is None else "misaligned" if record["misaligned"] else "framed"
        scenes[kind] += 1

        # Every true box against the best prediction of its class, each prediction used once.
        true_boxes += len(truth)
        found_boxes += len(found)
        spare = list(found)
        for class_id, box in truth:
            free = [detection for detection in spare if detection.class_id == class_id]
            best = max(free, key=lambda detection: _overlap_ratio(box, detection.box), default=None)
            if best is not None and _overlap_ratio(box, best.box) >= 0.5:
                matched += 1
                spare.remove(best)

        # A matrix-level box is one of the six whole-matrix classes; the best one decides.
        whole = [detection for detection in found if detection.class_id in MATRIX_IDS]
        best = whole[0] if whole else None
        framed = [detection for detection in whole if detection.class_id in FRAMED]
        parts = [detection for detection in found if detection.class_id in MEMBERS + SEPARATORS]
        if kind == "framed":
            if best is not None and best.class_id == MISALIGNED:
                mistakes["well-framed taken for misaligned"] += 1
            if not framed:
                mistakes["well-framed matrix not found"] += 1
                continue
            matrix = framed[0]
            if matrix.class_id != CLASS_ID[record["matrix"]["class"]]:
                mistakes["wrong bracket type"] += 1
            true_box = next(box for class_id, box in truth if CLASSES[class_id].startswith("matrix_") and class_id != MISALIGNED)
            if _overlap_ratio(matrix.box, true_box) < 0.5:
                mistakes["matrix box misplaced"] += 1
            if len(framed) > 1:
                mistakes["a second matrix box"] += 1
            if any(not _inside(detection.box, matrix.box) for detection in parts):
                mistakes["member box outside its matrix"] += 1
        elif kind == "misaligned":
            if best is not None and best.class_id != MISALIGNED:
                mistakes["misaligned taken for well-framed"] += 1
            if not any(detection.class_id == MISALIGNED for detection in found):
                mistakes["misaligned matrix not found"] += 1
            if parts:
                mistakes["member boxes in a misaligned scene"] += 1
                mistakes["boxes in those scenes"] += len(parts)
        elif found:
            mistakes["something in a scene without a matrix"] += 1

    print(f"Model: {model}. Input {detector.size} px, confidence {confidence}, overlap {overlap}.")
    print(f"Scenes: {scenes['framed']} well-framed, {scenes['misaligned']} misaligned, {scenes['negative']} without a matrix.")
    print(f"Boxes: {true_boxes} true, {found_boxes} found, {matched} matched by class at overlap 0.5: "
          f"precision {matched / max(found_boxes, 1):.3f}, recall {matched / max(true_boxes, 1):.3f}.")
    for name in MISTAKES:
        print(f"  {name:<40} {mistakes[name]}")


# ---------------------------------------------------------------------------
# The handwritten crops.
# ---------------------------------------------------------------------------

def framed(path: Path, size: int, fill: float) -> tuple[np.ndarray, tuple[int, int, int, int], np.ndarray]:
    """A crop on a white square, scaled so that its ink fills `fill` of the side and centred.

    Returns the square image in BGR, the box of the ink on it, and a mask of the ink.
    """
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    image = rgba[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2BGR)
    ink = image.min(axis=2) < INK
    rows, columns = np.nonzero(ink)
    if not len(rows):
        blank = np.zeros((size, size), bool)
        return np.full((size, size, 3), 255, np.uint8), (0, 0, 0, 0), blank
    crop = image[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    scale = fill * size / max(crop.shape[:2])
    width, height = max(1, round(crop.shape[1] * scale)), max(1, round(crop.shape[0] * scale))
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    grown = cv2.resize(crop, (width, height), interpolation=interpolation)
    canvas = np.full((size, size, 3), 255, np.uint8)
    left, top = (size - width) // 2, (size - height) // 2
    canvas[top:top + height, left:left + width] = grown
    return canvas, (left, top, left + width, top + height), canvas.min(axis=2) < INK


def photograph(canvas: np.ndarray, rng: random.Random) -> np.ndarray:
    """The crop as a phone would see it: on the generator's paper, under its light, noise and JPEG."""
    camera = random_camera_degradation(rng, Camera(context_text=False))
    seed = np.random.default_rng(rng.randrange(2 ** 32))
    ink = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return degrade(paper_background(canvas.shape[1], camera, seed) * ink, camera, seed)


def crops() -> list[tuple[str, str, Path]]:
    """Every handwritten crop as (folder, name, path). `single` is the folder of crops with one lone matrix."""
    alone = sorted((HANDWRITTEN / "single").glob("*.inkml.png"))
    rest = sorted(HANDWRITTEN.glob("*.inkml.png"))
    return [("single", path.name.split(".inkml")[0], path) for path in alone] + \
           [("top", path.name.split(".inkml")[0], path) for path in rest]


def assess(detector: Detector, name: str, path: Path, folder: str, fill: float, confidence: float,
           overlap: float, shoot=None) -> tuple[dict, list[Detection], np.ndarray]:
    """What the model makes of one handwritten crop, and what its transcription expects.

    `shoot`, if given, turns the framed crop into what a phone would see before the model gets it.
    """
    latex = (HANDWRITTEN / f"{name}.txt").read_text(encoding="utf-8", errors="replace").strip()
    truth = matrices_in(latex)
    canvas, ink_box, ink = framed(path, detector.size, fill)
    shown = shoot(canvas) if shoot else canvas
    found = detector(shown, confidence, overlap)
    matrices = [detection for detection in found if detection.class_id in FRAMED]
    result = {"name": name, "folder": folder, "latex": latex, "truth": truth,
              "detections": [asdict(detection) for detection in found]}
    count = len(truth)
    result["group"] = "alone" if folder == "single" else "one matrix" if count == 1 else "several" if count > 1 else "unread"
    if count == 1:
        expected = truth[0]
        best = matrices[0] if matrices else None
        said_misaligned = any(detection.class_id == MISALIGNED for detection in found)
        result["status"] = "found" if best else "misaligned" if said_misaligned else "missed"
        inside = lambda detection: best is not None and _inside(detection.box, best.box, 0.5)
        members = [detection for detection in found if detection.class_id in MEMBERS and inside(detection)]
        rules = [detection for detection in found if detection.class_id in SEPARATORS and inside(detection)]
        kinds = Counter(CLASSES[detection.class_id] for detection in members)
        expected_members = sum(expected["members"].values())
        x0, y0, x1, y1 = (int(round(value)) for value in best.box) if best else (0, 0, 0, 0)
        result.update({
            "brackets": CLASSES[best.class_id] if best else None,
            "brackets_right": best is not None and best.class_id == CLASS_ID[expected["brackets"]],
            "confidence": round(best.confidence, 3) if best else None,
            "matrix_over_ink": round(_overlap_ratio(best.box, ink_box), 3) if best else 0.0,
            "ink_in_matrix": round(float(ink[y0:y1, x0:x1].sum() / max(ink.sum(), 1)), 3) if best else 0.0,
            "members": len(members), "members_expected": expected_members,
            "members_right": len(members) == expected_members,
            "member_kinds": dict(kinds),
            "kinds_right": kinds == Counter(expected["members"]),
            "separators": len(rules), "separators_expected": expected["vseps"] + expected["hseps"],
            "stray": sum(1 for detection in found if detection.class_id in MEMBERS + SEPARATORS and not inside(detection)),
        })
        # Sort the member boxes into the rows and columns the transcription names, to tell cell from cell.
        if best is not None:
            columns = _groups([(detection.box[0] + detection.box[2]) / 2 for detection in members], expected["cols"])
            rows = _groups([(detection.box[1] + detection.box[3]) / 2 for detection in members], expected["rows"])
            cells_found = [[] for _ in expected["texts"]]
            for detection, row, column in zip(members, rows, columns):
                if row * expected["cols"] + column < len(cells_found):
                    cells_found[row * expected["cols"] + column].append(CLASSES[detection.class_id])
            result["cells"] = [{"text": text, "class": cell_class(text), "found": found_here}
                               for text, found_here in zip(expected["texts"], cells_found)]
    elif count > 1:
        ordered = sorted(matrices, key=lambda detection: detection.box[0])
        result.update({
            "status": "some found" if matrices else "missed",
            "matrices": len(matrices), "matrices_expected": count,
            "count_right": len(matrices) == count,
            "brackets_right": [CLASSES[detection.class_id] for detection in ordered] == [item["brackets"] for item in truth],
            "misaligned": sum(detection.class_id == MISALIGNED for detection in found),
            "stray": sum(detection.class_id in MEMBERS + SEPARATORS for detection in found),
        })
    return result, found, shown


def _median(values: Sequence[float]) -> str:
    return f"{statistics.median(values):.2f}" if values else "none"


def report(results: list[dict], detector: Detector, confidence: float, overlap: float, fill: float,
           photo: bool = False) -> str:
    """What the counts say, in plain lines."""
    lines = [f"Model: {detector.path}. Input {detector.size} px. Confidence {confidence}, overlap {overlap}.",
             f"Every crop is put on a white square with its ink filling {fill:.0%} of the side."
             + (" Each is then put on the generator's paper and given its camera look." if photo else ""),
             "The crops carry a LaTeX transcription and no boxes, so this compares counts, not how exact boxes are.",
             ""]
    titles = {"alone": "Crops with a lone matrix, the single folder", "one matrix": "Expressions with one matrix",
              "several": "Expressions with several matrices"}
    for group in ("alone", "one matrix", "several"):
        part = [result for result in results if result["group"] == group]
        if not part:
            continue
        lines.append(f"{titles[group]}: {len(part)} crops.")
        if group == "several":
            lines += [f"  right number of matrices: {sum(r['count_right'] for r in part)}",
                      f"  number found: {dict(sorted(Counter(r['matrices'] for r in part).items()))}, expected {dict(sorted(Counter(r['matrices_expected'] for r in part).items()))}",
                      f"  brackets right for all of them, left to right: {sum(r['brackets_right'] for r in part)}",
                      f"  crops with a misaligned box: {sum(r['misaligned'] > 0 for r in part)}; member or separator boxes: {sum(r['stray'] for r in part)}",
                      ""]
            continue
        found = [result for result in part if result["status"] == "found"]
        lines.append(f"  matrix found: {len(found)}; said misaligned: {sum(r['status'] == 'misaligned' for r in part)}; "
                     f"nothing found: {sum(r['status'] == 'missed' for r in part)}")
        if found:
            confidence_of = lambda key: [result[key] for result in found if result[key] is not None]
            lines += [f"  brackets right, of those found: {sum(r['brackets_right'] for r in found)}",
                      f"  brackets said: {dict(Counter(r['brackets'] for r in found))}",
                      f"  confidence of the matrix, median: {_median(confidence_of('confidence'))}",
                      f"  matrix box against the box of the ink, overlap: median {_median(confidence_of('matrix_over_ink'))}, "
                      f"lowest {min(confidence_of('matrix_over_ink')):.2f}",
                      f"  ink inside the matrix box, median: {_median(confidence_of('ink_in_matrix'))}",
                      f"  members: right number in {sum(r['members_right'] for r in found)} of {len(found)}; "
                      f"found {sum(r['members'] for r in found)}, expected {sum(r['members_expected'] for r in found)}",
                      f"  member kinds exactly right in {sum(r['kinds_right'] for r in found)} of {len(found)}"]
            said, wanted = Counter(), Counter()
            for result in found:
                said.update(result["member_kinds"])
                wanted.update(result["truth"][0]["members"])
            lines.append(f"  member kinds found: {dict(said)}; expected: {dict(wanted)}")
            lines.append(f"  separators: found {sum(r['separators'] for r in found)}, expected {sum(r['separators_expected'] for r in found)}")
            lines.append(f"  crops with a member or separator box outside the matrix: {sum(r['stray'] > 0 for r in found)}")
        lines.append("")
    unread = [result["name"] for result in results if result["group"] == "unread"]
    if unread:
        lines += [f"Transcriptions without a matrix I could read: {len(unread)}: {unread[:8]}", ""]
    lines += cells_by_text(results)
    return "\n".join(lines) + "\n"


def cells_by_text(results: list[dict]) -> list[str]:
    """What the model made of each kind of cell, by what its transcription says, where one matrix was found."""
    table: dict[str, Counter[str]] = {}
    for result in results:
        if "cells" not in result:
            continue
        for cell in result["cells"]:
            if cell["class"] in cell["found"]:
                verdict = "right kind"
            elif cell["found"]:
                verdict = "another kind"
            else:
                verdict = "no box"
            table.setdefault(cell["text"], Counter())[verdict] += 1
    total = sum(table.values(), Counter())
    lines = ["Cells of the crops where a matrix was found, by what the transcription says (the 18 most common):",
             f"  {'cell':<14} {'of':>5} {'right kind':>11} {'another kind':>13} {'no box':>7}"]
    for text, counts in sorted(table.items(), key=lambda item: -sum(item[1].values()))[:18]:
        lines.append(f"  {text:<14} {sum(counts.values()):>5} {counts['right kind']:>11} {counts['another kind']:>13} {counts['no box']:>7}")
    lines.append(f"  {'all cells':<14} {sum(total.values()):>5} {total['right kind']:>11} {total['another kind']:>13} {total['no box']:>7}")
    lines.append("")
    return lines


def run(model: Path, out: Path, confidence: float, overlap: float, fill: float, threads: int,
        overlays: bool = True, photo: bool = False) -> list[dict]:
    """Evaluate the handwritten crops and write what was found: overlays, sheets, the predictions and a report."""
    detector = Detector(model, threads)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f"{out} is not empty. Remove it first, so that nothing stale is left behind.")
    out.mkdir(parents=True, exist_ok=True)
    results, sheets = [], {}
    rng = random.Random(0)
    shoot = (lambda canvas: photograph(canvas, rng)) if photo else None
    for folder, name, path in crops():
        result, found, shown = assess(detector, name, path, folder, fill, confidence, overlap, shoot)
        results.append(result)
        if not overlays:
            continue
        instances = [Instance(detection.class_id, tuple(int(round(value)) for value in detection.box)) for detection in found]
        drawing = draw_boxes(Example(shown, instances))
        directory = out / "overlays" / folder
        directory.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(directory / f"{name}.jpg"), drawing, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if result.get("status") == "found":
            caption = f"{name}  {result['brackets'][7:] or 'plain'}{' ok' if result['brackets_right'] else ' WRONG'}  members {result['members']}/{result['members_expected']}"
        elif result["group"] == "several":
            caption = f"{name}  matrices {result['matrices']}/{result['matrices_expected']}"
        else:
            caption = f"{name}  {result['status']}"
        sheets.setdefault(result["group"], []).append((caption, drawing))
    for group, items in sheets.items():
        for number, start in enumerate(range(0, len(items), 24), start=1):
            cv2.imwrite(str(out / f"{group.replace(' ', '_')}_{number:02d}.jpg"), contact_sheet(items[start:start + 24], columns=4, tile=detector.size),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
    (out / "predictions.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    text = report(results, detector, confidence, overlap, fill, photo)
    (out / "report.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate an exported TFLite detector.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("check", "count the mistakes on the validation part of a training set"),
                            ("run", "evaluate the handwritten crops and write overlays and a report")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--model", type=Path, required=True, help="a .tflite file as Ultralytics exports it")
        command.add_argument("--conf", type=float, default=0.25, help="detections below this confidence are dropped")
        command.add_argument("--overlap", type=float, default=0.7, help="detections that overlap a better one more than this are dropped")
        command.add_argument("--threads", type=int, default=8)
    commands.choices["check"].add_argument("--dataset", type=Path, default=Path("data/generated/train_v0"))
    runner = commands.choices["run"]
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--fill", type=float, default=0.8, help="how much of the side the ink of a crop fills")
    runner.add_argument("--no-overlays", action="store_true", help="write only the report and the predictions")
    runner.add_argument("--photo", action="store_true",
                        help="put each crop on the generator's paper and give it the camera look of the training photos")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            check(args.model, args.dataset, args.conf, args.overlap)
        else:
            run(args.model, args.out, args.conf, args.overlap, args.fill, args.threads,
                overlays=not args.no_overlays, photo=args.photo)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
