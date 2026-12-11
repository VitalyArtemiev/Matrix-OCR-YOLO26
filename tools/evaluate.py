"""Evaluate a trained detector on the validation part of a training set.

    python -m tools.evaluate --weights runs/detect/yolo26n-416/weights/best.pt --data ~/data/train_v0/dataset.yaml

Three things come out, into `evaluation/` next to the weights.

1. The mean average precision, overall and per class, as Ultralytics computes it.
2. Counts of the mistakes that matter in the app: a well-framed matrix taken for
   a misaligned one and the reverse, something found in a scene that shows no
   matrix, and member boxes outside their matrix.
3. How often the first of these happens on either side of the line between
   well-framed and misaligned: by the turn of the matrix, by how much of the
   frame it fills, and by its distance from the frame edge.

The worst scenes are saved as pictures, the truth drawn on the left and the
predictions on the right.

The validation part comes from the same generator as the training part. A good
score here means that the detector works on images like these, not on pages.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from .matrix_spec import CLASS_ID, CLASSES, IMAGE_SIZE

WELL_FRAMED, MISALIGNED, NEGATIVE = "random", "random_misaligned", "random_negative"
GROUP_NAMES = {WELL_FRAMED: "well-framed", MISALIGNED: "misaligned", NEGATIVE: "without a matrix"}
BRACKET_IDS = range(CLASS_ID["matrix_plain"], CLASS_ID["misaligned_matrix"])
MISALIGNED_ID = CLASS_ID["misaligned_matrix"]
MEMBER_IDS = range(CLASS_ID["vsep"], len(CLASSES))

# The confidence thresholds the mistakes are counted at. Predictions are asked
# for at the lowest; the others only drop boxes.
CONFS = (0.10, 0.25, 0.50)
MAIN_CONF = CONFS[1]
# A member box counts as outside its matrix when this share of it lies outside.
OUTSIDE_SHARE = 0.10

# Where the line between well-framed and misaligned is measured: for every
# quantity, the bins on each side of it. The outer limits are those of
# matrix_spec, and nothing is generated between the two sides.
TURNS = [("under 1 degree", 0, 1), ("1 to 2 degrees", 1, 2), ("2 to 3 degrees", 2, 3.01)]
TURNS_MISALIGNED = [("6 to 7.5 degrees", 6, 7.5), ("7.5 to 9 degrees", 7.5, 9), ("9 to 12 degrees", 9, 12),
                    ("12 to 20 degrees", 12, 20), ("20 to 40 degrees", 20, 40.01)]
FILLS = [("55 to 65 %", 0.55, 0.65), ("65 to 75 %", 0.65, 0.75), ("75 to 85 %", 0.75, 0.85),
         ("85 % and more", 0.85, 0.93)]
FILLS_MISALIGNED = [("18 to 30 %", 0.18, 0.30), ("30 to 40 %", 0.30, 0.40), ("40 to 45 %", 0.40, 0.451)]
EDGES = [("2 to 4 %", 0.02, 0.04), ("4 to 8 %", 0.04, 0.08), ("8 % and more", 0.08, 1.0)]
EDGES_MISALIGNED = [("cut by the edge", 0.0, 0.02)]


class Found(NamedTuple):
    """A box in pixels: its class, its corners, and the confidence it was found with."""

    cls: int
    x0: float
    y0: float
    x1: float
    y1: float
    conf: float = 1.0

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)

    def overlap(self, other: Found) -> float:
        """The area the two boxes share."""
        width = min(self.x1, other.x1) - max(self.x0, other.x0)
        height = min(self.y1, other.y1) - max(self.y0, other.y0)
        return max(0.0, width) * max(0.0, height)

    def iou(self, other: Found) -> float:
        shared = self.overlap(other)
        return shared / (self.area + other.area - shared) if self.area + other.area - shared else 0.0

    def outside(self, outer: Found) -> float:
        """The share of this box that lies outside `outer`."""
        return 1 - self.overlap(outer) / self.area if self.area else 1.0


@dataclass
class Scene:
    """One scene of the validation part: what it shows, and how it was photographed."""

    name: str
    group: str
    truth: list[Found]
    rotation: float
    fill: float


@dataclass
class Judgement:
    """What the model makes of one scene at one confidence threshold."""

    scene: Scene
    verdict: int | None  # the class of its most confident matrix box
    confidence: float  # the confidence of that box, 0 when there is none
    boxes: list[Found]  # every box that counts at this threshold
    wrong: Counter = field(default_factory=Counter)  # each mistake the scene has, and how often


def load_scenes(set_dir: Path) -> list[Scene]:
    """The scenes of the validation part, from the files of a training set."""
    index = json.loads((set_dir / "index.json").read_text(encoding="utf-8"))
    groups = {entry["name"]: entry["group"] for entry in index}
    scenes = []
    for image in sorted((set_dir / "images/val").glob("*.jpg")):
        name = image.stem
        truth = []
        labels = set_dir / "labels/val" / f"{name}.txt"
        for line in labels.read_text(encoding="utf-8").splitlines():
            cls, cx, cy, w, h = line.split()
            cx, cy, w, h = (float(value) * IMAGE_SIZE for value in (cx, cy, w, h))
            truth.append(Found(int(cls), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        camera = json.loads((set_dir / "json" / f"{name}.json").read_text(encoding="utf-8"))["camera"]
        scenes.append(Scene(name, groups[name], truth, camera["rotation"], camera["fill"]))
    return scenes


def predict(model, folder: Path, imgsz: int, conf: float) -> dict[str, list[Found]]:
    """The boxes the model finds in every image of a folder, by scene name."""
    found = {}
    for result in model.predict(source=str(folder), imgsz=imgsz, conf=conf, verbose=False):
        found[Path(result.path).stem] = [
            Found(int(cls), *box, score) for box, cls, score in
            zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())
        ]
    return found


def judge(scene: Scene, found: list[Found], conf: float) -> Judgement:
    """Judge one scene from the boxes found in it, by the rules of the classes."""
    boxes = [box for box in found if box.conf >= conf]
    matrices = sorted((box for box in boxes if box.cls <= MISALIGNED_ID), key=lambda box: -box.conf)
    members = [box for box in boxes if box.cls in MEMBER_IDS]
    best = matrices[0] if matrices else None
    judgement = Judgement(scene, best.cls if best else None, best.conf if best else 0.0, boxes)
    wrong = judgement.wrong
    truth = next((box for box in scene.truth if box.cls in BRACKET_IDS), None)
    if scene.group == WELL_FRAMED:
        if judgement.verdict == MISALIGNED_ID:
            wrong["well-framed taken for misaligned"] += 1
        elif best is None:
            wrong["well-framed matrix not found"] += 1
        elif truth is not None:
            if best.cls != truth.cls:
                wrong["wrong bracket type"] += 1
            if best.iou(truth) < 0.5:
                wrong["matrix box misplaced"] += 1
        wrong["second matrix box"] += max(0, len(matrices) - 1)
        if judgement.verdict in BRACKET_IDS:
            wrong["member box outside its matrix"] += sum(box.outside(best) > OUTSIDE_SHARE for box in members)
        else:
            # Without a matrix box to be inside, every member box is outside.
            wrong["member box outside its matrix"] += len(members)
    elif scene.group == MISALIGNED:
        # A misaligned matrix gets one box for the whole of it, and no other box.
        if judgement.verdict in BRACKET_IDS:
            wrong["misaligned taken for well-framed"] += 1
        elif best is None:
            wrong["misaligned matrix not found"] += 1
        wrong["member boxes in a misaligned scene"] += len(members)
        wrong["several boxes in a misaligned scene"] += max(0, len(boxes) - 1)
    else:
        wrong["box in a scene without a matrix"] += len(boxes)
    return judgement


def mistake_tables(judged: dict[float, list[Judgement]]) -> list[str]:
    """The mistakes at every confidence threshold: scenes that have each, and boxes that should not be there."""
    total = Counter(judgement.scene.group for judgement in judged[CONFS[0]])
    header = "  %-40s %6s" % ("", "of") + "".join("%8.2f" % conf for conf in CONFS)
    scene_mistakes = [
        ("well-framed taken for misaligned", WELL_FRAMED, lambda j: j.verdict == MISALIGNED_ID),
        ("misaligned taken for well-framed", MISALIGNED, lambda j: j.verdict in BRACKET_IDS),
        ("well-framed matrix not found", WELL_FRAMED, lambda j: j.verdict is None),
        ("misaligned matrix not found", MISALIGNED, lambda j: j.verdict is None),
        ("wrong bracket type", WELL_FRAMED, lambda j: j.wrong["wrong bracket type"] > 0),
        ("matrix box misplaced", WELL_FRAMED, lambda j: j.wrong["matrix box misplaced"] > 0),
        ("a second matrix box", WELL_FRAMED, lambda j: j.wrong["second matrix box"] > 0),
        ("member box outside its matrix", WELL_FRAMED, lambda j: j.wrong["member box outside its matrix"] > 0),
        ("member boxes in a misaligned scene", MISALIGNED, lambda j: j.wrong["member boxes in a misaligned scene"] > 0),
        ("something in a scene without a matrix", NEGATIVE, lambda j: j.wrong["box in a scene without a matrix"] > 0),
    ]
    lines = [f"Scenes with each mistake, at three confidence thresholds. `of` is how many scenes there are of that kind."]
    lines.append(header)
    for name, group, has in scene_mistakes:
        lines.append("  %-40s %6d" % (name, total[group])
                     + "".join("%8d" % sum(judgement.scene.group == group and has(judgement)
                                          for judgement in judged[conf]) for conf in CONFS))
    lines += ["", "Boxes that should not be there, at the same thresholds:", header]
    for name in ("member box outside its matrix", "member boxes in a misaligned scene",
                 "box in a scene without a matrix", "second matrix box"):
        lines.append("  %-40s %6s" % (name, "")
                     + "".join("%8d" % sum(judgement.wrong[name] for judgement in judged[conf]) for conf in CONFS))
    return lines


def turn(scene: Scene) -> float:
    return abs(scene.rotation)


def fill(scene: Scene) -> float:
    return scene.fill


def edge_distance(scene: Scene) -> float:
    """How far the matrix stays from the frame edge, as a share of the side."""
    box = next((box for box in scene.truth if box.cls <= MISALIGNED_ID), None)
    if box is None:
        return 0.0
    return min(box.x0, box.y0, IMAGE_SIZE - box.x1, IMAGE_SIZE - box.y1) / IMAGE_SIZE


MEASURES = [
    ("Turn of the matrix", turn, TURNS, TURNS_MISALIGNED),
    ("How much of the frame the matrix fills", fill, FILLS, FILLS_MISALIGNED),
    ("Distance of the matrix from the frame edge", edge_distance, EDGES, EDGES_MISALIGNED),
]


def line_tables(judged: list[Judgement]) -> list[str]:
    """On both sides of the line between well-framed and misaligned: the scenes in every bin, and how many of them
    the detector takes for the other side, or does not find."""
    lines = [f"Where the line falls, at confidence {MAIN_CONF:.2f}. On both sides of it, bin by bin."]
    for title, measure, framed, misaligned in MEASURES:
        lines.append(f"  {title}:")
        for group, bins in ((WELL_FRAMED, framed), (MISALIGNED, misaligned)):
            for label, low, high in bins:
                scenes = [j for j in judged if j.scene.group == group and low <= measure(j.scene) < high]
                if scenes:
                    other = sum(j.verdict == MISALIGNED_ID if group == WELL_FRAMED else j.verdict in BRACKET_IDS
                                for j in scenes)
                    lines.append("    %-17s %-17s %4d scenes, %3d taken for the other side, %3d not found"
                                 % (GROUP_NAMES[group] + ",", label, len(scenes), other,
                                    sum(j.verdict is None for j in scenes)))
    return lines


def worst(judged: list[Judgement], count: int) -> list[Judgement]:
    """The scenes to look at first: those with the worst mistakes, there the most confident ones."""

    def key(judgement: Judgement) -> tuple:
        if judgement.scene.group == NEGATIVE:
            serious = bool(judgement.boxes)
        elif judgement.scene.group == MISALIGNED:
            serious = judgement.verdict != MISALIGNED_ID
        else:
            serious = judgement.verdict not in BRACKET_IDS
        return (0 if serious else 1 if sum(judgement.wrong.values()) else 2, -sum(judgement.wrong.values()),
                -max((box.conf for box in judgement.boxes), default=0.0))

    return sorted(judged, key=key)[:count]


def save_pictures(model, chosen: list[Judgement], set_dir: Path, imgsz: int, conf: float, out: Path) -> list[str]:
    """For the scenes given: the truth as the set drew it, next to the predictions of the model."""
    sources = [str(set_dir / "images/val" / f"{judgement.scene.name}.jpg") for judgement in chosen]
    names = []
    for number, result in enumerate(model.predict(source=sources, imgsz=imgsz, conf=conf, verbose=False), 1):
        picture = np.ascontiguousarray(result.plot())
        overlay = cv2.imread(str(set_dir / "overlays/val" / f"{Path(result.path).stem}.jpg"))
        if overlay is not None:
            picture = np.hstack([overlay, picture])
        names.append(f"worst_{number:02d}_{Path(result.path).stem}.jpg")
        cv2.imwrite(str(out / names[-1]), picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained matrix detector on the validation part of a set.")
    parser.add_argument("--weights", type=Path, required=True, help="a trained model, best.pt of a run")
    parser.add_argument("--data", type=Path, default=Path("data/generated/train_v0/dataset.yaml"),
                        help="the description file of the training set; its val part is used")
    parser.add_argument("--imgsz", type=int, default=416, help="the side of the image the detector was trained on")
    parser.add_argument("--out", type=Path, help="where to write; evaluation/ next to the weights by default")
    parser.add_argument("--worst", type=int, default=12, help="how many of the worst scenes to save as pictures")
    args = parser.parse_args(argv)

    from ultralytics import YOLO  # only the training environment has it

    set_dir = args.data.parent
    out = (args.out or args.weights.parent.parent / "evaluation").resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    # The standard validation, with its curves and confusion matrix, saved next to this report.
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, split="val", project=str(out.parent), name=out.name,
                        exist_ok=True)

    scenes = load_scenes(set_dir)
    found = predict(model, set_dir / "images/val", args.imgsz, min(CONFS))
    judged = {conf: [judge(scene, found[scene.name], conf) for scene in scenes] for conf in CONFS}
    main_judged = judged[MAIN_CONF]

    box = metrics.box
    lines = [f"Model: {args.weights}", f"Image size: {args.imgsz} px. Validation part: {len(scenes)} scenes.", ""]
    lines.append("Mean average precision, as Ultralytics computes it on the validation part:")
    lines.append("  overall: precision %.3f, recall %.3f, mAP50 %.3f, mAP75 %.3f, mAP50-95 %.3f"
                 % (box.mp, box.mr, box.map50, box.map75, box.map))
    lines.append("  %-20s %10s %8s %8s %10s %9s" % ("class", "precision", "recall", "mAP50", "mAP50-95", "true boxes"))
    for i, cls in enumerate(box.ap_class_index):
        precision, recall, ap50, ap = box.class_result(i)
        lines.append("  %-20s %10.3f %8.3f %8.3f %10.3f %9d"
                     % (CLASSES[cls], precision, recall, ap50, ap, metrics.nt_per_class[cls]))
    lines += [""] + mistake_tables(judged) + [""] + line_tables(main_judged) + [""]
    names = save_pictures(model, worst(main_judged, args.worst), set_dir, args.imgsz, MAIN_CONF, out)
    lines.append(f"The {len(names)} worst scenes, truth on the left and predictions at confidence {MAIN_CONF:.2f} "
                 "on the right:")
    lines += [f"  {name}" for name in names]
    report = "\n".join(lines)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    print(report)

    with open(out / "scenes.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene", "group", "turn", "fill", "distance from the edge", "verdict", "confidence", "mistakes"])
        for judgement in main_judged:
            writer.writerow([
                judgement.scene.name, GROUP_NAMES[judgement.scene.group], f"{turn(judgement.scene):.2f}",
                f"{fill(judgement.scene):.3f}", f"{edge_distance(judgement.scene):.4f}",
                CLASSES[judgement.verdict] if judgement.verdict is not None else "nothing", f"{judgement.confidence:.3f}",
                "; ".join(f"{name} x{count}" for name, count in judgement.wrong.items() if count),
            ])
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
