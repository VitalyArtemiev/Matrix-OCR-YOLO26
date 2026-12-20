"""Handwritten matrices: digits from MNIST, everything else drawn as pen strokes.

MNIST gives the digits. A dot, a comma, brackets, fraction lines and separator
rules are drawn as strokes of a round-nibbed pen that strays from the straight
line and has the thickness of the pen that wrote the digits: an MNIST digit
whose stroke is about as thick as the nib is picked, and what is left is taken
off or added along its outline. A minus sign is drawn the same way, or taken
from HASYv2 where it is installed, which holds real handwritten ones; `Pen.mark`
says which.

Everything here draws ink: grey images in which 0 is paper and 1 is solid ink.
One em is the height of a digit. The pen colour, the paper and the camera come
later, as they do for printed matrices.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
import sys
import tarfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .matrix_spec import Bracket, Matrix
from .other_content import Box

MNIST_FILES = (("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
               ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"))
HASY_ARCHIVE = "HASYv2.tar.bz2"
HASY_CACHE = "hasy-marks.npz"
# The HASYv2 classes used here, by the name the generator gives the mark.
HASY_CLASSES = {"minus": "-"}

# Where the middle of a minus sign, and the bar of a fraction, lie above the baseline, in em.
AXIS = 0.33
# How far above the baseline a dot sits, in em: it rests on the line.
DOT_RAISE = 0.02
# The digits of a small fraction, the kind LaTeX gives inside a matrix, as a share of full size.
SMALL_FRACTION = 0.75
# Strokes are drawn at this many times the resolution of the image they go into.
DETAIL = 3
# The thinnest and the thickest pen, in em. Most are fine: the thickness is drawn by a square law.
NIB_RANGE = (0.05, 0.195)
# The finest stroke of MNIST that still draws a solid digit, in em. A finer pen gets such a digit, thinned a little.
SOLID_STROKE = 0.065
# How far a stroke may be thinned along its outline, in pixels of the small image, before a digit is dropped instead.
MAX_THINNING = 0.7
_BRACKETS = {Bracket.PAREN: "paren", Bracket.BRACKET: "bracket", Bracket.BARS: "bars", Bracket.DOUBLE_BARS: "double"}


# ---------------------------------------------------------------------------
# The sources of the glyphs.
# ---------------------------------------------------------------------------

def _read_idx(path: Path) -> np.ndarray:
    """One of the IDX files MNIST comes in."""
    raw = gzip.decompress(path.read_bytes())
    shape = [int.from_bytes(raw[4 + 4 * i:8 + 4 * i], "big") for i in range(raw[3])]
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * raw[3]).reshape(shape)


def _strokes(images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How thick the stroke of every glyph is, as a share of the glyph's height, and the heights."""
    neighbourhood = np.ones((3, 3), np.uint8)
    widths = np.zeros(len(images), np.float32)
    heights = np.ones(len(images), np.float32)
    for index, image in enumerate(images):
        full = (image > 127).astype(np.uint8)
        rows = np.nonzero(full.any(axis=1))[0]
        if not len(rows):
            continue
        heights[index] = rows[-1] - rows[0] + 1
        reach = cv2.distanceTransform(full, cv2.DIST_L2, 5)
        middle = (reach >= cv2.dilate(reach, neighbourhood)) & (reach > 0.5)  # the line along the stroke
        if middle.any():
            # A stroke one pixel wide measures two: each of its pixels is one pixel from the paper.
            widths[index] = max(2.0 * float(reach[middle].mean()) - 1.0, 0.5) / heights[index]
    return widths, heights


@dataclass
class Digits:
    """The MNIST digits, white on black: the training part first, then the test part."""

    images: np.ndarray  # N x 28 x 28, grey
    labels: np.ndarray
    widths: np.ndarray  # the stroke of each image, as a share of the digit's height
    heights: np.ndarray  # the height of each digit, in pixels of its image
    train_count: int

    @classmethod
    def load(cls, folder: Path) -> Digits:
        """Read the four compressed files MNIST is distributed in, from `folder`."""
        images = [_read_idx(folder / name) for name, _ in MNIST_FILES]
        labels = [_read_idx(folder / name) for _, name in MNIST_FILES]
        if any(len(part) != len(names) for part, names in zip(images, labels)):
            raise RuntimeError(f"{folder} does not hold the four MNIST files")
        images = np.concatenate(images)
        widths, heights = _strokes(images)
        return cls(images, np.concatenate(labels), widths, heights, len(labels[0]))

    def pick(self, digit: int, rng: np.random.Generator, part: str = "train", nib: float | None = None) -> int:
        """The number of one image of `digit`, from the training part or from the test part.

        With `nib`, in em, an image is taken from among those whose stroke is
        about as thick as that, so that the digit needs little changing to
        match the pen.
        """
        first, last = (0, self.train_count) if part == "train" else (self.train_count, len(self.labels))
        where = np.flatnonzero(self.labels[first:last] == digit) + first
        if nib is not None and len(where) > 1:
            closest = np.argsort(np.abs(self.widths[where] - nib), kind="stable")
            where = where[closest[:max(1, len(where) // 8)]]
        return int(where[rng.integers(len(where))])

    def nib(self, rng: np.random.Generator) -> float:
        """The thickness of a pen, in em: mostly a fine one, sometimes a broad one."""
        return NIB_RANGE[0] + (NIB_RANGE[1] - NIB_RANGE[0]) * float(rng.random()) ** 2

    def __len__(self) -> int:
        return len(self.labels)


def read_hasy(archive: Path) -> dict[str, list[np.ndarray]]:
    """The marks HASYv2 holds, turned white on black like MNIST.

    The archive holds 168,000 small files. They are not unpacked: the marks
    used here are read in one pass over the archive and saved beside it.
    """
    cache = archive.parent / HASY_CACHE
    if cache.exists():
        with np.load(cache) as stored:
            return {name: list(stored[name]) for name in stored.files}
    labels: dict[str, str] = {}
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            if member.name == "hasy-data-labels.csv":
                rows = csv.reader(io.TextIOWrapper(tar.extractfile(member), encoding="utf-8"))
                labels = {row[0]: row[2] for row in rows}
    wanted = {latex: name for name, latex in HASY_CLASSES.items()}
    marks: dict[str, list[np.ndarray]] = {name: [] for name in HASY_CLASSES}
    with tarfile.open(archive, "r:bz2") as tar:
        for member in tar:
            name = wanted.get(labels.get(member.name))
            if name is None:
                continue
            image = cv2.imdecode(np.frombuffer(tar.extractfile(member).read(), np.uint8), cv2.IMREAD_GRAYSCALE)
            marks[name].append(255 - image)
    np.savez_compressed(cache, **{name: np.stack(images) for name, images in marks.items()})
    return marks


@dataclass
class Marks:
    """Everything a pen needs to write: the digit images and the HASYv2 marks, if any."""

    digits: Digits
    hasy: dict[str, list[np.ndarray]] | None = None

    @classmethod
    def load(cls, mnist: Path, hasy: Path | None = None) -> Marks:
        return cls(Digits.load(mnist), read_hasy(hasy) if hasy is not None else None)

    def pen(self, rng: np.random.Generator, mark: str = "stroke") -> Pen:
        return Pen.random(rng, self.digits.nib(rng), mark)


# ---------------------------------------------------------------------------
# Ink.
# ---------------------------------------------------------------------------

def outlined(image: np.ndarray, size: float, nib: float = 0.0, softness: float = 0.4,
             across: str = "height") -> np.ndarray:
    """A small glyph blown up to `size` pixels, with clean edges.

    The edge of the glyph is taken to be the line where its ink is half full.
    Its distance map, smoothed a little, is enlarged instead of the pixels, so
    the edge stays as sharp as it was and the steps of the small grid vanish.
    `nib` moves that edge outwards by so many pixels of the small image, which
    thickens the stroke; a negative value thins it. `softness` is the width of
    the edge. `across` says what `size` measures: the height of the glyph, or
    its longer side.
    """
    ink = image.astype(np.float32) / 255.0
    full = ink > 0.5 * max(float(ink.max()), 0.3)
    rows, columns = np.nonzero(full)
    if not len(rows):
        raise ValueError("the glyph is blank")
    top, bottom = max(int(rows.min()) - 3, 0), min(int(rows.max()) + 4, image.shape[0])
    left, right = max(int(columns.min()) - 3, 0), min(int(columns.max()) + 4, image.shape[1])
    signed = (cv2.distanceTransform(full.astype(np.uint8), cv2.DIST_L2, 5)
              - cv2.distanceTransform(1 - full.astype(np.uint8), cv2.DIST_L2, 5))[top:bottom, left:right]
    signed = cv2.GaussianBlur(signed, (0, 0), 0.7)
    height, width = int(rows.max() - rows.min() + 1), int(columns.max() - columns.min() + 1)
    span = height if across == "height" else max(height, width)
    scale = size / span
    shape = (max(round(signed.shape[1] * scale), 1), max(round(signed.shape[0] * scale), 1))
    field = cv2.resize(signed, shape, interpolation=cv2.INTER_CUBIC)
    return np.clip(0.5 + (field + nib) / softness, 0.0, 1.0)


def _along(points: np.ndarray, count: int) -> np.ndarray:
    """`count` points spread evenly along a polyline."""
    distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    return np.stack([np.interp(np.linspace(0, distance[-1], count), distance, points[:, axis])
                     for axis in (0, 1)], axis=1)


def _curve(start, first, second, end, count: int) -> np.ndarray:
    """Points along the cubic curve from `start` to `end`, pulled towards `first` and `second`."""
    t = np.linspace(0.0, 1.0, count)[:, None]
    start, first, second, end = (np.asarray(point, np.float32) for point in (start, first, second, end))
    return ((1 - t) ** 3 * start + 3 * (1 - t) ** 2 * t * first + 3 * (1 - t) * t ** 2 * second + t ** 3 * end)


def _bezier(start, control, end, count: int) -> np.ndarray:
    """Points along the quadratic curve through `start` and `end`, pulled towards `control`."""
    t = np.linspace(0.0, 1.0, count)[:, None]
    start, control, end = (np.asarray(point, np.float32) for point in (start, control, end))
    return (1 - t) ** 2 * start + 2 * (1 - t) * t * control + t ** 2 * end


def _rounded(points: np.ndarray, radius: float) -> np.ndarray:
    """A polyline with its corners rounded over about `radius` pixels, and its ends kept."""
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    fine = _along(points, max(int(math.ceil(length / 0.5)) + 4, 8))
    spread = radius / 0.5  # in points of the fine line, which lie 0.5 pixels apart
    reach = max(int(3 * spread), 1)
    axis = np.arange(-reach, reach + 1)
    kernel = np.exp(-axis ** 2 / (2.0 * spread ** 2))
    kernel /= kernel.sum()
    padded = np.pad(fine, ((reach, reach), (0, 0)), mode="edge")
    return np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in (0, 1)], axis=1)


def _wobbled(points: np.ndarray, nib: float, wobble: float, rng: np.random.Generator,
             corner: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The line a stroke follows, and how thick it is at each point.

    The line is distorted across its course by a slow wave of up to about
    `wobble` pixels, so that a long stroke bows and drifts the way a drawn one
    does; its ends may move a little too. `corner` rounds the corners of the
    line over so many pixels. The stroke is a little thicker in the middle than
    at its ends, which are rounded off.
    """
    points = np.asarray(points, np.float32)
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if corner > 0 and len(points) > 2:
        points = _rounded(points, corner)
    count = max(int(length / max(nib / 3.0, 0.75)) + 2, 4)
    centre = _along(points, count)
    u = np.linspace(0.0, 1.0, count)
    tangent = np.gradient(centre, axis=0)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-6)
    # Three half-waves, the slow ones the largest, each at a random phase: a bow, an S, a ripple.
    bow, sway, ripple = rng.normal(0.0, wobble, 3) * np.array([1.0, 0.6, 0.35])
    start, end = rng.normal(0.0, 0.5 * wobble, 2)
    phase = rng.uniform(0.0, 2 * math.pi, 2)
    across = (start * (1 - u) + end * u + bow * np.sin(math.pi * u)
              + sway * np.sin(2 * math.pi * u + phase[0]) + ripple * np.sin(3 * math.pi * u + phase[1]))
    centre = centre + normal * across[:, None]
    radius = nib / 2.0 * (1.0 + rng.uniform(-0.12, 0.12) * np.sin(math.pi * u))
    radius *= 0.7 + 0.3 * np.minimum(1.0, np.minimum(u, 1.0 - u) / 0.08)
    return centre, radius


def _trace(centre: np.ndarray, radius: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Rounds stamped along a line, at DETAIL times the resolution, thinned down to ink.

    Returns the ink and the top-left corner it starts at.
    """
    reach = float(radius.max()) + 1.0
    left, top = math.floor(centre[:, 0].min() - reach), math.floor(centre[:, 1].min() - reach)
    width = math.ceil(centre[:, 0].max() + reach) - left
    height = math.ceil(centre[:, 1].max() + reach) - top
    canvas = np.zeros((height * DETAIL, width * DETAIL), np.uint8)
    for (x, y), r in zip(centre, radius):
        cv2.circle(canvas, (int(round((x - left) * DETAIL)), int(round((y - top) * DETAIL))),
                   max(int(round(r * DETAIL)), 1), 255, -1, cv2.LINE_8)
    alpha = cv2.resize(canvas, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return cv2.GaussianBlur(alpha, (0, 0), 0.35), left, top


def stroke(points: np.ndarray, nib: float, rng: np.random.Generator, wobble: float,
           corner: float = 0.0) -> np.ndarray:
    """Ink of one pen stroke through `points`, in pixels."""
    alpha, _, _ = _trace(*_wobbled(points, nib, wobble, rng, corner))
    return _tight(alpha)[0]


def _tight(alpha: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Ink cut down to its marks, and the column and row that cut starts at."""
    rows, columns = np.nonzero(alpha > 0.02)
    return alpha[rows.min():rows.max() + 1, columns.min():columns.max() + 1], int(columns.min()), int(rows.min())


def _stamp(canvas: np.ndarray, alpha: np.ndarray, x: float, y: float) -> tuple[int, int]:
    """Lay ink down on ink or on paper: x, y is where the top-left corner of `alpha` goes.

    Returns the corner the ink was laid at, on the pixels.
    """
    x0, y0 = int(round(x)), int(round(y))
    height, width = alpha.shape
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + width, canvas.shape[1]), min(y0 + height, canvas.shape[0])
    if sx1 <= sx0 or sy1 <= sy0 or sx0 > x0 or sy0 > y0:
        raise ValueError("the ink falls outside its canvas")
    region = canvas[sy0:sy1, sx0:sx1]
    region += alpha[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] * (1.0 - region)
    return x0, y0


def _turned(alpha: np.ndarray, degrees: float) -> np.ndarray:
    """Ink turned about its middle."""
    height, width = alpha.shape
    side = int(math.ceil(math.hypot(height, width))) + 2
    canvas = np.zeros((side, side), np.float32)
    _stamp(canvas, alpha, (side - width) / 2, (side - height) / 2)
    turn = cv2.getRotationMatrix2D((side / 2, side / 2), degrees, 1.0)
    return _tight(cv2.warpAffine(canvas, turn, (side, side), flags=cv2.INTER_LINEAR, borderValue=0.0))[0]


# ---------------------------------------------------------------------------
# The pen and its marks.
# ---------------------------------------------------------------------------

@dataclass
class Pen:
    """How one hand writes, in em (the height of a digit).

    `nib` is the thickness of a stroke, `gap` the space between the marks of
    one number, `wobble` how unsteady the hand is, from which every stroke
    takes its own slow wave, and `lean` how much a digit may be turned. `mark`
    is where a minus sign comes from: "stroke" draws it, "hasy" takes it from
    HASYv2.
    """

    nib: float
    gap: float
    wobble: float
    lean: float
    mark: str = "stroke"

    @classmethod
    def random(cls, rng: np.random.Generator, nib: float, mark: str = "stroke") -> Pen:
        return cls(nib=nib, gap=float(rng.uniform(0.05, 0.12)), wobble=float(rng.uniform(0.006, 0.025)),
                   lean=float(rng.uniform(1.0, 5.0)), mark=mark)


@dataclass
class Ink:
    """What a number or a fraction came to as ink.

    `axis` is the row the middle of a minus sign would be on, where the bar of
    a fraction lies: what is written in one row is set on it.
    """

    alpha: np.ndarray
    axis: float

    @property
    def width(self) -> int:
        return self.alpha.shape[1]

    @property
    def height(self) -> int:
        return self.alpha.shape[0]


def digit(marks: Marks, value: int, em: float, pen: Pen, rng: np.random.Generator, part: str = "train") -> np.ndarray:
    """One digit, `em` pixels high, written with the pen.

    It is an MNIST digit whose stroke is about as thick as the nib to begin
    with; what is left is taken off, or added, along its outline. Then it is a
    little turned and stretched.
    """
    index = marks.digits.pick(value, rng, part, max(pen.nib, SOLID_STROKE))
    height, natural = float(marks.digits.heights[index]), float(marks.digits.widths[index])
    thick = natural * height  # the stroke of this digit, in pixels of its image
    change = min((pen.nib - natural) * height / 2, 0.5 * thick)
    change = max(change, -0.4 * thick, -MAX_THINNING)  # never take off more of a stroke than leaves a line
    image = marks.digits.images[index]
    alpha = outlined(image, em, nib=change)
    if change < 0 and float((alpha > 0.5).sum()) < 0.3 * float((outlined(image, em) > 0.5).sum()):
        alpha = outlined(image, em)  # a faint digit would have been rubbed out: leave it as it is
    alpha = _turned(alpha, float(rng.uniform(-pen.lean, pen.lean)))
    return cv2.resize(alpha, None, fx=float(rng.uniform(0.95, 1.05)), fy=float(rng.uniform(0.95, 1.05)),
                      interpolation=cv2.INTER_LINEAR)


def minus(marks: Marks, em: float, pen: Pen, rng: np.random.Generator) -> np.ndarray:
    """A minus sign: about 0.4 em long, a little sloped."""
    length = float(rng.uniform(0.3, 0.46)) * em
    images = marks.hasy.get("minus") if pen.mark == "hasy" and marks.hasy else None
    if images:
        # A HASYv2 minus is as long as its image, 32 pixels, and two to five
        # pixels thick. It is shrunk to its length and brought to the nib.
        image = images[int(rng.integers(len(images)))]
        ink = image.astype(np.float32) / 255.0
        natural = float((ink > 0.5 * ink.max()).sum()) / image.shape[1]
        scale = length / image.shape[1]
        return outlined(image, length, nib=(pen.nib * em - natural * scale) / 2 / scale, softness=0.45, across="length")
    slope = math.tan(math.radians(float(rng.uniform(-3.0, 3.0))))
    return stroke(np.array([[0.0, 0.0], [length, length * slope]]),
                  pen.nib * em * float(rng.uniform(0.85, 1.1)), rng, pen.wobble * em * float(rng.uniform(0.5, 1.2)))


def dot(em: float, pen: Pen, rng: np.random.Generator) -> np.ndarray:
    """A decimal point: a blob about as wide as the stroke of the pen."""
    radius = pen.nib * em * float(rng.uniform(0.55, 0.95))
    centre = np.array([[radius, radius], [radius * 1.02, radius * 1.02]])
    alpha, _, _ = _trace(centre, np.array([radius, radius * float(rng.uniform(0.85, 1.15))]))
    return _tight(alpha)[0]


def comma(em: float, pen: Pen, rng: np.random.Generator) -> np.ndarray:
    """A comma: a short stroke that starts just above the baseline and tails away below it."""
    points = _bezier((0.03 * em, -0.1 * em), (0.04 * em, 0.08 * em), (-0.06 * em, 0.18 * em), 12)
    return stroke(points, pen.nib * em, rng, 0.3 * pen.wobble * em)


def number(marks: Marks, text: str, em: float, pen: Pen, rng: np.random.Generator, part: str = "train") -> Ink:
    """A number such as "-12", "3.14" or "12,5", written by hand.

    Every digit is a little turned and set a little off the baseline, and the
    gaps between the marks vary by a few per cent.
    """
    canvas = np.zeros((int(2.8 * em), int((len(text) + 2) * 1.4 * em)), np.float32)
    baseline, x = 1.8 * em, 0.6 * em
    for char in text:
        gap = pen.gap * em * float(rng.uniform(0.95, 1.05))
        if char == "-":
            alpha = minus(marks, em, pen, rng)
            _stamp(canvas, alpha, x, baseline - AXIS * em - alpha.shape[0] / 2)
        elif char == ".":
            alpha = dot(em, pen, rng)
            _stamp(canvas, alpha, x, baseline - alpha.shape[0] + DOT_RAISE * em)
            gap *= 0.4
        elif char == ",":
            alpha = comma(em, pen, rng)
            _stamp(canvas, alpha, x, baseline - 0.12 * em)
            gap *= 0.4
        elif char.isdigit():
            alpha = digit(marks, int(char), em, pen, rng, part)
            _stamp(canvas, alpha, x, baseline - alpha.shape[0] + float(rng.uniform(-0.03, 0.03)) * em)
        else:
            raise ValueError(f"'{char}' is not written by hand here")
        x += alpha.shape[1] + gap
    alpha, _, top = _tight(canvas)
    return Ink(alpha, baseline - top - AXIS * em)


def fraction(marks: Marks, numerator: str, denominator: str, em: float, pen: Pen, rng: np.random.Generator,
             scale: float = 1.0, part: str = "train") -> Ink:
    """A stacked fraction: a number, a sloping line, and a number under it.

    The numbers are `scale` times the height of an ordinary digit.
    """
    top, bottom = (number(marks, text, em * scale, pen, rng, part) for text in (numerator, denominator))
    size = em * scale
    room = float(rng.uniform(0.2, 0.32)) * size
    length = max(top.width, bottom.width) + 2 * float(rng.uniform(0.05, 0.25)) * size
    slope = math.tan(math.radians(float(rng.uniform(-2.5, 2.5))))
    bar = stroke(np.array([[0.0, 0.0], [length, length * slope]]), pen.nib * size, rng,
                 pen.wobble * size * float(rng.uniform(1.0, 2.0)))
    width = int(math.ceil(max(length, top.width, bottom.width)))
    thick = bar.shape[0]
    canvas = np.zeros((top.height + thick + bottom.height + int(2 * room) + 4, width + 4), np.float32)
    axis = top.height + room + thick / 2 + 2
    _stamp(canvas, top.alpha, 2 + (width - top.width) / 2, axis - room - thick / 2 - top.height)
    _stamp(canvas, bar, 2, axis - thick / 2)
    _stamp(canvas, bottom.alpha, 2 + (width - bottom.width) / 2, axis + room + thick / 2)
    alpha, _, crop = _tight(canvas)
    return Ink(alpha, axis - crop)


def listed(marks: Marks, texts: list[str], em: float, pen: Pen, rng: np.random.Generator,
           part: str = "train", commas: bool = True) -> Ink:
    """Numbers in a row, as they are written on a page that holds no matrix.

    With `commas` they are separated by commas and room on each side of one;
    without, by a wide space. What is in the row is set on one line.
    """
    items = [number(marks, text, em, pen, rng, part) for text in texts]
    between = [comma(em, pen, rng) for _ in items[1:]]
    gap = pen.gap * em * (3.0 if commas else 5.0)
    width = sum(item.width for item in items)
    width += sum(mark.shape[1] for mark in between) + 2 * gap * len(between) if commas else gap * (len(items) - 1)
    axis = em / 2 + max(item.axis for item in items)
    below = max(item.height - item.axis for item in items)
    canvas = np.zeros((math.ceil(axis + below + em), math.ceil(width + 2 * em)), np.float32)
    x = em
    for index, item in enumerate(items):
        _stamp(canvas, item.alpha, x, axis - item.axis)
        x += item.width
        if index < len(items) - 1:
            if commas:
                x += gap
                _stamp(canvas, between[index], x, axis + (AXIS - 0.12) * em)
                x += between[index].shape[1] + gap
            else:
                x += gap
    alpha, _, crop = _tight(canvas)
    return Ink(alpha, axis - crop)


def stacked(marks: Marks, texts: list[str], em: float, pen: Pen, rng: np.random.Generator,
            part: str = "train") -> Ink:
    """Numbers in a column, one under another, as on a page that holds no matrix."""
    items = [number(marks, text, em, pen, rng, part) for text in texts]
    room = 0.7 * em
    width = max(item.width for item in items)
    height = sum(item.height for item in items) + room * (len(items) - 1)
    canvas = np.zeros((math.ceil(height + em), math.ceil(width + 2 * em)), np.float32)
    y = em / 2
    for item in items:
        _stamp(canvas, item.alpha, em + (width - item.width) / 2, y)
        y += item.height + room
    alpha, _, crop = _tight(canvas)
    return Ink(alpha, em / 2 + items[0].axis - crop)


def _written(cell, marks: Marks, em: float, pen: Pen, rng: np.random.Generator, part: str) -> Ink:
    """One entry of a matrix as handwriting: a number, or a stacked fraction."""
    if cell.kind == "frac":
        numerator, denominator = cell.text.split("/")
        return fraction(marks, numerator, denominator, em, pen, rng,
                        1.0 if r"\dfrac" in cell.latex else SMALL_FRACTION, part)
    if cell.kind in ("int", "float"):
        return number(marks, cell.text, em, pen, rng, part)
    raise ValueError(f"an entry of the kind '{cell.kind}' is not written by hand here")


# ---------------------------------------------------------------------------
# Lines around and between the cells.
# ---------------------------------------------------------------------------

def _wave(pen: Pen, rng: np.random.Generator, em: float) -> float:
    """How far a long line sways across its course: a bracket's is several times the hand's unsteadiness."""
    return pen.wobble * em * float(rng.uniform(1.5, 4.0))


def bracket(kind: str, height: float, pen: Pen, rng: np.random.Generator, em: float,
            closing: bool) -> tuple[np.ndarray, float, float]:
    """One delimiter of a matrix `height` pixels tall: ( ) [ ] | ‖ .

    `kind` is "paren", "bracket", "bars" or "double". No two come out alike:
    the tips, the ticks and the ends of a delimiter pass the cells by their own
    distances, its two halves need not match, every line sways across its
    course, and the two lines of a double bar are drawn one after the other,
    each its own. Returns the ink and, within it, the point to set beside the
    cells: the column of the tips of a parenthesis, of the line of a square
    bracket or of a bar, of the inner line of a double bar; and the row where
    the top of the cells lies.
    """
    nib = pen.nib * em * float(rng.uniform(0.85, 1.05))
    wobble = _wave(pen, rng, em)
    top, bottom = -float(rng.uniform(0.0, 0.45)) * em, height + float(rng.uniform(0.0, 0.45)) * em

    if kind == "paren":
        # Each tip stands off the middle by its own distance, and the curve turns where it wants to: near a tip,
        # which leaves a straight stretch in the middle, or halfway down, which gives a round arc.
        span = bottom - top
        near, far = (float(rng.uniform(0.15, 0.5)) * em for _ in range(2))
        bulge_near, bulge_far = (float(rng.uniform(0.25, 0.65)) * em for _ in range(2))
        turn_near, turn_far = (float(rng.uniform(0.12, 0.5)) for _ in range(2))
        points = _curve((near, top), (near - bulge_near, top + turn_near * span),
                        (far - bulge_far, bottom - turn_far * span), (far, bottom), 40)
        centre, radius = _wobbled(points, nib, wobble, rng)
        if closing:
            centre[:, 0] *= -1
        alpha, _, upper = _trace(centre, radius)
        alpha, _, row = _tight(alpha)
        return alpha, float(alpha.shape[1] if not closing else 0), float(-(upper + row))

    if kind == "bracket":
        tick_top, tick_bottom = (float(rng.uniform(0.12, 0.45)) * em for _ in range(2))
        drift = float(rng.uniform(-0.12, 0.12)) * em  # how far its foot stands from its head
        points = np.array([[tick_top, top], [0.0, top], [drift, bottom], [drift + tick_bottom, bottom]], np.float32)
        if closing:
            points[:, 0] *= -1
        centre, radius = _wobbled(points, nib, wobble, rng, corner=float(rng.uniform(0.0, 0.2)) * em)
        alpha, left, upper = _trace(centre, radius)
        alpha, column, row = _tight(alpha)
        return alpha, float(-left - column), float(-(upper + row))

    # A bar, or two drawn one after the other, a nib's width and more apart.
    lines = []
    drifts: list[float] = []
    count = 2 if kind == "double" else 1
    gap = nib + float(rng.uniform(0.08, 0.22)) * em if count == 2 else 0.0
    bend = float(rng.normal(0.0, 0.05)) * em if count == 2 else 0.0  # the way both lines bend in the middle
    for line in range(count):
        above, below = (float(rng.uniform(-0.05, 0.45)) * em for _ in range(2))  # how far each end passes the cells
        drift = float(rng.uniform(-0.12, 0.12)) * em
        if line:
            drift = drifts[0] + float(rng.uniform(-0.6, 0.6)) * gap  # the second follows the first, at its own distance
        drifts.append(drift)
        points = np.array([[line * gap, -above], [line * gap + drift / 2 + bend, height / 2],
                           [line * gap + drift, height + below]], np.float32)
        # Each line of a double bar sways on its own, but less: they are meant to stay a pair.
        centre, radius = _wobbled(points, nib * float(rng.uniform(0.9, 1.05)), wobble if count == 1 else 0.5 * wobble, rng)
        alpha, left, upper = _trace(centre, radius)
        lines.append((alpha, left, upper, float(centre[:, 0].mean())))
    origin = (min(left for _, left, _, _ in lines), min(upper for _, _, upper, _ in lines))
    canvas = np.zeros((max(alpha.shape[0] + upper for alpha, _, upper, _ in lines) - origin[1],
                       max(alpha.shape[1] + left for alpha, left, _, _ in lines) - origin[0]), np.float32)
    for alpha, left, upper, _ in lines:
        _stamp(canvas, alpha, left - origin[0], upper - origin[1])
    alpha, column, row = _tight(canvas)
    inner = lines[0 if closing else -1][3]  # the line nearer to the cells
    return alpha, float(inner - origin[0] - column), float(-origin[1] - row)


def rule(length: float, vertical: bool, pen: Pen, rng: np.random.Generator, em: float) -> np.ndarray:
    """A separator rule between two columns or two rows of a matrix.

    It runs `length` pixels along them, and a little further; it is never quite straight.
    """
    beyond = float(rng.uniform(0.0, 0.2)) * em
    slant = math.tan(math.radians(float(rng.uniform(-2.0, 2.0))))
    points = np.array([[-beyond, -beyond * slant], [length + beyond, (length + beyond) * slant]], np.float32)
    if vertical:
        points = points[:, ::-1]
    return stroke(points, pen.nib * em * float(rng.uniform(0.9, 1.15)), rng, _wave(pen, rng, em))


# ---------------------------------------------------------------------------
# A whole matrix.
# ---------------------------------------------------------------------------

@dataclass
class Handwriting:
    """A matrix written by hand: its ink, and where every part of it is, in pixels of the ink.

    `columns` holds the left edge of every column of cells and the right edge
    of the last one, `rows` the top edge of every row and the bottom edge of
    the last one. On squared paper they fall on its lines, or halfway between.
    """

    ink: np.ndarray
    members: dict[tuple[int, int], Box]
    vrules: list[Box]
    hrules: list[Box]
    columns: list[float]
    rows: list[float]
    em_px: float

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the ink."""
        return self.ink.shape[1], self.ink.shape[0]


def typeset(matrix: Matrix, marks: Marks, em: float, pen: Pen, rng: np.random.Generator, part: str = "train",
            square: float | None = None, pad_x: float = 0.5, pad_y: float = 0.6, rule_gap: float = 0.7) -> Handwriting:
    """Write a matrix by hand, `em` pixels to the height of a digit.

    Columns are as wide as their widest number needs, rows as high as their
    tallest, and what each holds is set on one line in the middle. `square` is
    the side of a square of squared paper, in pixels: given, every column is a
    whole number of half-squares wide and every row a whole number of
    half-squares high, so that the numbers sit in the squares. `pad_x`, `pad_y`
    and `rule_gap` are the room around a number and around a rule, in em.
    """
    inks = [[_written(cell, marks, em, pen, rng, part) for cell in row] for row in matrix.rows]
    nrows, ncols = matrix.nrows, matrix.ncols
    widths = [max(inks[r][c].width for r in range(nrows)) for c in range(ncols)]
    tops = [max(inks[r][c].axis for c in range(ncols)) for r in range(nrows)]
    bottoms = [max(inks[r][c].height - inks[r][c].axis for c in range(ncols)) for r in range(nrows)]

    def room(need: float) -> float:
        """The space a column, a row or a rule takes: what it needs, or a whole number of half-squares.

        Half-squares, not squares, keep two-digit numbers from taking a square and a half each.
        """
        return need if square is None else max(need, square / 2 * math.ceil(need / (square / 2) - 0.02))

    columns = [room(w + pad_x * em) for w in widths]
    rows = [room(a + b + pad_y * em) for a, b in zip(tops, bottoms)]
    between = room(rule_gap * em) if matrix.vseps or matrix.hseps else 0.0
    xs, x = [], 0.0
    for c in range(ncols):
        xs.append(x)
        x += columns[c] + (between if c in matrix.vseps else 0.0)
    ys, y = [], 0.0
    for r in range(nrows):
        ys.append(y)
        y += rows[r] + (between if r in matrix.hseps else 0.0)
    width, height = x, y

    kind = _BRACKETS.get(matrix.bracket)
    margin = math.ceil(1.2 * em)
    left = bracket(kind, height, pen, rng, em, closing=False) if kind else None
    right = bracket(kind, height, pen, rng, em, closing=True) if kind else None
    stand = float(rng.uniform(0.05, 0.3)) * em if kind else 0.0  # how far a delimiter stands from the cells
    cells_left = margin + (left[1] + stand if left else 0.0)
    total = cells_left + width + (stand + right[0].shape[1] - right[1] if right else 0.0) + margin
    canvas = np.zeros((math.ceil(height + 2 * margin), math.ceil(total)), np.float32)

    members: dict[tuple[int, int], Box] = {}
    for r in range(nrows):
        for c in range(ncols):
            ink = inks[r][c]
            x0, y0 = _stamp(canvas, ink.alpha,
                            cells_left + xs[c] + (columns[c] - ink.width) / 2,
                            margin + ys[r] + (rows[r] - tops[r] - bottoms[r]) / 2 + tops[r] - ink.axis)
            members[(r, c)] = (x0, y0, x0 + ink.width, y0 + ink.height)
    vrules, hrules = [], []
    for c in matrix.vseps:  # a rule lies in the middle of the gap it makes, and of the cells beside it
        alpha = rule(height, True, pen, rng, em)
        x0, y0 = _stamp(canvas, alpha, cells_left + xs[c] + columns[c] + (between - alpha.shape[1]) / 2,
                        margin + (height - alpha.shape[0]) / 2)
        vrules.append((x0, y0, x0 + alpha.shape[1], y0 + alpha.shape[0]))
    for r in matrix.hseps:
        alpha = rule(width, False, pen, rng, em)
        x0, y0 = _stamp(canvas, alpha, cells_left + (width - alpha.shape[1]) / 2,
                        margin + ys[r] + rows[r] + (between - alpha.shape[0]) / 2)
        hrules.append((x0, y0, x0 + alpha.shape[1], y0 + alpha.shape[0]))
    if left and right:
        _stamp(canvas, left[0], cells_left - stand - left[1], margin - left[2])
        _stamp(canvas, right[0], cells_left + width + stand - right[1], margin - right[2])

    ink, column, row = _tight(canvas)

    def place(box: Box) -> Box:
        return box[0] - column, box[1] - row, box[2] - column, box[3] - row

    return Handwriting(
        ink=ink,
        members={cell: place(box) for cell, box in members.items()},
        vrules=[place(box) for box in vrules],
        hrules=[place(box) for box in hrules],
        columns=[cells_left + value - column for value in xs + [width]],
        rows=[margin + value - row for value in ys + [height]],
        em_px=em,
    )


# ---------------------------------------------------------------------------
# Getting MNIST.
# ---------------------------------------------------------------------------

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
DEFAULT_MNIST = Path("data/downloads/mnist")


def fetch_mnist(folder: Path, report=print) -> None:
    """Download the four MNIST files into the new folder `folder`, each checked against its published checksum."""
    import hashlib
    import urllib.request

    if folder.exists() and any(folder.iterdir()):
        raise RuntimeError(f"{folder} is not empty. Remove it first, so that nothing stale is left behind.")
    folder.mkdir(parents=True, exist_ok=True)
    for name, checksum in MNIST_MD5.items():
        report(f"Fetching {name} ...")
        with urllib.request.urlopen(MNIST_URL + name, timeout=120) as response:
            data = response.read()
        if hashlib.md5(data).hexdigest() != checksum:
            raise RuntimeError(f"{name} does not match its published checksum, so it was not kept.")
        (folder / name).write_bytes(data)
    report(f"MNIST is in {folder}.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch MNIST for the generator of handwritten matrices.")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="download MNIST into a new folder and check it")
    fetch.add_argument("--mnist", type=Path, default=DEFAULT_MNIST, help="the folder to put its four files in")
    args = parser.parse_args(argv)
    try:
        fetch_mnist(args.mnist)
    except (RuntimeError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
