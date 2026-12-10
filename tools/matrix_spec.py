"""What a training scene contains, and how to draw one at random.

A scene is one training image: optionally a matrix, optionally unlabelled
distractors next to it, and the camera and paper settings it is seen through.
Rendering, composition and labelling all work from this model.
"""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

# Detection classes, in the order the model outputs them.
CLASSES = [
    "matrix_plain",
    "matrix_paren",
    "matrix_bracket",
    "matrix_bars",
    "matrix_double_bars",
    "misaligned_matrix",
    "vsep",
    "hsep",
    "int_member",
    "frac_member",
    "float_member",
    "other_member",
]
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

# Side of a generated image, in pixels. Twice the 416 px the detector sees.
IMAGE_SIZE = 832
# Font size in an image that has no matrix to set the scale, as a share of the side.
NO_MATRIX_EM = 0.06

# Framing. "Fill" is the share of the frame's side that the matrix spans.
# Nothing is sampled between the two ranges, so normal and misaligned never blur.
# Tilt is kept small because the detector gives upright boxes: at 8 degrees a
# matrix box is 16% larger than need be and cells one above the other overlap.
NORMAL_FILL = (0.55, 0.92)
NORMAL_ROTATION_DEG = 3.0
NORMAL_PERSPECTIVE = 0.04
MISALIGNED_FILL = (0.18, 0.45)
MISALIGNED_ROTATION_DEG = (6.0, 40.0)
MISALIGNED_PERSPECTIVE = (0.08, 0.18)
# The tilt of a misaligned matrix is drawn by a power law, so that it piles up
# just past the limit instead of spreading thin over the whole range: 30% of
# these matrices lie within 3 degrees of the limit, against 9% if drawn evenly.
MISALIGNED_TILT_POWER = 2.0
# A normal matrix stays this far from the frame edge.
EDGE_MARGIN = 0.02
# A matrix that is cut off lies over the frame edge by this share of its width.
CUT_OFF_OVERHANG = (0.03, 0.45)

# Camera blur, in pixels at IMAGE_SIZE. Defocus is the rare, strong case.
# other_content.py measures "unclear" blur against the defocus maximum.
CAMERA_BLUR_PX = (0.0, 1.2)
CAMERA_DEFOCUS_PX = (1.5, 3.0)

# Thickness of a separator's labelled box at the detector's input scale.
LINE_BOX_PX_AT_416 = 16.0


class Bracket(str, Enum):
    """How a matrix is delimited."""

    PLAIN = "plain"
    PAREN = "paren"
    BRACKET = "bracket"
    BARS = "bars"
    DOUBLE_BARS = "double_bars"


MATRIX_CLASS = {
    Bracket.PLAIN: "matrix_plain",
    Bracket.PAREN: "matrix_paren",
    Bracket.BRACKET: "matrix_bracket",
    Bracket.BARS: "matrix_bars",
    Bracket.DOUBLE_BARS: "matrix_double_bars",
}


@dataclass
class Cell:
    """One entry of a matrix. `latex` is what TeX typesets, `text` what it means."""

    latex: str
    text: str
    kind: str  # "int", "frac", "float" or "other"
    other: other_content.OtherKind | None = None
    unclear: other_content.UnclearStyle | None = None

    @property
    def class_name(self) -> str:
        return f"{self.kind}_member"


def int_cell(value: int) -> Cell:
    return Cell(str(value), str(value), "int")


def frac_cell(num: int, den: int, display: bool = True) -> Cell:
    """A stacked fraction.

    In display style the numerator and denominator have full size. In text
    style, which is what a LaTeX array gives unless asked otherwise, they are
    smaller. Both are found in real documents.
    """
    sign = "-" if num < 0 else ""
    command = "dfrac" if display else "frac"
    return Cell(f"{sign}\\{command}{{{abs(num)}}}{{{den}}}", f"{num}/{den}", "frac")


# A decimal number has at most this many digits before its point and after it,
# and at most this many in all.
FLOAT_WHOLE_DIGITS = 3
FLOAT_DECIMAL_DIGITS = 3
FLOAT_MAX_DIGITS = 5


def float_cell(whole: int, decimals: str, comma: bool = False) -> Cell:
    """A decimal number: float_cell(12, "5") is 12.5, and with comma=True it is 12,5.

    `decimals` is printed as given, so trailing zeros are kept.
    """
    digits = str(abs(whole))
    if not decimals.isascii() or not decimals.isdigit() or not 1 <= len(decimals) <= FLOAT_DECIMAL_DIGITS:
        raise ValueError(f"'{decimals}' is not one to three digits after the point")
    if len(digits) > FLOAT_WHOLE_DIGITS or len(digits) + len(decimals) > FLOAT_MAX_DIGITS:
        raise ValueError(f"{whole}.{decimals} has more digits than a decimal member may have")
    sign = "-" if whole < 0 else ""
    # Braces keep TeX from setting a comma as punctuation, with a space after it.
    point, shown = ("{,}", ",") if comma else (".", ".")
    return Cell(f"{sign}{digits}{point}{decimals}", f"{sign}{digits}{shown}{decimals}", "float")


@dataclass
class Matrix:
    bracket: Bracket
    rows: list[list[Cell]]
    vseps: list[int] = field(default_factory=list)  # rule between column k and k+1
    hseps: list[int] = field(default_factory=list)  # rule after row k
    hsep_gap: float = 0.0  # extra space around horizontal rules, in em
    row_gap: float = 0.0  # extra space between two rows, in em

    def __post_init__(self) -> None:
        width = len(self.rows[0])
        if any(len(row) != width for row in self.rows):
            raise ValueError("all rows must have the same number of cells")
        if any(not 0 <= k < self.ncols - 1 for k in self.vseps):
            raise ValueError("a vertical rule goes between two columns")
        if self.hseps and (min(self.hseps) < 0 or max(self.hseps) >= self.nrows - 1):
            raise ValueError("a horizontal rule goes between two rows")
        if self.row_gap < 0 or self.hsep_gap < 0:
            raise ValueError("space around rows cannot be negative")
        if self.bracket is Bracket.PLAIN and (self.nrows < 2 or self.ncols < 2):
            raise ValueError("a matrix without delimiters needs at least two rows and columns")
        if self.bracket in (Bracket.BARS, Bracket.DOUBLE_BARS) and self.vseps:
            raise ValueError("bar-delimited matrices carry no vertical rule")

    @property
    def nrows(self) -> int:
        return len(self.rows)

    @property
    def ncols(self) -> int:
        return len(self.rows[0])

    @property
    def has_fractions(self) -> bool:
        return any(cell.kind == "frac" for row in self.rows for cell in row)

    def cells(self):
        for r, row in enumerate(self.rows):
            for c, cell in enumerate(row):
                yield r, c, cell

    @property
    def class_name(self) -> str:
        return MATRIX_CLASS[self.bracket]


@dataclass
class Distractor:
    """Something near the matrix that must not be detected, such as a comma list."""

    latex: str
    text: str
    where: str = "below"  # "above", "below", "left" or "right"


@dataclass
class Camera:
    fill: float = 0.75
    rotation: float = 0.0  # degrees
    perspective: float = 0.0  # pull at one corner, as a share of the side
    offset: tuple[float, float] = (0.0, 0.0)  # matrix centre, as a share of the side
    cut_off: bool = False  # let the matrix run past the frame edge
    overhang: float | None = None  # when cut off: the share of the matrix outside the frame, if compose() places it
    blur: float = 0.0  # Gaussian blur, pixels
    motion: int = 0  # motion-blur kernel length, pixels; 0 for none
    noise: float = 0.0  # Gaussian noise, on a 0-255 scale
    brightness: float = 1.0
    contrast: float = 1.0
    gamma: float = 1.0
    cast: tuple[float, float, float] = (1.0, 1.0, 1.0)
    shadow: float = 0.0
    glare: float = 0.0
    jpeg_quality: int = 95
    paper: str = "white"
    ruling: str = "none"
    context_text: bool = True
    text_font: str = "times.ttf"


@dataclass
class Scene:
    name: str
    group: str
    font: str
    camera: Camera = field(default_factory=Camera)
    matrix: Matrix | None = None
    distractors: list[Distractor] = field(default_factory=list)
    misaligned: bool = False

    @property
    def has_matrix(self) -> bool:
        return self.matrix is not None


def is_misaligned(camera: Camera) -> bool:
    """True if any framing property falls in the misaligned range."""
    return (
        camera.cut_off
        or camera.fill <= MISALIGNED_FILL[1]
        or abs(camera.rotation) >= MISALIGNED_ROTATION_DEG[0]
        or camera.perspective >= MISALIGNED_PERSPECTIVE[0]
    )


# ---------------------------------------------------------------------------
# Random drawing, used for the full-size runs.
# ---------------------------------------------------------------------------

PAPER_WEIGHTS = {"white": 70, "cream": 15, "gray": 8, "yellow": 7}
RULING_WEIGHTS = {"none": 55, "ruled": 30, "grid": 15}
TEXT_FONTS = ("times.ttf", "arial.ttf", "georgia.ttf", "calibri.ttf", "cambria.ttc",
              "constan.ttf", "pala.ttf", "tahoma.ttf")


# Digits in a random integer, and in the whole part of a random decimal number:
# small numbers are the common ones.
INT_DIGIT_WEIGHTS = (50, 35, 15)
# Digits after the point of a random decimal number. Most have one or two.
DECIMAL_DIGIT_WEIGHTS = ((1, 45), (2, 35), (3, 20))


def random_int(rng: random.Random) -> Cell:
    digits = rng.choices((1, 2, 3), weights=INT_DIGIT_WEIGHTS)[0]
    value = rng.randint(0, 10**digits - 1)
    if rng.random() < 0.25:
        value = -value
    return int_cell(value)


def random_frac(rng: random.Random, display: bool = True) -> Cell:
    den = rng.choice((rng.randint(1, 9), rng.randint(10, 99)))
    num = rng.choice((rng.randint(0, 9), rng.randint(10, 99)))
    if rng.random() < 0.15:
        num = -num
    return frac_cell(num, den, display)


def random_float(rng: random.Random, comma: bool = False) -> Cell:
    """A decimal number inside the agreed limits: one to three digits after the
    point, at most three before it and at most five in all."""
    decimals = rng.choices(*zip(*DECIMAL_DIGIT_WEIGHTS))[0]
    # Three digits after the point leave room for only two before it.
    room = min(FLOAT_WHOLE_DIGITS, FLOAT_MAX_DIGITS - decimals)
    digits = rng.choices((1, 2, 3)[:room], weights=INT_DIGIT_WEIGHTS[:room])[0]
    whole = rng.randint(0, 10**digits - 1)
    if rng.random() < 0.25:
        whole = -whole
    return float_cell(whole, f"{rng.randint(0, 10**decimals - 1):0{decimals}d}", comma)


def random_numeric_cell(rng: random.Random, fraction_share: float, display: bool = True,
                        float_share: float = 0.0, comma: bool = False) -> Cell:
    """An integer, a fraction or a decimal number, in the proportions asked for."""
    draw = rng.random()
    if draw < float_share:
        return random_float(rng, comma)
    if draw < float_share + (1.0 - float_share) * fraction_share:
        return random_frac(rng, display)
    return random_int(rng)


def random_matrix(rng: random.Random) -> Matrix:
    """A matrix with the agreed shape, bracket and content mix."""
    from . import other_content  # imported here: it needs Cell from this module

    bracket = rng.choice(list(Bracket))
    shape = rng.random()
    if shape < 0.12 and bracket is not Bracket.PLAIN:
        nrows, ncols = 1, rng.randint(2, 6)
    elif shape < 0.24 and bracket is not Bracket.PLAIN:
        nrows, ncols = rng.randint(2, 6), 1
    else:
        nrows, ncols = rng.randint(2, 6), rng.randint(2, 6)

    with_other = rng.random() < 0.20
    other_share = rng.uniform(0.15, 1.0) if with_other else 0.0
    fraction_share = rng.choices((0.0, 0.4, 1.0), weights=(60, 30, 10))[0]
    # Decimal numbers are a minority: one matrix in seven has them.
    float_share = rng.choices((0.0, 0.4, 1.0), weights=(85, 10, 5))[0]
    # A document sets the look of its fractions once, not per entry, and writes
    # its decimal points one way: with a dot or with a comma.
    display = rng.random() < 0.5
    comma = rng.random() < 0.5

    def ordinary(rng: random.Random) -> Cell:
        return random_numeric_cell(rng, fraction_share, display, float_share, comma)

    # The unclear kinds start from an ordinary entry of the same matrix.
    rows = [[other_content.random_other(rng, ordinary) if rng.random() < other_share else ordinary(rng)
             for _ in range(ncols)] for _ in range(nrows)]

    vseps = []
    if bracket not in (Bracket.BARS, Bracket.DOUBLE_BARS) and ncols >= 2 and rng.random() < 0.30:
        vseps = rng.sample(range(ncols - 1), 1 if ncols < 5 or rng.random() < 0.7 else 2)
    hseps = [rng.randrange(nrows - 1)] if nrows >= 2 and rng.random() < 0.15 else []
    gap = rng.choice((0.0, 0.12, 0.25)) if hseps else 0.0
    # Full-size fractions make rows about 2 em tall, and LaTeX then sets one row
    # right on top of the next. Many documents leave it at that; others add
    # room between the rows. Small fractions fit in a normal row.
    if any(cell.kind == "frac" for row in rows for cell in row):
        if display:
            row_gap = 0.0 if rng.random() < 0.35 else rng.uniform(0.15, 0.7)
        else:
            row_gap = 0.0 if rng.random() < 0.6 else rng.uniform(0.1, 0.4)
    else:
        row_gap = rng.choice((0.0, 0.0, 0.0, 0.15, 0.3))
    return Matrix(bracket, rows, sorted(vseps), hseps, gap, row_gap)


def _normal_camera(rng: random.Random) -> Camera:
    return Camera(
        fill=rng.uniform(*NORMAL_FILL),
        rotation=rng.uniform(-NORMAL_ROTATION_DEG, NORMAL_ROTATION_DEG),
        perspective=rng.uniform(0.0, NORMAL_PERSPECTIVE),
        offset=(rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)),
    )


def _misaligned_camera(rng: random.Random) -> Camera:
    camera = _normal_camera(rng)
    reason = rng.choice(("far", "far", "rotation", "perspective", "cut_off"))
    if reason == "far":
        camera.fill = rng.uniform(*MISALIGNED_FILL)
    elif reason == "rotation":
        low, high = MISALIGNED_ROTATION_DEG
        camera.rotation = rng.choice((-1, 1)) * (low + (high - low) * rng.random() ** MISALIGNED_TILT_POWER)
    elif reason == "perspective":
        camera.perspective = rng.uniform(*MISALIGNED_PERSPECTIVE)
    else:
        camera.cut_off = True
        # Over a side edge, with this share of the matrix outside the photo. The
        # sign of the offset names the edge; compose() does the placing, as only
        # it knows how wide the matrix comes out.
        camera.overhang = rng.uniform(*CUT_OFF_OVERHANG)
        camera.offset = (rng.choice((-1, 1)) * 0.3, rng.uniform(-0.1, 0.1))
    return camera


def random_camera_degradation(rng: random.Random, camera: Camera) -> Camera:
    """Add the camera's look: light, colour, blur, noise, paper."""
    camera.brightness = rng.uniform(0.78, 1.15)
    camera.contrast = rng.uniform(0.85, 1.15)
    camera.gamma = rng.uniform(0.85, 1.2)
    camera.cast = (rng.uniform(0.95, 1.06), 1.0, rng.uniform(0.94, 1.06))
    camera.shadow = rng.uniform(0.0, 0.3)
    camera.glare = rng.choice((0.0, 0.0, 0.0, rng.uniform(0.1, 0.3)))
    camera.blur = rng.uniform(*CAMERA_BLUR_PX) if rng.random() < 0.6 else 0.0
    if rng.random() < 0.1:
        camera.blur = rng.uniform(*CAMERA_DEFOCUS_PX)
    camera.motion = rng.randint(5, 15) if rng.random() < 0.05 else 0
    camera.noise = rng.uniform(0.0, 8.0)
    camera.jpeg_quality = rng.randint(75, 100)
    camera.paper = rng.choices(list(PAPER_WEIGHTS), weights=list(PAPER_WEIGHTS.values()))[0]
    camera.ruling = rng.choices(list(RULING_WEIGHTS), weights=list(RULING_WEIGHTS.values()))[0]
    camera.context_text = rng.random() < 0.6
    camera.text_font = rng.choice(TEXT_FONTS)
    return camera


def random_scene(rng: random.Random, fonts: Sequence[str], name: str = "") -> Scene:
    """One random scene with the agreed proportions."""
    from . import other_content  # imported here: it needs Cell from this module

    kind = rng.choices(("matrix", "misaligned", "negative"), weights=(73, 12, 15))[0]
    camera = _misaligned_camera(rng) if kind == "misaligned" else _normal_camera(rng)
    scene = Scene(
        name=name,
        group={"matrix": "random", "misaligned": "random_misaligned", "negative": "random_negative"}[kind],
        font=rng.choice(list(fonts)),
        camera=random_camera_degradation(rng, camera),
        matrix=random_matrix(rng) if kind != "negative" else None,
        misaligned=kind == "misaligned",
    )
    if kind == "negative" or rng.random() < 0.40:
        scene.distractors.append(other_content.random_distractor(rng))
    return scene
