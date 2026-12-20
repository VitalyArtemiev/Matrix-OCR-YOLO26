"""Handwritten matrices on paper, as a phone photographs them.

This does for handwriting what compose.py, corpus.py and the sampler in
matrix_spec.py do for printed matrices: it says what a scene holds, how one is
drawn at random, which fixed scenes cover everything, and how a scene becomes
the image the detector sees. The writing itself is in handwriting.py; here it
gets a pen colour, paper, and the camera the printed scenes are seen through.
"""
from __future__ import annotations

import math
import random
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from .compose import (
    MARGIN_COLOR, PAPERS, RULE_COLOR, WORLD_SCALE, Example, Instance, _keep_visible, _pad_line, _scale_box,
    clip_box, degrade, fit_to_frame, homography, map_box, sheet_magnification, sheet_paper,
)
from .handwriting import Handwriting, Marks, Pen, _stamp, _tight, bracket, listed, stacked, typeset
from .matrix_spec import (
    CLASS_ID, IMAGE_SIZE, LINE_BOX_PX_AT_416, Bracket, Camera, Matrix, _misaligned_camera, _normal_camera,
    float_cell, frac_cell, int_cell, is_misaligned, random_camera_degradation, random_int, random_numeric_cell,
)
from .other_content import Box

# The page is drawn at this many times the resolution of the sheet the camera
# looks at, so that digits enlarged many times over stay sharp.
DETAIL = 2
# A page is first written at this many pixels to a digit, to measure it, and
# then at the size the framing asks for.
FIRST_EM = 40.0
# A digit is this much smaller than a square of squared paper.
SQUARE_PER_EM = (1.25, 1.6)

# The pens, and how many pages out of a hundred are written with each.
PEN_WEIGHTS = {"blue": 40, "black": 30, "pencil": 20, "green": 5, "red": 5}
# The ink of each pen, in RGB from 0 to 1, and how solidly it goes down.
INKS = {
    "blue": ((0.09, 0.26, 0.64), 1.0),
    "black": ((0.08, 0.08, 0.10), 1.0),
    "pencil": ((0.31, 0.31, 0.33), 0.78),
    "green": ((0.04, 0.36, 0.20), 1.0),
    "red": ((0.70, 0.09, 0.12), 1.0),
}
# The paper, and how many pages out of a hundred are written on each.
PAPER_WEIGHTS = {"grid-blue": 40, "grid-grey": 40, "ruled": 10, "plain": 10}
# The colour of the lines of squared paper, and the name each paper goes by in the record of a scene.
LINES = {"grid-blue": (0.62, 0.76, 0.91), "grid-grey": (0.77, 0.77, 0.79)}
RULING = {"grid-blue": "grid", "grid-grey": "grid", "ruled": "ruled", "plain": "none"}
# How many pages out of a hundred hold each kind of scene, as for printed matrices.
KINDS = (("matrix", 73), ("misaligned", 12), ("negative", 15))
GROUPS = {"matrix": "random", "misaligned": "random_misaligned", "negative": "random_negative"}
NAMES = {group: kind for kind, group in GROUPS.items()}
LOOK = {Bracket.PAREN: "paren", Bracket.BRACKET: "bracket", Bracket.BARS: "bars", Bracket.DOUBLE_BARS: "double"}


# ---------------------------------------------------------------------------
# Scenes.
# ---------------------------------------------------------------------------

@dataclass
class Listing:
    """Numbers on a page that holds no matrix.

    With `commas` they are a list inside `bracket`, which is not a matrix.
    Without a bracket they are bare numbers, in a row or, with `column`, one
    under another.
    """

    texts: list[str]
    commas: bool = True
    bracket: Bracket | None = Bracket.PAREN
    column: bool = False


@dataclass
class HandScene:
    """One handwritten page, and how the phone sees it.

    It stands in for a printed scene wherever a dataset is built: it has a
    name, a group, what it holds and its camera, and `font` says what wrote it.
    `pen` and `ruling` name a pen and a paper, `seated` says whether the
    numbers are set in the squares of the paper, and `part` is the part of
    MNIST the digits come from. `nib` fixes the thickness of the pen, in em,
    where a page needs a particular one. `details` is what its record says
    beyond what every record says.
    """

    name: str
    group: str
    matrix: Matrix | None
    camera: Camera = field(default_factory=Camera)
    misaligned: bool = False
    listing: Listing | None = None
    pen: str = "blue"
    ruling: str = "grid-blue"
    seated: bool = True
    part: str = "train"
    nib: float | None = None
    details: dict = field(default_factory=dict)
    distractors: list = field(default_factory=list)  # nothing is printed on the page

    @property
    def font(self) -> str:
        """What wrote the page, as its record and the index of a set say."""
        return f"{self.pen} pen"


def random_hand_matrix(rng: random.Random) -> Matrix:
    """A matrix with the shape, brackets and numbers of a printed one, less what is not written here.

    Its entries are integers, fractions and decimal numbers in the proportions
    of the printed set; there are no symbols and nothing unclear.
    """
    bracket = rng.choice(list(Bracket))
    shape = rng.random()
    if shape < 0.12 and bracket is not Bracket.PLAIN:
        nrows, ncols = 1, rng.randint(2, 6)
    elif shape < 0.24 and bracket is not Bracket.PLAIN:
        nrows, ncols = rng.randint(2, 6), 1
    else:
        nrows, ncols = rng.randint(2, 6), rng.randint(2, 6)
    fraction_share = rng.choices((0.0, 0.4, 1.0), weights=(60, 30, 10))[0]
    # Decimal numbers are a minority: one matrix in seven has them.
    float_share = rng.choices((0.0, 0.4, 1.0), weights=(85, 10, 5))[0]
    # A page sets its fractions one way, not per entry, and writes its decimal
    # points one way: with a dot or with a comma.
    display, comma = rng.random() < 0.5, rng.random() < 0.5
    rows = [[random_numeric_cell(rng, fraction_share, display, float_share, comma) for _ in range(ncols)]
            for _ in range(nrows)]
    vseps = []
    if bracket not in (Bracket.BARS, Bracket.DOUBLE_BARS) and ncols >= 2 and rng.random() < 0.30:
        vseps = rng.sample(range(ncols - 1), 1 if ncols < 5 or rng.random() < 0.7 else 2)
    hseps = [rng.randrange(nrows - 1)] if nrows >= 2 and rng.random() < 0.15 else []
    return Matrix(bracket, rows, sorted(vseps), hseps)


def random_listing(rng: random.Random) -> Listing:
    """Numbers that must not be taken for a matrix.

    Most are a row with commas inside delimiters; the rest are bare numbers,
    in a row or in a column.
    """
    texts = [random_int(rng).text for _ in range(rng.randint(2, 6))]
    if rng.random() < 0.6:
        return Listing(texts, True, rng.choice([Bracket.PAREN, Bracket.BRACKET, Bracket.BARS]))
    return Listing(texts, False, None, column=rng.random() < 0.5)


def random_hand_scene(rng: random.Random, name: str = "", part: str = "train") -> HandScene:
    """One page at random, in the proportions of the printed scenes.

    About 73 pages out of 100 hold a matrix that is framed well, 12 a
    misaligned one, and 15 something that must not be detected.
    """
    kind = rng.choices([kind for kind, _ in KINDS], weights=[weight for _, weight in KINDS])[0]
    camera = _misaligned_camera(rng) if kind == "misaligned" else _normal_camera(rng)
    camera = random_camera_degradation(rng, camera)
    camera.context_text = False  # nothing is printed on the page
    ruling = rng.choices(list(PAPER_WEIGHTS), weights=list(PAPER_WEIGHTS.values()))[0]
    listing = random_listing(rng) if kind == "negative" else None
    return HandScene(
        name=name,
        group=GROUPS[kind],
        matrix=None if kind == "negative" else random_hand_matrix(rng),
        camera=camera,
        misaligned=kind == "misaligned",
        listing=listing,
        pen=rng.choices(list(PEN_WEIGHTS), weights=list(PEN_WEIGHTS.values()))[0],
        ruling=ruling,
        seated=listing is None and ruling in LINES and rng.random() < 0.7,
        part=part,
    )


def numbered_hand_scene(number: int, validation_every: int = 10) -> HandScene:
    """The handwritten page number `number`.

    The number is the seed, so every page can be built again on its own, and it
    ends the name of its files: matrix_000123, misaligned_000123,
    negative_000123. A page of the validation part is written with the test
    digits of MNIST, which no page of the training part shows.
    """
    validation = validation_every > 0 and number % validation_every == 0
    scene = random_hand_scene(random.Random(number), part="test" if validation else "train")
    scene.name = f"{NAMES[scene.group]}_{number:06d}"
    return scene


# ---------------------------------------------------------------------------
# Pen and paper.
# ---------------------------------------------------------------------------

def ink_of(pen: str, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """The ink of a pen: a shade of its colour, in RGB from 0 to 1, and how solidly it goes down."""
    colour, strength = INKS[pen]
    shade = np.array(colour, np.float32) + rng.uniform(-0.04, 0.04, 3).astype(np.float32)
    if pen == "blue":
        shade[2] += float(rng.uniform(-0.07, 0.07))  # from a darker to a lighter blue
    return np.clip(shade, 0.02, 0.9), strength * float(rng.uniform(0.94, 1.06))


def _paper(shape: tuple[int, int], scene: HandScene, square: float, lines_at: tuple[float, float] | None,
           rng: np.random.Generator) -> np.ndarray:
    """The paper of a page, over the part of it the photo can see.

    `square` is the side of a square of squared paper, in pixels. `lines_at` is
    a point, in pixels of the page, that the lines of the cells of a matrix
    are to pass through; without it the lines fall anywhere.
    """
    paper = sheet_paper(shape, PAPERS[scene.camera.paper], rng)
    height, width = shape

    def paint(mask: np.ndarray, colour, strength: float) -> None:
        """Lay printed lines over the paper. At strength 1 a line hides the paper entirely."""
        nonlocal paper
        paper *= 1.0 - mask[..., None] * strength
        paper += mask[..., None] * (strength * np.array(colour, np.float32))

    def lines(vertical: bool, pitch: float, start: float, thickness: int) -> np.ndarray:
        mask = np.zeros(shape, np.float32)
        for at in np.arange(start % pitch, (width if vertical else height), pitch):
            ends = ((int(round(at)), 0), (int(round(at)), height - 1)) if vertical else \
                   ((0, int(round(at))), (width - 1, int(round(at))))
            cv2.line(mask, *ends, 1.0, thickness, cv2.LINE_AA)
        return mask

    if scene.ruling in LINES:
        start = [float(rng.uniform(0, square)), float(rng.uniform(0, square))]
        if lines_at is not None:
            slip = float(rng.uniform(-0.12, 0.12)) * square  # the writing is only roughly set in the squares
            start = [lines_at[0] + slip, lines_at[1] + slip]
        thickness = max(1, round(square * 0.02))  # a printed line is about a fiftieth of a square
        mask = np.maximum(lines(True, square, start[0], thickness), lines(False, square, start[1], thickness))
        paint(mask, LINES[scene.ruling], float(rng.uniform(0.45, 0.7)))
    elif scene.ruling == "ruled":
        pitch = square * float(rng.uniform(1.0, 1.6))
        paint(lines(False, pitch, float(rng.uniform(0, pitch)), DETAIL), RULE_COLOR, 0.55)
        if rng.random() < 0.5:  # the red line of a margin
            paint(lines(True, width, width * float(rng.uniform(0.06, 0.12)), DETAIL), MARGIN_COLOR, 0.6)
    return paper


# ---------------------------------------------------------------------------
# Composition.
# ---------------------------------------------------------------------------

def _listing_ink(listing: Listing, marks: Marks, em: float, pen: Pen, rng: np.random.Generator, part: str) -> Handwriting:
    """The numbers of a page without a matrix, as ink."""
    written = (stacked(marks, listing.texts, em, pen, rng, part) if listing.column
               else listed(marks, listing.texts, em, pen, rng, part, listing.commas))
    if listing.bracket is None:
        return Handwriting(written.alpha, {}, [], [], [], [], em)
    height, width = float(written.height), float(written.width)
    left = bracket(LOOK[listing.bracket], height, pen, rng, em, closing=False)
    right = bracket(LOOK[listing.bracket], height, pen, rng, em, closing=True)
    stand = float(rng.uniform(0.05, 0.3)) * em
    margin = math.ceil(em)
    canvas = np.zeros((math.ceil(height + 2 * margin),
                       math.ceil(width + left[1] + (right[0].shape[1] - right[1]) + 2 * stand + 2 * margin)), np.float32)
    cells_left = margin + left[1] + stand
    _stamp(canvas, written.alpha, cells_left, margin)
    _stamp(canvas, left[0], cells_left - stand - left[1], margin - left[2])
    _stamp(canvas, right[0], cells_left + width + stand - right[1], margin - right[2])
    return Handwriting(_tight(canvas)[0], {}, [], [], [], [], em)


def _fitted(hand: Handwriting, gain: tuple[float, float]) -> Handwriting:
    """The same writing, stretched by `gain`, width and height."""
    def stretch(box: Box) -> Box:
        return box[0] * gain[0], box[1] * gain[1], box[2] * gain[0], box[3] * gain[1]

    return Handwriting(
        ink=cv2.resize(hand.ink, (round(hand.size[0] * gain[0]), round(hand.size[1] * gain[1])),
                       interpolation=cv2.INTER_LINEAR),
        members={cell: stretch(box) for cell, box in hand.members.items()},
        vrules=[stretch(box) for box in hand.vrules],
        hrules=[stretch(box) for box in hand.hrules],
        columns=[x * gain[0] for x in hand.columns],
        rows=[y * gain[1] for y in hand.rows],
        em_px=hand.em_px * math.sqrt(gain[0] * gain[1]),
    )


def compose_handwritten(scene: HandScene, marks: Marks, pen: Pen, rng: np.random.Generator) -> tuple[Example, dict]:
    """Build the final image of a handwritten page and all of its boxes.

    Returns the example, and what was decided on the way that a record should
    keep: the side of a square of the paper, in pixels of the image.
    """
    size = IMAGE_SIZE
    world = int(round(size * WORLD_SCALE))
    magnification = sheet_magnification(world, size)
    camera = scene.camera
    warp = homography(world, size, camera.rotation, camera.perspective, rng)
    to_photo = warp @ np.diag([1 / DETAIL, 1 / DETAIL, 1.0])  # the page is drawn at DETAIL times the sheet's resolution
    centre = (world / 2 + camera.offset[0] * size, world / 2 + camera.offset[1] * size)

    share = float(rng.uniform(*SQUARE_PER_EM))  # a square of the paper, in em
    padding = (float(rng.uniform(0.35, 0.75)), float(rng.uniform(0.4, 0.9)), float(rng.uniform(0.5, 0.9)))

    def write(em: float) -> Handwriting:
        """What is on the page, at `em` pixels to the height of a digit."""
        if scene.matrix is None:
            return _listing_ink(scene.listing, marks, em, pen, rng, scene.part)
        return typeset(scene.matrix, marks, em, pen, rng, scene.part,
                       share * em if scene.seated else None, *padding)

    # The page is written once small, to fit it to the frame, and then at the
    # size that comes to, with the same draws.
    state = rng.bit_generator.state
    small = write(FIRST_EM)
    scale, origin, _, _ = fit_to_frame((0.0, 0.0, float(small.size[0]), float(small.size[1])), small.size,
                                       camera, warp, world, size, magnification, centre)
    rng.bit_generator.state = state
    zoom = scale * DETAIL  # pixels of the page to one of the small writing
    hand = write(FIRST_EM * zoom)
    # Writing at two sizes rounds to pixels differently, so the page is brought to the size it was fitted at.
    gain = (small.size[0] * zoom / hand.size[0], small.size[1] * zoom / hand.size[1])
    if max(abs(g - 1.0) for g in gain) > 1e-3:
        hand = _fitted(hand, gain)
    at = (float(round(origin[0] * DETAIL)), float(round(origin[1] * DETAIL)))  # where the writing goes on the page
    square = share * hand.em_px

    # Only the part of the page the photo can see is drawn.
    back = np.linalg.inv(to_photo).astype(np.float32)
    corners = cv2.perspectiveTransform(
        np.array([[[0.0, 0.0], [size, 0.0], [size, size], [0.0, size]]], np.float32), back)[0]
    side = world * DETAIL
    left, top = max(math.floor(corners[:, 0].min()) - 2, 0), max(math.floor(corners[:, 1].min()) - 2, 0)
    right, bottom = min(math.ceil(corners[:, 0].max()) + 3, side), min(math.ceil(corners[:, 1].max()) + 3, side)
    # From here on, the page is the part of it that is drawn: everything is told from its top-left corner.
    corner = (int(at[0]) - left, int(at[1]) - top)  # where the writing goes
    lines_at = (corner[0] + hand.columns[0], corner[1] + hand.rows[0]) if scene.seated and hand.columns else None
    paper = _paper((bottom - top, right - left), scene, square, lines_at, rng)

    ink, strength = ink_of(scene.pen, rng)
    x0, y0 = max(corner[0], 0), max(corner[1], 0)
    x1, y1 = min(corner[0] + hand.size[0], right - left), min(corner[1] + hand.size[1], bottom - top)
    if x1 > x0 and y1 > y0:
        cover = hand.ink[y0 - corner[1]:y1 - corner[1], x0 - corner[0]:x1 - corner[0], None] * strength
        if scene.pen == "pencil":  # graphite goes down unevenly
            cover = cover * rng.uniform(0.8, 1.0, cover.shape).astype(np.float32)
        region = paper[y0:y1, x0:x1]
        region *= 1.0 - cover
        region += cover * ink

    to_photo = to_photo @ np.array([[1.0, 0.0, left], [0.0, 1.0, top], [0.0, 0.0, 1.0]])
    image = degrade(cv2.warpPerspective(paper, to_photo, (size, size), flags=cv2.INTER_LINEAR), camera, rng)

    def final(box: Box) -> Box:
        """A box on the page, in the photo."""
        return clip_box(map_box(to_photo, box), size)

    def drawn(box: Box) -> Box:
        """A box of the small writing, on the page."""
        return _scale_box(box, zoom, *corner)

    example = Example(image, em_px=hand.em_px / DETAIL * magnification)
    matrix = scene.matrix
    whole = (0.0, 0.0, float(small.size[0]), float(small.size[1]))
    if matrix is None:
        example.ignored.append(final(drawn(whole)))
    elif scene.misaligned:
        example.instances.append(Instance(CLASS_ID["misaligned_matrix"], final(drawn(whole))))
    else:
        example.instances.append(Instance(CLASS_ID[matrix.class_name], final(drawn(whole))))
        for (r, c), box in hand.members.items():
            example.instances.append(Instance(CLASS_ID[matrix.rows[r][c].class_name], final(_scale_box(box, 1.0, *corner)), (r, c)))
        # A rule is padded where it lies on the page, as for printed matrices.
        thickness = LINE_BOX_PX_AT_416 * size / 416.0 / magnification * DETAIL
        for vertical, boxes in ((True, hand.vrules), (False, hand.hrules)):
            for box in boxes:
                example.instances.append(Instance(CLASS_ID["vsep" if vertical else "hsep"],
                                                  final(_pad_line(_scale_box(box, 1.0, *corner), thickness, vertical))))
    _keep_visible(example, size)
    return example, {"square_px": round(square / DETAIL * magnification, 1)}


def write_hand_scene(scene: HandScene, marks: Marks, seed: int) -> Example:
    """Write one handwritten page and photograph it.

    The pen is drawn from the seed, and so is everything on the way to the
    photo, so a page can be built again on its own.
    """
    rng = np.random.default_rng(seed)
    nib = scene.nib if scene.nib is not None else marks.digits.nib(rng)
    pen = Pen.random(rng, nib)
    scene.camera.ruling = RULING[scene.ruling]
    example, facts = compose_handwritten(scene, marks, pen, rng)
    scene.details["handwriting"] = {
        "nib_em": round(pen.nib, 4), "gap_em": round(pen.gap, 4), "wobble_em": round(pen.wobble, 4),
        "lean_deg": round(pen.lean, 2), "pen": scene.pen, "ruling": scene.ruling, "seated": scene.seated,
        "digits": f"MNIST, {scene.part} part", "square_px": facts["square_px"],
    }
    if scene.listing is not None:
        scene.details["listing"] = {
            **asdict(scene.listing), "bracket": scene.listing.bracket.value if scene.listing.bracket else None,
        }
    return example


# ---------------------------------------------------------------------------
# The coverage list.
# ---------------------------------------------------------------------------

def _scene(name: str, group: str, cells: list | None = None, bracket_kind: Bracket = Bracket.PAREN,
           vseps: Sequence[int] = (), hseps: Sequence[int] = (), listing: Listing | None = None,
           pen: str = "blue", ruling: str = "grid-blue", seated: bool = True, nib: float | None = None,
           fill: float = 0.75, **camera) -> HandScene:
    """One page of the coverage list.

    Its light, its camera effects and a small turn come from its name, so the
    list comes out the same every time.
    """
    spec = random.Random(zlib.crc32(name.encode()))
    base = Camera(fill=fill, **camera)
    misaligned = is_misaligned(base)
    if not misaligned:
        base.rotation = spec.uniform(-2.5, 2.5)
        base.perspective = spec.uniform(0.0, 0.03)
        base.offset = (spec.uniform(-0.03, 0.03), spec.uniform(-0.03, 0.03))
    return HandScene(
        name=name, group=group,
        matrix=Matrix(bracket_kind, cells, list(vseps), list(hseps)) if cells is not None else None,
        camera=random_camera_degradation(spec, base),
        misaligned=misaligned,
        listing=listing, pen=pen, ruling=ruling, seated=listing is None and seated, part="train", nib=nib,
    )


def handwritten_corpus() -> list[HandScene]:
    """The fixed pages that cover every class and every variation of handwriting.

    Groups of scenes go together on a contact sheet: brackets, numbers, shapes,
    separators, pens, paper, misaligned, negative and sizes.
    """
    integer, fraction, decimal = int_cell, frac_cell, float_cell
    small = [[integer(3), integer(-1)], [fraction(1, 2, False), integer(25)]]
    return [
        _scene("paren-2x2", "brackets", [[integer(3), integer(-1)], [integer(7), integer(4)]]),
        _scene("bracket-3x3", "brackets", [[integer(1), integer(2), integer(3)], [integer(-4), integer(0), integer(5)],
                                           [integer(12), integer(7), integer(-1)]], Bracket.BRACKET, pen="black", ruling="grid-grey"),
        _scene("bars-2x2", "brackets", [[integer(6), integer(0)], [integer(1), integer(-6)]], Bracket.BARS, pen="green"),
        _scene("double-bars-3x1", "brackets", [[integer(1)], [integer(2)], [integer(-3)]], Bracket.DOUBLE_BARS, pen="red"),
        _scene("plain-2x2", "brackets", [[integer(5), integer(-7)], [integer(0), integer(42)]], Bracket.PLAIN, pen="pencil",
               ruling="plain"),

        _scene("integers-2x3", "numbers", [[integer(-15), integer(200), integer(3)], [integer(7), integer(-128), integer(40)]]),
        _scene("fractions-2x2", "numbers", [[fraction(1, 2), fraction(-3, 4)], [fraction(12, 7), fraction(5, 9)]], pen="black"),
        _scene("small-fractions-3x2", "numbers", [[fraction(1, 2, False), fraction(-3, 4, False)],
                                                  [fraction(12, 7, False), fraction(5, 9, False)],
                                                  [fraction(10, 25, False), fraction(-1, 3, False)]], Bracket.BRACKET),
        _scene("fractions-and-integers-4x4", "numbers",
               [[fraction(1, 2), integer(0), fraction(-1, 3, False), integer(4)],
                [integer(7), fraction(5, 6), integer(0), fraction(2, 5, False)],
                [fraction(3, 4, False), integer(-2), integer(1), integer(0)],
                [integer(0), fraction(1, 7), fraction(4, 9, False), integer(-5)]]),
        _scene("decimals-dot-3x2", "numbers", [[decimal(3, "14"), decimal(-7, "5")], [decimal(12, "75"), decimal(0, "25")],
                                               [decimal(-1, "5"), decimal(100, "0")]], Bracket.BRACKET, pen="pencil"),
        _scene("decimals-comma-2x3", "numbers", [[decimal(3, "14", True), decimal(-7, "5", True), decimal(0, "5", True)],
                                                 [decimal(-125, "5", True), decimal(12, "0", True), decimal(9, "75", True)]]),
        _scene("decimals-and-fractions-2x2", "numbers", [[decimal(2, "5"), fraction(1, 4)], [fraction(-7, 2), decimal(10, "05")]],
               Bracket.BRACKET, pen="black"),
        _scene("minus-signs-2x2", "numbers", [[integer(-9), fraction(-1, 2)], [fraction(-3, 4, False), integer(-105)]], pen="green"),

        _scene("row-1x4", "shapes", [[integer(2), integer(-1), integer(3), integer(15)]]),
        _scene("column-4x1", "shapes", [[integer(1)], [integer(-2)], [integer(3)], [integer(0)]], Bracket.BRACKET, ruling="grid-grey"),
        _scene("dense-6x6", "shapes", [[integer(1 + c + 3 * r) for c in range(6)] for r in range(6)]),
        _scene("wide-2x6", "shapes", [[integer(-3 + c) for c in range(6)], [integer(10 + 2 * c) for c in range(6)]], Bracket.BRACKET),
        _scene("tall-6x2", "shapes", [[fraction(1 + r, 2, False), integer(-r)] for r in range(6)], pen="black"),

        _scene("vertical-rule-3x3", "separators", [[integer(1), integer(0), integer(2)], [integer(3), integer(-1), integer(4)],
                                                   [integer(5), integer(2), integer(0)]], vseps=[1]),
        _scene("horizontal-rule-3x3", "separators", [[integer(2), integer(-2), integer(1)], [integer(0), integer(5), integer(-3)],
                                                     [integer(4), integer(1), integer(7)]], Bracket.BRACKET, hseps=[1]),
        _scene("augmented-3x4", "separators", [[integer(1), integer(2), integer(2), integer(-1)], [integer(0), integer(1), integer(3), integer(4)],
                                               [integer(-2), integer(0), integer(1), integer(5)]], vseps=[2], pen="black"),

        _scene("pen-blue", "pens", small),
        _scene("pen-black", "pens", small, pen="black"),
        _scene("pen-pencil", "pens", small, pen="pencil"),
        _scene("pen-green", "pens", small, pen="green"),
        _scene("pen-red", "pens", small, pen="red"),
        _scene("pen-fine", "pens", small, nib=0.05),
        _scene("pen-broad", "pens", small, nib=0.195),

        _scene("paper-grid-blue", "paper", small, Bracket.BRACKET),
        _scene("paper-grid-grey", "paper", small, Bracket.BRACKET, ruling="grid-grey", pen="black"),
        _scene("paper-grid-free", "paper", small, Bracket.BRACKET, seated=False, pen="pencil"),
        _scene("paper-ruled", "paper", small, Bracket.BRACKET, ruling="ruled", seated=False),
        _scene("paper-plain", "paper", small, Bracket.BRACKET, ruling="plain", seated=False, pen="green"),

        _scene("misaligned-far", "misaligned", small, fill=0.3),
        _scene("misaligned-tilt-8", "misaligned", small, rotation=8.0),
        _scene("misaligned-tilt-25", "misaligned", small, Bracket.BRACKET, rotation=-25.0, pen="black"),
        _scene("misaligned-perspective", "misaligned", small, perspective=0.12),
        _scene("misaligned-cut-left", "misaligned", small, cut_off=True, overhang=0.3, offset=(-0.3, 0.0)),
        _scene("misaligned-cut-right", "misaligned", small, Bracket.BRACKET, cut_off=True, overhang=0.3, offset=(0.3, 0.0),
               pen="pencil"),

        _scene("list-with-commas", "negative", listing=Listing(["1", "25", "3", "-7"])),
        _scene("list-in-brackets", "negative", listing=Listing(["12", "-4", "305"], bracket=Bracket.BRACKET)),
        _scene("list-in-bars", "negative", listing=Listing(["0", "9", "21"], bracket=Bracket.BARS), pen="green"),
        _scene("numbers-in-a-row", "negative", listing=Listing(["3", "14", "-7", "0"], commas=False, bracket=None), pen="black"),
        _scene("numbers-in-a-column", "negative", listing=Listing(["5", "-12", "40"], commas=False, bracket=None, column=True),
               pen="pencil"),

        _scene("largest-digits", "sizes", small, fill=0.92),
        _scene("smallest-digits", "sizes", [[fraction(1 + r + c, 2 + c, False) for c in range(6)] for r in range(6)],
               Bracket.BRACKET, fill=0.55, pen="black"),
    ]
