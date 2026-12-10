"""Content for `other_member` cells, and the effects that make a cell unclear.

An `other_member` is a cell that is neither an integer, a decimal number nor a
stacked fraction, or one that cannot be read at all. The app still sends such a
cell to OCR, so its box has to be as tight as that of any other member.

The unclear effects work on the ink layer of a rendered plate: a float image
in which 0 is paper and 1 is solid ink.
"""
from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from enum import Enum

import cv2
import numpy as np

from .matrix_spec import CAMERA_DEFOCUS_PX, Cell, Distractor

Box = tuple[int, int, int, int]  # x0, y0, x1, y1; x1 and y1 are exclusive
# Ink darker than this counts as ink when a box is drawn around it.
INK_THRESHOLD = 0.1


class OtherKind(str, Enum):
    SYMBOL = "symbol"
    EXPRESSION = "expression"
    NUMBER_FORM = "number_form"
    UNCLEAR = "unclear"


class UnclearStyle(str, Enum):
    STACKED = "stacked"  # glyphs printed on top of each other
    SCRIBBLE = "scribble"  # strokes instead of a readable entry
    BLUR = "blur"  # unreadable even in the sharp image
    STRUCK = "struck"  # a readable entry with a line through it


OTHER_KIND_WEIGHTS = (
    (OtherKind.SYMBOL, 25),
    (OtherKind.EXPRESSION, 35),
    (OtherKind.NUMBER_FORM, 15),
    (OtherKind.UNCLEAR, 25),
)
UNCLEAR_STYLE_WEIGHTS = (
    (UnclearStyle.STACKED, 40),
    (UnclearStyle.SCRIBBLE, 25),
    (UnclearStyle.BLUR, 20),
    (UnclearStyle.STRUCK, 15),
)

# An integer that is merely out of focus is still an integer. A cell only counts
# as unclear when its blur is this many times stronger than anything the camera does.
UNCLEAR_BLUR_FACTOR = 3.0
UNCLEAR_BLUR_EM = (0.22, 0.38)


def camera_blur_max() -> float:
    """The strongest blur the camera itself applies, in pixels."""
    return max(CAMERA_DEFOCUS_PX)


def unclear_blur_px(em_px: float, rng: random.Random) -> float:
    """Blur radius in pixels for an unclear cell at a given font size."""
    return max(rng.uniform(*UNCLEAR_BLUR_EM) * em_px, UNCLEAR_BLUR_FACTOR * camera_blur_max())


def unclear_blur_is_strong_enough(sigma_px: float) -> bool:
    return sigma_px >= UNCLEAR_BLUR_FACTOR * camera_blur_max()


def ink_bbox(ink: np.ndarray, window: Box, threshold: float = INK_THRESHOLD) -> Box | None:
    """Tight box of the ink inside a window, or None if the window is empty."""
    x0, y0, x1, y1 = window
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, ink.shape[1]), min(y1, ink.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    ys, xs = np.nonzero(ink[y0:y1, x0:x1] > threshold)
    if ys.size == 0:
        return None
    return x0 + int(xs.min()), y0 + int(ys.min()), x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1


# ---------------------------------------------------------------------------
# Text content.
# ---------------------------------------------------------------------------

_LATIN_LOWER = "abcdefghijklmnopqrstuvwxyz"
_LATIN_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "varepsilon": "ε",
    "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "omega": "ω",
}
_COMMAND_WORDS = {
    "\\sin": "sin", "\\cos": "cos", "\\tan": "tan", "\\ln": "ln", "\\log": "log",
    "\\cdot": "·", "\\pm": "±", "\\left": "", "\\right": "", "\\,": " ", "\\;": " ",
    **{("\\" + name): letter for name, letter in _GREEK.items()},
}
_STYLE = r"mathcal|mathfrak|mathbb|mathsf|mathtt|mathrm|mathbf|text"


def plain(latex: str) -> str:
    """A readable form of a LaTeX snippet, for the ground-truth JSON."""
    # The escaped braces of a set are content; the other braces only group.
    text = latex.replace("\\{", "\x01").replace("\\}", "\x02")
    for _ in range(4):  # innermost groups first
        simpler = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1/\2", text)
        simpler = re.sub(r"\\sqrt\{([^{}]*)\}", r"√(\1)", simpler)
        simpler = re.sub(rf"\\(?:{_STYLE})\{{([^{{}}]*)\}}", r"\1", simpler)
        if simpler == text:
            break
        text = simpler
    text = re.sub(r"\\[A-Za-z]+|\\[,;]", lambda m: _COMMAND_WORDS.get(m.group(0), m.group(0)[1:]), text)
    text = re.sub(r"([±·])\s+", r"\1", text)  # a sign or product sign sticks to what follows
    return text.replace("{", "").replace("}", "").replace("\x01", "{").replace("\x02", "}")


_UPPER_STYLES = (("", ""), ("\\mathcal{", "}"), ("\\mathfrak{", "}"), ("\\mathbb{", "}"))
_LOWER_STYLES = (("", ""), ("\\mathfrak{", "}"), ("\\mathsf{", "}"), ("\\mathtt{", "}"))
_SCRIPTS = ("_1", "_2", "_i", "_j", "_{ij}", "_n", "_k", "^2", "^3", "^n")


def _symbol(rng: random.Random) -> str:
    if rng.random() < 0.3:
        return "\\" + rng.choice(list(_GREEK))
    if rng.random() < 0.4:
        letter = rng.choice(_LATIN_UPPER)
        opening, closing = _UPPER_STYLES[0] if rng.random() >= 1 / 3 else rng.choice(_UPPER_STYLES[1:])
    else:
        letter = rng.choice(_LATIN_LOWER)
        opening, closing = _LOWER_STYLES[0] if rng.random() >= 1 / 3 else rng.choice(_LOWER_STYLES[1:])
    return opening + letter + closing


def _expression(rng: random.Random) -> str:
    v = rng.choice("xyabn")
    small = rng.randint(1, 9)
    if rng.random() < 0.20:
        t = rng.choice("xytn")
        return rng.choice((f"\\sin {t}", f"\\cos\\theta", f"\\tan {t}", f"\\ln {t}",
                           f"\\log {t}", f"e^{{{t}}}", f"\\sin^2 {t}"))
    return rng.choice((
        f"{rng.randint(1, 9)}+{rng.randint(1, 9)}",
        f"{rng.randint(10, 99)}-{small}",
        f"{rng.randint(2, 9)}{v}-{small}",
        f"{v}+{rng.choice('yban')}",
        f"{small}{v}^{{{rng.randint(2, 5)}}}",
        f"\\sqrt{{{rng.randint(2, 99)}}}",
        f"({small}+{rng.randint(1, 9)}){v}",
        f"{v}_1+{small}{v}_2",
        f"-{rng.randint(2, 9)}{v}",
        f"{small}{v}+{rng.randint(1, 9)}{rng.choice('yt')}",
    ))


def _number_form(rng: random.Random) -> str:
    """A number that is neither an integer nor a decimal number. A comma would
    read as a decimal point, so the thousands figure is set with a thin space."""
    return rng.choice((
        f"{rng.randint(1, 9)}/{rng.randint(2, 9)}",
        f"-{rng.randint(1, 9)}/{rng.randint(2, 9)}",
        rf"{rng.randint(1, 9)}\,{rng.randint(0, 999):03d}",
        str(rng.randint(1000, 99999)),
        f"\\pm {rng.randint(1, 9)}",
    ))


def random_other_kind(rng: random.Random) -> OtherKind:
    return rng.choices([k for k, _ in OTHER_KIND_WEIGHTS], weights=[w for _, w in OTHER_KIND_WEIGHTS])[0]


def random_unclear_style(rng: random.Random) -> UnclearStyle:
    return rng.choices([s for s, _ in UNCLEAR_STYLE_WEIGHTS], weights=[w for _, w in UNCLEAR_STYLE_WEIGHTS])[0]


def random_other(rng: random.Random, numeric: Callable[[random.Random], Cell]) -> Cell:
    """A random `other_member`. `numeric` draws a plain integer, decimal number
    or fraction; the unclear kinds start from such an ordinary cell."""
    kind = random_other_kind(rng)
    if kind is OtherKind.UNCLEAR:
        base = numeric(rng)
        return Cell(base.latex, base.text, "other", kind, random_unclear_style(rng))
    latex = {OtherKind.SYMBOL: _symbol, OtherKind.EXPRESSION: _expression, OtherKind.NUMBER_FORM: _number_form}[kind](rng)
    if kind is OtherKind.SYMBOL and rng.random() < 0.4:
        latex += rng.choice(_SCRIPTS)
    return Cell(latex, plain(latex), "other", kind)


def other(latex: str, kind: OtherKind = OtherKind.SYMBOL) -> Cell:
    """An `other_member` with readable content; a plain symbol unless said otherwise."""
    return Cell(latex, plain(latex), "other", kind)


def unclear(latex: str, style: UnclearStyle) -> Cell:
    return Cell(latex, plain(latex), "other", OtherKind.UNCLEAR, style)


# ---------------------------------------------------------------------------
# Distractors: things near a matrix that must not be detected.
# ---------------------------------------------------------------------------

def distractor(latex: str, where: str = "below") -> Distractor:
    return Distractor(latex, plain(latex), where)


def random_distractor(rng: random.Random) -> Distractor:
    a, b = rng.randint(1, 9), rng.randint(10, 99)
    x, y = rng.choice("xyzuvw"), rng.choice("pqrsmn")
    latex = rng.choice((
        f"\\left({a}, {b}, {rng.randint(100, 999)}\\right)",
        f"\\left[{a}, {b}\\right]",
        f"\\left({x}, {y}, {rng.choice('abc')}\\right)",
        f"\\left[{x}_1, {x}_2, {x}_3\\right]",
        f"\\left({x} {y} {rng.choice('abc')}\\right)",
        f"\\{{{a}, {b}, {rng.randint(1, 9)}\\}}",
        f"\\left|{x}\\right|",
        f"\\left({x}+{y}\\right)^2",
    ))
    return Distractor(latex, plain(latex), rng.choice(("above", "below", "left", "right")))


# ---------------------------------------------------------------------------
# Unclear effects. Each one alters `ink` only inside `window`.
# ---------------------------------------------------------------------------

def _paste_centered(layer: np.ndarray, patch: np.ndarray, cx: float, cy: float, angle: float) -> None:
    """Max-composite a small ink patch onto `layer`, centred at (cx, cy)."""
    h, w = patch.shape
    pad = int(np.ceil(np.hypot(h, w))) + 2
    tile = np.zeros((2 * pad, 2 * pad), np.float32)
    tile[pad - h // 2:pad - h // 2 + h, pad - w // 2:pad - w // 2 + w] = patch
    rotation = cv2.getRotationMatrix2D((pad, pad), angle, 1.0)
    tile = cv2.warpAffine(tile, rotation, (2 * pad, 2 * pad), flags=cv2.INTER_LINEAR)
    x0, y0 = int(round(cx)) - pad, int(round(cy)) - pad
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + 2 * pad, layer.shape[1]), min(y0 + 2 * pad, layer.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        target = layer[sy0:sy1, sx0:sx1]
        np.maximum(target, tile[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0], out=target)


def apply_unclear(
    style: UnclearStyle,
    ink: np.ndarray,
    window: Box,
    cell_box: Box,
    em_px: float,
    rng: random.Random,
    donors: Sequence[np.ndarray] = (),
) -> Box | None:
    """Apply one unclear effect to a cell and return the cell's new tight box.

    `window` is the area the effect may alter, `cell_box` the cell's box before
    the effect, and `donors` ink crops of other cells, used for stacking.
    """
    x0, y0 = max(window[0], 0), max(window[1], 0)
    x1, y1 = min(window[2], ink.shape[1]), min(window[3], ink.shape[0])
    if x1 <= x0 or y1 <= y0:
        return ink_bbox(ink, window)
    cx, cy = (cell_box[0] + cell_box[2]) / 2, (cell_box[1] + cell_box[3]) / 2
    inside = (slice(y0, y1), slice(x0, x1))

    if style is UnclearStyle.BLUR:
        sigma = unclear_blur_px(em_px, rng)
        own = np.zeros_like(ink)
        grow = int(round(0.1 * em_px))
        own[max(cell_box[1] - grow, 0):cell_box[3] + grow, max(cell_box[0] - grow, 0):cell_box[2] + grow] = 1.0
        blurred = cv2.GaussianBlur(own * ink, (0, 0), sigma)
        # Replace the cell's own ink by its blurred copy, fading out towards the
        # window edge, and touching nothing outside the window.
        feather = max(1.0, 0.15 * em_px)
        weight = np.zeros_like(ink)
        inset = int(round(feather))
        wx0, wy0, wx1, wy1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
        if wx1 > wx0 and wy1 > wy0:
            weight[wy0:wy1, wx0:wx1] = 1.0
        weight = cv2.GaussianBlur(weight, (0, 0), feather)
        target, w, halo = ink[inside], weight[inside], blurred[inside]
        target *= 1.0 - w
        np.maximum(target, halo * w, out=target)

    elif style is UnclearStyle.STACKED:
        layer = np.zeros_like(ink)
        patches = list(donors) or [ink[cell_box[1]:cell_box[3], cell_box[0]:cell_box[2]]]
        cell_height = max(cell_box[3] - cell_box[1], 1)
        for _ in range(rng.randint(2, 3)):
            patch = rng.choice(patches)
            scale = rng.uniform(0.8, 1.15) * cell_height / max(patch.shape[0], 1)
            size = (max(round(patch.shape[1] * scale), 1), max(round(patch.shape[0] * scale), 1))
            patch = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
            _paste_centered(
                layer, patch,
                cx + rng.uniform(-0.22, 0.22) * em_px,
                cy + rng.uniform(-0.22, 0.22) * em_px,
                rng.uniform(-30, 30),
            )
        np.maximum(ink[inside], layer[inside], out=ink[inside])

    elif style is UnclearStyle.SCRIBBLE:
        ink[inside] *= rng.choice((0.0, 0.0, 0.6))
        strokes = np.zeros_like(ink)
        thickness = max(2, int(round(0.05 * em_px)))
        for _ in range(rng.randint(1, 3)):
            points = []
            px = cx + rng.uniform(-0.3, 0.3) * em_px
            py = cy + rng.uniform(-0.3, 0.3) * em_px
            heading = rng.uniform(0, 2 * np.pi)
            for _ in range(rng.randint(5, 9)):
                points.append([int(round(px)), int(round(py))])
                heading += rng.uniform(-1.2, 1.2)
                step = rng.uniform(0.12, 0.3) * em_px
                px = float(np.clip(px + step * np.cos(heading), x0, x1 - 1))
                py = float(np.clip(py + step * np.sin(heading), y0, y1 - 1))
            cv2.polylines(strokes, [np.array(points, np.int32)], False, 1.0, thickness, lineType=cv2.LINE_AA)
        np.maximum(ink[inside], strokes[inside], out=ink[inside])

    elif style is UnclearStyle.STRUCK:
        layer = np.zeros_like(ink)
        thickness = max(2, int(round(0.045 * em_px)))
        span = (cell_box[2] - cell_box[0]) * 0.55
        for _ in range(rng.randint(1, 2)):
            mid_y = cy + rng.uniform(-0.25, 0.25) * em_px
            slope = rng.uniform(-0.3, 0.3)
            points = np.array([[
                [int(round(cx - span)), int(round(mid_y - slope * span))],
                [int(round(cx + span)), int(round(mid_y + slope * span))],
            ]], np.int32)
            cv2.polylines(layer, points, False, 1.0, thickness, lineType=cv2.LINE_AA)
        np.maximum(ink[inside], layer[inside], out=ink[inside])

    return ink_bbox(ink, window)
