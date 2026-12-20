"""Put a rendered matrix on paper and photograph it.

The composer builds the square image the detector sees: paper, surrounding
text, the matrix, unlabelled distractors, and then everything a hand-held
camera does to it. Every box goes through the same mapping as the pixels.

Images are float RGB in 0-1 until the very end, where they become BGR uint8,
which is how OpenCV saves them.
"""
from __future__ import annotations

import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .matrix_spec import (CLASS_ID, EDGE_MARGIN, IMAGE_SIZE, LINE_BOX_PX_AT_416, NO_MATRIX_EM, Scene)
from .other_content import Box
from .render_tex import Plate

FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
# Font size in an image that has no object to set the scale, as a share of the side.
LONE_TEXT_EM = 0.04
# The scene is laid out on a sheet this many times the side of the photo, and
# the camera looks at the middle of it, magnified (see sheet_magnification). A
# tilted shot then never reaches the edge of what was drawn; a square turned by
# 45 degrees needs 1.42 times its side.
WORLD_SCALE = 1.6

PAPERS = {  # RGB in 0-1
    "white": (0.975, 0.975, 0.968),
    "cream": (0.965, 0.935, 0.855),
    "gray": (0.905, 0.915, 0.925),
    "yellow": (0.965, 0.930, 0.735),
}
RULE_COLOR = (0.44, 0.60, 0.84)
GRID_COLOR = (0.38, 0.62, 0.82)
MARGIN_COLOR = (0.90, 0.45, 0.50)
INK = np.array([0.09, 0.09, 0.11], np.float32)
TEXT_INK = np.array([0.15, 0.15, 0.17], np.float32)

# Short lines of ordinary text that may surround a matrix.
TEXT_RU = (
    "Решите систему линейных уравнений.", "Найдите определитель матрицы.",
    "Приведите матрицу к треугольному виду.", "Пример 3. Решение.", "Пусть A — квадратная матрица.",
    "Вычислите произведение матриц.", "Найдите обратную матрицу.",
    "Проверьте, что векторы линейно независимы.", "Дана матрица:", "Ответ:", "Задача 12.",
    "где x и y — действительные числа", "откуда получаем", "следовательно, ранг равен",
    "Сложите матрицы и найдите след результата.", "Метод Гаусса состоит в следующем.",
    "Элементарные преобразования строк не меняют ранг.", "Координаты вектора записаны в столбец.",
    "Ранг матрицы равен числу ненулевых строк.", "Определитель равен произведению диагональных элементов.",
)
TEXT_EN = (
    "Solve the system of linear equations.", "Find the determinant of the matrix.",
    "Reduce the matrix to row echelon form.", "Example 3. Solution.", "Let A be a square matrix.",
    "Compute the product of the matrices.", "Find the inverse of the matrix.",
    "Check that the vectors are linearly independent.", "Given the matrix", "Answer:", "Exercise 12.",
    "where x and y are real numbers", "from which we obtain", "hence the rank is",
    "Add the matrices and find the trace of the result.", "The Gaussian elimination works as follows.",
    "Elementary row operations do not change the rank.", "The coordinates of the vector form a column.",
    "The rank equals the number of non-zero rows.", "The determinant is the product of the diagonal entries.",
)


@dataclass
class Instance:
    class_id: int
    box: Box  # x0, y0, x1, y1 in the final image
    cell: tuple[int, int] | None = None  # row and column, for a matrix member


@dataclass
class Example:
    image: np.ndarray  # BGR uint8, exactly as it is saved
    instances: list[Instance] = field(default_factory=list)
    ignored: list[Box] = field(default_factory=list)  # present, but not to be detected
    em_px: float = 0.0  # font size in the final image, approximately


def _scale_box(box: Box, scale: float, dx: float = 0.0, dy: float = 0.0) -> Box:
    return box[0] * scale + dx, box[1] * scale + dy, box[2] * scale + dx, box[3] * scale + dy


# ---------------------------------------------------------------------------
# Paper and text.
# ---------------------------------------------------------------------------

def sheet_paper(shape: tuple[int, int], colour, rng: np.random.Generator) -> np.ndarray:
    """Bare paper, `shape` pixels: its colour, a slow change of the light over it, and grain."""
    image = np.empty((shape[0], shape[1], 3), np.float32)
    image[:] = colour
    # The illumination changes slowly, so it is drawn coarse and blown up.
    coarse = cv2.GaussianBlur(rng.standard_normal((8, 8)).astype(np.float32), (0, 0), 1.0)
    coarse /= max(float(np.abs(coarse).max()), 1e-6)
    shade = cv2.resize(coarse, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    image *= (1.0 + 0.06 * shade)[..., None]
    image += rng.normal(0.0, 0.012, (shape[0], shape[1], 1)).astype(np.float32)
    return image


def paper_background(size: int, camera, rng: np.random.Generator) -> np.ndarray:
    """A sheet of paper with slow illumination change and grain."""
    image = sheet_paper((size, size), PAPERS[camera.paper], rng)

    def rule(x0: float, y0: float, x1: float, y1: float, color, strength: float) -> None:
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, size), min(y1, size)
        if x1 <= x0 or y1 <= y0:
            return
        region = image[y0:y1, x0:x1]
        region *= 1.0 - strength
        region += strength * np.array(color, np.float32)

    if camera.ruling == "ruled":
        pitch, thickness = float(rng.uniform(26, 34)), int(rng.integers(1, 3))
        offset = float(rng.uniform(0, pitch))
        for y in np.arange(offset, size, pitch):
            rule(0, y, size, y + thickness, RULE_COLOR, 0.55)
        if rng.random() < 0.5:
            x = float(rng.uniform(70, 130))
            rule(x, 0, x + thickness, size, MARGIN_COLOR, 0.6)
    elif camera.ruling == "grid":
        pitch = float(rng.uniform(24, 32))
        offset = float(rng.uniform(0, pitch))
        for y in np.arange(offset, size, pitch):
            rule(0, y, size, y + 1, GRID_COLOR, 0.4)
        for x in np.arange(offset, size, pitch):
            rule(x, 0, x + 1, size, GRID_COLOR, 0.4)
    return np.clip(image, 0.0, 1.0)


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """A paragraph broken into lines of at most a pixel width."""
    space = font.getlength(" ")
    lines: list[str] = []
    line: list[str] = []
    used = 0.0
    for word in text.split(" "):
        extra = font.getlength(word) + (space if line else 0.0)
        if line and used + extra > width:
            lines.append(" ".join(line))
            line, used = [word], extra - space
        else:
            line.append(word)
            used += extra
    if line:
        lines.append(" ".join(line))
    return lines


def draw_context_text(image: np.ndarray, zones: Sequence[tuple[float, float, float, float]], em_px: float,
                      camera, rng: np.random.Generator) -> None:
    """Print lines of ordinary text into rectangular zones (x0, y0, x1, y1),
    the way a page carries text around a formula."""
    px = max(8, round(em_px * rng.uniform(0.85, 1.1)))
    try:
        font = ImageFont.truetype(str(FONT_DIR / camera.text_font), px)
    except OSError:
        return
    size = image.shape[1]
    line_height = em_px * 1.55
    indent = 1.5 * em_px
    pool = TEXT_RU if rng.random() < 0.5 else TEXT_EN
    # A page of different sentences, not the same one over and over.
    sentences = [pool[i % len(pool)] for i in rng.permutation(len(pool))]
    for x0, y0, x1, y1 in zones:
        room = int((y1 - y0) / line_height)
        if room < 1 or x1 - x0 < 3 * em_px or rng.random() < 0.15:
            continue  # a margin or a blank stretch: not every part of a page carries text
        left = x0 + rng.uniform(0.0, 0.02 * size)
        width = int(x1 - left)
        taken = 0
        lines: list[tuple[str, bool]] = []  # a line, and whether it starts a paragraph
        while taken < 3 * room and len(lines) < room:
            end = taken + int(rng.integers(1, 5))
            for index, line in enumerate(_wrap(" ".join(sentences[taken:end]), font, width - indent)):
                lines.append((line, index == 0))
            taken = end
        for i, (text, starts_paragraph) in enumerate(lines[:room - int(rng.integers(0, 3))]):
            top = int(y0 + i * line_height)
            mask = Image.new("L", (width, math.ceil(line_height)), 0)
            ImageDraw.Draw(mask).text((indent if starts_paragraph else 0.0, 0), text, font=font, fill=255)
            alpha = np.asarray(mask, np.float32) / 255.0
            start_x, end_x = int(left), min(int(left) + alpha.shape[1], size)
            end_y = min(top + alpha.shape[0], size)
            if end_x <= start_x or end_y <= top:
                continue
            alpha = alpha[: end_y - top, : end_x - start_x, None]
            region = image[top:end_y, start_x:end_x]
            region *= 1.0 - alpha
            region += alpha * TEXT_INK


def _paste(image: np.ndarray, ink: np.ndarray, x: float, y: float) -> None:
    """Blend an ink layer onto the image with its top-left corner at (x, y)."""
    x0, y0 = int(round(x)), int(round(y))
    height, width = ink.shape
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + width, image.shape[1]), min(y0 + height, image.shape[0])
    if sx1 <= sx0 or sy1 <= sy0:
        return
    alpha = ink[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0, None]
    region = image[sy0:sy1, sx0:sx1]
    region *= 1.0 - alpha
    region += alpha * INK


def _resize(ink: np.ndarray, scale: float) -> np.ndarray:
    width, height = max(round(ink.shape[1] * scale), 1), max(round(ink.shape[0] * scale), 1)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(ink, (width, height), interpolation=interpolation)


# ---------------------------------------------------------------------------
# The camera.
# ---------------------------------------------------------------------------

def sheet_magnification(world: int, size: int) -> float:
    """How much the camera magnifies the sheet.

    The scene is laid out on a sheet of `world` by `world` pixels, and the camera
    shows the middle of it, `(world - size)` pixels across, over the whole photo.
    So a length meant for the photo, such as a margin or the box of a rule, is
    divided by this before it is used on the sheet.
    """
    return size / (world - size)


def homography(world: int, size: int, rotation_deg: float, perspective: float,
               rng: np.random.Generator) -> np.ndarray:
    """The camera's view of the sheet: its middle part, tilted by a rotation
    about the centre plus a pull at one corner. See `sheet_magnification` for
    how much of the sheet the photo shows."""
    half = size / 2
    source = np.array([[half, half], [world - half, half], [world - half, world - half], [half, world - half]],
                      np.float32)
    target = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    angle = math.radians(rotation_deg)
    cos, sin = math.cos(angle), math.sin(angle)
    x, y = target[:, 0] - half, target[:, 1] - half
    target[:, 0] = cos * x - sin * y + half
    target[:, 1] = sin * x + cos * y + half
    if perspective > 0:
        # Corners in order: top-left, top-right, bottom-right, bottom-left. One
        # corner moves along its diagonal, the two next to it move 40% as far.
        outward = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
        corner = int(rng.integers(4))
        push = perspective * size * float(rng.choice([-1.0, 1.0]))
        target[corner] += push * outward[corner]
        for neighbour in ((corner + 1) % 4, (corner - 1) % 4):
            target[neighbour] += 0.4 * push * outward[neighbour]
    return cv2.getPerspectiveTransform(source, target)


def map_box(matrix: np.ndarray, box: Box) -> Box:
    """Axis-aligned box around a box's corners after the camera's warp."""
    x0, y0, x1, y1 = box
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32).reshape(-1, 1, 2)
    moved = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
    return math.floor(moved[:, 0].min()), math.floor(moved[:, 1].min()), \
        math.ceil(moved[:, 0].max()), math.ceil(moved[:, 1].max())


def clip_box(box: Box, size: int) -> Box:
    x0, y0, x1, y1 = box
    return max(x0, 0), max(y0, 0), min(x1, size), min(y1, size)


def _pad_line(box: Box, thickness: float, vertical: bool) -> Box:
    """Give a hairline rule a box thick enough for a detector to learn."""
    x0, y0, x1, y1 = box
    if vertical:
        middle = (x0 + x1) / 2
        return round(middle - thickness / 2), y0, round(middle + thickness / 2), y1
    middle = (y0 + y1) / 2
    return x0, round(middle - thickness / 2), x1, round(middle + thickness / 2)


def degrade(image: np.ndarray, camera, rng: np.random.Generator) -> np.ndarray:
    """Light, colour, blur and noise, then the JPEG round trip of a saved photo."""
    size = image.shape[1]
    image = image * np.array(camera.cast, np.float32)
    image = (image - 0.5) * camera.contrast + 0.5
    image *= camera.brightness
    if camera.shadow > 0:
        angle = rng.uniform(0, math.pi)
        axis = np.arange(size, dtype=np.float32)
        coordinate = axis[None, :] * math.cos(angle) + axis[:, None] * math.sin(angle)
        coordinate /= coordinate.max()
        start, width = rng.uniform(0.2, 0.7), rng.uniform(0.15, 0.35)
        shade = np.clip((coordinate - start) / width, 0.0, 1.0)
        shade = shade * shade * (3.0 - 2.0 * shade)
        image *= (1.0 - camera.shadow * shade)[..., None]
    if camera.glare > 0:
        cx, cy = rng.uniform(0, size, 2)
        sigma = rng.uniform(0.08, 0.2) * size
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma))
        image += (1.0 - image) * camera.glare * blob[..., None]
    image = np.clip(image, 0.0, 1.0) ** (1.0 / camera.gamma)
    if camera.blur > 0:
        image = cv2.GaussianBlur(image, (0, 0), camera.blur)
    if camera.motion:
        length = int(camera.motion)
        kernel = np.zeros((length, length), np.float32)
        cv2.line(kernel, (0, length // 2), (length - 1, length // 2), 1.0, 1)
        kernel /= kernel.sum()
        image = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT)
    out = np.clip(image * 255.0 + 0.5, 0, 255).astype(np.float32)
    if camera.noise > 0:
        out += rng.normal(0.0, camera.noise, out.shape).astype(np.float32)
    out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, camera.jpeg_quality])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else out


# ---------------------------------------------------------------------------
# Scenes.
# ---------------------------------------------------------------------------

def _distractor_origin(plate: Plate, scale: float, main_box: Box, where: str, em_px: float,
                       frame: Box, rng: np.random.Generator) -> tuple[float, float]:
    """Where a distractor goes: at the asked-for side of the main object when it
    fits there, otherwise at the side with the most room. Either way it stays
    clear of the main object."""
    x0, y0, x1, y1 = main_box
    fx0, fy0, fx1, fy1 = frame
    width, height = plate.size[0] * scale, plate.size[1] * scale
    middle_x, middle_y = (x0 + x1) / 2, (y0 + y1) / 2
    slide = rng.uniform(-0.4, 0.4)

    def spots(gap: float) -> dict[str, tuple[float, float, float]]:
        # For each side: where the distractor would start, and the room left beyond it.
        return {
            "above": (middle_x - width / 2 + slide * (x1 - x0), y0 - gap - height, y0 - gap - height - fy0),
            "below": (middle_x - width / 2 + slide * (x1 - x0), y1 + gap, fy1 - y1 - gap - height),
            "left": (x0 - gap - width, middle_y - height / 2 + slide * (y1 - y0), x0 - gap - width - fx0),
            "right": (x1 + gap, middle_y - height / 2 + slide * (y1 - y0), fx1 - x1 - gap - width),
        }

    roomy, snug = spots(em_px * rng.uniform(0.9, 1.5)), spots(0.5 * em_px)
    if roomy[where][2] >= 0:
        x, y = roomy[where][:2]
    elif snug[where][2] >= 0:
        x, y = snug[where][:2]
    else:
        # It fits nowhere whole: put it where most of it shows.
        x, y = snug[max(snug, key=lambda side: snug[side][2])][:2]
    # Along the main object it may slide, but not so far that it leaves the frame.
    if where in ("above", "below"):
        return min(max(x, fx0), max(fx0, fx1 - width)), y
    return x, min(max(y, fy0), max(fy0, fy1 - height))


def text_zones(world: int, occupied: Sequence[Box]) -> list[tuple[float, float, float, float]]:
    """Parts of the sheet that no object takes, where surrounding text may go."""
    clear, size = 0.06 * IMAGE_SIZE, IMAGE_SIZE
    if not occupied:
        return [(0.0, 0.0, float(world), float(world))]
    x0, y0 = min(b[0] for b in occupied), min(b[1] for b in occupied)
    x1, y1 = max(b[2] for b in occupied), max(b[3] for b in occupied)
    zones = [(0.0, 0.0, world, y0 - clear), (0.0, y1 + clear, world, world)]
    if x1 - x0 < 0.5 * size:  # a narrow object leaves room at its sides
        zones += [(0.0, y0, x0 - clear, y1), (x1 + clear, y0, world, y1)]
    # A zone too narrow for a few words, or too short for a line, is left empty.
    return [zone for zone in zones
            if zone[2] - zone[0] >= 0.2 * size and zone[3] - zone[1] >= 0.06 * size]


def fit_to_frame(box: Box, size_pair: Sequence[float], camera, warp: np.ndarray, world: int, size: int,
                 magnification: float, centre: tuple[float, float]):
    """Scale and place an object so that, once the camera's warp is applied, it spans the share of the frame asked for.

    Returns the scale, in sheet pixels to one of the object; where its top-left
    corner goes on the sheet; the centre it was placed at; and its box on the
    sheet. A cut-off matrix is pushed over the side edge; any other is shrunk,
    if tilt or offset demand so, to keep it clear of the edges of the frame.
    """
    scale = camera.fill * size / max(size_pair)
    warped = box
    for _ in range(3):
        width, height = size_pair[0] * scale, size_pair[1] * scale
        trial = (centre[0] - width / 2, centre[1] - height / 2, centre[0] + width / 2, centre[1] + height / 2)
        warped = map_box(warp, _scale_box(box, scale, *origin_of(trial, box, scale)))
        scale *= camera.fill * size / max(warped[2] - warped[0], warped[3] - warped[1], 1.0)
    if camera.cut_off and camera.overhang is not None:
        # Over the side edge that the sign of the offset names, with the asked
        # share of the matrix outside the photo. Distances on the sheet are
        # shorter than in the photo: see sheet_magnification.
        width = warped[2] - warped[0]
        reach = size / 2 - width / 2 + camera.overhang * width
        centre = (world / 2 + math.copysign(reach, camera.offset[0]) / magnification, centre[1])
    origin = origin_of((centre[0], centre[1], centre[0], centre[1]), box, scale)
    placed = _scale_box(box, scale, *origin)
    if not camera.cut_off:
        # Keep it clear of the frame's edges by shrinking it, if tilt or offset demand so.
        margin = EDGE_MARGIN * size
        for _ in range(4):
            warped = map_box(warp, placed)
            free_x = min(warped[0], size - warped[2]) - margin
            free_y = min(warped[1], size - warped[3]) - margin
            if free_x >= 0 and free_y >= 0:
                break
            scale *= min(1.0 + 2 * free_x / max(warped[2] - warped[0], 1.0),
                         1.0 + 2 * free_y / max(warped[3] - warped[1], 1.0))
            origin = origin_of((centre[0], centre[1], centre[0], centre[1]), box, scale)
            placed = _scale_box(box, scale, *origin)
    return scale, origin, centre, placed


def compose(scene: Scene, main: Plate | None, distractors: list[tuple[Plate, str]],
            rng: np.random.Generator) -> Example:
    """Build the final image of a scene and all of its boxes.

    `main` is the matrix plate. A scene without a matrix has none, and its
    other objects, which are only recorded as things to ignore, go around the
    middle of the frame at the size their plates were rendered at.
    """
    size = IMAGE_SIZE
    world = int(round(size * WORLD_SCALE))
    magnification = sheet_magnification(world, size)
    frame = (size / 2, size / 2, world - size / 2, world - size / 2)
    camera = scene.camera
    warp = homography(world, size, camera.rotation, camera.perspective, rng)
    image = paper_background(world, camera, rng)
    centre = (world / 2 + camera.offset[0] * size, world / 2 + camera.offset[1] * size)

    if main is None:
        scale, origin = 1.0, (0.0, 0.0)
        em_px = NO_MATRIX_EM * size
        half = 0.15 * size
        # Nothing is centred on; this empty patch only says where the sides are.
        main_box = (centre[0] - half, centre[1] - half, centre[0] + half, centre[1] + half)
    else:
        # Scale the plate so that, once the camera's warp is applied, the main
        # object spans the intended share of the frame's side.
        scale, origin, centre, main_box = fit_to_frame(main.box, main.size, camera, warp, world, size, magnification, centre)
        em_px = main.em_px * scale

    placed = [(plate, *_distractor_origin(plate, scale, main_box, where, em_px, frame, rng))
              for plate, where in distractors]
    laid_out = ([] if main is None else [main_box]) + [_scale_box(plate.box, scale, x, y) for plate, x, y in placed]
    if camera.context_text:
        text_size = em_px if laid_out else LONE_TEXT_EM * size
        draw_context_text(image, text_zones(world, laid_out), text_size, camera, rng)

    for plate, x, y in placed:
        _paste(image, _resize(plate.ink, scale), x, y)
    if main is not None:
        _paste(image, _resize(main.ink, scale), *origin)
    image = cv2.warpPerspective(image, warp, (size, size), flags=cv2.INTER_LINEAR)
    image = degrade(image, camera, rng)

    def final(box: Box) -> Box:
        return clip_box(map_box(warp, box), size)

    example = Example(image, em_px=em_px * magnification)
    for plate, x, y in placed:
        example.ignored.append(final(_scale_box(plate.box, scale, x, y)))

    matrix = scene.matrix
    if main is None:
        pass
    elif scene.misaligned:
        example.instances.append(Instance(CLASS_ID["misaligned_matrix"], final(main_box)))
    else:
        example.instances.append(Instance(CLASS_ID[matrix.class_name], final(main_box)))
        for (r, c), box in main.members.items():
            box = final(_scale_box(box, scale, *origin))
            example.instances.append(Instance(CLASS_ID[matrix.rows[r][c].class_name], box, (r, c)))
        # A rule is padded where it lies on the sheet, so that its box still
        # holds all of it after the camera has tilted it. The padding is a size
        # in the photo, so the sheet gets less of it.
        thickness = LINE_BOX_PX_AT_416 * size / 416.0 / magnification
        for vertical, boxes in ((True, main.vrules), (False, main.hrules)):
            for box in boxes:
                padded = _pad_line(_scale_box(box, scale, *origin), thickness, vertical)
                example.instances.append(Instance(CLASS_ID["vsep" if vertical else "hsep"], final(padded)))
    _keep_visible(example, size)
    return example


def origin_of(centre: tuple[float, ...], box: Box, scale: float) -> tuple[float, float]:
    """Top-left corner to paste a plate at, so that its ink is centred."""
    middle_x = (box[0] + box[2]) / 2 * scale
    middle_y = (box[1] + box[3]) / 2 * scale
    return centre[0] - middle_x, centre[1] - middle_y


def _keep_visible(example: Example, size: int) -> None:
    """Clip boxes to the image and drop whatever is mostly outside it."""
    kept = []
    for instance in example.instances:
        box = instance.box
        clipped = clip_box(box, size)
        area = max(box[2] - box[0], 0) * max(box[3] - box[1], 0)
        visible = (clipped[2] - clipped[0]) * (clipped[3] - clipped[1])
        if visible > 0 and visible >= 0.25 * area:
            kept.append(Instance(instance.class_id, clipped, instance.cell))
    example.instances = kept
    example.ignored = [box for box in (clip_box(box, size) for box in example.ignored)
                       if box[2] > box[0] and box[3] > box[1]]
