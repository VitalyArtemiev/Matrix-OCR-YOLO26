"""Typeset a matrix with LaTeX and read back exact boxes.

Each matrix is compiled as a small standalone document. A position mark sits at
the left and right edge of every cell; TeX records their coordinates in the
.aux file in the same run that produces the PDF. The PDF is rasterised, and
every box is then tightened to the ink in that bitmap. Separator rules are found
in the ink too, as the long thin runs between rows and columns.

All coordinates in this module are pixels of the rasterised plate.
"""
from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pymupdf

from .matrix_spec import Bracket, Matrix
from .other_content import INK_THRESHOLD, Box, apply_unclear, ink_bbox
from .tex_fonts import Font

# LaTeX's default font size, in points; one em is this many points.
FONT_PT = 10.0
# How far beyond a cell's marks its ink may reach, in em. Under half the gap to
# a neighbouring cell, so a box never picks up its neighbour's ink.
CELL_REACH_EM = 0.15
# How far an unclear effect may spread from a cell's marks, in em. The gap
# between two cells is 1 em, so this stays clear of the neighbour.
EFFECT_REACH_EM = 0.4
# The ink of a row runs a little below the box TeX reports for it: the round
# bottom of a fraction's denominator dips under its baseline, by up to 0.09 em in
# the fonts used here, and a descender ends right on the edge. So a row can leave
# a trace of that much at the top of the band of the row below, give or take the
# pixel row the mark under it is rounded to. An integer or a fraction begins and
# ends with a digit, one connected stroke from its top down and up from its foot,
# so nothing of theirs can pass for such a trace. The dot of an i or a j starts a
# tenth of an em below the top of its row and is as thick again, which reaches
# well past what a trace may cover.
TRACE_EM = 0.1
# A separator is a run of ink that covers this share of the matrix's extent.
RULE_COVERAGE = 0.6
# Ink darker than this counts as part of a rule.
RULE_INK = 0.4
# The smallest and largest zoom of a plate. A rule is 0.4 pt thick, so at zoom 4
# it is still more than a pixel wide and can be found.
ZOOM_RANGE = (4.0, 16.0)

DELIMITERS = {
    Bracket.PLAIN: ("", ""),
    Bracket.PAREN: (r"\left(", r"\right)"),
    Bracket.BRACKET: (r"\left[", r"\right]"),
    Bracket.BARS: (r"\left|", r"\right|"),
    Bracket.DOUBLE_BARS: (r"\left\|", r"\right\|"),
}

_CLASS_LINE = r"\documentclass[border=0pt]{standalone}"
# amsmath alone does not define \mathfrak and \mathbb; amsfonts does.
_PACKAGE_LINES = (r"\usepackage{amsmath}", r"\usepackage{amsfonts}", r"\usepackage{zref-savepos}")
_CELL_MACRO = r"\def\mcell#1#2{\zsavepos{#1:L}#2\zsavepos{#1:R}}"
# Two stacked rows, to find out how an engine reports a mark's height.
_TWO_ROWS = r"\begin{array}{c}\mcell{r0c0}{1}\\ \mcell{r1c0}{1}\end{array}"

# How the .aux file records a position mark: a label line that carries the two
# coordinates as properties named posx and posy, in scaled points.
#   \zref@newlabel{r0c0:L}{\posx{4712386}\posy{2384924}}
_AUX_MARK = re.compile(r"\\zref@newlabel\{([^{}]+)\}")
_POS_X = re.compile(r"posx\}?\{(-?\d+)\}")
_POS_Y = re.compile(r"posy\}?\{(-?\d+)\}")

# PyMuPDF is not thread-safe: builds that run in parallel take turns here.
_MUPDF = threading.Lock()
# For each TeX engine: whether it measures a mark's height from the top of the page.
_Y_FROM_TOP: dict[tuple[str, str], bool] = {}
_ENGINES = threading.Lock()


class LatexError(RuntimeError):
    """LaTeX could not typeset the document."""


class GeometryError(RuntimeError):
    """The compiled matrix did not have the expected marks or ink."""


def find_tex_bin() -> Path | None:
    """Folder with the TeX programs, or None if TeX is not installed.

    The TEXBIN environment variable wins; otherwise TinyTeX's per-user folder
    is used, so that PATH does not have to be touched.
    """
    override = os.environ.get("TEXBIN")
    if override:
        return Path(override)
    appdata = os.environ.get("APPDATA", "")
    tinytex = Path(appdata) / "TinyTeX" / "bin" / "windows"
    if appdata and (tinytex / "pdflatex.exe").exists():
        return tinytex
    on_path = shutil.which("pdflatex")
    return Path(on_path).parent if on_path else None


@dataclass
class Plate:
    """A rasterised formula: its ink layer and, for a matrix, its geometry."""

    ink: np.ndarray  # H x W float32; 0 is paper, 1 is solid ink
    box: Box  # all the ink on the plate
    em_px: float  # the font size, in pixels
    px_per_pt: float
    members: dict[tuple[int, int], Box] = field(default_factory=dict)
    vrules: list[Box] = field(default_factory=list)
    hrules: list[Box] = field(default_factory=list)

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the ink."""
        return self.box[2] - self.box[0], self.box[3] - self.box[1]


# ---------------------------------------------------------------------------
# LaTeX.
# ---------------------------------------------------------------------------

def matrix_formula(matrix: Matrix) -> str:
    """The LaTeX for a matrix, with a position mark on each side of every cell
    and one under every row but the last."""
    spec = ""
    for c in range(matrix.ncols):
        spec += "c"
        if c in matrix.vseps:
            spec += "|"
    rows = []
    for r, row in enumerate(matrix.rows):
        cells = [f"\\mcell{{r{r}c{c}}}{{{cell.latex}}}" for c, cell in enumerate(row)]
        line = " & ".join(cells)
        if r < matrix.nrows - 1:
            # A mark right under the row, then any extra space. Inside an array,
            # \\[...] loses part of its space and \arraystretch does nothing for
            # tall rows, but \noalign{\vskip} adds exactly what is asked for.
            skip = matrix.hsep_gap if r in matrix.hseps else matrix.row_gap
            after = f"\\noalign{{\\zsavepos{{b{r}}}" + (f"\\vskip {skip * FONT_PT:.2f}pt}}" if skip else "}")
            if r in matrix.hseps:
                after += r"\hline"
                if matrix.hsep_gap:
                    after += f"\\noalign{{\\vskip {matrix.hsep_gap * FONT_PT:.2f}pt}}"
            line += " \\\\ " + after
        rows.append(line)
    left, right = DELIMITERS[matrix.bracket]
    body = " ".join(rows)
    return f"{left}\\begin{{array}}{{{spec}}}{body}\\end{{array}}{right}"


def build_document(formula: str, font: Font) -> str:
    lines = [
        _CLASS_LINE,
        *font.setup,
        *_PACKAGE_LINES,
        *font.preamble,
        _CELL_MACRO,
        r"\begin{document}",
        f"$\\displaystyle {formula}$",
        r"\end{document}",
        "",
    ]
    return "\n".join(lines)


def read_marks(aux_text: str) -> dict[str, tuple[float, float]]:
    """The position marks in the text of an .aux file, in points, y from the top.

    TeX may wrap a long line of that file anywhere, so newlines are dropped
    before anything is read.
    """
    text = aux_text.replace("\r", "").replace("\n", "")
    starts = [match.start() for match in _AUX_MARK.finditer(text)]
    marks: dict[str, tuple[float, float]] = {}
    for start, end in zip(starts, starts[1:] + [len(text)]):
        chunk = text[start:end]
        x, y = _POS_X.search(chunk), _POS_Y.search(chunk)
        if x and y:
            marks[_AUX_MARK.match(text, start).group(1)] = (int(x.group(1)) / 65536, int(y.group(1)) / 65536)
    return marks


def compile_tex(formula: str, font: Font, workdir: Path, tex_bin: Path,
                with_marks: bool = True) -> tuple[Path, dict[str, tuple[float, float]]]:
    """Compile one formula. Returns the PDF and the position marks, in points
    with y counted from the top of the page. Formulas without cells have no
    marks; pass `with_marks=False` for them."""
    (workdir / "doc.tex").write_text(build_document(formula, font), encoding="ascii")
    try:
        run = subprocess.run(
            [str(tex_bin / f"{font.engine}.exe"), "-interaction=nonstopmode", "-halt-on-error",
             "-file-line-error", "doc.tex"],
            cwd=workdir, capture_output=True, text=True, errors="replace", timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LatexError(f"{font.engine} in {tex_bin} could not be run: {exc}") from exc
    if run.returncode != 0:
        log = workdir / "doc.log"
        raise LatexError(_first_error(log.read_text(errors="replace")) if log.exists() else run.stdout[-600:])
    aux = (workdir / "doc.aux").read_text(errors="replace")
    marks = read_marks(aux)
    if with_marks and not marks:
        raise GeometryError("TeX wrote no position marks. The .aux file ends with:\n" + aux[-400:])
    return workdir / "doc.pdf", marks


# With -file-line-error, an error is reported as "file.tex:9: Undefined control sequence."
_REPORTED = re.compile(r"^\S*?\d+: \S")


def _first_error(log_text: str) -> str:
    """The first error of a TeX log, with the lines that explain it."""
    lines = log_text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("!") or _REPORTED.match(line):
            return "\n".join(line[:200] for line in lines[index:index + 8]).strip()
    return "\n".join(lines[-8:])


def counts_from_top(tex_bin: Path, engine: str) -> bool:
    """Whether this TeX engine measures a mark's height from the top of the page.

    pdfTeX in TeX Live 2026 counts it upwards from the bottom, as PDF does, but
    engines differ. It is found once per engine by typesetting two rows: the row
    typeset first is the upper one, so whichever of the two marks has the
    larger height tells which way the engine counts.
    """
    key = (str(tex_bin), engine)
    with _ENGINES:
        if key not in _Y_FROM_TOP:
            with tempfile.TemporaryDirectory(prefix="matrix-tex-", ignore_cleanup_errors=True) as tmp:
                pdf, marks = compile_tex(_TWO_ROWS, _probe_font(engine), Path(tmp), Path(tex_bin))
            upper, lower = marks["r0c0:L"][1], marks["r1c0:L"][1]
            if abs(upper - lower) < 1.0:
                raise GeometryError(f"cannot tell how {engine} measures a mark's height: {marks}")
            _Y_FROM_TOP[key] = upper < lower
    return _Y_FROM_TOP[key]


def _probe_font(engine: str) -> Font:
    return Font("probe", (), (), engine=engine)


def page_size_pt(pdf: Path) -> tuple[float, float]:
    with _MUPDF, pymupdf.open(pdf) as doc:
        rect = doc[0].rect
    return rect.width, rect.height


def rasterize(pdf: Path, zoom: float) -> np.ndarray:
    """Rasterise a one-page PDF into its ink layer."""
    with _MUPDF, pymupdf.open(pdf) as doc:
        pix = doc[0].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=True)
    ink = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    return np.ascontiguousarray(ink[:, :, -1], dtype=np.float32) / 255.0


def plate_zoom(page_long_pt: float, target_px: float) -> float:
    """Zoom so the plate comes out a little larger than it will be placed."""
    return float(np.clip(1.25 * target_px / page_long_pt, *ZOOM_RANGE))


# ---------------------------------------------------------------------------
# Geometry from ink.
# ---------------------------------------------------------------------------

def _find_rule(ink: np.ndarray, x0: float, x1: float, y0: float, y1: float,
               vertical: bool) -> Box | None:
    """A long thin run of ink inside a window: a separator rule, or None.

    The box runs from one end of the rule to the other and includes its faint
    anti-aliased edge, so that no trace of the rule is left for a member."""
    height, width = ink.shape
    x0, y0 = max(int(x0), 0), max(int(y0), 0)
    x1, y1 = min(int(x1), width), min(int(y1), height)
    if x1 <= x0 or y1 <= y0:
        return None
    window = ink[y0:y1, x0:x1]
    solid, faint = window > RULE_INK, window > 0.05
    if vertical:
        length, faint_length, thickness = solid.sum(axis=0), faint.sum(axis=0), y1 - y0
    else:
        length, faint_length, thickness = solid.sum(axis=1), faint.sum(axis=1), x1 - x0
    hits = np.nonzero(length >= RULE_COVERAGE * thickness)[0]
    if hits.size == 0:
        return None
    first, last = int(hits.min()), int(hits.max())
    # A trace of the rule runs along most of its length; a digit does not.
    while first > 0 and faint_length[first - 1] >= RULE_COVERAGE * thickness:
        first -= 1
    while last < length.size - 1 and faint_length[last + 1] >= RULE_COVERAGE * thickness:
        last += 1
    if vertical:
        return ink_bbox(ink, (x0 + first, y0, x0 + last + 1, y1))
    return ink_bbox(ink, (x0, y0 + first, x1, y0 + last + 1))


def clear_of_neighbours(profile: np.ndarray, y0: int, y1: int, em_px: float) -> tuple[int, int]:
    """The band of one cell, from y0 to y1, without the traces of the rows above and below it.

    `profile` holds, for each row of the plate, the darkest ink in the cell's
    columns. The lowest ink of a row reaches the mark TeX puts under it, and that
    mark is rounded to a whole pixel row. So the first row of a band can hold the
    last trace of the row above, and its last row the first trace of the row
    below. A trace is thin, joined on to the neighbour's ink, and cut off from
    the cell's own ink by a blank row.
    """
    inked = profile > INK_THRESHOLD
    trace = 1 + TRACE_EM * em_px
    if y0 > 0 and inked[y0]:
        end = y0
        while end < y1 and inked[end]:
            end += 1
        if end < y1 and inked[y0 - 1] and end - y0 <= trace:
            y0 = end
    if y1 < len(inked) and inked[y1 - 1]:
        start = y1 - 1
        while start > y0 and inked[start - 1]:
            start -= 1
        if start > y0 and inked[y1] and y1 - start <= trace:
            y1 = start
    return y0, y1


def measure_matrix(ink: np.ndarray, marks: dict[str, tuple[float, float]], matrix: Matrix,
                   em_px: float) -> dict:
    """Work out every box of a rasterised matrix from its marks and its ink."""
    height, width = ink.shape
    nrows, ncols = matrix.nrows, matrix.ncols

    def left(r: int, c: int) -> float:
        return marks[f"r{r}c{c}:L"][0]

    def right(r: int, c: int) -> float:
        return marks[f"r{r}c{c}:R"][0]

    try:
        baselines = [marks[f"r{r}c0:L"][1] for r in range(nrows)]
        lefts = [left(r, c) for r in range(nrows) for c in range(ncols)]
        rights = [right(r, c) for r in range(nrows) for c in range(ncols)]
        under = [marks[f"b{r}"][1] for r in range(nrows - 1)]
    except KeyError as exc:
        raise GeometryError(f"missing position mark {exc}") from exc
    if any(b <= a for a, b in zip(baselines, baselines[1:])) or any(r <= l for l, r in zip(lefts, rights)):
        raise GeometryError("the position marks are not where the cells are")
    whole = ink_bbox(ink, (0, 0, width, height))
    if whole is None:
        raise GeometryError("the plate has no ink")

    # The rules span the array, which is half a column gap wider than its cells.
    array_x0, array_x1 = int(min(lefts) - 0.55 * em_px), int(max(rights) + 0.55 * em_px) + 1
    hrules: dict[int, Box] = {}
    for k in matrix.hseps:
        rule = _find_rule(ink, array_x0, array_x1, baselines[k] + 1, baselines[k + 1], vertical=False)
        if rule is None:
            raise GeometryError(f"no horizontal rule found after row {k}")
        hrules[k] = rule

    vrules: list[Box] = []
    for k in matrix.vseps:
        x0 = max(right(r, k) for r in range(nrows)) + 0.2 * em_px
        x1 = min(left(r, k + 1) for r in range(nrows)) - 0.2 * em_px
        rule = _find_rule(ink, x0, x1, whole[1], whole[3], vertical=True)
        if rule is None:
            raise GeometryError(f"no vertical rule found after column {k}")
        vrules.append(rule)

    # Each row owns the ink between what stands above it and what stands below:
    # a rule, or the mark TeX puts right under a row. So nothing of a
    # neighbouring row, and no rule, is ever counted in, however tight the rows.
    def edge(k: int, side: int) -> int:
        return hrules[k][side] if k in hrules else int(round(under[k]))

    tops = [whole[1], *[edge(k, 3) for k in range(nrows - 1)]]
    bottoms = [*[edge(k, 1) for k in range(nrows - 1)], whole[3]]
    bands = list(zip(tops, bottoms))

    members: dict[tuple[int, int], Box] = {}
    for r, c, _ in matrix.cells():
        reach = CELL_REACH_EM * em_px
        x0, x1 = max(int(left(r, c) - reach), 0), min(int(right(r, c) + reach) + 1, width)
        y0, y1 = clear_of_neighbours(ink[:, x0:x1].max(axis=1), *bands[r], em_px)
        box = ink_bbox(ink, (x0, y0, x1, y1))
        if box is None:
            raise GeometryError(f"no ink in cell r{r}c{c}")
        members[(r, c)] = box

    return {"box": whole, "members": members, "vrules": vrules, "hrules": hrules, "bands": bands}


# ---------------------------------------------------------------------------
# Plates.
# ---------------------------------------------------------------------------

def render_matrix(matrix: Matrix, font: Font, tex_bin: Path, workdir: Path, target_px: float,
                   rng: random.Random) -> Plate:
    """Rasterise a matrix, apply its unclear cells, and measure all of its boxes."""
    pdf, marks = compile_tex(matrix_formula(matrix), font, workdir, tex_bin)
    width, height = page_size_pt(pdf)
    if not counts_from_top(tex_bin, font.engine):
        marks = {key: (x, height - y) for key, (x, y) in marks.items()}
    zoom = plate_zoom(max(width, height), target_px)
    ink = rasterize(pdf, zoom)
    em_px = FONT_PT * zoom
    marks = {key: (x * zoom, y * zoom) for key, (x, y) in marks.items()}
    geometry = measure_matrix(ink, marks, matrix, em_px)

    members = geometry["members"]
    order = list(members)
    donors = [ink[members[key][1]:members[key][3], members[key][0]:members[key][2]].copy()
              for key in order]
    for index, (r, c, cell) in enumerate(matrix.cells()):
        if cell.unclear is None:
            continue
        reach = EFFECT_REACH_EM * em_px
        window = (int(marks[f"r{r}c{c}:L"][0] - reach), geometry["bands"][r][0],
                  int(marks[f"r{r}c{c}:R"][0] + reach) + 1, geometry["bands"][r][1])
        apply_unclear(
            cell.unclear, ink, window, members[(r, c)], em_px, rng,
            donors[:index] + donors[index + 1:],
        )
        # The effect may spread over the whole band, but the box of the cell
        # still leaves out the traces of the rows above and below it.
        y0, y1 = clear_of_neighbours(ink[:, max(window[0], 0):window[2]].max(axis=1),
                                     *geometry["bands"][r], em_px)
        box = ink_bbox(ink, (window[0], y0, window[2], y1))
        if box is None:
            # The effect wiped the cell out altogether, so there is nothing left to draw a box around.
            raise GeometryError(f"cell r{r}c{c} is blank after its {cell.unclear.value} effect")
        members[(r, c)] = box

    return Plate(ink, ink_bbox(ink, (0, 0, ink.shape[1], ink.shape[0])), em_px, zoom,
                 members, geometry["vrules"], [geometry["hrules"][k] for k in matrix.hseps])


def render_snippet(latex: str, font: Font, tex_bin: Path, workdir: Path, zoom: float | None = None,
                   target_px: float = 400.0) -> Plate:
    """Rasterise any other formula, such as a distractor. Only its box is known.

    Pass `zoom` to match another plate's scale, or `target_px` to have the
    snippet span about that many pixels.
    """
    pdf, _ = compile_tex(latex, font, workdir, tex_bin, with_marks=False)
    if zoom is None:
        zoom = plate_zoom(max(page_size_pt(pdf)), target_px)
    ink = rasterize(pdf, zoom)
    box = ink_bbox(ink, (0, 0, ink.shape[1], ink.shape[0]))
    if box is None:
        raise GeometryError("the snippet has no ink")
    return Plate(ink, box, FONT_PT * zoom, zoom)
