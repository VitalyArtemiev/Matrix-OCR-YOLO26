"""Check that LaTeX works here, and which of the fonts the generator can use.

    python -m tools.check_tex

Every font is asked to typeset a matrix that uses each feature the generator
relies on: fractions, decimal numbers with a dot and with a comma, every kind of
`other_member`, both separators. Fonts that fail are reported and dropped; the
dataset is built with the rest.
"""
from __future__ import annotations

import random
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

from .matrix_spec import Bracket, Matrix, float_cell, frac_cell, int_cell
from .other_content import OtherKind, UnclearStyle, other, unclear
from .render_tex import GeometryError, LatexError, find_tex_bin, render_matrix, render_snippet
from .tex_fonts import FONTS, all_packages

PROBE_SNIPPETS = (r"\left(1, 2, 3\right)", r"\left[x_1, x_2, x_3\right]", r"\{a, b\}", r"\left|x\right|")


def probe_matrix() -> Matrix:
    """A matrix that uses every feature the generator relies on.

    test_other_content.py checks that nothing the generator can write into a
    cell is missing here.
    """
    o, u, e, n = other, unclear, OtherKind.EXPRESSION, OtherKind.NUMBER_FORM
    return Matrix(
        Bracket.BRACKET,
        [
            [frac_cell(-12, 7), o(r"\mathcal{A}"), o("x_1"), u("34", UnclearStyle.STACKED)],
            [int_cell(-305), o(r"\mathbb{R}"), o(r"\sin x", e), o("e^{t}", e)],
            [o(r"\sqrt{2}", e), o(r"1\,000", n), frac_cell(3, 4), u("-9", UnclearStyle.SCRIBBLE)],
            # Every letter style and the Greek letters, since a font can lack one of them.
            [o(r"\mathfrak{m}"), o(r"\mathsf{M}"), o(r"\mathtt{T}"),
             o(r"\alpha\beta\gamma\delta\varepsilon\theta\lambda\mu\pi\sigma\omega")],
            [o(r"\cos x", e), o(r"\tan x", e), o(r"\ln x", e), o(r"\log x", e)],
            [float_cell(123, "45"), float_cell(12, "345", comma=True), o("7/8", n), o(r"\pm 5", n)],
        ],
        vseps=[1], hseps=[1], hsep_gap=0.2,
    )


def working_fonts(tex_bin: Path, report: Callable[[str], None] = print) -> list[str]:
    """The fonts that typeset the probe here. The others are dropped and reported."""
    working = []
    with tempfile.TemporaryDirectory(prefix="matrix-check-tex-", ignore_cleanup_errors=True) as tmp:
        workdir = Path(tmp)
        for font in FONTS:
            try:
                render_matrix(probe_matrix(), font, tex_bin, workdir, 700.0, random.Random(0))
                for latex in PROBE_SNIPPETS:
                    render_snippet(latex, font, tex_bin, workdir)
            except (LatexError, GeometryError) as exc:
                report(f"  {font.name}: dropped. {exc}")
            else:
                working.append(font.name)
                report(f"  {font.name}: ok")
    return working


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["--packages"]:
        # What a new machine needs: tlmgr install <this list>.
        print(" ".join(all_packages()))
        return 0
    tex_bin = find_tex_bin()
    if tex_bin is None:
        print("LaTeX was not found. Install TinyTeX or set TEXBIN.")
        return 1
    print(f"Using TeX from {tex_bin}")
    fonts = working_fonts(tex_bin)
    print(f"\n{len(fonts)} of {len(FONTS)} fonts work: {', '.join(fonts)}")
    if len(fonts) < len(FONTS):
        print("Packages a font may still be missing: tlmgr install " + " ".join(all_packages()))
    return 0 if fonts else 1


if __name__ == "__main__":
    raise SystemExit(main())
