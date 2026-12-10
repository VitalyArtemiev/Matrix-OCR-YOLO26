"""Math fonts the generator can typeset with, and what each one needs from TeX.

`python -m tools.check_tex --packages` prints the TeX packages to install with tlmgr.
"""

from __future__ import annotations

from dataclasses import dataclass

# TeX packages every font needs, and the small ones that the font packages below
# pull in without TeX Live listing them as dependencies.
BASE_PACKAGES = (
    "standalone", "zref", "amsmath", "amsfonts", "iftex", "xpatch", "xstring", "etextools",
    "realscripts", "trimspaces", "carlisle", "oberdiek",
)


@dataclass(frozen=True)
class Font:
    name: str
    # Lines for the document preamble. `setup` goes before amsmath, `preamble` after.
    setup: tuple[str, ...]
    preamble: tuple[str, ...]
    packages: tuple[str, ...] = ()
    engine: str = "pdflatex"


_T1 = ("\\usepackage[T1]{fontenc}",)
# The typewriter face of newtx and newpx is typeset with the metrics of txfonts.
_TYPERITER_METRICS = "txfonts"

FONTS: tuple[Font, ...] = (
    Font("computer_modern", (), ()),
    Font("latin_modern", _T1, ("\\usepackage{lmodern}",), ("lm", "lm-math")),
    Font("times", _T1, ("\\usepackage{newtxtext,newtxmath}",), ("newtx", _TYPERITER_METRICS)),
    Font("stix_two", _T1, ("\\usepackage{stix2}",), ("stix2-type1", "stix2-otf")),
    Font("kpfonts", _T1, ("\\usepackage{kpfonts}",), ("kpfonts",)),
    Font("palatino", _T1, ("\\usepackage{newpxtext,newpxmath}",), ("newpx", "tex-gyre", _TYPERITER_METRICS)),
    Font("libertine", _T1, ("\\usepackage{libertine}", "\\usepackage{libertinust1math}"),
         ("libertine", "libertinust1math", "stix")),
    # Experimental: a handwriting-style system font. Dropped if it does not compile.
    # amsfonts is not loaded by default under XeLaTeX, and \mathfrak and \mathbb come from it.
    Font("handwriting", (), ("\\usepackage{amsfonts}", "\\usepackage{fontspec}", "\\setmainfont{Ink Free}",
                             "\\usepackage[default]{mathastext}"),
         ("fontspec", "mathastext"), engine="xelatex"),
)


def all_packages() -> tuple[str, ...]:
    """Every TeX package the generator may need."""
    seen: dict[str, None] = {}
    for package in BASE_PACKAGES:
        seen[package] = None
    for font in FONTS:
        for package in font.packages:
            seen[package] = None
    return tuple(seen)


def get_font(name: str) -> Font:
    for font in FONTS:
        if font.name == name:
            return font
    raise KeyError(f"unknown font {name!r}")
