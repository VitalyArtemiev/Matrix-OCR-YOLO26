from pathlib import Path

import pytest

from tools import handwriting
from tools.render_tex import find_tex_bin

MNIST = Path(__file__).resolve().parents[1] / "data" / "downloads" / "mnist"


@pytest.fixture(scope="session")
def tex_bin():
    """The folder with the TeX programs. Tests that typeset are skipped without it."""
    path = find_tex_bin()
    if path is None:
        pytest.skip("LaTeX is not installed; set TEXBIN to point at it")
    return path


@pytest.fixture(scope="session")
def marks():
    """The digits of MNIST. Tests that write by hand are skipped without them."""
    if not all((MNIST / name).is_file() for pair in handwriting.MNIST_FILES for name in pair):
        pytest.skip("MNIST is not downloaded; run: python -m tools.handwriting fetch")
    return handwriting.Marks.load(MNIST)
