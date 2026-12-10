import pytest

from tools.render_tex import find_tex_bin


@pytest.fixture(scope="session")
def tex_bin():
    """The folder with the TeX programs. Tests that typeset are skipped without it."""
    path = find_tex_bin()
    if path is None:
        pytest.skip("LaTeX is not installed; set TEXBIN to point at it")
    return path
