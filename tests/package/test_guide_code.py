"""Run the Python code in the documentation guides and check the printed output.

Blocks of one page share a namespace and run in order. A ``text`` block directly
after a ``python`` block is that block's output. Words must match exactly; numbers
must agree within the tolerance of the page.
"""

from __future__ import annotations

import contextlib
import io
import re
import warnings

import pytest
import torch
from tests.helpers import REPO_ROOT

_DOCS = REPO_ROOT / "docs" / "source"
#: Page name and allowed ``(relative, absolute)`` difference of printed numbers.
#: Closed-form results are tight; trained models may drift between platforms.
_CLOSED_FORM = (0.02, 2e-3)
_GUIDES = {
    "architecture": _CLOSED_FORM,
    "criticality": _CLOSED_FORM,
    "density": (0.1, 2e-3),
    "graph_dynamics": (0.5, 0.05),
    "graphon": _CLOSED_FORM,
    "identification": _CLOSED_FORM,
    "matrix_free": _CLOSED_FORM,
    "reaction": _CLOSED_FORM,
    "spectral_diagnostics": _CLOSED_FORM,
    "time_conditioning": (0.5, 0.05),
}
_BLOCK = re.compile(
    r"^\.\. code-block:: (?P<language>\w+)\n(?P<body>(?:\n|   .*\n)+)", re.M
)
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def _blocks(page: str) -> list[tuple[str, str, int]]:
    """Return ``(language, code, line)`` for every code block of a page."""
    text = (_DOCS / f"{page}.rst").read_text(encoding="utf-8")
    blocks = []
    for match in _BLOCK.finditer(text):
        lines = [line[3:] for line in match["body"].splitlines()]
        line = text.count("\n", 0, match.start()) + 1
        blocks.append((match["language"], "\n".join(lines).strip("\n"), line))
    return blocks


def _assert_same_output(
    actual: str, documented: str, tolerance: tuple[float, float], where: str
) -> None:
    """Compare printed text, allowing numbers to differ within ``tolerance``."""
    shown = f"{where}\n--- printed\n{actual}\n--- documented\n{documented}"
    words = [_NUMBER.sub("#", part).split() for part in (actual, documented)]
    assert words[0] == words[1], shown
    relative, absolute = tolerance
    pairs = zip(_NUMBER.findall(actual), _NUMBER.findall(documented), strict=True)
    for left, right in pairs:
        assert float(left) == pytest.approx(float(right), rel=relative, abs=absolute), (
            shown
        )


def test_every_guide_page_is_covered() -> None:
    """Pages with Python code in this directory's scope must be executed."""
    assert all((_DOCS / f"{page}.rst").is_file() for page in _GUIDES)
    assert all(_blocks(page) for page in _GUIDES)


@pytest.mark.parametrize("page", sorted(_GUIDES))
def test_guide_code_runs_and_prints_what_the_page_shows(page: str) -> None:
    """Every Python block runs, and its output matches the page."""
    blocks = _blocks(page)
    namespace: dict[str, object] = {"__name__": f"guide_{page}"}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for index, (language, code, line) in enumerate(blocks):
                if language != "python":
                    continue
                where = f"{page}.rst:{line}"
                printed = io.StringIO()
                with contextlib.redirect_stdout(printed):
                    exec(compile(code, where, "exec"), namespace)
                if index + 1 < len(blocks) and blocks[index + 1][0] == "text":
                    _assert_same_output(
                        printed.getvalue().strip(),
                        blocks[index + 1][1].strip(),
                        _GUIDES[page],
                        where,
                    )
                else:
                    assert not printed.getvalue().strip(), (
                        f"{where} prints text that the page does not show"
                    )
    finally:
        torch.set_num_threads(threads)
