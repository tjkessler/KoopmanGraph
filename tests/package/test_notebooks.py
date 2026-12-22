"""Every tutorial is executed, readable on its own, and free of leftovers."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from tests.helpers import REPO_ROOT

EXAMPLES = REPO_ROOT / "examples"
NOTEBOOKS = sorted(EXAMPLES.glob("[0-9][0-9]_*.ipynb"))
LOCAL_PATH = re.compile(r"/Users/|/home/\w|/private/|/var/folders|[A-Z]:\\Users")
INTERNAL = re.compile(
    r"\bMVP\b|\bSOTA\b|fa[cç]ade|\bhonest|\bTASK-\d|TODO|FIXME|\bplaceholder\b|"
    r"smoke test|wiring check",
    re.I,
)
# Withdrawn: one day of data, one seed, leaked scaling, and undertrained baselines
# (docs/audit/2026-12-koopman-audit.md).
WITHDRAWN = re.compile(
    r"0\.6551|GraphKoopman(?:-|\s+)lead|ranks\s+GraphKoopman\s+first|trails\s+gnns",
    re.I,
)


def _cells(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def _text(path: Path, kind: str) -> str:
    return "\n".join(
        "".join(cell["source"]) for cell in _cells(path) if cell["cell_type"] == kind
    )


def _outputs(path: Path) -> list[dict]:
    return [out for cell in _cells(path) for out in cell.get("outputs", [])]


@pytest.fixture(params=NOTEBOOKS, ids=lambda path: path.stem[:2])
def notebook(request: pytest.FixtureRequest) -> Path:
    """One tutorial."""
    return request.param


def test_numbers_are_unique_and_complete() -> None:
    numbers = [int(path.name[:2]) for path in NOTEBOOKS]
    assert numbers == list(range(1, len(numbers) + 1))


def test_was_executed_in_order_without_errors(notebook: Path) -> None:
    counts = [
        cell["execution_count"]
        for cell in _cells(notebook)
        if cell["cell_type"] == "code" and "".join(cell["source"]).strip()
    ]
    assert counts == list(range(1, len(counts) + 1))
    outputs = _outputs(notebook)
    assert not [out for out in outputs if out["output_type"] == "error"]
    noise = ["".join(o["text"]) for o in outputs if o.get("name") == "stderr"]
    assert not noise, noise[0][:300]


def test_opens_with_a_title_and_shows_a_figure(notebook: Path) -> None:
    first = _cells(notebook)[0]
    text = "".join(first["source"])
    assert first["cell_type"] == "markdown"
    assert text.startswith("# ")
    assert len(text.split()) > 40, "the opening cell should say what the reader gets"
    assert any("image/png" in out.get("data", {}) for out in _outputs(notebook))


def test_contains_no_leftovers(notebook: Path) -> None:
    prose = _text(notebook, "markdown")
    assert not INTERNAL.findall(prose)
    assert not WITHDRAWN.findall(prose)
    printed = json.dumps(
        [
            {key: value for key, value in out.items() if key != "data"}
            | {"plain": out.get("data", {}).get("text/plain", "")}
            for out in _outputs(notebook)
        ]
    )
    assert not LOCAL_PATH.findall(printed)
    assert not LOCAL_PATH.findall(prose + _text(notebook, "code"))


def test_does_not_download_data(notebook: Path) -> None:
    code = _text(notebook, "code")
    assert not re.findall(r"\bwget\b|\bcurl\b|urlretrieve|requests\.get|urlopen", code)


def test_links_to_repository_files_resolve(notebook: Path) -> None:
    prose = _text(notebook, "markdown")
    targets = re.findall(r"\]\(([^)#\s]+)", prose)
    missing = []
    for target in targets:
        page = re.fullmatch(
            r"https://koopmangraph\.readthedocs\.io/en/latest/([\w-]+)\.html", target
        )
        blob = re.fullmatch(
            r"https://github\.com/tjkessler/KoopmanGraph/(?:blob|tree)/main/(.+)",
            target,
        )
        if page:
            exists = (REPO_ROOT / "docs/source" / f"{page[1]}.rst").is_file()
        elif blob:
            exists = (REPO_ROOT / blob[1]).exists()
        elif target.startswith(("http", "mailto")):
            continue
        else:
            exists = (EXAMPLES / target).exists()
        if not exists:
            missing.append(target)
    assert not missing


def test_public_pages_do_not_repeat_the_withdrawn_ranking() -> None:
    pages = [REPO_ROOT / "README.md", *(REPO_ROOT / "docs/source").glob("*.rst")]
    hits = [page.name for page in pages if WITHDRAWN.search(page.read_text())]
    assert not hits
