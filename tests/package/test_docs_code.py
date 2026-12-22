"""Run the code that readers copy from the README and the guide pages.

Every page runs from top to bottom in one namespace, as a reader would run it. The
FAQ says that its code continues the quickstart, so it runs after the quickstart.

Training is cut to two epochs here, so the test shows that the code runs. Output
printed before the first network is trained does not depend on that and must match
the page. To train as written and compare all printed output, run::

    KOOPMAN_GRAPH_FULL_DOCS=1 pytest tests/package/test_docs_code.py
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import shlex
import textwrap
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from tests.helpers import REPO_ROOT

from koopman_graph import GraphKoopmanModel
from koopman_graph.cli.main import main as cli_main

_FULL = os.environ.get("KOOPMAN_GRAPH_FULL_DOCS") == "1"
_MAX_EPOCHS = 2
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
_QUICKSTART = "docs/source/quickstart.rst"
_PAGES = {
    "readme": ("README.md",),
    "quickstart": (_QUICKSTART,),
    "data": ("docs/source/data.rst",),
    "faq": (_QUICKSTART, "docs/source/faq.rst"),
}


@dataclass(frozen=True)
class _Block:
    """One code block, its first line on the page, and the output shown below it."""

    language: str
    code: str
    line: int
    caption: str | None = None
    output: str | None = None


def _rst_blocks(text: str) -> Iterator[_Block]:
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = re.match(r"( *)\.\. code-block:: (\w+)$", lines[index])
        index += 1
        if match is None:
            continue
        indent, caption = len(match.group(1)), None
        while index < len(lines) and (
            option := re.match(r" *:([\w-]+): *(.*)", lines[index])
        ):
            if option.group(1) == "caption":
                caption = option.group(2)
            index += 1
        start = index
        while index < len(lines) and (
            not lines[index].strip()
            or len(lines[index]) - len(lines[index].lstrip()) > indent
        ):
            index += 1
        body = "\n".join(lines[start:index])
        yield _Block(match.group(2), textwrap.dedent(body), start + 1, caption)


def _markdown_blocks(text: str) -> Iterator[_Block]:
    for match in re.finditer(r"^```(\w+)\n(.*?)^```$", text, re.M | re.S):
        line = text.count("\n", 0, match.start(2)) + 1
        yield _Block(match.group(1), match.group(2), line)


def _blocks(relative: str) -> list[_Block]:
    """Return the code blocks of a page, with ``text`` blocks attached as output."""
    text = (REPO_ROOT / relative).read_text(encoding="utf-8")
    found = list((_rst_blocks if relative.endswith(".rst") else _markdown_blocks)(text))
    lines = text.splitlines()
    blocks = []
    for index, block in enumerate(found):
        output = None
        if index + 1 < len(found) and found[index + 1].language == "text":
            after = block.line + len(block.code.rstrip().splitlines()) - 1
            between = lines[after : found[index + 1].line - 1]
            prose = [
                line
                for line in between
                if line.strip() and not re.match(r"\s*(\.\. code-block|```)", line)
            ]
            output = None if prose else found[index + 1].code
        blocks.append(replace(block, output=output))
    return blocks


def _run_python(block: _Block, page: str, namespace: dict[str, Any]) -> str:
    """Execute one block and return what it printed."""
    # Leading newlines make tracebacks point at the line on the page.
    source = "\n" * (block.line - 1) + block.code
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(source, page, "exec"), namespace)
    if page.endswith(".rst") and printed.getvalue().strip():
        assert block.output, f"{page}:{block.line} prints text that the page omits"
    return printed.getvalue()


def _assert_same_output(printed: str, shown: str, tolerance: float, where: str) -> None:
    """Compare two texts word by word and their numbers within a tolerance."""

    def words(text: str) -> str:
        return " ".join(_NUMBER.sub("#", text).split())

    assert words(printed) == words(shown), f"{where}: the page shows other output"
    for actual, expected in zip(
        _NUMBER.findall(printed), _NUMBER.findall(shown), strict=True
    ):
        assert math.isclose(
            float(actual), float(expected), rel_tol=tolerance, abs_tol=tolerance / 10
        ), f"{where}: printed {actual}, the page shows {expected}"


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Work in an empty folder and restore the random state afterwards."""
    monkeypatch.chdir(tmp_path)
    with torch.random.fork_rng(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield tmp_path


@pytest.mark.parametrize("name", sorted(_PAGES))
def test_page_code_runs(
    name: str, isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every Python block of the page runs, in order, without edits."""
    trained = False
    fit = GraphKoopmanModel.fit

    def short_fit(self: GraphKoopmanModel, *args: Any, **kwargs: Any) -> object:
        nonlocal trained
        trained = True
        if not _FULL:
            kwargs["epochs"] = min(kwargs.get("epochs", 100), _MAX_EPOCHS)
        return fit(self, *args, **kwargs)

    monkeypatch.setattr(GraphKoopmanModel, "fit", short_fit)
    namespace: dict[str, Any] = {"__name__": "docs"}
    count = 0
    for page in _PAGES[name]:
        for block in _blocks(page):
            if block.language != "python":
                continue
            printed = _run_python(block, page, namespace)
            count += 1
            if block.output is not None and (_FULL or not trained):
                tolerance = 0.3 if trained else 0.02
                where = f"{page}:{block.line}"
                _assert_same_output(printed, block.output, tolerance, where)
    assert count, f"no Python block found for {name}"


@pytest.mark.parametrize("page", ["docs/source/cli.rst", "examples/cli/README.md"])
def test_command_line_page_runs(
    page: str, isolated: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Commands, configs, and Python blocks run in order and print what is shown."""
    for name in ("examples", "benchmarks"):
        (isolated / name).symlink_to(REPO_ROOT / name)
    namespace: dict[str, Any] = {"__name__": "docs"}
    count = 0
    for block in _blocks(page):
        if block.language == "json":
            assert block.caption, f"{page}:{block.line} needs a file name as caption"
            (isolated / block.caption).write_text(block.code, encoding="utf-8")
        if block.language == "python":
            printed = _run_python(block, page, namespace)
        elif block.language == "bash":
            capsys.readouterr()
            for command in block.code.replace("\\\n", " ").splitlines():
                words = shlex.split(command, comments=True)
                if words[:1] != ["koopman-graph"]:
                    continue
                code = cli_main(words[1:])
                assert code == 0, f"{page}:{block.line}: {capsys.readouterr().err}"
                count += 1
            printed = capsys.readouterr().out
        else:
            continue
        if block.output is not None:
            where = f"{page}:{block.line}"
            _assert_same_output(printed, block.output, 0.02, where)
    assert count, f"no koopman-graph command found in {page}"


def test_installation_page_lists_every_extra() -> None:
    """The extras on the installation page are those of ``pyproject.toml``."""
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[project.optional-dependencies]")[1].split("\n[")[0]
    extras = re.findall(r"^([\w-]+) = \[", section, re.M)
    page = (REPO_ROOT / "docs/source/installation.rst").read_text(encoding="utf-8")
    assert len(extras) > 10
    assert not [name for name in extras if f"``{name}``" not in page]
