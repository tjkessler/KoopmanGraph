"""The API reference lists every public name once, and its examples run."""

from __future__ import annotations

import ast
import doctest
import importlib
import importlib.util
import inspect
import pkgutil
import re
import sys
from pathlib import Path
from types import GenericAlias, ModuleType

import pytest
from tests.helpers import REPO_ROOT

import koopman_graph

_API = REPO_ROOT / "docs" / "source" / "api"
_EXTENSIONS = REPO_ROOT / "docs" / "source" / "_ext"
# Classes that exist only when an optional package is installed.
_OPTIONAL = {"koopman_graph.distributed.KoopmanLightningModule": "lightning"}
# Examples that need an optional package.
_EXAMPLE_REQUIRES = {"koopman_graph.mpc.KoopmanMPC": "osqp"}
_MIN_EXAMPLES = 25


def _public_modules() -> dict[str, ModuleType]:
    """Import every module whose dotted path has no leading underscore."""
    modules = {"koopman_graph": koopman_graph}
    for info in pkgutil.walk_packages(koopman_graph.__path__, "koopman_graph."):
        if not any(part.startswith("_") for part in info.name.split(".")):
            modules[info.name] = importlib.import_module(info.name)
    return modules


def _is_class_or_function(obj: object) -> bool:
    """Tell definitions from aliases, which Python 3.10 also calls classes."""
    if isinstance(obj, GenericAlias):
        return False
    return inspect.isclass(obj) or inspect.isfunction(obj)


def _identity(path: str) -> object:
    """Return a key that is equal for every import path of one object."""
    if path in _OPTIONAL:
        return path
    module, _, name = path.rpartition(".")
    obj = getattr(importlib.import_module(module), name)
    if _is_class_or_function(obj):
        return id(obj)
    return name, repr(obj)


def _exported() -> dict[object, str]:
    """Map every public object to one of its import paths."""
    exported: dict[object, str] = {}
    for module_name, module in _public_modules().items():
        names = getattr(module, "__all__", None)
        if names is None:
            if module_name.count(".") != 1:
                continue  # Reached through the package that contains it.
            names = [
                name
                for name, value in vars(module).items()
                if not name.startswith("_")
                and getattr(value, "__module__", None) == module_name
            ]
        for name in names:
            path = f"{module_name}.{name}"
            if module_name.endswith("lightning_module"):
                continue
            exported.setdefault(_identity(path), path)
    return exported


def _documented() -> list[str]:
    """List the import paths documented on the pages under ``docs/source/api``."""
    paths: list[str] = []
    for page in sorted(_API.glob("*.rst")):
        directive = argument = ""
        for line in page.read_text(encoding="utf-8").splitlines():
            start = re.match(r"\.\. ([\w:]+)::\s*(.*)", line)
            if start:
                directive, argument = start.groups()
                if directive == "py:class":
                    paths.append(argument.split("(")[0])
            elif line and not line.startswith(" "):
                directive = ""
            elif directive == "autosummary" and re.fullmatch(r" {3}~[\w.]+", line):
                paths.append(line.strip().lstrip("~"))
            elif directive == "constants" and re.match(r" {3}\w+: ", line):
                paths.append(f"{argument}.{line.split(':')[0].strip()}")
    return paths


def test_every_public_name_is_documented_once() -> None:
    exported = _exported()
    documented = _documented()
    seen: dict[object, str] = {}
    repeated = []
    for path in documented:
        key = _identity(path)
        if key in seen:
            repeated.append(f"{path} (also {seen[key]})")
        seen[key] = path
    missing = sorted(path for key, path in exported.items() if key not in seen)
    unknown = sorted(path for key, path in seen.items() if key not in exported)
    assert not missing, f"add to a page in docs/source/api: {missing}"
    assert not unknown, f"documented, but not public: {unknown}"
    assert not repeated, f"documented twice: {repeated}"


def test_generated_pages_have_distinct_file_names() -> None:
    """macOS and Windows treat file names that differ only in case as equal."""
    names = [path.lower() for path in _documented()]
    assert len(names) == len(set(names))


def test_landing_page_lists_ten_documented_names() -> None:
    text = (_API.parent / "api.rst").read_text(encoding="utf-8")
    listed = re.findall(r"^ {3}(koopman_graph\.[\w.]+)$", text, re.M)
    assert len(listed) == 10
    assert set(listed) <= set(_documented())
    for page in _API.glob("*.rst"):
        assert f"   api/{page.stem}\n" in text, f"{page.name} is not in the toctree"


def test_sphinx_extension_matches_package_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """References resolve through either path, and stale names do not."""
    pytest.importorskip("sphinx")
    monkeypatch.syspath_prepend(str(_EXTENSIONS))
    api = importlib.import_module("koopman_api")
    public = api._resolve("koopman_graph.analysis.spectral_residuals")
    defining = api._resolve("koopman_graph.analysis.residuals.spectral_residuals")
    assert public is not None and public == defining
    assert api._resolve("koopman_graph.GraphKoopmanModel.fit")[1] == "fit"
    assert api._resolve("koopman_graph.GraphKoopmanModel.no_such_method") is None
    assert api._resolve("koopman_graph.no_such_name") is None
    monkeypatch.delitem(sys.modules, "koopman_api")


def test_every_documented_object_starts_with_a_sentence() -> None:
    bad = []
    for path in _documented():
        if path in _OPTIONAL:
            continue
        module, _, name = path.rpartition(".")
        obj = getattr(importlib.import_module(module), name)
        if _is_class_or_function(obj):
            first = (inspect.getdoc(obj) or "").split("\n")[0]
            if not first.endswith("."):
                bad.append(path)
    assert not bad, bad


def _objects_with_examples() -> dict[str, object]:
    """Return the public classes, their methods, and functions with a doctest."""
    found = {}
    for path in _documented():
        if path in _OPTIONAL:
            continue
        module, _, name = path.rpartition(".")
        obj = getattr(importlib.import_module(module), name)
        if callable(obj) and ">>>" in (inspect.getdoc(obj) or ""):
            found[path] = obj
        if inspect.isclass(obj) and obj.__module__.startswith("koopman_graph"):
            for method, value in vars(obj).items():
                value = getattr(value, "__func__", value)
                own = getattr(value, "__doc__", None) or ""
                if not method.startswith("_") and ">>>" in own:
                    found[f"{path}.{method}"] = value
    return found


def test_docstring_examples_run() -> None:
    examples = _objects_with_examples()
    assert len(examples) >= _MIN_EXAMPLES
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    parser = doctest.DocTestParser()
    report: list[str] = []
    for path, obj in examples.items():
        required = _EXAMPLE_REQUIRES.get(path)
        if required and importlib.util.find_spec(required) is None:
            continue
        test = parser.get_doctest(inspect.getdoc(obj) or "", {}, path, None, 0)
        runner.run(test, out=report.append)
    assert runner.summarize(verbose=False).failed == 0, "".join(report)


_INTERNAL_WORDS = re.compile(
    r"TASK-\d|\bPhase \d|DESIGN-|façade|power[- ]user|\bMVP\b|\bSOTA\b|\bin-repo\b"
    r"|See signature|See summary line|\bhonesty\b",
    re.I,
)


def test_docstrings_use_no_internal_vocabulary() -> None:
    hits = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)):
                doc = ast.get_docstring(node) or ""
                hits += [
                    f"{Path(path).relative_to(REPO_ROOT)}: {match.group(0)}"
                    for match in _INTERNAL_WORDS.finditer(doc)
                ]
    assert not hits, hits
