"""Every docstring names the parameters of its function and states their defaults."""

from __future__ import annotations

import ast
import importlib
import inspect
import re
from collections.abc import Iterator

from tests.helpers import REPO_ROOT

SOURCE = REPO_ROOT / "src"
UNKNOWN = object()


def _functions() -> Iterator[tuple[str, str, ast.FunctionDef, bool]]:
    """Yield the module, qualified name, node, and whether it is a method."""
    for path in sorted((SOURCE / "koopman_graph").rglob("*.py")):
        module = ".".join(path.relative_to(SOURCE).with_suffix("").parts)
        module = module.removesuffix(".__init__")
        stack = [(ast.parse(path.read_text(encoding="utf-8")), "", False)]
        while stack:
            node, prefix, in_class = stack.pop()
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    stack.append((child, f"{prefix}{child.name}.", True))
                elif isinstance(child, ast.FunctionDef):
                    yield module, prefix + child.name, child, in_class
                elif not isinstance(child, ast.expr):
                    stack.append((child, prefix, in_class))


def _documented_parameters(doc: str) -> dict[str, str]:
    """Return the text of each entry of the Parameters section."""
    match = re.search(
        r"^Parameters\n-+\n(.*?)(?=^\w[\w ]*\n-{3,}$|\Z)", doc, re.S | re.M
    )
    entries: dict[str, str] = {}
    names: list[str] = []
    shared: set[str] = set()
    for line in (match[1] if match else "").splitlines():
        head = re.match(r"^(\*{0,2}\w+(?:, \*{0,2}\w+)*)(?: : (.*))?$", line)
        if head:
            names = [name.strip().lstrip("*") for name in head[1].split(",")]
            # An entry for several names may state several defaults: skip those.
            entries.update(dict.fromkeys(names, head[2] or ""))
            shared.update(names if len(names) > 1 else ())
        else:
            for name in names:
                if name not in shared:
                    entries[name] += " " + line.strip()
    return entries


def test_documented_parameters_match_the_signature() -> None:
    problems, checked = [], 0
    for module, name, node, in_class in _functions():
        entries = _documented_parameters(ast.get_docstring(node) or "")
        if not entries:
            continue
        checked += 1
        arguments = node.args
        actual = [a.arg for a in [*arguments.posonlyargs, *arguments.args]]
        if in_class and actual[:1] in (["self"], ["cls"]):
            actual = actual[1:]
        actual += [a.arg for a in arguments.kwonlyargs]
        actual += [a.arg for a in (arguments.vararg, arguments.kwarg) if a is not None]
        if set(entries) != set(actual):
            problems.append((module, name, set(entries) ^ set(actual)))
    assert checked > 2000
    assert not problems


def _stated_default(text: str, namespace: dict) -> object:
    """Evaluate the default that an entry states, if it is a literal or a name."""
    match = re.search(r"Default is (?:``([^`]+)``|:\w+:`~?([^`]+)`)", text)
    if match is None:
        return UNKNOWN
    expression = match[1] or match[2].rsplit(".", 1)[-1]
    try:
        return ast.literal_eval(expression)
    except (ValueError, SyntaxError):
        return namespace.get(expression, UNKNOWN)


def test_stated_defaults_match_the_signature() -> None:
    problems, checked = [], 0
    for module, name, node, _ in _functions():
        entries = _documented_parameters(ast.get_docstring(node) or "")
        if not entries or "<locals>" in name:
            continue
        namespace = vars(importlib.import_module(module))
        target: object = namespace.get(name.split(".")[0])
        for part in name.split(".")[1:]:
            target = getattr(target, part, None)
        if not callable(target):
            continue
        try:
            parameters = inspect.signature(target).parameters
        except (TypeError, ValueError):
            continue
        for argument, text in entries.items():
            stated = _stated_default(text, namespace)
            parameter = parameters.get(argument)
            if stated is UNKNOWN or parameter is None:
                continue
            actual = parameter.default
            if actual is None and stated is not None:
                continue  # None stands for a value that the text describes.
            checked += 1
            if actual is inspect.Parameter.empty or actual != stated:
                problems.append((module, name, argument, stated, actual))
    assert checked > 700
    assert not problems
