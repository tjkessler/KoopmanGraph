"""Sphinx helpers for the API reference.

``constants``
    Directive that documents constants and type aliases with their current value.
Constructor parameters
    Classes that document their parameters on ``__init__`` show them on the class
    page.
Cross-references
    A name may be written with its public path or with the module that defines it.
    Both link to the one documented page, matched by object identity.
Navigation
    The sidebar stops at the API sub-pages. Without a limit every page would carry
    links to all generated pages.
"""

from __future__ import annotations

import importlib
import inspect
import re
import sys
from functools import cache
from typing import Any

from docutils import nodes
from sphinx.addnodes import pending_xref
from sphinx.application import Sphinx
from sphinx.ext.intersphinx import resolve_reference_detect_inventory
from sphinx.util.docutils import SphinxDirective
from sphinx.util.nodes import make_refnode

PACKAGE = "koopman_graph"
NAVIGATION_DEPTH = 2

_SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}\s*$", re.M)
_CONSTRUCTOR_SECTIONS = ("Parameters", "Raises", "Warns")

# Where the PyTorch, PyG, NumPy, and Python documentation keep names that the
# docstrings write in short form.
_ALIASES = {
    "Batch": "torch_geometric.data.Batch",
    "Data": "torch_geometric.data.Data",
    "DistributedDataParallel": "torch.nn.parallel.DistributedDataParallel",
    "GNNExplainer": "torch_geometric.explain.algorithm.GNNExplainer",
    "HeteroData": "torch_geometric.data.HeteroData",
    "LRScheduler": "torch.optim.lr_scheduler.LRScheduler",
    "Module": "torch.nn.Module",
    "Optimizer": "torch.optim.Optimizer",
    "Parameter": "torch.nn.parameter.Parameter",
    "Path": "pathlib.Path",
    "Tensor": "torch.Tensor",
    "ndarray": "numpy.ndarray",
}
_TERMS = {"callable", "iterable", "iterator", "mapping", "sequence"}
# Optional packages whose documentation is not indexed here.
_UNLINKED = (
    "cantera",
    "dask",
    "deeptime",
    "e3nn",
    "gymnasium",
    "lightning",
    "matplotlib",
    "mdtraj",
    "onnx",
    "osqp",
    "ray",
    "scipy",
)
_IDENTIFIER = re.compile(r"[A-Za-z_][\w.]*")


def format_value(value: object) -> str:
    """Return a short, stable text for a constant or type alias."""
    if isinstance(value, (set, frozenset)):
        return "{" + ", ".join(sorted(map(repr, value))) + "}"
    if isinstance(value, tuple) and value and all(map(inspect.isclass, value)):
        return "(" + ", ".join(cls.__name__ for cls in value) + ")"
    text = re.sub(r"\s+", " ", repr(value))
    return re.sub(r"(?<![\w'\"])(?:[a-z_][\w]*\.)+(?=[A-Z])", "", text)


def parse_constants(lines: list[str]) -> list[tuple[str, str]]:
    """Return ``(name, description)`` pairs from ``NAME: description`` lines."""
    entries: list[tuple[str, str]] = []
    for line in lines:
        if not line.strip():
            continue
        if line[0].isspace():
            name, text = entries[-1]
            entries[-1] = (name, f"{text} {line.strip()}")
        else:
            name, text = line.split(":", 1)
            entries.append((name.strip(), text.strip()))
    return entries


class ConstantsDirective(SphinxDirective):
    """Document constants of the module given as argument."""

    required_arguments = 1
    has_content = True

    def run(self) -> list[nodes.Node]:
        """Return one ``py:data`` description per listed constant."""
        module_name = self.arguments[0]
        module = importlib.import_module(module_name)
        text: list[str] = []
        for name, description in parse_constants(list(self.content)):
            value = format_value(getattr(module, name))
            text += [
                f".. py:data:: {module_name}.{name}",
                f"   :value: {value}",
                "",
                f"   {description}",
                "",
            ]
        return self.parse_text_to_nodes("\n".join(text))


def _sections(doc: str) -> tuple[str, list[tuple[str, str]]]:
    """Split a NumPy docstring into its lead text and ``(name, text)`` sections."""
    matches = list(_SECTION.finditer(doc))
    if not matches:
        return doc, []
    ends = [match.start() for match in matches[1:]] + [len(doc)]
    return doc[: matches[0].start()], [
        (match.group(1), doc[match.start() : end].rstrip())
        for match, end in zip(matches, ends, strict=True)
    ]


def merge_constructor_docs(
    app: Sphinx, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    """Move the parameters documented on ``__init__`` into the class docstring."""
    del app, name, options
    if what != "class" or not inspect.isclass(obj):
        return
    init = obj.__dict__.get("__init__")
    init_doc = inspect.getdoc(init) if inspect.isfunction(init) else None
    lead, sections = _sections("\n".join(lines))
    if not init_doc or any(title == "Parameters" for title, _ in sections):
        return
    extra = [
        (title, text)
        for title, text in _sections(init_doc)[1]
        if title in _CONSTRUCTOR_SECTIONS
    ]
    if not any(title == "Parameters" for title, _ in extra):
        return
    parts = [lead.rstrip(), *(text for _, text in extra + sections)]
    lines[:] = "\n\n".join(parts).split("\n") + [""]


def drop_empty_signature(
    app: Sphinx,
    what: str,
    name: str,
    obj: Any,
    options: Any,
    signature: str | None,
    return_annotation: str | None,
) -> tuple[str, None] | None:
    """Hide ``(*args, **kwargs)`` on interfaces and classes without arguments."""
    del app, name, obj, options, return_annotation
    if what == "class" and signature == "(*args, **kwargs)":
        return "", None
    return None


@cache
def _resolve(path: str) -> tuple[Any, str] | None:
    """Return the object behind a dotted path and its attribute tail, or ``None``.

    The tail is empty for modules and module members. For ``Class.method`` it is
    ``method``, and the object is the class.
    """
    parts = path.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        rest = parts[cut:]
        if not rest:
            return obj, ""
        try:
            obj = getattr(obj, rest[0])
        except (AttributeError, ImportError):
            return None
        if len(rest) == 1:
            return obj, ""
        tail = rest[1:]
        if len(tail) == 1 and _has_attribute(obj, tail[0]):
            return obj, tail[0]
        return None
    return None


def _resolve_own(path: str) -> tuple[Any, str] | None:
    """Like :func:`_resolve`, without names imported from other packages."""
    resolved = _resolve(path)
    if resolved is None:
        return None
    obj = resolved[0]
    if inspect.ismodule(obj):
        home = obj.__name__
    elif inspect.isclass(obj) or inspect.isroutine(obj):
        home = obj.__module__ or ""
    else:
        return resolved
    return resolved if home.startswith(PACKAGE) else None


def _has_attribute(cls: Any, name: str) -> bool:
    """Return whether instances of ``cls`` have the attribute ``name``."""
    if hasattr(cls, name) or not inspect.isclass(cls):
        return hasattr(cls, name)
    for base in cls.__mro__:
        if name in base.__dict__.get("__annotations__", {}):
            return True
        if not base.__module__.startswith(PACKAGE):
            continue
        if re.search(rf"\bself\.{name}\b|^\s+{name}\b", _source(base), re.M):
            return True
    return False


@cache
def _source(cls: type) -> str:
    """Return the source of a class, or an empty string."""
    try:
        return inspect.getsource(cls)
    except (OSError, TypeError):
        return ""


def _documented(env: Any) -> dict[int, str]:
    """Map object identity to the documented name."""
    found = getattr(env, "_koopman_documented", None)
    if found is None:
        found = {}
        for fullname, entry in env.get_domain("py").objects.items():
            if not fullname.startswith(PACKAGE) or entry.aliased:
                continue
            if entry.objtype not in {"class", "exception", "function"}:
                continue
            resolved = _resolve(fullname)
            if resolved is not None and not resolved[1]:
                found[id(resolved[0])] = fullname
        env._koopman_documented = found
    return found


def _candidates(node: nodes.Element, target: str) -> list[str]:
    """Return the dotted paths a target may stand for."""
    if target.startswith(PACKAGE):
        return [target]
    module = node.get("py:module") or PACKAGE
    owner = node.get("py:class")
    paths = [f"{module}.{owner}.{target}"] if owner else []
    paths.append(f"{module}.{target}")
    resolved = _resolve(f"{module}.{owner}") if owner else None
    if resolved is not None:
        paths.append(f"{getattr(resolved[0], '__module__', module)}.{target}")
    page = re.search(rf"({PACKAGE}[\w.]+)$", node.get("refdoc", ""))
    if page is not None:
        found = _resolve(page.group(1))
        if found is not None:
            home = getattr(found[0], "__module__", None)
            if home:
                paths.append(f"{home}.{target}")
            if inspect.isclass(found[0]):
                paths.append(f"{page.group(1)}.{target}")
    return paths


def _package_reference(
    app: Sphinx, env: Any, node: nodes.Element, target: str, contnode: nodes.Element
) -> nodes.Node | None:
    """Link a ``koopman_graph`` object, whichever import path ``target`` uses."""
    objects = env.get_domain("py").objects
    documented = _documented(env)

    def link(fullname: str) -> nodes.Node:
        entry = objects[fullname]
        return make_refnode(
            app.builder,
            node["refdoc"],
            entry.docname,
            entry.node_id,
            contnode,
            fullname,
        )

    for path in _candidates(node, target):
        if path in objects:
            return link(path)
        resolved = _resolve_own(path)
        if resolved is None:
            continue
        obj, tail = resolved
        if inspect.ismodule(obj):
            name = obj.__name__
            while name and name not in objects:
                name = name.rpartition(".")[0]
            return link(name) if name else contnode
        public = documented.get(id(obj))
        if public is not None:
            member = f"{public}.{tail}"
            return link(member if tail and member in objects else public)
    short = target.rpartition(".")[2]
    if "." not in target or target.startswith(PACKAGE):
        named = [
            name
            for name, entry in objects.items()
            if name.rpartition(".")[2] == short
            and not entry.aliased
            and entry.objtype != "method"
        ]
        if len(named) == 1 or (named and short.isupper()):
            return link(named[0])
    # The name exists but is not part of the public API.
    if any(_resolve_own(path) is not None for path in _candidates(node, target)):
        return contnode
    if "." not in target and any(
        _resolve_own(f"{module}.{target}") is not None
        for module in list(sys.modules)
        if module.startswith(PACKAGE)
    ):
        return contnode
    return None


def _external_reference(
    env: Any, node: nodes.Element, target: str, contnode: nodes.Element
) -> nodes.Node | None:
    """Link a PyTorch, PyG, NumPy, or Python name."""
    if target in _TERMS:
        term = nodes.inline("", contnode.astext())
        xref = _pending(node, target, term, domain="std", role="term")
        return resolve_reference_detect_inventory(env, xref, term) or term
    if target.startswith("nn."):
        target = f"torch.{target}"
    head, _, short = target.rpartition(".")
    names = [target]
    if short in _ALIASES and (not head or head.startswith(("torch", "np", "numpy"))):
        names.append(_ALIASES[short])
    if not head or head.startswith("torch_geometric"):
        names += [f"torch_geometric.nn.{kind}.{short}" for kind in ("conv", "pool")]
    if head.startswith("torch"):
        names.append(head)  # A method links to its class.
    for name in names:
        for role in (node.get("reftype", "class"), "class", "func"):
            xref = _pending(node, name, contnode, role=role)
            found = resolve_reference_detect_inventory(env, xref, contnode)
            if found is not None:
                return found
    if target.split(".")[0] in _UNLINKED or _resolve(target) is not None:
        return contnode
    return None


def _pending(
    node: nodes.Element,
    target: str,
    contnode: nodes.Element,
    *,
    domain: str = "py",
    role: str = "class",
) -> pending_xref:
    """Return a reference to look up in the inventories of other projects."""
    return pending_xref(
        "",
        contnode.deepcopy(),
        refdomain=domain,
        reftype=role,
        reftarget=target,
        refdoc=node["refdoc"],
        refexplicit=True,
    )


def resolve_reference(
    app: Sphinx, env: Any, node: nodes.Element, contnode: nodes.Element
) -> nodes.Node | None:
    """Link names of this package and types of the libraries it builds on.

    A package name that exists but is not public becomes plain text. A name that
    does not exist stays unresolved, so ``sphinx-build -n`` reports it.
    """
    if node.get("refdomain") != "py" or not node.get("reftarget"):
        return None
    target = node["reftarget"].rstrip("()").strip("'\"")

    def lookup(name: str, content: nodes.Element) -> nodes.Node | None:
        if name in {"None", "True", "False"}:
            return content
        return _package_reference(app, env, node, name, content) or _external_reference(
            env, node, name, content
        )

    if _IDENTIFIER.fullmatch(target):
        found = lookup(target, contnode)
        if found is None and node.get("reftype") == "class" and target.islower():
            # A plain word in a type description, such as "seconds".
            return nodes.inline("", contnode.astext())
        return found
    if node.get("reftype") != "class":
        return None
    # A type expression such as ``tuple[Tensor, Path | None]``: link each name.
    text = contnode.astext()
    result = nodes.inline("", "")
    position = 0
    for match in _IDENTIFIER.finditer(text):
        result += nodes.Text(text[position : match.start()])
        name = nodes.inline("", match.group())
        result += lookup(match.group(), name) or name
        position = match.end()
    result += nodes.Text(text[position:])
    return result


def limit_navigation(
    app: Sphinx, pagename: str, templatename: str, context: dict[str, Any], doctree: Any
) -> None:
    """Stop the sidebar at the API sub-pages."""
    del app, pagename, templatename, doctree
    toctree = context.get("toctree")
    if toctree is not None:

        def shallow(**options: Any) -> str:
            options["maxdepth"] = NAVIGATION_DEPTH
            return toctree(**options)

        context["toctree"] = shallow


def setup(app: Sphinx) -> dict[str, Any]:
    """Register the directive and event handlers."""
    app.add_directive("constants", ConstantsDirective)
    # Before napoleon, which turns the sections into field lists.
    app.connect("autodoc-process-docstring", merge_constructor_docs, priority=400)
    app.connect("autodoc-process-signature", drop_empty_signature)
    app.connect("missing-reference", resolve_reference, priority=400)
    # Before furo, which renders the navigation tree.
    app.connect("html-page-context", limit_navigation, priority=100)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
