"""Extract module import networks from installed open-source Python packages.

Nodes are modules, and two modules are linked if one imports the other. The largest
connected component is kept. Run ``python benchmarks/size_transfer/networks/extract.py``
to rebuild ``imports.npz`` from the installed versions.
"""

from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

PACKAGES = {
    "torch": "torch",
    "sympy": "sympy",
    "scipy": "scipy",
    "torch_geometric": "torch-geometric",
}


def import_network(package: str) -> np.ndarray:
    """Return the undirected edges of one package, both directions listed."""
    root = Path(importlib.util.find_spec(package).origin).parent
    modules = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").parts
        modules[".".join(parts[:-1] if parts[-1] == "__init__" else parts)] = path
    links = set()
    for name, path in modules.items():
        try:
            tree = ast.parse(path.read_text(errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = node.module or ""
                if node.level:
                    keep = name.split(".")
                    drop = node.level - (path.name == "__init__.py")
                    keep = keep[: len(keep) - drop]
                    prefix = ".".join([*keep, prefix] if prefix else keep)
                inner = [f"{prefix}.{alias.name}" for alias in node.names]
                targets = [t for t in inner if t in modules] or [prefix]
            links |= {
                tuple(sorted((name, t))) for t in targets if t in modules and t != name
            }
    index = {
        name: k for k, name in enumerate(sorted({m for pair in links for m in pair}))
    }
    pairs = np.array(sorted((index[a], index[b]) for a, b in links)).T
    size = len(index)
    _, label = connected_components(
        coo_matrix((np.ones(pairs.shape[1]), pairs), (size, size))
    )
    inside = np.flatnonzero(label == np.bincount(label).argmax())
    rank = np.full(size, -1)
    rank[inside] = np.arange(len(inside))
    pairs = rank[pairs[:, rank[pairs[0]] >= 0]]
    return np.concatenate([pairs, pairs[::-1]], axis=1)


if __name__ == "__main__":
    record = {}
    for package, distribution in PACKAGES.items():
        edges = import_network(package)
        version = importlib.metadata.version(distribution).split("+")[0]
        record[f"{distribution} {version}"] = edges.astype(np.int32)
        print(
            distribution,
            version,
            edges.max() + 1,
            "nodes",
            edges.shape[1] // 2,
            "links",
            "largest degree",
            np.bincount(edges[0]).max(),
        )
    np.savez_compressed(Path(__file__).with_name("imports.npz"), **record)
