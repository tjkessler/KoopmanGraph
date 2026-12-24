"""Sphinx configuration for KoopmanGraph."""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "_ext"))

project = "KoopmanGraph"
author = "Travis Kessler"
copyright = "2026, Travis Kessler"

from koopman_graph import __version__ as release  # noqa: E402

version = release

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "koopman_api",
]

# Explicit HTML math renderer for documentation formulas.
# Prefer MathJax over imgmath so CI/ReadTheDocs do not require a LaTeX install.
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"

templates_path = ["_templates"]
exclude_patterns: list[str] = []

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_title = "KoopmanGraph"
html_theme_options = {
    "light_logo": "logo-light.png",
    "dark_logo": "logo-dark.png",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/tjkessler/KoopmanGraph/",
    "source_branch": "main",
    "source_directory": "docs/source/",
    "light_css_variables": {
        "color-brand-primary": "#c2521a",
        "color-brand-content": "#1b64be",
    },
    "dark_css_variables": {
        "color-brand-primary": "#f08a50",
        "color-brand-content": "#6aabf1",
    },
}

autodoc_default_options = {
    "members": True,
    "member-order": "bysource",
    "show-inheritance": True,
}

# One page per class or function; docs/source/api/generated is not tracked.
autosummary_generate = True
autosummary_ignore_module_all = False

python_use_unqualified_type_names = True

autodoc_typehints = "description"
autodoc_typehints_description_target = "documented_params"

napoleon_google_docstring = False
napoleon_numpy_docstring = True
napoleon_use_param = True
napoleon_use_rtype = True
# Link the types named in "Parameters" and "Returns" sections. The short names,
# such as Tensor and Data, are mapped in _ext/koopman_api.py.
napoleon_preprocess_types = True

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
    "torch_geometric": ("https://pytorch-geometric.readthedocs.io/en/latest/", None),
    "pandas": ("https://pandas.pydata.org/docs/", None),
    "networkx": ("https://networkx.org/documentation/stable/", None),
}

suppress_warnings = ["ref.python"]
# Report references to names that do not exist. Continuous integration builds with
# -W, so a stale name fails the build.
nitpicky = True
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
