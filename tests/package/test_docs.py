"""Tests for public API documentation completeness."""

from __future__ import annotations

import ast
import importlib
import inspect
import pathlib
import re

from tests.helpers import REPO_ROOT

import koopman_graph
import koopman_graph.datasets

_SECTION_HEADER = re.compile(
    r"^(Parameters|Returns|Raises|Yields|Attributes|Notes|Examples|"
    r"See Also|References|Warnings)\s*\n\s*-{3,}\s*$",
    re.M,
)
_DOC_ROOTS = (
    pathlib.Path(inspect.getfile(koopman_graph)).parent,
    REPO_ROOT / "scripts",
)
_PROJECT_ROOT = REPO_ROOT


def _split_sections(doc: str) -> dict[str, str]:
    matches = list(_SECTION_HEADER.finditer(doc))
    if not matches:
        return {}
    sections: dict[str, str] = {}
    for index, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(doc)
        sections[name] = doc[start:end]
    return sections


def _param_names_in_section(section: str) -> set[str]:
    """Collect parameter names from a NumPy Parameters section body.

    Supports single names, comma-groups (including trailing commas / wrapped
    continuation lines), and ``*args`` / ``**kwargs`` star prefixes.
    """
    names: set[str] = set()
    for line in section.splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        # Description lines are indented ≥4 spaces in dedented docstrings.
        if indent >= 4:
            continue
        # Names appear before the optional ``: type`` annotation.
        head = line.split(":", 1)[0]
        if not re.search(r"[A-Za-z_]", head):
            continue
        for match in re.finditer(r"\*{0,2}([A-Za-z_][\w]*)", head):
            names.add(match.group(1))
    return names


def _arg_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    args = node.args
    names: list[str] = []
    for arg in [*args.posonlyargs, *args.args]:
        if arg.arg in {"self", "cls"}:
            continue
        names.append(arg.arg)
    if args.vararg is not None:
        names.append(args.vararg.arg)
    for arg in args.kwonlyargs:
        names.append(arg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return names


def _returns_non_none(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    annotation = node.returns
    if annotation is not None:
        if isinstance(annotation, ast.Constant) and annotation.value is None:
            return False
        return not (isinstance(annotation, ast.Name) and annotation.id == "None")
    for child in ast.walk(node):
        if isinstance(child, ast.Return) and child.value is not None:
            if isinstance(child.value, ast.Constant) and child.value.value is None:
                continue
            return True
    return False


def _assert_has_docstring(obj: object, qualname: str) -> None:
    doc = inspect.getdoc(obj)
    assert doc is not None and doc.strip(), f"{qualname} is missing a docstring"
    summary = doc.strip().splitlines()[0]
    assert summary.endswith("."), f"{qualname}: the first line is not one sentence"


def _iter_definitions(path: pathlib.Path) -> list[tuple[int, str, str, ast.AST]]:
    """Yield every class / function / method, including nested definitions."""
    tree = ast.parse(path.read_text())
    items: list[tuple[int, str, str, ast.AST]] = []

    def visit(
        node: ast.AST,
        parents: tuple[str, ...],
        *,
        in_class: bool,
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qualname = ".".join([*parents, node.name])
            kind = "method" if in_class and len(parents) >= 2 else "function"
            items.append((node.lineno, kind, qualname, node))
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Nested defs are not methods even when defined inside a method.
                    visit(child, (*parents, node.name), in_class=False)
                elif isinstance(child, ast.ClassDef):
                    visit(child, (*parents, node.name), in_class=True)
        elif isinstance(node, ast.ClassDef):
            qualname = ".".join([*parents, node.name])
            items.append((node.lineno, "class", qualname, node))
            for child in node.body:
                visit(child, (*parents, node.name), in_class=True)

    for top in tree.body:
        if isinstance(top, ast.ClassDef):
            visit(top, (path.stem,), in_class=True)
        elif isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            visit(top, (path.stem,), in_class=False)

    return items


def _analyze_definition(kind: str, node: ast.AST, doc: str | None) -> list[str]:
    issues: list[str] = []
    if doc is None or not doc.strip():
        return ["missing docstring"]
    # Sections are required only where there is something to document. Demanding
    # them everywhere used to fill the package with "Function result" stubs.
    if kind == "class" or not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return issues
    sections = _split_sections(doc)
    names = _arg_names(node)
    if names:
        if "Parameters" not in sections:
            issues.append(f"missing Parameters section for {names}")
        else:
            documented = _param_names_in_section(sections["Parameters"])
            missing = [name for name in names if name not in documented]
            if missing:
                issues.append(f"Parameters missing: {missing}")
    if _returns_non_none(node):
        if "Returns" not in sections and "Yields" not in sections:
            issues.append("missing Returns/Yields section")
        else:
            body = sections.get("Returns") or sections.get("Yields") or ""
            if not body.strip():
                issues.append("empty Returns/Yields section")
    return issues


def test_package_exports_have_docstrings() -> None:
    for name in koopman_graph.__all__:
        if name == "__version__":
            continue
        _assert_has_docstring(getattr(koopman_graph, name), f"koopman_graph.{name}")


def test_dataset_exports_have_docstrings() -> None:
    for name in koopman_graph.datasets.__all__:
        _assert_has_docstring(
            getattr(koopman_graph.datasets, name),
            f"koopman_graph.datasets.{name}",
        )


# Filler docstring lines that say nothing.
_PLACEHOLDER_DOC = re.compile(
    r"^\s*(?:Function result\.|Value for ``\w+``\.|See signature\.?(?:\"{3})?"
    r"|See summary line\.?(?:\"{3})?|See the function signature / summary for .*)$",
    re.M,
)


def test_docstrings_have_no_placeholders() -> None:
    found = [
        str(path.relative_to(_PROJECT_ROOT))
        for path in (_PROJECT_ROOT / "src").rglob("*.py")
        if _PLACEHOLDER_DOC.search(path.read_text(encoding="utf-8"))
    ]
    assert not found, f"placeholder docstring lines in {found}"


def test_source_definitions_have_numpy_docstrings() -> None:
    missing: list[str] = []
    for root in _DOC_ROOTS:
        for path in sorted(root.rglob("*.py")):
            # Maintainer-only underscore helpers under scripts/ are not API.
            if path.parent.name == "scripts" and path.name.startswith("_"):
                continue
            for lineno, kind, qualname, node in _iter_definitions(path):
                doc = ast.get_docstring(node)
                rel = path.relative_to(_PROJECT_ROOT)
                label = f"{rel}:{lineno} {kind} {qualname}"
                for issue in _analyze_definition(kind, node, doc):
                    missing.append(f"{label}: {issue}")
    assert not missing, "Docstring issues:\n" + "\n".join(missing)


# Headline JOSS features with direct literature precedents.
_REQUIRED_PAPER_BIB_KEYS = (
    "Azencot2020",
    "Bruder2021",
    "Li2017EDMD",
    "Li2018DCRNN",
    "Li2020CompositionalKoopman",
    "Korda2018",
    "Mukherjee2022",
    "Nandanoori2022",
    "Proctor2016DMDc",
    "Williams2015",
    "Wu2019WaveNet",
    "Yu2018STGCN",
)

# v0.7.0 method literature (must exist in paper.bib and be cited in src/docs).
_V070_BIB_KEYS = (
    "ColbrookTownsend2023ResDMD",
    "Colbrook2023ResidualDMD",
    "GavishDonoho2014",
    "Zargarbashi2023ConformalGNN",
    "Rosenstein1993Lyapunov",
    "Welch1967",
)
# Method / software keys that shipped with the post-0.14 catalog.
_V015_BIB_KEYS = (
    "Colbrook2023mpEDMD",
    "Klus2020gEDMD",
    "HaseliCortes2023",
    "Guo2025ModularEDMD",
    "Macesic2018Nonautonomous",
    "Zeng2022Sampling",
    "Pan2021SparseSubspace",
    "Ruiz2023Transferability",
    "Zhang2022TubeMPC",
    "Xu2025ResKoopNet",
    "LibCity2021",
    "BasicTS2024",
    "kooplearn2026",
    "PyKoopman2024",
    "deeptime2021",
    "PyDMD2018",
    "TopoX2024",
)
_SOFTWARE_BIB_KEY = "koopmangraph2026"
_STALE_SOFTWARE_VERSION = "0.11.0"
_STALE_SOFTWARE_DOI_RECORD = "21763908"
_STALE_CONTRIBUTING_VERSION = "0.6.0"
_FROZEN_PACKAGE_VERSION_ASSIGNMENT = re.compile(r'__version__\s*=\s*"\d+\.\d+\.\d+"')
_REQUIRED_PAPER_MD_CITES = (
    "Azencot2020",
    "Bruder2021",
    "Li2017EDMD",
    "Li2018DCRNN",
    "Li2020CompositionalKoopman",
    "Korda2018",
    "Mukherjee2022",
    "Nandanoori2022",
    "Proctor2016DMDc",
    "Williams2015",
    "Wu2019WaveNet",
    "Yu2018STGCN",
)


def test_literature_precedent_citations_in_paper_sources() -> None:
    """Require bib entries and paper.md cites for headline literature precedents."""
    bib_text = (_PROJECT_ROOT / "paper.bib").read_text()
    paper_text = (_PROJECT_ROOT / "paper.md").read_text()
    missing_bib = [
        key
        for key in _REQUIRED_PAPER_BIB_KEYS
        if not re.search(rf"@\w+\{{{re.escape(key)}\s*,", bib_text)
    ]
    missing_cites = [
        key for key in _REQUIRED_PAPER_MD_CITES if f"@{key}" not in paper_text
    ]
    assert not missing_bib, f"paper.bib missing keys: {missing_bib}"
    assert not missing_cites, f"paper.md missing citations: {missing_cites}"


def test_v070_bibliography_entries_are_cited() -> None:
    """v0.7.0 method keys must exist in paper.bib and appear in src/ or docs."""
    bib_text = (_PROJECT_ROOT / "paper.bib").read_text(encoding="utf-8")
    corpus_parts: list[str] = []
    for root_name in ("src", "docs/source"):
        root = _PROJECT_ROOT / root_name
        for path in root.rglob("*"):
            if path.suffix in {".py", ".rst", ".md"} and path.is_file():
                corpus_parts.append(path.read_text(encoding="utf-8"))
    corpus = "\n".join(corpus_parts)

    missing_bib = [
        key
        for key in _V070_BIB_KEYS
        if not re.search(rf"@\w+\{{{re.escape(key)}\s*,", bib_text)
    ]
    missing_cites = [key for key in _V070_BIB_KEYS if key not in corpus]
    assert not missing_bib, f"paper.bib missing v0.7.0 keys: {missing_bib}"
    assert not missing_cites, f"uncited v0.7.0 bib keys: {missing_cites}"

    # DOI-bearing entries (PMLR Zargarbashi has a stable URL, not a DOI).
    for key, doi_fragment in (
        ("ColbrookTownsend2023ResDMD", "10.1002/cpa.22125"),
        ("Colbrook2023ResidualDMD", "10.1017/jfm.2022.1052"),
        ("GavishDonoho2014", "10.1109/TIT.2014.2323359"),
        ("Rosenstein1993Lyapunov", "10.1016/0167-2789(93)90009-P"),
        ("Welch1967", "10.1109/TAU.1967.1161901"),
    ):
        assert doi_fragment in bib_text, f"{key} missing DOI {doi_fragment}"
    assert "proceedings.mlr.press/v202/h-zargarbashi23a.html" in bib_text


def test_v015_bibliography_entries_are_cited() -> None:
    """Post-0.14 keys must exist in paper.bib and be cited in src/, docs, or paper."""
    bib_text = (_PROJECT_ROOT / "paper.bib").read_text(encoding="utf-8")
    corpus_parts = [(_PROJECT_ROOT / "paper.md").read_text(encoding="utf-8")]
    for root_name in ("src", "docs/source"):
        root = _PROJECT_ROOT / root_name
        for path in root.rglob("*"):
            if path.suffix in {".py", ".rst", ".md"} and path.is_file():
                corpus_parts.append(path.read_text(encoding="utf-8"))
    corpus = "\n".join(corpus_parts)

    missing_bib = [
        key
        for key in _V015_BIB_KEYS
        if not re.search(rf"@\w+\{{{re.escape(key)}\s*,", bib_text)
    ]
    assert not missing_bib, f"paper.bib missing v0.15 keys: {missing_bib}"

    uncited = []
    for key, locator in (
        ("Colbrook2023mpEDMD", "10.1137/22M1521407"),
        ("Klus2020gEDMD", "10.1016/j.physd.2020.132416"),
        ("HaseliCortes2023", "2311.13033"),
        ("Guo2025ModularEDMD", "10.1016/j.physd.2025.134651"),
        ("Macesic2018Nonautonomous", "10.1137/17M1133610"),
        ("Zeng2022Sampling", "10.1109/CDC51059.2022.9992482"),
        ("Pan2021SparseSubspace", "10.1017/jfm.2021.271"),
        ("Ruiz2023Transferability", "10.1109/TSP.2023.3297848"),
        ("Zhang2022TubeMPC", "10.1016/j.automatica.2021.110114"),
        ("Xu2025ResKoopNet", "proceedings.mlr.press/v267/xu25y.html"),
        ("LibCity2021", "10.1145/3474717.3483923"),
        ("BasicTS2024", "10.1109/TKDE.2024.3484454"),
        ("kooplearn2026", "10.21105/joss.10342"),
        ("PyKoopman2024", "10.21105/joss.05881"),
        ("deeptime2021", "10.1088/2632-2153/ac3de0"),
        ("PyDMD2018", "10.21105/joss.00530"),
        ("TopoX2024", "2402.02441"),
    ):
        assert locator in bib_text, f"{key} missing locator {locator}"
        if key not in corpus and locator not in corpus:
            uncited.append(key)
    assert not uncited, f"neither key nor link found in src/, docs, or paper: {uncited}"


def test_readme_links_and_version_are_current() -> None:
    """Repository links in the README resolve and the citation names this version."""
    readme = (_PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    version = koopman_graph.__version__
    assert re.search(rf"version\s*=\s*\{{{re.escape(version)}\}}", readme)
    root = "github.com/tjkessler/KoopmanGraph"
    paths = re.findall(rf"{root}/(?:blob|tree)/main/([\w./-]+)", readme)
    paths += re.findall(
        r"raw\.githubusercontent\.com/tjkessler/KoopmanGraph/main/([\w./-]+)", readme
    )
    assert len(paths) > 5
    missing = [path for path in paths if not (_PROJECT_ROOT / path).exists()]
    assert not missing, missing
    pages = re.findall(r"koopmangraph\.readthedocs\.io/en/latest/(\w+)\.html", readme)
    for page in pages:
        assert (_PROJECT_ROOT / "docs" / "source" / f"{page}.rst").is_file(), page


def test_install_command_gives_the_documented_version() -> None:
    """Before a release, the pages install from the repository; after it, from PyPI."""
    changelog = (_PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    pending = changelog.split("## [Unreleased]")[1].split("\n## [")[0].strip()
    released, repository = (
        "pip install koopman-graph",
        "pip install git+https://github.com/tjkessler/KoopmanGraph.git",
    )
    pages = {
        "README.md": r"```bash\n(pip install .*)\n```",
        "docs/source/index.rst": r"code-block:: bash\n\n   (pip install .*)\n",
        "docs/source/installation.rst": r"code-block:: bash\n\n   (pip install .*)\n",
    }
    for page, pattern in pages.items():
        text = (_PROJECT_ROOT / page).read_text(encoding="utf-8")
        command = re.search(pattern, text)
        assert command is not None, page
        assert command[1] == (repository if pending else released), page
        assert (
            "describe the next release" in text.replace("describes", "describe")
        ) == (bool(pending)), page


def test_release_metadata_versions_agree() -> None:
    """Package, CHANGELOG, CITATION.cff, README, and paper.bib versions agree."""
    version = koopman_graph.__version__
    changelog = (_PROJECT_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    readme = (_PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    bib_text = (_PROJECT_ROOT / "paper.bib").read_text(encoding="utf-8")
    cff_text = (_PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "## [Unreleased]" in changelog
    assert f"## [{version}]" in changelog
    assert _cff_top_level_field(cff_text, "version") == version
    assert _cff_top_level_field(cff_text, "doi") == "10.5281/zenodo.25581907"
    assert f"version      = {{{version}}}" in readme
    bib_version = _bib_field(_bib_entry(bib_text, _SOFTWARE_BIB_KEY), "version")
    assert bib_version == version


def _bib_entry(bib_text: str, key: str) -> str:
    """Return the BibTeX body for ``key`` (braces exclusive of the entry type)."""
    match = re.search(rf"@\w+\{{{re.escape(key)}\s*,", bib_text)
    if match is None:
        msg = f"paper.bib missing entry {key}"
        raise AssertionError(msg)
    start = bib_text.find("{", match.start())
    depth = 0
    for index in range(start, len(bib_text)):
        char = bib_text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return bib_text[start + 1 : index]
    msg = f"paper.bib entry {key} is unclosed"
    raise AssertionError(msg)


def _bib_field(entry: str, field: str) -> str:
    """Return a single braced BibTeX field value."""
    match = re.search(
        rf"(?im)^\s*{re.escape(field)}\s*=\s*\{{([^}}]*)\}}",
        entry,
    )
    if match is None:
        msg = f"paper.bib field {field} missing"
        raise AssertionError(msg)
    return match.group(1).strip()


def _cff_top_level_field(cff_text: str, field: str) -> str:
    """Return a top-level YAML scalar from CITATION.cff (no nested keys)."""
    match = re.search(rf"(?m)^{re.escape(field)}:\s*(\S+)\s*$", cff_text)
    if match is None:
        msg = f"CITATION.cff missing top-level {field}"
        raise AssertionError(msg)
    return match.group(1).strip().strip("\"'")


def test_software_citation_matches_citation_cff() -> None:
    """Software bib entry version/DOI must match CITATION.cff (not stale 0.11.0)."""
    bib_text = (_PROJECT_ROOT / "paper.bib").read_text(encoding="utf-8")
    cff_text = (_PROJECT_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    entry = _bib_entry(bib_text, _SOFTWARE_BIB_KEY)
    bib_version = _bib_field(entry, "version")
    bib_doi = _bib_field(entry, "doi")
    cff_version = _cff_top_level_field(cff_text, "version")
    cff_doi = _cff_top_level_field(cff_text, "doi")
    assert bib_version == cff_version, (
        f"{_SOFTWARE_BIB_KEY} version {bib_version!r} != CITATION.cff {cff_version!r}"
    )
    assert bib_doi == cff_doi, (
        f"{_SOFTWARE_BIB_KEY} doi {bib_doi!r} != CITATION.cff {cff_doi!r}"
    )
    assert _STALE_SOFTWARE_VERSION not in entry
    assert _STALE_SOFTWARE_DOI_RECORD not in entry


_GUIDE_PAGES = (
    "criticality",
    "density",
    "graph_dynamics",
    "graphon",
    "identification",
    "matrix_free",
    "reaction",
    "spectral_diagnostics",
    "time_conditioning",
)
# Words from planning documents that mean nothing to a reader of the docs.
_INTERNAL_VOCABULARY = re.compile(
    r"\b(?:TASK-\d+|DESIGN|blueprint|MVP|power-user|honesty)\b"
)


def _docs_page(name: str) -> str:
    """Return the source of one documentation page."""
    return (_PROJECT_ROOT / "docs" / "source" / f"{name}.rst").read_text(
        encoding="utf-8"
    )


def test_guide_pages_have_example_limits_and_a_toctree_entry() -> None:
    """Every topic guide asks its question first, shows code, and states limits."""
    index = _docs_page("index")
    for name in _GUIDE_PAGES:
        text = _docs_page(name)
        assert f"\n   {name}\n" in index, f"{name} missing from the toctree"
        question = text.split("\n\n")[1]
        assert question.startswith("*") and "?" in question, name
        assert ".. code-block:: python" in text, name
        assert re.search(r"^Limits\n-+$", text, re.M), name


def test_reference_pages_avoid_internal_vocabulary() -> None:
    """Guides, capabilities, limitations, and architecture use plain words."""
    for name in (*_GUIDE_PAGES, "capabilities", "limitations", "architecture"):
        found = _INTERNAL_VOCABULARY.findall(_docs_page(name))
        assert not found, f"{name}: {found}"


def test_capabilities_lists_every_operator_kind_and_parameterization() -> None:
    """The two option tables name everything the factory accepts, and nothing else."""
    from typing import get_args

    from koopman_graph.operators import KoopmanKind, Parameterization

    text = _docs_page("capabilities")
    kinds = text.split("Operator kinds:")[1].split("Keep forecasts stable")[0]
    named = {
        name
        for row in re.findall(r"^   \* - (.+)$", kinds, re.M)
        for name in re.findall(r'``"(\w+)"``', row)
    }
    # "continuous_graph" is what koopman="graph" becomes in continuous time.
    assert named == set(get_args(KoopmanKind)) - {"continuous_graph"}
    modes = text.split("Parameterizations and their guarantees")[1]
    modes = modes.split("Find modes and check them")[0]
    assert set(re.findall(r'``"(\w+)"``', modes)) - {"pernode"} == set(
        get_args(Parameterization)
    )


def test_size_limits_match_the_code() -> None:
    """Numbers in the size table of the limitations page are the ones in the code."""
    from koopman_graph.graph_utils.representation import MAX_ISOTYPIC_NODES
    from koopman_graph.losses.regularization import (
        MAX_ASSEMBLED_EIGREG_SIZE,
        MAX_EXACT_FILTER_NODES,
    )
    from koopman_graph.nn import DENSE_TOPOLOGY_MAX_NODES
    from koopman_graph.operators import MAX_GRAPHON_NODES
    from koopman_graph.operators.joint_stability import (
        MAX_JOINT_LYAPUNOV_SIZE,
        MAX_JOINT_SCHUR_SIZE,
    )

    text = _docs_page("limitations").split("Size limits\n")[1]
    rows = {
        row.split("\n     - ")[0]: " ".join(row.split("\n     - ")[1].split())
        for row in text.split("\n   * - ")[2:]
    }
    penalty = rows["Eigenvalue penalty"]
    assert f"Exact to {MAX_EXACT_FILTER_NODES} nodes" in penalty
    assert f"above :math:`Nd = {MAX_ASSEMBLED_EIGREG_SIZE}`" in penalty
    certificate = rows["``stability_certificate``"]
    assert rf":math:`Nd \le {MAX_JOINT_SCHUR_SIZE}`" in certificate
    assert rf":math:`Nd \le {MAX_JOINT_LYAPUNOV_SIZE}`" in certificate
    for row, limit in (
        ('``topology_head="dense_mlp"``', DENSE_TOPOLOGY_MAX_NODES),
        ("``estimate_graphon``", MAX_GRAPHON_NODES),
        ('``koopman_symmetry="isotypic"``', MAX_ISOTYPIC_NODES),
    ):
        assert rows[row].startswith(f"{limit} nodes"), row


def test_contributing_does_not_freeze_package_version() -> None:
    """CONTRIBUTING must point at __init__.py, not freeze a package version string."""
    text = (_PROJECT_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    assert "src/koopman_graph/__init__.py" in text
    assert _STALE_CONTRIBUTING_VERSION not in text
    match = _FROZEN_PACKAGE_VERSION_ASSIGNMENT.search(text)
    assert match is None, (
        f"frozen __version__ assignment in CONTRIBUTING: {match.group(0)!r}"
    )


def _named_objects(text: str) -> set[str]:
    """Return dotted names that Sphinx roles on a page refer to."""
    roles = re.findall(r":(?:mod|class|func|meth|data):`~?([^`<]+?)(?:\(\))?`", text)
    roles += re.findall(r":(?:mod|class|func|meth|data):`[^`<]+<~?([^`>]+)>`", text)
    return {name for name in roles if name.startswith("koopman_graph")}


def _exists(name: str) -> bool:
    """Return whether a dotted name can be imported or reached by attributes."""
    parts = name.split(".")
    for split in range(len(parts), 0, -1):
        try:
            target: object = importlib.import_module(".".join(parts[:split]))
        except ModuleNotFoundError:
            continue
        for attribute in parts[split:]:
            # Dataclass fields without defaults exist only as annotations.
            fields = getattr(target, "__dataclass_fields__", {})
            if not hasattr(target, attribute) and attribute not in fields:
                return False
            target = getattr(target, attribute, None)
        return True
    return False


def test_every_name_in_the_documentation_exists() -> None:
    """Modules, classes, functions, and methods named on any page are real."""
    missing = [
        f"{path.name}: {name}"
        for path in sorted((_PROJECT_ROOT / "docs" / "source").rglob("*.rst"))
        for name in sorted(_named_objects(path.read_text(encoding="utf-8")))
        if not _exists(name)
    ]
    assert not missing, missing


def test_architecture_page_names_real_files_and_tests() -> None:
    """Paths and private helpers that contributors are sent to are where it says."""
    text = _docs_page("architecture")
    package = _PROJECT_ROOT / "src" / "koopman_graph"
    paths = re.findall(r"``([\w/]+/[\w/]*\.py|[\w/]+\.py)``", text)
    assert len(paths) > 5
    for path in paths:
        root = _PROJECT_ROOT if path.startswith("tests/") else package
        assert (root / path).is_file(), path
    source = "\n".join(path.read_text() for path in package.rglob("*.py"))
    for name in (
        "BaseGNNModule",
        "BoundedCache",
        "MatrixCache",
        "StaticTopologyBatch",
        "_SERIALIZABLE_KOOPMAN_TYPES",
        "_migrate_config",
        "build_koopman",
        "parse_koopman_arg",
        "verify_sha256",
    ):
        assert name in text, f"{name} is no longer on the page; update this test"
        assert re.search(rf"^(?:class |def )?{name}\b", source, re.M), (
            f"{name} is not defined in src/"
        )


def test_joss_paper_narrative_word_count() -> None:
    """The body has 750 to 1750 words, as the JOSS paper format asks."""
    paper_text = (_PROJECT_ROOT / "paper.md").read_text()
    body = re.sub(r"^---\n.*?\n---\n", "", paper_text, count=1, flags=re.S)
    body = re.split(r"^# References\s*$", body, maxsplit=1, flags=re.M)[0]
    n = len(re.findall(r"\b[\w'-]+\b", body))
    assert 750 <= n <= 1750, f"paper.md has {n} words"
    assert not re.search(r"\\url\{\[", paper_text), (
        "malformed hybrid \\url{[...]} markup must not reappear in paper.md"
    )
