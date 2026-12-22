# Contributing to KoopmanGraph

Bug reports, documentation fixes, tests, and new features are welcome. This page says how to
set up, what to run before a pull request, and how releases are made. The project follows the
[Contributor Covenant](CODE_OF_CONDUCT.md).

## Support

| You have | Go to |
|---|---|
| A question about using the library or choosing a model | [GitHub Discussions](https://github.com/tjkessler/KoopmanGraph/discussions) |
| A crash, a wrong result, or a failed install | [Bug report](https://github.com/tjkessler/KoopmanGraph/issues/new?template=bug_report.yml), with a short script that shows it |
| An idea for a feature or an API change | [Feature request](https://github.com/tjkessler/KoopmanGraph/issues/new?template=feature_request.yml) |
| A security problem | The private channel in [SECURITY.md](SECURITY.md), not a public issue |

The [FAQ](https://koopmangraph.readthedocs.io/en/latest/faq.html) covers common problems. One
person maintains the project, so answers can take a while.

## Set up

You need Python 3.10, 3.11, or 3.12.

```bash
git clone https://github.com/tjkessler/KoopmanGraph.git
cd KoopmanGraph
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install          # optional: checks format and lint on every commit
```

With [uv](https://docs.astral.sh/uv/), `uv sync --extra dev` replaces the `venv` and
`pip install` lines.
Prefix the commands below with `uv run`. uv installs the CPU build of PyTorch, as the tests
do; the [installation guide](https://koopmangraph.readthedocs.io/en/latest/installation.html)
explains GPU builds.

Tests for optional packages are skipped when the package is missing. To run them, install the
matching extra, for example `pip install -e ".[dev,mpc,rl,symmetry]"`.

## Running checks locally

```bash
ruff check src/ tests/
ruff format src/ tests/
pytest tests/ -n auto
```

While you work, run only the folder that matches your change, for example
`pytest tests/operators`. Continuous integration also requires 90% coverage of lines and
branches:

```bash
pytest tests/ -n auto --cov=koopman_graph --cov-report=term-missing --cov-fail-under=90
```

Tests that start several processes are off by default. Turn them on with
`KOOPMAN_GRAPH_DISTRIBUTED_TESTS=1`. On a machine with an NVIDIA or Apple GPU, also run
`pytest tests/known_answers/test_gpu.py`; continuous integration has no GPU.

If you change a tutorial notebook, run it in full and save its output, then rebuild the
gallery:

```bash
pip install -e ".[dev,examples,mpc]" jupyterlab
jupyter nbconvert --to notebook --execute --inplace examples/01_synthetic_graph.ipynb
python docs/figures/gallery.py
pytest tests/package/test_notebooks.py
```

Do not save notebooks with `pytest --nbmake --overwrite`. Under pytest they run with small
settings, so that continuous integration is fast, and their numbers mean nothing. Compare
every number in the text with the new output.

Notebook 15 skips its reinforcement-learning part without the `rl` extra.

## Documentation

```bash
pip install -e ".[docs]"
cd docs && make html        # then open build/html/index.html
```

Warnings count as errors here and in continuous integration.

The Python blocks in the README, the quickstart, the data page, the FAQ, and the guides are
run by the tests, and their printed output is compared with the page. After changing one,
run:

```bash
pytest tests/package/test_docs_code.py tests/package/test_guide_code.py
KOOPMAN_GRAPH_FULL_DOCS=1 pytest tests/package/test_docs_code.py   # trains as written
```

Every number in the documentation must come from code or a results file in the repository.

## What a change needs

- **A test.** A bug fix needs a test that fails without it. A new method needs a test against
  a case with a known answer, not only checks of shapes; see `tests/known_answers/`. Tests
  live in the folder of `tests/` that matches the package.
- **A docstring** in NumPy style with parameters, returns, and units where they apply.
- **A line in [CHANGELOG.md](CHANGELOG.md)** under `[Unreleased]` when users will notice it.
- **Light imports.** `import koopman_graph` must not load optional packages. Import SciPy,
  Cantera, and the like inside the function that needs them. A test checks this.

The [architecture page](docs/source/architecture.rst) describes how the packages depend on
each other. Read it before you move modules or change what the top level exports.

## Pull requests

1. Fork the repository and branch from `main`.
2. Make the change and run the checks above.
3. Open a pull request against `main` and fill in the template.
4. Wait for the check named `ci`, which combines the jobs below. It must pass before a merge.

| Job | What it runs | When |
|---|---|---|
| `lint` | Ruff | Changes to `src/`, `tests/`, or the build files |
| `test` | All tests on Linux, Python 3.10 to 3.12, with coverage on 3.12 | Changes to `src/`, `tests/`, `scripts/`, or `benchmarks/` |
| `test (macos-3.12)` | Tests on macOS, without the slow, multi-process, and Ray ones | As above |
| `notebooks` | Some tutorials on a pull request, all of them on `main` | Changes to `examples/` or `src/` |
| `docs` | Sphinx, warnings as errors | Changes to `docs/`, `README.md`, or `src/` |
| `benchmark-smoke` | Checks the benchmark manifests; trains nothing | Changes to the benchmark files or their code |

## Releases (maintainers)

Versions follow [Semantic Versioning](https://semver.org/). Before 1.0, a minor release may
break the API; the changelog then says how to migrate. The version is set in one place,
`src/koopman_graph/__init__.py`.

1. Open a pull request that sets the new version there and in `CITATION.cff`, `paper.bib`,
   and the README citation. Their title must be the title of the Zenodo record they point to:
   to rename the software citation, change it here, so that the new record gets it too. The
   pull request also moves the `[Unreleased]` notes in `CHANGELOG.md` under the new
   version. `pytest tests/package/test_docs.py` checks that they agree.
   While `[Unreleased]` has entries, the README, the landing page, and the installation page
   tell readers to install from the repository. A test asks you to change that back to
   `pip install koopman-graph` in this pull request.
2. When `main` is green, create a GitHub release with the tag `X.Y.Z`, without a `v`.
3. The release workflow repeats lint, the tests on Linux with Python 3.12, and the
   documentation build, and builds the package. Approve the `pypi`
   environment to publish it. Publishing uses PyPI's trusted publishers, so there is no token
   to manage.
4. Zenodo archives the release and assigns a DOI. Update it in `CITATION.cff`, `paper.bib`,
   `paper.md`, and the README in a second pull request.
5. Check the result in a new environment: `pip install koopman-graph==X.Y.Z`.

**Checkpoints.** Saved models carry a `format_version`. A change that breaks old files must
raise `FORMAT_VERSION` in `src/koopman_graph/serialization.py` and either migrate them in
`_migrate_config` or reject them with a clear message.

## License

Contributions are licensed under the [Apache License 2.0](LICENSE), like the project.
