# Contributing

Bug reports, questions and pull requests are welcome.

## Development install

```bash
git clone https://github.com/PMBio/torchPP.git torchpp && cd torchpp
uv sync --all-extras --group dev
```

## Tests

There is no CI. Please run the tests that cover your change before you open a pull request.

```bash
pytest tests/unit tests/contract -q                          # fast tier
pytest tests/models/test_terminating_values.py -k my_model   # one model-tier file, scoped
```

The model tests run over every registered model, so the full `tests/models/` tier is
slow and some cells need several GB of memory. We recommend scoping it with `-k` and running
one file at a time. On a laptop, `-n 2` (pytest-xdist) gives enough parallelism.

## Docs

The documentation site is built with MkDocs. Install the pinned tooling in a separate
environment and build with warnings as errors:

```bash
pip install -r docs/requirements.txt
mkdocs build --strict   # writes site/ (git-ignored); `mkdocs serve` previews it locally
```

The notebooks are committed without outputs and the default build does not execute them. To
render them with their plots and printed results, install the package and the `examples` extra
in the same environment and set `TORCHPP_DOCS_EXECUTE`:

```bash
pip install -e ".[examples]"
TORCHPP_DOCS_EXECUTE=true mkdocs build --strict   # runs every notebook on CPU, takes minutes
```

`python scripts/check_notebooks.py` executes all notebooks headless and prints a pass/fail table
with runtimes. Run it after changing the public API.

The API pages are generated from the docstrings (Google style), so a new public function needs
a docstring that states the argument shapes and units.

## Adding a model or a dataset

A new model needs one registry entry, a test configuration and a preset. The parametrized
tests then cover it automatically. See [docs/extending.md](docs/extending.md) for details.

## Style

Keep comments short and instructive. They should describe what the code does now, not how it
got there. Public functions should have a docstring that states the argument shapes.
