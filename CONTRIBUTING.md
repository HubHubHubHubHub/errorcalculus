# Contributing to errorcalculus

errorcalculus is maintained by one person. Reports, questions and proposals are welcome, and every one is read.

## Reporting a problem

Open an issue: <https://github.com/HubHubHubHubHub/errorcalculus/issues>. Give the version
(`errorcalculus.__version__`), the Python and NumPy versions, the operating system and the shortest code that shows
the problem.

The most valuable report is a **wrong number returned without an error**: a sharp, an error variance or a bias that
differs from the chain rule, or a nan or inf returned in silence. Please report it even if you are not sure.

Support is given on a best-effort basis, through the issue tracker only.

## Proposing a change

1. For anything beyond a typo, open an issue first and describe the change.
2. Then open a pull request against `main`, focused on one change; say in its description what changes for a user.
3. Add a line under the first section, marked "unreleased", of [CHANGELOG.md](CHANGELOG.md).
4. Code, comments, messages and documentation are in English.
5. Contributions are accepted under the license of the project, BSD-3-Clause ([LICENSE](LICENSE)).

**The rule every change must keep: no guarantee weakens silently.** Each guarantee of
[docs/GUARANTEES.md](docs/GUARANTEES.md) is checked by a named test file. A change that alters a guarantee changes
the register and the changelog in the same pull request.

## Running the tests

From a clone of the repository:

```sh
python -m venv .venv
.venv/bin/python -m pip install -e '.[test]'
.venv/bin/python -m pytest
```

On Windows, use `.venv\Scripts\python`. The parity tests (guarantee G15) run only where the compared libraries are
installed:

```sh
.venv/bin/python -m pip install -e '.[test,parity]'
.venv/bin/python -m pytest -m parity
```

## Building the documentation

```sh
.venv/bin/python -m pip install -e '.[docs]'
.venv/bin/python -m sphinx -n -W --keep-going -b html docs docs/_build/html
```

References to Python and NumPy are resolved with the inventories of their sites (`objects.inv`), or with the files of
`docs/_inventories/` when a site does not answer. Those files are plain text and list only the references that the build
needs: a new reference to NumPy needs a line there (name, type, page).

## Exceptions

The exceptions are defined in `src/errorcalculus/errors.py` and carry the module name `errorcalculus`, their public
path. The consequence is accepted: `inspect.getsource(errorcalculus.DomainError)` raises `OSError` (read the file
instead). A new exception is added to `errors.__all__`, to [docs/api.md](docs/api.md) and to `tests/test_api_names.py`,
which compares the three lists.

## Versions

The 0.x series has no stable API, but most names of the root of the package are not changed without a transition: the rule, the list and the exceptions are in
[docs/api.md](docs/api.md), and `tests/test_s50_messages.py` checks that each name exported, except `__version__`, is in one or the other. Versions follow `MAJOR.MINOR.PATCH`; each release is tagged `vX.Y.Z` and listed in
the changelog. When a tag is pushed, the `release` workflow runs the whole `ci` workflow on the tagged commit, builds
the distributions from the tag and tests the wheel, and publishes to PyPI by trusted publishing (no token) only if all
of that succeeds. A tag is still pushed only once `ci` has passed on `main`: a published tag does not move.
