"""Check that ``import errorcalculus`` loads the installed package, not the source tree (used by the CI)."""

import pathlib
import sys

import errorcalculus

path = pathlib.Path(errorcalculus.__file__).resolve()
source_tree = pathlib.Path(__file__).resolve().parent.parent / "src"
print(f"errorcalculus {errorcalculus.__version__} imported from {path}")
if source_tree in path.parents:
    sys.exit("errorcalculus was imported from the source tree, not from the installed wheel")

from importlib.metadata import version  # noqa: E402

if version("errorcalculus") != errorcalculus.__version__:
    sys.exit(f"the installed metadata says {version('errorcalculus')}, the package {errorcalculus.__version__}")
