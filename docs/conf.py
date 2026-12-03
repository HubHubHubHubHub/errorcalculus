"""Sphinx configuration of the errorcalculus documentation."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import errorcalculus  # noqa: E402

project = "errorcalculus"
author = "Victor Rabiet"
copyright = "2026, Victor Rabiet"
release = errorcalculus.__version__
version = ".".join(release.split(".")[:2])

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "myst_parser",
]
# The inventory of each site is downloaded; if the site does not answer, the file kept in _inventories/ is used instead, so
# that the build (where a warning is an error) does not depend on the availability of either site. Those files are plain
# text (format 1) and hold only the references that the documentation needs.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", (None, "_inventories/python.inv")),
    "numpy": ("https://numpy.org/doc/stable", (None, "_inventories/numpy.inv")),
}
intersphinx_timeout = 20
intersphinx_cache_limit = 0  # otherwise an incremental build reads the local file although the site answers
nitpicky = True
# words of NumPy-style type fields ("order : 1 or 2", "name : str, optional"), not classes
nitpick_ignore = [("py:class", "1"), ("py:class", "2"), ("py:class", "optional")]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "_inventories"]

autodoc_member_order = "bysource"
autodoc_typehints = "signature"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}
napoleon_numpy_docstring = True
napoleon_google_docstring = False
napoleon_use_ivar = True  # "Attributes" sections as fields, not duplicates of the documented properties

html_theme = "furo"
html_title = f"errorcalculus {release}"
