"""Runs a page of the documentation and checks what it prints.

Every ``python`` block runs, statement by statement, in one namespace. A printed value must be written in the page: in
the comment that follows the statement, or in the ``text`` block that follows the code. A printed value that is written
nowhere is an error."""

import ast
import contextlib
import io
import math
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?")
FENCE = re.compile(r"```(\w+)\n(.*?)```", re.S)


def text(page):
    """The page, its line breaks replaced by spaces: a sentence can be searched for."""
    return re.sub(r"\s+", " ", (DOCS / page).read_text(encoding="utf-8"))


def agree(printed, written, whole=False):
    """The same words and numbers (to 1e-9), whatever the spaces; ``written`` may go on with an explanation, unless whole."""
    words, given = (re.sub(r"\s", "", NUMBER.sub("#", s)) for s in (printed, written))
    a, b = NUMBER.findall(printed), NUMBER.findall(written)
    return ((given == words) if whole else given.startswith(words)) and len(b) >= len(a) and all(
        math.isclose(float(u), float(v), rel_tol=1e-9, abs_tol=1e-15) for u, v in zip(a, b))


def run(page, language="python", ns=None):
    """Runs the blocks of this language; returns the namespace and the number of outputs compared."""
    ns, checked = {} if ns is None else ns, 0
    blocks = FENCE.findall((DOCS / page).read_text(encoding="utf-8"))
    for i, (kind, block) in enumerate(blocks):
        if kind != language:
            continue
        lines, rest = block.splitlines(), io.StringIO()
        for node in ast.parse(block).body:
            comment = lines[node.end_lineno - 1].encode()[node.end_col_offset:].decode().strip().lstrip("#").strip()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(ast.Module([node], []), page, "exec"), ns)
            if out.getvalue() and comment:
                assert agree(out.getvalue(), comment), (page, lines[node.end_lineno - 1], out.getvalue())
                checked += 1
            else:
                rest.write(out.getvalue())
        if rest.getvalue():
            follows = blocks[i + 1] if i + 1 < len(blocks) else ("", "")
            assert follows[0] == "text", (page, "printed and written nowhere", rest.getvalue())
            assert agree(rest.getvalue(), follows[1], whole=True), (page, follows[1], rest.getvalue())
            checked += 1
    return ns, checked
