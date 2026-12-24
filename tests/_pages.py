"""Runs a page of the documentation and checks what it prints.

Every ``python`` block runs, statement by statement, in one namespace. A printed value must be written in the page: in
the comment that follows the statement, or in the ``text`` block that follows the code. A printed value that is written
nowhere is an error.

What a comment says besides a printed value is not computed here: the rest of a comment after the value, and any other
comment that contains a digit, must be listed in ``stated`` by the test, which answers for them. The prose, the Markdown
tables and the numbers of sections are not read at all: the test of the page must check them itself."""

import ast
import contextlib
import io
import math
import re
import tokenize
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?")
FENCE = re.compile(r"```(\w+)\n(.*?)```", re.S)


def text(page):
    """The page, its line breaks replaced by spaces: a sentence can be searched for."""
    return re.sub(r"\s+", " ", (DOCS / page).read_text(encoding="utf-8"))


def agree(printed, written):
    """The same words and numbers (to 1e-9; 0 is 0), whatever the spaces."""
    words, given = (re.sub(r"\s", "", NUMBER.sub("#", s)) for s in (printed, written))
    a, b = NUMBER.findall(printed), NUMBER.findall(written)
    return given == words and len(a) == len(b) and all(math.isclose(float(u), float(v), rel_tol=1e-9) for u, v in zip(a, b))


def after(printed, written):
    """What ``written`` adds after the printed value, or None if it does not begin with it."""
    ends = [i for i in range(len(written), 0, -1) if agree(printed, written[:i])]
    return written[ends[0]:].strip(" ,:") if ends else None


def run(page, language="python", ns=None, stated=()):
    """Runs the blocks of this language; returns the namespace and the number of outputs compared."""
    ns, checked, said = {} if ns is None else ns, 0, set()
    blocks = FENCE.findall((DOCS / page).read_text(encoding="utf-8"))
    for i, (kind, block) in enumerate(blocks):
        if kind != language:
            continue
        comments = {k.start[0]: k.string.lstrip("# ") for k in tokenize.generate_tokens(io.StringIO(block).readline)
                    if k.type == tokenize.COMMENT}
        rest = io.StringIO()
        for node in ast.parse(block).body:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(ast.Module([node], []), page, "exec"), ns)
            if out.getvalue() and node.end_lineno in comments:
                written = comments.pop(node.end_lineno)
                tail = after(out.getvalue(), written)
                assert tail is not None, (page, written, out.getvalue())
                said |= {tail} - {""}
                checked += 1
            else:
                rest.write(out.getvalue())
        said |= {c for c in comments.values() if re.search(r"\d", c)}
        if rest.getvalue():
            follows = blocks[i + 1] if i + 1 < len(blocks) else ("", "")
            assert follows[0] == "text", (page, "printed and written nowhere", rest.getvalue())
            assert agree(rest.getvalue(), follows[1]), (page, follows[1], rest.getvalue())
            checked += 1
    assert said == set(stated), (page, "comments that no output confirms", said ^ set(stated))
    return ns, checked
