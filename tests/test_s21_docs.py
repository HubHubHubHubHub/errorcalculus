"""The front pages. README: every printed value of the example of layer 3 is computed exactly by SymPy, outside the
library; its first computation prints what is written. Index of the documentation: its first example against closed forms, and
the pages in its table of contents."""
import ast
import contextlib
import io
import math
import pathlib
import re

import pytest

sp = pytest.importorskip("sympy")

from _pages import DOCS, FENCE, after, run  # noqa: E402

from errorcalculus import structures as st  # noqa: E402
from errorcalculus.errors import BoundaryError  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md"]


def _exact():
    x = sp.symbols("x", real=True)
    f = x ** 3
    gamma = sp.diff(f, x) ** 2                                   # Γ[u] = u′² under N(0, 1)
    gen = sp.diff(f, x, 2) / 2 - x * sp.diff(f, x) / 2          # A u = ½ u″ − ½ x u′
    p = sp.exp(-x ** 2 / 2) / sp.sqrt(2 * sp.pi)
    energy = sp.integrate(gamma * p, (x, -sp.oo, sp.oo)) / 2
    h = sp.Rational(1, 2)
    return gamma.subs(x, h), gen.subs(x, h), energy


def test_the_exact_values_of_the_example():
    g, a, e = _exact()
    assert (g, a, e) == (sp.Rational(9, 16), sp.Rational(21, 16), sp.Rational(27, 2))


def test_the_library_gives_the_exact_values_of_the_example():
    g, a, e = (float(t) for t in _exact())
    S = st.ornstein_uhlenbeck()
    f = lambda x: x ** 3                                         # noqa: E731
    assert S.gamma(f, at=0.5) == g
    assert S.bias(f, at=0.5) == a
    assert S.local_bias(f, at=0.5) == a
    E = S.energy(f)
    assert E.status == "checked" and E.value == pytest.approx(e, rel=1e-13)
    assert round(E.value, 12) == e


def test_the_uniform_law_refuses_the_bias_of_the_identity():
    U = st.uniform(0.0, 1.0, gamma=1.0)
    assert U.local_bias(lambda x: x, at=0.3) == 0.0
    with pytest.raises(BoundaryError):
        U.bias(lambda x: x, at=0.3)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_pages_print_these_values(page):
    text = page.read_text(encoding="utf-8")
    for line in ("print(S.gamma(f, at=0.5))           # 0.5625", "print(S.bias(f, at=0.5))            # 1.3125",
                 "# 13.5 checked", "print(U.local_bias(lambda x: x, at=0.3))       # 0.0", "# BoundaryError",
                 "9/16", "21/16", "27/2"):
        assert line in text, line


def test_the_first_computation_of_the_readme():
    """Each output is written in the comment of its line: print(f) character for character, the other numbers to 1e-9."""
    blocks = FENCE.findall((ROOT / "README.md").read_text(encoding="utf-8"))
    code = next(text for kind, text in blocks if "print(f.value, f.std)" in text)
    ns, seen = {}, []
    for node in ast.parse(code).body:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(ast.Module([node], []), "README.md", "exec"), ns)
        if out.getvalue():
            written = code.splitlines()[node.end_lineno - 1].partition("  # ")[2]
            assert after(out.getvalue().strip(), written) is not None, (written, out.getvalue())
            seen.append((ast.unparse(node), written))
    assert seen[0] == ("print(f)", str(ns["f"])) and seen[1][0] == "print(f.value, f.std)" and len(seen) == 6


def test_the_first_example_of_the_index():
    ns, checked = run("index.md")
    assert checked == 1
    e = math.exp(0.3)                                            # f = x e^{y/10} at (2, 3): f_x, f_y, f_yy by hand
    assert ns["f"].value == pytest.approx(2 * e, rel=1e-14)
    assert ns["f"].std == pytest.approx(math.hypot(0.1 * e, 0.2 * 0.2 * e), rel=1e-14)
    assert ns["f"].bias == pytest.approx(0.02 * e * 0.2 ** 2 / 2, rel=1e-13)


def test_the_register_has_every_number_and_cites_files_that_exist():
    text = (DOCS / "GUARANTEES.md").read_text(encoding="utf-8")
    rows = [int(k) for k in re.findall(r"^\| G(\d+) \|", text, re.M)]
    unassigned = {int(k) for k in re.findall(r"^The number G(\d+) is not assigned\.$", text, re.M)}
    assert unassigned <= {80}
    assert sorted([*rows, *unassigned]) == list(range(1, max(rows) + 1))      # no number missing, none given twice
    cited = set(re.findall(r"`(tests/[^`]*)`", text))
    assert cited and not [f for f in cited if not list(ROOT.glob(f))]


def test_every_page_is_in_the_table_of_contents_once():
    trees = re.findall(r"```{toctree}\n(.*?)```", (DOCS / "index.md").read_text(encoding="utf-8"), re.S)
    names = [line for tree in trees for line in tree.splitlines() if line and not line.startswith(":")]
    assert sorted(names) == sorted(p.stem for p in DOCS.glob("*.md") if p.stem != "index")
