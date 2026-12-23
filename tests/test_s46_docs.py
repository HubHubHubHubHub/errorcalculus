"""The pages on external solvers and for users of uncertainties, and *Getting started*: every block runs, statement by
statement, and every value printed next to a comment is the value of the comment."""

import ast
import contextlib
import io
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import errorcalculus as ec

DOCS = Path(__file__).resolve().parents[1] / "docs"
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?")


def _agree(printed, comment, rtol=1e-9):
    """The comment gives the output, possibly followed by an explanation: numbers to rtol, the text around them equal."""
    text, given = (re.sub(r"\s", "", NUMBER.sub("#", s)) for s in (printed, comment))
    a, b = NUMBER.findall(printed), NUMBER.findall(comment)
    return given.startswith(text) and all(math.isclose(float(u), float(v), rel_tol=rtol, abs_tol=1e-15)
                                          for u, v in zip(a, b))


def run(page, language="python"):
    """Runs the page; returns the namespace and the number of values checked."""
    ns, checked = {}, 0
    for block in re.findall(rf"```{language}\n(.*?)```", (DOCS / page).read_text(encoding="utf-8"), re.S):
        lines = block.splitlines()
        for node in ast.parse(block).body:
            comment = lines[node.end_lineno - 1].encode()[node.end_col_offset:].decode().strip().lstrip("#").strip()
            code = compile(ast.Module([node], []), page, "exec")
            refused = re.match(r"(\w+Error):", comment)
            if refused:
                with pytest.raises(getattr(ec, refused.group(1))):
                    exec(code, ns)
                checked += 1
                continue
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(code, ns)
            if buf.getvalue() and comment:
                # numerical derivatives (wrap without a gradient): the last digits depend on the sine of the platform
                rtol = 1e-6 if "print(h(u, t))" in lines[node.end_lineno - 1] else 1e-9
                assert _agree(buf.getvalue(), comment, rtol), (page, lines[node.end_lineno - 1], buf.getvalue())
                checked += 1
    return ns, checked


def test_the_comparison_of_this_file():
    assert _agree("1.5 agreement\n", "1.5 agreement, a word") and _agree("[1. 2.]", "[1.0  2.0]")
    assert _agree("1.5", "1.5000001", 1e-6) and not _agree("1.5", "1.5000001")
    assert not _agree("1.5", "1.51") and not _agree("agreement", "undetermined") and not _agree("1.5 2", "1.5")


@pytest.mark.parametrize("page,least", [("external-solver.md", 9), ("coming-from-uncertainties.md", 10),
                                        ("getting-started.md", 17)])
def test_every_printed_value_is_the_one_written(page, least):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, checked = run(page)
    assert checked >= least


def test_what_the_bias_means():
    """The square of *Getting started*, by hand: side 2, measured 1.5 or 2.5. The mean of the areas computed is value + bias;
    each area minus the bias computed at its own measurement is right on average, plus the bias is wrong by twice the bias.
    Then a function that is not quadratic, with an input that has a bias of its own: the rule holds to the second order."""
    page = (DOCS / "getting-started.md").read_text(encoding="utf-8")
    areas = [1.5 ** 2, 2.5 ** 2]
    mean, bias = sum(areas) / 2, 0.5 ** 2                                        # ½ · 2 · σ²
    assert (areas, mean, mean - 2 ** 2) == ([2.25, 6.25], 4.25, bias)
    q = ec.Model(order=2).input(2.0, std=0.5, bias=0.0) ** 2
    assert (q.value, q.bias, q.summary().corrected_value) == (4.0, bias, mean)
    assert sum(a - bias for a in areas) / 2 == 4.0 and [a + bias for a in areas] == [2.5, 6.5] and mean + bias == 4.5
    for said in ("The areas computed are 2.25 and 6.25.", "too large by 0.25", "would give 2.5 and 6.5, of mean 4.5"):
        assert said in page
    s, b = 0.01, 2e-4                                                            # errors b ± s, about the true value 1
    results = [ec.exp(ec.Model(order=2).input(1 + b + h, std=s, bias=b)) for h in (-s, s)]
    raw, minus, plus = (sum(r.value + k * r.bias for r in results) / 2 - math.e for k in (0, -1, 1))
    assert abs(minus) < 0.01 * raw and plus == pytest.approx(2 * raw, rel=0.01)


def test_the_blocks_of_uncertainties():
    pytest.importorskip("uncertainties")
    assert run("coming-from-uncertainties.md", "py")[1] == 2


def test_the_solver_page_against_a_closed_form():
    """The exact solution of −(k u′)′ = q is quadratic on each piece, and the finite differences are exact at the nodes:
    the derivatives of the page against those of this closed form, at 40 digits."""
    mpmath = pytest.importorskip("mpmath")
    ns, _ = run("external-solver.md")

    def exact(*k):
        """u(1/2), from the flux k u′ = s − q x and u(0) = u(1) = 0."""
        q, e = mpmath.mpf(10), [mpmath.mpf(i) / 4 for i in range(5)]
        inverse = [(e[i + 1] - e[i]) / k[i] for i in range(4)]
        moment = [q * (e[i + 1] ** 2 - e[i] ** 2) / 2 / k[i] for i in range(4)]
        s = sum(moment) / sum(inverse)
        return s * sum(inverse[:2]) - sum(moment[:2])

    with mpmath.workdps(40):
        k0 = [mpmath.mpf(float(v)) for v in ns["k0"]]
        value = float(exact(*k0))
        g = [float(mpmath.diff(exact, k0, tuple(int(i == j) for j in range(4)))) for i in range(4)]
        H = [[float(mpmath.diff(exact, k0, tuple(int(i == a) + int(j == a) for a in range(4)))) for j in range(4)]
             for i in range(4)]
    assert ns["temperature"](ns["k0"]) == pytest.approx(value, rel=1e-11)
    np.testing.assert_allclose(ns["gradient"](ns["k0"]), g, rtol=1e-9)
    C = np.outer(ns["std"], ns["std"]) * ns["corr"]
    assert ns["T2"].gamma == pytest.approx(g @ C @ g, rel=1e-9)
    assert ns["T2"].bias == pytest.approx(0.5 * np.sum(np.array(H) * C), rel=1e-8)
    assert ns["T"].bias == pytest.approx(ns["T2"].bias, rel=1e-5)
