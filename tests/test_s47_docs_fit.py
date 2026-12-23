"""The page *From a fit to a result*: every block runs and prints what it says (those of SciPy and lmfit when they are
installed); its bias, and the direction of the correction, against a simulation of its own and the other parametrisation."""

import ast
import contextlib
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from test_s46_docs import _agree

import errorcalculus as ec

PAGE = (Path(__file__).resolve().parents[1] / "docs" / "from-a-fit.md").read_text(encoding="utf-8")


def run(language, ns):
    """Runs the blocks of a language; returns the number of printed values, each equal to its comment."""
    checked = 0
    for block in re.findall(rf"```{language}\n(.*?)```", PAGE, re.S):
        for node in ast.parse(block).body:
            line = block.splitlines()[node.end_lineno - 1]
            comment = line.encode()[node.end_col_offset:].decode().strip().lstrip("#").strip()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(ast.Module([node], []), "from-a-fit.md", "exec"), ns)
            if out.getvalue() and comment:
                assert _agree(out.getvalue(), comment), (line, out.getvalue())
                checked += 1
            elif out.getvalue():
                assert out.getvalue().strip() in PAGE
    return checked


@pytest.fixture(scope="module")
def page():
    ns = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run("python", ns) == 11
    return ns


def test_the_blocks_of_scipy_and_lmfit(page):
    pytest.importorskip("scipy")
    pytest.importorskip("lmfit")
    assert run("py", dict(page)) == 2


def test_the_words_of_the_page(page):
    h = page["half_life"]
    assert 550 < (h.std / h.bias) ** 2 < 650 and round(100 * h.bias / h.std) == 4
    assert 1.9 < page["without"].bias / h.bias < 2.1
    assert h.summary().assumed_zero_bias == () and page["without"].summary().assumed_zero_bias
    s = h.summary()
    assert s.corrected_value == pytest.approx(h.value + h.bias, rel=1e-14)       # not the correction of the page


def test_the_bias_does_not_depend_on_the_parametrisation(page):
    """Fitted with (a, T) as parameters, T = ln 2 / k, the bias of the estimate of T is the one that errorcalculus finds
    from (a, k): the derivatives of the model with respect to (a, T) by SymPy, and the formula entry by entry."""
    sp = pytest.importorskip("sympy")
    a, T, t = sp.symbols("a T t", positive=True)
    f, p = a * sp.exp(-sp.log(2) * t / T), (a, T)
    at = {a: page["popt"][0], T: page["half_life"].value}
    J = np.array([[float(sp.diff(f, u).subs(at).subs(t, s)) for u in p] for s in range(8)])
    H = np.array([[[float(sp.diff(f, u, v).subs(at).subs(t, s)) for v in p] for u in p] for s in range(8)])
    C = np.linalg.inv(J.T @ J) * 0.25
    b = -0.5 * np.linalg.solve(J.T @ J, J.T @ np.array([np.trace(C @ h) for h in H]))
    assert b[1] == pytest.approx(page["half_life"].bias, rel=1e-9)
    assert C[1, 1] == pytest.approx(page["half_life"].gamma, rel=1e-9)


def simulate(truth, sigma, draws, seed=47):
    """Gauss–Newton on (a, k) for many series, written apart from the page (2 × 2 normal equations by hand)."""
    t = np.arange(8.0)
    y = truth[0] * np.exp(-truth[1] * t) + sigma * np.random.default_rng(seed).standard_normal((draws, 8))
    a, k = np.full(draws, truth[0]), np.full(draws, truth[1])
    for _ in range(25):
        e = np.exp(-np.outer(k, t))
        r, d = y - a[:, None] * e, -a[:, None] * t * e
        A, B, D = np.sum(e * e, 1), np.sum(e * d, 1), np.sum(d * d, 1)
        u, v = np.sum(e * r, 1), np.sum(d * r, 1)
        det = A * D - B * B
        da, dk = (D * u - B * v) / det, (A * v - B * u) / det
        a, k = a + da, k + dk
    assert np.max(np.abs(dk)) < 1e-6
    e = np.exp(-np.outer(k, t))
    d = -a[:, None] * t * e
    A, B, D = np.sum(e * e, 1), np.sum(e * d, 1), np.sum(d * d, 1)
    det = A * D - B * B
    caa, cak, ckk = sigma**2 * D / det, -sigma**2 * B / det, sigma**2 * A / det
    m = -2 * cak[:, None] * t * e + ckk[:, None] * a[:, None] * t**2 * e
    u, v = np.sum(e * m, 1), np.sum(d * m, 1)
    ba, bk = -0.5 * (D * u - B * v) / det, -0.5 * (A * v - B * u) / det
    return (a, k), (caa, cak, ckk), (ba, bk)


def test_the_estimates_and_the_correction_against_200_000_fits(page):
    """The mean of the errors of the estimates is ``bias``; the value minus the bias is nearer to the truth on average, the
    value plus the bias is farther. Half the noise of the page, so that the terms of order 4 are below the dispersion."""
    truth, sigma, n = page["popt"], 0.25, 200_000
    (a, k), (caa, cak, ckk), (ba, bk) = simulate(truth, sigma, n)
    C = page["pcov"] / 4
    b = page["estimate_bias"](truth, C, sigma)
    for estimates, true, variance, bias in ((a, truth[0], C[0, 0], b[0]), (k, truth[1], C[1, 1], b[1])):
        assert abs(estimates.mean() - true - bias) < 4 * (variance / n) ** 0.5
        assert estimates.var() == pytest.approx(variance, rel=0.03)
    q = ec.log(2.0) / ec.Model(order=2).fitted(truth, C, bias=b)[1]
    T, T0, error = np.log(2) / k, np.log(2) / truth[1], q.std / n**0.5
    assert q.bias > 8 * error                                     # the simulation can see it
    assert abs(T.mean() - T0 - q.bias) < 4 * error
    bias = -np.log(2) / k**2 * bk + np.log(2) / k**3 * ckk          # the bias computed at each estimate, as a user does
    i = 7
    own = ec.Model(order=2).fitted([a[i], k[i]], [[caa[i], cak[i]], [cak[i], ckk[i]]], bias=[ba[i], bk[i]])
    assert (ec.log(2.0) / own[1]).bias == pytest.approx(bias[i], rel=1e-9)
    assert abs((T - bias).mean() - T0) < 4 * error < abs((T + bias).mean() - T0)


def test_the_scaled_deviation_is_known_to_one_over_root_two_nu():
    """30 000 straight lines through 8 points, σ estimated: the dispersion of √(χ²/ν) is about 1/√(2ν) = 0.29 (0.283
    exactly), and the scaled matrix is right on average."""
    x, y = np.arange(8.0), np.random.default_rng(2).standard_normal((30_000, 8))
    p, residuals = np.polyfit(x, y.T, 1, full=True)[:2]
    s = np.sqrt(residuals / 6)
    assert s.std() == pytest.approx(1 / 12**0.5, abs=0.01)
    assert np.mean(s**2) * np.linalg.inv(np.vander(x, 2).T @ np.vander(x, 2))[0, 0] == pytest.approx(p[0].var(), rel=0.04)
