"""Large arrays of independent errors: what the help and *Getting started* say to do, against one model of all the values."""
import re

import numpy as np
import pytest
from test_s46_docs import run

import errorcalculus as ec


@pytest.fixture(scope="module")
def page():
    return run("getting-started.md")[0]


def test_the_blocks_and_the_shared_error_against_the_closed_form(page):
    """g·c, c a count of variance c: the variance of a pixel is (0.001 c)² + 4c, that of the mean (0.001 mean c)² + 4 Σc/N²."""
    c, N = page["image"], page["image"].size
    exact = np.sqrt((0.001 * c) ** 2 + 4 * c)
    np.testing.assert_allclose(page["stds"], exact, rtol=1e-13)
    np.testing.assert_allclose(page["light"].std, exact, rtol=1e-13)
    mean = np.sqrt((0.001 * c.mean()) ** 2 + 4 * c.sum() / N ** 2)
    assert np.hypot(page["common"], page["independent"] ** 0.5) / N == pytest.approx(mean, rel=1e-12)
    assert page["light"].mean().std > 20 * mean                       # the shared error is wrong for a mean, as the page says


def test_the_shared_error_gives_the_biases_too():
    v, s = np.linspace(0.5, 2, 12).reshape(3, 4), np.linspace(0.01, 0.2, 12).reshape(3, 4)
    m, one = ec.Model(order=2), ec.Model(order=2)
    a = m.input_array(v, std=s, bias=0.0)
    b = v + s * one.input(0.0, std=1.0, bias=0.0)
    for f in (np.exp, lambda x: x ** 3 / (1 + x), lambda x: np.log(x) * x):
        np.testing.assert_allclose(f(b).std, f(a).std, rtol=1e-13)
        np.testing.assert_allclose(f(b).bias, f(a).bias, rtol=1e-12)


def test_the_help_of_input_array_gives_the_memory():
    said = " ".join(ec.Model.input_array.__doc__.split())
    assert "8 n² bytes" in said and "800 MB for n = 10 000" in said and "twice as much with ``bias_breakdown=True``, three times if a bias is not 0" in said
    n = 200
    for breakdown, bias, times in ((False, 0.0, 8), (False, 0.01, 8), (True, 0.0, 16), (True, 0.01, 24)):
        m = ec.Model(order=2, bias_breakdown=breakdown)
        for a in (m.input_array(np.ones(n), std=0.1, bias=bias), 2 * m.input_array(np.ones(n), std=0.1, bias=bias)):
            held = sum(x.nbytes for x in (a._S, a._B, a._K) if x is not None)
            assert held == times * n ** 2
    assert re.search("Getting started", said)
