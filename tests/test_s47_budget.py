"""``budget``: the table of the contributions, against Table H.1 of the GUM (as read for the page of uncertainty budgets), GTC, and
closed forms."""

import math
import warnings

import numpy as np
import pytest
from _pages import run
from test_g77_metrology_page import STATED, STD, TABLE_H1, VALUES

import errorcalculus as ec


@pytest.fixture(scope="module")
def gauge_block():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return run("examples-metrology.md", stated=STATED)[0]["length"]


def partials():
    """∂l/∂xᵢ at the estimates, by hand: l = (ls (1 + α (θ − δθ)) + d) / D, D = 1 + (α + δα) θ."""
    v = VALUES
    theta, alpha, D = v["theta_mean"] + v["cycle"], v["alpha_s"], 1 + (v["alpha_s"] + v["d_alpha"]) * (v["theta_mean"] + v["cycle"])
    shift = theta - v["d_theta"]
    l = (v["ls"] * (1 + alpha * shift) + v["d_mean"]) / D
    of_theta = (v["ls"] * alpha - l * (alpha + v["d_alpha"])) / D
    return dict(ls=(1 + alpha * shift) / D, d_mean=1 / D, d1=1 / D, d2=1 / D, alpha_s=(v["ls"] * shift - l * theta) / D,
                theta_mean=of_theta, cycle=of_theta, d_alpha=-l * theta / D, d_theta=-v["ls"] * alpha / D)


def test_the_gauge_block_of_the_gum(gauge_block):
    b = ec.budget(gauge_block)
    assert [r.source for r in b.lines] == list(TABLE_H1)
    c = partials()
    for r in b.lines:
        assert r.std == STD[r.source] and round(r.contribution, 1) == TABLE_H1[r.source]
        assert r.sensitivity == pytest.approx(c[r.source], rel=1e-7, abs=1e-9 / STD[r.source])
        assert r.contribution == pytest.approx(abs(c[r.source]) * STD[r.source], rel=1e-7, abs=1e-8)
        assert r.share == pytest.approx((r.contribution / gauge_block.std) ** 2, rel=1e-12)
        assert r.bias is None                                               # not tracked line by line in this model
    assert math.hypot(*(r.contribution for r in b.lines)) == pytest.approx(b.std, rel=1e-12)
    assert sum(r.share for r in b.lines) == pytest.approx(1, rel=1e-12)
    assert (b.value, b.std, b.bias) == (gauge_block.value, gauge_block.std, gauge_block.bias)


@pytest.mark.parity
def test_the_gauge_block_with_gtc(gauge_block):
    gtc = pytest.importorskip("GTC")
    x = {k: gtc.ureal(VALUES[k], STD[k], label=k) for k in VALUES}
    theta, d = x["theta_mean"] + x["cycle"], x["d_mean"] + x["d1"] + x["d2"]
    l = (x["ls"] * (1 + x["alpha_s"] * (theta - x["d_theta"])) + d) / (1 + (x["alpha_s"] + x["d_alpha"]) * theta)
    lines = {r.source: r for r in ec.budget(gauge_block).lines}
    for k in VALUES:
        assert lines[k].contribution == pytest.approx(gtc.component(l, x[k]), rel=1e-6, abs=1e-8)
        assert lines[k].sensitivity == pytest.approx(gtc.rp.sensitivity(l, x[k]), rel=1e-6, abs=1e-8 / STD[k])


def test_the_printed_table():
    """The lines in the order of the declarations."""
    m = ec.Model(order=1)
    time, length = m.input(1.7958, std=2e-3, name="timing"), m.input(0.801, std=5e-4, name="ruler")
    assert str(ec.budget(4 * np.pi ** 2 * length / time ** 2)) == (
        "source     std  sensitivity  contribution    share\n"
        "timing   0.002        -10.9        0.0218   92.7 %\n"
        "ruler   0.0005         12.2       0.00612    7.3 %\n"
        "total                              0.0227  100.0 %")


def test_correlated_inputs_share_a_line():
    """The variance of the group is gᵀ C g; it has no single standard deviation, nor sensitivity."""
    m = ec.Model(order=1)
    C = np.array([[0.04, 0.012], [0.012, 0.09]])
    slope, intercept = m.fitted([2.0, 1.0], C, names=["slope", "intercept"])
    y = m.input(7.0, std=0.1, name="reading")
    fit, reading = ec.budget((y - intercept) / slope).lines
    g = np.array([-3 / 2, -1 / 2])                                          # x = 3
    assert (fit.source, fit.std, fit.sensitivity) == ("fit(slope, intercept)", None, None)
    assert fit.contribution == pytest.approx(math.sqrt(g @ C @ g), rel=1e-12)
    assert (reading.std, reading.sensitivity) == (0.1, pytest.approx(0.5, rel=1e-15))
    printed = str(ec.budget((y - intercept) / slope)).splitlines()[1].split()
    assert printed == ["fit(slope,", "intercept)", "-", "-", f"{fit.contribution:.3g}", f"{100 * fit.share:.1f}", "%"]


def test_the_bias_by_line():
    """x² y + z, by hand: the bias of an input times the sensitivity, and half the second derivative times the variance."""
    m = ec.Model(order=2, bias_breakdown=True)
    x, y = m.input(3.0, std=0.2, bias=0.01, name="x"), m.input(2.0, std=0.1, bias=-0.03, name="y")
    z = m.input(1.0, std=0.0, bias=0.5, name="offset")                       # a systematic error alone: a bias, no variance
    q = x ** 2 * y + z
    b = ec.budget(q)
    assert [r.source for r in b.lines] == ["x", "y", "offset"]
    assert [r.bias for r in b.lines] == pytest.approx([12 * 0.01 + 2 * 0.2 ** 2, 9 * -0.03, 0.5], rel=1e-12)
    assert sum(r.bias for r in b.lines) == pytest.approx(q.bias, rel=1e-12) and b.bias == q.bias
    assert [r.contribution for r in b.lines] == pytest.approx([12 * 0.2, 0.9, 0.0], rel=1e-12)
    assert (b.lines[2].std, b.lines[2].sensitivity, b.lines[2].share) == (None, None, 0.0)
    head, *_, last = str(b).splitlines()
    assert head.split() == ["source", "std", "sensitivity", "contribution", "share", "bias"]
    assert last.split() == ["total", f"{q.std:.3g}", "100.0", "%", f"{q.bias:.3g}"]
    assert len({len(s) for s in str(b).splitlines()}) == 1


def test_a_critical_point():
    """x² at 0: the line is there for its bias, and there is no share of a variance that is 0."""
    m = ec.Model(order=2, bias_breakdown=True)
    b = ec.budget(m.input(0.0, std=0.5, bias=0.0, name="x") ** 2)
    (line,) = b.lines
    assert (line.contribution, line.sensitivity, line.share, line.bias, b.std) == (0.0, 0.0, None, 0.25, 0.0)
    assert str(b).splitlines()[-1].split() == ["total", "0", "-", "0.25"]
    # without the breakdown, nothing tells that x acts: the total alone
    q = ec.Model(order=2).input(0.0, std=0.5, bias=0.0) ** 2
    assert ec.budget(q).lines == () and str(ec.budget(q)).splitlines()[-1].split() == ["total", "0", "-", "0.25"]


def test_what_is_refused():
    m = ec.Model(order=1)
    a = m.input_array([1.0, 2.0], std=0.1, name="a")
    with pytest.raises(ec.InputError, match="one quantity.*element"):
        ec.budget(a)
    with pytest.raises(ec.InputError, match="one quantity"):
        ec.budget(3.0)
    assert [r.source for r in ec.budget(a.sum()).lines] == ["a[0]", "a[1]"]
