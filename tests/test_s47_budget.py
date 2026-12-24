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
    assert math.hypot(*(r.contribution for r in b.lines)) == pytest.approx(b.quantity.std, rel=1e-12)
    assert sum(r.share for r in b.lines) == pytest.approx(1, rel=1e-12)
    assert b.quantity is gauge_block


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
        "result: 9.806 ± 0.023\n"
        "source     std  sensitivity  contribution  share of variance\n"
        "timing   0.002        -10.9        0.0218             92.7 %\n"
        "ruler   0.0005         12.2       0.00612              7.3 %\n"
        "total                              0.0227            100.0 %")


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
    printed = str(ec.budget((y - intercept) / slope)).splitlines()[2].split()
    assert printed == ["fit(slope,", "intercept)", "-", "-", f"{fit.contribution:.3g}", f"{100 * fit.share:.1f}", "%"]


def test_the_name_of_a_group_and_its_members():
    """``contributions`` and ``groups`` know the name of the group alone; the table adds the inputs."""
    m, C = ec.Model(order=1), np.eye(2) + 0.5
    x, y = m.correlated([1.0, 2.0], cov=C, names=["x", "y"])
    u, v = m.correlated([1.0, 2.0], cov=C, names=["u", "v"], group="balance")
    many = m.correlated(np.zeros(6), cov=np.eye(6), names=list("abcdef"))
    single, = m.correlated([1.0], cov=[[0.04]], names=["single"])
    q = x + y + u + v + sum(many) + single
    b = ec.budget(q)
    assert [r.source for r in b.lines] == ["c0", "balance", "c1", "c2"] == list(ec.contributions(q))
    assert [r.inputs for r in b.lines] == [("x", "y"), ("u", "v"), tuple("abcdef"), ("single",)]
    assert [s.split("  ")[0] for s in str(b).splitlines()[2:-1]] == ["c0 (x, y)", "balance (u, v)", "c1 (a, b, ..., f)", "c2 (single)"]
    assert (b.lines[3].std, b.lines[3].sensitivity) == pytest.approx((0.2, 1.0), rel=1e-15)
    del m._members                                                          # a model pickled by an earlier version
    assert [r.inputs for r in ec.budget(q).lines] == [()] * 4 and str(ec.budget(q)).splitlines()[2].startswith("c0  ")
    fit = m.fitted([1.0, 2.0], C, names=["s", "t"])                          # its name holds the parameters
    alone = m.input(1.0, std=0.1, name="alone")
    lines = str(ec.budget(fit[0] * fit[1] * alone)).splitlines()[2:]
    assert lines[0].startswith("fit(s, t)  ") and lines[1].startswith("alone  ")


def test_the_bias_by_line():
    """x² y + z, by hand: the bias of an input times the sensitivity, and half the second derivative times the variance."""
    m = ec.Model(order=2, bias_breakdown=True)
    x, y = m.input(3.0, std=0.2, bias=0.01, name="x"), m.input(2.0, std=0.1, bias=-0.03, name="y")
    z = m.input(1.0, std=0.0, bias=0.5, name="offset")                       # a systematic error alone: a bias, no variance
    q = x ** 2 * y + z
    b = ec.budget(q)
    assert [r.source for r in b.lines] == ["x", "y", "offset"]
    assert [r.bias for r in b.lines] == pytest.approx([12 * 0.01 + 2 * 0.2 ** 2, 9 * -0.03, 0.5], rel=1e-12)
    assert sum(r.bias for r in b.lines) == pytest.approx(q.bias, rel=1e-12)
    assert [r.contribution for r in b.lines] == pytest.approx([12 * 0.2, 0.9, 0.0], rel=1e-12)
    assert (b.lines[2].std, b.lines[2].sensitivity, b.lines[2].share) == (0.0, None, 0.0)
    result, head, *_, offset, last = str(b).splitlines()
    assert result == f"result: {q:.2u}" and "[bias " in result                      # the value is not corrected: the bias is beside it
    assert head.split() == ["source", "std", "sensitivity", "contribution", "share", "of", "variance", "bias"]
    assert offset.split() == ["offset", "0", "-", "0", "0.0", "%", "0.5"]
    assert last.split() == ["total", f"{q.std:.3g}", "100.0", "%", f"{q.bias:.3g}"]
    assert len({len(s) for s in str(b).splitlines()[1:]}) == 1


def test_a_critical_point():
    """x² at 0: the line is there for its bias, and there is no share of a variance that is 0."""
    m = ec.Model(order=2, bias_breakdown=True)
    b = ec.budget(m.input(0.0, std=0.5, bias=0.0, name="x") ** 2)
    (line,) = b.lines
    assert (line.contribution, line.sensitivity, line.share, line.bias) == (0.0, 0.0, None, 0.25)
    assert str(b).splitlines()[-1].split() == ["total", "0", "-", "0.25"]


def test_the_inputs_without_effect_at_first_order():
    """Without the breakdown, the model does not know which input the bias comes from: a last line says so. Not when there is no bias, and
    not with the breakdown, whose lines hold every input that acts on the bias."""
    note = "an input without a line has no effect at first order, but may act on the bias: Model(order=2, bias_breakdown=True) tells"
    for breakdown in (False, True):
        m = ec.Model(order=2, bias_breakdown=breakdown)
        x, y = m.input(0.0, std=0.5, bias=0.0, name="x"), m.input(3.0, std=0.1, bias=0.0, name="y")
        *table, last = str(ec.budget(x ** 2 + y)).splitlines()
        assert (last == note) is not breakdown and [s.split()[0] for s in table[2:]] == (["x", "y"] if breakdown else ["y", "total"])
        assert str(ec.budget(x + y)).splitlines()[-1].startswith("total")
    q = ec.Model(order=2).input(0.0, std=0.5, bias=0.0) ** 2                  # the total alone
    assert ec.budget(q).lines == () and str(ec.budget(q)).splitlines()[-2].split() == ["total", "0", "-", "0.25"]
    m = ec.Model(order=1)
    assert "bias" not in str(ec.budget(m.input(0.0, std=0.5) ** 2 + m.input(3.0, std=0.1)))


def test_what_is_refused():
    m = ec.Model(order=1)
    a = m.input_array([1.0, 2.0], std=0.1, name="a")
    z = m.complex_input(1 + 2j, std=0.1, pseudo_variance=0.0, name="z")
    for x, end in ((a, r"got QuantityArray: take one of its elements, a\[0\]"), (3.0, "got float"),
                   (z, r"got ComplexQuantity: take z\.real or z\.imag")):
        with pytest.raises(ec.InputError, match=f"^budget expects one quantity, {end}$"):
            ec.budget(x)
    assert ec.budget(z.real).quantity.std == pytest.approx(0.1 / math.sqrt(2), rel=1e-12)
    assert [r.source for r in ec.budget(a.sum()).lines] == ["a[0]", "a[1]"]
