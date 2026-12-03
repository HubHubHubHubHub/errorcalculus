"""compare_methods: the contract (arguments, refusals, first order, k = 0, results and readings)."""

import math

import numpy as np
import pytest

import errorcalculus as ec


def two_inputs(order=2):
    m = ec.Model(order=order)
    if order == 2:
        x, y = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]], bias=[0.1, -0.2])
    else:
        x, y = m.correlated([1.0, 2.0], cov=[[0.04, 0.01], [0.01, 0.09]])
    return m, x, y


f2 = lambda x, y: x * ec.exp(y) + ec.sin(x * y)  # noqa: E731

ALL = ("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo", "taylor2")


def test_all_methods_order2():
    m, x, y = two_inputs()
    c = ec.compare_methods(f2, [x, y], methods=ALL, scale=1e-4, n_samples=200_000, seed=1)
    assert list(c.results) == list(ALL)
    F = f2(x, y)
    cal = c.results["calculus"]
    assert cal.gamma_estimate == F.gamma and cal.bias_estimate == F.bias and cal.n_evaluations == 1
    assert cal.variance == 1e-4 * F.gamma and cal.bias == 1e-4 * F.bias
    assert c.results["gauss"].gamma_estimate == pytest.approx(F.gamma, rel=1e-15, abs=0.0)
    assert c.results["gauss"].bias is None
    g = c.results["sensitivity"]
    assert g.variance is None and g.gamma_estimate is None
    assert np.allclose(g.gradient, ec.sensitivities(f2, at=[1.0, 2.0]), rtol=1e-15, atol=0)
    for name in ("sigma_points", "monte_carlo", "taylor2"):
        r = c.results[name]
        assert r.gamma_estimate == pytest.approx(F.gamma, rel=1e-2)
        assert r.bias_estimate == pytest.approx(F.bias, rel=1e-2)
    d = c.discrepancy()
    assert set(d) == {"gauss", "sigma_points", "monte_carlo", "taylor2"}
    assert set(d["gauss"]) == {"gamma"}                   # gauss gives no bias: the key is omitted
    assert all(math.isfinite(v) for dd in d.values() for v in dd.values())
    text = c.table()
    assert len(text.splitlines()) == 2 + len(ALL) and "taylor2" in text
    assert c.results["taylor2"].value == F.value == c.results["sigma_points"].value


def test_first_order_model():
    m, x, y = two_inputs(order=1)
    c = ec.compare_methods(f2, [x, y], methods=("calculus", "sigma_points", "taylor2", "monte_carlo"),
                           scale=1e-3, n_samples=20_000, seed=0)
    assert c.results["calculus"].bias is None
    for name in ("sigma_points", "taylor2", "monte_carlo"):
        assert c.results[name].bias is not None
        assert any("first-order" in note for note in c.results[name].notes)
    d = c.discrepancy()
    assert all(set(v) == {"gamma"} for v in d.values())   # the reference has no bias: never nan


def test_assumed_zero_bias_noted():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, name="x")
    c = ec.compare_methods(lambda x: x * x, [x], methods=("calculus", "taylor2"))
    assert any("bias assumed zero for: x" in note for note in c.results["calculus"].notes)


def test_k_zero():
    m = ec.Model(order=2)
    x = m.input(3.0, std=0.0, bias=0.5)
    c = ec.compare_methods(lambda x: x ** 3, [x], methods=ALL, scale=0.01, seed=0)
    for r in c.results.values():
        if r.variance is not None:
            assert r.variance == 0.0
    assert c.results["calculus"].bias_estimate == pytest.approx(27.0 * 0.5)
    assert c.results["monte_carlo"].bias == pytest.approx(3.005 ** 3 - 27.0, rel=1e-12)
    assert c.results["sigma_points"].bias_estimate == pytest.approx((3.005 ** 3 - 27.0) / 0.01, rel=1e-12)


def test_array_arguments_samples_last():
    m = ec.Model(order=2)
    v = m.input_array([[1.0, 2.0], [3.0, 4.0]], std=0.05, bias=0.0)  # b = 0: exact for a quadratic F (G12)
    seen = []

    def f(v):
        seen.append(np.shape(v.values if isinstance(v, ec.QuantityArray) else v))
        return (v * v).sum() if isinstance(v, ec.QuantityArray) else (v * v).sum(axis=(0, 1))

    r = ec.compare.sigma_points(f, [v], scale=1e-2)
    assert seen[-1] == (2, 2, 9)                       # 2k + 1 = 9 points, axis of samples last
    cal = ec.compare_methods(f, [v], methods=("calculus",)).results["calculus"]
    assert r.gamma_estimate == pytest.approx(cal.gamma_estimate, rel=1e-10)


def test_reduction_over_all_axes_refused():
    """Regression: a func that reduces over every axis (np.sum, np.linalg.norm without axis=) also summed the
    axis of samples; its single number was copied to every sample (sigma points 9.90 instead of 3.74, silently)."""
    m = ec.Model(order=2)
    v = m.input_array([1.0, 2.0, 3.0], std=0.05, bias=0.01)
    f = lambda v: ec.sqrt((v * v).sum())  # noqa: E731
    for meth in ("sigma_points", "monte_carlo"):
        with pytest.raises(ec.ComparisonError, match="single number"):
            ec.compare_methods(f, [v], methods=(meth,), scale=1e-2, n_samples=1000, seed=0)
    x, y = m.input(3.0, std=0.1), m.input(4.0, std=0.1)
    with pytest.raises(ec.ComparisonError, match="single number"):
        ec.compare.monte_carlo(lambda x, y: np.linalg.norm([x, y]), [x, y], scale=1e-2, n_samples=1000, seed=0)
    # the same functions are right with vectorized=False
    r = ec.compare.sigma_points(f, [v], scale=1e-6, vectorized=False)
    cal = ec.compare_methods(f, [v], methods=("calculus",)).results["calculus"]
    assert r.value == pytest.approx(math.sqrt(14.0), rel=1e-15, abs=0.0)
    assert r.gamma_estimate == pytest.approx(cal.gamma_estimate, rel=1e-4)
    # k = 0: the two points x and x + s·b are evaluated together, so a total reduction is refused there too
    w = m.input(2.0, std=0.0, bias=0.3)
    with pytest.raises(ec.ComparisonError, match="single number"):
        ec.compare.sigma_points(lambda w: np.sum(w * w), [w], scale=0.01)


def test_overflow_raises_nonfinite_never_inf():
    """Regression: an overflow returned variance = inf (with NumPy warnings only), and s ** 3 raised
    OverflowError, outside the exception hierarchy. Every method now raises NonFiniteError."""
    import warnings

    m = ec.Model(order=2)
    z = m.input(1.0, std=1.0, bias=0.0)
    big = lambda z: 1e160 * z  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error")                 # and no NumPy RuntimeWarning on the way
        for meth in ("sigma_points", "monte_carlo", "taylor2"):
            with pytest.raises(ec.NonFiniteError):
                ec.compare_methods(big, [z], methods=(meth,), scale=1.0, n_samples=1000, seed=0)
        for meth in ("calculus", "gauss", "taylor2"):
            with pytest.raises(ec.NonFiniteError):           # s·Γ = 1e300 · 1e20
                ec.compare_methods(lambda z: 1e10 * z, [z], methods=(meth,), scale=1e300)
        with pytest.raises(ec.NonFiniteError):
            ec.compare.taylor2_variance(lambda z: z * z, [m.input(1.0, std=1.0, bias=1.0)], scale=1e150)


def test_quantity_of_another_model_refused():
    """Regression: a func returning a quantity captured from another model had its sharp read with the source
    numbers of the internal model (sensitivities gave [0.6, 0.7] instead of [0, 0]). Now ModelMismatchError."""
    mu = ec.Model(order=2)
    p, q = mu.input(0.7, std=0.1), mu.input(0.6, std=0.1)
    G = p * q
    with pytest.raises(ec.ModelMismatchError):
        ec.sensitivities(lambda a, b: G, at=[5.0, 6.0])
    with pytest.raises(ec.ModelMismatchError):
        ec.sensitivities(lambda a, b: G + 0.0 * 0.0, at=[5.0, 6.0], hessian=True)
    m, x, y = two_inputs()
    for meth in ("calculus", "gauss", "sensitivity", "taylor2"):
        with pytest.raises(ec.ModelMismatchError):
            ec.compare_methods(lambda a, b: G, [x, y], methods=(meth,))


def test_taylor2_cost_warning(monkeypatch):
    import errorcalculus.compare as cmp

    monkeypatch.setattr(cmp, "_TAYLOR2_WARN", 2)
    m = ec.Model(order=2)
    xs = [m.input(1.0 + i, std=0.1, bias=0.0) for i in range(3)]
    with pytest.warns(RuntimeWarning, match="taylor2: 3 directions"):
        ec.compare.taylor2_variance(lambda a, b, c: a * b * c, xs)


def test_duplicate_input_is_one_input():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    r = ec.compare.taylor2_variance(lambda a, b: a * b, [x, x], scale=1.0)
    # F = x²: Γ = 4·0.01, A = 0.01; the two arguments are the same input (not two independent ones)
    assert r.gamma_estimate == pytest.approx(0.04 + 0.5 * (2 * 0.01) ** 2 * 1.0, rel=1e-14, abs=0.0)
    assert r.bias_estimate == pytest.approx(0.01, rel=1e-14, abs=0.0)


def test_refusals():
    m, x, y = two_inputs()
    with pytest.raises(ec.ComparisonError, match="unknown method"):
        ec.compare_methods(f2, [x, y], methods=("calculus", "bootstrap"))
    with pytest.raises(ec.ComparisonError, match="twice"):
        ec.compare_methods(f2, [x, y], methods=("calculus", "calculus"))
    with pytest.raises(ec.ComparisonError):
        ec.compare_methods(f2, [x, y], methods=())
    with pytest.raises(ec.NotAnInputError):
        ec.compare_methods(f2, [x * 1.0, y])
    with pytest.raises(ec.NotAnInputError):
        ec.compare_methods(f2, [x, 2.0])
    m2 = ec.Model(order=2)
    z = m2.input(1.0, std=0.1)
    with pytest.raises(ec.ModelMismatchError):
        ec.compare_methods(f2, [x, z])
    with pytest.raises(ec.InputError):
        ec.compare_methods(f2, x)
    with pytest.raises(ec.UnsupportedDistributionError):
        ec.compare_methods(f2, [x, y], methods=("taylor2",), distribution="uniform")
    with pytest.raises(ec.ComparisonError, match="vector output"):
        ec.compare_methods(lambda x, y: ec.array([x, y]), [x, y], methods=("calculus",))
    with pytest.raises(ec.ComparisonError):
        ec.compare.sigma_points(lambda x, y: np.stack([x, y]), [x, y])
    with pytest.raises(ec.ComparisonError, match="not among"):
        ec.compare_methods(f2, [x, y], methods=("sigma_points",)).discrepancy()
    assert issubclass(ec.UnsupportedDistributionError, ec.ComparisonError)


def test_zero_reference_gives_inf_not_nan():
    m = ec.Model(order=2)
    x = m.input(0.0, std=0.1, bias=0.0)
    c = ec.compare_methods(lambda x: x, [x], methods=("calculus", "sigma_points", "taylor2"), scale=0.01)
    d = c.discrepancy()
    assert d["sigma_points"]["bias"] == 0.0 and d["taylor2"]["bias"] == 0.0
    c = ec.compare_methods(lambda x: x * x * x, [x], methods=("calculus", "monte_carlo"), scale=0.01,
                           n_samples=1000, seed=0)
    assert not math.isnan(c.discrepancy()["monte_carlo"]["bias"])
