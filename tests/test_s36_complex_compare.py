"""compare_methods with a complex output (complex_output=True): ComplexMethodResult, the six methods on (Re F, Im F),
the table and the discrepancies, the refusals; the real path without the flag is unchanged."""
import dataclasses
import math

import numpy as np
import pytest

import errorcalculus as ec


def witness(methods, scale=0.25, order=2, **kw):
    """F = x² + ix at x = 0, variance 4, bias 1."""
    m = ec.Model(order=order)
    x = m.input(0.0, variance=4.0, **({} if order == 1 else {"bias": 1.0}))
    return ec.compare_methods(lambda t: t * t + 1j * t, [x], methods=methods, scale=scale, complex_output=True,
                              n_samples=4000, seed=3, **kw)


def test_every_method_gives_a_complex_result():
    c = witness(("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo", "taylor2"))
    for name, r in c.results.items():
        assert isinstance(r, ec.ComplexMethodResult) and r.method == name and r.scale == 0.25
        assert r.value == 0j
    assert c.results["taylor2"].n_evaluations == 1 + 2 * 3 // 2
    assert c.results["sigma_points"].n_evaluations == 3


def test_estimates_divide_by_the_scale():
    r = witness(("sigma_points",)).results["sigma_points"]
    assert r.hermitian_gamma_estimate == r.hermitian_variance / 0.25
    assert r.pseudo_gamma_estimate == complex(r.pseudo_variance.real / 0.25, r.pseudo_variance.imag / 0.25)
    assert r.bias_estimate == complex(r.bias.real / 0.25, r.bias.imag / 0.25)


def test_monte_carlo_standard_errors_are_complex_where_the_statistics_are():
    r = witness(("monte_carlo",)).results["monte_carlo"]
    assert isinstance(r.hermitian_variance_stderr, float) and r.hermitian_variance_stderr > 0
    assert isinstance(r.pseudo_variance_stderr, complex) and isinstance(r.bias_stderr, complex)
    assert r.pseudo_variance_stderr.real > 0 and r.pseudo_variance_stderr.imag > 0
    # against taylor2 (exact on this quadratic under normal inputs): within five standard errors
    t = witness(("taylor2",)).results["taylor2"]
    assert abs(r.hermitian_variance - t.hermitian_variance) < 5 * r.hermitian_variance_stderr
    assert abs(r.bias.real - t.bias.real) < 5 * r.bias_stderr.real


def test_monte_carlo_without_sources_and_order_one():
    m = ec.Model(order=2)
    z = m.input(0.0, std=0.0, bias=1.0)
    r = ec.compare_methods(lambda t: t * t + 1j * t, [z], methods=("monte_carlo",), n_samples=400,
                           complex_output=True).results["monte_carlo"]
    assert r.bias == 1 + 1j and r.hermitian_variance == 0.0 and r.bias_stderr == 0j
    r1 = witness(("calculus", "taylor2"), order=1).results
    assert r1["calculus"].bias is None
    assert any("first-order" in n for n in r1["taylor2"].notes)


def test_results_are_frozen_and_read_only():
    r = witness(("sensitivity", "calculus")).results
    with pytest.raises(dataclasses.FrozenInstanceError):
        r["calculus"].value = 1j
    assert not r["sensitivity"].gradient.flags.writeable
    assert not r["calculus"].real_cov.flags.writeable
    assert r["sensitivity"].real_cov is None and r["sensitivity"].hermitian_gamma_estimate is None


def test_a_constant_or_numeric_output():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    c = ec.compare_methods(lambda t: 2.0 + 3j, [x], methods=("calculus", "taylor2", "sigma_points"), vectorized=False,
                           complex_output=True).results
    for r in c.values():
        assert r.value == 2 + 3j and r.hermitian_variance == 0.0 and r.bias == 0j


def test_table_and_discrepancy():
    c = witness(("calculus", "sigma_points", "taylor2", "sensitivity"))
    text = c.table()
    assert "|P|" in text and "arg P" in text and "scale s = 0.25" in text
    d = c.discrepancy()
    assert set(d) == {"sigma_points", "taylor2"}
    cal, sp = c.results["calculus"], c.results["sigma_points"]
    assert d["sigma_points"]["hermitian"] == pytest.approx(
        abs(sp.hermitian_gamma_estimate - cal.hermitian_gamma_estimate) / cal.hermitian_gamma_estimate)
    assert d["sigma_points"]["pseudo_abs"] == pytest.approx(abs(sp.pseudo_gamma_estimate - cal.pseudo_gamma_estimate))
    assert all(v >= 0 for dd in d.values() for v in dd.values())


def test_discrepancy_against_zero_references():
    m = ec.Model(order=2)
    x = m.input(0.0, std=0.0, bias=1.0)
    d = ec.compare_methods(lambda t: t * t + 1j * t, [x], methods=("calculus", "sigma_points"),
                           complex_output=True).discrepancy()
    assert d["sigma_points"]["hermitian"] == 0.0 and d["sigma_points"]["pseudo"] == 0.0


def test_the_flag_must_be_a_boolean_and_names_itself():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    with pytest.raises(ec.InputError):
        ec.compare_methods(lambda t: t, [x], methods=("calculus",), complex_output="yes")
    for meth in ("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo", "taylor2"):
        with pytest.raises(ec.ComparisonError, match="complex_output"):
            ec.compare_methods(lambda t: t + 1j * t, [x], methods=(meth,), n_samples=400, seed=1)


def test_outputs_that_are_not_scalars_or_of_another_model_are_refused():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    other = ec.Model(order=2).input(1.0, std=0.1, bias=0.0)
    for meth in ("calculus", "gauss", "sensitivity", "taylor2"):
        with pytest.raises(ec.ModelMismatchError):
            ec.compare_methods(lambda t: t + 1j * other, [x], methods=(meth,), complex_output=True)
    with pytest.raises(ec.ComparisonError):
        ec.compare_methods(lambda t: ec.array([t, t]) * 1j, [x], methods=("calculus",), complex_output=True)
    with pytest.raises(ec.ComparisonError):
        ec.compare_methods(lambda t: "z", [x], methods=("sigma_points",), complex_output=True, vectorized=False)
    with pytest.raises(ec.NonFiniteError):
        ec.compare_methods(lambda t: np.log(t - 1.0) + 1j * t, [x], methods=("sigma_points",), scale=100.0,
                           complex_output=True)


def test_vectorised_and_looped_evaluations_agree():
    m = ec.Model(order=2)
    x = m.input(0.3, std=0.2, bias=0.05)
    y = m.input(-0.2, std=0.1, bias=0.0)
    f = lambda a, b: np.exp(a + 1j * b) if isinstance(a, np.ndarray) else ec.exp(a + 1j * b)  # noqa: E731
    for meth in ("sigma_points", "monte_carlo"):
        a = ec.compare_methods(f, [x, y], methods=(meth,), n_samples=400, seed=2, complex_output=True)
        b = ec.compare_methods(f, [x, y], methods=(meth,), n_samples=400, seed=2, complex_output=True,
                               vectorized=False)
        ra, rb = a.results[meth], b.results[meth]
        np.testing.assert_allclose(ra.real_cov, rb.real_cov, rtol=1e-13)
        assert ra.bias == pytest.approx(rb.bias, rel=1e-12)


def test_holomorphic_output_against_the_calculus():
    """exp(x + iy) at small scale: sigma points and taylor2 tend to the local calculus."""
    m = ec.Model(order=2)
    x = m.input(0.3, std=0.1, bias=0.0)
    y = m.input(-0.2, std=0.1, bias=0.0)
    c = ec.compare_methods(lambda a, b: ec.exp(a + 1j * b), [x, y], methods=("calculus", "sigma_points", "taylor2"),
                           scale=1e-4, complex_output=True, vectorized=False).results
    G = c["calculus"].hermitian_gamma_estimate
    for k in ("sigma_points", "taylor2"):
        assert c[k].hermitian_gamma_estimate == pytest.approx(G, rel=1e-3)
        assert abs(c[k].pseudo_gamma_estimate - c["calculus"].pseudo_gamma_estimate) < 1e-3 * G
    assert math.isclose(c["calculus"].pseudo_gamma_estimate.real, 0.0, abs_tol=1e-15)   # circular inputs: P = 0


def test_the_real_path_is_unchanged_by_the_flag_default():
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.02)
    a = ec.compare_methods(lambda t: t * t, [x], methods=("calculus", "taylor2", "sigma_points"))
    b = ec.compare_methods(lambda t: t * t, [x], methods=("calculus", "taylor2", "sigma_points"),
                           complex_output=False)
    for k in a.results:
        assert a.results[k] == b.results[k] and isinstance(a.results[k], ec.MethodResult)


# ----------------------------------------------------------------------------------------------------------------------
# Review of the complex comparison: one test per corrected finding
# ----------------------------------------------------------------------------------------------------------------------
def test_calculus_and_gauss_estimates_are_the_local_readings_even_at_an_extreme_scale():
    """The estimates are Γ and A themselves, not (s·Γ)/s: at s = 1e-300, s·Γ underflows to 0 but Γ̂ does not."""
    m = ec.Model(order=2)
    x = m.input(1.0, std=1e-16, bias=1e-30)
    f = lambda t: t * t  # noqa: E731
    c = ec.compare_methods(f, [x], methods=("calculus", "gauss"), scale=1e-300, complex_output=True).results
    r = ec.compare_methods(f, [x], methods=("calculus", "gauss"), scale=1e-300).results
    for k in ("calculus", "gauss"):
        assert c[k].hermitian_gamma_estimate == r[k].gamma_estimate == pytest.approx(4e-32, rel=1e-15)
        assert c[k].pseudo_gamma_estimate == complex(r[k].gamma_estimate, 0.0)
    assert c["calculus"].bias_estimate == complex(r["calculus"].bias_estimate, 0.0)
    assert c["calculus"].bias_estimate.real == pytest.approx(2.01e-30, rel=1e-15)
    # an ordinary scale: no ulp lost either (s = 0.7, x² at 1, std 0.3: Γ = 0.36)
    y = ec.Model(order=2).input(1.0, std=0.3, bias=0.0)
    g = ec.compare_methods(f, [y], methods=("calculus",), scale=0.7, complex_output=True).results["calculus"]
    G = (f(y) + 0j).hermitian_gamma
    assert g.hermitian_gamma_estimate == G == ec.compare_methods(f, [y], methods=("calculus",), scale=0.7
                                                                 ).results["calculus"].gamma_estimate


@pytest.mark.parametrize("scale", [1.0, 0.7, 1e-3])
@pytest.mark.parametrize("fname", ["square", "exp", "log", "mixed"])
def test_a_promoted_real_output_has_the_estimates_of_the_real_path_bit_for_bit(fname, scale):
    funcs = {"square": lambda a, b: a * a + 3.0 * b,
             "exp": lambda a, b: ec.exp(a - b),
             "log": lambda a, b: ec.log(a + b * b),
             "mixed": lambda a, b: ec.sin(a) * b + a * a * b}
    f = funcs[fname]
    m = ec.Model(order=2)
    x = m.input(1.2, std=0.3, bias=0.05)
    y = m.input(0.8, std=0.2, bias=-0.03)
    # monte_carlo is left out, and so is the variance at scale s of sigma_points (below): the two paths compute them
    # in a different order (formulas equal in algebra, not in floating point), hence 1 to 3 ulp apart
    meths = ("calculus", "gauss", "taylor2", "sigma_points")
    c = ec.compare_methods(f, [x, y], methods=meths, scale=scale, complex_output=True).results
    r = ec.compare_methods(f, [x, y], methods=meths, scale=scale).results
    for k in meths:
        assert c[k].hermitian_gamma_estimate == r[k].gamma_estimate
        assert c[k].pseudo_gamma_estimate.real == r[k].gamma_estimate and c[k].pseudo_gamma_estimate.imag == 0.0
        if r[k].bias_estimate is None:
            assert c[k].bias_estimate is None
        else:
            assert c[k].bias_estimate.real == r[k].bias_estimate and c[k].bias_estimate.imag == 0.0
        if k != "sigma_points":   # sigma points: the real path rebuilds its variance as s·Γ̂
            assert c[k].hermitian_variance == r[k].variance
            assert (c[k].bias is None) == (r[k].bias is None)
            assert c[k].bias is None or c[k].bias.real == r[k].bias


def test_monte_carlo_bias_standard_errors_come_from_the_pair_means():
    import errorcalculus.compare as cmp

    doc = ec.ComplexMethodResult.__doc__
    assert "from the pair means" in doc and "the five computed on the same batches" not in doc
    r = witness(("monte_carlo",)).results["monte_carlo"]
    # the witness: x = 0, std 2, bias 1, s = 1/4, 4000 samples (2000 antithetic pairs), seed 3
    z = np.random.default_rng(3).standard_normal((1, 2000))
    d = math.sqrt(0.25) * (np.array([[2.0]]) @ z)[0]
    f = lambda t: t * t + 1j * t  # noqa: E731
    units = 0.5 * (f(0.25 + d) + f(0.25 - d))
    assert r.bias_stderr.real == pytest.approx(np.std(units.real, ddof=1) / math.sqrt(2000), rel=1e-12)
    assert r.bias_stderr.imag == pytest.approx(np.std(units.imag, ddof=1) / math.sqrt(2000), rel=1e-12)
    assert cmp._BATCHES == 20


def test_the_sigma_point_example_of_the_guide():
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "docs" / "comparison.md").read_text(encoding="utf-8")
    assert "0.96 for the centred covariance of the five outputs with divisor 5" in page
    assert "1 by the" not in page
    m = ec.Model(order=2)
    x, y = m.input(0.0, std=1.0, bias=0.0), m.input(0.0, std=1.0, bias=0.0)
    r = ec.compare_methods(lambda a, b: a * a + 1j * b * b, [x, y], methods=("sigma_points",),
                           complex_output=True).results["sigma_points"]
    assert r.real_cov[0, 0] == 0.0
    h = math.sqrt(2.0)
    U = np.array([a * a for a in (0.0, h, -h, 0.0, 0.0)])
    assert float(np.var(U)) == pytest.approx(0.96, rel=1e-14)


@pytest.mark.parametrize("vectorized", [True, False])
@pytest.mark.parametrize("meth", ["sigma_points", "monte_carlo"])
def test_a_boolean_output_is_refused_vectorised_or_looped(meth, vectorized):
    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    with pytest.raises(ec.ComparisonError, match="bool"):
        ec.compare_methods(lambda t: t > 1.0, [x], methods=(meth,), n_samples=400, seed=1, complex_output=True,
                           vectorized=vectorized)
    # the real path keeps its own decision (promotion of booleans, in both ways)
    r = ec.compare_methods(lambda t: t > 1.0, [x], methods=(meth,), n_samples=400, seed=1, vectorized=vectorized)
    assert isinstance(r.results[meth], ec.MethodResult)


def test_the_flag_accepts_only_the_numbers_of_the_real_path():
    import decimal
    from fractions import Fraction

    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)
    for meth in ("calculus", "gauss", "sensitivity", "taylor2", "sigma_points"):
        for out in (lambda t: decimal.Decimal(1), lambda t: np.array(t, dtype=object)):
            for flag in (False, True):
                with pytest.raises(ec.ComparisonError):
                    ec.compare_methods(out, [x], methods=(meth,), vectorized=False, complex_output=flag)
    for v in (3, np.int64(3), Fraction(1, 2), np.float32(0.5), np.array(2.0), np.complex64(2 + 1j), np.array(1j)):
        r = ec.compare_methods(lambda t: v, [x], methods=("calculus", "sigma_points"), vectorized=False,
                               complex_output=True).results
        assert r["calculus"].value == r["sigma_points"].value == complex(v[()] if isinstance(v, np.ndarray) else v)


def test_complex_results_compare_by_identity_and_the_annotation_names_them():
    a = witness(("calculus",)).results["calculus"]
    b = witness(("calculus",)).results["calculus"]
    assert a != b and a == a and hash(a) == hash(a)
    assert "ComplexMethodResult" in ec.Comparison.results.fget.__annotations__["return"]


# ----------------------------------------------------------------------------------------------------------------------
# Second review: G and P of the local methods read as the complex quantity; object arrays read element by element
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [1.0, 0.3])
def test_local_g_and_p_are_the_readings_of_the_complex_quantity_bit_for_bit(scale):
    """Γ[U] = 1 + 1e-16 rounds to 1 = Γ[V]: P recombined from the rounded Γ[U], Γ[V] gave 0j, P = 1e-8²."""
    m = ec.Model(order=2)
    a, b, c = (m.input(0.0, std=1.0, bias=0.0, name=n) for n in "abc")
    f = lambda a, b, c: (a + 1e-8 * c) + 1j * b  # noqa: E731
    F = f(a, b, c)
    assert F.pseudo_gamma == complex(1e-8 * 1e-8, 0.0)
    r = ec.compare_methods(f, [a, b, c], methods=("calculus", "gauss", "taylor2"), scale=scale,
                           complex_output=True).results
    for k in ("calculus", "gauss"):
        assert r[k].pseudo_gamma_estimate == F.pseudo_gamma
        assert r[k].hermitian_gamma_estimate == F.hermitian_gamma
        assert r[k].pseudo_variance == complex(scale * F.pseudo_gamma.real, scale * F.pseudo_gamma.imag)
        assert r[k].hermitian_variance == scale * F.hermitian_gamma
    # taylor2 (the Gram form of both parts at once; no second derivative here): the same difference is kept
    assert r["taylor2"].pseudo_gamma_estimate.real == pytest.approx(1e-8 * 1e-8, rel=1e-15)


def test_local_g_and_p_are_the_readings_of_the_complex_quantity_on_random_functions():
    rng = np.random.default_rng(36)
    for _ in range(60):
        order = int(rng.integers(1, 3))
        m = ec.Model(order=order)
        xs = [m.input(float(rng.normal()), std=float(rng.uniform(0.1, 2.0)), bias=0.0 if order == 2 else None)
              for _ in range(3)]
        w = rng.normal(size=6)
        f = lambda a, b, c: (w[0] * a + w[1] * b * c + w[2] * ec.exp(0.3 * c)  # noqa: E731
                             + 1j * (w[3] * a * b + w[4] * ec.sin(c) + w[5] * a))
        F = f(*xs)
        s = float(rng.uniform(0.01, 2.0))
        r = ec.compare_methods(f, xs, methods=("calculus", "gauss"), scale=s, complex_output=True).results
        # gauss: first-order inputs with the same sharps, hence the same sharps of U and V and the same readings
        for k in ("calculus", "gauss"):
            assert r[k].pseudo_gamma_estimate == F.pseudo_gamma
            assert r[k].hermitian_gamma_estimate == F.hermitian_gamma
            assert r[k].hermitian_variance == s * F.hermitian_gamma


@pytest.mark.parametrize("meth", ["sigma_points", "monte_carlo"])
def test_object_arrays_are_read_element_by_element_when_vectorised(meth):
    import decimal

    m = ec.Model(order=2)
    x = m.input(1.0, std=0.1, bias=0.0)

    def obj(conv):
        return lambda t: np.array([conv(v) for v in np.ravel(t)], dtype=object).reshape(np.shape(t))

    def run(out, vectorized=True, **kw):
        return ec.compare_methods(out, [x], methods=(meth,), n_samples=400, seed=1, vectorized=vectorized, **kw)

    # the same values, refused with the same message: in an object array (vectorised), or one by one (loop)
    refused = {"bool": lambda v: v > 1.0, "Decimal": lambda v: decimal.Decimal(repr(float(v))),
               "str": lambda v: repr(float(v))}
    for name, conv in refused.items():
        for out, vectorized in ((obj(conv), True), (conv, False)):
            # NumPy 1.x names its boolean type bool_
            with pytest.raises(ec.ComparisonError, match=f"got {name}_?$" if name == "bool" else f"got {name}$"):
                run(out, vectorized, complex_output=True)
    with pytest.raises(ec.ComparisonError, match="dtype"):
        run(lambda t: np.array([repr(float(v)) for v in np.ravel(t)]).reshape(np.shape(t)), complex_output=True)
    # numbers in an object array are read as numbers, the same values as the loop
    ok = lambda v: complex(v * v, v)  # noqa: E731
    r = [run(out, v, complex_output=True).results[meth] for out, v in ((obj(ok), True), (ok, False))]
    assert r[0].value == r[1].value and r[0].hermitian_gamma_estimate == r[1].hermitian_gamma_estimate
    assert r[0].pseudo_gamma_estimate == r[1].pseudo_gamma_estimate
    # the real path keeps its own decision (an object array of Decimal is converted, as before)
    assert isinstance(run(obj(refused["Decimal"])).results[meth], ec.MethodResult)
