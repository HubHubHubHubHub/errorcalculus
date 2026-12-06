"""Contract of errorcalculus.limits (layer 2, first part): laws, germs, arguments and refusals of emergence."""

import math
import pickle
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import GermError, InputError, LimitWarning, NonFiniteError
from errorcalculus import limits as lim


# --- laws -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("law, centred, symmetric, reduced", [
    (lim.Law.normal(), True, True, True),
    (lim.Law.normal(mean=1.0), False, False, True),
    (lim.Law.normal(std=2.0), True, True, False),
    (lim.Law.uniform(), True, True, True),
    (lim.Law.uniform(low=0.0, high=1.0), False, False, False),
    (lim.Law.exponential(), True, False, True),
    (lim.Law.signs(dim=3), True, True, True),
    (lim.Law.sigma_points(dim=3), True, True, True),
    (lim.Law.discrete([-2.0, 0.5], weights=[0.2, 0.8]), True, False, True),
    (lim.Law.discrete([[1.0, -1.0, 0.0], [0.0, 0.0, 2.0]], weights=[0.25, 0.25, 0.5]), False, False, False),
    (lim.Law.discrete([1.0, 1.0, -1.0], weights=[0.25, 0.25, 0.5]), True, True, True),
])
def test_flags_and_moments_of_the_rules(law, centred, symmetric, reduced):
    assert (law.centred, law.symmetric, law.reduced) == (centred, symmetric, reduced)
    Z, W = law.nodes(8)
    assert Z.shape == (law.dim, W.size) and math.fsum(W) == pytest.approx(1.0, abs=1e-14)
    mean = Z @ W
    if reduced:
        C = (Z - mean[:, None]) * W @ (Z - mean[:, None]).T
        assert np.allclose(C, np.eye(law.dim), rtol=0, atol=1e-12)
    if centred:
        assert np.allclose(mean, 0.0, atol=1e-12)


def test_moments_of_the_gauss_rules():
    """Gauss rules of n nodes integrate the moments exactly up to degree 2n − 1."""
    for law, moments in ((lim.Law.normal(), [1, 0, 1, 0, 3, 0, 15]), (lim.Law.exponential(), [1, 0, 1, 2, 9, 44, 265]),
                         (lim.Law.uniform(), [1, 0, 1, 0, 9 / 5, 0, 27 / 7])):
        Z, W = law.nodes(4)
        for k, mk in enumerate(moments):
            assert math.fsum(W * Z[0] ** k) == pytest.approx(mk, rel=1e-12, abs=1e-12)


def test_tensor_product_and_sampling():
    law = lim.Law.normal(dim=3, mean=[0.0, 1.0, -1.0], std=[1.0, 2.0, 0.5])
    Z, W = law.nodes(5)
    assert Z.shape == (3, 125) and W.shape == (125,)
    assert np.allclose(Z @ W, [0.0, 1.0, -1.0], atol=1e-12)
    z = law.sample(200_000, rng=1)
    assert z.shape == (3, 200_000)
    assert np.allclose(z.mean(axis=1), [0.0, 1.0, -1.0], atol=0.02)
    assert np.allclose(z.std(axis=1), [1.0, 2.0, 0.5], rtol=0.02)
    assert np.array_equal(law.sample(10, rng=7), law.sample(10, rng=7))
    for law in (lim.Law.uniform(dim=2), lim.Law.exponential(), lim.Law.signs(dim=2), lim.Law.sigma_points(dim=2),
                lim.Law.discrete([-2.0, 0.5], weights=[0.2, 0.8])):
        z = law.sample(100_000, rng=3)
        assert z.shape == (law.dim, 100_000)
        assert np.allclose(z.mean(axis=1), 0.0, atol=0.03)


def test_sampler_law():
    law = lim.Law.from_sampler(lambda rng, shape: rng.standard_normal(shape), dim=2, centred=True, symmetric=True,
                               reduced=True)
    assert not law.has_quadrature and law.sample(5, rng=0).shape == (2, 5)
    with pytest.raises(InputError, match="no quadrature"):
        law.nodes(5)
    bad = lim.Law.from_sampler(lambda rng, shape: np.zeros(3))
    with pytest.raises(GermError, match="shape"):
        bad.sample(4, rng=0)
    germ = lim.additive(std=1.0, noise=law.__class__.from_sampler(lambda rng, shape: rng.standard_normal(shape),
                                                                     centred=True, reduced=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        r = lim.emergence(np.exp, germ, at=0.0, n_samples=10_000, seed=0)  # no rule: sampling; centred: control
    assert r.method == "sampling" and abs(r.gamma - 1.0) <= 5 * r.gamma_error
    with pytest.raises(InputError, match="10000"):                         # a sampler law: 10⁴ samples at least
        lim.emergence(np.exp, germ, at=0.0, n_samples=1_000, seed=0)
    with pytest.raises(InputError, match="no quadrature"):
        lim.emergence(np.exp, germ, at=0.0, method="quadrature")


def test_law_is_immutable_and_pickles():
    law = lim.Law.normal(dim=2, mean=[1.0, 2.0])
    with pytest.raises(TypeError):
        lim.Law()
    with pytest.raises(AttributeError):
        law.dim = 3
    back = pickle.loads(pickle.dumps(law))
    Z1, W1 = law.nodes(6)
    Z2, W2 = back.nodes(6)
    assert np.array_equal(Z1, Z2) and np.array_equal(W1, W2) and back.centred == law.centred
    assert "normal" in repr(law)


def test_law_arguments():
    with pytest.raises(InputError):
        lim.Law.normal(std=0.0)
    with pytest.raises(InputError):
        lim.Law.normal(dim=0)
    with pytest.raises(InputError):
        lim.Law.uniform(low=1.0)
    with pytest.raises(InputError):
        lim.Law.uniform(low=1.0, high=1.0)
    with pytest.raises(InputError, match="sum to 1"):
        lim.Law.discrete([0.0, 1.0], weights=[0.5, 0.6])
    with pytest.raises(InputError, match="one per point"):
        lim.Law.discrete([0.0, 1.0], weights=[1.0])
    with pytest.raises(InputError, match="at most"):
        lim.Law.normal(dim=4).nodes(20)
    with pytest.raises(InputError):
        lim.Law.normal().nodes(0)


# --- germs ------------------------------------------------------------------------------------------------------------
def test_germ_needs_an_explicit_noise():
    with pytest.raises(TypeError):
        lim.Germ(lambda x, z, s: x + z)
    g = lim.Germ(lambda x, z, s: x + math.sqrt(s) * z, noise=lim.Law.normal())
    assert g.expansion is None and g.dim == 1 and "user" in repr(g)
    with pytest.raises(InputError):
        lim.Germ(lambda x, z, s: x, noise=lim.Law.normal(), expansion="linear")


def test_wrong_shape_of_the_perturbed_points():
    g = lim.Germ(lambda x, z, s: np.zeros(3), noise=lim.Law.normal())
    with pytest.raises(GermError, match="shape of x"):
        lim.emergence(np.exp, g, at=0.0)


def test_additive_arguments_and_noise():
    with pytest.raises(InputError, match="exactly one"):
        lim.additive()
    with pytest.raises(InputError, match="exactly one"):
        lim.additive(std=1.0, sharp=[[1.0]])
    with pytest.raises(InputError, match="dim is required"):
        lim.additive(std=lambda x: x)
    with pytest.raises(InputError, match="n_sources is required"):
        lim.additive(sharp=lambda x: x, dim=1)
    with pytest.raises(InputError, match="non-negative"):
        lim.additive(std=-1.0)
    with pytest.raises(InputError, match="matrix"):
        lim.additive(sharp=[1.0, 2.0])
    with pytest.raises(GermError, match="centred"):
        lim.additive(std=1.0, noise=lim.Law.normal(mean=0.1))
    with pytest.raises(GermError, match="reduced"):
        lim.additive(std=1.0, noise=lim.Law.normal(std=2.0))
    with pytest.raises(GermError, match="dimension"):
        lim.additive(std=[1.0, 2.0], noise=lim.Law.normal())
    assert lim.additive(std=1.0).expansion == "scale"
    assert lim.additive(std=1.0, noise=lim.Law.exponential()).expansion == "sqrt"
    assert lim.additive(std=2.0, dim=3).dim == 3


def test_additive_with_functions_of_x():
    """Germs a and γ that depend on the point: x̃ = x + s·b(x) + √s·σ(x) z; Γ = σ(x)² F′², A = b(x) F′ + ½σ(x)² F″."""
    germ = lim.additive(std=lambda x: 0.5 + 0.1 * x, bias=lambda x: np.sin(x), dim=1)
    x0 = 0.7
    sd, b = 0.5 + 0.1 * x0, math.sin(x0)
    r = lim.emergence(np.exp, germ, at=x0)
    assert r.gamma == pytest.approx(sd * sd * math.exp(2 * x0), rel=1e-9)
    assert r.bias == pytest.approx(b * math.exp(x0) + 0.5 * sd * sd * math.exp(x0), rel=1e-9)
    L = lambda x: np.stack([np.stack([0.2 + 0 * x[0], 0.1 * x[1]]), np.stack([0 * x[0], 0.3 + 0 * x[1]])])  # noqa
    germ = lim.additive(sharp=L, dim=2, n_sources=2)
    x = np.array([0.3, 0.5])
    r = lim.emergence(lambda X: X[0] * X[1], germ, at=x)
    Lx = np.array([[0.2, 0.05], [0.0, 0.3]])
    g = np.array([x[1], x[0]])
    assert r.gamma == pytest.approx(g @ Lx @ Lx.T @ g, rel=1e-9)
    assert r.bias == pytest.approx((Lx @ Lx.T)[0, 1], rel=1e-9)
    bad = lim.additive(std=lambda x: np.ones(5), dim=1)
    with pytest.raises(GermError, match="std"):
        lim.emergence(np.exp, bad, at=0.0)


def test_mehler_keeps_its_law_and_its_gauges():
    """x̃ = m + r(x − m) + σ√(1 − r²) z keeps N(m, σ²); E|x̃ − x|² = σ² s under it (quadratic gauge)."""
    s = 0.3
    for gauge in ("quadratic", "time"):
        g = lim.mehler(mean=1.0, std=2.0, gauge=gauge)
        X, W = lim.Law.normal(mean=1.0, std=2.0).nodes(20)
        Z, V = lim.Law.normal().nodes(20)
        x = np.repeat(X[0], Z.shape[1])
        z = np.tile(Z[0], X.shape[1])
        w = np.repeat(W, V.size) * np.tile(V, W.size)
        xt = g.perturb(x, z, s)
        assert math.fsum(w * xt) == pytest.approx(1.0, abs=1e-12)
        assert math.fsum(w * (xt - 1.0) ** 2) == pytest.approx(4.0, rel=1e-12)
        if gauge == "quadratic":
            assert math.fsum(w * (xt - x) ** 2) == pytest.approx(4.0 * s, rel=1e-12)
        else:
            assert math.fsum(w * (xt - x) ** 2) == pytest.approx(8.0 * (1 - math.exp(-s / 2)), rel=1e-12)
    with pytest.raises(GermError, match="below 2"):
        lim.mehler().perturb(np.zeros(2), np.zeros(2), 2.0)
    with pytest.raises(InputError):
        lim.mehler(gauge="other")


def test_germ_sample():
    g = lim.additive(std=0.5)
    a = g.sample(1.0, scale=0.01, size=1000, seed=4)
    assert a.shape == (1000,) and np.array_equal(a, g.sample(1.0, scale=0.01, size=1000, seed=4))
    assert abs(np.std(a) - 0.05) < 0.005
    g2 = lim.mehler(dim=2)
    assert g2.sample([0.1, 0.2], scale=0.01, size=7, seed=0).shape == (2, 7)
    g3 = lim.Germ(lambda x, s: x + s, noise=None)
    assert np.array_equal(g3.sample(1.0, scale=0.5, size=3), np.full(3, 1.5))


# --- emergence --------------------------------------------------------------------------------------------------------
def test_emergence_arguments():
    g = lim.additive(std=1.0)
    with pytest.raises(InputError, match="at is required"):
        lim.emergence(np.exp, g)
    with pytest.raises(InputError, match="geometric"):
        lim.emergence(np.exp, g, at=0.0, scales=[0.1, 0.05, 0.01])
    with pytest.raises(InputError, match="at least 3"):
        lim.emergence(np.exp, g, at=0.0, scales=[0.1, 0.05])
    with pytest.raises(InputError, match="decreasing"):
        lim.emergence(np.exp, g, at=0.0, scales=[0.01, 0.02, 0.04])
    with pytest.raises(InputError, match="method"):
        lim.emergence(np.exp, g, at=0.0, method="exact")
    with pytest.raises(InputError, match="variance_reduction"):
        lim.emergence(np.exp, g, at=0.0, variance_reduction="antithetic")
    with pytest.raises(InputError, match="nodes"):
        lim.emergence(np.exp, g, at=0.0, nodes=0)
    with pytest.raises(InputError, match="a number"):
        lim.emergence(np.exp, g, at=[0.0, 1.0])
    with pytest.raises(InputError, match="germ must be a Germ"):
        lim.emergence(np.exp, "additive", at=0.0)
    with pytest.raises(InputError, match="n_samples"):
        lim.emergence(np.exp, g, at=0.0, method="sampling", n_samples=100)
    with pytest.raises(GermError, match="no variance reduction"):
        lim.emergence(lambda t: t, lim.Germ(lambda x, s: x + s, noise=None), at=0.0, variance_reduction="pairs")


def test_vectorized_or_not():
    """The same points, one call or one point at a time (bit for bit with arithmetic only; NumPy's vectorised and
    scalar exp may differ in the last bit)."""
    g = lim.additive(sharp=[[0.3, 0.1], [0.0, 0.2]])
    f = lambda X: X[0] * X[0] * X[1] - X[1] / (2.0 + X[0])  # noqa: E731
    a = lim.emergence(f, g, at=[0.2, 0.4], nodes=6)
    b = lim.emergence(f, g, at=[0.2, 0.4], nodes=6, vectorized=False)
    assert a.gamma == b.gamma and a.bias == b.bias
    for ra, rb in zip(a.results, b.results):
        assert np.array_equal(ra.samples, rb.samples)
    c = lim.emergence(np.sin, lim.additive(std=1.0), at=0.3, vectorized=False)
    d = lim.emergence(np.sin, lim.additive(std=1.0), at=0.3)
    assert c.bias == pytest.approx(d.bias, rel=1e-9) and c.gamma == pytest.approx(d.gamma, rel=1e-12)


def test_output_of_func_checked():
    g = lim.additive(std=1.0)
    with pytest.raises(InputError, match="single number"):
        lim.emergence(lambda t: float(np.sum(t)), g, at=0.0)
    with pytest.raises(InputError, match="one value per point"):
        lim.emergence(lambda t: np.stack([t, t]), g, at=0.0)
    m = ec.Model(order=2)
    q = m.input(1.0, std=0.1)
    with pytest.raises(InputError, match="quantity"):
        lim.emergence(lambda t: q * t, g, at=0.0)


def test_non_finite_names_the_scale():
    with pytest.raises(NonFiniteError, match="at scale 0.01"):
        lim.emergence(np.log, lim.additive(std=1.0), at=0.3)
    with pytest.raises(NonFiniteError, match="at the point"):
        lim.emergence(np.log, lim.additive(std=1.0), at=-1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        r = lim.emergence(np.log, lim.additive(std=1.0), at=0.3, nodes=6, scales=[1e-3, 1e-4, 1e-5])
    assert r.gamma == pytest.approx(1 / 0.09, rel=1e-5)


@pytest.mark.parametrize("f, x0", [(np.exp, 705.0),                          # (F(x̃) − F(x))² overflows
                                   (lambda t: 1.5e308 * np.sin(t), 1.2)])   # F(x̃) + F(x) overflows
def test_overflowing_moments_are_refused(f, x0):
    """Finite values of F whose products or sums overflow: refused with NonFiniteError, never an inf or a crash."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LimitWarning)
        with pytest.raises(NonFiniteError, match="overflow"):
            lim.emergence(f, lim.additive(std=1.0), at=x0)


def test_germ_without_noise():
    """One evaluation per scale; the shift x + s·b gives A = b F′ and Γ = 0."""
    g = lim.Germ(lambda x, s: x + s * 0.5, noise=None, expansion="scale")
    r = lim.emergence(np.exp, g, at=1.0)
    assert r.n_evaluations == 1 + 4 and r.method == "quadrature"
    assert r.bias == pytest.approx(0.5 * math.e, rel=1e-12)
    assert r.gamma == pytest.approx(0.0, abs=1e-12)
    assert any("without noise" in n for n in r.notes)


def test_discrete_noise_is_exact_and_unchecked():
    r = lim.emergence(np.exp, lim.additive(std=1.0, noise=lim.Law.sigma_points(dim=1)), at=0.0)
    assert r.n_evaluations == 1 + 4 * 2
    assert any("discrete" in n for n in r.notes)


def test_default_nodes_and_cost():
    r = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3)
    assert r.n_evaluations == 1 + 4 * 20 + 10
    from errorcalculus.limits import _default_nodes
    assert [_default_nodes(k) for k in (1, 2, 3, 4, 5, 6, 8, 10, 11)] == [20, 20, 20, 17, 10, 6, 4, 3, 3]
    r = lim.emergence(lambda X: X[0], lim.additive(std=np.ones(11)), at=np.zeros(11), n_samples=1_000,
                      seed=0)                         # 3¹¹ > 10⁵ nodes: the sampling estimators
    assert r.method == "sampling"


def test_against_and_table():
    r = lim.emergence(np.exp, lim.additive(std=1.0), at=0.3)
    a = r.against(gamma=math.exp(0.6), bias=0.5 * math.exp(0.3))
    assert set(a) == {"gamma_order", "gamma_gap", "bias_order", "bias_gap"}
    assert abs(a["gamma_gap"]) <= 10 * r.gamma_error
    assert set(r.against(bias=0.0)) == {"bias_order", "bias_gap"}
    with pytest.raises(InputError):
        r.against()
    t = r.table()
    assert "limit: A =" in t and "order in s" in t and len(t.splitlines()) == 2 + 4 + 2
    assert np.array_equal(r.scales, 1e-2 / 4.0 ** np.arange(4))


def test_names():
    assert set(lim.__all__) == {"Law", "Germ", "additive", "mehler", "check_germ", "GermReport", "RandomFunction",
                                "emergence", "Emergence", "ScaleResult", "fit_order", "OrderFit", "weak_limits",
                                "WeakLimits", "MehlerGauge", "finite_form", "FiniteFormResult", "ou_semigroup", "GermError",
                                "LimitWarning"}
    assert lim.GermError is ec.GermError and lim.LimitWarning is ec.LimitWarning
    assert issubclass(GermError, ec.ErrorCalculusError) and issubclass(GermError, ValueError)
    assert issubclass(LimitWarning, UserWarning)
    assert ec.limits is lim
