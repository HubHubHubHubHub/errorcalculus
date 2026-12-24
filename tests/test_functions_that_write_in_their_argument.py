"""A function of the user may write in the arrays it receives: the results are those of the same function without it.

Each case is computed with ordinary functions, then with the same functions made to write in their arguments, in two
ways: the result written in the argument of the same shape and returned (``np.multiply(x, x, out=x)``, ``w *= -0.5``),
and every array received destroyed after the computation. The numbers must be the same to the last bit, and so must the
warnings. Some cases are compared with the exact result as well.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim
from errorcalculus import structures as st
from errorcalculus.operators import BiasOperator


def ordinary(f):
    return f


def writing(f):
    """f, its result written in the first argument of the same shape and type, and returned there."""
    def g(*args):
        r = f(*args)
        if isinstance(r, np.ndarray) and r.ndim:
            for a in args:
                if isinstance(a, np.ndarray) and a.shape == r.shape and a.dtype == r.dtype:
                    a[...] = r
                    return a
        return r
    return g


def destroying(f):
    """f, every array of numbers it receives filled with NaN after the computation."""
    def g(*args):
        r = f(*args)
        r = np.array(r) if isinstance(r, np.ndarray) else r
        r = tuple(np.array(v) if isinstance(v, np.ndarray) else v for v in r) if isinstance(r, tuple) else r
        for a in args:
            if isinstance(a, np.ndarray) and a.dtype.kind in "fc":
                a[...] = np.nan
        return r
    return g


def pair():
    m = ec.Model(order=2)
    return [m.input(2.0, std=0.1, bias=0.0), m.input(3.0, std=0.2, bias=0.0)]


def vector():
    m = ec.Model(order=2)
    return [ec.array([m.input(2.0, std=0.1, bias=0.0), m.input(3.0, std=0.2, bias=0.0)]), m.input(1.5, std=0.1, bias=0.0)]


def same_twice():
    x = ec.Model(order=2).input(2.0, std=0.1, bias=0.0)
    return [x, x]


SAMPLED = {"method": "sampling", "n_samples": 20_000, "seed": 1, "scales": (0.04, 0.02, 0.01)}
METHODS = ("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo", "taylor2")


def compared(f, inputs, **kw):
    if inputs[-1] is None:                                              # the previous input, given twice
        inputs = [*inputs[:-1], inputs[-2]]
    kw = {"seed": 1, "n_samples": 2000, "methods": METHODS, **kw}
    return ec.compare_methods(f, inputs, **kw)


def germ(u):
    return lim.Germ(u(lambda x, z, s: x + s * 0.3 + math.sqrt(s) * z), noise=lim.Law.normal(), expansion="scale")


def quiet_germ(u):
    return lim.Germ(u(lambda x, s: x + s * np.cos(x)), noise=None, expansion="scale")


def box(rng, x, s):
    return x + math.sqrt(s) * rng.standard_normal(x.shape)


def moving(u):
    return lim.additive(std=u(lambda x: 1 + 0.1 * x * x), bias=u(np.cos), dim=1)


def sheared(u):
    return lim.additive(sharp=u(lambda x: np.array([[1 + x[0] ** 2, 0 * x[0]], [0.3 * x[1], 1 + 0 * x[0]]])),
                        bias=u(np.cos), dim=2, n_sources=2)


def random(u, estimand):
    return lim.RandomFunction(u(lambda x, rng: np.sin(x) * (1 + 0.1 * rng.standard_normal(x.shape))), estimand=estimand)


def perturbed(u):
    x, z = np.array([0.1, 0.2]), np.array([1.0, -1.0])
    return [germ(u).perturb(x, z, 0.01), x, z]


def quartic(u):
    return st.ErrorStructure.from_density(u(lambda x: np.exp(-x ** 4)), u(lambda x: 1 / (1 + x * x)),
                                          support=(-math.inf, math.inf))


def quartic_log(u):
    return st.ErrorStructure.from_density(u(lambda x: -x ** 4), u(lambda x: 1 / (1 + x * x)),
                                          support=(-math.inf, math.inf), log=True)


def drifting(u):
    return st.ErrorStructure.from_drift(u(lambda x: 1 + x * x), u(lambda x: -x))


def values_of(S):
    return [S.density(at=0.3), S.diffusion(at=0.3), S.drift(at=0.3), S.local_bias(ec.sin, at=0.3), S.sample(5, seed=1)]


def plane(u):
    return st.ErrorStructure.from_density(u(lambda x, y: np.exp(-(x * x + y * y) / 2)),
                                          u(lambda x, y: np.array([[1 + 0 * x, 0 * x], [0 * x, 2 + 0 * x]])),
                                          support=((-2.0, 2.0), (-2.0, 2.0)), assume=("reflecting_closure",))


def exponential(u):
    """The image of a uniform law by exp."""
    T = st.uniform(0.0, 1.0, gamma=1.0).image(u(lambda x: np.exp(x) if isinstance(x, (float, np.ndarray)) else ec.exp(x)),
                                              inverse=u(lambda y: np.log(y) if isinstance(y, (float, np.ndarray)) else ec.log(y)))
    return [T.energy(np.sin), T.density(at=1.2), T.sample(4, seed=1)]


def form(u, law=None, path=None):
    law = law or st.Measure.density(u(lambda x: 1 + 0 * x), support=(0, 1), path=path)
    return st.FormEvaluation(law, u(lambda f, g, x: f(x) * g(x) * x ** 2 + f.grad(x) * g.grad(x)), core="C¹", quadrature=24)


def operator(u):
    return BiasOperator(drift=u(lambda w: -w / 2), diffusion=u(lambda w: np.array([[1 + w[0] ** 2]])), dimension=1)


def operator2(u):
    return BiasOperator(drift=u(lambda w: np.array([-w[0] / 2, w[1] * w[0]])),
                        diffusion=u(lambda w: np.array([[1 + w[0] ** 2, 0.1], [0.1, 2 + w[1] ** 2]])), dimension=2)


def at_the_users_point(u):
    at = np.array([0.7])
    return [operator(u).coefficients(at=at), at]


CASES = {
    "wrap, array_input": lambda u: ec.wrap(u(lambda x: x * x[::-1]), n_outputs=2, array_input=True)(pair()),
    "wrap, array_input, derivatives": lambda u: ec.wrap(
        u(lambda x: x * x[::-1]), n_outputs=2, array_input=True, gradient=u(lambda x: np.array([[x[1], x[0]], [x[1], x[0]]])),
        hessian=u(lambda x: np.array([[[0.0, 1.0], [1.0, 0.0]], [[0.0, 1.0], [1.0, 0.0]]])))(pair()),
    "check_derivatives, array_input": lambda u: ec.check_derivatives(
        u(lambda x: x * x[::-1]), u(lambda x: np.array([[x[1], x[0]], [x[1], x[0]]])), at=[2.0, 3.0], array_input=True),
    "compare_methods": lambda u: compared(u(lambda a, b: a * b * b), pair()),
    "compare_methods, loop": lambda u: compared(u(lambda a, b: a * b * b), pair(), vectorized=False),
    "compare_methods, complex": lambda u: compared(u(lambda a, b: a * b * (1 + 1j * b)), pair(), complex_output=True),
    "compare_methods, complex, real parts": lambda u: compared(u(lambda a, b: a * b * b), pair(), complex_output=True),
    "compare_methods, array": lambda u: compared(u(lambda v, c: v[0] * v[1] * c), vector()),
    "compare_methods, array, loop": lambda u: compared(u(lambda v, c: v[0] * v[1] * c), vector(), vectorized=False),
    "compare_methods, one input twice": lambda u: compared(u(lambda a, b: a * b * b), same_twice()),
    "compare_methods, array and one input twice": lambda u: compared(u(lambda v, c, d: v[0] * c * d * d), [*vector(), None]),
    "compare_methods, distribution": lambda u: compared(
        u(lambda a, b: a * b * b), pair(), methods=METHODS[:5], distribution=u(lambda rng, shape: rng.standard_normal(shape))),
    "sigma_points": lambda u: ec.compare.sigma_points(u(lambda a, b: a * b * b), pair()),
    "monte_carlo": lambda u: ec.compare.monte_carlo(u(lambda a, b: a * b * b), pair(), seed=3, n_samples=4000),
    "taylor2": lambda u: ec.compare.taylor2_variance(u(lambda a, b: a * b * b), pair()),
    "operator": lambda u: operator(u).coefficients(at=[0.7]),
    "operator, point of the user": at_the_users_point,
    "operator, apply and gamma": lambda u: [operator2(u).apply(lambda x, y: ec.sin(x) * y, at=[0.7, 0.1]),
                                            operator2(u).gamma(lambda x, y: ec.sin(x) * y, at=[0.7, 0.1])],
    "operator, transported": lambda u: operator(u).transport(
        lambda x: [math.exp(x) if isinstance(x, float) else ec.exp(x)], inverse=lambda y: [math.log(y)]).coefficients(at=[0.7]),
    "emergence, function": lambda u: lim.emergence(u(np.sin), lim.additive(std=1.0), at=0.4),
    "emergence, function, sampling": lambda u: lim.emergence(u(np.sin), lim.additive(std=1.0), at=0.4, **SAMPLED),
    "emergence, germ": lambda u: lim.emergence(u(np.sin), germ(u), at=0.4, method="quadrature"),
    "emergence, germ, sampling": lambda u: lim.emergence(u(np.sin), germ(u), at=0.4, **SAMPLED),
    "emergence, germ, control": lambda u: lim.emergence(np.sin, germ(u), at=0.4, variance_reduction="control", **SAMPLED),
    "emergence, germ without noise": lambda u: lim.emergence(u(np.sin), quiet_germ(u), at=0.4),
    "emergence, additive, functions of x": lambda u: lim.emergence(u(np.sin), moving(u), at=0.4),
    "emergence, additive, functions of x, sampling": lambda u: lim.emergence(u(np.sin), moving(u), at=0.4, **SAMPLED),
    "emergence, additive, sharp of x": lambda u: lim.emergence(u(lambda X: np.sin(X[0]) * X[1]), sheared(u), at=[0.4, 0.7]),
    "emergence, inputs": lambda u: lim.emergence(u(lambda a, b: a * np.sin(b)), lim.Germ.from_inputs(pair())),
    "emergence, one input twice": lambda u: lim.emergence(u(lambda a, b: a * np.sin(b)), lim.Germ.from_inputs(same_twice())),
    "emergence, random function, path": lambda u: lim.emergence(random(u, "path"), lim.additive(std=1.0), at=0.4, **SAMPLED),
    "emergence, random function, mean": lambda u: lim.emergence(random(u, "mean"), lim.additive(std=1.0), at=0.4, **SAMPLED),
    "emergence, black box": lambda u: lim.emergence(u(np.sin), lim.Germ.from_sampler(u(box)), at=0.4, **SAMPLED),
    "emergence, noise by a density": lambda u: lim.emergence(u(np.sin), lim.additive(
        std=1.0, noise=lim.Law.from_density(u(lambda z: np.exp(-z * z / 2)), support=(-math.inf, math.inf))), at=0.4),
    "check_germ": lambda u: lim.check_germ(germ(u), at=0.4),
    "check_germ, additive, functions of x": lambda u: lim.check_germ(moving(u), at=0.4),
    "germ, perturb": perturbed,
    "germ, sample": lambda u: [germ(u).sample(0.4, scale=0.01, size=5, seed=1), moving(u).sample(0.4, scale=0.01, size=5, seed=1)],
    "weak_limits": lambda u: lim.weak_limits(u(np.sin), u(np.cos), germ(u), law=lim.Law.normal(),
                                             weight=u(lambda x: 1 / (1 + x * x))),
    "weak_limits, sampling": lambda u: lim.weak_limits(u(np.sin), u(np.cos), germ(u), law=lim.Law.normal(), method="sampling",
                                                       n_samples=20_000, seed=1),
    "weak_limits, black box": lambda u: lim.weak_limits(u(np.sin), u(np.cos), lim.Germ.from_sampler(u(box)), law=lim.Law.normal(),
                                                        n_samples=20_000, seed=1),
    "weak_limits, additive, functions of x": lambda u: lim.weak_limits(u(np.sin), u(np.cos), moving(u), law=lim.Law.normal()),
    "finite_form": lambda u: lim.finite_form(u(np.sin), u(lambda x: x ** 3), tau=0.1),
    "ou_semigroup": lambda u: lim.ou_semigroup(u(np.sin), tau=0.3, at=0.2),
    "law from a density": lambda u: lim.Law.from_density(u(lambda z: np.exp(-z ** 4)), support=(-math.inf, math.inf)).nodes(8),
    "structure from a density": lambda u: [quartic(u).energy(u(np.sin), u(np.cos)), *values_of(quartic(u))],
    "structure from log p": lambda u: quartic_log(u).energy(np.sin),
    "structure from a density, germ": lambda u: lim.emergence(quartic(u).points_function(u(np.sin)), quartic(u).germ(), at=0.3),
    "structure from a drift": lambda u: [drifting(u).energy(np.sin), *values_of(drifting(u))],
    "check_drift": lambda u: st.uniform(0.0, 1.0, gamma=1.0).check_drift(u(lambda x: 0.5 - x)),
    "check_generator": lambda u: plane(u).check_generator(lambda x, y: x * y, u(lambda x, y: -x * y - x * y * 2)),
    "product": lambda u: st.product(quartic(u), drifting(u)).energy(u(lambda x, y: np.sin(x) * y), nodes=12),
    "structure in the plane": lambda u: [plane(u).energy(u(lambda x, y: x * y)), plane(u).drift(at=(0.3, 0.2)),
                                         plane(u).density(at=(0.3, 0.2))],
    "image": exponential,
    "semigroup": lambda u: [st.ornstein_uhlenbeck().semigroup(u(np.sin), tau=0.3, at=0.2),
                            st.ornstein_uhlenbeck(gamma=0.0).semigroup(u(np.sin), tau=0.3, at=0.2)],
    "hamza_report": lambda u: st.hamza_report(u(lambda x: np.exp(-x * x)), u(lambda x: 1 + x * x), support=(-3.0, 3.0)),
    "form": lambda u: [form(u).norm(u(np.sin)), form(u).energy(u(np.sin)), form(u).energy(u(np.sin), u(np.cos))],
    "form along a sequence": lambda u: form(u).along(lambda n: u(lambda x: np.sin(n * x)), ns=(1, 2, 4), pairs="all"),
    "form on a path": lambda u: st.FormEvaluation(
        st.Measure.density(u(lambda t: 1 + 0 * t), support=(0, 1), path=u(lambda t: (t, t * t))),
        u(lambda f, g, x: np.sum(f.grad(x) * g.grad(x), axis=0)), core="C¹", quadrature=24).energy(u(lambda x, y: x * y)),
}


def outcome(case, u):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = case(u)
    return pieces(r), [str(v.message) for v in w]


def pieces(r):
    """The numbers of a result, readable and exact."""
    if isinstance(r, (list, tuple)):
        return [p for v in r for p in pieces(v)]
    if isinstance(r, np.ndarray):
        return [r.shape, repr(r.tolist())]
    if isinstance(r, ec.Quantity):
        return [repr((r.value, r.std, r.bias))]
    if hasattr(r, "__dataclass_fields__"):
        return [p for k in r.__dataclass_fields__ for p in [k, *pieces(getattr(r, k))]]
    return [repr(r)]


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("how", [writing, destroying])
def test_the_numbers_are_those_of_an_ordinary_function(name, how):
    assert outcome(CASES[name], how) == outcome(CASES[name], ordinary)


def test_exact_results():
    def half(w):
        w *= -0.5
        return w

    at = np.array([0.7])
    b, D = BiasOperator(drift=half, diffusion=lambda w: np.array([[1 + w[0] ** 2]]), dimension=1).coefficients(at=at)
    assert (b[0], D[0, 0], at[0]) == (-0.35, 1.0 + 0.7 ** 2, 0.7)

    def prod(a, b):
        if isinstance(a, np.ndarray):
            np.multiply(a, b * b, out=a)
            return a
        return a * b * b

    r = ec.compare_methods(prod, pair(), seed=1, n_samples=2000, methods=("sigma_points", "taylor2"))
    assert [v.value for v in r.results.values()] == [18.0, 18.0]

    def one_plus_square(x):
        np.multiply(x, x, out=x)
        x += 1.0
        return x

    e = lim.emergence(np.sin, lim.additive(std=one_plus_square, dim=1), at=0.4)
    assert e.gamma == pytest.approx((1.16 * math.cos(0.4)) ** 2, rel=1e-6)
    assert e.bias == pytest.approx(-0.5 * 1.16 ** 2 * math.sin(0.4), rel=1e-6)


def test_an_input_given_twice():
    """The two arguments are two arrays: writing in the first does not change the second."""
    def doubled(a, b):
        a *= 2.0
        return a * b

    def expected(a, b):
        return 2.0 * a * b

    for f, g in ((compared(doubled, same_twice()), compared(expected, same_twice())),
                 (compared(doubled, same_twice(), complex_output=True), compared(expected, same_twice(), complex_output=True)),
                 (lim.emergence(doubled, lim.Germ.from_inputs(same_twice())),
                  lim.emergence(expected, lim.Germ.from_inputs(same_twice())))):
        assert pieces(f) == pieces(g)


@pytest.mark.parametrize("pairs", ["far", "all"])
def test_a_form_that_writes_in_the_values_it_asks_for(pairs):
    """u(x) and u.grad(x) are computed once at the nodes: what the form does with the arrays is lost."""
    def product(f, g, x):
        a, b = f(x), f.grad(x)
        a *= g(x)
        b *= g.grad(x)
        a += b
        return a

    def table(form):
        F = st.FormEvaluation(st.Measure.density(lambda x: 1 + 0 * x, support=(0, 1)), form, core="C¹", quadrature=24)
        return pieces([F.along(lambda n: (lambda x: np.sin(n * x)), ns=(1, 2, 4), pairs=pairs), F.energy(np.sin), F.energy(np.sin, np.cos)])

    assert table(product) == table(lambda f, g, x: f(x) * g(x) + f.grad(x) * g.grad(x))


def test_a_form_that_writes_in_the_gradients_in_the_plane():
    def product(f, g, x):
        b = f.grad(x)
        b *= g.grad(x)
        return np.sum(b, axis=0)

    def table(form):
        F = st.FormEvaluation(st.Measure.density(lambda x, y: 1 + 0 * x, support=((0, 1), (0, 1))), form, core="C¹", quadrature=8)
        return pieces(F.along(lambda n: (lambda x, y: np.sin(n * x) * y), ns=(1, 2, 4), pairs="all"))

    assert table(product) == table(lambda f, g, x: np.sum(f.grad(x) * g.grad(x), axis=0))


def test_a_form_that_moves_its_points_reads_the_functions_there():
    """x[...] = 2x, then u(x): the values at 2x, not those kept at the nodes."""
    def moved(f, g, x):
        x *= 2.0
        return f(x) * g(x)

    law = st.Measure.density(lambda x: 1 + 0 * x, support=(0, 1))
    F, G = (st.FormEvaluation(law, h, core="C¹", quadrature=24) for h in (moved, lambda f, g, x: f(2.0 * x) * g(2.0 * x)))
    assert F.energy(np.sin).value == G.energy(np.sin).value
    assert F.energy(np.sin).value == pytest.approx(0.5 * (0.5 - math.sin(4.0) / 8), rel=1e-12)


def test_the_values_at_the_nodes_are_computed_once():
    calls = []

    def f(x):
        calls.append(1)
        return np.sin(x)

    F = st.FormEvaluation(st.Measure.density(lambda x: 1 + 0 * x, support=(0, 1)), lambda f, g, x: f(x) * g(x) + f(x),
                          core="C¹", quadrature=24)
    F.energy(f)
    assert len(calls) == 2                                              # the rule, and its check with half the nodes


def test_the_constants_given_as_arrays_may_change_afterwards():
    """An array of constants is read when it is given."""
    for build in (lambda a: lim.additive(std=a), lambda a: lim.additive(std=[1.0, 1.0], bias=a),
                  lambda a: lim.additive(sharp=a.reshape(2, 1)), lambda a: lim.mehler(dim=2, mean=a),
                  lambda a: lim.mehler(dim=2, std=a)):
        a = np.array([0.5, 0.25])
        g = build(a)
        before = g.sample([0.4, 0.7], scale=0.01, size=5, seed=1)
        a *= 3.0
        assert np.array_equal(g.sample([0.4, 0.7], scale=0.01, size=5, seed=1), before)
    for step in (np.array([1e-3, 2e-3]), [1e-3, 2e-3]):
        f = ec.wrap(lambda a, b: math.sin(a) * b, step=step)
        before = pieces(f(*pair()))
        step[0], step[1] = 0.1, 0.2
        assert pieces(f(*pair())) == before


def test_the_differences_of_a_sequence_reuse_the_values_kept():
    """along(pairs="all") reads u_n − u_m at the nodes: each u_n is computed once for the rule, and once for its check."""
    calls = []

    def member(n):
        def u(x):
            calls.append(n)
            return np.sin(n * x)
        return u

    F = st.FormEvaluation(st.Measure.density(lambda x: 1 + 0 * x, support=(0, 1)), lambda f, g, x: f(x) * g(x), core="C¹",
                          quadrature=24)
    F.along(member, ns=(1, 2, 4), pairs="all")
    assert [calls.count(n) for n in (1, 2, 4)] == [2, 2, 2]


def test_perturb_keeps_the_order_in_memory():
    """The function receives a copy laid out as the array of the user."""
    seen = []

    def f(x, z, s):
        seen.append((x.flags["F_CONTIGUOUS"], x.flags["C_CONTIGUOUS"]))
        return x + math.sqrt(s) * z

    g = lim.Germ(f, noise=lim.Law.normal(dim=2), dim=2, expansion="scale")
    x, z = np.arange(6.0).reshape(2, 3), np.ones((2, 3))
    g.perturb(np.asfortranarray(x), z, 0.01)
    g.perturb(x, z, 0.01)
    assert seen == [(True, False), (False, True)]


def test_an_ordinary_call_gives_the_array_itself():
    """wrap(array_input=True) and points_function on numbers: a direct call, as the register says."""
    def twice(x):
        x *= 2.0
        return x[0] if x.ndim else x

    for f in (ec.wrap(twice, array_input=True), quartic(ordinary).points_function(twice)):
        x = np.array([1.0, 3.0])
        f(x)
        assert x.tolist() == [2.0, 6.0]
