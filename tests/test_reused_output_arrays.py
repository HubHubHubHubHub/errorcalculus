"""A function of the user may return the same array at each call, filled again: the results are those of new arrays.

Each case is computed twice, with functions that return new arrays and with functions that write their results into one
buffer, shared by all of them. The numbers must be the same to the last bit. Three of them are compared with the exact
result as well.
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


def fresh(f):
    return f


def one_buffer():
    """A decorator: the arrays of floats returned by all the functions it decorates are views of one buffer."""
    memory = {float: np.empty(2_000_000), complex: np.empty(1000, dtype=complex)}

    def reusing(f):
        def g(*args):
            r = f(*args)
            a = np.asarray(r)
            if a.ndim == 0 or a.dtype.kind not in "fc":                    # a number, or quantities
                return r
            out = memory[complex if a.dtype.kind == "c" else float][:a.size].reshape(a.shape)
            out[...] = a
            return out
        return g
    return reusing


def told(q):
    return [t for v in (q if isinstance(q, tuple) else (q,)) for p in ((v.real, v.imag) if hasattr(v, "imag") else (v,))
            for t in (p.value, p.std, p.bias if p.model.order == 2 else 0.0)]


def pair(order):
    b = {"bias": 0.0} if order == 2 else {}
    m = ec.Model(order=order)
    return m.input(2.0, std=0.1, **b), m.input(3.0, std=0.2, **b)


def two(a, b):
    return [a * b, math.sin(a) + b]


def slopes(a, b):
    return [math.cos(a) * b, math.sin(a)]


def curvatures(a, b):
    return [[-math.sin(a) * b, math.cos(a)], [math.cos(a), 0.0]]


def germ(u):
    return lim.Germ(u(lambda x, z, s: x + s * 0.3 + math.sqrt(s) * z), noise=lim.Law.normal(), expansion="scale")


def box(rng, x, s):
    return x + math.sqrt(s) * rng.standard_normal(x.shape)


SAMPLED = {"method": "sampling", "n_samples": 20_000, "seed": 1, "scales": (0.04, 0.02, 0.01)}


def limits_of(e):
    return [e.bias, e.gamma]


def plane(u):
    return st.ErrorStructure.from_density(u(lambda x, y: np.exp(-(x * x + y * y) / 2)),
                                          u(lambda x, y: np.array([[1 + 0 * x, 0 * x], [0 * x, 2 + 0 * x]])),
                                          support=((-2.0, 2.0), (-2.0, 2.0)), assume=("reflecting_closure",))


CASES = {
    "wrap, two outputs": lambda u: told(ec.wrap(u(two), n_outputs=2)(*pair(1))),
    "wrap, two outputs, order 2": lambda u: told(ec.wrap(u(two), n_outputs=2)(*pair(2))),
    "wrap, two outputs, no check": lambda u: told(ec.wrap(u(two), n_outputs=2, check=False)(*pair(1))),
    "wrap, small arguments": lambda u: told(ec.wrap(u(lambda a: [math.tanh(a / 5e-8), 1 + a]), n_outputs=2)(
        ec.Model(order=2).input(5e-8, std=2.5e-9, bias=0.0))),
    "wrap, array_input": lambda u: told(ec.wrap(u(lambda x: x * x[::-1]), n_outputs=2, array_input=True)(list(pair(2)))),
    "wrap, complex": lambda u: told(ec.wrap(u(lambda a, b: [a * b + 1j * a, 1j * b * b]), n_outputs=2,
                                            complex_output=True)(*pair(2))),
    "wrap, gradient": lambda u: told(ec.wrap(lambda a, b: math.sin(a) * b, gradient=u(slopes))(*pair(2))),
    "wrap, gradient and Hessian": lambda u: told(ec.wrap(lambda a, b: math.sin(a) * b, gradient=u(slopes),
                                                         hessian=u(curvatures))(*pair(2))),
    "wrap, outputs and gradient": lambda u: told(ec.wrap(u(two), n_outputs=2, gradient=u(
        lambda a, b: [[b, a], [math.cos(a), 1.0]]))(*pair(2))),
    "wrap, complex gradient": lambda u: told(ec.wrap(lambda a, b: a * b * 1j, complex_output=True, gradient=u(
        lambda a, b: [1j * b, 1j * a]))(*pair(2))),
    "check_derivatives": lambda u: [repr(ec.check_derivatives(u(two), u(lambda a, b: [[b, a], [math.cos(a), 1.0]]), at=[2.0, 3.0]))],
    "check_derivatives, Hessian": lambda u: [repr(ec.check_derivatives(lambda a, b: math.sin(a) * b, u(slopes),
                                                                       u(curvatures), at=[2.0, 3.0]))],
    "compare_methods": lambda u: [repr(ec.compare_methods(u(lambda a, b: a * b * b), list(pair(2)), seed=1, n_samples=2000))],
    "emergence, function": lambda u: limits_of(lim.emergence(u(np.sin), lim.additive(std=1.0), at=0.4)),
    "emergence, germ by quadrature": lambda u: limits_of(lim.emergence(np.sin, germ(u), at=0.4, method="quadrature")),
    "emergence, germ by antithetic pairs": lambda u: limits_of(lim.emergence(np.sin, germ(u), at=0.4, **SAMPLED)),
    "emergence, sampler and function": lambda u: limits_of(lim.emergence(u(np.sin), lim.Germ.from_sampler(u(box)), at=0.4,
                                                                         **SAMPLED)),
    "emergence, noise by a sampler": lambda u: limits_of(lim.emergence(u(np.sin), lim.additive(
        std=1.0, noise=lim.Law.from_sampler(u(lambda rng, shape: rng.standard_normal(shape)), centred=True, symmetric=True,
                                            reduced=True)), at=0.4, **SAMPLED)),
    "additive germ, functions": lambda u: limits_of(lim.emergence(u(np.sin), lim.additive(
        std=u(lambda x: 1 + x * x), bias=u(np.cos), dim=1), at=0.4)),
    "weak_limits, germ": lambda u: [repr(lim.weak_limits(u(np.sin), u(np.cos), germ(u), law=lim.Law.normal()))],
    "weak_limits, sampler": lambda u: [repr(lim.weak_limits(u(np.sin), u(np.cos), lim.Germ.from_sampler(u(box)),
                                                            law=lim.Law.normal(), n_samples=20_000, seed=1))],
    "finite_form": lambda u: [repr(lim.finite_form(u(np.sin), u(lambda x: x ** 3), tau=0.1))],
    "structure from a density": lambda u: [repr(st.ErrorStructure.from_density(
        u(lambda x: np.exp(-x ** 4)), u(lambda x: 1 / (1 + x * x)), support=(-math.inf, math.inf)).energy(np.sin))],
    "structure from a drift": lambda u: [repr(st.ErrorStructure.from_drift(
        u(lambda x: 1 + x * x), u(lambda x: -x)).energy(np.sin))],
    "check_drift": lambda u: [repr(st.uniform(0.0, 1.0, gamma=1.0).check_drift(u(lambda x: 0.5 - x)))],
    "form along a sequence": lambda u: [repr(st.FormEvaluation(
        st.Measure.density(lambda x: 1 + 0 * x, support=(0, 1)), lambda f, g, x: f.grad(x) * g.grad(x), core="C¹",
        quadrature=24).along(lambda n: u(lambda x: np.sin(n * x)), ns=(1, 2, 4)))],
    "structure in the plane": lambda u: [repr(plane(u).energy(lambda x, y: x * y))],
    "operator": lambda u: [repr(BiasOperator(drift=u(lambda w: -w / 2), diffusion=u(lambda w: np.array([[1 + w[0] ** 2]])),
                                             dimension=1).coefficients(at=[0.7]))],
    "operator, transported": lambda u: [repr(BiasOperator(drift=lambda w: -w / 2, diffusion=lambda w: [[1 + w[0] ** 2]], dimension=1)
                                             .transport(lambda x: u(lambda x: np.array([math.exp(x)]))(x) if isinstance(x, float)
                                                        else [ec.exp(x)], inverse=u(lambda y: np.array([math.log(y)])))
                                             .coefficients(at=[0.7]))],
}


@pytest.mark.parametrize("name", CASES)
def test_one_buffer_gives_the_numbers_of_new_arrays(name):
    with warnings.catch_warnings(record=True) as expected:
        warnings.simplefilter("always")
        new = CASES[name](fresh)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        reused = CASES[name](one_buffer())
    assert reused == new
    assert [str(w.message) for w in seen] == [str(w.message) for w in expected]


def test_exact_results_with_one_buffer():
    u = one_buffer()
    p, q = ec.wrap(u(two), n_outputs=2)(*pair(1))
    assert (p.value, p.std) == (6.0, pytest.approx(0.5, rel=1e-8))
    assert q.std == pytest.approx(math.hypot(0.1 * math.cos(2.0), 0.2), rel=1e-8)
    r = ec.wrap(lambda a, b: math.sin(a) * b, gradient=u(slopes))(*pair(2))
    assert r.bias == pytest.approx(-0.5 * 0.01 * math.sin(2.0) * 3.0, rel=1e-6)
    e = lim.emergence(np.sin, germ(u), at=0.4, **SAMPLED)
    assert e.gamma == pytest.approx(math.cos(0.4) ** 2, rel=0.05)


class Tensor:
    """An object that NumPy converts, with the signature of ``__array__`` before NumPy 2 (without ``copy``)."""

    def __init__(self, a):
        self.a = np.array(a)

    def __array__(self, dtype=None):
        return self.a if dtype is None else self.a.astype(dtype)


def converted(f):
    def g(*args):
        r = f(*args)
        a = np.asarray(r)
        return r if a.ndim == 0 or a.dtype.kind != "f" else Tensor(a)
    return g


@pytest.mark.parametrize("name", [
    "wrap, two outputs", "wrap, gradient", "wrap, outputs and gradient", "emergence, germ by quadrature",
    "emergence, germ by antithetic pairs", "emergence, noise by a sampler", "structure from a density",
    "structure from a drift", "check_drift", "structure in the plane", "operator"])
def test_an_object_converted_by_numpy_gives_no_new_warning(name):
    """The copy is taken after the conversion: NumPy 2 warns when it asks such an object for a copy."""
    new = CASES[name](fresh)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert CASES[name](converted) == new
