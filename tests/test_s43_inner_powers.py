"""Powers inside the internal evaluators of layer 3: the jets that compare the two sides of a tie (_ties), the dual
numbers of FormEvaluation (_diagnostics) and the traced numbers (_rounding). Oracle: exact fractions."""
import math
import random
import warnings
from fractions import Fraction

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _rounding, _ties
from errorcalculus import structures as S

P53 = 2.0 ** 53
FAR = [P53 + 2.0, 2.0 ** 60, 2.0 ** 64, -P53, 1.0 - P53, -(2.0 ** 60)]        # the engine refuses x ** p for x < 0
NEAR = [P53, 2.0 - P53, 3.0 - P53, 3.0, 4.0, -3.0]


def _jet(p, x, track):
    return _ties._run(lambda t: t ** p, (x,), 1.0, track=track)[0]


@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("p", FAR + NEAR)
def test_jets_of_a_power_of_a_negative_base(p, track):
    """x ** p at x = -1: (s, -p s, p(p - 1) s) with s = (-1)^p, from the exact integer p."""
    j, n = _jet(p, -1.0, track), int(p)
    s = 1 if n % 2 == 0 else -1
    for got, exact in zip((j.x, j.g, j.h), (s, -n * s, n * (n - 1) * s)):
        assert abs(Fraction(got) / exact - 1) <= Fraction(1, 2 ** 51)


@pytest.mark.parametrize("track", [False, True])
def test_jets_of_a_far_power_near_minus_one(track):
    """x = -(1 - 2^-53): the size of x^p is not 1; the exact power by the mirror base and the parity of p."""
    x, p = -(1.0 - 2.0 ** -53), P53 + 2.0
    j, m = _jet(p, x, track), _jet(p, -x, track)
    assert (j.x, j.g, j.h) == (m.x, -m.g, m.h)
    assert abs(j.x - math.exp(-1.0)) < 1e-15 and j.g < 0.0 < j.h
    if track:
        assert j.e == m.e


def _reference_pow(self, o):
    """The power of a jet by a number as in 0.4.1, for the comparison bit for bit."""
    p = float(np.asarray(o, dtype=float))
    with np.errstate(all="ignore"):
        if not self.r.track:
            return self._un(*(float(t) for t in _ties._rules.pow_number(self.x, p)))
        x, P = self._t(), _ties._T(p)
        if p == 0.0:
            return self._un(1.0, 0.0, 0.0)
        if p == 1.0:
            return self._un(x, 1.0, 0.0)
        return self._un(np.power(x, P), P * np.power(x, P - 1.0), P * (P - 1.0) * np.power(x, P - 2.0))


@pytest.mark.parametrize("track", [False, True])
def test_jets_of_the_other_powers_keep_their_bits(track):
    r = random.Random(43)
    cases = [(x, p) for x in (-1.0, -1.5, 1.0, 0.75) for p in NEAR + [0.0, 1.0, 2.0, math.inf, -math.inf]]
    cases += [(x, p) for x in (1.0, 1.0 - 2.0 ** -53) for p in FAR]                     # x > 0: any exponent
    cases += [(r.uniform(-3.0, 3.0), float(r.randint(-60, 60))) for _ in range(300)]
    cases += [(r.choice((-1.0, 1.0)) * r.uniform(0.1, 3.0), r.uniform(-5.0, 5.0)) for _ in range(300)]   # x < 0: NaN
    for x, p in cases:
        a = _jet(p, x, track)
        b = _ties._run(lambda t, p=p: _reference_pow(t, p), (x,), 1.0, track=track)[0]
        assert repr((a.x, a.g, a.h, a.e)) == repr((b.x, b.g, b.h, b.e)), (x, p)


def _pieces(p, slope, order=1):
    """x ** p on the left of -1, and on the right 1 + slope (x + 1), with the curvature of x ** p at order 2."""
    h = 0.5 * p * (p - 1.0) if order == 2 else 0.0
    return lambda x: 1.0 + slope * (x + 1.0) + h * (x + 1.0) * (x + 1.0) if x >= -1.0 else x ** p


@pytest.mark.parametrize("p", [4.0, P53, P53 + 2.0, 2.0 ** 60, -(2.0 ** 60)])
def test_a_corner_on_a_branch_with_a_far_power_is_refused(p):
    """The derivative of x ** p at -1 is -p for an even p: a slope +p on the right is a corner, -p is not."""
    ou = S.ornstein_uhlenbeck()
    exact = float(Fraction(p) ** 2)
    for run in (ou.gamma, ou.flux):
        with pytest.raises(ec.NonDifferentiableError):
            run(_pieces(p, p), at=-1.0)
    with pytest.raises(ec.NonDifferentiableError):
        ou.local_bias(_pieces(p, p, 2), at=-1.0)
    assert ou.gamma(_pieces(p, -p), at=-1.0) == exact
    assert ou.flux(_pieces(p, -p), at=-1.0)[0] == pytest.approx(-p * ou.density(at=-1.0) * ou.diffusion(at=-1.0)[0, 0],
                                                                rel=1e-14)
    # A[I](-1) = 1/2 and Γ[I] = 1: the bias is -p/2 + p(p - 1)/2
    bias = ou.drift(at=-1.0)[0] * -p + 0.5 * ou.diffusion(at=-1.0)[0, 0] * p * (p - 1.0)
    assert ou.local_bias(_pieces(p, -p, 2), at=-1.0) == pytest.approx(bias, rel=1e-14)


def test_the_corner_on_a_product():
    p, st = 2.0 ** 60, S.product(S.ornstein_uhlenbeck(), S.ornstein_uhlenbeck())
    with pytest.raises(ec.NonDifferentiableError):
        st.gamma(lambda x, y: _pieces(p, p)(x) + y, at=(-1.0, 0.0))
    assert st.gamma(lambda x, y: _pieces(p, -p)(x) + y, at=(-1.0, 0.0)) == 2.0 ** 120


@pytest.mark.parametrize("corner", [True, False])
def test_the_tie_warning_of_a_coefficient_with_a_far_power(corner):
    """The coefficient Γ is 2 + x ** p on the left of -1, p = -2^60 (slope +2^60); on the right, a spike or a passage."""
    p = -(2.0 ** 60)

    def c(x):
        if x >= -1.0:
            return 2.0 + (ec.exp(p * (x + 1.0)) if corner else 2.0 - ec.exp(p * (x + 1.0)))
        return 2.0 + (0.0 * x if x < -1.0 - 1e-12 else x ** p)

    st = S.ErrorStructure.from_density(lambda x: 1.0 + 0.0 * x, c, support=(-2.0, 0.0))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        a = st.drift(at=-1.0)[0]
    assert a == (0.5 * p if corner else -0.5 * p)
    assert [t.category for t in w] == ([ec.TieWarning] if corner else [])


def test_the_far_power_itself_is_still_refused():
    ou = S.ornstein_uhlenbeck()
    box = S.ErrorStructure.from_density(lambda x, y: 1.0 + 0.0 * x, lambda x, y: [[1.0, 0.0], [0.0, 1.0]],
                                        support=((-1.0, 0.0), (0.0, 1.0)), assume=("reflecting_closure",))
    for run in (lambda: ou.gamma(lambda x: x ** 2.0 ** 60, at=-1.0),
                lambda: box.bias(lambda x, y: x ** 2.0 ** 60, at=(-0.5, 0.5), assume_in_domain=True)):
        with pytest.raises(ec.UnsupportedOperationError):
            run()


@pytest.mark.parametrize("q", [P53 + 2.0, 2.0 ** 60, -(2.0 ** 60)])
def test_the_bound_of_a_traced_value_does_not_read_the_sign_of_a_derivative(q):
    a, b = (_rounding.trace(f, _rounding.inputs((-1.0,), (1e-19,)), 1)[0] for f in (lambda z: z ** q, lambda z: (-z) ** q))
    assert (a.v, a.e) == (b.v, b.e)


# --- derivatives lost through a zero intermediate power, in the dual numbers of FormEvaluation --------------------------
def _form(points):
    n = len(points)
    return S.FormEvaluation(S.Measure.atoms(points, [1.0 / n] * n), lambda u, v, x: u.grad(x) * v.grad(x), core="C1",
                            quadrature=2)


@pytest.mark.parametrize("x, p, scale", [(2.0, -1074.0, 1000), (0.5, 1078.0, 1000), (-2.0, -1074.0, 1000),
                                         (-2.0, -1075.0, 1000), (-0.5, 1077.0, 900), (4.0, -540.0, 1000)])
def test_form_energy_of_a_power_whose_intermediate_power_underflows(x, p, scale):
    """2^scale x^p against x: half of 2^scale p x^(p - 1), with p x^(p - 1) rounded among the subnormals."""
    exact = Fraction(int(p)) * Fraction(x) ** (int(p) - 1)
    assert np.power(x, p - 1.0) == 0.0 and float(exact) != 0.0
    got = _form([x]).energy(lambda t: t ** p * 2.0 ** scale, lambda t: t).value
    assert got == float(Fraction(float(exact)) * 2 ** scale / 2)


def test_form_energy_of_the_example_is_exact():
    assert _form([2.0]).energy(lambda t: t ** -1074.0 * 2.0 ** 1000, lambda t: t).value == -537 * 2.0 ** -75


def test_dual_powers_keep_their_other_derivatives():
    """The ordinary derivatives keep their bits, beside one that pow_number loses and at 0."""
    from errorcalculus._diagnostics import _Dual
    from errorcalculus._rules import pow_number

    def dual(v):
        return _Dual(v, np.ones((1, v.size)), np.ones(v.size, dtype=bool))

    r = np.random.default_rng(43)
    v = np.concatenate([r.uniform(-3.0, 3.0, 200), [2.0, 0.0, -0.0, 1e-300, -1e300, math.inf, math.nan]])
    for p in [0.0, 1.0, 2.0, 3.0, 2.5, 0.5, -1.0, -2.0, -1.5, 1e-3, 40.0, -1074.0]:
        with np.errstate(all="ignore"):
            f, f1, _ = pow_number(v, p)
            d = dual(v) ** p
            old = f1 * np.ones(v.size)
        keep = np.isnan(old) | (np.abs(old) > 2.0 ** -1000) | (v == 0.0)
        assert np.asarray(f).tobytes() == d.v.tobytes()
        assert old[keep].tobytes() == d.g[0][keep].tobytes()
    assert (dual(np.array([2.0, 3.0])) ** -1074.0).g[0].tolist() == [-537 * 2.0 ** -1074, 0.0]


def test_dual_power_without_a_zero_derivative_takes_the_usual_path(monkeypatch):
    from errorcalculus import _rules

    def unexpected(*args, **kwargs):
        raise AssertionError("the scaled powers are not needed here")

    monkeypatch.setattr(_rules, "pow_number_scaled", unexpected)
    assert _form([1.0, 2.0]).energy(lambda t: t ** 3.0, lambda t: t).value == 0.5 * (3.0 + 12.0) / 2.0
    assert _form([0.0, 2.0]).energy(lambda t: t ** 3.0 + t ** 0.0, lambda t: t).value == 3.0        # x = 0, p = 0: exact zeros
