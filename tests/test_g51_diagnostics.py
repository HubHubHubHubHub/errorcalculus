"""G51: the diagnostics of closability. ``hamza_report`` (local exponents, conditional statements) and
``FormEvaluation`` (norms and energies along a sequence) on examples in closed form.

Sources: N. Bouleau, *Error Calculus for Finance and Physics*, 2003, Definition III.20 and Proposition III.21 (p. 46–47),
Examples III.22 (p. 47), III.26 and III.27 (p. 48–49). ℰ = ½E[Γ]. The expected values are exact (closed forms in the
comments)."""

import itertools
import math
import pickle

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st
from errorcalculus.structures import FormEvaluation, Measure, hamza_report

INF = math.inf


def _one(x):
    return 1.0 + 0.0 * x


def _report(a, **kw):
    kw.setdefault("support", (-1.0, 1.0))
    return hamza_report(_one, a, **kw)


# --- Hamza ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("declared", [(), (0.0,)])
@pytest.mark.parametrize("alpha, expected", [(0.5, "regular"), (0.9, "regular"), (1.0, "not regular"),
                                             (1.5, "not regular"), (2.0, "not regular")])
def test_exponent_of_a_pure_power(alpha, expected, declared):
    r = _report(lambda x: abs(x) ** alpha, singular_points=declared)
    (p,) = r.points
    assert p.if_power_law == expected
    assert abs(p.x) <= 1e-15 and p.source == ("declared" if declared else "detected")
    assert p.left.exponent == pytest.approx(alpha, abs=1e-6) and p.right.exponent == pytest.approx(alpha, abs=1e-6)


@pytest.mark.parametrize("beta", [0.5, 1.0, 2.0])
def test_logarithmic_corrections_are_indeterminate(beta):
    # |x| log^β(1/|x|): regular if and only if β > 1; the slope 1 − β/log(1/|x|) is below 1 in the three cases
    r = _report(lambda x: abs(x) * (-ec.log(abs(x))) ** beta, support=(-0.5, 0.5), singular_points=(0.0,))
    (p,) = r.points
    assert p.if_power_law == "indeterminate" and p.right.exponent < 1.0


@pytest.mark.parametrize("x0", [0.3, 1.0 / 3.0, -7.25])
@pytest.mark.parametrize("alpha, expected", [(0.5, "regular"), (1.0, "not regular"), (2.0, "not regular"),
                                             (3.0, "not regular")])
def test_zero_away_from_the_origin_with_a_smooth_factor(x0, alpha, expected):
    r = hamza_report(lambda x: ec.exp(-x * x / 8), lambda x: abs(x - x0) ** alpha * (2 + ec.sin(x)), support=(-9.0, 4.0))
    (p,) = r.points
    assert p.x == pytest.approx(x0, abs=1e-14) and p.if_power_law == expected
    assert p.right.exponent == pytest.approx(alpha, abs=1e-5)


def test_two_sides_are_read_separately():
    def a(x):
        return ec.sqrt(x) if x > 0 else x * x

    (p,) = _report(a, singular_points=(0.0,)).points
    assert (p.left.if_power_law, p.right.if_power_law, p.if_power_law) == ("not regular", "regular", "not regular")


def test_no_zero_no_point():
    assert hamza_report(lambda x: ec.exp(-x * x / 2), lambda x: 1 + x * x, support=(-INF, INF)).points == ()
    (p,) = hamza_report(lambda x: ec.exp(-x * x / 2), lambda x: x * x, support=(-INF, INF)).points
    assert p.x == pytest.approx(0.0, abs=1e-15) and p.if_power_law == "not regular"


def test_zero_on_an_interval_has_no_exponent():
    r = _report(lambda x: np.maximum(x, 0.0) ** 2)
    (p,) = r.points
    assert p.if_power_law == "not isolated" and p.left is None and p.right is None


def test_pole_of_the_density():
    (p,) = hamza_report(lambda x: 1 / ec.sqrt(abs(x)), _one, support=(-1, 1), singular_points=(0.0,)).points
    assert p.if_power_law == "regular" and p.right.exponent == pytest.approx(-0.5, abs=1e-9)


def test_hamza_statements_are_conditional():
    r = _report(lambda x: abs(x) ** 1.5)
    text = r.table()
    assert "if a(x) ~ K|x − x₀|^α" in text and "Example III.22" in text
    for word in ("is closable", "not closable", "non-closable"):
        assert word not in text
    assert pickle.loads(pickle.dumps(r)) == r


@pytest.mark.parametrize("call", [
    lambda: _report(lambda x: x), lambda: _report(_one, singular_points=(2.0,)), lambda: _report(_one, support=(1.0, 0.0)),
    lambda: hamza_report(1.0, _one, support=(0, 1)), lambda: _report(_one, grid=[0.1]),
    lambda: _report(_one, grid=[0.1, 0.5, 3.0])])
def test_hamza_refusals(call):
    with pytest.raises((ec.InputError, st.StructureError)):
        call()


# --- Example III.26: atoms and a form that is not local ---------------------------------------------------------------------
def _iii26(k=80):
    pts = [0.0] + [1.0 / n for n in range(1, k + 1)]
    w = [0.5] + [2.0 ** -(n + 1) for n in range(1, k + 1)]
    return FormEvaluation(Measure.atoms(pts, w, remainder=2.0 ** -(k + 1)), lambda u, v, x: u.grad(0.0) * v.grad(0.0) + 0 * x,
                          core="f in L²(P) with a derivative at 0 along the points 1/n", quadrature=2, name="III.26")


def test_example_iii_26():
    # ‖fₙ‖² = Σ 2^{−k−1} k^{−2} e^{−2n/k}, series summed with 30 digits; ℰ[fₙ] = ½, ℰ[fₙ − f_m] = 0
    W = _iii26().along(lambda n: (lambda x: x * ec.exp(-n * x)), ns=(1, 4, 16, 64))
    norms2 = (0.050754805036405065, 0.0016320363849286234, 5.0653117899634511e-6, 1.4265487387252919e-10)
    for n, I, sq in zip(W.ns, W.norms, norms2):
        assert I.value == pytest.approx(math.sqrt(sq), rel=1e-12) and I.value <= 1 / (math.e * n)
        assert I.status == "checked"
    assert [e.value for e in W.energies] == [0.5] * 4
    assert [e.value for e in W.difference_energies] == [0.0] * 6


# --- Example III.27: a square and its diagonal ------------------------------------------------------------------------------
def _gradient(u, v, x):
    return np.sum(u.grad(x) * v.grad(x), axis=0)


def _iii27_sequence(n):
    K = math.sqrt(109395 / 16384)

    def eta(x):
        return np.maximum(1 - (4 * x - 2) ** 2, 0.0) ** 2

    return lambda x, y: K * eta(x) * eta(y) * (y - x) * ec.exp(-n * n * (y - x) ** 2)


def _iii27_bound(n, m):
    b = [0.46999280149331259 / k + 12.853432471331323 / k ** 3 for k in (n, m)]
    return (math.sqrt(b[0]) + math.sqrt(b[1])) ** 2


def test_example_iii_27_in_the_core():
    cut = [0.0, 0.25, 0.375, 0.5, 0.625, 0.75, 1.0]
    area = Measure.density(lambda x, y: 1.0 + 0 * x, support=((0, 1), (0, 1)), weight=0.5, breaks=(cut, cut))
    diag = Measure.density(_one, support=(0, 1), weight=0.5, breaks=cut, path=lambda t: (t, t))
    F = FormEvaluation(area + diag, _gradient, core="C¹ with compact support in ]0, 1[²", quadrature=40)
    W = F.along(_iii27_sequence, ns=(4, 16, 64), bound=_iii27_bound)
    for got, val in zip(W.energies, (0.60208819880025631, 0.52903772456308074, 0.50733787193433306)):
        assert got.value == pytest.approx(val, rel=1e-11)
    for got, val in zip(W.norms, (0.026595473534277466, 0.0058522451092205517, 7.7032324817260813e-4)):
        assert got.value == pytest.approx(val, rel=1e-10)
    assert W.pairs == ((4, 16), (4, 64), (16, 64))
    for got, val, b in zip(W.difference_energies, (0.096844588730967639, 0.10866202537241144, 0.031597566920700027),
                           W.bounds):
        assert got.value == pytest.approx(val, rel=1e-10) and got.value <= b
    only = FormEvaluation(Measure.density(_one, support=(0, 1), breaks=cut, path=lambda t: (t, t)), _gradient,
                          core="the diagonal part", quadrature=16)
    for n in (4, 16, 64):                                      # the diagonal carries ½ of ½∫|∇fₙ|², for every n
        assert 0.5 * only.energy(_iii27_sequence(n)).value == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize("n", [4, 16, 64])
def test_example_iii_27_clipped_difference(n):
    # x = r, y = r + s in the triangle s > 0 and its mirror: the kink |y − x| = 1/n is the break s = 1/n
    def part(sign):
        def path(s, t):
            r = t * (1 - s)
            return (r, r + s) if sign > 0 else (r + s, r)
        return Measure.density(lambda s, t: 1 - s, support=((0, 1), (0, 1)), weight=0.5, path=path,
                               breaks=([0.0, 1.0 / n, 1.0], [0.0, 1.0]))

    diag = Measure.density(_one, support=(0, 1), weight=0.5, path=lambda t: (t, t))
    F = FormEvaluation(part(1) + part(-1) + diag, _gradient, core="Lipschitz functions (not the C¹ core of the book)",
                       quadrature=8)

    def f(x, y):
        return np.minimum(np.maximum(y - x, -1.0 / n), 1.0 / n)

    assert F.energy(f).value == pytest.approx(0.5 + 1 / n - 1 / (2 * n * n), rel=1e-13)
    assert F.norm(f).value ** 2 == pytest.approx(1 / (2 * n ** 2) - 2 / (3 * n ** 3) + 1 / (4 * n ** 4), rel=1e-12)


# --- the reference pair: the same energies, opposite differences ---------------------------------------------------------------
def test_common_error_of_the_mean():
    # N(0, 1) inputs, Γ[F] = ΣF_j² + (ΣF_j)², u_N the mean of N inputs; the means of the blocks are sufficient
    ns = (100, 200, 400, 800)
    sizes = np.diff((0,) + ns).astype(float)
    P = st.product(*[st.ornstein_uhlenbeck(std=1 / math.sqrt(s)) for s in sizes])

    def form(u, v, x):
        a, b = u.grad(x), v.grad(x)
        return np.sum(a * b / sizes[:, None], axis=0) + np.sum(a, axis=0) * np.sum(b, axis=0)

    def mean(n):
        k = ns.index(n) + 1
        return lambda *b: sum(s * t for s, t in zip(sizes[:k], b)) / n

    W = FormEvaluation(Measure.law(P), form, core="smooth cylinder functions", quadrature=4).along(mean, ns=ns)
    for n, I, E in zip(ns, W.norms, W.energies):
        assert I.value == pytest.approx(1 / math.sqrt(n), rel=1e-12)
        assert E.value == pytest.approx(0.5 + 1 / (2 * n), rel=1e-12)
    for (n, m), E in zip(W.pairs, W.difference_energies):
        assert E.value == pytest.approx(0.5 * (1 / n - 1 / m), rel=1e-10)
    assert (W.norms[0].value, W.energies[0].value, W.difference_energies[0].value) == pytest.approx((0.1, 0.505, 0.0025))


def _maximum_of_uniforms(ns):
    """The maxima of successive blocks of uniform variables, by ordered sectors: no kink inside a sector."""
    sizes = [b - a for a, b in zip((0,) + ns, ns)]
    d, total = len(ns), None
    for order in itertools.permutations(range(d)):
        def path(*t, order=order):
            x, c = [None] * d, 1.0
            for i, s in zip(order, t):
                c = c * s
                x[i] = c
            return tuple(x)

        def density(*t, path=path):
            out = 1.0
            for x, m in zip(path(*t), sizes):
                out = out * m * x ** (m - 1)
            for i, s in enumerate(t):
                out = out * s ** (d - 1 - i)
            return out

        part = Measure.density(density, support=((0, 1),) * d, path=path)
        total = part if total is None else total + part
    F = FormEvaluation(total, _gradient, core="Lipschitz cylinder functions", quadrature=16)

    def f(n):
        def g(*x):
            out = x[0]
            for t in x[1:ns.index(n) + 1]:
                out = np.maximum(out, t)
            return 1 - out
        return g

    return F, f


def test_maximum_of_uniforms_far_pairs_against_consecutive_ones():
    # ‖1 − M_N‖² = 2/((N + 1)(N + 2)), ℰ = ½, ℰ[M_N − M_L] = 1 − N/L: ½ for every dyadic pair
    F, f = _maximum_of_uniforms((2, 4, 8))
    W = F.along(f, ns=(2, 4, 8))
    for n, I, E in zip(W.ns, W.norms, W.energies):
        assert I.value ** 2 == pytest.approx(2 / ((n + 1) * (n + 2)), rel=1e-12)
        assert E.value == pytest.approx(0.5, rel=1e-12)
    for (n, m), E in zip(W.pairs, W.difference_energies):
        assert E.value == pytest.approx(1 - n / m, rel=1e-12)
    G, g = _maximum_of_uniforms((7, 8, 9))
    V = G.along(g, ns=(7, 8, 9), pairs="all")                  # consecutive: 1/(N + 1), small although no far pair is
    assert V.pairs == ((7, 8), (7, 9), (8, 9))
    assert [e.value for e in V.difference_energies] == pytest.approx([1 / 8, 2 / 9, 1 / 9], rel=1e-12)
    with pytest.raises(ec.InputError, match="far"):
        G.along(g, ns=(7, 8, 9))


# --- a sticky end ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("eta, energies", [(1.0, (385 / 1458, 18241 / 71874, 1077505 / 4293378)),
                                           (0.0, (41 / 2916, 545 / 143748, 8321 / 8586756))])
def test_atom_at_the_end_of_a_half_line(eta, energies):
    # ½e^{−x}dx + ½δ₀, Γ[u] = u′² for x > 0 and η u′(0)² at 0, uₙ = x e^{−nx}
    P = Measure.atoms([0.0], [0.5]) + Measure.density(lambda x: ec.exp(-x), support=(0, 50), weight=0.5,
                                                      breaks=[0, 0.05, 0.2, 0.6, 2, 6, 16, 50])
    F = FormEvaluation(P, lambda u, v, x: np.where(x > 0, 1.0, eta) * u.grad(x) * v.grad(x), core="C¹, bounded",
                       quadrature=24)
    W = F.along(lambda n: (lambda x: x * ec.exp(-n * x)), ns=(4, 16, 64))
    assert [e.value for e in W.energies] == pytest.approx(energies, rel=1e-12)
    assert [i.value ** 2 for i in W.norms] == pytest.approx([1 / 729, 1 / 35937, 1 / 2146689], rel=1e-12)
    assert [e.value for e in W.difference_energies] == pytest.approx(
        [0.0098072261137670956, 0.014145108678730733, 0.0027573630219594293], rel=1e-10)
    assert W.windows[0][0] == 4 and W.windows[-1][0] == 16
    assert W.windows[0][2] == max(e.value for e in W.difference_energies)


# --- the objects ---------------------------------------------------------------------------------------------------------------
def test_rule_too_coarse_is_said():
    F = FormEvaluation(Measure.density(_one, support=(0, 1)), lambda u, v, x: u.grad(x) * v.grad(x), core="C¹",
                       quadrature=8)
    E = F.energy(lambda x: ec.sin(300 * x))
    assert E.status == "not established" and E.message


def test_energy_is_bilinear_and_matches_a_structure():
    S = st.jacobi(2, 3)                                        # ℰ[I] = ab/(2s(s + 1)), s = a + b: 1/10
    F = FormEvaluation(Measure.law(S), lambda u, v, x: x * (1 - x) * u.grad(x) * v.grad(x), core="C¹", quadrature=32)
    assert F.energy(lambda x: x).value == pytest.approx(0.1, rel=1e-13)
    f, g = (lambda x: x * x), (lambda x: ec.exp(x))
    assert F.energy(f, g).value == pytest.approx(S.energy(f, g).value, rel=1e-12)
    assert F.energy(f, g).value == pytest.approx(F.energy(g, f).value, rel=1e-15)


def test_functions_written_for_numbers():
    F = FormEvaluation(Measure.density(_one, support=(0, 1), breaks=[0, 0.5, 1]),
                       lambda u, v, x: u.grad(x) * v.grad(x), core="Lipschitz", quadrature=8)
    assert F.energy(lambda x: x if x < 0.5 else 1 - x).value == pytest.approx(0.5, rel=1e-14)
    assert F.norm(lambda x: 2.0).value == pytest.approx(2.0, rel=1e-14)
    assert F.energy(lambda x: 2.0).value == 0.0


def test_table_has_no_verdict():
    W = _iii26().along(lambda n: (lambda x: x * ec.exp(-n * x)), ns=(1, 4, 16, 64))
    t = W.table()
    for word in ("closable", "Cauchy sequence", "proved"):
        assert word not in t
    assert "finitely many values" in t and "III.26" in t and "core" in t
    assert not any("closable" in n for n in st.__all__)
    assert pickle.loads(pickle.dumps(W)) == W


@pytest.mark.parametrize("call", [
    lambda: Measure.atoms([0.0, 1.0], [0.5]), lambda: Measure.atoms([0.0], [-1.0]),
    lambda: Measure.density(_one, support=(0, INF)), lambda: Measure.density(_one, support=(0, 1), breaks=[0.2, 1.0]),
    lambda: Measure.law("normal"), lambda: Measure.atoms([0.0], [1.0]) + Measure.atoms([(0.0, 1.0)], [1.0]),
    lambda: FormEvaluation(Measure.atoms([0.0], [0.5]), _gradient, core="C¹", quadrature=4),
    lambda: FormEvaluation(Measure.atoms([0.0], [1.0]), _gradient, core="", quadrature=4),
    lambda: FormEvaluation(Measure.atoms([0.0], [1.0]), _gradient, core="C¹", quadrature=1),
    lambda: FormEvaluation(Measure.atoms([0.0], [1.0]), 3, core="C¹", quadrature=4),
    lambda: _iii26().along(lambda n: (lambda x: x), ns=(4, 1)),
    lambda: _iii26().along(lambda n: 1.0, ns=(1, 4)),
    lambda: _iii26().along(lambda n: (lambda x: x), ns=(1, 4), pairs="near")])
def test_refusals(call):
    with pytest.raises((ec.InputError, st.StructureError)):
        call()
