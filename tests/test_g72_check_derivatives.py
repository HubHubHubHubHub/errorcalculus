"""G72: check_derivatives compares supplied derivatives with differences of the function, with three verdicts; correct
derivatives are never called incompatible on the cases of this file, wrong ones are found when the error is seen."""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec

N = 6
_rng = np.random.default_rng(72)
_A = _rng.normal(size=(N, N))
Q = _A @ _A.T / N
W = _rng.normal(size=N)

# name -> (f, gradient, Hessian) of an array of N numbers
CASES = {
    "exp": (lambda x: np.exp(W @ x / 5), lambda x: np.exp(W @ x / 5) * W / 5,
            lambda x: np.exp(W @ x / 5) * np.outer(W, W) / 25),
    "quadratic": (lambda x: x @ Q @ x / 2, lambda x: Q @ x, lambda x: Q),
    "offset": (lambda x: 1e3 + np.cos(W @ x), lambda x: -np.sin(W @ x) * W, lambda x: -np.cos(W @ x) * np.outer(W, W)),
    "log": (lambda x: np.log1p(x ** 2).sum(), lambda x: 2 * x / (1 + x ** 2),
            lambda x: np.diag((2 - 2 * x ** 2) / (1 + x ** 2) ** 2)),
    "oscillating": (lambda x: np.sin(50 * W @ x), lambda x: 50 * W * np.cos(50 * W @ x),
                    lambda x: -2500 * np.outer(W, W) * np.sin(50 * W @ x)),
}


def silent(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


def quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.SuppliedDerivativeWarning)
        return call()


# --- correct derivatives ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("noise", [0.0, 1e-12, 1e-8, 1e-5])
def test_correct_derivatives_are_never_incompatible(name, noise):
    f, g, h = CASES[name]
    rng = np.random.default_rng(1)
    noisy = (lambda x: f(x) * (1 + noise * rng.uniform(-1, 1))) if noise else f
    seen = []
    for t in range(40):
        x = rng.normal(size=N)
        for hess, converged in ((h, False), (h, True), (None, True)):
            r = silent(lambda: ec.check_derivatives(noisy, g, hess, at=x, array_input=True, seed=t, converged=converged))
            assert r.verdict in ("agreement", "undetermined"), (name, noise, t, str(r))
            seen.append(r.verdict)
    if noise == 1e-5:                                            # the second differences cannot decide: it is said
        assert seen.count("undetermined") >= 0.6 * len(seen)
    if noise <= 1e-12 and name in ("exp", "quadratic", "log"):
        assert seen.count("agreement") >= 0.9 * len(seen)


@pytest.mark.parametrize("d", [1e-9, 1e-6, 1e-4])
def test_a_structure_finer_than_the_step_is_undetermined(d):
    """The differences cannot see a slope of width d far below the step: no accusation; a scale resolves it."""
    for f, g, h in ((lambda x: math.tanh(x / d), lambda x: [(1 - math.tanh(x / d) ** 2) / d],
                     lambda x: [[-2 * math.tanh(x / d) * (1 - math.tanh(x / d) ** 2) / d ** 2]]),
                    (lambda x: math.exp(-(x / d) ** 2), lambda x: [-2 * x / d ** 2 * math.exp(-(x / d) ** 2)],
                     lambda x: [[(4 * x * x / d ** 4 - 2 / d ** 2) * math.exp(-(x / d) ** 2)]])):
        r = silent(lambda: ec.check_derivatives(f, g, h, at=[0.5 * d], scale=1.0))
        assert r.verdict == "undetermined" and r.notes
        assert silent(lambda: ec.check_derivatives(f, g, h, at=[0.5 * d])).verdict == "agreement"      # scale: |x|


@pytest.mark.parametrize("slope", [-1.0, 0.3, 1.0])
def test_a_corner_is_undetermined(slope):
    r = silent(lambda: ec.check_derivatives(abs, lambda x: [slope], at=[0.0], order=1))
    assert r.verdict == "undetermined" and any("corner" in s for s in r.notes)
    # a jump of the second derivative: x + x|x| has the one-sided second derivatives 2 and -2 at 0
    r = silent(lambda: ec.check_derivatives(lambda x: x + x * abs(x), lambda x: [1 + 2 * abs(x)], lambda x: [[2 * slope]],
                                            at=[0.0]))
    assert (r.first_order, r.second_order) == ("agreement", "undetermined")


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("step", [1e-2, 3e-3, 1e-3, 3e-4])
def test_an_interpolated_table_is_not_accused(step, converged):
    """A linear interpolation has the slope of its segment and a zero second derivative, whatever the curve tabulated."""
    grid = np.arange(0, 4 + step / 2, step)
    y = np.exp(-grid) * np.sin(3 * grid) + grid
    slope = lambda x: [float((y[int(x / step) + 1] - y[int(x / step)]) / step)]                            # noqa: E731
    for t, x in enumerate(np.random.default_rng(3).uniform(0.5, 3.5, 30)):
        r = silent(lambda: ec.check_derivatives(lambda u: float(np.interp(u, grid, y)), slope, lambda u: [[0.0]], at=[x],
                                                seed=t, converged=converged))
        assert r.verdict != "incompatible", (x, str(r))
    for i in np.linspace(0.13, 0.87, 30) * len(grid):            # at the nodes of the table, a corner
        x = float(grid[int(i)])
        r = silent(lambda: ec.check_derivatives(lambda u: float(np.interp(u, grid, y)), slope, lambda u: [[0.0]], at=[x],
                                                converged=converged))
        assert r.verdict != "incompatible", (x, str(r))


ROUNDED = {"%.2g": lambda v: float("%.2g" % v), "%.3g": lambda v: float("%.3g" % v), "%.2f": lambda v: float("%.2f" % v),
           "%.6g": lambda v: float("%.6g" % v), "%.3f": lambda v: float("%.3f" % v), "%.6e": lambda v: float("%.6e" % v),
           "float32": lambda v: float(np.float32(v)), "%.10e": lambda v: float("%.10e" % v)}


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("rounded", ROUNDED)
def test_rounded_values_are_not_accused(rounded, converged):
    """A function whose values are read from a text file, or computed in single precision."""
    for a, b in ((300.0, 0.01), (1000.0, 0.003), (101325.0, 1.0), (1.0, 1.0), (1.0, 0.05), (0.01, 0.01)):
        f = lambda x: ROUNDED[rounded](a + b * (x + 0.1 * x * x))                                          # noqa: E731
        for x in np.random.default_rng(4).uniform(0.2, 2, 12):
            r = silent(lambda: ec.check_derivatives(f, lambda x: [b * (1 + 0.2 * x)], lambda x: [[0.2 * b]], at=[x],
                                                    converged=converged))
            assert r.verdict != "incompatible", (a, x, str(r))
    r = quiet(lambda: ec.check_derivatives(lambda x: ROUNDED["%.10e"](math.exp(x)), lambda x: [-math.exp(x)], at=[1.0], order=1,
                                           converged=True))
    assert r.verdict == "incompatible"                           # rounded far below the differences: still judged


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("d", [1e-3, 1e-5, 1e-7, 1e-9])
def test_arguments_in_small_units(d, converged):
    """Lengths of 1e-7 m, times of 1e-9 s: the default scale is the size of the argument."""
    cases = ((lambda x: x * x / (x + d), lambda x: [(x * x + 2 * x * d) / (x + d) ** 2], lambda x: [[2 * d * d / (x + d) ** 3]]),
             (lambda x: x / d + math.exp(-(x / d) ** 2), lambda x: [1 / d - 2 * x / d ** 2 * math.exp(-(x / d) ** 2)],
              lambda x: [[(4 * x * x / d ** 4 - 2 / d ** 2) * math.exp(-(x / d) ** 2)]]))
    for f, g, h in cases:
        for t in np.random.default_rng(8).uniform(0.2, 2, 30):
            kw = dict(at=[t * d], converged=converged)
            assert silent(lambda: ec.check_derivatives(f, g, h, **kw)).verdict == "agreement"
            assert quiet(lambda: ec.check_derivatives(f, lambda x: [2 * g(x)[0]], h, order=1, **kw)
                         ).verdict == ("incompatible" if converged else "undetermined")


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("step", [0.25, 0.03, 0.01, 0.003])
def test_the_nodes_of_a_piecewise_cubic(step, converged):
    """A cubic Hermite interpolation: its second derivative jumps at the nodes; the one of the right segment is given."""
    grid = np.arange(0, 4 + step / 2, step)
    curves = (lambda t: 300 + 20 * np.tanh(2 * (t - 2)), lambda t: np.exp(-t) * np.sin(3 * t) + t, lambda t: 1 / (1 + t * t))
    for curve in curves:
        y, s = curve(grid), np.gradient(curve(grid), step) * 0.98

        def value(x, k):
            i = min(int(x / step + 1e-9), len(grid) - 2)
            u, a, b, c, d = x - grid[i], y[i], s[i], y[i + 1], s[i + 1]
            m = (c - a) / step
            p, q = (3 * m - 2 * b - d) / step, (b + d - 2 * m) / step ** 2
            return float((a + b * u + p * u * u + q * u ** 3, b + 2 * p * u + 3 * q * u * u, 2 * p + 6 * q * u)[k])

        for i in np.unique(np.linspace(0.13, 0.87, 30) * len(grid)).astype(int):
            r = silent(lambda: ec.check_derivatives(lambda x: value(x, 0), lambda x: [value(x, 1)], lambda x: [[value(x, 2)]],
                                                    at=[float(grid[i])], converged=converged))
            assert r.verdict != "incompatible", (grid[i], str(r))


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("step", [1e-3, 3e-4])
def test_next_to_a_node_of_a_table(step, converged):
    grid = np.arange(0, 4 + step / 2, step)
    y = np.exp(-grid) * np.sin(3 * grid) + grid
    rng = np.random.default_rng(9)
    for i in rng.integers(len(grid) // 8, 7 * len(grid) // 8, 20):
        for side in (0.01, 0.003, 0.001, 0.0002, 0.99, 0.997, 0.999):
            x, m = float(grid[i] + side * step), float((y[i + 1] - y[i]) / step)
            r = silent(lambda: ec.check_derivatives(lambda u: float(np.interp(u, grid, y)), lambda u: [m], lambda u: [[0.0]],
                                                    at=[x], converged=converged))
            assert r.verdict != "incompatible", (x, side, str(r))


@pytest.mark.parametrize("converged", [False, True])
def test_a_corner_at_the_distance_of_the_step_without_a_hessian(converged):
    """The differences of the gradient jump over the corner."""
    f = lambda x: 5 * min(max(x, 249.0), 250.0) + 1                                                        # noqa: E731
    for x in 250 * (1 + np.linspace(0.002, 0.05, 97)):
        r = silent(lambda: ec.check_derivatives(f, lambda u: [5.0 * (249 < u < 250)], at=[x], converged=converged))
        assert r.verdict != "incompatible", (x, str(r))


def test_the_axes_do_not_read_the_cross_terms():
    kw = dict(at=[1.0, 2.0], directions=np.eye(2))
    r = ec.check_derivatives(lambda x, y: x * y, lambda x, y: [y, x], lambda x, y: np.zeros((2, 2)), **kw)
    assert r.verdict == "agreement" and "diagonal" in r.notes[0]
    assert not ec.check_derivatives(lambda x, y: x * y, lambda x, y: [y, x], order=1, **kw).notes


@pytest.mark.parametrize("converged", [False, True])
@pytest.mark.parametrize("k", [300, 2000, 5000, 3e4, 1e5])
def test_a_fine_ripple_is_not_accused(k, converged):
    for f, g, h in ((lambda x: x + math.sin(k * x) / k, lambda x: [1 + math.cos(k * x)], lambda x: [[-k * math.sin(k * x)]]),
                    (lambda x: math.sin(k * x) + 0.3 * k * x, lambda x: [k * (math.cos(k * x) + 0.3)],
                     lambda x: [[-k * k * math.sin(k * x)]])):
        for x in np.random.default_rng(6).uniform(0.5, 1.5, 30):
            r = silent(lambda: ec.check_derivatives(f, g, h, at=[x], converged=converged))
            assert r.verdict != "incompatible", (x, str(r))


@pytest.mark.parametrize("factor", [0.0, 2.0])
def test_a_wrong_hessian_next_to_an_offset_is_found(factor):
    f = lambda x, y: 1e6 + math.sin(0.3 * x - 0.2 * y)                                                     # noqa: E731
    g = lambda x, y: math.cos(0.3 * x - 0.2 * y) * np.array([0.3, -0.2])                                   # noqa: E731
    h = lambda x, y: -math.sin(0.3 * x - 0.2 * y) * np.outer([0.3, -0.2], [0.3, -0.2])                     # noqa: E731
    kw = dict(at=[2.0, -1.0], converged=True)
    assert silent(lambda: ec.check_derivatives(f, g, h, **kw)).verdict == "agreement"
    assert quiet(lambda: ec.check_derivatives(f, g, lambda x, y: factor * h(x, y), **kw)).second_order == "incompatible"


def test_stationary_and_constant_functions():
    assert silent(lambda: ec.check_derivatives(math.cos, lambda x: [-math.sin(x)], lambda x: [[-math.cos(x)]],
                                               at=[0.0])).verdict == "agreement"
    assert silent(lambda: ec.check_derivatives(lambda x, y: 5.0, lambda x, y: [0.0, 0.0], lambda x, y: np.zeros((2, 2)),
                                               at=[1.0, 2.0])).verdict == "agreement"
    for f, g, h in ((lambda x: x * x * (1 + x), lambda x: [2 * x + 3 * x * x], lambda x: [[2 + 6 * x]]),
                    (lambda x: math.cosh(x) + x ** 3, lambda x: [math.sinh(x) + 3 * x * x],
                     lambda x: [[math.cosh(x) + 6 * x]])):       # a minimum that is not symmetric
        assert silent(lambda: ec.check_derivatives(f, g, h, at=[0.0])).verdict == "agreement"
    assert silent(lambda: ec.check_derivatives(lambda x: 0.0, lambda x: [0.0], at=[0.0])).verdict == "agreement"


def test_the_rounding_of_a_constant_function():
    """(1 + a x) − a x is 1 up to its rounding: a zero gradient agrees, another one does not."""
    for a in (0.5, 1.0):
        f = lambda x: (1 + a * x) - a * x                                                                  # noqa: E731
        for x in np.linspace(0.3, 0.9, 20):
            kw = dict(at=[x], order=1, converged=True)
            assert silent(lambda: ec.check_derivatives(f, lambda x: [0.0], **kw)).verdict == "agreement"
            assert quiet(lambda: ec.check_derivatives(f, lambda x: [1.0], **kw)).verdict == "incompatible"


def test_the_default_scale_follows_large_values():
    r = silent(lambda: ec.check_derivatives(lambda x: (x / 1e12) ** 2, lambda x: [2 * x / 1e24], lambda x: [[2 / 1e24]],
                                            at=[1e12]))
    assert r.verdict == "agreement"
    assert quiet(lambda: ec.check_derivatives(lambda x: (x / 1e12) ** 2, lambda x: [5 * x / 1e24], at=[1e12],
                                              order=1, converged=True)).verdict == "incompatible"


def test_a_function_that_becomes_complex():
    """√ of a negative number by numpy.emath: outside the domain of the real function, not another value."""
    r = silent(lambda: ec.check_derivatives(np.emath.sqrt, lambda x: [0.5 / math.sqrt(x)], at=[1e-4], order=1, scale=1))
    assert r.verdict == "undetermined" and "not defined" in r.notes[0]


def test_a_noisy_function_of_one_variable():
    """One variable: the three displacements differ, so that the noise is sampled more than once."""
    rng = np.random.default_rng(5)
    assert ec.check_derivatives(math.exp, lambda u: [math.exp(u)], at=[1.0]).directions.tolist() == [[1.0], [0.75], [0.5]]
    for t in range(400):
        x = float(rng.uniform(0.5, 2))
        r = silent(lambda: ec.check_derivatives(lambda u: math.exp(u) * (1 + 1e-5 * rng.uniform(-1, 1)),
                                                lambda u: [math.exp(u)], lambda u: [[math.exp(u)]], at=[x], seed=t,
                                                converged=True))
        assert r.verdict != "incompatible"


# --- strict=True without converged=True -------------------------------------------------------------------------------
def test_strict_alone_is_refused():
    """It could raise nothing, whatever the derivatives: refused before any call, with the two ways out."""
    calls = []
    f, g = (lambda x: calls.append(x) or x * x), (lambda x: [-2 * x])
    for flag in (True, np.True_):
        with pytest.raises(ec.InputError, match=r'strict=True.*converged=True.*verdict == "agreement"'):
            ec.check_derivatives(f, g, at=[0.3], strict=flag)
    assert calls == []
    # the two ways out see the wrong sign, and nothing else changes
    with pytest.raises(ec.SuppliedDerivativeError):
        ec.check_derivatives(f, g, at=[0.3], converged=True, strict=True)
    assert silent(lambda: ec.check_derivatives(f, g, at=[0.3])).verdict != "agreement"
    assert silent(lambda: ec.check_derivatives(f, g, at=[0.3], strict=False)).verdict == "undetermined"
    right = lambda x: [2 * x]  # noqa: E731
    assert silent(lambda: ec.check_derivatives(f, right, at=[0.3], converged=True, strict=True)).verdict == "agreement"


# --- wrong derivatives --------------------------------------------------------------------------------------------------
def test_the_silent_error_of_wrap_is_found():
    """Σx² with the gradient 5x: wrap gives a standard deviation 2.5 times too large without a word."""
    f, g = (lambda *x: sum(t * t for t in x)), (lambda *x: [5 * t for t in x])
    with pytest.warns(ec.SuppliedDerivativeWarning, match="incompatible"):
        r = ec.check_derivatives(f, g, at=[0.1, 0.2, 0.3], converged=True)
    assert r.verdict == r.first_order == r.second_order == "incompatible"
    with pytest.raises(ec.SuppliedDerivativeError, match="incompatible"):
        ec.check_derivatives(f, g, at=[0.1, 0.2, 0.3], converged=True, strict=True)
    # without converged=True: the gap is given in a note, and nothing is declared
    r = silent(lambda: ec.check_derivatives(f, lambda *x: [-2 * t for t in x], at=[0.1, 0.2, 0.3]))
    assert r.verdict == "undetermined" and "a gap of 2" in r.notes[0]                                      # a wrong sign
    r = silent(lambda: ec.check_derivatives(f, g, at=[0.1, 0.2, 0.3]))
    assert r.verdict == r.first_order == r.second_order == "undetermined"
    assert "a gap of 0.6" in r.notes[0] and "converged=True" in r.notes[0]
    # at the origin the gradient 5x is right: only the second order shows the error
    assert silent(lambda: ec.check_derivatives(f, g, at=[0.0, 0.0, 0.0])).second_order == "undetermined"
    r = quiet(lambda: ec.check_derivatives(f, g, at=[0.0, 0.0, 0.0], converged=True))
    assert (r.first_order, r.second_order) == ("agreement", "incompatible")
    r = silent(lambda: ec.check_derivatives(f, g, at=[0.0, 0.0, 0.0], order=1))
    assert r.verdict == "agreement" and r.second_order is None
    # an incompatible order comes before an undetermined one
    r = quiet(lambda: ec.check_derivatives(lambda x: x + x * abs(x), lambda x: [-1 - 2 * abs(x)], lambda x: [[2.0]], at=[0.0],
                                           converged=True))
    assert (r.verdict, r.first_order, r.second_order) == ("incompatible", "incompatible", "undetermined")


@pytest.mark.parametrize("name", ["exp", "quadratic", "log", "offset"])
def test_wrong_derivatives_are_found(name):
    f, g, h = CASES[name]
    rng = np.random.default_rng(2)
    count = dict.fromkeys(("gradient", "sign", "hessian", "axes"), 0)
    for t in range(40):
        x = rng.normal(size=N)
        i = int(np.argmax(np.abs(g(x))))
        flip = np.where(np.arange(N) == i, -1.0, 1.0)
        ten = np.where(np.arange(N) == i, 1.1, 1.0)
        kw = dict(at=x, array_input=True, seed=t, converged=True)
        count["gradient"] += quiet(lambda: ec.check_derivatives(f, lambda y: 2.5 * g(y), h, **kw)).first_order == "incompatible"
        count["sign"] += quiet(lambda: ec.check_derivatives(f, lambda y: flip * g(y), h, directions=np.eye(N),
                                                            **kw)).first_order == "incompatible"
        count["hessian"] += quiet(lambda: ec.check_derivatives(f, g, lambda y: 2 * h(y), **kw)
                                  ).second_order == "incompatible"
        count["axes"] += quiet(lambda: ec.check_derivatives(f, lambda y: ten * g(y), order=1, directions=np.eye(N),
                                                            **kw)).verdict == "incompatible"
    assert min(count.values()) >= 36, count


def test_a_small_gap_needs_a_converged_function():
    """A gap of 10 %: undetermined, with its size, unless the function is declared converged."""
    f, g, h = CASES["exp"]
    kw = dict(at=np.linspace(-1, 1, N), array_input=True)
    r = silent(lambda: ec.check_derivatives(f, lambda x: 1.1 * g(x), h, **kw))
    assert (r.first_order, r.second_order) == ("undetermined", "agreement") and "converged=True" in r.notes[0]
    assert r.gradient_gap == pytest.approx(1 / 11, rel=1e-3) and "0.091" in r.notes[0]
    assert quiet(lambda: ec.check_derivatives(f, lambda x: 1.1 * g(x), h, converged=True, **kw)).verdict == "incompatible"
    r = silent(lambda: ec.check_derivatives(f, g, lambda x: 1.2 * h(x), **kw))
    assert (r.first_order, r.second_order) == ("agreement", "undetermined") and "second derivatives" in r.notes[0]
    assert quiet(lambda: ec.check_derivatives(f, g, lambda x: 1.2 * h(x), converged=True, **kw)).second_order == "incompatible"


def test_the_second_order_needs_a_converged_function():
    """A doubled Hessian: undetermined, with its gap, unless the function is declared converged."""
    f, g, h = CASES["exp"]
    kw = dict(at=np.linspace(-1, 1, N), array_input=True)
    r = silent(lambda: ec.check_derivatives(f, g, lambda x: -h(x), **kw))
    assert (r.first_order, r.second_order) == ("agreement", "undetermined") and "converged=True" in r.notes[0]
    assert quiet(lambda: ec.check_derivatives(f, g, lambda x: -h(x), converged=True, **kw)).second_order == "incompatible"


@pytest.mark.parametrize("rtol", [1e-2, 1e-3, 1e-6])
def test_an_ode_solver_at_its_default_tolerance_is_not_accused(rtol):
    """The logistic equation by solve_ivp (rtol = 1e-3 by default), against the derivatives of its exact solution."""
    integrate = pytest.importorskip("scipy.integrate")

    def exact(r, K, y):
        e = math.exp(-2 * r)
        return K * y / (y + (K - y) * e)

    def solver(r, K, y):
        return integrate.solve_ivp(lambda t, u: r * u * (1 - u / K), (0, 2), [y], rtol=rtol).y[0, -1]

    def slopes(r, K, y):
        e, s = math.exp(-2 * r), y + (K - y) * math.exp(-2 * r)
        return [2 * K * y * (K - y) * e / s ** 2, y * y * (1 - e) / s ** 2, K * K * e / s ** 2]

    rng = np.random.default_rng(12)
    for t in range(25):
        x = rng.uniform([0.5, 2, 0.3], [2, 6, 1.5])
        assert silent(lambda: ec.check_derivatives(exact, slopes, at=x, converged=True)).verdict == "agreement"
        r = silent(lambda: ec.check_derivatives(solver, slopes, at=x, seed=t))
        assert r.verdict != "incompatible", str(r)
        assert rtol > 1e-6 or r.verdict == "agreement"


def test_a_note_says_that_a_small_derivative_is_hardly_judged():
    """Near a minimum, an error of sign in the gradient is not seen: the note says so."""
    f, g = (lambda x: (x - 1) ** 2), (lambda x: [-2 * (x - 1)])
    r = silent(lambda: ec.check_derivatives(f, g, at=[1 + 1e-5], order=1, converged=True))
    assert r.verdict == "agreement" and "not seen" in r.notes[0]
    assert quiet(lambda: ec.check_derivatives(f, g, at=[1.1], order=1, converged=True)).verdict == "incompatible"
    assert not ec.check_derivatives(math.exp, lambda x: [math.exp(x)], at=[1.0]).notes


def _euler(q, tol):
    """y' = q y (1 - y), y(0) = 0.1, at t = 4, by an explicit scheme whose steps adapt to tol: smooth but inexact."""
    y, t = 0.1, 0.0
    while t < 4:
        s = q * y * (1 - y)
        dt = min(math.sqrt(2 * tol / (abs(q * (1 - 2 * y) * s) + 1e-3)), 4 - t)
        y, t = y + dt * s, t + dt
    return y


def test_a_solver_of_loose_tolerance_is_not_accused():
    """The derivatives of the exact solution, against a solver at two tolerances."""
    exact = lambda q: 1 / (1 + 9 * math.exp(-4 * q))                                                       # noqa: E731
    slope = lambda q: [36 * math.exp(-4 * q) * exact(q) ** 2]                                              # noqa: E731
    gaps = []
    for q in np.linspace(0.3, 2.0, 25):
        r = silent(lambda: ec.check_derivatives(lambda p: _euler(p, 1e-3), slope, at=[q], order=1))
        assert r.verdict in ("agreement", "undetermined")
        gaps.append(r.gradient_gap)
        assert silent(lambda: ec.check_derivatives(exact, slope, at=[q], converged=True)).verdict == "agreement"
        assert quiet(lambda: ec.check_derivatives(lambda p: _euler(p, 1e-3), lambda p: [-slope(p)[0]], at=[q],
                                                  order=1)).verdict != "agreement"
    assert max(gaps) > 0.03                                      # the slopes of the computed solution do differ


@pytest.mark.parametrize("noise", [1e-14, 1e-12, 1e-10])
def test_a_wrong_hessian_of_a_slightly_noisy_function_is_found(noise):
    """The noise of a direct or of a tightly converged iterative solver."""
    rng = np.random.default_rng(10)
    f = lambda x: CASES["exp"][0](x) * (1 + noise * rng.uniform(-1, 1))                                    # noqa: E731
    found = [quiet(lambda: ec.check_derivatives(f, CASES["exp"][1], lambda y: 2 * CASES["exp"][2](y), at=rng.normal(size=N),
                                                array_input=True, seed=t, converged=True)).second_order for t in range(40)]
    assert found.count("incompatible") >= 34


def test_a_wrong_gradient_of_a_flat_function_is_found():
    # values that do not move at all may be rounded: undetermined, with a note
    r = silent(lambda: ec.check_derivatives(lambda x: 3.0, lambda x: [1.0], at=[1.0]))
    assert r.verdict == "undetermined" and "do not move" in r.notes[0]
    # x²(1 + x) at 0: the slope measured is of the order of the step squared
    assert quiet(lambda: ec.check_derivatives(lambda x: x * x * (1 + x), lambda x: [1.0], at=[0.0],
                                              order=1, converged=True)).verdict == "incompatible"


def test_a_missing_off_diagonal_term_is_found():
    r = quiet(lambda: ec.check_derivatives(lambda x, y: x * y, lambda x, y: [y, x], lambda x, y: np.zeros((2, 2)),
                                           at=[1.0, 2.0], converged=True))
    assert (r.first_order, r.second_order) == ("agreement", "incompatible")


# --- outputs, calls, result ---------------------------------------------------------------------------------------------
def test_several_outputs_and_complex_outputs():
    f = lambda x, y: (x * y, x + y * y)                                                                    # noqa: E731
    g = lambda x, y: [[y, x], [1.0, 2 * y]]                                                                # noqa: E731
    h = lambda x, y: [[[0, 1], [1, 0]], [[0, 0], [0, 2]]]                                                  # noqa: E731
    assert silent(lambda: ec.check_derivatives(f, g, h, at=[1.0, 2.0])).verdict == "agreement"
    bad = lambda x, y: [[y, x], [1.0, -2 * y]]                                                              # noqa: E731
    assert quiet(lambda: ec.check_derivatives(f, bad, h, at=[1.0, 2.0], converged=True)).first_order == "incompatible"
    F = lambda x, y: np.exp(1j * (x + 2 * y))                                                              # noqa: E731
    G = lambda x, y: np.array([1j, 2j]) * F(x, y)                                                          # noqa: E731
    H = lambda x, y: -np.array([[1, 2], [2, 4]]) * F(x, y)                                                 # noqa: E731
    for at in ([0.3, 0.4], [0.0, 0.0]):                          # at the origin Re F is stationary and Im F is not
        assert silent(lambda: ec.check_derivatives(F, G, H, at=at)).verdict == "agreement"
        assert quiet(lambda: ec.check_derivatives(F, lambda x, y: np.conj(G(x, y)), H, at=at, converged=True)
                     ).verdict == "incompatible"
        assert quiet(lambda: ec.check_derivatives(F, G, lambda x, y: np.conj(H(x, y)), at=[0.3, 0.4], converged=True)
                     ).second_order == "incompatible"
    # a small output is judged on its own scale, not on that of the largest one
    small = lambda x: (1e6 * x, 1e-6 * x * x)                                                              # noqa: E731
    r = quiet(lambda: ec.check_derivatives(small, lambda x: [[1e6], [5e-6 * x]], at=[1.0], order=1, converged=True))
    assert r.verdict == "incompatible"


def test_the_number_of_calls():
    calls = {"f": 0, "g": 0, "h": 0}

    def f(x):
        calls["f"] += 1
        assert isinstance(x, np.ndarray) and x.shape == (N,)
        return CASES["exp"][0](x)

    def g(x):
        calls["g"] += 1
        return CASES["exp"][1](x)

    def h(x):
        calls["h"] += 1
        return CASES["exp"][2](x)

    x = np.linspace(-1, 1, N)
    r = ec.check_derivatives(f, g, h, at=x, array_input=True)
    assert r.verdict == "agreement" and calls == {"f": 25, "g": 1, "h": 1} and r.evaluations == 25
    calls.update(f=0, g=0, h=0)
    ec.check_derivatives(f, g, at=x, array_input=True)
    assert calls == {"f": 25, "g": 7, "h": 0}
    calls.update(f=0, g=0, h=0)
    quiet(lambda: ec.check_derivatives(f, lambda y: -g(y), at=x, array_input=True, converged=True))
    assert 25 < calls["f"] <= 25 + 20 * 3 and calls["g"] == 13           # before an incompatibility
    calls.update(f=0, g=0, h=0)
    ec.check_derivatives(f, g, h, at=x, array_input=True, order=1, directions=2)
    assert calls == {"f": 9, "g": 1, "h": 0}


def test_the_result_and_its_text():
    f, g, h = CASES["quadratic"]
    r = ec.check_derivatives(f, g, h, at=np.ones(N), array_input=True)
    assert r.directions.shape == (3, N) and np.allclose(np.linalg.norm(r.directions, axis=1), 1)
    assert "no incompatibility seen at this point, along these directions" in str(r) and "verified" not in str(r)
    with pytest.raises(TypeError, match="verdict"):
        bool(r)
    same = ec.check_derivatives(f, g, h, at=np.ones(N), array_input=True)
    assert np.array_equal(same.directions, r.directions)
    other = ec.check_derivatives(f, g, h, at=np.ones(N), array_input=True, seed=1)
    assert not np.array_equal(other.directions, r.directions)


def test_quantities_give_their_values():
    m = ec.Model(order=2)
    x, y = m.input(1.0, std=0.1, bias=0.0), m.input(2.0, std=0.1, bias=0.0)
    assert ec.check_derivatives(lambda a, b: a * b, lambda a, b: [b, a], at=[x, y]).verdict == "agreement"
    objects = np.array([x, y], dtype=object)
    assert ec.check_derivatives(lambda a, b: a * b, lambda a, b: [b, a], at=objects).verdict == "agreement"
    v = m.input_array([1.0, 2.0], std=0.1, bias=0.0)
    assert ec.check_derivatives(lambda a: a[0] * a[1], lambda a: a[::-1], at=v, array_input=True).verdict == "agreement"


def test_a_solver_that_fails_at_a_displaced_point():
    def f(x):
        if x > 1:
            raise RuntimeError("no convergence")
        return x * x

    r = silent(lambda: ec.check_derivatives(f, lambda x: [2 * x], at=[1.0]))
    assert r.verdict == "undetermined" and "not defined" in r.notes[0]


def test_the_edge_of_the_domain_at_a_distance_of_the_coarse_steps():
    """The steps that confirm an incompatibility leave the domain: they decide nothing, for the other order either."""
    f = lambda x, y: y * math.log(1.05 - x)                                                                # noqa: E731
    g = lambda x, y: np.array([-y / (1.05 - x), math.log(1.05 - x)])                                       # noqa: E731
    absurd = lambda x, y: np.array([[1e5, 0.0], [0.0, 1e5]])                                               # noqa: E731
    r = quiet(lambda: ec.check_derivatives(f, lambda x, y: -g(x, y), absurd, at=[1.0, 2.0], converged=True))
    assert r.first_order == "incompatible" and r.second_order != "agreement" and math.isfinite(r.hessian_gap)
    r = silent(lambda: ec.check_derivatives(lambda x: 1 / (x - 1.0015), lambda x: [-1 / (x - 1.0015) ** 2],
                                            lambda x: [[2 / (x - 1.0015) ** 3]], at=[1.0]))
    assert (r.first_order, r.second_order) == ("undetermined", "undetermined")


@pytest.mark.parametrize("edge", [0.003, 0.01, 0.02, 0.05, 0.075, 0.1, 0.1 + 1e-7])
@pytest.mark.parametrize("name", ["inf", "log", "pole", "raise"])
def test_the_two_orders_are_independent(name, edge):
    """The second order is judged on its own points: the same verdict, gap and notes whatever the gradient."""
    c = 1 + edge

    def refuse(x):
        if x >= c:
            raise RuntimeError("no convergence")
        return x ** 3

    f, g, h = {"inf": (lambda x: x ** 3 if x < c else math.inf, lambda x: 3 * x * x, lambda x: 6 * x),
               "raise": (refuse, lambda x: 3 * x * x, lambda x: 6 * x),
               "log": (lambda x: math.log(c - x) if x < c else -math.inf, lambda x: -1 / (c - x), lambda x: -1 / (c - x) ** 2),
               "pole": (lambda x: 1 / (c - x) ** 3, lambda x: 3 / (c - x) ** 4, lambda x: 12 / (c - x) ** 5)}[name]
    for factor in (1.0, 1.5, -1.0):
        seen = []
        for wrong in (1.0, 1.3, -1.0):
            r = quiet(lambda: ec.check_derivatives(f, lambda x: [wrong * g(x)], lambda x: [[factor * h(x)]], at=[1.0],
                                                   converged=True))
            seen.append((r.second_order, repr(r.hessian_gap), [n for n in r.notes if n.startswith("second")]))
            assert wrong != 1 or r.first_order != "incompatible"
        assert seen[0] == seen[1] == seen[2]
        assert seen[0][0] != ("incompatible" if factor == 1 else "agreement")


def test_displaced_points_outside_the_domain():
    r = silent(lambda: ec.check_derivatives(math.log, lambda x: [1 / x], at=[1e-4], scale=1.0))
    assert r.verdict == "undetermined" and any("scale" in s for s in r.notes)
    assert ec.check_derivatives(math.log, lambda x: [1 / x], at=[1e-4]).verdict == "agreement"


def test_refusals():
    f, g = (lambda x: x * x), (lambda x: [2 * x])
    ok = dict(at=[1.0])
    for call in (lambda: ec.check_derivatives(1.0, g, **ok), lambda: ec.check_derivatives(f, [2.0], **ok),
                 lambda: ec.check_derivatives(f, g, 2.0, **ok), lambda: ec.check_derivatives(f, g, at=[]),
                 lambda: ec.check_derivatives(f, g, at=[[1.0]]), lambda: ec.check_derivatives(f, g, at=[math.nan]),
                 lambda: ec.check_derivatives(f, g, at=[1j]), lambda: ec.check_derivatives(f, g, order=3, **ok),
                 lambda: ec.check_derivatives(f, g, directions=1, **ok),
                 lambda: ec.check_derivatives(f, g, directions=[[0.0]], **ok),
                 lambda: ec.check_derivatives(f, g, directions=[[1.0, 2.0]], **ok),
                 lambda: ec.check_derivatives(f, g, scale=0.0, **ok), lambda: ec.check_derivatives(f, g, scale=[1, 2], **ok),
                 lambda: ec.check_derivatives(f, g, gradient_rtol=0.0, **ok),
                 lambda: ec.check_derivatives(f, g, converged=1e-8, **ok), lambda: ec.check_derivatives(f, g, strict=1, **ok),
                 lambda: ec.check_derivatives(f, g, array_input="no", **ok), lambda: ec.check_derivatives(f, g, seed=-1, **ok),
                 lambda: ec.check_derivatives(f, g, seed="a", **ok), lambda: ec.check_derivatives(lambda x: None, g, **ok),
                 lambda: ec.check_derivatives(lambda x: [], g, **ok),
                 lambda: ec.check_derivatives(f, g, hessian_rtol=-1.0, **ok),
                 lambda: ec.check_derivatives(f, lambda x: [1.0, 2.0], **ok),
                 lambda: ec.check_derivatives(f, g, lambda x: [2.0, 1.0], **ok),
                 lambda: ec.check_derivatives(lambda x, y: x * y, lambda x, y: [y, x], lambda x, y: [[0, 1], [0, 0]],
                                              at=[1.0, 2.0]),
                 lambda: ec.check_derivatives(lambda x: "a", g, **ok)):
        with pytest.raises(ec.InputError):
            call()
    with pytest.raises(ec.NonFiniteError):
        ec.check_derivatives(lambda x: math.nan, g, **ok)
    with pytest.raises(ec.NonFiniteError):
        ec.check_derivatives(f, lambda x: [math.inf], **ok)
    with pytest.raises(ZeroDivisionError):                       # an error at the point itself is the user's
        ec.check_derivatives(lambda x: 1 / (x - 1), g, **ok)


@pytest.mark.parametrize("name, q", [("lotka", [1.32, 0.37, 0.71, 0.38]), ("lotka", [1.12, 0.56, 0.77, 0.34]),
                                     ("lotka", [0.96, 0.42, 1.08, 0.46]), ("pol", [1.36, 0.87]), ("pol", [1.1, 1.08])])
def test_oscillating_ode_solutions_are_not_accused(name, q):
    """Lotka-Volterra and Van der Pol by solve_ivp at its default tolerance (rtol = 1e-3): the derivatives of the exact
    solution lie 50 to 150 % away from the slopes of the computed one. Without converged=True, no gap is an accusation."""
    solve_ivp = pytest.importorskip("scipy.integrate").solve_ivp
    rhs, y0, end = {"lotka": (lambda s, y, p: [p[0] * y[0] - p[1] * y[0] * y[1], -p[2] * y[1] + p[3] * y[0] * y[1]],
                              [1.5, 1.0], 5.0),
                    "pol": (lambda s, y, p: [y[1], p[0] * (1 - y[0] ** 2) * y[1] - p[1] * y[0]], [1.0, 0.5], 6.0)}[name]

    def solution(p, **tolerances):
        return solve_ivp(rhs, (0.0, end), y0, args=(p,), **tolerances).y[:, -1]

    fine, q = dict(rtol=1e-11, atol=1e-13, method="DOP853"), np.array(q)
    exact = np.array([(solution(q + h, **fine) - solution(q - h, **fine)) / (2 * h.sum()) for h in np.diag(1e-3 * q)]).T
    kw = dict(at=q, array_input=True, order=1)
    r = silent(lambda: ec.check_derivatives(solution, lambda p: exact, **kw))
    assert r.verdict == "undetermined" and r.gradient_gap > 0.1 and r.notes
    # with a tight tolerance the same derivatives agree, and a wrong one is found
    tight = lambda p: solution(p, rtol=1e-9, atol=1e-11)                                                    # noqa: E731
    assert silent(lambda: ec.check_derivatives(tight, lambda p: exact, converged=True, **kw)).verdict == "agreement"
    assert quiet(lambda: ec.check_derivatives(tight, lambda p: 1.5 * exact, converged=True, **kw)).verdict == "incompatible"


def test_rounded_complex_values_are_not_accused():
    """A complex output read from a text file: at this point the real part, 1.00003, moves by its rounding only, while the
    imaginary part moves at every step. Each part has its own rounding."""
    def transfer(R, L, C, w):
        return 1 / (1 - w ** 2 * L * C + 1j * w * R * C)

    def slopes(R, L, C, w):
        return -transfer(R, L, C, w) ** 2 * np.array([1j * w * C, -w ** 2 * C, -w ** 2 * L + 1j * w * R,
                                                      -2 * w * L * C + 1j * R * C])

    def rounded(*x):
        v = transfer(*x)
        return complex(float("%.5e" % v.real), float("%.5e" % v.imag))

    kw = dict(at=[15.105171671696413, 0.003984187862168237, 3.661689941985021e-07, 148.03799414432484], order=1,
              converged=True)
    assert silent(lambda: ec.check_derivatives(transfer, slopes, **kw)).verdict == "agreement"
    assert silent(lambda: ec.check_derivatives(rounded, slopes, **kw)).verdict == "undetermined"
    assert quiet(lambda: ec.check_derivatives(transfer, lambda *x: np.conj(slopes(*x)), **kw)).verdict == "incompatible"
    # an error in a part that never moves: that part may be rounded, and the note says so
    r = silent(lambda: ec.check_derivatives(lambda x: 3 + 1j * x, lambda x: [1 + 1j], at=[1.3], order=1, converged=True))
    assert r.verdict == "undetermined" and "one part of a complex value, do not move" in r.notes[0]
