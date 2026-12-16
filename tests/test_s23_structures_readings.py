"""Version 0.3.1, layer 3 (G58): the label of an end where ∫ dx/(p c) = ∞, and the warning of an energy by sampling
whose terms have a heavy tail at a finite end (an infinite energy). No value changes: the numbers below are those of
version 0.3.0 (statuses and the classification of the ends exactly; the estimates by sampling to 1e-12 relative, since
their last bits depend on the version of NumPy)."""

import math
import os
import sys
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import structures as st


def _silent(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()


def chord(r):
    """The length of the chord at distance r from the centre of the unit circle (Bertrand)."""
    return 2 * np.sqrt(1 - r**2)


def _bertrand(method):
    if method == 2:
        return st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x, support=(0.0, 1.0))
    return st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: x**2, support=(0.0, 1.0))


# ---------------------------------------------------------------------------------------------------------------------
# The label of regular_ends (F7)
# ---------------------------------------------------------------------------------------------------------------------
def test_end_with_alpha_one_is_labelled_not_regular_and_classed_as_in_030():
    S = _bertrand(2)
    a = S.assumptions["regular_ends"]
    assert a.status == "checked"
    assert S._regular == (True, True)                                   # unchanged: the flux condition stays imposed
    low, high = a.detail.split("; ")
    assert low.startswith("0.0: α ≈ 1, probably not regular (by the probes p·c ~ K·dist^α with α ≥ 1, so "
                          "∫ dx/(p c) = ∞ near this end), treated here as regular")
    assert "every function of the domain of the generator satisfies" in low
    assert high == "1.0: α ≈ -6.88e-08, treated as regular, p·c → 1"     # α < 1: the label of 0.3.0


@pytest.mark.parametrize("n, regular, label", [
    (1.5, (True, True), "α ≈ 0.5, treated as regular, p·c → 0"),
    (2.0, (True, True), "α ≈ 1, probably not regular (by the probes"),
    (2.25, (True, True), "α ≈ 1.25, probably not regular (by the probes"),
    (2.5, (False, False), "α ≈ 1.5, not regular, p·c → 0"),
])
def test_polar_end_labels(n, regular, label):
    S = st.ErrorStructure.from_density(lambda h: ec.exp(-2 * (1 - h) ** 2), lambda h: (h * (2 - h)) ** (n - 1),
                                       support=(0.0, 2.0))
    assert S._regular == regular
    assert S.assumptions["regular_ends"].detail.startswith("0.0: " + label)


@pytest.mark.parametrize("gamma, label", [
    (lambda x: (x + 1e-14) ** 1.25, "0.0: α ≈ 1.25, treated as regular, p·c → 3.16228e-18"),
    (lambda x: x**0.9999995, "0.0: α ≈ 1, probably not regular (by the probes"),
])
def test_ends_with_a_positive_limit_or_a_convergent_integral_are_not_said_divergent(gamma, label):
    """c = (x + 1e-14)^1.25: the probes give α ≈ 1.25, but p c has a positive limit at 0, so ∫ dx/(p c) < ∞: the label
    of 0.3.0. c = x^0.9999995: ∫ dx/(p c) = 1/(1 − α) ≈ 2·10⁶ is finite; the probes give α ≈ 1 within their tolerance,
    so the label says "probably", never a divergence as a fact. The classing is that of 0.3.0."""
    S = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, gamma, support=(0.0, 1.0))
    assert S._regular == (True, True)
    assert S.assumptions["regular_ends"].detail.split("; ")[0].startswith(label)


def test_layer3_checks_its_ties_itself_without_the_tie_warning():
    """A plateau joined in C² at x = 1: layer 3 runs the function on jets at the point of the interface and compares
    its two sides itself; the TieWarning of layer 1 (G55) is not given there."""
    def plateau(x):
        if x >= 1.0:
            return 1.0
        return 10 * x**3 - 15 * x**4 + 6 * x**5 if x > 0 else 0.0

    OU = st.ornstein_uhlenbeck()
    assert _silent(lambda: OU.gamma(plateau, at=1.0)) == 0.0
    assert _silent(lambda: OU.local_bias(plateau, at=1.0)) == 0.0
    # the same plateau as a coefficient (Γ = 1 + plateau, density 1 on ]0, 2[): its two sides agree, no warning
    S = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: 1 + plateau(x), support=(0.0, 2.0))
    assert _silent(lambda: float(S.drift(at=1.0)[0])) == 0.0


@pytest.mark.parametrize("gamma, ref", [(lambda x: max(x, 0.5), 0.5), (lambda x: max(0.5, x), 0.0)])
def test_a_coefficient_with_a_corner_at_the_point_warns_with_the_values_of_030(gamma, ref):
    """The coefficients of layer 3 (here Γ = max(x, 1/2), density 1 on ]0, 1[) are not refused at a tie, as the function
    f is: the drift a = ½ c′ reads the branch the floats select (½ or 0 depending only on how max is written). At a
    corner whose two sides differ, the TieWarning of layer 1 is given at the point read (G55); not at a node of a rule
    that falls there during the construction (the rules and searches look for corners themselves). The values are
    those of 0.3.0."""
    S = _silent(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, gamma, support=(0.0, 1.0)))
    with pytest.warns(ec.TieWarning, match="the coefficient Γ decides a branch at a tie at 0.5"):
        assert float(S.drift(at=0.5)[0]) == ref
    with pytest.warns(ec.TieWarning, match="layer 3"):
        assert S.local_bias(lambda x: x, at=0.5) == ref
    assert _silent(lambda: float(S.drift(at=0.25)[0])) == 0.0              # away from the corner: silent


def test_the_searches_of_an_integral_do_not_report_ties():
    """The search for a jump of f between the nodes of a rule halves towards the jump and evaluates f there (here at 0,
    where x > 0 decides): it reports the jump itself (the energy is refused or not established), not a tie. Values of
    0.3.0."""
    S = st.uniform(-1.0, 1.0, gamma=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.TieWarning)
        r = S.energy(lambda x: x ** 5 + (0.00016 if x > 0 else 0.0), nodes=12)
    assert r.status != "checked"


def _ties(fn):
    """(result, number of TieWarning) of fn (other warnings ignored)."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, sum(issubclass(w.category, ec.TieWarning) for w in rec)


@pytest.mark.parametrize("gamma", [lambda x: max(x, 0.5), lambda x: max(0.5, x)])
def test_readings_report_a_tie_through_products_images_operators_and_germs(gamma):
    """A corner of Γ at the point read is reported wherever the reading goes: a factor of a product, the preimage of a
    translated image, the operator of a box (its inherited coefficients, after a transport too), a germ. An integral
    run inside a reading, and the checks of bias, do not report the ties of their own nodes. Values of 0.3.0."""
    S = _silent(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, gamma, support=(0.0, 1.0)))
    P = st.product(S, st.ornstein_uhlenbeck())
    assert _ties(lambda: P.drift(at=(0.5, 0.25)))[1] > 0
    assert _ties(lambda: P.local_bias(lambda x, y: x, at=(0.5, 0.25)))[1] > 0
    assert _ties(lambda: S.germ(extend=True).perturb(0.5, 0.0, 0.1))[1] > 0
    B = st.ErrorStructure.from_density(lambda x, y: 1 + 0 * x + 0 * y,
                                       lambda x, y: [[x * (1 - x) * gamma(x), 0 * x], [0 * y, y * (1 - y)]],
                                       support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain"))
    op = B.bias_operator()
    assert _ties(lambda: op.coefficients(at=(0.5, 0.25)))[1] > 0
    moved = op.transport(lambda x, y: (x + 2, y), inverse=lambda u, v: (u - 2, v))
    assert _ties(lambda: moved.apply(lambda u, v: u, at=(2.5, 0.25)))[1] > 0
    assert _ties(lambda: B.drift(at=iter([0.5, 0.25])))[1] > 0
    U = st.uniform(-1.0, 1.0, gamma=1.0)
    h = lambda t: t ** 5 + (0.00016 if t > 0 else 0.0)                                     # noqa: E731
    assert _ties(lambda: U.gamma(lambda x: x + U.energy(h, nodes=12).value, at=0.0)) == (1.0, 0)


@pytest.mark.parametrize("phi, diffusion", [(lambda x: 2 + x + max(x, 0.0), 4.0), (lambda x: 2 + x + max(0.0, x), 1.0)])
def test_a_translated_image_reports_the_corner_of_its_map(phi, diffusion):
    image = st.ornstein_uhlenbeck().image(phi, inverse=lambda y: (y - 2) / 2 if y > 2 else y - 2)
    d, n = _ties(lambda: image.diffusion(at=2.0))
    assert n > 0 and float(np.ravel(d)[0]) == diffusion


def test_checks_searches_and_forms_do_not_report_the_ties_of_their_nodes():
    """A smooth function written with a branch (sin through wrap, compared with 0) under the checks of a box (bias at a
    regular point: the checks of the side x = 0 meet the tie), an evaluation of a form (also inside a reading), and the
    search of hamza_report: silent, the values and the counts of evaluations of 0.3.0. A reading of the operator of a
    box inside an integral still reports the corner of Γ at the point it reads."""
    sinus = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])
    box = st.ErrorStructure.from_density(
        lambda x, y: 1 + 0 * x + 0 * y, lambda x, y: [[x * (1 - x), 0 * x], [0 * y, y * (1 - y)]],
        support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain"))
    fbox = lambda x, y: max(sinus(x), 0.0) + 0 * y                                         # noqa: E731
    lb = _ties(lambda: box.local_bias(fbox, at=(0.25, 0.25)))
    assert lb[1] == 0 and _ties(lambda: box.bias(fbox, at=(0.25, 0.25), assume_in_domain=True)) == lb

    def smooth(x):
        s = sinus(x)
        return s if s >= 0 else s

    form = st.FormEvaluation(st.Measure.atoms([0.0], [1.0]), lambda u, v, x: u.grad(x) * v.grad(x),
                             core="C1 functions", quadrature=4)
    r, n = _ties(lambda: form.energy(smooth))
    assert n == 0 and (r.value, r.evaluations) == (0.5, 4)
    assert _ties(lambda: st.ornstein_uhlenbeck().gamma(lambda x: x + form.energy(smooth).value, at=0.25))[1] == 0
    assert _ties(lambda: form.along(lambda k: lambda x: smooth(x) / k, ns=(1, 2)))[1] == 0
    rep, n = _ties(lambda: st.hamza_report(lambda x: 1 + 0 * x, lambda x: 1 + max(x, -x), support=(-1, 1),
                                           grid=(-0.5, -0.25, 0.25, 0.5)))
    assert n == 0 and rep.points == ()
    B = st.ErrorStructure.from_density(lambda x, y: 1 + 0 * x + 0 * y,
                                       lambda x, y: [[x * (1 - x) * max(x, 0.5), 0 * x], [0 * y, y * (1 - y)]],
                                       support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain"))
    op = B.bias_operator()
    U = st.uniform(-1.0, 1.0, gamma=1.0)
    inner = lambda t: t + float(np.ravel(op.coefficients(at=(0.5, 0.25))[0])[0])          # noqa: E731
    assert _ties(lambda: U.energy(inner, nodes=4))[1] > 0


def test_the_package_reading_for_itself_is_not_a_reading_of_the_user():
    """The germ of a box reads its diffusion and drift through the public methods, and the law of an image reads its
    log-density: these are calls of the package itself, so inside weak_limits, emergence, check_germ and the
    construction of a law they stay quiet, like the rest of these computations; Measure.density is a construction. A
    germ used directly, and an operator read by the user's function inside an integral, still report. Outside every
    block the state is the report."""
    from errorcalculus import limits as lm
    B = st.ErrorStructure.from_density(
        lambda x, y: 1 + 0 * x + 0 * y, lambda x, y: [[x * (1 - x) * max(x, 0.5), 0 * x], [0 * y, y * (1 - y)]],
        support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain"))
    GB = B.germ(extend=True)
    scales = [0.01, 0.0025, 0.000625]
    law = lm.Law.discrete(np.array([0.5, 0.25])[:, None], weights=[1])
    assert _ties(lambda: lm.weak_limits(lambda x: x[0], lambda x: x[0], GB, law=law, nodes=4, scales=scales))[1] == 0
    assert _ties(lambda: lm.emergence(lambda x: x[0], GB, at=(0.5, 0.25), nodes=4, scales=scales))[1] == 0
    assert _ties(lambda: lm.check_germ(GB, at=(0.5, 0.25), nodes=4, scales=scales))[1] == 0
    S = _silent(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5), support=(0.0, 1.0)))
    G = S.germ(extend=True)
    assert _ties(lambda: st.Measure.density(lambda t: 1 + 0 * t, (-1, 1), path=lambda t: G.perturb(0.5 + 0 * t, 0 * t,
                                                                                                      0.1)))[1] == 0
    assert _ties(lambda: G.perturb(0.5, 0.0, 0.1))[1] > 0
    sinus = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])

    def identity(x):
        return x if sinus(x) >= 0 else x

    image = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: 1 + 0 * x, support=(-1, 1)).image(
        identity, inverse=lambda x: x)
    assert _ties(lambda: image.law)[1] == 0
    op = ec.BiasOperator(drift=[0.0], diffusion=[[1.0]], dimension=1)
    U = st.uniform(-1.0, 1.0, gamma=1.0)
    inner = lambda x: x + float(G.perturb(0.5, 0.0, 0.1))                                  # noqa: E731
    assert _ties(lambda: U.energy(lambda x: x + op.apply(inner, at=0.25), nodes=4))[1] > 0
    from errorcalculus import _scope
    assert _scope.is_quiet() is False


_PKG = os.path.dirname(os.path.abspath(st.__file__))


@pytest.mark.parametrize("module, filename", [
    ("application", "<string>"),
    ("errorcalculus_user", os.path.join(_PKG + "_user", "mine.py")),
    ("errorcalculus.plugin", os.path.join(_PKG, "plugin.py")),
    ("application", os.path.join(_PKG, "extensions", "mine.py")),
    ("errorcalculus.structures", os.path.join(_PKG, "structures.py")),      # the name, the file, not the module
])
def test_a_reading_of_the_user_counts_whatever_its_module_or_file(module, filename):
    """The package is told by its modules as loaded, not by a name or a file: a function of the user, even in a module
    named errorcalculus…, or in a file under the folder of the package, that reads the drift at a corner of Γ inside an
    integral reports it; the integral keeps its value and its count."""
    S = _silent(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5), support=(0.0, 1.0)))
    space = {"__name__": module, "S": S}
    exec(compile("def inner(x):\n    return x + float(S.drift(at=0.5)[0]) * 0.0\n", filename, "exec"), space)
    r, n = _ties(lambda: st.uniform(-1.0, 1.0, gamma=1.0).energy(space["inner"], nodes=4))
    assert n > 0 and r.status == "checked" and r.value == 0.5


def test_no_frame_and_no_module_decides_the_scope():
    """The scope is a context variable declared by the public methods: no module of layer 3 reads the frames, the
    files or the identity of the modules to decide it (only the place of a warning reads the frames, in _scope.warn)."""
    import ast
    for name in ("structures", "limits", "operators", "_diagnostics", "_ties", "_core"):
        with open(os.path.join(_PKG, name + ".py"), encoding="utf-8") as fh:
            src = fh.read()
        calls = {ast.unparse(n.func) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)}
        assert not {"sys._getframe", "inspect.currentframe", "inspect.stack"} & calls, name
        assert "_package_code" not in src and "_scope_codes" not in src and "_quiet_scope" not in src, name
    assert "errorcalculus" in sys.modules


def test_an_interruption_in_a_quiet_block_restores_the_report():
    """An interruption (KeyboardInterrupt) or an error raised by the user's function inside an integral leaves the
    state as it was: a reading made next, directly, reports."""
    from errorcalculus import _scope
    S = _silent(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5), support=(0.0, 1.0)))
    U = st.uniform(-1.0, 1.0, gamma=1.0)
    for exc in (KeyboardInterrupt, ZeroDivisionError):
        def stop(x, exc=exc):
            raise exc()
        with pytest.raises(exc):
            U.energy(stop, nodes=4)
        assert _scope.is_quiet() is False
        assert _ties(lambda: S.drift(at=0.5))[1] == 1


def test_a_point_beyond_the_floats_is_refused_as_in_030():
    with pytest.raises(ec.InputError, match="beyond the floats"):
        st.uniform(-1.0, 1.0, gamma=1.0).drift(at=10**400)


def test_a_tie_that_the_check_cannot_follow_keeps_the_tie_warning():
    """max(sin x, 0) at 0 through wrap(math.sin): the check of the two sides cannot run math.sin on its jets, so it
    cannot show the branch harmless; the engine met a tie: TieWarning (values of 0.3.0)."""
    sinus = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])
    OU = st.ornstein_uhlenbeck()
    with pytest.warns(ec.TieWarning, match="cannot follow"):
        assert OU.gamma(lambda x: max(sinus(x), 0.0), at=0.0) == 1.0
    with pytest.warns(ec.TieWarning, match="cannot follow"):
        assert OU.local_bias(lambda x: min(sinus(x), 0.0), at=0.0) == 0.0
    _silent(lambda: OU.gamma(lambda x: max(sinus(x), 0.0), at=0.5))          # no tie: silent


@pytest.mark.parametrize("p", [1.5, 2.5])
def test_a_plateau_joined_by_a_fractional_power_is_silent(p):
    """0 for x ≤ 0, x^p beyond, at 0: C¹ for p = 1.5 (Γ silent), C² for p = 2.5 (Γ and the local bias silent); the
    check follows x^p at 0 by its one-sided derivatives. A plateau joined with a slope still warns."""
    OU = st.ornstein_uhlenbeck()
    f = lambda x: 0.0 if x <= 0 else x**p                                   # noqa: E731
    assert _silent(lambda: OU.gamma(f, at=0.0)) == 0.0
    if p > 2:
        assert _silent(lambda: OU.local_bias(f, at=0.0)) == 0.0
    with pytest.warns(ec.TieWarning, match="differ there"):
        OU.gamma(lambda x: 0.0 if x <= 0 else x**p + x, at=0.0)


def test_the_local_bias_of_a_box_checks_its_ties():
    """A structure of dimension 2 (density e^x on ]−1, 1[², Γ = I): the local bias of max(sin x, 0) through wrap at
    (0, 0) is 0.5 or 0 by the order of the arguments (values of 0.3.0): TieWarning."""
    sinus = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])
    S = st.ErrorStructure.from_density(lambda x, y: ec.exp(x), lambda x, y: [[1 + 0 * x, 0 * x], [0 * y, 1 + 0 * y]],
                                       support=((-1, 1), (-1, 1)))
    for f, ref in ((lambda x, y: max(sinus(x), 0), 0.5), (lambda x, y: max(0, sinus(x)), 0.0)):
        with pytest.warns(ec.TieWarning, match="layer 3"):
            assert S.local_bias(f, at=(0.0, 0.0)) == ref


def test_the_check_of_the_sides_does_not_count_calls():
    """A quadrature node at the joint of a plateau (0 is a node of the rule of 15 nodes under Ornstein–Uhlenbeck, and of
    its check on 7): the check of the two sides is not counted; the count is that of a function without branch."""
    OU = st.ornstein_uhlenbeck()
    r = _silent(lambda: OU.energy(lambda x: 0.0 if x <= 0 else x**3, nodes=15))
    smooth = _silent(lambda: OU.energy(lambda x: x**3, nodes=15))
    assert r.evaluations == smooth.evaluations == 22


# ---------------------------------------------------------------------------------------------------------------------
# An energy by sampling with a heavy tail at a finite end (D22-2)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("method, seed, ref", [
    (2, 0, (40.373590680903064, 30.971157762514558)),
    (2, 1, (7.3473550144782465, 0.9867007331936378)),
    (3, 0, (81.13307073793591, 61.94239437375097)),
    (3, 1, (15.083553431921306, 1.9738178122287287)),
])
def test_infinite_energy_by_sampling_warns_and_keeps_the_values_of_030(method, seed, ref):
    S = _bertrand(method)
    with pytest.warns(ec.StructureWarning, match="heavy tail"):
        r = S.energy(chord, method="sampling", seed=seed)
    assert (r.value, r.error) == pytest.approx(ref, rel=1e-12)
    assert (r.status, r.method, r.evaluations) == ("sampled", "sampling, 10000 draws", 10000)
    assert r.message.startswith("an estimate from draws, with its standard error: not a check; "
                                "heavy tail at the end 1.0 of the law sampled")


@pytest.mark.parametrize("shift, ref", [(0.1, 15.768878414011168), (0.01, 1394.2276374326746)])
def test_bounded_terms_near_a_finite_end_are_silent(shift, ref):
    """Density 2x on ]0, 1[, Γ = 1, f = −1/(x + δ): the terms 1/(2(x + δ)⁴) are bounded (finite energy and variance),
    though the largest come from near 0 with a small estimated exponent: the term at the end is finite, nothing is
    said. The square root at 0 (an infinite variance of the terms, finite energy) is reported."""
    S = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: 1 + 0 * x, support=(0.0, 1.0))
    r = _silent(lambda: S.energy(lambda x: -1 / (x + shift), method="sampling", seed=1))
    assert r.value == pytest.approx(ref, rel=1e-12) and r.status == "sampled"
    assert r.evaluations == 10000                                        # the term at the end is not counted
    U = st.uniform(0.0, 1.0, gamma=1.0)
    with pytest.warns(ec.StructureWarning, match="heavy tail at the end 0.0"):
        U.energy(lambda x: x**0.6, method="sampling", seed=1)
    _silent(lambda: S.energy(lambda x: -1 / (x + 0.1) + x**1.5, method="sampling", seed=1))   # C¹ up to 0, no f″(0)
    _silent(lambda: U.energy(lambda x: -1 / (x + 0.001) + x**1.001, method="sampling", seed=1))  # f″ overflows near 0


def test_bounded_terms_the_sample_has_not_reached_are_reported():
    """−1/(x + 10⁻¹²) under the density 2x: the terms are bounded (by 5e47) but keep growing far below the nearest
    draw; the energy, about 1.7e23, is far from the estimate (about 1.4e4): the warning says the terms keep growing."""
    S = st.ErrorStructure.from_density(lambda x: 2 * x, lambda x: 1 + 0 * x, support=(0.0, 1.0))
    with pytest.warns(ec.StructureWarning, match="keep growing between the nearest draw and the end"):
        r = S.energy(lambda x: -1 / (x + 1e-12), method="sampling", seed=1)
    assert r.value < 1e5


def test_probes_that_cannot_be_computed_are_not_called_growth():
    """x^0.001 under the uniform law: the draws are computed, the derivative at the probes near 0 is not (the step does
    not fit): the warning says so, and does not claim that the terms keep growing. Values of 0.3.0."""
    S = st.uniform(0.0, 1.0, gamma=1.0)
    with pytest.warns(ec.StructureWarning, match="could not be computed") as rec:
        r = S.energy(lambda x: x ** 0.001, method="sampling", seed=1)
    assert not any("keep growing" in str(w.message) for w in rec)
    assert r.value == pytest.approx(0.014235344821730497, rel=1e-12)
    assert r.error == pytest.approx(0.007081171412162538, rel=1e-12)


@pytest.mark.parametrize("make", ["sqrt", "chord"])
def test_an_extension_at_the_end_does_not_hide_an_infinite_energy(make):
    """√x under the uniform law (terms 1/(8x)) and Bertrand's chord, written with a branch that gives 0 at the end
    itself: the terms still grow from inside; the warning stays, with the values of the plain function."""
    if make == "sqrt":
        S = st.uniform(0.0, 1.0, gamma=1.0)
        plain, branch = (lambda x: ec.sqrt(x)), (lambda x: ec.sqrt(x) if x > 0 else 0.0)
    else:
        S = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x, support=(0.0, 1.0))
        plain, branch = (lambda r: 2 * np.sqrt(1 - r * r)), (lambda r: 2 * np.sqrt(1 - r * r) if r < 1 else 0.0)
    with pytest.warns(ec.StructureWarning, match="heavy tail"):
        a = S.energy(plain, method="sampling", seed=1)
    with pytest.warns(ec.StructureWarning, match="heavy tail"):
        b = S.energy(branch, method="sampling", seed=1)
    assert (a.value, a.error, a.evaluations) == (b.value, b.error, b.evaluations)


def test_the_end_of_an_image_is_named_in_the_law_sampled():
    """The energy of an image is computed in its source: the end named is that of the law sampled."""
    T = st.uniform(0.0, 1.0, gamma=1.0).image(lambda x: x + 10, inverse=lambda y: y - 10)
    with pytest.warns(ec.StructureWarning, match="end 1.0 of the law sampled"):
        T.energy(lambda y: ec.sqrt(11 - y), method="sampling", seed=1)


def test_quadrature_and_finite_energies_by_sampling_are_silent():
    S = _bertrand(2)
    q = _silent(lambda: S.energy(chord))
    assert q.status == "not established"                               # the quadrature already said so
    _silent(lambda: S.energy(lambda r: r * r, method="sampling", seed=1))           # bounded terms at the end
    J = st.jacobi(2.0, 3.0)
    _silent(lambda: J.energy(lambda x: x, method="sampling", budget=20000, seed=4))
    OU = st.ornstein_uhlenbeck()
    for f, ref in ((lambda x: x * x, (2.0137132500834607, 0.02802638398472516)),
                   (lambda x: x**3, (13.397667263949403, 0.42576507669337516)),
                   (lambda x: ec.sin(x), (0.28115997028999357, 0.0017310689484445895))):
        r = _silent(lambda f=f: OU.energy(f, method="sampling", seed=3))   # heavy terms, but from the infinite ends
        assert (r.value, r.error) == pytest.approx(ref, rel=1e-12) and r.status == "sampled"
    _silent(lambda: OU.energy(lambda x: x**4, method="sampling", seed=3))
    _silent(lambda: S.energy(chord, method="sampling", budget=399, seed=0))    # too few draws: no diagnostic


def test_an_infinite_energy_from_an_infinite_end_is_warned_since_032():
    """½ E[(x/2)² exp(x²/2)] = ∞ under the normal law, from its infinite ends: the sampling gives a finite estimate, with
    no warning in 0.3.1 (a written limit then), with the warning of G63 since 0.3.2; the quadrature says "not
    established"."""
    OU = st.ornstein_uhlenbeck()
    f = lambda x: ec.exp(x * x / 4)  # noqa: E731
    with pytest.warns(ec.StructureWarning, match="not at one finite end"):
        r = OU.energy(f, method="sampling", seed=0)
    assert r.status == "sampled" and 1.0 < r.value < 4.0 and "heavy tail" in r.message
    assert OU.energy(f).status == "not established"
    assert "exp(x²/4)" in st.ErrorStructure.energy.__doc__
