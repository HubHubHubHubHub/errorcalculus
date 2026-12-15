"""Version 0.3.1, layer 3 (G58): the label of an end where ∫ dx/(p c) = ∞, and the warning of an energy by sampling
whose terms have a heavy tail at a finite end (an infinite energy). No value changes: the numbers below are those of
version 0.3.0 (statuses and the classification of the ends exactly; the estimates by sampling to 1e-12 relative, since
their last bits depend on the version of NumPy)."""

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
    assert low.startswith("0.0: α ≈ 1, not regular (∫ dx/(p c) = ∞ near this end), treated here as regular")
    assert "every function of the domain satisfies" in low
    assert high == "1.0: α ≈ -6.88e-08, treated as regular, p·c → 1"     # α < 1: the label of 0.3.0


@pytest.mark.parametrize("n, regular, label", [
    (1.5, (True, True), "α ≈ 0.5, treated as regular, p·c → 0"),
    (2.0, (True, True), "α ≈ 1, not regular (∫ dx/(p c) = ∞ near this end), treated here as regular"),
    (2.25, (True, True), "α ≈ 1.25, not regular (∫ dx/(p c) = ∞ near this end), treated here as regular"),
    (2.5, (False, False), "α ≈ 1.5, not regular, p·c → 0"),
])
def test_polar_end_labels(n, regular, label):
    S = st.ErrorStructure.from_density(lambda h: ec.exp(-2 * (1 - h) ** 2), lambda h: (h * (2 - h)) ** (n - 1),
                                       support=(0.0, 2.0))
    assert S._regular == regular
    assert S.assumptions["regular_ends"].detail.startswith("0.0: " + label)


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
                                "heavy tail at the end 1.0")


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
