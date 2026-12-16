"""Version 0.3.2, layers 2 and 3 (G62): a complex number on a real path of ``limits`` or ``structures`` is refused by
name. Version 0.3.1 kept the real part (``emergence`` and ``weak_limits`` of f = i·x returned Γ = A = 0, the semigroup
of Ornstein–Uhlenbeck returned 0.0, ``check_drift`` said "agrees"), with the ``ComplexWarning`` of NumPy as the only
signal. Each case is run with the warnings filtered, then made errors. The real twins keep their values."""

import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as L
from errorcalculus import structures as st

MATCH = "complex numbers are not supported"


def _refused(fn, error=ec.InputError, match=MATCH):
    for action in ("ignore", "error"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            with pytest.raises(error, match=match):
                fn()


G = L.additive(std=1.0)
LAW = L.Law.normal()
SQ = lambda x: x**2          # noqa: E731
ID = lambda x: x + 0.0       # noqa: E731
IX = lambda x: 1j * x        # noqa: E731
CX = lambda x: x**2 + 1j * x**3   # noqa: E731


# ---------------------------------------------------------------------------------------------------------------------
# Layer 2
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f", [IX, CX, lambda x: x**2 + 0j])
def test_emergence_refuses_a_complex_function(f):
    _refused(lambda: L.emergence(f, G, at=0.5))
    _refused(lambda: L.emergence(f, G, at=0.5, method="sampling", n_samples=2000, seed=1))
    _refused(lambda: L.emergence(f, G, at=0.5, vectorized=False))


def test_emergence_refuses_a_complex_point_and_a_complex_germ():
    _refused(lambda: L.emergence(SQ, G, at=np.complex128(0.5 + 1j)))
    _refused(lambda: L.emergence(SQ, G, at=0.5 + 1j))
    _refused(lambda: L.additive(std=np.complex128(1 + 2j)))
    _refused(lambda: L.additive(std=1 + 2j))
    g = L.Germ(lambda x, z, s: x + (1 + 1j) * np.sqrt(s) * z, noise=L.Law.normal(), expansion="scale")
    _refused(lambda: L.emergence(SQ, g, at=0.5), ec.GermError)
    b = L.Germ.from_sampler(lambda rng, x, s: x + (1 + 1j) * np.sqrt(s) * rng.standard_normal(x.shape))
    _refused(lambda: L.emergence(SQ, b, at=0.5, n_samples=10_000, seed=1), ec.GermError)


@pytest.mark.parametrize("phi, chi, kw", [
    (IX, ID, {}),
    (CX, ID, {}),
    (SQ, lambda x: x + 1j, {}),
    (SQ, ID, dict(weight=lambda x: 1.0 + 1j * x)),
])
def test_weak_limits_refuses_complex_functions(phi, chi, kw):
    _refused(lambda: L.weak_limits(phi, chi, G, law=LAW, nodes=10, **kw))
    _refused(lambda: L.weak_limits(phi, chi, G, law=LAW, method="sampling", n_samples=2000, seed=1, **kw))


def test_laws_forms_and_semigroup_refuse_complex_numbers():
    _refused(lambda: L.Law.discrete(np.array([1 + 1j, -1 - 1j]), weights=[0.5, 0.5]))
    _refused(lambda: L.Law.discrete([1.0, -1.0], weights=np.array([0.5 + 0j, 0.5])))
    law = L.Law.from_sampler(lambda rng, sh: rng.standard_normal(sh) + 1j * rng.standard_normal(sh), centred=True,
                             symmetric=True, reduced=True)
    _refused(lambda: law.sample(4, rng=1), ec.GermError)
    _refused(lambda: L.finite_form(IX, tau=0.1))
    _refused(lambda: L.finite_form(SQ, lambda x: x**2 + 1j, tau=0.1))
    _refused(lambda: L.ou_semigroup(IX, tau=0.1, at=0.5))
    _refused(lambda: L.ou_semigroup(SQ, tau=0.1, at=np.complex128(0.5 + 1j)))


def test_the_real_twins_of_layer_2_keep_their_values():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        e = L.emergence(SQ, G, at=0.5)
        assert (e.gamma, e.bias) == pytest.approx((1.0, 1.0), rel=1e-9)
        w = L.weak_limits(SQ, ID, G, law=LAW, nodes=10)
        assert np.isfinite(w.theoretical) and np.isfinite(w.energy)
        assert L.ou_semigroup(SQ, tau=0.1, at=0.5) == pytest.approx(0.25 * np.exp(-0.1) + 1 - np.exp(-0.1), rel=1e-9)


# ---------------------------------------------------------------------------------------------------------------------
# Layer 3
# ---------------------------------------------------------------------------------------------------------------------
MUL = lambda x: x * np.complex128(1j)   # noqa: E731
MULPY = lambda x: x * 1j                # noqa: E731


@pytest.mark.parametrize("f", [MUL, MULPY])
def test_the_readings_of_a_structure_refuse_a_complex_function(f):
    OU = st.ornstein_uhlenbeck()
    named = (ec.InputError, ec.UnsupportedOperationError)
    for call in (lambda: OU.gamma(f, at=0.5), lambda: OU.local_bias(f, at=0.5), lambda: OU.bias(f, at=0.5),
                 lambda: OU.energy(f), lambda: OU.energy(f, method="sampling", budget=500, seed=1),
                 lambda: OU.domain(f), lambda: OU.check_generator(SQ, g=f), lambda: OU.semigroup(f, tau=1.0, at=0.5),
                 lambda: OU.bias_operator().apply(f, at=0.5)):
        _refused(call, named)


def test_a_structure_refuses_complex_points_and_a_null_form():
    OU = st.ornstein_uhlenbeck()
    named = (ec.InputError, ec.UnsupportedOperationError)
    real = "must be a real number"                                    # already refused by name in 0.3.1
    _refused(lambda: OU.gamma(SQ, at=np.complex128(0.5 + 1j)), named, real)
    _refused(lambda: OU.gamma(SQ, at=0.5 + 1j), named, real)
    _refused(lambda: OU.semigroup(SQ, tau=1.0, at=np.complex128(0.5 + 1j)), named, "real|complex")
    U0 = st.uniform(0.0, 1.0, gamma=0.0)
    _refused(lambda: U0.domain(MUL), named)


def test_a_structure_from_a_density_refuses_complex_data():
    named = (ec.InputError, ec.UnsupportedOperationError, ec.StructureError)
    _refused(lambda: st.ErrorStructure.from_density(lambda x: np.complex128(1.0 + 1j) + 0 * x, lambda x: 1.0 + 0 * x,
                                                    support=(0.0, 1.0)), named)
    _refused(lambda: st.ErrorStructure.from_density(lambda x: 1.0 + 0 * x, lambda x: np.complex128(1.0 + 1j) + 0 * x,
                                                    support=(0.0, 1.0)), named)


def test_the_real_twins_of_layer_3_keep_their_values():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        OU = st.ornstein_uhlenbeck()
        assert OU.gamma(SQ, at=0.5) == pytest.approx(1.0, rel=1e-12)
        assert OU.energy(SQ).value == pytest.approx(2.0, rel=1e-9)
        assert OU.semigroup(SQ, tau=1.0, at=0.5) == pytest.approx(0.25 * np.exp(-1.0) + 1 - np.exp(-1.0), rel=1e-9)
        U = st.ErrorStructure.from_density(lambda x: 1.0 + 0 * x, lambda x: 1.0 + 0 * x, support=(0.0, 1.0))
        assert U.gamma(SQ, at=0.5) == pytest.approx(1.0, rel=1e-12)
