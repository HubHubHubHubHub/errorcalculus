"""G53 (part of it, dimension 1): named refusals on constructed cases. These are implementation properties: each case
raises the named exception, and a structure that is not refused is not thereby proved well formed."""

import math
import warnings

import pytest

import errorcalculus as ec
from errorcalculus import structures as st


def test_dirac_with_nonzero_gamma():
    """Bouleau 2003, Remark V.1, p. 74: no error on a constant (a Dirac law with Γ ≠ 0 is not an error structure)."""
    with pytest.raises(st.StructureError, match="Dirac"):
        st.ornstein_uhlenbeck(std=0.0, gamma=1.0)


def test_atoms_are_outside_the_perimeter():
    with pytest.raises(st.StructureError, match="atom"):
        st.ornstein_uhlenbeck(std=0.0, gamma=0.0)
    with pytest.raises(st.StructureError, match="atom"):
        st.lognormal(s0=100.0, sigma=0.0, r=0.01, t=1.0)


def test_negative_gamma():
    with pytest.raises(st.StructureError):
        st.ornstein_uhlenbeck(gamma=-1.0)
    with pytest.raises(st.StructureError):
        st.uniform(0.0, 1.0, gamma=-0.5)


def test_zero_gamma_is_admitted_with_a_warning():
    with pytest.warns(st.StructureWarning):
        S = st.ornstein_uhlenbeck(gamma=0.0)
    assert S.gamma(lambda x: x, at=0.0) == 0.0
    with pytest.warns(st.StructureWarning):
        st.multiplicative("exponential", alpha=0.0)


def test_uniform_requires_gamma():
    with pytest.raises(ec.InputError) as e:
        st.uniform(0.0, 1.0)
    assert "no_boundary" in str(e.value)
    with pytest.raises(ec.InputError):
        st.uniform(0.0, 1.0, gamma="neumann")


def test_empty_or_infinite_support():
    with pytest.raises(st.StructureError):
        st.uniform(1.0, 1.0, gamma=1.0)
    with pytest.raises(st.StructureError):
        st.uniform(2.0, 1.0, gamma=1.0)
    with pytest.raises(ec.InputError):
        st.uniform(0.0, math.inf, gamma=1.0)


@pytest.mark.parametrize("call", [
    lambda: st.jacobi(0.0, 1.0), lambda: st.jacobi(1.0, -2.0), lambda: st.jacobi(math.nan, 1.0),
    lambda: st.multiplicative("cauchy", alpha=0.1), lambda: st.multiplicative("gamma", alpha=0.1, shape=0.0),
    lambda: st.multiplicative("gamma", alpha=0.1), lambda: st.multiplicative("exponential", alpha=0.1, shape=2.0),
    lambda: st.lognormal(s0=-1.0, sigma=0.2, r=0.0, t=1.0), lambda: st.lognormal(s0=1.0, sigma=0.2, r=0.0, t=0.0),
    lambda: st.ornstein_uhlenbeck(mean=math.inf), lambda: st.ornstein_uhlenbeck(std=-1.0),
    lambda: st.ornstein_uhlenbeck().scaled(0.0), lambda: st.ornstein_uhlenbeck().scaled(math.inf),
])
def test_invalid_arguments(call):
    with pytest.raises(ec.InputError):
        call()


def test_kinks_must_be_interior_and_sorted():
    S = st.lognormal(s0=100.0, sigma=0.2, r=0.02, t=1.0)
    for kinks in ((-1.0,), (120.0, 100.0), (math.nan,)):
        with pytest.raises(ec.InputError):
            S.check_generator(lambda y: y, lambda y: y, kinks=kinks)


def test_kinks_next_to_a_singular_density_are_not_supported():
    with pytest.raises(ec.InputError):
        st.jacobi(0.5, 2.0).check_generator(lambda x: abs(x - 0.5), lambda x: x, kinks=(0.5,))


def test_no_verdict_names():
    for name in ("closable", "is_dirichlet", "is_closed"):
        assert not hasattr(st.ErrorStructure, name)


def test_exceptions_at_the_root():
    for n in ("StructureError", "BoundaryError", "SymbolicTraceError", "StructureWarning"):
        assert getattr(ec, n) is getattr(ec.errors, n)
    assert getattr(st, "StructureError") is ec.StructureError
    assert issubclass(ec.SymbolicTraceError, TypeError) and issubclass(ec.SymbolicTraceError, ec.ErrorCalculusError)
    assert issubclass(ec.StructureWarning, UserWarning)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        st.ornstein_uhlenbeck()
