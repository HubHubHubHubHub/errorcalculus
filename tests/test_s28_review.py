"""Version 0.3.2, the round of review of G62 and G63: the interface of ``FormEvaluation``, complex numbers held by
structured arrays, buffers and sequences, real scalars whose attributes fail, the ordering comparisons, and the
diagnostic of a heavy tail on terms whose ratio is beyond the largest float."""

import collections
import operator
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as L
from errorcalculus import structures as st
from errorcalculus._real import has_complex

MATCH = "complex numbers are not supported"
Z = np.complex128(1 + 2j)


def _refused(fn, error=ec.InputError, match=MATCH):
    for action in ("ignore", "error"):
        with warnings.catch_warnings():
            warnings.simplefilter(action)
            with pytest.raises(error, match=match):
                fn()


def _form(form=None):
    return st.FormEvaluation(st.Measure.law(L.Law.normal()), form or (lambda u, v, x: u.grad(x) * v.grad(x)),
                             core="polynomials", quadrature=8)


@pytest.mark.parametrize("value", [Z, np.complex64(1 + 2j), np.array(1 + 2j), np.array([1 + 2j]), [Z],
                                   np.complex128(1 + 0j), np.array([Z], dtype=object)])
def test_the_energy_of_a_form_refuses_a_complex_function(value):
    _refused(lambda: _form().energy(lambda x: value))


def test_the_energy_of_a_form_refuses_complex_values_at_the_nodes_and_a_complex_point():
    _refused(lambda: _form().energy(lambda x: np.where(x > 0, 1j, 0j)))
    _refused(lambda: _form(lambda u, v, x: u.grad(Z) * v.grad(Z)).energy(lambda x: x * x))
    _refused(lambda: _form(lambda u, v, x: u.grad(1 + 2j) * v.grad(1 + 2j)).energy(lambda x: x * x))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = _form().energy(lambda x: x * x)
    assert r.value == pytest.approx(2.0, rel=1e-12) and r.status == "checked"      # ½ E[(2x)²]


def test_complex_numbers_in_structured_arrays_buffers_and_sequences_are_seen():
    structured = np.array([(1 + 2j,)], dtype=[("z", "c16")])
    view = memoryview(np.array([1 + 2j]))
    user = collections.UserList([Z])
    for held in (structured, view, user):
        assert has_complex(held)
        _refused(lambda held=held: ec.Model(order=2).correlated(held, cov=[[1.0]]))
    _refused(lambda: ec.sensitivities(lambda x: x * x, at=view))
    _refused(lambda: L.ou_semigroup(lambda x: memoryview(1j * x), tau=0.1, at=0.5))
    _refused(lambda: st.ornstein_uhlenbeck().check_drift(lambda x: memoryview(-x / 2 + 1j), nodes=8))
    real = np.array([(1.0, 2)], dtype=[("a", "f8"), ("b", "i4")])
    assert not has_complex(real) and not has_complex(memoryview(np.array([1.0, 2.0])))
    assert not has_complex(collections.UserList([1.0, 2])) and not has_complex(range(3)) and not has_complex("1j")


def test_a_real_scalar_whose_attributes_fail_is_still_a_real_number():
    class Real(float):
        @property
        def dtype(self):
            raise TypeError("no dtype here")

    class Kind:
        @property
        def kind(self):
            raise ValueError("no kind here")

    class Real2(float):
        dtype = Kind()

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for cls in (Real, Real2):
            assert not has_complex(cls(1.0))
            q = ec.Model(order=2).input(cls(1.0), std=0.1)
            assert (q.value, q.std) == (1.0, 0.1)
            (c,) = ec.Model(order=2).correlated([cls(1.0)], cov=[[1.0]])
            assert c.value == 1.0
            assert ec.sensitivities(lambda x: x * x, at=[cls(1.0)]).tolist() == [2.0]


@pytest.mark.parametrize("op", [operator.lt, operator.le, operator.gt, operator.ge])
@pytest.mark.parametrize("other", [1 + 2j, Z, np.array(1 + 2j), np.array([1 + 2j]), np.array([Z], dtype=object)])
def test_ordering_comparisons_refuse_a_complex_operand_on_both_sides(op, other):
    q = ec.Model(order=2).input(1.0, std=0.1)
    _refused(lambda: op(q, other), ec.UnsupportedOperationError)
    _refused(lambda: op(other, q), ec.UnsupportedOperationError)


def test_equality_with_a_complex_number_and_lists_of_complex_operands():
    q = ec.Model(order=2).input(1.0, std=0.1)
    assert not (q == 1 + 2j) and (q != 1 + 2j)
    assert type(q + [1j]).__name__ == "ComplexQuantityArray"           # an array of complex quantities (S34)
    assert type(q ** [Z]).__name__ == "ComplexQuantityArray"
    _refused(lambda: q < [Z], ec.UnsupportedOperationError)
    with pytest.raises(TypeError):                                     # a list of reals: as in 0.3.1
        q + [1.0]


def test_a_complex_scalar_returned_to_a_reading_is_named_as_complex():
    _refused(lambda: ec.sensitivities(lambda x: Z, at=1.0))
    _refused(lambda: st.ornstein_uhlenbeck().gamma(lambda x: Z, at=0.5))
    q = ec.Model(order=2, certified=True).input(1.0, std=0.1)
    _refused(lambda: ec.wrap(lambda x: 1j, gradient=lambda x: [0.0], hessian=lambda x: [[0.0]])(q))


def test_the_tail_diagnostic_does_not_overflow_on_terms_of_very_different_sizes():
    """Bounded slopes, terms of about 5e-311 or 0.5: their ratio is beyond the largest float. The estimate is the one
    without the diagnostic, with no arithmetic warning or error."""
    U = st.uniform(0.0, 1.0, gamma=1.0)
    P = st.product(U, U)

    def rare(x, y):
        return 1e-155 * x if x < 0.99 else (x - 0.99) + 1e-155 * 0.99

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ec.StructureWarning)
        with np.errstate(over="raise"):
            r = P.energy(rare, method="sampling", budget=400, seed=0)
    assert (r.value, r.error) == pytest.approx((0.0075, 0.0030426170966772145), rel=1e-12)
    assert (r.status, r.evaluations) == ("sampled", 800)
