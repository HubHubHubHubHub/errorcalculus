"""Version 0.3.2, layer 3 (G58): an energy by sampling whose terms have a heavy tail that is not at one finite end of
the law sampled (an infinite end, two ends at once, an interior point, dimension ≥ 2) warns at the call. No value
changes: the numbers below are those of version 0.3.1 (to 1e-12 relative: their last bits depend on NumPy)."""

import warnings

import pytest

import errorcalculus as ec
from errorcalculus import structures as st

TAIL = "heavy tail that is not at one finite end"


def _silent(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return fn()


def _ignored(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _exp4(x):
    return ec.exp(x * x / 4)


@pytest.mark.parametrize("kw, ref, method", [
    (dict(seed=0), (2.010218534098194, 0.45852837081107134), "sampling, 10000 draws"),
    (dict(seed=1), (2.986929420572345, 0.6367432651430853), "sampling, 10000 draws"),
    (dict(seed=2, budget=400), (0.8820659914169533, 0.19797496774847176), "sampling, 400 draws"),
])
def test_an_infinite_energy_from_an_infinite_end_warns_and_keeps_the_values_of_031(kw, ref, method):
    """½ E[(x/2)² exp(x²/2)] = ∞ under the normal law: 0.3.1 gave a finite estimate and a standard error with no
    warning. The estimate is unchanged; the call warns, and the message of the result says it too."""
    OU = st.ornstein_uhlenbeck()
    with pytest.warns(ec.StructureWarning, match=TAIL):
        r = OU.energy(_exp4, method="sampling", **kw)
    assert (r.value, r.error) == pytest.approx(ref, rel=1e-12)
    assert (r.status, r.method) == ("sampled", method)
    assert r.message.startswith("an estimate from draws, with its standard error: not a check; heavy tail")
    q = _ignored(lambda: OU.energy(_exp4, method="sampling", **kw))     # the warning filtered: the same result
    assert (q.value, q.error, q.status, q.message, q.evaluations) == (r.value, r.error, r.status, r.message,
                                                                      r.evaluations)
    with pytest.raises(ec.StructureWarning, match=TAIL):               # the warning made an error
        _silent(lambda: OU.energy(_exp4, method="sampling", **kw))


def test_an_infinite_variance_of_the_terms_warns_though_the_energy_is_finite():
    """exp(x²/5) under the normal law: the energy is finite (½·0.16·5^{3/2}), the variance of the terms is not: the
    standard error has no meaning, and the sample cannot tell this case from the one above."""
    OU = st.ornstein_uhlenbeck()
    with pytest.warns(ec.StructureWarning, match=TAIL):
        r = OU.energy(lambda x: ec.exp(x * x / 5), method="sampling", seed=0)
    assert (r.value, r.error) == pytest.approx((0.5464054713452201, 0.06962339097508263), rel=1e-12)


def test_a_bilinear_energy_and_dimension_two_warn_too():
    OU = st.ornstein_uhlenbeck()
    P = st.product(OU, OU)
    with pytest.warns(ec.StructureWarning, match=TAIL):
        r = P.energy(lambda x, y: ec.exp((x * x + y * y) / 4), method="sampling", seed=0, budget=2000)
    assert (r.value, r.error) == pytest.approx((9.498036941299596, 2.9773445937174388), rel=1e-12)
    assert r.evaluations == 4000 and "heavy tail" in r.message
    r = _silent(lambda: P.energy(lambda x, y: x * x * y, method="sampling", seed=0, budget=2000))
    assert (r.value, r.error) == pytest.approx((3.5818419211502337, 0.2075810702500638), rel=1e-12)
    assert "heavy tail" not in r.message


@pytest.mark.parametrize("f, ref", [
    (lambda x: abs(x - 0.5) ** 0.4, (54.888959343201584, 47.55646884745085)),        # an interior point
    (lambda x: (x * (1 - x)) ** 0.4, (4.6431379326991085, 0.9148791661139505)),      # the two ends at once
])
def test_a_heavy_tail_inside_or_at_two_finite_ends_warns(f, ref):
    """An infinite energy that does not come from one finite end of a bounded support (0.3.1: no warning)."""
    U = st.uniform(0.0, 1.0, gamma=1.0)
    with pytest.warns(ec.StructureWarning, match=TAIL):
        r = U.energy(f, method="sampling", seed=1)
    assert (r.value, r.error) == pytest.approx(ref, rel=1e-12) and r.status == "sampled"


@pytest.mark.parametrize("f, seed, ref", [
    (lambda x: x, 0, None),
    (lambda x: x * x, 3, (2.0137132500834607, 0.02802638398472516)),
    (lambda x: x**3, 3, (13.397667263949403, 0.42576507669337516)),
    (lambda x: x**4, 0, (114.38709736180208, 6.650046479011573)),
    (lambda x: x**4, 3, (116.17943244692219, 7.381923458975835)),
    (lambda x: ec.exp(x), 0, (3.360540855398215, 0.13471301053383058)),
    (lambda x: ec.sin(x), 3, (0.28115997028999357, 0.0017310689484445895)),
])
def test_polynomials_of_low_degree_and_the_exponential_stay_silent(f, seed, ref):
    """Finite energies whose standard error means something at 10 000 draws: nothing is said, as in 0.3.1."""
    OU = st.ornstein_uhlenbeck()
    r = _silent(lambda: OU.energy(f, method="sampling", seed=seed))
    assert r.status == "sampled" and r.message == "an estimate from draws, with its standard error: not a check"
    if ref is not None:
        assert (r.value, r.error) == pytest.approx(ref, rel=1e-12)


def test_too_few_draws_and_a_tail_at_one_finite_end_are_as_in_031():
    OU = st.ornstein_uhlenbeck()
    r = _silent(lambda: OU.energy(_exp4, method="sampling", seed=0, budget=399))   # fewer than 400 draws: no diagnostic
    assert (r.value, r.error) == pytest.approx((6.991201218080099, 5.508485240658425), rel=1e-12)
    U = st.uniform(0.0, 1.0, gamma=1.0)
    with pytest.warns(ec.StructureWarning) as rec:                     # √x: the warning of the end 0, and only it
        U.energy(lambda x: ec.sqrt(x), method="sampling", seed=1)
    texts = [str(w.message) for w in rec if issubclass(w.category, ec.StructureWarning)]
    assert len(texts) == 1 and "heavy tail at the end 0.0" in texts[0] and TAIL not in texts[0]


def test_the_quadrature_is_unchanged_and_the_limit_is_written():
    OU = st.ornstein_uhlenbeck()
    assert _ignored(lambda: OU.energy(_exp4)).status == "not established"
    doc = st.ErrorStructure.energy.__doc__
    assert "exp(x²/4)" in doc and "1.2" in doc
