"""weak_limits: the contract (fields, refusals, sampling estimators), and the averaged limit of a graduation (G39).

A graduation of step a, x̃ = a·round(x/a), has no limit at a point (`check_germ` says "not resolved"), but under a law
of X with a density its averaged limits exist: with s = a²/12, E[(Δ(x²))²]/s → 4 under X ~ N(0, 1).
"""

import math

import mpmath
import numpy as np
import pytest

from errorcalculus import limits as lim
from errorcalculus.errors import GermError, InputError, NonFiniteError

NAMES8 = ("theoretical", "practical", "symmetric", "singular", "energy", "theoretical_variance", "practical_variance",
          "fourth")


def graduation():
    return lim.Germ(lambda x, s: np.sqrt(12 * s) * np.round(x / np.sqrt(12 * s)), noise=None, name="graduation")


def gauss_mean(f):
    with mpmath.workdps(30):
        return float(mpmath.quad(lambda t: f(t) * mpmath.exp(-t * t / 2), [-mpmath.inf, 0, mpmath.inf])
                     / mpmath.sqrt(2 * mpmath.pi))


def test_fields_without_weight():
    w = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal())
    assert w.theoretical_variance is None and w.practical_variance is None
    keys = {"theoretical", "practical", "symmetric", "singular", "energy", "fourth"}
    assert set(w.table_values) == keys and set(w.errors) == keys and set(w.orders) == keys
    assert w.stderrs == {} or set(w.stderrs) == set()
    assert len(w.scales) == 4 and all(v.shape == (4,) for v in w.table_values.values())
    assert w.n_evaluations > 0 and w.notes
    text = w.table()
    for k in ("theoretical", "practical", "symmetric", "singular", "energy"):
        assert k in text
    with pytest.raises(InputError):
        w.at_scale(0)            # samples not kept by default
    with pytest.raises(TypeError):
        w.table_values["energy"] = np.zeros(4)


def test_weighted_variances_and_fourth():
    """φ = sin, χ = cos, ψ = y²: both variances tend to E[φ′χ′ψ] = −E[y² sin y cos y]... under the additive germ, and
    the fourth moment of Δφ divided by s tends to 0 (a local form)."""
    w = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), weight=lambda t: t * t)
    target = gauss_mean(lambda t: mpmath.cos(t) * -mpmath.sin(t) * t * t)
    assert abs(w.theoretical_variance - target) <= 1e-7
    assert abs(w.practical_variance - target) <= 1e-7
    assert abs(w.fourth) <= 1e-7
    assert all(v > 0 for v in w.table_values["fourth"])
    assert set(w.table_values) == set(NAMES8)


def test_keep_samples_at_scale():
    w = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), keep_samples=True)
    d = w.at_scale(1)
    assert d["scale"] == w.scales[1]
    assert d["y"].shape == d["y_tilde"].shape == d["weights"].shape
    assert abs(math.fsum(d["weights"]) - 1.0) <= 1e-14
    ws = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), keep_samples=True,
                         method="sampling", n_samples=1000, seed=1)
    d = ws.at_scale(0)
    assert d["y_plus"].shape == d["y_minus"].shape == d["y"].shape and d["weights"] is None
    # the theoretical bracket recomputed from the kept points
    y, yp, ym, s = d["y"], d["y_plus"], d["y_minus"], d["scale"]
    th = np.mean(0.5 * ((np.sin(yp) - np.sin(y)) + (np.sin(ym) - np.sin(y))) * np.cos(y)) / s
    assert abs(th - ws.table_values["theoretical"][0]) <= 1e-13
    with pytest.raises(InputError):
        ws.at_scale(7)


def test_refusals():
    law = lim.Law.normal()
    g = lim.additive(std=1.0)
    with pytest.raises(InputError):
        lim.weak_limits(lim.RandomFunction(lambda x, rng: x, estimand="path"), np.cos, g, law=law)
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, "cos", g, law=law)
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=None)
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, "germ", law=law)
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, lim.additive(std=[1.0, 1.0]), law=law)
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=law, weight="w")
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=law, scales=[1e-2, 1e-3])
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=law, method="other")
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=law, method="sampling", n_samples=100)
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=law, method="sampling", seed=np.random.default_rng(1))
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, graduation(), law=law, method="quadrature")
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, lim.Germ.from_sampler(lambda rng, x, s: x), law=law, method="quadrature")
    with pytest.raises(InputError):
        lim.weak_limits(np.sin, np.cos, g, law=lim.Law.from_sampler(lambda rng, sh: rng.standard_normal(sh)),
                        method="quadrature")
    with pytest.raises(NonFiniteError):
        lim.weak_limits(np.log, np.cos, g, law=law)


def test_g39_graduation_averaged_limit():
    scales = (0.4 / 2.0 ** np.arange(4)) ** 2 / 12
    w = lim.weak_limits(lambda t: t * t, lambda t: t * t, graduation(), law=lim.Law.normal(), scales=scales,
                        n_samples=200_000, seed=3)
    assert w.method == "sampling"
    assert abs(2.0 * w.energy - 4.0) <= 2.0 * w.errors["energy"]
    assert w.errors["energy"] < 0.1
    # at a point the same germ has no limit
    assert lim.check_germ(graduation(), at=1 / 3, scales=scales).regime == "not resolved"


def test_standard_errors_under_sampling():
    """Pairs (symmetric noise) and the quadrature of the noise for each Y (asymmetric noise with a rule) keep the
    standard error of the theoretical bracket constant in s; plain means (a noise given by a sampler) let it grow as
    1/√s."""
    scales = np.array([1e-2, 1e-3, 1e-4])
    pairs = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), scales=scales,
                            method="sampling", n_samples=20_000, seed=2)
    inner = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0, noise=lim.Law.exponential()), law=lim.Law.normal(),
                            scales=scales, method="sampling", n_samples=20_000, seed=2)
    expo = lim.Law.from_sampler(lambda rng, sh: rng.exponential(size=sh) - 1.0, centred=True, reduced=True)
    plain = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0, noise=expo), law=lim.Law.normal(), scales=scales,
                            n_samples=20_000, seed=2)
    for w in (pairs, inner):
        se = w.stderrs["theoretical"]
        assert 0.9 <= se[0] / se[-1] <= 1.1, se
    se = plain.stderrs["theoretical"]
    slope = math.log(se[-1] / se[0]) / math.log(scales[-1] / scales[0])
    assert abs(slope + 0.5) <= 0.05
    assert any("1/√s" in n for n in plain.notes)
    # the energy keeps a constant standard error in every case
    for w in (pairs, inner, plain):
        se = w.stderrs["energy"]
        assert 0.8 <= se[0] / se[-1] <= 1.25


def test_sampling_reaches_the_limits():
    target = {"theoretical": gauss_mean(lambda t: -mpmath.sin(t) / 2 * mpmath.cos(t)),
              "practical": gauss_mean(lambda t: (-mpmath.sin(t) / 2 - t * mpmath.cos(t)) * mpmath.cos(t))}
    w = lim.weak_limits(np.sin, np.cos, lim.additive(std=1.0), law=lim.Law.normal(), method="sampling",
                        n_samples=200_000, seed=4)
    for k, v in target.items():
        assert abs(getattr(w, k) - v) <= 4.0 * w.errors[k], (k, getattr(w, k), v, w.errors[k])


def test_names():
    for n in ("weak_limits", "WeakLimits", "MehlerGauge", "finite_form", "ou_semigroup"):
        assert n in lim.__all__ and hasattr(lim, n)
