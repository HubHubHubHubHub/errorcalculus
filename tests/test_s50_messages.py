"""Messages that name what to write, each piece of advice being run as it is printed; and the names that are kept."""

import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits, structures

ROOT = Path(__file__).resolve().parents[1]


# --- limits.emergence, Law.from_sampler, Germ.from_sampler --------------------------------------------------------------------
def test_emergence_refuses_a_function_of_two_arguments_and_says_what_to_write():
    germ = limits.additive(std=[1.0, 1.0])
    with pytest.raises(ec.InputError) as e:
        limits.emergence(lambda u, v: u * v, germ, at=[1.0, 2.0])
    assert "write lambda x: F(x[0], x[1])" in str(e.value)
    def F(u, v): return u * v
    assert limits.emergence(eval("lambda x: F(x[0], x[1])", {"F": F}), germ, at=[1.0, 2.0]).gamma == pytest.approx(5, rel=1e-6)


def test_emergence_still_accepts_one_argument_per_input_of_a_model():
    m = ec.Model(order=2)
    x, y = m.input(1.0, std=0.1, bias=0.0), m.input(2.0, std=0.1, bias=0.0)
    assert limits.emergence(lambda x, y: x * y, limits.Germ.from_inputs([x, y])).gamma == pytest.approx(0.05, rel=1e-6)
    assert limits.emergence(lambda x, k=2.0: k * x, limits.additive(std=1.0), at=1.0).gamma == pytest.approx(4, rel=1e-6)


def test_a_sampler_of_dimension_two_without_dim_is_told_to_give_it():
    def move(rng, x, s): return x + math.sqrt(s) * rng.standard_normal(x.shape)
    with pytest.raises(ec.InputError, match=r"Germ\.from_sampler\(\.\.\., dim=2\)"):
        limits.emergence(lambda x: x[0] * x[1], limits.Germ.from_sampler(move), at=[1.0, 2.0])
    limits.emergence(lambda x: x[0] * x[1], limits.Germ.from_sampler(move, dim=2), at=[1.0, 2.0], n_samples=10_000, seed=1)
    def draw(rng, shape): return rng.standard_normal(shape)
    with pytest.raises(ec.GermError, match=r"Law\.from_sampler\(\.\.\., dim=2\)"):
        limits.additive(std=[1.0, 1.0], noise=limits.Law.from_sampler(draw, centred=True, reduced=True))
    limits.additive(std=[1.0, 1.0], noise=limits.Law.from_sampler(draw, dim=2, centred=True, reduced=True))


# --- density(y) -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["density", "log_density"])
def test_the_point_of_a_density_is_given_by_name(name):
    s = structures.ornstein_uhlenbeck()
    with pytest.raises(TypeError) as e:
        getattr(s, name)(0.3)
    assert f"write {name}(at=0.3)" in str(e.value)
    assert math.isfinite(eval(f"s.{name}(at=0.3)"))
    with pytest.raises(TypeError, match=rf"{name}\(at=y\)"):
        getattr(s, name)()
    with pytest.raises(TypeError, match=rf"{name}\(at=0\.3\)"):
        getattr(s, name)(np.array(0.3))


# --- wrap -----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("value", [float, np.float64, np.array])
def test_the_gradient_of_a_function_of_one_number_may_be_a_number(order, value):
    m = ec.Model(order=order)
    x = m.input(1.5, std=0.1, **({"bias": 0.0} if order == 2 else {}))
    y = ec.wrap(lambda t: t**3, gradient=lambda t: value(3 * t**2))(x)
    assert y.std == pytest.approx((x**3).std, rel=1e-12)
    if order == 2:
        assert y.bias == pytest.approx((x**3).bias, rel=1e-6)


def test_a_number_is_not_the_gradient_of_a_function_of_two_numbers():
    m = ec.Model(order=1)
    with pytest.raises(ec.InputError, match=r"shape \(2,\)"):
        ec.wrap(lambda a, b: a * b, gradient=lambda a, b: a)(m.input(1.0, std=0.1), m.input(2.0, std=0.1))


def test_a_gradient_that_returns_nothing_keeps_its_message():
    x = ec.Model(order=1).input(1.5, std=0.1)
    with pytest.raises(ec.InputError, match="gradient must return an array of shape"):
        ec.wrap(lambda t: t**3, gradient=lambda t: None)(x)


def test_the_second_derivative_and_check_derivatives_take_a_number_too():
    x = ec.Model(order=2).input(1.5, std=0.1, bias=0.0)
    y = ec.wrap(lambda t: t**3, gradient=lambda t: 3 * t**2, hessian=lambda t: 6 * t)(x)
    assert (y.std, y.bias) == pytest.approx(((x**3).std, (x**3).bias), rel=1e-12)
    assert ec.check_derivatives(lambda t: t**3, lambda t: 3 * t**2, lambda t: 6 * t, at=[1.5]).verdict == \
        ec.check_derivatives(lambda t: t**3, lambda t: [3 * t**2], lambda t: [[6 * t]], at=[1.5]).verdict
    with pytest.raises(ec.InputError, match="hessian must return an array of shape"):
        ec.wrap(lambda t: t**3, gradient=lambda t: 3 * t**2, hessian=lambda t: None)(x)


# --- input_array ----------------------------------------------------------------------------------------------------------------
def test_a_large_array_of_inputs_warns_before_it_takes_the_memory(monkeypatch):
    assert ec._core._LARGE == 2**30                      # 1 GiB, that is 11 586 values
    monkeypatch.setattr(ec._core, "_LARGE", 8 * 100**2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ec.Model(order=1).input_array(np.ones(99), std=0.1)
        for breakdown, bias, n in ((False, 0.0, 99), (True, 0.0, 70), (True, 0.1, 57)):
            ec.Model(order=2, bias_breakdown=breakdown).input_array(np.ones(n), std=0.1, bias=bias)
    for breakdown, bias, n in ((False, 0.0, 101), (True, 0.0, 71), (True, 0.1, 58)):
        with pytest.warns(UserWarning, match=f"array of {n} independent errors.*Getting started"):
            ec.Model(order=2, bias_breakdown=breakdown).input_array(np.ones(n), std=0.1, bias=bias)


# --- df= in the examples of a fit whose noise is estimated ---------------------------------------------------------------------
def test_every_example_that_takes_cov_true_gives_df():
    for path in [ROOT / "README.md", *(ROOT / "docs").glob("*.md")]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if "fitted(*np.polyfit(" in line and "cov=True" in line:
                assert "df=" in line, (path.name, line)
    # the calibration line: the same s gives the errors of the line and of the sample, 7 - 2 degrees of freedom counted once
    code = next(b for b in re.findall(r"```python\n(.*?)```", (ROOT / "docs/lab-work.md").read_text(encoding="utf-8"), re.S) if "sample.mean()" in b)
    ns = {"print": lambda *_: None}
    exec(code, ns)
    assert ns["c0"].interval(0.95).df == pytest.approx(5) and ns["c0"].std == pytest.approx(0.050, abs=5e-4)


# --- the names that are kept ------------------------------------------------------------------------------------------------------
def test_the_names_that_are_kept_are_those_of_the_root():
    text = (ROOT / "docs" / "api.md").read_text(encoding="utf-8")
    section = text.split("## Names that are kept\n")[1].split("\n## ")[0]
    listed = re.findall(r"`(\w+)`", section.split("**The names.**")[1].split("**Not covered.**")[0])
    excluded = section.split("**Not covered.**")[1]
    layers = {"limits", "structures", "packets", "calibration", "__version__", "GermError", "LimitWarning", "StructureError", "BoundaryError",
              "SymbolicTraceError", "StructureWarning", "PacketWarning", "CalibrationWarning"}
    assert len(listed) == len(set(listed)) and set(listed) == set(ec.__all__) - layers
    assert layers - {"__version__"} <= set(re.findall(r"`(\w+)`", excluded))
    assert "DeprecationWarning" in section and "one minor version" in " ".join(section.split())
