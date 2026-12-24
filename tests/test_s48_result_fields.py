"""The simulated values that MethodResult keeps for ``interval`` are not among its fields: what a program of 0.7.0 stores is unchanged."""

import copy
import dataclasses
import json
import pickle

import errorcalculus as ec


def simulated():
    x = ec.Model(order=2).input(1.0, std=0.1, bias=0.0)
    return ec.compare_methods(lambda v: v * v, [x], methods=("calculus", "monte_carlo"), n_samples=5000, seed=1).results["monte_carlo"]


def test_the_fields_are_those_of_0_7():
    r = simulated()
    names = ["method", "scale", "value", "variance", "bias", "gamma_estimate", "bias_estimate", "variance_stderr", "bias_stderr",
             "gradient", "n_evaluations", "notes"]
    assert [f.name for f in dataclasses.fields(r)] == names == list(dataclasses.asdict(r))
    assert json.loads(json.dumps(dataclasses.asdict(r)))["variance"] == r.variance
    assert "_values" not in repr(r)


def test_a_copy_and_a_pickle_keep_the_interval():
    r = simulated()
    want = tuple(r.interval(0.95))
    for s in (copy.copy(r), copy.deepcopy(r), pickle.loads(pickle.dumps(r))):
        assert s == r and tuple(s.interval(0.95)) == want


def test_the_warning_of_an_estimated_standard_deviation_is_kept():
    x = ec.Model(order=1).input(1.0, std=0.1, df=4)
    r = ec.compare_methods(lambda v: 2 * v, [x], methods=("monte_carlo",), n_samples=5000, seed=1).results["monte_carlo"]
    for s in (r, pickle.loads(pickle.dumps(r))):
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                s.interval(0.95)
        except ec.IntervalWarning as w:
            assert "declare it as one input" in str(w)
        else:
            raise AssertionError("no warning")
