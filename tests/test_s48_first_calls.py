"""The first calls of a new user: the order or the names of the arguments forgotten. The refusal stays a TypeError, as Python gives it, and
says what to write; the expressions of the messages are run."""

import inspect
import pydoc
import re

import numpy as np
import pytest

import errorcalculus as ec


def refusal(call):
    with pytest.raises(TypeError) as e:
        call()
    assert type(e.value) is TypeError and len(e.traceback) <= 3             # the call, and not the inside of the library
    return str(e.value)


def written(text, start, **names):
    """The values of the expressions of the message that begin with ``start``."""
    found = re.findall(re.escape(start) + r"\((?:[^()]|\([^()]*\))*\)", text)
    assert found, text
    return [eval(x, {"ec": ec, **names}) for x in found]


class Mine(ec.Model):
    pass


@pytest.mark.parametrize("call", [lambda: ec.Model(), lambda: ec.Model(2), lambda: ec.Model(1), lambda: ec.Model(name="g"),
                                  lambda: ec.Model(certified=True), lambda: ec.Model(2, name="g"), lambda: ec.Model(2, order=2), lambda: Mine()])
def test_a_model_without_its_order(call):
    text = refusal(call)
    assert [m.order for m in written(text, "ec.Model")] == [1, 2]
    assert re.search(r"order=1\) for the standard deviations alone.*order=2\) for the biases too", text)


def test_an_input_whose_standard_deviation_has_no_name():
    m = ec.Model(order=1)
    for args, expected in (((352.7, 0.1), "m.input(352.7, std=0.1)"), ((352, 1), "m.input(352, std=1)"),
                           ((np.float64(352.7), np.float32(0.5)), "m.input(352.7, std=0.5)"), ((np.array(2.5), 0.1), "m.input(2.5, std=0.1)")):
        text = refusal(lambda: m.input(*args))
        assert f"write {expected}" in text and "(or variance=)" in text and not m.inputs and not m.sources
        (q,) = written(text, "m.input", m=ec.Model(order=1))
        assert (q.value, q.std) == (float(args[0]), float(args[1]))
    assert "m.input(352.7, std=0.1)" in refusal(lambda: m.input(352.7, 0.1, 0.02)) and "bias= and name= are given by name too" in text
    assert "m.input(352.7, std=0.1)" in refusal(lambda: m.input(352.7, 0.1, name="R"))
    d = ec.rectangular(0.1)
    (q,) = written(refusal(lambda: m.input(1.5, d)), "m.input", m=ec.Model(order=1), std=d)
    assert (q.value, q.std) == (1.5, d.std)
    (q,) = written(refusal(lambda: m.input("1.5", "0.1")), "m.input", m=ec.Model(order=1), value=1.5, std=0.1)


def test_an_array_of_inputs():
    m, values = ec.Model(order=2), [1.0, 2.0]
    for std in (0.1, np.array([0.1, 0.2])):
        text = refusal(lambda: m.input_array(values, std))
        (a,) = written(text, "m.input_array", m=ec.Model(order=2), values=values, std=std)
        assert np.array_equal(a.std, np.broadcast_to(std, 2)) and not m.inputs and len(text) < 250


def test_correlated_inputs():
    """The two arrays of a fit, given as to ``fitted``."""
    m, values, cov, std, corr = ec.Model(order=1), [1.0, 2.0], [[0.04, 0.01], [0.01, 0.09]], [0.2, 0.3], [[1, 1 / 6], [1 / 6, 1]]
    text = refusal(lambda: m.correlated(values, cov))
    for q in written(text, "m.correlated", m=ec.Model(order=1), values=values, cov=cov, std=std, corr=corr):
        assert ec.covariance_matrix(q) == pytest.approx(np.array(cov))
    assert text.count("m.correlated(") == 2 and not m.inputs
    assert len(m.fitted(values, cov)) == 2


def test_readings_one_by_one():
    m = ec.Model(order=1)
    (q,) = written(refusal(lambda: m.readings(10.1, 10.2, 10.4)), "m.readings", m=ec.Model(order=1))
    assert (q.value, q.df) == (pytest.approx(np.mean([10.1, 10.2, 10.4])), pytest.approx(2))
    assert "m.readings([0, 1, 2, ...])" in refusal(lambda: m.readings(*range(40)))
    v = [10.1, 10.2, 10.4]
    text = refusal(lambda: m.readings(v, 0.1))
    (q,) = written(text, "m.readings", m=ec.Model(order=1), values=v)
    assert q.std == ec.Model(order=1).readings(v, resolution=0.1).std and "the step of the display" in text
    assert "m.readings(values, resolution=resolution)" in refusal(lambda: m.readings(v, v)) and not m.inputs


def test_the_other_refusals_of_python_are_unchanged():
    m = ec.Model(order=1)
    for call, said in ((lambda: ec.Model(order=1, nane="g"), "unexpected keyword argument 'nane'"), (lambda: m.input(), "missing 1 required positional argument: 'value'"),
                       (lambda: m.input(1.0, sdt=0.1), "unexpected keyword argument 'sdt'"), (lambda: m.input(1.0, value=2.0), "multiple values for argument 'value'")):
        assert said in refusal(call)
    with pytest.raises(ec.InputError, match="exactly one of std= and variance="):
        m.input(352.7)
    with pytest.raises(ec.ModelError, match="order must be 1 or 2"):
        ec.Model(order=3)


def test_the_signatures_are_those_of_the_functions():
    named = {ec.Model: "order require_bias bias_breakdown name certified", ec.Model.input: "std variance df bias name",
             ec.Model.input_array: "std variance df bias name", ec.Model.readings: "resolution bias name",
             ec.Model.correlated: "cov std corr df bias names group as_array"}
    for f, names in named.items():
        parameters = inspect.signature(f).parameters.values()
        assert [p.name for p in parameters if p.kind is p.KEYWORD_ONLY] == names.split()
        assert {p.kind for p in parameters} <= {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY} and f.__doc__
    assert inspect.signature(ec.Model).parameters["order"].default is inspect.Parameter.empty
    page = re.sub(r"[\s|]", "", pydoc.plaintext.document(ec.Model))       # from Python 3.13, a long signature takes several lines
    assert "input(self,value,*,std=None,variance=None,df=inf,bias=None,name=None)" in page and "Model(*,order:" in page
    assert ec.Model.input.__qualname__ == "Model.input"


def test_a_text_with_a_bias_at_the_first_order():
    m = ec.Model(order=1)
    with pytest.raises(ec.FirstOrderError, match=r"without its \[bias …\].*order=2") as e:
        m.input("1.23(4) [bias 0.01]")
    assert "bias=" not in str(e.value) and m.input("1.23(4) [bias 0]").std == 0.04
    assert ec.Model(order=2).input("1.23(4) [bias 0.01]").bias == 0.01
