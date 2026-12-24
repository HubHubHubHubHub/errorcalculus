"""The field ``mean_value`` of the summaries (value + s·A), and its former name ``corrected_value``: still readable, with a
DeprecationWarning at the line of the user; the pickles of 0.6.0 are read."""
import base64
import copy
import dataclasses
import inspect
import pickle
import warnings

import pytest

import errorcalculus as ec

# the summary below, pickled by errorcalculus 0.6.0 (protocol 4): it holds a ComplexErrorSummary and two ErrorSummary
PICKLE_060 = """
gASVUwIAAAAAAACMFmVycm9yY2FsY3VsdXMuX2NvbXBsZXiUjBNDb21wbGV4RXJyb3JTdW1tYXJ5lJOUKYGUfZQojAV2YWx1ZZSMCGJ1aWx0aW
5zlIwHY29tcGxleJSTlEdAAAAAAAAAAEe/+AAAAAAAAIaUUpSMBXNjYWxllEc/4AAAAAAAAIwFb3JkZXKUSwKMEmhlcm1pdGlhbl92YXJpYW5j
ZZRHP9AAAAAAAAGMD3BzZXVkb192YXJpYW5jZZRoCEe/vrhR64Ueu0c/two9cKPXDIaUUpSMDnBzZXVkb19tb2R1bHVzlEc/wzMzMzMzNYwMcH
NldWRvX3BoYXNllEdAA/wXa3qFYIwEYmlhc5RoCEe/jrhR64UeukcAAAAAAAAAAIaUUpSMD2NvcnJlY3RlZF92YWx1ZZRoCEc//8KPXCj1w0e/
+AAAAAAAAIaUUpSMBHJlYWyUjBNlcnJvcmNhbGN1bHVzLl9jb3JllIwMRXJyb3JTdW1tYXJ5lJOUKYGUfZQoaAVHQAAAAAAAAABoC0c/4AAAAA
AAAGgMSwKMCHZhcmlhbmNllEc/sKPXCj1wpYwDc3RklEc/0FEd5agmYGgTR7+OuFHrhR66aBZHP//Cj1wo9cOMEWFzc3VtZWRfemVyb19iaWFz
lIwBYpSFlHVijARpbWFnlGgcKYGUfZQoaAVHv/gAAAAAAABoC0c/4AAAAAAAAGgMSwJoH0c/x64UeuFHsGggRz/bhwZdJM7kaBNHAAAAAAAAAA
BoFke/+AAAAAAAAGghaCKFlHViaCFoIoWUdWIu
"""


@pytest.fixture
def pair():
    """The summaries of (a + ib)² and of its real part a² − b², at the scale 1/2 (the case of PICKLE_060)."""
    m = ec.Model(order=2)
    a, b = m.input(1.5, std=0.1, bias=0.0, name="a"), m.input(-0.5, std=0.2, name="b")
    s = (ec.complex_quantity(a, b) ** 2).summary(scale=0.5)
    return s, s.real


def _silent(f):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return f()


def test_mean_value_is_the_mean_of_the_results(pair):
    s, re = pair                                     # E[a² − b²] = 2 + (0.01 − 0.04)/2 and E[2ab] = −1.5
    assert _silent(lambda: re.mean_value) == pytest.approx(1.985, rel=1e-15) and re.mean_value == re.value + re.bias
    assert _silent(lambda: s.mean_value) == pytest.approx(1.985 - 1.5j, rel=1e-15)
    q = ec.Model(order=1).input(2.0, std=0.1)
    assert q.summary().mean_value is None and ec.complex_quantity(q, q).summary().mean_value is None
    m = ec.Model(order=2)
    x = ec.array([m.input(v, std=0.1, bias=0.0) for v in (1.0, 2.0)])
    assert [t.mean_value for t in (x * x).summary()] == pytest.approx([1.01, 4.01], rel=1e-15)
    z = _silent(ec.complex_quantity(x, x * x).summary)
    assert [t.mean_value for t in z] == pytest.approx([1 + 1.01j, 2 + 4.01j], rel=1e-15)


def test_the_text_says_the_computation(pair):
    for t in pair:
        text = _silent(lambda t=t: str(t))
        assert f" [bias {t.bias!r}, value + bias = {t.mean_value!r}]" in text and "corrected" not in text + repr(t)
        assert f", mean_value={t.mean_value!r}, " in repr(t)
    q = ec.Model(order=2).input(0.0, std=1.0, bias=0.0) ** 2
    with pytest.warns(ec.DegenerateFirstOrderWarning, match="; the bias is s·A = 1.0"):
        q.summary()


def test_the_former_name_gives_the_same_number_with_a_warning_at_the_line_of_the_user(pair):
    for t in pair:
        with pytest.warns(DeprecationWarning) as rec:
            old, line = t.corrected_value, inspect.currentframe().f_lineno
        assert old is t.mean_value
        assert len(rec) == 1 and (rec[0].filename, rec[0].lineno) == (__file__, line)
        assert "is now called mean_value" in str(rec[0].message)
    first = ec.Model(order=1).input(2.0, std=0.1).summary()
    with pytest.warns(DeprecationWarning, match="is now called mean_value") as rec:
        assert first.corrected_value is None
    assert "subtract" not in str(rec[0].message)            # no bias at the first order


@pytest.mark.parametrize("scale", [1.0, 0.01])
def test_the_correction_of_the_message_is_right_at_any_scale(scale):
    """x² read with an error of variance scale: x² − scale is unbiased for the square of the true value."""
    q = ec.Model(order=2).input(1.0, std=1.0, bias=0.0) ** 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.DegenerateFirstOrderWarning)
        s = q.summary(scale=scale)
    with pytest.warns(DeprecationWarning, match="computed from measurements, subtract the bias") as rec:
        s.corrected_value
    formula = str(rec[0].message).rsplit(": ", 1)[1]
    assert eval(formula, {"s": s, "q": q}) == pytest.approx(1.0 - scale, abs=1e-15)    # noqa: S307 - our own message
    for cls in (ec.ErrorSummary, ec.ComplexErrorSummary):
        assert f"subtract the bias: ``{formula}``" in " ".join(cls.__doc__.split())


def test_the_former_name_is_read_only_and_is_not_a_field(pair):
    for t in pair:
        names = [f.name for f in dataclasses.fields(t)]
        assert "mean_value" in names and "corrected_value" not in names
        assert list(_silent(lambda t=t: dataclasses.asdict(t))) == names
        for name in ("mean_value", "corrected_value"):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(t, name, 0.0)
        # the position of the field is unchanged: a summary built by position is the same
        assert type(t)(*(getattr(t, n) for n in names)) == t
        assert names.index("mean_value") == names.index("bias") + 1
        assert dataclasses.replace(t, mean_value=7.0).mean_value == 7.0


def test_copies_and_pickles(pair):
    s, re = pair
    old = _silent(lambda: pickle.loads(base64.b64decode(PICKLE_060)))
    for t, u in ((s, old), (re, old.real), (s.imag, old.imag)):
        for v in (u, copy.copy(t), copy.deepcopy(t), pickle.loads(pickle.dumps(t))):
            assert _silent(lambda v=v: v == t and hash(v) == hash(t) and repr(v) == repr(t) and str(v) == str(t))
            assert vars(v) == vars(t)
            with pytest.warns(DeprecationWarning):
                assert v.corrected_value == t.mean_value
