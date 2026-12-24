"""``Model.members``: the names of the inputs of each group; the keys of the readings do not change."""

import copy
import pickle

import numpy as np
import pytest

import errorcalculus as ec


def test_members():
    m = ec.Model(order=2, bias_breakdown=True)
    a, b = m.correlated([1.0, 2.0], std=[0.1, 0.2], corr=[[1.0, 0.5], [0.5, 1.0]], names=["a", "b"])
    x = m.input(3.0, std=0.1, name="x")
    m.input(3.0, std=0.0, name="exact")                     # a constant: no group
    m.input(3.0, std=0.0, bias=0.1, name="drift")
    m.correlated([1.0, 1.0], cov=np.eye(2), group="pair")
    m.input_array([1.0, 2.0], std=0.1, name="v")
    m.fitted([1.0, 2.0], np.eye(2), names=["k", "l"])
    m.complex_input(1j, std=0.1, pseudo_variance=0.0, name="z")
    assert m.members == {"c0": ("a", "b"), "x": ("x",), "drift": ("drift",), "pair": ("x0", "x1"), "v[0]": ("v[0]",), "v[1]": ("v[1]",),
                         "fit(k, l)": ("k", "l"), "z": ("z.re", "z.im")}
    assert list(m.members) == list(m.groups)
    assert sum(len(names) for names in m.members.values()) == len(m.inputs) - 1        # every input but the constant
    with pytest.raises(TypeError):
        m.members["c0"] = ()
    # the keys of the readings are those they were, and each is a key of members
    f = a * b + x
    assert list(ec.contributions(f)) == ["c0", "x"] and f.summary().assumed_zero_bias == ("c0", "x")
    assert list(m.groups["c0"]) == ["c0[0]", "c0[1]"] == list(ec.contributions(a * b, by="source"))
    assert all(g in m.members for g in ec.contributions(f))


def test_members_of_a_refused_declaration_and_of_a_copy():
    m = ec.Model(order=1)
    with pytest.raises(ec.CovarianceError):
        m.correlated([1.0, 2.0], cov=[[1.0, 2.0], [2.0, 1.0]], names=["a", "b"])
    with pytest.raises(ec.DuplicateNameError):
        m.correlated([1.0, 2.0], cov=np.eye(2), names=["a", "a"])
    assert m.members == {}
    m.correlated([1.0, 2.0], cov=np.eye(2), names=["a", "b"])
    for other in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert other.members == {"c0": ("a", "b")}
        other.input(1.0, std=0.1, name="x")
        assert list(other.members) == ["c0", "x"] and list(m.members) == ["c0"]


def test_members_without_names():
    """The inputs of a bias operator have no name; a model saved by a version without ``members`` still works."""
    m = ec.Model(order=2)
    m.input(1.0, std=0.1, name="x")
    m._from_factor([1.0], [[1.0]], [0.0])
    assert list(m.members.values()) == [("x",), ()]
    del vars(m)["_members"]
    old = pickle.loads(pickle.dumps(m))
    assert list(old.members.values()) == [(), ()]
    old.input(1.0, std=0.1, name="y")
    assert old.members["y"] == ("y",) and list(old.members) == list(old.groups)


@pytest.mark.parametrize("names, group", [(["c0", "c1"], "c2"), (["c1", "c0"], "c2"), (["c1", "c2"], "c0"), (["a", "c0[1]"], "c1"), (["a", "b"], "c0"), (None, "c0")])
def test_the_default_name_of_a_group_leaves_the_names_of_the_inputs(names, group):
    """The coefficients c0, c1 of a polynomial, in a new model: the group took the name c0 first, and the input was refused."""
    m = ec.Model(order=2)
    a, b = m.correlated([1.0, 2.0], cov=[[1.0, 0.5], [0.5, 1.0]], names=names)
    assert m.members == {group: tuple(names or ("x0", "x1"))} and m.sources == (f"{group}[0]", f"{group}[1]")
    assert list(ec.contributions(a * b)) == [group]
    with pytest.raises(ec.DuplicateNameError, match="'c0'"):                # a name given twice is still refused
        ec.Model(order=1).correlated([1.0, 2.0], cov=np.eye(2), names=["c0", "c1"], group="c0")


def test_the_default_name_of_a_group_leaves_the_names_of_the_model():
    m = ec.Model(order=1)
    m.input(1.0, std=0.1, name="c0")
    m.input(1.0, std=0.1, name="c1[1]")
    m.correlated([1.0, 2.0], cov=np.eye(2))
    assert list(m.groups) == ["c0", "c1[1]", "c2"]
    m.correlated([1.0, 2.0], cov=np.eye(2), names=["c3", "c4"])
    assert list(m.groups)[-1] == "c5"


def test_a_name_taken_by_a_group_says_so():
    """The user did not write c0: it is the default name of the group declared before."""
    def declare(m, **options):
        return m.correlated([1.0, 2.0], cov=np.eye(2), names=["a", "b"], **options)

    for second in (lambda m: m.correlated([1.0, 2.0], cov=np.eye(2), names=["c0", "c1"]), lambda m: m.input(1.0, std=0.1, name="c0"),
                   lambda m: m.fitted([1.0, 2.0], np.eye(2), names=["c0", "c1"])):
        m = ec.Model(order=1)
        declare(m)
        with pytest.raises(ec.DuplicateNameError, match=r"'c0' is already used in this model: .*group of the inputs a, b; group=") as e:
            second(m)
        assert list(m.members) == ["c0"] and "gives this group another name" in str(e.value)
        m = ec.Model(order=1)
        declare(m, group="first")                           # the advice, followed
        second(m)
        assert "c0" in [name for names in m.members.values() for name in names]


def test_a_name_taken_by_an_input_does_not_speak_of_a_group():
    m = ec.Model(order=1)
    m.input(1.0, std=0.1, name="x")
    m.input_array([1.0], std=0.1, name="v")
    m.complex_input(1j, std=0.1, pseudo_variance=0.0, name="z")
    m.correlated([1.0, 2.0], cov=np.eye(2), names=["a", "b"])
    for name in ("x", "v", "v[0]", "z", "z.re", "a", "c0[0]"):
        with pytest.raises(ec.DuplicateNameError, match="is already used in this model$"):
            m.input(1.0, std=0.1, name=name)
    m = ec.Model(order=1)
    m.correlated(np.zeros(5), cov=np.eye(5))
    with pytest.raises(ec.DuplicateNameError, match=r"inputs x0, x1, x2, \.\.\.; group="):
        m.input(1.0, std=0.1, name="c0")


class Names(set):
    """The names of a model, which counts how many times a name in c is looked for."""

    read = 0

    def __contains__(self, name):
        Names.read += name.startswith("c")
        return super().__contains__(name)


def test_the_default_name_is_found_without_a_search_from_zero():
    """The first free index, as before; the names already taken are not read again at each declaration."""
    m = ec.Model(order=1)
    m._names = Names(m._names)
    m.input(1.0, std=0.1, name="c7")
    reads = []
    for i in range(60):
        before = Names.read
        m.correlated([1.0, 2.0], cov=np.eye(2), names=[f"a{i}", f"b{i}"])
        reads.append(Names.read - before)
    assert list(m.members) == ["c7", *(f"c{i}" for i in range(61) if i != 7)]
    assert max(reads) == max(reads[:10]) <= 16
    other = pickle.loads(pickle.dumps(m))
    other.correlated([1.0, 2.0], cov=np.eye(2))
    assert list(other.members)[-1] == "c61" and "c61" not in m.members


def test_a_subclass_that_has_its_own_members():
    class Bench(ec.Model):
        members = "Ada and Grace"

    m = Bench(order=1)
    x = m.input(1.0, std=0.1, name="x")
    m.correlated([1.0, 2.0], cov=[[1.0, 0.0], [0.0, 1.0]], names=["a", "b"])
    assert ec.budget(x).lines[0].group == "x"
    with pytest.raises(ec.DuplicateNameError, match="'c0' is already used"):
        m.input(1.0, std=0.1, name="c0")
