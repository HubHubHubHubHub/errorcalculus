"""Version 0.3.1, layer 3 (G55): the scope of the TieWarning of a reading at a tie, written first.

The contract: the package never suppresses a diagnostic due to a public reading (density, log_density, diffusion,
drift, flux, gamma, local_bias, bias, inputs of the structures; apply and gamma of their operators; coefficients, apply,
gamma and gamma_via_bias of BiasOperator), and keeps the filters of warnings chosen by the user. A reading at a tie
gives a TieWarning under the filter "always" and raises it under "error", wherever it is called: at the level of the
user, in a callback of an integral (also a callable without a Python frame), decorated by the user, in a thread or a
task. The internal computations (integrals, checks, constructions) give none for the ties of their own nodes. No value
changes: values, errors, statuses and counts are those of the previous version (written below, or compared with the
same computation without the reading)."""

import ast
import asyncio
import functools
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import operator
import os
import subprocess
import sys
import threading
import types
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lm
from errorcalculus import structures as st

_SCALES = [0.01, 0.0025, 0.000625]
_one = lambda x: 1 + 0 * x                                                                   # noqa: E731
_one2 = lambda x, y: 1 + 0 * x + 0 * y                                                       # noqa: E731
_eye2 = lambda x, y: [[1 + 0 * x, 0 * x], [0 * y, 1 + 0 * y]]                               # noqa: E731
_jump = lambda t: t ** 5 + (0.00016 if t > 0 else 0.0)        # the search of an integral meets its tie at 0  # noqa
_FORM = dict(core="C1 functions", quadrature=4)
_SMOOTH_BOX = dict(support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain"))


@functools.lru_cache(maxsize=None)
def _reference(name):
    """The same integral without any reading, on a new structure, in this environment: the values of a computation
    whose callback reads are compared to the bit with it (no constant written here depends on the platform)."""
    U = st.uniform(-1.0, 1.0, gamma=1.0)
    f, nodes = {"energy": (lambda x: x, 4), "jump": (_jump, 12)}[name]
    return _fields(_silently(lambda: U.energy(f, nodes=nodes)))


def _ties(fn):
    """(result, the TieWarning given) of fn under the filter "always"."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = fn()
    return out, [w for w in rec if issubclass(w.category, ec.TieWarning)]


def _raises(fn):
    """Under the filter "error" of TieWarning, fn raises it (the filter of the user is kept)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.TieWarning)
        with pytest.raises(ec.TieWarning):
            fn()


def _strict(fn):
    """fn under the filter "error" of TieWarning (an internal computation completes)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.TieWarning)
        return fn()


def _silently(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _fields(r):
    return (r.value, r.error, r.status, r.evaluations)


def _key(x):
    """What is compared to the bit: the fields of an integral, the bytes of an array or a float, else the repr."""
    if isinstance(x, st.Integral):
        return _fields(x)
    if isinstance(x, (float, int, np.ndarray, np.floating)):
        a = np.asarray(x, dtype=float)
        return (a.shape, a.tobytes())
    if isinstance(x, tuple):
        return tuple(_key(t) for t in x)
    return repr(x)


def _corner():
    """Density 1 on ]0, 1[, Γ = max(x, ½): the drift at ½ reads a branch at a corner of Γ (0.5)."""
    return _silently(lambda: st.ErrorStructure.from_density(_one, lambda x: max(x, 0.5), support=(0.0, 1.0)))


def _corner_box():
    return _silently(lambda: st.ErrorStructure.from_density(
        _one2, lambda x, y: [[x * (1 - x) * max(x, 0.5), 0 * x], [0 * y, y * (1 - y)]], **_SMOOTH_BOX))


@pytest.fixture(scope="module")
def S():
    return _corner()


@pytest.fixture(scope="module")
def U():
    return st.uniform(-1.0, 1.0, gamma=1.0)


@pytest.fixture(scope="module")
def B():
    return _corner_box()


class _Reads:
    """A function of the user that makes a reading at a tie (S.drift(at=0.5) for a structure S, else read()), then
    returns f(*x); it counts its readings."""

    def __init__(self, read, f=lambda x: x, once=False):
        self.read = read if callable(read) else (lambda: read.drift(at=0.5))
        self.f, self.once, self.n = f, once, 0

    def __call__(self, *x):
        if not (self.once and self.n):
            self.n += 1
            self.read()
        return self.f(*x)


def _reports(T):
    """T.drift(at=0.5) at the level of the user: one TieWarning, the value 0.5; raised under "error"."""
    v, w = _ties(lambda: T.drift(at=0.5))
    assert len(w) == 1 and _key(v) == _key(np.array([0.5]))
    _raises(lambda: T.drift(at=0.5))


def _energy_reports(U, f):
    """U.energy(f, nodes=4), f reading at a tie at each call: one TieWarning per reading (6), the values of the
    previous version; raised under "error"."""
    r, w = _ties(lambda: U.energy(f, nodes=4))
    assert len(w) == getattr(f, "n", 6) == 6 and _fields(r) == _reference("energy")
    _raises(lambda: U.energy(f, nodes=4))


# --- 1. A decorator of the user shared by a reading and an integral ---------------------------------------------------
def _timed(f):
    @functools.wraps(f)
    def wrapper(*a, **k):
        return f(*a, **k)
    return wrapper


@pytest.fixture
def restore_methods():
    saved = {n: st.ErrorStructure.__dict__[n] for n in ("drift", "energy")}
    yield
    for n, f in saved.items():
        setattr(st.ErrorStructure, n, f)


def test_a_decorator_put_on_the_class_after_the_first_tie_keeps_the_reading(S, U, restore_methods):
    assert len(_ties(lambda: S.drift(at=0.5))[1]) == 1                    # a first tie met before the decoration
    for n in ("drift", "energy"):
        setattr(st.ErrorStructure, n, _timed(st.ErrorStructure.__dict__[n]))
    _reports(S)
    _energy_reports(U, _Reads(S))
    r, w = _ties(lambda: U.energy(_jump, nodes=12))                         # the decorated integral stays quiet
    assert not w and _fields(r) == _fields(_strict(lambda: U.energy(_jump, nodes=12))) == _reference("jump")


_BEFORE = r'''
import functools, json, sys, warnings
sys.path.insert(0, sys.argv[1])
import errorcalculus as ec
from errorcalculus import structures as st
def timed(f):
    @functools.wraps(f)
    def wrapper(*a, **k):
        return f(*a, **k)
    return wrapper
for n in ("drift", "energy"):
    setattr(st.ErrorStructure, n, timed(st.ErrorStructure.__dict__[n]))
def run(action):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter(action, ec.TieWarning)
        try:
            return float(S.drift(at=0.5)[0]), sum(issubclass(w.category, ec.TieWarning) for w in rec)
        except ec.TieWarning:
            return "raised", 0
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    S = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5), support=(0.0, 1.0))
print(json.dumps([run("always"), run("error")]))
'''


def test_a_decorator_put_on_the_class_before_the_first_tie_keeps_the_reading():
    """In a fresh interpreter, drift and energy wrapped by the same decorator before any tie (before: 0, silent)."""
    src = os.path.dirname(os.path.dirname(os.path.abspath(ec.__file__)))
    run = subprocess.run([sys.executable, "-B", "-c", _BEFORE, src], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads(run.stdout.strip().splitlines()[-1]) == [[0.5, 1], ["raised", 0]]


def test_a_decorator_shared_by_a_subclass_keeps_the_reading(U):
    class Timed(st.ErrorStructure):
        __slots__ = ()
        drift = _timed(st.ErrorStructure.drift)
        energy = _timed(st.ErrorStructure.energy)

    T = _corner()
    object.__setattr__(T, "__class__", Timed)
    _reports(T)
    _energy_reports(U, _Reads(T))
    assert not _ties(lambda: T.energy(lambda x: x, nodes=4))[1]


# --- 2. A callback without a Python frame (functools.partial, a property whose getter is operator.methodcaller) -------
def _holder(S):
    class H:
        drift = S.drift
        local_bias = S.local_bias
        tied = property(operator.methodcaller("drift", at=0.5))                    # h.tied = S.drift(at=0.5)
        lb = property(operator.methodcaller("local_bias", operator.pos, at=0.5))   # h.lb = S.local_bias(pos, at=0.5)
    return H()


def test_a_callback_without_a_frame_reports_as_the_lambda(S, U):
    """partial(getattr, h, "tied"): the scenario of the arbitration; energy refuses its array after the first call
    (as in the previous version), the reading made there reports as with the equivalent lambda (before: 0 against 1)."""
    h = _holder(S)
    callbacks = (functools.partial(getattr, h, "tied"), lambda x: getattr(h, "tied", x))
    counts = []
    for cb in callbacks:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            with pytest.raises(ec.InputError, match="must return a scalar"):
                U.energy(cb, nodes=4)
        counts.append(sum(issubclass(w.category, ec.TieWarning) for w in rec))
    assert counts == [1, 1]                                                         # before: [0, 1]
    for cb in callbacks:
        _raises(lambda cb=cb: U.energy(cb, nodes=4))


def test_a_callback_without_a_frame_that_returns_a_number_reports_at_each_call(S, U):
    h = _holder(S)
    callbacks = (functools.partial(getattr, h, "lb"), lambda x: getattr(h, "lb", x))
    out = []
    for cb in callbacks:
        r, w = _ties(lambda cb=cb: U.energy(cb, nodes=4))
        out.append((len(w), _fields(r)))
    assert out == [(6, (0.0, 0.0, "checked", 6))] * 2                                  # before: 0 for the partial
    for cb in callbacks:
        _raises(lambda cb=cb: U.energy(cb, nodes=4))


# --- 3. The place of the warning: the line of the user ----------------------------------------------------------------
def _here(path):
    return os.path.normcase(os.path.realpath(path))


def test_the_tie_warning_points_at_the_line_of_the_user(S, U):
    read = lambda: S.drift(at=0.5)                                                     # noqa: E731
    _, w = _ties(read)
    assert [(_here(x.filename), x.lineno) for x in w] == [(_here(__file__), read.__code__.co_firstlineno)]

    def inner(x):
        return x + float(S.drift(at=0.5)[0]) * 0.0

    _, w = _ties(lambda: U.energy(inner, nodes=4))
    assert len(w) == 6 and {(_here(x.filename), x.lineno) for x in w} == {(_here(__file__),
                                                                            inner.__code__.co_firstlineno + 1)}


# --- 4. The probes of an energy by sampling (no filter of the package around the user's function) ---------------------
def test_readings_in_the_probes_of_a_sampled_energy_report(S):
    V = st.uniform(0.0, 1.0, gamma=1.0)
    reads = []

    def f(x):
        if x < 1e-10:                                       # only the probes near the end 0 go there (before: 63)
            reads.append(float(S.drift(at=0.5)[0]))
        return x ** 0.5

    ref = _silently(lambda: V.energy(lambda x: x ** 0.5, method="sampling", budget=400, seed=1))
    r, w = _ties(lambda: V.energy(f, method="sampling", budget=400, seed=1))
    assert len(reads) > 0 and len(w) == len(reads)                                         # before: 0 for 63
    assert _fields(r) == _fields(ref) and (r.status, r.evaluations) == ("sampled", 400)
    assert (r.value, r.error) == pytest.approx((0.7919257647342169, 0.13961119254886165), rel=1e-12)
    _raises(lambda: V.energy(f, method="sampling", budget=400, seed=1))


# --- 5. A TieWarning raised under "error" in a vectorised branch is not swallowed by the fallback point by point ------
def _vec(f):
    """f, with a TieWarning of its own in its vectorised branch only (an array argument)."""
    def g(*x):
        if np.ndim(x[0]):
            warnings.warn("a tie in the vectorised branch", ec.TieWarning)
        return f(*x)
    return g


@pytest.fixture(scope="module")
def vec():
    return types.SimpleNamespace(
        S1=_silently(lambda: st.ErrorStructure.from_density(_vec(_one), _vec(_one), support=(0.0, 1.0))),
        B2=_silently(lambda: st.ErrorStructure.from_density(_vec(_one2), _vec(_eye2), support=((0, 1), (0, 1)))))


_DENSITY2 = lambda: st.ErrorStructure.from_density(_one2, _eye2, support=((0, 1), (0, 1))).density(at=(.25, .5))  # noqa


_VECTORISED = {   # name: (the computation, its value in the previous version, or the same computation on functions
                 # without the warning, run here); the path of the fallback in brackets. Such a reference sees a
                 # difference between the two paths, not an error of the arithmetic they share. A value normalised by
                 # a quadrature in dimension 2 is not written: it is 1.0 under NumPy 2.4 and 1 + 1 or 2 ulp under
                 # NumPy 2.2 on x86 (the order of its sums).
    "from_density_dim1 [_densities._evaluate]": (
        lambda v: st.ErrorStructure.from_density(_vec(_one), _one, support=(0.0, 1.0)).density(at=0.25), 1.0),
    "density_dim1 [_densities._evaluate]": (lambda v: v.S1.density(at=0.25), 1.0),
    "log_density_dim1 [_densities._evaluate]": (lambda v: v.S1.log_density(at=0.25), 0.0),
    "diffusion_dim1 [_densities._evaluate]": (lambda v: v.S1.diffusion(at=0.25), np.array([[1.0]])),
    "energy_dim1 [_densities._evaluate]": (
        lambda v: v.S1.energy(lambda x: x, nodes=4),
        lambda: st.ErrorStructure.from_density(_one, _one, support=(0.0, 1.0)).energy(lambda x: x, nodes=4)),
    "from_density_dim2_density [_eval_points]": (
        lambda v: st.ErrorStructure.from_density(_vec(_one2), _eye2, support=((0, 1), (0, 1))).density(at=(.25, .5)),
        _DENSITY2),
    "from_density_dim2_gamma [_eval_matrices]": (
        lambda v: st.ErrorStructure.from_density(_one2, _vec(_eye2), support=((0, 1), (0, 1))).density(at=(.25, .5)),
        _DENSITY2),
    "density_dim2 [_eval_points]": (lambda v: v.B2.density(at=(0.25, 0.5)), _DENSITY2),
    "log_density_dim2 [_eval_points]": (
        lambda v: v.B2.log_density(at=(0.25, 0.5)),
        lambda: st.ErrorStructure.from_density(_one2, _eye2, support=((0, 1), (0, 1))).log_density(at=(0.25, 0.5))),
    "diffusion_dim2 [_eval_matrices]": (lambda v: v.B2.diffusion(at=(0.25, 0.5)), np.eye(2)),
    "gamma_dim2 [_eval_matrices]": (lambda v: v.B2.gamma(lambda x, y: x, at=(0.25, 0.5)), 1.0),
    "hamza_report [_eval_points]": (
        lambda v: st.hamza_report(_vec(_one), _one, support=(-1, 1), grid=(-0.5, -0.25, 0.25, 0.5)).points, ()),
    "Measure.density in a form [_eval_points]": (
        lambda v: st.FormEvaluation(st.Measure.density(_vec(_one), (0, 1)), lambda u, w, x: u.grad(x) * w.grad(x),
                                    **_FORM).energy(lambda x: x),
        lambda: st.FormEvaluation(st.Measure.density(_one, (0, 1)), lambda u, w, x: u.grad(x) * w.grad(x),
                                  **_FORM).energy(lambda x: x)),
    "values of a form [_eval_points]": (
        lambda v: st.FormEvaluation(st.Measure.atoms([0.0, 0.5], [0.5, 0.5]), lambda u, w, x: u(x) * w(x),
                                    **_FORM).energy(_vec(_one)),
        lambda: st.FormEvaluation(st.Measure.atoms([0.0, 0.5], [0.5, 0.5]), lambda u, w, x: u(x) * w(x),
                                  **_FORM).energy(_one)),
}


@pytest.mark.parametrize("name", list(_VECTORISED))
def test_a_tie_warning_of_a_vectorised_branch_propagates_under_error(vec, name):
    """The previous version swallows the exception (except Exception) and computes point by point: no exception."""
    run, ref = _VECTORISED[name]
    out, w = _ties(lambda: run(vec))
    assert len(w) >= 1
    if callable(ref):                 # the same computation on functions without the warning, in this environment
        ref = _strict(ref)
        ref = _fields(ref) if isinstance(ref, st.Integral) else ref
    assert (_fields(out) == ref) if isinstance(out, st.Integral) else (_key(out) == _key(ref))
    _raises(lambda: run(vec))


# --- 6. A reading in the callback of each quiet method that takes a callable ------------------------------------------
_QUIET = {   # name: (a function of the user without reading, the quiet computation on a callable g)
    "energy": (lambda x: x, lambda U, g: U.energy(g, nodes=4)),
    "domain": (lambda x: x, lambda U, g: U.domain(g)),
    "check_generator": (lambda x: x, lambda U, g: U.check_generator(g, lambda x: x * x)),
    "check_drift": (lambda x: 0 * x, lambda U, g: U.check_drift(g)),
    "product.energy": (lambda x, y: x + y, lambda U, g: st.product(U, st.ornstein_uhlenbeck()).energy(g, nodes=4)),
    "image.energy": (lambda y: y, lambda U, g: U.image(lambda x: x + 2, inverse=lambda y: y - 2).energy(g, nodes=4)),
    "box.energy": (lambda x, y: x, lambda U, g: _silently(lambda: st.ErrorStructure.from_density(
        _one2, lambda x, y: [[x * (1 - x), 0 * x], [0 * y, y * (1 - y)]], **_SMOOTH_BOX)).energy(g)),
    "FormEvaluation.energy": (lambda x: x, lambda U, g: st.FormEvaluation(
        st.Measure.atoms([0.0], [1.0]), lambda u, v, x: u.grad(x) * v.grad(x), **_FORM).energy(g)),
    "hamza_report": (_one, lambda U, g: st.hamza_report(g, _one, support=(-1, 1), grid=(-0.5, -0.25, 0.25, 0.5))),
}


@pytest.mark.parametrize("name", list(_QUIET))
def test_a_reading_in_the_callback_of_a_quiet_method_reports_each_time(S, U, name):
    f, run = _QUIET[name]
    once = name == "box.energy"                                         # 1768 calls: one reading is enough
    ref = run(U, f)
    cb = _Reads(S, f, once=once)
    out, w = _ties(lambda: run(U, cb))
    assert cb.n >= 1 and len(w) == cb.n and _key(out) == _key(ref)
    _raises(lambda: run(U, _Reads(S, f, once=once)))


# --- 7. The modules of the package replaced, run in, reloaded ---------------------------------------
@pytest.fixture
def restore_modules():
    """sys.modules, sys.meta_path and the globals of every module of the package, as before the test."""
    mods = {k: m for k, m in sys.modules.items() if k == "errorcalculus" or k.startswith("errorcalculus.")}
    spaces = {k: dict(vars(m)) for k, m in mods.items()}
    meta = list(sys.meta_path)
    yield
    sys.meta_path[:] = meta
    for k in [k for k in sys.modules if (k == "errorcalculus" or k.startswith("errorcalculus.")) and k not in mods]:
        del sys.modules[k]
    sys.modules.update(mods)
    for k, m in mods.items():
        space = vars(m)
        space.clear()
        space.update(spaces[k])


def _emergence(germ):
    return lm.emergence(lambda x: x[0], germ, at=(0.5, 0.25), nodes=4, scales=_SCALES)


def test_a1_a_module_removed_then_imported_again_leaves_the_germ_quiet(B, restore_modules):
    germ = B.germ(extend=True)
    ref, w = _ties(lambda: _emergence(germ))
    assert not w
    del sys.modules["errorcalculus.structures"]
    importlib.import_module("errorcalculus.structures")
    out, w = _ties(lambda: _emergence(germ))
    assert len(w) == 0 and repr(out) == repr(ref)                                             # before: 52
    assert repr(_strict(lambda: _emergence(germ))) == repr(ref)


def test_a2_a_callback_run_in_the_globals_of_the_package_reports(S, U, restore_modules):
    space = vars(st)
    space["_s24_S"] = S
    exec(compile("def _s24_inner(x):\n    return x + float(_s24_S.drift(at=0.5)[0]) * 0.0\n", "<user>", "exec"), space)
    _energy_reports(U, space["_s24_inner"])                                                  # before: 0


class _EditedLimits(importlib.machinery.SourceFileLoader):
    """The source of limits with one more line in the docstring of emergence (an edit, then a reload); no bytecode."""

    def get_code(self, fullname):
        with open(self.path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), self.path)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "emergence":
                node.body[0].value.value += "\nEdited."
        return compile(tree, self.path, "exec")


class _EditedFinder(importlib.abc.MetaPathFinder):
    def __init__(self, path):
        self.path = path

    def find_spec(self, fullname, path=None, target=None):
        if fullname == "errorcalculus.limits":
            return importlib.util.spec_from_file_location(fullname, self.path,
                                                          loader=_EditedLimits(fullname, self.path))
        return None


def test_b1_a_module_edited_and_reloaded_leaves_a_new_germ_quiet(S, B, restore_modules):
    assert len(_ties(lambda: S.drift(at=0.5))[1]) == 1                                     # a first tie, before
    ref, w = _ties(lambda: _emergence(B.germ(extend=True)))
    assert not w
    sys.meta_path.insert(0, _EditedFinder(lm.__file__))
    importlib.reload(lm)
    assert lm.emergence.__doc__.endswith("Edited.")
    out, w = _ties(lambda: _emergence(B.germ(extend=True)))
    assert len(w) == 0 and repr(out) == repr(ref)                                             # before: 52
    assert repr(_strict(lambda: _emergence(B.germ(extend=True)))) == repr(ref)


# --- 8. The cases of the reviews 4 to 9 -------------------------------------------------------------------------------
def _translated(order):
    phi = (lambda x: 2 + x + max(x, 0.0)) if order else (lambda x: 2 + x + max(0.0, x))
    return st.ornstein_uhlenbeck().image(phi, inverse=lambda y: (y - 2) / 2 if y > 2 else y - 2)


def _moved(B):
    return B.bias_operator().transport(lambda x, y: (x + 2, y), inverse=lambda u, v: (u - 2, v))


_READINGS = {   # name: (the reading, its value in the previous version)
    "product drift": (lambda S, B: st.product(S, st.ornstein_uhlenbeck()).drift(at=(0.5, 0.25)),
                      np.array([0.5, -0.125])),
    "product local_bias": (lambda S, B: st.product(S, st.ornstein_uhlenbeck()).local_bias(lambda x, y: x,
                                                                                            at=(0.5, 0.25)), 0.5),
    "translated image, max(x, 0)": (lambda S, B: _translated(True).diffusion(at=2.0), np.array([[4.0]])),
    "translated image, max(0, x)": (lambda S, B: _translated(False).diffusion(at=2.0), np.array([[1.0]])),
    "operator coefficients": (lambda S, B: B.bias_operator().coefficients(at=(0.5, 0.25))[0], np.array([0.125, 0.25])),
    "operator apply": (lambda S, B: B.bias_operator().apply(lambda x, y: x, at=(0.5, 0.25)), 0.125),
    "operator gamma_via_bias": (lambda S, B: B.bias_operator().gamma_via_bias(lambda x, y: x, at=(0.5, 0.25)),
                                pytest.approx(0.125, abs=1e-15)),       # 1/8, up to the rounding of a difference
    "transported operator apply": (lambda S, B: _moved(B).apply(lambda u, v: u, at=(2.5, 0.25)), 0.125),
    "germ outside a method": (lambda S, B: S.germ(extend=True).perturb(0.5, 0.0, 0.1), 0.55),
    "point as an iterator": (lambda S, B: B.drift(at=iter([0.5, 0.25])), np.array([0.125, 0.25])),
}


@pytest.mark.parametrize("name", list(_READINGS))
def test_reviews_4_to_9_readings_report(S, B, name):
    run, ref = _READINGS[name]
    out, w = _ties(lambda: run(S, B))
    assert len(w) >= 1
    assert (out == ref) if isinstance(ref, type(pytest.approx(0.0))) else (_key(out) == _key(ref))
    _raises(lambda: run(S, B))


@pytest.mark.parametrize("name", ["coefficients", "apply", "gamma_via_bias", "transported apply"])
def test_reviews_4_to_9_an_operator_read_in_an_integral_reports(B, U, name):
    op = B.bias_operator()
    read = {"coefficients": lambda: op.coefficients(at=(0.5, 0.25)),
            "apply": lambda: op.apply(lambda x, y: x, at=(0.5, 0.25)),
            "gamma_via_bias": lambda: op.gamma_via_bias(lambda x, y: x, at=(0.5, 0.25)),
            "transported apply": lambda: _moved(B).apply(lambda u, v: u, at=(2.5, 0.25))}[name]
    _energy_reports(U, _Reads(read))


def test_reviews_4_to_9_internal_computations_are_quiet(S, B, U):
    """A germ inside weak_limits, emergence, check_germ; an energy inside a reading at the same point; the checks of
    the sides of a box (_side_check); a form; the search of hamza_report; Measure.density on a germ: 0 TieWarning,
    complete under "error", values of the previous version."""
    GB = B.germ(extend=True)
    law = lm.Law.discrete(np.array([0.5, 0.25])[:, None], weights=[1])
    sinus = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])
    box = _silently(lambda: st.ErrorStructure.from_density(
        _one2, lambda x, y: [[x * (1 - x), 0 * x], [0 * y, y * (1 - y)]], **_SMOOTH_BOX))
    fbox = lambda x, y: max(sinus(x), 0.0) + 0 * y                                        # noqa: E731
    smooth = lambda x: (lambda s: s if s >= 0 else s)(sinus(x))                           # noqa: E731
    form = st.FormEvaluation(st.Measure.atoms([0.0], [1.0]), lambda u, v, x: u.grad(x) * v.grad(x), **_FORM)
    G = S.germ(extend=True)
    runs = {
        "weak_limits": lambda: lm.weak_limits(lambda x: x[0], lambda x: x[0], GB, law=law, nodes=4, scales=_SCALES),
        "emergence": lambda: _emergence(GB),
        "check_germ": lambda: lm.check_germ(GB, at=(0.5, 0.25), nodes=4, scales=_SCALES),
        "energy in a reading": lambda: U.gamma(lambda x: x + U.energy(_jump, nodes=12).value, at=0.0),
        "_side_check": lambda: box.bias(fbox, at=(0.25, 0.25), assume_in_domain=True),
        "form": lambda: form.energy(smooth),
        "hamza_report": lambda: st.hamza_report(_one, lambda x: 1 + max(x, -x), support=(-1, 1),
                                                grid=(-0.5, -0.25, 0.25, 0.5)),
        "Measure.density": lambda: st.Measure.density(_one, (-1, 1), path=lambda t: G.perturb(0.5 + 0 * t, 0 * t,
                                                                                              0.1)),
    }
    for name, run in runs.items():
        out, w = _ties(run)
        assert not w, name
        assert repr(_strict(run)) == repr(out), name
    assert _ties(runs["energy in a reading"])[0] == 1.0
    assert _ties(runs["_side_check"])[0] == _ties(lambda: box.local_bias(fbox, at=(0.25, 0.25)))[0]
    assert (_ties(runs["form"])[0].value, _ties(runs["form"])[0].evaluations) == (0.5, 4)
    assert _ties(runs["hamza_report"])[0].points == ()


_PKG = os.path.dirname(os.path.abspath(st.__file__))


@pytest.mark.parametrize("module, filename, registered", [
    ("application", "<string>", False),
    ("errorcalculus_user", os.path.join(_PKG + "_user", "mine.py"), False),
    ("errorcalculus_user", os.path.join(_PKG + "_user", "mine.py"), True),
    ("errorcalculus.plugin", os.path.join(_PKG, "plugin.py"), True),
    ("application", os.path.join(_PKG, "extensions", "mine.py"), False),
])
def test_reviews_4_to_9_a_reading_of_a_module_of_the_user_reports(S, U, monkeypatch, module, filename, registered):
    space = {"__name__": module, "S": S}
    if registered:                                                       # a real module, in sys.modules
        mod = types.ModuleType(module)
        space = vars(mod)
        space["S"] = S
        monkeypatch.setitem(sys.modules, module, mod)
    exec(compile("def inner(x):\n    return x + float(S.drift(at=0.5)[0]) * 0.0\n", filename, "exec"), space)
    _energy_reports(U, space["inner"])


# --- 9. Reentrances ---------------------------------------------------------------------------------------------------
def test_reading_then_integral_then_reading(S, U):
    cb = _Reads(S)
    r, w = _ties(lambda: U.gamma(lambda x: x + U.energy(cb, nodes=4).value, at=0.25))
    assert cb.n >= 6 and len(w) == cb.n and r == 1.0
    _raises(lambda: U.gamma(lambda x: x + U.energy(_Reads(S), nodes=4).value, at=0.25))


def test_integral_then_reading_then_integral(S, U):
    """The middle reading (local_bias at the corner) reports once per call; the integral inside it is quiet."""
    _energy_reports(U, _Reads(lambda: S.local_bias(lambda t: t + U.energy(_jump, nodes=12).value, at=0.5)))


@pytest.mark.parametrize("before", ["energy", "domain"])
def test_readings_after_an_integral_or_a_domain_on_the_same_structure(before):
    T = _corner()
    _ties({"energy": lambda: T.energy(lambda x: x, nodes=5), "domain": lambda: T.domain(lambda x: x)}[before])
    _reports(T)
    _reports(T)


# --- 10. Interactions: exceptions, threads, asyncio, generators, caches -----------------------------------------------
@pytest.mark.parametrize("exc", [ValueError, KeyboardInterrupt])
def test_an_exception_in_a_callback_leaves_the_readings_reporting(S, U, exc):
    def boom(x):
        S.drift(at=0.5)
        raise exc("stop")

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(exc):
            U.energy(boom, nodes=4)
    assert sum(issubclass(w.category, ec.TieWarning) for w in rec) == 1
    _reports(S)
    _energy_reports(U, _Reads(S))
    r, w = _ties(lambda: U.energy(_jump, nodes=12))
    assert not w and _fields(r) == _reference("jump")


def _read(S, caught):
    """S.drift(at=0.5); its TieWarning raised under "error" is kept in caught (a thread, a task: its caller)."""
    try:
        S.drift(at=0.5)
    except ec.TieWarning as e:
        caught.append(e)


def _in_a_thread(S, caught):
    def f(x):
        t = threading.Thread(target=_read, args=(S, caught))
        t.start()
        t.join()
        return x
    return f


def _in_a_task(S, caught):
    async def read():
        return float(S.drift(at=0.5)[0])
    return lambda x: x + asyncio.run(read()) * 0.0                 # a task created in the callback copies its context


def _in_a_generator(S, caught):
    g = (float(S.drift(at=0.5)[0]) for _ in range(1000))
    return lambda x: x + next(g) * 0.0


@pytest.mark.parametrize("hand", [_in_a_thread, _in_a_task, _in_a_generator])
def test_a_reading_handed_on_by_a_callback_reports(S, U, hand):
    caught = []
    r, w = _ties(lambda: U.energy(hand(S, caught), nodes=4))
    assert len(w) == 6 and not caught and _fields(r) == _reference("energy")
    if hand is _in_a_thread:                                       # the exception stops in the thread that reads
        r = _strict(lambda: U.energy(hand(S, caught), nodes=4))
        assert len(caught) == 6 and _fields(r) == _reference("energy")
    else:
        _raises(lambda: U.energy(hand(S, caught), nodes=4))


def test_two_threads_a_reading_and_an_integral_each_keep_their_scope(S, U):
    caught, results = [], []

    def reader(barrier):
        barrier.wait()
        for _ in range(30):
            _read(S, caught)

    def integrator(barrier):
        barrier.wait()
        results.extend(U.energy(_jump, nodes=12) for _ in range(4))

    def run():
        barrier, old = threading.Barrier(2), sys.getswitchinterval()
        sys.setswitchinterval(1e-5)
        try:
            threads = [threading.Thread(target=t, args=(barrier,)) for t in (reader, integrator)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            sys.setswitchinterval(old)

    _, w = _ties(run)
    assert len(w) == 30 and not caught and [_fields(r) for r in results] == [_reference("jump")] * 4
    results.clear()
    _strict(run)
    assert len(caught) == 30 and [_fields(r) for r in results] == [_reference("jump")] * 4


def test_two_asyncio_tasks_a_reading_and_an_integral_interleaved(S, U):
    caught = []

    async def reader():
        for _ in range(5):
            _read(S, caught)
            await asyncio.sleep(0)

    async def integrator():
        out = []
        for _ in range(5):
            out.append(U.energy(_jump, nodes=12))
            await asyncio.sleep(0)
        return out

    async def both():
        return (await asyncio.gather(reader(), integrator()))[1]

    out, w = _ties(lambda: asyncio.run(both()))
    assert len(w) == 5 and not caught and [_fields(r) for r in out] == [_reference("jump")] * 5
    out = _strict(lambda: asyncio.run(both()))
    assert len(caught) == 5 and [_fields(r) for r in out] == [_reference("jump")] * 5


_TWICE = {
    "drift": (lambda S, B: S.drift(at=0.5), np.array([0.5])),
    "local_bias": (lambda S, B: S.local_bias(lambda x: x, at=0.5), 0.5),
    "box drift": (lambda S, B: B.drift(at=(0.5, 0.25)), np.array([0.125, 0.25])),
    "product drift": (lambda S, B: st.product(S, st.ornstein_uhlenbeck()).drift(at=(0.5, 0.25)),
                      np.array([0.5, -0.125])),
}


@pytest.mark.parametrize("name", list(_TWICE))
def test_the_same_reading_twice_reports_twice_cold_and_warm(name):
    run, ref = _TWICE[name]
    S, B = _corner(), _corner_box()                                                  # cold caches
    for _ in range(2):
        v, w = _ties(lambda: run(S, B))
        assert len(w) >= 1 and _key(v) == _key(ref)
        _raises(lambda: run(S, B))


# --- 11. Subclasses of the user: a method that calls a reading of the package; an overridden reading ------------------
def test_a_public_method_of_a_subclass_that_calls_the_reading_reports_in_a_callback(U):
    class Mine(st.ErrorStructure):
        __slots__ = ()

        def my_drift(self, *, at):
            return super().drift(at=at)

    T = _corner()
    object.__setattr__(T, "__class__", Mine)
    assert len(_ties(lambda: T.my_drift(at=0.5))[1]) == 1
    _energy_reports(U, _Reads(lambda: T.my_drift(at=0.5)))


def test_an_image_calls_the_reading_its_source_overrides():
    """The package does not short-circuit an override: the image of a structure whose diffusion is overridden by the
    user calls that override; the value is that of the previous version."""
    calls = [0]

    class Over(st.ErrorStructure):
        __slots__ = ()

        def diffusion(self, *, at):
            calls[0] += 1
            return super().diffusion(at=at)

    T = _corner()
    object.__setattr__(T, "__class__", Over)
    ref = _corner().image(lambda x: 2 * x, inverse=lambda y: y / 2).diffusion(at=1.0)
    out = T.image(lambda x: 2 * x, inverse=lambda y: y / 2).diffusion(at=1.0)
    assert calls[0] > 0 and _key(out) == _key(ref) == _key(np.array([[2.0]]))


def _coefficients(drift, diffusion):
    return lambda *, at: (np.array([drift]), np.array([[diffusion]]))


def test_an_override_of_the_coefficients_on_the_instance_is_called():
    """An attribute set on the instance is what an ordinary call resolves: the operator uses it, as before."""
    op = ec.BiasOperator(drift=[0.0], diffusion=[[1.0]], dimension=1)
    op.coefficients = _coefficients(3.0, 2.0)
    same = ec.BiasOperator(drift=[3.0], diffusion=[[2.0]], dimension=1)
    for name in ("apply", "gamma", "gamma_via_bias"):
        assert _key(getattr(op, name)(lambda x: x, at=[0.0])) == _key(getattr(same, name)(lambda x: x, at=[0.0]))
    assert _key(op.apply(lambda x: x, at=[0.0])) == _key(3.0)


def test_an_override_resolved_by_getattribute_is_called():
    class Mine(ec.BiasOperator):
        def __getattribute__(self, name):
            if name == "coefficients":
                return _coefficients(4.0, 9.0)
            return super().__getattribute__(name)

    op = Mine(drift=[0.0], diffusion=[[1.0]], dimension=1)
    same = ec.BiasOperator(drift=[4.0], diffusion=[[9.0]], dimension=1)
    for name in ("apply", "gamma", "gamma_via_bias"):
        assert _key(getattr(op, name)(lambda x: x, at=[0.0])) == _key(getattr(same, name)(lambda x: x, at=[0.0]))


def test_a_reading_given_another_name_runs_its_own_computation_inside_the_package():
    """A subclass that names `density` the log-density of the package: a product of it reads the log-density, as an
    ordinary call of `density` does."""
    class Renamed(st.ErrorStructure):
        __slots__ = ()
        density = st.ErrorStructure.log_density

    s = st.uniform(-1.0, 1.0, gamma=1.0)
    object.__setattr__(s, "__class__", Renamed)
    direct = s.density(at=0.25)
    assert _key(direct) == _key(st.uniform(-1.0, 1.0, gamma=1.0).log_density(at=0.25))           # log(1/2)
    assert float(st.product(s).density(at=(0.25,))) == float(direct)                  # before the correction: 0.5


def test_the_name_of_a_reading_does_not_choose_its_computation():
    """The metadata `__name__` of a reading can be changed without changing what it runs: the package runs the reading
    itself, not a computation chosen by its name."""
    fn = st.ErrorStructure.density
    saved = fn.__name__
    try:
        fn.__name__ = "log_density"
        s = st.uniform(-1.0, 1.0, gamma=1.0)
        assert float(st.product(s).density(at=(0.25,))) == float(s.density(at=0.25)) == 0.5
    finally:
        fn.__name__ = saved


def test_a_reading_called_by_the_package_keeps_the_defaults_of_its_entry():
    """A subclass that redefines only the private computation with other defaults: the image passes through the public
    reading of its source, with the defaults that reading gives (as an ordinary call), not those of the computation."""
    class PrivateDefaults(st.OrnsteinUhlenbeck):
        __slots__ = ()

        def _bias_impl(self, f, *, at, kinks=(), assume_in_domain=True):
            return 99.0 if assume_in_domain else 17.0

    source = st.ornstein_uhlenbeck()
    object.__setattr__(source, "__class__", PrivateDefaults)
    image = source.image(abs, branches=(lambda y: y, lambda y: -y), support=(0, math.inf))
    assert source.bias(abs, at=0.25) == 17.0
    assert image.bias(lambda y: y, at=0.25) == 17.0                                 # before the correction: 99


def test_the_mark_of_a_call_does_not_outlive_it(S):
    """A reading called by the package that refuses its arguments before its block: the mark is taken back, and the
    next block sets its own state."""
    from errorcalculus import _scope
    with pytest.raises(TypeError):
        _scope.call(S, "drift", wrong=1)
    assert _scope._PASS.get() is False
    with _scope.quiet():
        assert _scope.is_quiet()
        with _scope.reading():
            assert not _scope.is_quiet()


def test_a_reading_in_a_printer_of_the_user_propagates_out_of_a_formula(S):
    """A SymPy function of the user whose printer reads at a tie: Formula.holds prints its condition for its message;
    under "error" the TieWarning propagates (as when the user prints it), instead of being caught there."""
    sp = pytest.importorskip("sympy")
    from errorcalculus.symbolic import Formula

    class Printed(sp.Function):
        def _sympystr(self, printer):
            S.drift(at=0.5)
            return "f(x)"

    x = sp.Symbol("x", real=True)
    formula = Formula(1, conditions=(sp.Gt(Printed(x), 0, evaluate=False),))
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with pytest.raises(ec.DomainError):
            formula.holds(x=0)
    assert sum(issubclass(w.category, ec.TieWarning) for w in rec) == 1
    _raises(lambda: formula.holds(x=0))
    _raises(lambda: str(Printed(x)))
