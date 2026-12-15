"""Version 0.3.1, layer 3 (G55): the inventory of the scope of TieWarning, blocking in the suite.

Every public method of layer 3 declares what it is: a reading at a point reports a tie met by its own evaluations
(``with _scope.reading()``), an integral, a check, a search or a construction does not report the ties met at its nodes
(``with _scope.quiet()``), and the rest (descriptions, results, germs, laws) declares nothing and inherits the state of
its caller. This file checks that the classification is complete and that the code follows it:

1. the public surface, found independently of the manifest (exports, inherited methods, properties, class methods, the
   classes that the public functions return), is exactly the surface of the manifest;
2. the syntax: each entry classified reading or quiet is one ``with`` block of the right kind around a call of its
   private twin; no ``yield`` or ``await`` inside a block; no call of a public reading inside the package, with or
   without ``at=``, except on the receivers listed (internal laws), each of which is used;
3. sentinels: each reading that can meet a tie reports it in a quiet context (inside the user's function of an
   integral, and under the quiet block itself); each quiet entry is silent on the ties of its nodes;
4. mutations: removing the block of each entry makes a sentinel fail, except the equivalent mutations listed with
   their reason (checked on inputs with a tie at every point: the entry without its block reports nothing either);
5. reloads: the state survives a reload of its module, and objects built before a reload keep their scope.
No value changes."""

import ast
import contextlib
import inspect
import math
import os
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import _scope
from errorcalculus import limits as lm
from errorcalculus import operators as op
from errorcalculus import structures as st
from errorcalculus import _diagnostics as dg

R, Q, N = "reading", "quiet", "neutral"
MODULES = ("errorcalculus.structures", "errorcalculus.limits", "errorcalculus.operators", "errorcalculus._diagnostics")
_PKG = os.path.dirname(os.path.abspath(st.__file__))


# ---------------------------------------------------------------------------------------------------------------------
# 1. Independent discovery of the public surface
# ---------------------------------------------------------------------------------------------------------------------
def _ours(obj) -> bool:
    return getattr(obj, "__module__", None) in MODULES


def _names(cls) -> set:
    names = {n for n in dir(cls) if not n.startswith("_")}
    for n in ("__init__", "__call__"):
        if any(n in vars(k) for k in cls.__mro__ if _ours(k)):
            names.add(n)
    return names


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _corner():
    """Density 1 on ]0, 1[, Γ = max(x, ½): a corner of Γ at ½ (its drift reads a branch at a tie there)."""
    return _quiet(lambda: st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5),
                                                         support=(0.0, 1.0)))


def _box(gamma=lambda x: 1.0):
    return _quiet(lambda: st.ErrorStructure.from_density(
        lambda x, y: 1 + 0 * x + 0 * y, lambda x, y: [[x * (1 - x) * gamma(x), 0 * x], [0 * y, y * (1 - y)]],
        support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain")))


REFUSED = []          # the objects that a builder below could not make (the test of the surface requires none)


def built_objects() -> list:
    """Objects returned by the public functions and methods (their classes are part of the surface)."""
    S, OU, U, B = _corner(), st.ornstein_uhlenbeck(), st.uniform(-1.0, 1.0, gamma=1.0), _box()
    bop = ec.BiasOperator(drift=[0.0], diffusion=[[1.0]], dimension=1)
    meas = st.Measure.atoms([0.0], [1.0])
    form = st.FormEvaluation(meas, lambda u, v, x: u.grad(x) * v.grad(x), core="C1 functions", quadrature=4)
    g = lm.additive(std=1.0)
    em = lm.emergence(lambda x: x ** 2, g, at=0.5, nodes=8)
    builders = [
        lambda: S, lambda: OU, lambda: U, lambda: B, lambda: st.product(S, OU),
        lambda: OU.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2), lambda: st.jacobi(1.0, 1.0),
        lambda: st.lognormal(s0=1.0, sigma=0.2, r=0.0, t=1.0), lambda: st.multiplicative("exponential", alpha=1.0),
        lambda: S.scaled(2.0), lambda: OU.bias_operator(), lambda: B.bias_operator(), lambda: bop,
        lambda: bop.transport(lambda x: (x + 1,), inverse=lambda y: (y - 1,)), lambda: OU.germ(),
        lambda: S.germ(extend=True), lambda: B.germ(extend=True), lambda: S.points_function(lambda x: x),
        lambda: S.law, lambda: OU.image(lambda x: 2 * x + 1, inverse=lambda y: (y - 1) / 2).law,
        lambda: st.product(OU, OU).law, lambda: U.energy(lambda x: x, nodes=8), lambda: U.domain(lambda x: x),
        lambda: U.check_generator(lambda x: x, lambda x: x), lambda: U.check_drift(lambda x: -0.0 * x),
        lambda: S.assumptions["normalized"], lambda: OU.inputs(ec.Model(order=2), at=0.25),
        lambda: OU.semigroup(lambda x: x, tau=0.5, at=0.25),
        lambda: st.hamza_report(lambda x: 1 + 0 * x, lambda x: 1 + 0 * x, support=(-1, 1),
                                grid=(-0.5, -0.25, 0.25, 0.5)),
        lambda: meas, lambda: form, lambda: form.energy(lambda x: x), lambda: form.along(lambda k: lambda x: x / k,
                                                                                         ns=(1, 2)),
        lambda: g, lambda: lm.mehler(), lambda: em, lambda: em.against(gamma=1.0), lambda: em.table(),
        lambda: lm.check_germ(g, at=0.5, nodes=8), lambda: lm.fit_order([0.1, 0.05, 0.025], [0.1, 0.05, 0.025]),
        lambda: lm.weak_limits(lambda x: x, lambda x: x, g, law=lm.Law.normal(), nodes=8),
        lambda: lm.finite_form(lambda x: x, tau=0.5, full_output=True), lambda: lm.MehlerGauge.from_scale(0.1),
        lambda: lm.Law.normal(), lambda: lm.RandomFunction(lambda x: x, estimand="mean"),
    ]
    out = []
    for i, b in enumerate(builders):
        try:
            out.append(_quiet(b))
        except Exception as exc:  # noqa: BLE001 — recorded: the test of the surface requires no refusal
            REFUSED.append((i, repr(exc)[:200]))
    for o in list(out):
        out += [v for v in getattr(o, "__dict__", {}).values() if _ours(type(v))]
        if isinstance(o, (tuple, list)):
            out += [v for v in o if _ours(type(v))]
    return out


def discover():
    """(classes: name → public names, functions: names), without reading the manifest."""
    roots = [getattr(m, n) for m in (ec, st, lm, op) for n in getattr(m, "__all__", ())]
    roots += [type(o) for o in built_objects()]
    classes, functions = {}, set()
    seen = set()
    while roots:
        o = roots.pop()
        if isinstance(o, type):
            if not _ours(o) or issubclass(o, BaseException) or o in seen:
                continue
            seen.add(o)
            classes[o.__name__] = _names(o)
            roots += [k for k in o.__mro__[1:]]
        elif callable(o) and _ours(o):
            functions.add(o.__name__)
    return classes, functions


# ---------------------------------------------------------------------------------------------------------------------
# The manifest (written by hand: what each public name is)
# ---------------------------------------------------------------------------------------------------------------------
_READ9 = ("density", "log_density", "diffusion", "drift", "flux", "gamma", "local_bias", "bias")
_QST = ("energy", "domain", "check_generator", "check_drift", "scaled", "law", "sample")
_STRUCT = {**{n: R for n in _READ9 + ("inputs",)},
           **{n: Q for n in _QST + ("bias_operator", "image", "germ", "points_function", "from_density", "from_drift")},
           **{n: N for n in ("__init__", "assumptions", "boundary", "core", "dim", "name", "support", "weights")}}
_OPERATOR = {"coefficients": R, "apply": R, "gamma": R, "gamma_via_bias": R, "transport": Q, "dimension": N,
             "from_inputs": N, "__init__": N}


def _neutral(*names):
    return {n: N for n in names}


MANIFEST = {
    "ErrorStructure": _STRUCT,
    "OrnsteinUhlenbeck": {**_STRUCT, "semigroup": Q},
    "ProductStructure": {**_STRUCT, "factor_names": N, "factors": N},
    "ImageStructure": {**_STRUCT, "source": N},
    "_BoxDensityStructure": _STRUCT,
    "BiasOperator": _OPERATOR,
    "_StructureOperator": _OPERATOR,
    "Measure": {"atoms": Q, "density": Q, "law": Q, "dim": N, "__init__": N},
    "FormEvaluation": {"__init__": Q, "norm": Q, "energy": Q, "along": Q, "core": N, "measure": N},
    # results, descriptions, germs, laws: they declare nothing and inherit the state of their caller
    "Assumption": _neutral("__init__", "detail", "error"),
    "Integral": _neutral("__init__", "message"),
    "DomainCheck": _neutral("__init__", "message"),
    "GeneratorCheck": _neutral("__init__", "message"),
    "DriftCheck": _neutral("__init__", "message"),
    "HamzaPoint": _neutral("__init__", "value"),
    "HamzaReport": _neutral("__init__", "table"),
    "HamzaSide": _neutral("__init__"),
    "WitnessTable": _neutral("__init__", "remainder", "table"),
    "Emergence": _neutral("__init__", "against", "limit_stderrs", "notes", "scales", "table"),
    "FiniteFormResult": _neutral("__init__", "notes"),
    "Germ": _neutral("__init__", "dim", "expansion", "from_inputs", "from_sampler", "name", "noise", "perturb",
                     "sample"),
    "GermReport": _neutral("__init__", "drift_limit", "drift_limit_radius", "drift_orders", "notes", "table"),
    "Law": _neutral("__init__", "centred", "dim", "discrete", "exponential", "from_density", "from_sampler",
                    "has_quadrature", "is_discrete", "nodes", "normal", "reduced", "sample", "sigma_points", "signs",
                    "symmetric", "uniform"),
    "MehlerGauge": _neutral("__init__", "compose", "from_noise", "from_scale", "from_tau", "one_minus_r", "r", "scale",
                            "tau"),
    "OrderFit": _neutral("__init__"),
    "RandomFunction": _neutral("__init__", "estimand", "func"),
    "ScaleResult": _neutral("__init__", "minus", "noise", "plus", "reference", "samples", "weights"),
    "WeakLimits": _neutral("__init__", "at_scale", "notes", "table"),
    "_FrozenMap": _neutral("__init__", "get", "items", "keys", "values"),
    "_IncrementPerturb": _neutral("__call__", "__init__", "d", "inc"),
    "_PointsFunction": _neutral("__call__", "__init__", "d", "f"),
    "_TangentIncrement": _neutral("S", "__call__", "__init__"),
}
FUNCTIONS = {"product": Q, "ornstein_uhlenbeck": Q, "uniform": Q, "jacobi": Q, "multiplicative": Q, "lognormal": Q,
             "hamza_report": Q, "emergence": Q, "weak_limits": Q, "check_germ": Q, "finite_form": Q,
             "ou_semigroup": Q, "additive": N, "mehler": N, "fit_order": N}
# private entries that declare a scope too (an internal check run inside a reading)
PRIVATE = {("_BoxDensityStructure", "_side_check"): Q}


def test_the_public_surface_is_the_manifest():
    """Each public name found (exports, inherited, properties, class methods, classes returned) is classified, and
    each name of the manifest exists."""
    classes, functions = discover()
    assert not REFUSED
    missing = {c: sorted(classes[c] - set(MANIFEST.get(c, {}))) for c in classes}
    extra = {c: sorted(set(MANIFEST[c]) - classes.get(c, set())) for c in MANIFEST}
    assert {c: v for c, v in missing.items() if v} == {}, "public names not classified"
    assert {c: v for c, v in extra.items() if v} == {}, "entries of the manifest without a target"
    assert functions == set(FUNCTIONS)


def test_a_public_method_added_without_a_class_is_found(monkeypatch):
    """A new public method, inherited by every structure, is found by the discovery and is missing from the manifest."""
    monkeypatch.setattr(st.ErrorStructure, "tied_reading", lambda self, *, at: self.drift(at=at), raising=False)
    classes, _ = discover()
    assert all("tied_reading" in classes[c] and "tied_reading" not in MANIFEST[c]
               for c in ("ErrorStructure", "OrnsteinUhlenbeck", "ProductStructure", "ImageStructure"))


# ---------------------------------------------------------------------------------------------------------------------
# 2. Syntax
# ---------------------------------------------------------------------------------------------------------------------
_OWNERS = {"ErrorStructure": st, "OrnsteinUhlenbeck": st, "ProductStructure": st, "ImageStructure": st,
           "_BoxDensityStructure": st, "_StructureOperator": st, "BiasOperator": op, "Measure": dg,
           "FormEvaluation": dg}


def _function(owner, name):
    """The function object of an entry defined by ``owner`` itself (None when it is inherited)."""
    v = vars(owner).get(name)
    if isinstance(v, (classmethod, staticmethod)):
        return v.__func__
    if isinstance(v, property):
        return v.fget
    return v


def entries():
    """[(owner, name, kind)] of every entry classified reading or quiet that its owner defines itself."""
    out = []
    for cname, table in MANIFEST.items():
        owner = getattr(_OWNERS.get(cname), cname, None)
        for name, kind in table.items():
            if kind != N and owner is not None and _function(owner, name) is not None:
                out.append((owner, name, kind))
    for fname, kind in FUNCTIONS.items():
        if kind != N:
            fn = next(vars(m)[fname] for m in (st, lm, dg) if fname in vars(m))
            out.append((next(m for m in (st, lm, dg) if m.__name__ == fn.__module__), fname, kind))
    for (cname, name), kind in PRIVATE.items():
        out.append((getattr(st, cname), name, kind))
    return out


def _def_node(fn):
    lines = inspect.getsource(fn).split("\n")
    pad = len(lines[0]) - len(lines[0].lstrip())
    tree = ast.parse("\n".join(line[pad:] for line in lines))
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef))


def _entry_function(owner, name):
    return _function(owner, name) if isinstance(owner, type) else vars(owner)[name]


def _block_kind(node):
    """The kind of the single block of an entry, or None if its body is not one block around a return of a call."""
    body = node.body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.With) or len(body[0].items) != 1:
        return None
    w = body[0]
    if len(w.body) != 1 or not isinstance(w.body[0], ast.Return) or not isinstance(w.body[0].value, ast.Call):
        return None
    return {"_scope.reading()": R, "_scope.quiet()": Q}.get(ast.unparse(w.items[0].context_expr))


def test_every_entry_is_one_block_of_its_kind():
    found = [(getattr(o, "__name__", o), n, k, _block_kind(_def_node(_entry_function(o, n)))) for o, n, k in entries()]
    assert [f for f in found if f[2] != f[3]] == []
    assert len(found) >= 90


def test_the_readings_are_the_entries_of_the_package():
    """_scope.call reaches a private twin only through the package's own readings, known by identity (a module
    reloaded by an earlier test may have left the readings of its former version there: same names)."""
    readings = {_function(o, n) for o, n, k in entries() if k == R}
    assert readings <= _scope._ENTRIES
    assert {f.__qualname__ for f in _scope._ENTRIES} == {f.__qualname__ for f in readings}


READINGS = {"density", "log_density", "diffusion", "drift", "flux", "gamma", "local_bias", "bias", "inputs", "apply",
            "coefficients", "gamma_via_bias"}
# receivers of a call named like a reading that are neither structures nor operators: the internal laws of layer 3,
# a generator of numpy, the module of the rounding analysis. Each must be used.
_FREE = {("structures", "self._law"), ("structures", "law"), ("structures", "self.src"), ("structures", "rng"),
         ("structures", "_rnd"), ("structures", "self@law"), ("limits", "law"), ("_densities", "self@law")}
_LAWS = {"_Normal", "_Uniform", "_Beta", "_Gamma", "_ExpImage", "DensityLaw"}


def _tree(name):
    with open(os.path.join(_PKG, name + ".py"), encoding="utf-8") as fh:
        return ast.parse(fh.read())


def test_the_package_never_calls_a_public_reading_for_itself():
    used, bad = set(), []
    for name in ("structures", "limits", "operators", "_diagnostics", "_ties", "_densities", "_rounding"):
        tree = _tree(name)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in READINGS):
                continue
            rec = ast.unparse(n.func.value)
            p = parents.get(n)
            while p is not None and not isinstance(p, ast.ClassDef):
                p = parents.get(p)
            if rec == "self" and p is not None and p.name in _LAWS:
                rec = "self@law"
            if (name, rec) in _FREE:
                used.add((name, rec))
            else:
                bad.append(f"{name}:{n.lineno} {ast.unparse(n)[:80]}")
    assert bad == []
    assert used == _FREE, "receivers listed without a call"


# references to a name of a reading that are not called there (a value, an alias, a deferred call): only data
# attributes, by (module, enclosing class, receiver) — the bias of a result of limits, the user's function kept by an
# internal coefficient, the density of an internal law. Each must be used.
_REFS = {("_diagnostics", "HamzaReport", "s"), ("limits", "<module>", "half"), ("limits", "<module>", "last2"),
         ("limits", "<module>", "r"), ("limits", "<module>", "raw[0]"), ("limits", "<module>", "raw[1]"),
         ("limits", "Emergence", "self"), ("limits", "GermReport", "self"), ("limits", "_Sampled", "self"),
         ("limits", "_Scale", "self"), ("structures", "_Beta", "self"), ("structures", "_DensityCoef", "self"),
         ("structures", "_DriftCoef", "self"), ("structures", "_Potential", "self"),
         ("structures", "_UserGamma", "self")}


_RESOLVERS = ("getattr", "methodcaller", "attrgetter")


def _text(node):
    """The string a node spells with constants only (a literal, a sum or an f-string of literals), else None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _text(node.left), _text(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):
        parts = [_text(v) for v in node.values]
        return None if None in parts else "".join(parts)
    if isinstance(node, ast.FormattedValue) and node.conversion == -1 and node.format_spec is None:
        return _text(node.value)
    return None


def _table(node):
    """Whether a node reads a table of attributes (`vars(...)`, `x.__dict__`)."""
    s = ast.unparse(node)
    return s.startswith("vars(") or s.endswith("__dict__")


def test_the_package_never_takes_a_public_reading_as_a_value():
    """`f = s.drift; f(at=x)`, `g(s.drift)`, `getattr(s, "dri" + "ft")`, `vars(type(s))["drift"]`, or a resolver kept
    under another name would run a public reading for the package itself: none of them, except data attributes of the
    same names. This is a check of a list of forms of the syntax (attributes, the three resolvers under any name,
    names spelled with constants, tables of attributes indexed or searched), not a proof: a name computed at run time
    (`"".join(...)`, a variable) is out of its reach; the package builds none, its rule being to call a reading through
    `_scope.call`."""
    used, bad = set(), []
    for name in ("structures", "limits", "operators", "_diagnostics", "_ties", "_densities", "_rounding"):
        u, b = _value_refs(name, _tree(name))
        used |= u
        bad += b
    assert bad == []
    assert used == _REFS, "references listed without a use"


_INJECTED = """
class Probe:
    def a(self, s):
        lecture = s.drift
        return lecture(at=0.5)
    def b(self, s):
        return type(s).drift
    def c(self, s):
        return super().drift
    def d(self, s):
        return getattr(s, "drift")(at=0.5)
    def e(self, s):
        return getattr(s, "dri" + "ft")(at=0.5)
    def f(self, s):
        return vars(type(s))["drift"](s, at=0.5)
    def g(self, s):
        resolve = getattr
        return resolve(s, "drift")(at=0.5)
    def h(self, s):
        return operator.methodcaller("drift", at=0.5)(s)
    def i(self, s):
        return operator.attrgetter("drift")(s)(at=0.5)
    def j(self, s):
        return type(s).__dict__[f"drift"](s, at=0.5)
    def k(self, s):
        resolve = operator.attrgetter
        return resolve("drift")(s)(at=0.5)
    def l(self, s):
        resolve = builtins.getattr
        return resolve(s, "drift")(at=0.5)
    def m(self, s):
        from operator import methodcaller as read
        return read("drift", at=0.5)(s)
    def n(self, s):
        return getattr(s, f"{'dri'}ft")(at=0.5)
    def o(self, s):
        return vars(type(s)).get("drift")(s, at=0.5)
"""


def test_the_syntax_check_refuses_each_form():
    """Each of fifteen ways to take a reading as a value is refused (one finding at least per method)."""
    tree = ast.parse(_INJECTED)
    used, bad = _value_refs("probe", tree)
    found = {int(x.split(":")[1].split()[0]) for x in bad}
    methods = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    assert not used and all(any(m.lineno < ln <= m.end_lineno for ln in found) for m in methods)


def _value_refs(name, tree):
    """(the listed data references met, the findings) of the references to a reading as a value in ``tree``."""
    used, bad = set(), []
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    for n in ast.walk(tree):
        where = f"{name}:{getattr(n, 'lineno', 0)} {ast.unparse(n)[:80]}" if hasattr(n, "lineno") else ""
        if isinstance(n, ast.ImportFrom) and any(a.name in _RESOLVERS and a.asname for a in n.names):
            bad.append(where)                                       # a resolver imported under another name
            continue
        if (isinstance(n, ast.Name) and n.id in _RESOLVERS or isinstance(n, ast.Attribute) and n.attr in _RESOLVERS) \
                and isinstance(n.ctx, ast.Load):
            p = parents.get(n)
            if not (isinstance(p, ast.Call) and p.func is n):
                bad.append(where)                                   # a resolver taken as a value
            continue
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" \
                and _table(n.func.value) and any(_text(x) in READINGS for x in n.args):
            bad.append(where)                                       # a table of attributes searched by name
            continue
        if isinstance(n, ast.Call) and ast.unparse(n.func).split(".")[-1] in _RESOLVERS:
            if any(_text(x) in READINGS for x in n.args):
                bad.append(where)
            continue
        if isinstance(n, ast.Subscript) and _text(n.slice) in READINGS:
            if _table(n.value):
                bad.append(where)
            continue
        if not (isinstance(n, ast.Attribute) and n.attr in READINGS and isinstance(n.ctx, ast.Load)):
            continue
        p = parents.get(n)
        if isinstance(p, ast.Call) and p.func is n:
            continue
        q = p
        while q is not None and not isinstance(q, ast.ClassDef):
            q = parents.get(q)
        key = (name, q.name if q else "<module>", ast.unparse(n.value))
        if key in _REFS:
            used.add(key)
        else:
            bad.append(f"{name}:{n.lineno} {ast.unparse(p)[:80]}")
    return used, bad


def test_no_yield_or_await_inside_a_block():
    for name in ("structures", "limits", "operators", "_diagnostics"):
        for w in ast.walk(_tree(name)):
            if isinstance(w, ast.With) and ast.unparse(w.items[0].context_expr).startswith("_scope."):
                assert not any(isinstance(x, (ast.Yield, ast.YieldFrom, ast.Await)) for x in ast.walk(w)), name


# ---------------------------------------------------------------------------------------------------------------------
# 3. Sentinels (one per entry) and 4. mutations
# ---------------------------------------------------------------------------------------------------------------------
_SINUS = ec.wrap(math.sin, gradient=lambda t: [math.cos(t)], hessian=lambda t: [[-math.sin(t)]])


def tie_at(c):
    """A function with a tie at x = c that the check of the two sides cannot follow (sin through wrap, against 0)."""
    return lambda x: max(_SINUS(x - c), 0.0)


def _smooth(x):
    s = _SINUS(x)
    return s if s >= 0 else s


# the identity with a declared gradient 2: max(x, _LIAR(x)) has equal values and different errors at EVERY point, so
# every evaluation on jets meets a tie (only the counts of TieWarning are read from it, never a value)
_LIAR = ec.wrap(lambda t: t, gradient=lambda t: [2.0], hessian=lambda t: [[0.0]])


def tie_everywhere(x):
    return max(x, _LIAR(x))


class _Probe:
    """A function of the user that, at each call, evaluates a neutral germ at a tie and returns its argument: the germ
    reports or not as the context of the call says. Inside an entry, it shows the block of the entry even where the
    entry evaluates the user's functions on numbers only."""

    def __init__(self):
        self._germ = None
        self.calls = 0

    def __call__(self, v):
        self.calls += 1
        if self._germ is None:
            self._germ = _quiet(lambda: _corner().germ(extend=True))
        self._germ.perturb(0.5, 0.0, 0.1)
        return v


PROBE = _Probe()


class _Cases:
    """The structures of the sentinels, built anew at each access: a cache warmed by an earlier call would hide the
    evaluations of a later one."""

    def __getattr__(self, name):
        return _quiet(object.__getattribute__(self, "_" + name))

    def _S(self):          # Γ = max(x, ½), density 1 on ]0, 1[
        return _corner()

    def _S2(self):         # Γ = x(1 − x) max(x, ½): the coordinate is in the domain
        return st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: x * (1 - x) * max(x, 0.5),
                                              support=(0.0, 1.0))

    def _OU(self):
        return st.ornstein_uhlenbeck()

    def _P(self):
        return st.product(self.S, self.OU)

    def _P2(self):
        return st.product(self.S2, self.OU)

    def _I(self):          # a translated image whose map has a corner at 0 (image point 2)
        return self.OU.image(lambda x: 2 + x + max(x, 0.0), inverse=lambda y: (y - 2) / 2 if y > 2 else y - 2)

    def _B(self):
        return _box(lambda x: max(x, 0.5))

    def _B1(self):
        return _box()

    def _op(self):
        return self.B.bias_operator()

    def _moved(self):
        return self.op.transport(lambda x, y: (x + 2, y), inverse=lambda u, v: (u - 2, v))

    def _GB(self):
        return self.B.germ(extend=True)

    def _G(self):
        return self.S.germ(extend=True)

    def _form(self):
        return st.FormEvaluation(st.Measure.atoms([0.0], [1.0]), lambda u, v, x: u.grad(x) * v.grad(x),
                                 core="C1 functions", quadrature=4)

    def _SL(self):         # Γ = 2 + x with a tie at every point
        return st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: 2 + tie_everywhere(x), support=(0.0, 1.0))

    def _BL(self):         # a box whose Γ has a tie at every point
        return _box(lambda x: 2 + tie_everywhere(x))

    def _IL(self):         # an image whose map has a tie at every point
        return self.OU.image(lambda x: 2 + tie_everywhere(x), inverse=lambda y: y - 2)

    # the same objects with the probe inside every function of the user
    def _SP(self):
        return st.ErrorStructure.from_density(lambda x: PROBE(1 + 0 * x), lambda x: PROBE(2 + 0 * x),
                                              support=(0.0, 1.0))

    def _PP(self):
        return st.product(self.SP, self.OU)

    def _BP(self):
        return st.ErrorStructure.from_density(
            lambda x, y: PROBE(1 + 0 * x + 0 * y), lambda x, y: [[x * (1 - x) * PROBE(2 + 0 * x), 0 * x],
                                                                 [0 * y, y * (1 - y)]],
            support=((0, 1), (0, 1)), assume=("reflecting_closure", "coordinates_in_domain"))

    def _IP(self):
        return self.OU.image(lambda x: PROBE(2 + x), inverse=lambda y: PROBE(y - 2))

    def _MP(self):         # a measure whose density carries the probe
        return st.Measure.density(lambda x: PROBE(1 + 0 * x), (0.0, 1.0))

    def _LP(self):         # a law of limits whose density carries the probe
        return lm.Law.from_density(lambda x: PROBE((1 + x) ** -2), support=(0.0, math.inf))


C = _Cases()
_SC = [0.01, 0.0025, 0.000625]
_P25 = (0.5, 0.25)

# each sentinel: (kind, the call); a reading must report under a quiet context, a quiet entry must be silent
SENTINELS = {
    ("ErrorStructure", "drift"): lambda: C.S.drift(at=0.5),
    ("ErrorStructure", "local_bias"): lambda: C.S.local_bias(lambda x: x, at=0.5),
    ("ErrorStructure", "bias"): lambda: C.S2.bias(lambda x: x, at=0.5, assume_in_domain=True),
    ("ErrorStructure", "inputs"): lambda: C.B.inputs(ec.Model(order=2), at=_P25),
    ("ErrorStructure", "gamma"): lambda: C.OU.gamma(tie_at(0.25), at=0.25),
    ("ErrorStructure", "flux"): lambda: C.OU.flux(tie_at(0.25), at=0.25),
    ("ProductStructure", "drift"): lambda: C.P.drift(at=_P25),
    ("ProductStructure", "local_bias"): lambda: C.P.local_bias(lambda x, y: x, at=_P25),
    ("ProductStructure", "bias"): lambda: C.P2.bias(lambda x, y: x, at=_P25, assume_in_domain=True),
    ("ProductStructure", "gamma"): lambda: C.P.gamma(lambda x, y: tie_at(0.25)(y), at=_P25),
    ("ProductStructure", "flux"): lambda: st.product(C.OU).flux(tie_at(0.25), at=(0.25,)),
    ("ImageStructure", "diffusion"): lambda: C.I.diffusion(at=2.0),
    ("ImageStructure", "density"): lambda: C.I.density(at=2.0),
    ("ImageStructure", "log_density"): lambda: C.I.log_density(at=2.0),
    ("ImageStructure", "drift"): lambda: C.I.drift(at=2.0),
    ("ImageStructure", "gamma"): lambda: C.I.gamma(lambda y: y, at=2.0),
    ("ImageStructure", "local_bias"): lambda: C.I.local_bias(lambda y: y, at=2.0),
    ("ImageStructure", "bias"): lambda: C.I.bias(lambda y: y, at=2.0, assume_in_domain=True),
    ("ImageStructure", "flux"): lambda: C.I.flux(lambda y: y, at=2.0),
    ("_BoxDensityStructure", "drift"): lambda: C.B.drift(at=_P25),
    ("_BoxDensityStructure", "local_bias"): lambda: C.B.local_bias(lambda x, y: x, at=_P25),
    ("_BoxDensityStructure", "bias"): lambda: C.B.bias(lambda x, y: x, at=_P25, assume_in_domain=True),
    ("_BoxDensityStructure", "gamma"): lambda: C.B.gamma(lambda x, y: tie_at(0.25)(x), at=(0.25, 0.25)),
    ("_BoxDensityStructure", "flux"): lambda: C.B.flux(lambda x, y: tie_at(0.25)(x), at=(0.25, 0.25)),
    ("_StructureOperator", "apply"): lambda: C.op.apply(lambda x, y: x, at=_P25),
    ("_StructureOperator", "gamma"): lambda: C.op.gamma(lambda x, y: tie_at(0.25)(x), at=(0.25, 0.25)),
    ("BiasOperator", "coefficients"): lambda: C.op.coefficients(at=_P25),
    ("BiasOperator", "apply"): lambda: C.moved.apply(lambda u, v: u, at=(2.5, 0.25)),
    ("BiasOperator", "gamma"): lambda: C.moved.gamma(lambda u, v: u, at=(2.5, 0.25)),
    ("BiasOperator", "gamma_via_bias"): lambda: C.moved.gamma_via_bias(lambda u, v: u, at=(2.5, 0.25)),
    # quiet entries: their nodes meet ties
    ("ErrorStructure", "from_density"): lambda: st.ErrorStructure.from_density(
        lambda x: 1 + 0 * x, lambda x: 2 + tie_everywhere(x), support=(0.0, 1.0)),
    ("ErrorStructure", "from_drift"): lambda: st.ErrorStructure.from_drift(
        lambda x: 2 + tie_everywhere(x), lambda x: -x, support=(0.0, 1.0)),
    ("ErrorStructure", "energy"): lambda: C.OU.energy(tie_everywhere, nodes=5),
    ("ErrorStructure", "domain"): lambda: C.OU.domain(tie_everywhere, nodes=5),
    ("ErrorStructure", "check_generator"): lambda: C.OU.check_generator(tie_everywhere, lambda x: x, nodes=5),
    ("ErrorStructure", "check_drift"): lambda: C.SL.check_drift(lambda x: 0.5 + 0 * x),
    ("ErrorStructure", "scaled"): lambda: C.SL.scaled(2.0),
    ("ErrorStructure", "law"): lambda: C.SL.law,
    ("ErrorStructure", "bias_operator"): lambda: C.BL.bias_operator(),
    ("ErrorStructure", "image"): lambda: C.OU.image(lambda x: 2 + tie_everywhere(x), inverse=lambda y: y - 2),
    ("OrnsteinUhlenbeck", "semigroup"): lambda: C.OU.semigroup(tie_everywhere, tau=0.5, at=0.0),
    ("ProductStructure", "energy"): lambda: st.product(C.OU, C.OU).energy(lambda x, y: tie_everywhere(x)),
    ("ProductStructure", "domain"): lambda: st.product(C.OU).domain(tie_everywhere),
    ("ProductStructure", "check_generator"): lambda: st.product(C.OU).check_generator(tie_everywhere, lambda x: x),
    ("ProductStructure", "check_drift"): lambda: st.product(C.SL).check_drift(lambda x: 0.5 + 0 * x),
    ("ProductStructure", "scaled"): lambda: st.product(C.SL, C.OU).scaled(2.0),
    ("ImageStructure", "energy"): lambda: C.IL.energy(lambda y: y),
    ("ImageStructure", "domain"): lambda: C.IL.domain(lambda y: y),
    ("ImageStructure", "check_generator"): lambda: C.IL.check_generator(lambda y: y, lambda y: y),
    ("ImageStructure", "check_drift"): lambda: C.IL.check_drift(lambda y: 0.0 * y),
    ("ImageStructure", "law"): lambda: C.IL.law,
    ("ImageStructure", "scaled"): lambda: C.IL.scaled(2.0),
    ("ImageStructure", "sample"): lambda: C.IL.sample(8, seed=1),
    ("_BoxDensityStructure", "energy"): lambda: C.B1.energy(lambda x, y: tie_everywhere(x)),
    ("_BoxDensityStructure", "domain"): lambda: C.B1.domain(lambda x, y: tie_everywhere(x)),
    ("_BoxDensityStructure", "check_generator"): lambda: C.B1.check_generator(lambda x, y: tie_everywhere(x),
                                                                              lambda x, y: x),
    ("_BoxDensityStructure", "check_drift"): lambda: C.BL.check_drift(lambda x, y: [0.0 * x, 0.0 * y]),
    ("_BoxDensityStructure", "scaled"): lambda: C.BL.scaled(2.0),
    ("_BoxDensityStructure", "_side_check"): lambda: C.B1.bias(lambda x, y: max(_SINUS(x), 0.0) + 0 * y,
                                                               at=(0.25, 0.25), assume_in_domain=True),
    ("Measure", "density"): lambda: st.Measure.density(lambda t: 1 + 0 * t, (-1, 1),
                                                       path=lambda t: C.G.perturb(0.5 + 0 * t, 0 * t, 0.1)),
    ("FormEvaluation", "energy"): lambda: C.form.energy(_smooth),
    ("FormEvaluation", "norm"): lambda: C.form.norm(tie_everywhere),
    ("FormEvaluation", "along"): lambda: C.form.along(lambda k: lambda x: _smooth(x) / k, ns=(1, 2)),
    ("structures", "product"): lambda: st.product(C.SL, C.OU),
    ("_diagnostics", "hamza_report"): lambda: st.hamza_report(lambda x: 1 + 0 * x, lambda x: 2 + tie_everywhere(x),
                                                              support=(-1, 1), grid=(-0.5, -0.25, 0.25, 0.5)),
    ("limits", "emergence"): lambda: lm.emergence(lambda x: x[0], C.GB, at=_P25, nodes=4, scales=_SC),
    ("limits", "weak_limits"): lambda: lm.weak_limits(lambda x: x[0], lambda x: x[0], C.GB, nodes=4, scales=_SC,
                                                      law=lm.Law.discrete(np.array([0.5, 0.25])[:, None],
                                                                          weights=[1])),
    ("limits", "check_germ"): lambda: lm.check_germ(C.GB, at=_P25, nodes=4, scales=_SC),
    ("limits", "finite_form"): lambda: lm.finite_form(tie_everywhere, tau=0.5),
    ("limits", "ou_semigroup"): lambda: lm.ou_semigroup(tie_everywhere, tau=0.5, at=0.0),
}
# mutations that cannot be seen, with their reason and a call; each is checked: the entry without its block reports
# nothing there either, although every function of the user it is given carries PROBE (a germ evaluated at a tie).
# The reasons: the entry refuses these structures in this version, or it evaluates no function of the user (it only
# stores them, or takes numbers). If one day such an entry evaluates one, the check fails and asks for a sentinel.
_REFUSES = "refuses these structures in this version"
_NONE = "evaluates no function of the user"
_P5 = 0.5
CANDIDATES = {
    ("ErrorStructure", "density"): lambda: C.SP.density(at=_P5),
    ("ErrorStructure", "log_density"): lambda: C.SP.log_density(at=_P5),
    ("ErrorStructure", "diffusion"): lambda: C.SP.diffusion(at=_P5),
    ("ProductStructure", "density"): lambda: C.PP.density(at=_P25),
    ("ProductStructure", "log_density"): lambda: C.PP.log_density(at=_P25),
    ("ProductStructure", "diffusion"): lambda: C.PP.diffusion(at=_P25),
    ("_BoxDensityStructure", "density"): lambda: C.BP.density(at=_P25),
    ("_BoxDensityStructure", "log_density"): lambda: C.BP.log_density(at=_P25),
    ("_BoxDensityStructure", "diffusion"): lambda: C.BP.diffusion(at=_P25),
    ("ErrorStructure", "from_density"): lambda: st.ErrorStructure.from_density(
        lambda x: PROBE(1 + 0 * x), lambda x: PROBE(2 + 0 * x), support=(0.0, 1.0)),
    ("ErrorStructure", "from_drift"): lambda: st.ErrorStructure.from_drift(
        lambda x: PROBE(2 + 0 * x), lambda x: PROBE(-x), support=(0.0, 1.0)),
    ("ErrorStructure", "check_drift"): lambda: C.SP.check_drift(lambda x: PROBE(0 * x), nodes=5),
    ("ErrorStructure", "scaled"): lambda: C.SP.scaled(2.0),
    ("ErrorStructure", "law"): lambda: C.SP.law,
    ("ErrorStructure", "bias_operator"): lambda: C.BP.bias_operator(),
    ("ErrorStructure", "sample"): lambda: C.SP.sample(8, seed=1),
    ("ErrorStructure", "germ"): lambda: C.BP.germ(extend=True),
    ("ErrorStructure", "points_function"): lambda: C.SP.points_function(PROBE),
    ("ProductStructure", "check_drift"): lambda: st.product(C.SP).check_drift(lambda x: PROBE(0 * x)),
    ("ProductStructure", "scaled"): lambda: C.PP.scaled(2.0),
    ("ProductStructure", "law"): lambda: C.PP.law,
    ("ProductStructure", "sample"): lambda: C.PP.sample(8, seed=1),
    ("ProductStructure", "domain"): lambda: st.product(C.SP).domain(PROBE),
    ("ProductStructure", "check_generator"): lambda: st.product(C.SP).check_generator(PROBE, lambda x: PROBE(0 * x)),
    ("ImageStructure", "check_drift"): lambda: C.IP.check_drift(lambda y: PROBE(0 * y)),
    ("ImageStructure", "energy"): lambda: C.IP.energy(PROBE, kinks=(2.25,), nodes=4),
    ("ImageStructure", "domain"): lambda: C.IP.domain(PROBE, kinks=(2.25,), nodes=4),
    ("ImageStructure", "check_generator"): lambda: C.IP.check_generator(PROBE, lambda y: PROBE(0 * y),
                                                                       kinks=(2.25,), nodes=4),
    ("ImageStructure", "scaled"): lambda: C.IP.scaled(2.0),
    ("ImageStructure", "sample"): lambda: C.IP.sample(8, seed=1),
    ("_BoxDensityStructure", "check_drift"): lambda: C.BP.check_drift(lambda x, y: [PROBE(0 * x), 0 * y]),
    ("_BoxDensityStructure", "domain"): lambda: C.BP.domain(lambda x, y: PROBE(x)),
    ("_BoxDensityStructure", "scaled"): lambda: C.BP.scaled(2.0),
    ("_BoxDensityStructure", "law"): lambda: C.BP.law,
    ("_BoxDensityStructure", "sample"): lambda: C.BP.sample(8, seed=1),
    ("OrnsteinUhlenbeck", "semigroup"): lambda: st.ornstein_uhlenbeck(gamma=0.0).semigroup(PROBE, tau=0.5,
                                                                                                    at=0.0),
    ("FormEvaluation", "norm"): lambda: C.form.norm(PROBE),
    ("FormEvaluation", "__init__"): lambda: st.FormEvaluation(
        C.MP, lambda u, v, x: PROBE(u.grad(x) * v.grad(x)), core="C1 functions", quadrature=4),
    ("Measure", "atoms"): lambda: st.Measure.atoms((PROBE(x) for x in (0.0, 0.5)), [0.5, 0.5]),
    ("Measure", "law"): lambda: st.Measure.law(C.IP.law),
    ("BiasOperator", "transport"): lambda: C.op.transport(lambda x, y: PROBE((x + 2, y)),
                                                          inverse=lambda u, v: PROBE((u - 2, v))),
    ("structures", "product"): lambda: st.product(C.SP, C.OU, weights=(PROBE(w) for w in (1.0, 2.0))),
    ("structures", "jacobi"): lambda: st.jacobi(2.0, 3.0),
    ("structures", "lognormal"): lambda: st.lognormal(s0=1.0, sigma=0.2, r=0.01, t=1.0),
    ("structures", "multiplicative"): lambda: st.multiplicative(C.LP, alpha=1.0),
    ("structures", "ornstein_uhlenbeck"): lambda: st.ornstein_uhlenbeck(gamma=2.0),
    ("structures", "uniform"): lambda: st.uniform(-1.0, 1.0, gamma=2.0),
    ("_diagnostics", "hamza_report"): lambda: st.hamza_report(lambda x: PROBE(1 + 0 * x),
                                                              lambda x: PROBE(1 + max(x, -x)), support=(-1, 1),
                                                              grid=(-0.75, -0.25, 0.25, 0.75)),
    ("limits", "finite_form"): lambda: lm.finite_form(PROBE, tau=0.5),
    ("limits", "ou_semigroup"): lambda: lm.ou_semigroup(PROBE, tau=0.5, at=0.0),
}
_DELEGATES = ("passes the functions of the user, unevaluated, to another quiet entry of the package (the same "
              "method of its only factor), whose own block keeps the silence")
_INSIDE = ("evaluates the functions of the user only inside another quiet entry of the package (the integrals that "
           "describe the law), whose own block keeps the silence")
REASONS = {
    **{k: _NONE for k in (("BiasOperator", "transport"), ("ErrorStructure", "bias_operator"),
                          ("ErrorStructure", "germ"), ("ErrorStructure", "points_function"),
                          ("ErrorStructure", "scaled"), ("ImageStructure", "scaled"),
                          ("ProductStructure", "scaled"), ("_BoxDensityStructure", "scaled"),
                          ("structures", "jacobi"), ("structures", "lognormal"),
                          ("structures", "ornstein_uhlenbeck"), ("structures", "uniform"))},
    ("Measure", "law"): _INSIDE,
    **{k: _REFUSES for k in (("ImageStructure", "check_drift"), ("ProductStructure", "law"),
                             ("_BoxDensityStructure", "check_drift"), ("_BoxDensityStructure", "domain"),
                             ("_BoxDensityStructure", "law"), ("_BoxDensityStructure", "sample"))},
    **{k: _DELEGATES for k in (("ProductStructure", "check_drift"), ("ProductStructure", "check_generator"),
                               ("ProductStructure", "domain"))},
}
EQUIVALENT = {k: (REASONS[k], f) for k, f in CANDIDATES.items() if k in REASONS}
for _k, _f in CANDIDATES.items():
    if _k in REASONS:
        SENTINELS.pop(_k, None)
    else:
        SENTINELS[_k] = _f


def _ties_of(fn, quiet=False):
    """(number of TieWarning, exception or None) of fn, under the filter always; inside a quiet block if asked."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        exc = None
        try:
            with (_scope.quiet() if quiet else contextlib.nullcontext()):
                fn()
        except Exception as e:  # noqa: BLE001 — reported by the caller
            exc = e
    return sum(issubclass(w.category, ec.TieWarning) for w in rec), exc


def _kind(key):
    owner, name = key
    if owner in MANIFEST:
        return MANIFEST[owner].get(name) or PRIVATE[(owner, name)]
    return FUNCTIONS[name]


def holds(key) -> bool:
    """Whether the contract holds on the sentinel of an entry: a reading reports inside a quiet context (directly
    under the block, and inside the user's function of an integral); a quiet entry is silent."""
    fn = SENTINELS[key]
    if _kind(key) == R:
        n1, e1 = _ties_of(fn, quiet=True)
        n2, e2 = _ties_of(lambda: C.OU.energy(lambda x: x + _zero(fn), nodes=4))
        return n1 > 0 and n2 > 0
    n, e = _ties_of(fn)
    return n == 0 and e is None


def _zero(fn) -> float:
    fn()
    return 0.0


@contextlib.contextmanager
def mutant(owner, name):
    """The entry without its block (the body of the block in its place), installed for the time of the block."""
    obj = vars(owner)[name]
    fn = _function(owner, name) if isinstance(owner, type) else obj
    node = _def_node(fn)
    w = node.body[-1]
    node.body = node.body[:-1] + w.body
    node.decorator_list = []
    glob = dict(fn.__globals__)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<mutant>", "exec"), glob)
    new = glob[node.name]
    if isinstance(obj, classmethod):
        new = classmethod(new)
    elif isinstance(obj, property):
        new = property(new)
    owners = [owner] if isinstance(owner, type) else [m for m in (st, lm, dg, ec) if vars(m).get(name) is obj]
    for o in owners:
        setattr(o, name, new)
    try:
        yield
    finally:
        for o in owners:
            setattr(o, name, obj)


def _owner(key):
    cname, name = key
    if cname in _OWNERS:
        return getattr(_OWNERS[cname], cname)
    return {"structures": st, "_diagnostics": dg, "limits": lm}[cname]


@pytest.mark.parametrize("key", sorted(SENTINELS), ids=lambda k: ".".join(k))
def test_sentinel_holds(key):
    assert holds(key)


def _all_keys():
    keys = []
    for o, n, k in entries():
        cname = o.__name__ if isinstance(o, type) else o.__name__.split(".")[-1]
        keys.append((cname, n))
    return keys


def test_every_entry_has_a_sentinel_or_a_reason():
    keys = set(_all_keys())
    assert keys == set(SENTINELS) | set(EQUIVALENT), (sorted(keys - set(SENTINELS) - set(EQUIVALENT)),
                                                      sorted(set(SENTINELS) - keys))
    assert not set(SENTINELS) & set(EQUIVALENT)


@pytest.mark.parametrize("key", sorted(SENTINELS), ids=lambda k: ".".join(k))
def test_removing_the_block_breaks_the_sentinel(key):
    with mutant(_owner(key), key[1]):
        assert not holds(key)


@pytest.mark.parametrize("key", sorted(EQUIVALENT), ids=lambda k: ".".join(k))
def test_an_equivalent_mutation_is_still_equivalent(key):
    """The entry without its block reports nothing on its inputs with ties (so its block cannot be seen): the
    reason given still holds."""
    reason, fn = EQUIVALENT[key]
    with mutant(_owner(key), key[1]):
        n, exc = _ties_of(fn)
    assert n == 0
    if reason == _REFUSES:
        assert isinstance(exc, ec.InputError)
    else:
        assert exc is None, exc


# ---------------------------------------------------------------------------------------------------------------------
# 5. Reloads
# ---------------------------------------------------------------------------------------------------------------------
def test_a_reload_of_the_state_keeps_its_identity():
    import importlib
    state, table = _scope._STATE, _scope._ENTRIES
    with _scope.quiet():
        importlib.reload(_scope)
        assert _scope._STATE is state and _scope._ENTRIES is table
        assert _scope.is_quiet()
    assert not _scope.is_quiet()
    assert _ties_of(lambda: C.S.drift(at=0.5), quiet=True)[0] == 1


def test_objects_built_before_a_reload_of_structures_keep_their_scope():
    import importlib
    old, saved = C.S, dict(vars(st))
    try:
        importlib.reload(st)
        new = st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5), support=(0.0, 1.0))
        for s in (old, new):
            assert _ties_of(lambda: s.drift(at=0.5), quiet=True)[0] == 1
            assert _ties_of(lambda: C.OU.energy(lambda x: x + _zero(lambda: s.drift(at=0.5)), nodes=4))[0] > 0
            assert _ties_of(lambda: s.energy(tie_everywhere, nodes=5))[0] == 0
    finally:       # the classes of the other test files stay the ones of the package
        vars(st).clear()
        vars(st).update(saved)
