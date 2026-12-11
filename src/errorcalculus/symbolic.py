"""errorcalculus.symbolic: the formal layer (provisional API; optional, needs SymPy).

Γ and the local generator ℒ of a diffusion-type error structure, as SymPy expressions: the formal twin of
:class:`errorcalculus.BiasOperator` and of the coefficients of :class:`errorcalculus.structures.ErrorStructure`.

- :class:`LocalOperator`: coordinates x = (x₁, …, x_d), a diffusion matrix C(x) = (Γ[xᵢ, xⱼ]) and a drift b(x) =
  (A[xᵢ]), both **without the gauge** (the scale ε² is applied by the user, as in layer 1). ``gamma(f, g)`` =
  Σᵢⱼ Cᵢⱼ ∂ᵢf ∂ⱼg and ``local_bias(f)`` = Σᵢ bᵢ ∂ᵢf + ½ Σᵢⱼ Cᵢⱼ ∂ᵢⱼf (Bouleau 2003, (1) p. 33).
- :class:`Formula`: an expression and its **conditions**, the declared domain together with the conditions met in the
  expression (a divisor ≠ 0, the argument of a logarithm or of a square root > 0, …). Nothing is simplified unless asked
  (:meth:`Formula.simplify`). :meth:`Formula.evaluate` refuses a point outside the conditions: Γ of the absolute value has no value at 0,
  although the form is defined almost everywhere.
- :func:`expression`: a Python function written with NumPy ufuncs, operators and the functions of errorcalculus, traced
  into a :class:`Formula`. Its conditions are collected **during** the trace, before SymPy simplifies (x/x gives 1 and
  keeps x ≠ 0). The primitives form a closed list; any other path (a comparison or a branch, ``float``, ``math``,
  :func:`errorcalculus.wrap`, ``erf`` without SciPy, :mod:`errorcalculus.linalg`) raises
  :class:`~errorcalculus.SymbolicTraceError`, never a partial formula. A float constant enters as the exact value of the
  float: ((x + 2⁵⁴) − 2⁵⁴)² traces to x², while the floating-point engine computes it with x absorbed by 2⁵⁴.
- :func:`equal`: ``True`` only on a symbolic proof; ``False`` on a counterexample found at an exact point of the domain;
  ``None`` otherwise. Values at points never prove an equality.
- :func:`structure_from_density`, :func:`structure_from_drift` and :meth:`SymbolicStructure.image`: symbolic structures,
  converted by :meth:`SymbolicStructure.to_numeric` into the structures of :mod:`errorcalculus.structures`, which check
  the domain, the boundary and the normalisation.

Importing ``errorcalculus`` does not import this module nor SymPy.
"""

from __future__ import annotations

import itertools
import math
import numbers

try:
    import sympy as sp
except ImportError as exc:  # pragma: no cover - exercised in a job without SymPy
    raise ImportError("errorcalculus.symbolic needs SymPy: pip install 'errorcalculus[symbolic]'") from exc

import numpy as np

from . import structures as _st
from .errors import DomainError, InputError, NonFiniteError, StructureError, SymbolicTraceError, TransportError

__all__ = ["Formula", "LocalOperator", "SymbolicStructure", "equal", "expression", "structure_from_density",
           "structure_from_drift"]

# The functions an expression may use: each with the conditions under which it is twice differentiable.
_FUNCTIONS = {
    sp.exp: lambda u: (), sp.sin: lambda u: (), sp.cos: lambda u: (), sp.atan: lambda u: (), sp.sinh: lambda u: (),
    sp.cosh: lambda u: (), sp.tanh: lambda u: (), sp.asinh: lambda u: (), sp.erf: lambda u: (), sp.erfc: lambda u: (),
    sp.log: lambda u: (u > 0,), sp.tan: lambda u: (sp.Ne(sp.cos(u), 0),), sp.asin: lambda u: (u ** 2 < 1,),
    sp.acos: lambda u: (u ** 2 < 1,), sp.atanh: lambda u: (u ** 2 < 1,), sp.acosh: lambda u: (u > 1,),
    sp.Abs: lambda u: (sp.Ne(u, 0),),
}


def _pow_conditions(base, ex):
    """The conditions of base**ex (twice differentiable): base > 0 for a non-integer or variable exponent, base ≠ 0 for
    a negative integer one."""
    if ex.is_Integer:
        return (sp.Ne(base, 0),) if ex < 0 else ()
    return (base > 0,)


def _tree_conditions(e):
    """The conditions met in the tree of a SymPy expression as it is now (internal)."""
    out = []
    for node in sp.preorder_traversal(e):
        if isinstance(node, sp.Pow):
            out += _pow_conditions(*node.args)
        elif isinstance(node, sp.Function):
            rule = _FUNCTIONS.get(type(node))
            if rule is None:
                if isinstance(node, sp.atan2):
                    y, x = node.args
                    out.append(sp.Or(x > 0, sp.Ne(y, 0)))
                    continue
                raise InputError(f"the expression uses {type(node).__name__}, outside the closed list of the formal layer "
                                 "(branches, Piecewise, Max, Min, sign and the like are not differentiable everywhere)")
            out += rule(node.args[0])
        elif isinstance(node, (sp.Piecewise, sp.Max, sp.Min)) or (isinstance(node, sp.Basic) and node.is_Relational):
            raise InputError(f"the expression uses {type(node).__name__}: a branch, outside the closed list of the formal layer")
    return out


def _unique(conds):
    """The conditions without repetition and without those that hold trivially, in order (internal); a condition that
    is trivially false empties nothing: it is kept (evaluation is refused everywhere)."""
    out = []
    for c in conds:
        c = sp.sympify(c)
        if c is sp.true or c in out:
            continue
        out.append(c)
    return tuple(out)


def _symbols(coords, what, *, allow_one=True):
    """A tuple of real SymPy symbols (names give real symbols) (internal)."""
    if isinstance(coords, (str, sp.Symbol)) and allow_one:
        coords = (coords,)
    try:
        seq = tuple(coords)
    except TypeError:
        raise InputError(f"{what} must be a symbol or a sequence of symbols") from None
    out = []
    for c in seq:
        if isinstance(c, str):
            c = sp.Symbol(c, real=True)
        if not isinstance(c, sp.Symbol):
            raise InputError(f"{what} must be SymPy symbols or names")
        if c.is_real is not True:
            raise InputError(f"{what}: the symbol {c} must be real (sympy.Symbol({str(c)!r}, real=True)); a complex "
                             "symbol makes the derivatives of |x| and of the roots complex")
        out.append(c)
    if len(set(out)) != len(out):
        raise InputError(f"{what}: a symbol is repeated")
    return tuple(out)


def _sym(value, what):
    """A SymPy expression from a number or an expression; strings are refused (internal)."""
    if isinstance(value, Formula):
        return value.expr
    if isinstance(value, sp.Basic):
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Number):
        raise InputError(f"{what} must be a SymPy expression or a number")
    return _number(value)


def _number(v):
    """A Python number as an exact SymPy number: an integer, or the exact value of a float (internal)."""
    if isinstance(v, (bool, np.bool_)):
        raise InputError("a boolean is not a number here")
    if isinstance(v, numbers.Integral):
        return sp.Integer(int(v))
    v = float(v)
    if not math.isfinite(v):
        raise InputError("a constant is not finite")
    return sp.Rational(v)


class Formula:
    """An expression of the formal layer and its conditions (immutable).

    ``expr``: a SymPy expression; ``conditions``: a tuple of SymPy conditions, the declared domain together with the
    conditions collected on the expressions it comes from, before any simplification. The expression is meaningful
    where all the conditions hold. ``symbols``: the coordinates and parameters it may use."""

    __slots__ = ("_expr", "_conditions", "_symbols")

    def __init__(self, expr, conditions=(), symbols=None):
        self._expr = sp.sympify(expr)
        self._conditions = _unique(conditions)
        self._symbols = tuple(sorted(self._expr.free_symbols, key=str)) if symbols is None else tuple(symbols)

    @property
    def expr(self):
        return self._expr

    @property
    def conditions(self) -> tuple:
        return self._conditions

    @property
    def symbols(self) -> tuple:
        return self._symbols

    def __setattr__(self, name, value):
        if name in Formula.__slots__ and not hasattr(self, name):
            object.__setattr__(self, name, value)
        else:
            raise AttributeError("a Formula is immutable")

    def __repr__(self) -> str:
        return f"Formula({self._expr}, conditions={self._conditions})"

    def __str__(self) -> str:
        if not self._conditions:
            return str(self._expr)
        return f"{self._expr}  where  {' & '.join(str(c) for c in self._conditions)}"

    def simplify(self) -> Formula:
        """The same formula with ``sympy.simplify`` applied to the expression; the conditions are kept as they are."""
        return Formula(sp.simplify(self._expr), self._conditions, self._symbols)

    def _point(self, values):
        names = {str(s): s for s in self._symbols}
        for c in self._conditions:
            for s in c.free_symbols:
                names.setdefault(str(s), s)
        for s in self._expr.free_symbols:
            names.setdefault(str(s), s)
        unknown = set(values) - set(names)
        if unknown:
            raise InputError(f"unknown names: {sorted(unknown)}")
        needed = {str(s) for s in self._expr.free_symbols} | {str(s) for c in self._conditions for s in c.free_symbols}
        missing = needed - set(values)
        if missing:
            raise InputError(f"a value is needed for {sorted(missing)}")
        point = {}
        for k, v in values.items():
            if isinstance(v, sp.Basic):
                if v.free_symbols:
                    raise InputError(f"the value of {k} has free symbols")
                point[names[k]] = v
            else:
                point[names[k]] = _number(v)
        return point

    def holds(self, **values) -> bool:
        """Whether every condition holds at the point (exact numbers; a float is taken as its exact value).
        :class:`~errorcalculus.DomainError` if a condition cannot be decided there."""
        return _holds(self._conditions, self._point(values))

    def evaluate(self, **values) -> float:
        """The value at the point, as a float: the expression evaluated with 30 significant digits, then rounded.
        Every condition is checked first, exactly (:class:`~errorcalculus.DomainError` outside them);
        :class:`~errorcalculus.NonFiniteError` if the value is not a finite real number."""
        point = self._point(values)
        if not _holds(self._conditions, point):
            raise DomainError(f"the point is outside the conditions of the formula: {self._failed(point)}")
        v = self._expr.subs(point)
        v = sp.N(v, 30)
        if not v.is_number or v.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or v.is_real is False:
            raise NonFiniteError(f"the formula is not a finite real number at the point ({v})")
        re_, im_ = sp.re(v), sp.im(v)
        if im_ != 0 and abs(im_) > sp.Float(10) ** -25 * max(1, abs(re_)):
            raise NonFiniteError(f"the formula is not a real number at the point ({v})")
        out = float(re_)
        if not math.isfinite(out):
            raise NonFiniteError(f"the formula is not finite in floating point at the point ({v})")
        return out

    def _failed(self, point):
        return " ; ".join(str(c) for c in self._conditions if _decide(c, point) is not True)


def _decide(c, point):
    """True, False or None (undecided) for the condition c at the exact point (internal)."""
    if isinstance(c, (sp.And, sp.Or)):
        rs = [_decide(a, point) for a in c.args]
        if isinstance(c, sp.Or):
            return True if True in rs else (False if all(r is False for r in rs) else None)
        return False if False in rs else (True if all(r is True for r in rs) else None)
    if isinstance(c, sp.Not):
        r = _decide(c.args[0], point)
        return None if r is None else not r
    r = c.subs(point)
    if r is sp.true or r is True:
        return True
    if r is sp.false or r is False:
        return False
    try:                                                        # a relation between two exact numbers
        if isinstance(r, sp.Basic) and r.is_Relational and not r.free_symbols:
            d = sp.N(r.lhs - r.rhs, 50)
            if d.is_real and abs(d) > sp.Float(10) ** -40:
                return bool(r.func(d, 0))
    except (TypeError, ValueError):
        pass
    return None


def _holds(conditions, point):
    for c in conditions:
        r = _decide(c, point)
        if r is None:
            raise DomainError(f"the condition {c} cannot be decided at the point")
        if not r:
            return False
    return True


def _formula_of(f, coords, parameters, what):
    """(expression, conditions) of f: a Formula, a SymPy expression (conditions read on its tree as it is), a number, or
    a callable (traced) (internal)."""
    if isinstance(f, Formula):
        e, conds = f.expr, f.conditions
    elif callable(f) and not isinstance(f, sp.Basic):
        F = expression(f, coords)
        e, conds = F.expr, F.conditions
    else:
        e = _sym(f, what)
        conds = _tree_conditions(e)
    _check_free(e, coords + parameters, what)
    return e, tuple(conds)


def _check_free(e, allowed, what):
    extra = set(e.free_symbols) - set(allowed)
    if extra:
        raise InputError(f"{what} uses the symbols {sorted(map(str, extra))}, which are neither coordinates nor declared "
                         "parameters")


class LocalOperator:
    """The local operator of a diffusion: coordinates, a diffusion matrix C = (Γ[xᵢ, xⱼ]) and a drift b = (A[xᵢ]), as
    SymPy expressions of the coordinates and of the declared parameters, **without the gauge**.

    ``coords``: real symbols (or names); ``diffusion``: a d × d symmetric matrix (d = 1: one expression); ``drift``: d
    expressions, or None (then :meth:`local_bias` refuses: give ``drift=0`` explicitly for a zero drift); ``domain``:
    conditions declared on the coordinates and parameters; ``parameters``: the other symbols allowed. A symbol that is
    neither raises :class:`~errorcalculus.InputError`. The conditions of the coefficients themselves (a square root, a
    logarithm…) join every formula."""

    def __init__(self, coords, *, diffusion, drift=None, domain=(), parameters=()):
        self._coords = _symbols(coords, "coords")
        self._params = _symbols(parameters, "parameters")
        if set(self._coords) & set(self._params):
            raise InputError("a symbol is both a coordinate and a parameter")
        d = len(self._coords)
        if d == 0:
            raise InputError("at least one coordinate")
        allowed = self._coords + self._params
        C = self._matrix(diffusion, d)
        for e in C:
            _check_free(e, allowed, "diffusion")
        for i in range(d):
            for j in range(i + 1, d):
                if not _is_zero(C[i, j] - C[j, i]):
                    raise StructureError(f"the diffusion matrix is not shown symmetric (entries {i}, {j})")
        self._C = C
        if drift is None:
            self._b = None
        else:
            b = (drift,) if d == 1 and not _is_seq(drift) else drift
            if not _is_seq(b) or len(tuple(b)) != d:
                raise InputError(f"drift must have {d} entries")
            self._b = sp.Matrix([_sym(t, "drift") for t in b])
            for e in self._b:
                _check_free(e, allowed, "drift")
        dom = (domain,) if isinstance(domain, sp.Basic) else tuple(domain)
        for c in dom:
            c = sp.sympify(c)
            if not isinstance(c, sp.logic.boolalg.Boolean):
                raise InputError("domain must be a sequence of SymPy conditions (relations)")
            _check_free(c, allowed, "domain")
        self._domain = _unique(dom)
        coef = list(C) + (list(self._b) if self._b is not None else [])
        self._coef_conditions = _unique(c for e in coef for c in _tree_conditions(e))

    @staticmethod
    def _matrix(diffusion, d):
        if d == 1 and not _is_seq(diffusion) and not isinstance(diffusion, sp.MatrixBase):
            return sp.Matrix([[_sym(diffusion, "diffusion")]])
        try:
            M = sp.Matrix(diffusion)
        except (TypeError, ValueError, sp.SympifyError) as exc:
            raise InputError("diffusion must be a d × d matrix of expressions") from exc
        if M.shape != (d, d):
            raise InputError(f"diffusion must be a matrix {d} × {d} (got {M.shape[0]} × {M.shape[1]})")
        return M.applyfunc(lambda t: _sym(t, "diffusion"))

    # --- properties ---------------------------------------------------------------------------------------------------
    @property
    def coords(self) -> tuple:
        return self._coords

    @property
    def parameters(self) -> tuple:
        return self._params

    @property
    def dim(self) -> int:
        return len(self._coords)

    @property
    def diffusion(self):
        """C as an immutable SymPy matrix."""
        return sp.ImmutableMatrix(self._C)

    @property
    def drift(self):
        """b as an immutable SymPy column, or None."""
        return None if self._b is None else sp.ImmutableMatrix(self._b)

    @property
    def domain(self) -> tuple:
        return self._domain

    # --- the operator -------------------------------------------------------------------------------------------------
    def _f(self, f, what):
        return _formula_of(f, self._coords, self._params, what)

    def _make(self, e, *conds):
        return Formula(e, self._domain + self._coef_conditions + tuple(c for cs in conds for c in cs),
                       self._coords + self._params)

    def gamma(self, f, g=None) -> Formula:
        """Γ[f, g] = Σᵢⱼ Cᵢⱼ ∂ᵢf ∂ⱼg (Γ[f] when g is None), not simplified."""
        fe, fc = self._f(f, "f")
        ge, gc = (fe, ()) if g is None else self._f(g, "g")
        x, C = self._coords, self._C
        df = [sp.diff(fe, t) for t in x]
        dg = df if g is None else [sp.diff(ge, t) for t in x]
        terms = [C[i, j] * df[i] * dg[j] for i in range(len(x)) for j in range(len(x))]
        return self._make(sp.Add(*terms), fc, gc)

    def local_bias(self, f) -> Formula:
        """ℒf = Σᵢ bᵢ ∂ᵢf + ½ Σᵢⱼ Cᵢⱼ ∂ᵢⱼf, the interior expression of the generator (no claim on its domain), not
        simplified. Needs a drift (``drift=0`` is accepted)."""
        if self._b is None:
            raise InputError("the local bias needs a drift: give drift=... (drift=0 for a zero drift)")
        fe, fc = self._f(f, "f")
        x, C, b = self._coords, self._C, self._b
        d = len(x)
        terms = [b[i] * sp.diff(fe, x[i]) for i in range(d)]
        terms += [sp.Rational(1, 2) * C[i, j] * sp.diff(fe, x[i], x[j]) for i in range(d) for j in range(d)]
        return self._make(sp.Add(*terms), fc)

    def by_group(self, f, groups, *, quantity="gamma") -> dict:
        """The parts of Γ[f] (``quantity="gamma"``) or of ℒf (``"bias"``) by group of coordinates, which add up to the
        whole. ``groups``: a mapping name → coordinates, a partition of the coordinates. Only when C is shown block
        diagonal for these groups (an entry between two groups that is not shown 0 raises
        :class:`~errorcalculus.InputError`: with cross terms, no part belongs to one group)."""
        if quantity not in ("gamma", "bias"):
            raise InputError('quantity must be "gamma" or "bias"')
        if quantity == "bias" and self._b is None:
            raise InputError("the local bias needs a drift: give drift=... (drift=0 for a zero drift)")
        try:
            items = list(groups.items())
        except AttributeError:
            raise InputError("groups must be a mapping name → coordinates") from None
        index = {s: k for k, s in enumerate(self._coords)}
        names = {str(s): s for s in self._coords}
        owner, parts = {}, {}
        for name, members in items:
            members = (members,) if isinstance(members, (str, sp.Symbol)) else tuple(members)
            ids = []
            for m in members:
                s = names.get(m) if isinstance(m, str) else m
                if s not in index:
                    raise InputError(f"group {name!r}: {m} is not a coordinate")
                if s in owner:
                    raise InputError(f"{m} is in two groups")
                owner[s] = name
                ids.append(index[s])
            parts[str(name)] = ids
        if len(owner) != len(self._coords):
            raise InputError("the groups must cover every coordinate")
        C = self._C
        for i, j in itertools.combinations(range(len(self._coords)), 2):
            if owner[self._coords[i]] != owner[self._coords[j]] and not _is_zero(C[i, j]):
                raise InputError(f"C is not shown block diagonal for these groups: Γ[{self._coords[i]}, {self._coords[j]}] "
                                 f"= {C[i, j]}")
        fe, fc = self._f(f, "f")
        x = self._coords
        out = {}
        for name, ids in parts.items():
            if quantity == "gamma":
                terms = [C[i, j] * sp.diff(fe, x[i]) * sp.diff(fe, x[j]) for i in ids for j in ids]
            else:
                terms = [self._b[i] * sp.diff(fe, x[i]) for i in ids]
                terms += [sp.Rational(1, 2) * C[i, j] * sp.diff(fe, x[i], x[j]) for i in ids for j in ids]
            out[name] = self._make(sp.Add(*terms), fc)
        return out

    def __repr__(self) -> str:
        return f"LocalOperator(coords={self._coords}, diffusion={self._C.tolist()}, drift=" \
               f"{None if self._b is None else list(self._b)})"


def _is_seq(v):
    return isinstance(v, (list, tuple)) or (isinstance(v, np.ndarray) and v.ndim > 0)


def _is_zero(e):
    """e is shown 0: structurally, after expansion, or by simplify (internal)."""
    e = sp.sympify(e)
    if e == 0:
        return True
    try:
        return sp.expand(e) == 0 or sp.simplify(e) == 0
    except Exception:  # noqa: BLE001 — SymPy may fail on an expression: not shown
        return False


# ======================================================================================================================
# Equality on a domain
# ======================================================================================================================
_PROBES = [sp.Rational(n, d) for n, d in ((1, 3), (1, 2), (2, 3), (1, 1), (3, 2), (2, 1), (3, 1), (5, 7), (7, 5),
                                          (-1, 3), (-1, 2), (-1, 1), (-2, 1), (-3, 2), (1, 7), (5, 2), (-5, 7), (11, 3))]


def equal(f, g, *, domain) -> bool | None:
    """Whether f = g on the domain. ``True`` only when SymPy shows f − g = 0 there (``domain`` is a sequence of
    conditions; simple bounds on a symbol are passed to SymPy as assumptions); ``False`` when a point of the domain,
    where both are defined, gives a difference that SymPy shows nonzero at 50 digits; ``None`` otherwise. Points never
    prove an equality."""
    fe = f.expr if isinstance(f, Formula) else _sym(f, "f")
    ge = g.expr if isinstance(g, Formula) else _sym(g, "g")
    conds = list((domain,) if isinstance(domain, sp.Basic) else domain)
    for c in conds:
        if not isinstance(sp.sympify(c), sp.logic.boolalg.Boolean):
            raise InputError("domain must be a sequence of SymPy conditions")
    conds += list(f.conditions if isinstance(f, Formula) else _tree_conditions(fe))
    conds += list(g.conditions if isinstance(g, Formula) else _tree_conditions(ge))
    conds = _unique(conds)
    diff = fe - ge
    if _is_zero(diff) or _is_zero(_refined(diff, conds)):
        return True
    free = sorted(diff.free_symbols | {s for c in conds for s in c.free_symbols}, key=str)
    if not free:
        return None
    tried = 0
    for values in itertools.product(_PROBES, repeat=len(free)):
        tried += 1
        if tried > 400:
            break
        point = dict(zip(free, values))
        try:
            if not all(_decide(c, point) is True for c in conds):
                continue
            v = sp.N(diff.subs(point), 50)
        except Exception:  # noqa: BLE001 — a point SymPy cannot evaluate: try another
            continue
        if v.is_number and v.is_real and not v.has(sp.nan, sp.zoo, sp.oo, -sp.oo) and abs(v) > sp.Float(10) ** -40:
            if _nonzero(diff.subs(point)):
                return False
    return None


def _nonzero(v):
    """The number v is shown nonzero: by SymPy, or at 100 digits as well as at 50 (internal)."""
    try:
        if v.is_zero is False:
            return True
        w = sp.N(v, 100)
        return bool(w.is_real and abs(w) > sp.Float(10) ** -80)
    except Exception:  # noqa: BLE001
        return False


def _refined(e, conds):
    """e under the bounds of conds that SymPy takes as assumptions (internal)."""
    facts = []
    for c in conds:
        if isinstance(c, sp.core.relational.Relational) and c.rhs == 0 and c.lhs.is_Symbol:
            q = {sp.StrictGreaterThan: sp.Q.positive, sp.GreaterThan: sp.Q.nonnegative,
                 sp.StrictLessThan: sp.Q.negative, sp.LessThan: sp.Q.nonpositive, sp.Unequality: sp.Q.nonzero}.get(type(c))
            if q is not None:
                facts.append(q(c.lhs))
    if not facts:
        return e
    try:
        return sp.refine(e, sp.And(*facts))
    except Exception:  # noqa: BLE001
        return e


# ======================================================================================================================
# The tracer
# ======================================================================================================================
_ONE_ARG = {np.exp: (sp.exp, None), np.expm1: (lambda u: sp.exp(u) - 1, None), np.log: (sp.log, lambda u: (u > 0,)),
            np.log1p: (lambda u: sp.log(1 + u), lambda u: (1 + u > 0,)),
            np.log2: (lambda u: sp.log(u) / sp.log(2), lambda u: (u > 0,)),
            np.log10: (lambda u: sp.log(u) / sp.log(10), lambda u: (u > 0,)), np.sqrt: (sp.sqrt, lambda u: (u > 0,)),
            np.sin: (sp.sin, None), np.cos: (sp.cos, None), np.tan: (sp.tan, lambda u: (sp.Ne(sp.cos(u), 0),)),
            np.arcsin: (sp.asin, lambda u: (u ** 2 < 1,)), np.arccos: (sp.acos, lambda u: (u ** 2 < 1,)),
            np.arctan: (sp.atan, None), np.sinh: (sp.sinh, None), np.cosh: (sp.cosh, None), np.tanh: (sp.tanh, None),
            np.arcsinh: (sp.asinh, None), np.arccosh: (sp.acosh, lambda u: (u > 1,)),
            np.arctanh: (sp.atanh, lambda u: (u ** 2 < 1,)), np.absolute: (sp.Abs, lambda u: (sp.Ne(u, 0),)),
            np.fabs: (sp.Abs, lambda u: (sp.Ne(u, 0),)), np.square: (lambda u: u ** 2, None),
            np.reciprocal: (lambda u: 1 / u, lambda u: (sp.Ne(u, 0),)), np.negative: (lambda u: -u, None),
            np.positive: (lambda u: u, None)}
try:                                                            # erf and erfc are ufuncs only with SciPy
    from scipy import special as _special
    _ONE_ARG[_special.erf] = (sp.erf, None)
    _ONE_ARG[_special.erfc] = (sp.erfc, None)
except ImportError:  # pragma: no cover - depends on the environment
    pass


class _Trace:
    __slots__ = ("conditions",)

    def __init__(self):
        self.conditions = []


class _Tracer:
    """A value of the tracer: a SymPy expression; the conditions go to the shared trace (internal)."""

    __slots__ = ("e", "t")
    __array_priority__ = 1000.0
    __hash__ = None

    def __init__(self, e, t):
        self.e, self.t = e, t

    def _lift(self, o):
        if isinstance(o, _Tracer):
            if o.t is not self.t:
                raise SymbolicTraceError("two traces are mixed")
            return o
        if isinstance(o, np.ndarray) and o.ndim == 0:
            o = o.item()
        if isinstance(o, sp.Basic) and not isinstance(o, sp.logic.boolalg.Boolean):
            return _Tracer(o, self.t)
        if isinstance(o, (bool, np.bool_)) or not isinstance(o, numbers.Number):
            raise SymbolicTraceError(f"the tracer meets an operand of type {type(o).__name__}, outside its closed list")
        if isinstance(o, numbers.Complex) and not isinstance(o, numbers.Real):
            raise SymbolicTraceError("the tracer meets a complex number")
        return _Tracer(_number(o), self.t)

    def _cond(self, *cs):
        self.t.conditions.extend(cs)

    def __add__(self, o):
        return _Tracer(self.e + self._lift(o).e, self.t)

    def __radd__(self, o):
        return _Tracer(self._lift(o).e + self.e, self.t)

    def __sub__(self, o):
        return _Tracer(self.e - self._lift(o).e, self.t)

    def __rsub__(self, o):
        return _Tracer(self._lift(o).e - self.e, self.t)

    def __mul__(self, o):
        return _Tracer(self.e * self._lift(o).e, self.t)

    def __rmul__(self, o):
        return _Tracer(self._lift(o).e * self.e, self.t)

    def __truediv__(self, o):
        o = self._lift(o)
        self._cond(sp.Ne(o.e, 0))
        return _Tracer(self.e / o.e, self.t)

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    def __pow__(self, o):
        o = self._lift(o)
        self._cond(*_pow_conditions(self.e, o.e) if not o.e.free_symbols else (self.e > 0,))
        return _Tracer(self.e ** o.e, self.t)

    def __rpow__(self, o):
        return self._lift(o).__pow__(self)

    def __neg__(self):
        return _Tracer(-self.e, self.t)

    def __pos__(self):
        return self

    def __abs__(self):
        self._cond(sp.Ne(self.e, 0))
        return _Tracer(sp.Abs(self.e), self.t)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            raise SymbolicTraceError(f"the tracer meets {ufunc.__name__}.{method} with keywords, outside its closed list")
        if len(inputs) == 1 and ufunc in _ONE_ARG:
            fn, conds = _ONE_ARG[ufunc]
            if conds is not None:
                self._cond(*conds(self.e))
            return _Tracer(fn(self.e), self.t)
        if len(inputs) == 2:
            a, b = (self._lift(t) for t in inputs)
            if ufunc is np.add:
                return a + b
            if ufunc is np.subtract:
                return a - b
            if ufunc is np.multiply:
                return a * b
            if ufunc in (np.divide, np.true_divide):
                return a / b
            if ufunc in (np.power, np.float_power):
                return a ** b
            if ufunc is np.arctan2:
                self._cond(sp.Or(b.e > 0, sp.Ne(a.e, 0)))
                return _Tracer(sp.atan2(a.e, b.e), self.t)
            if ufunc is np.hypot:
                self._cond(a.e ** 2 + b.e ** 2 > 0)
                return _Tracer(sp.sqrt(a.e ** 2 + b.e ** 2), self.t)
        raise SymbolicTraceError(f"the tracer meets numpy.{ufunc.__name__}, outside its closed list (comparisons, "
                                 "maximum, minimum, sign and other branches are not traced)")

    def _refuse(self, *a, **k):
        raise SymbolicTraceError("the tracer meets a comparison, a branch or a conversion to a number (float, int, "
                                 "math.*), outside its closed list")

    # no __float__ nor __int__: SymPy would call them to convert a tracer (float(t) and math.* still fail, with a
    # TypeError that expression() reports as a SymbolicTraceError)
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = __bool__ = __index__ = _refuse
    __round__ = __floor__ = __ceil__ = __trunc__ = __array__ = _refuse

    def __iter__(self):
        raise SymbolicTraceError("the tracer is a scalar: it cannot be iterated")


def expression(func, coords) -> Formula | tuple:
    """The formula of the Python function ``func`` of the coordinates ``coords`` (real symbols or names), by tracing:
    ``func`` is called once with tracer values. It may use the arithmetic operators, the NumPy ufuncs exp, expm1, log,
    log1p, log2, log10, sqrt, sin, cos, tan, arcsin, arccos, arctan, arctan2, sinh, cosh, tanh, arcsinh, arccosh,
    arctanh, absolute, fabs, square, reciprocal, hypot, power, the functions of errorcalculus that reduce to them, SymPy
    numbers and constants, and erf and erfc when SciPy provides them as ufuncs. Anything else raises
    :class:`~errorcalculus.SymbolicTraceError`. The conditions met (divisors ≠ 0, arguments of logarithms and roots > 0,
    …) are collected before SymPy simplifies. A function returning a sequence gives a tuple of formulas."""
    x = _symbols(coords, "coords")
    if not callable(func):
        raise InputError("func must be a callable")
    t = _Trace()
    try:
        r = func(*[_Tracer(s, t) for s in x])
    except SymbolicTraceError:
        raise
    except Exception as exc:  # noqa: BLE001 — the function does not run on the tracer
        raise SymbolicTraceError(f"the function does not run on the tracer ({type(exc).__name__}: {exc}); it may use "
                                 "only the closed list of primitives") from exc

    def one(v):
        if isinstance(v, _Tracer):
            if v.t is not t:
                raise SymbolicTraceError("two traces are mixed")
            return Formula(v.e, t.conditions, x)
        if isinstance(v, sp.Basic) and not isinstance(v, sp.logic.boolalg.Boolean):
            return Formula(v, t.conditions, x)
        if isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_)):
            return Formula(_number(v), t.conditions, x)
        raise SymbolicTraceError(f"the function returns a {type(v).__name__}, not a traced value")

    if isinstance(r, (list, tuple)):
        return tuple(one(v) for v in r)
    return one(r)


# ======================================================================================================================
# Symbolic structures
# ======================================================================================================================
def _support(support, d, params):
    """((lo, hi), …) as SymPy numbers (±oo allowed) (internal)."""
    seq = tuple(support) if _is_seq(support) else None
    if seq is None:
        raise InputError("support must be a pair (low, high), or one pair per coordinate")
    if d == 1 and len(seq) == 2 and not _is_seq(seq[0]):
        seq = (seq,)
    if len(seq) != d or any(not _is_seq(s) or len(tuple(s)) != 2 for s in seq):
        raise InputError(f"support must give {d} pairs (low, high)")
    out = []
    for lo, hi in seq:
        lo = sp.sympify(lo) if isinstance(lo, sp.Basic) else (sp.oo if lo == math.inf else -sp.oo if lo == -math.inf
                                                                else _number(lo))
        hi = sp.sympify(hi) if isinstance(hi, sp.Basic) else (sp.oo if hi == math.inf else -sp.oo if hi == -math.inf
                                                                else _number(hi))
        for e in (lo, hi):
            if e.free_symbols - set(params):
                raise InputError("the support uses symbols that are not declared parameters")
        if (hi > lo) is sp.false:
            raise InputError("each pair of the support must have low < high")
        out.append((lo, hi))
    return tuple(out)


def _interior(x, box):
    out = []
    for s, (lo, hi) in zip(x, box):
        if lo != -sp.oo:
            out.append(s > lo)
        if hi != sp.oo:
            out.append(s < hi)
    return out


class SymbolicStructure(LocalOperator):
    """A symbolic error structure: a law of density ``density`` (up to a constant) on the box ``support``, the diffusion
    C, and the drift deduced from them, aⱼ = ½ Σᵢ (∂ᵢCᵢⱼ + Cᵢⱼ ∂ᵢp / p) (Bouleau 2003, (1) p. 33; d = 1: (pC)′/(2p)).
    Built by :func:`structure_from_density`, :func:`structure_from_drift` or :meth:`image`; every formula carries the
    interior of the support and p > 0 among its conditions. ``boundary_flux[i]`` is the row p·(Cᵢ₁, …, C_id): the
    conormal flux of f through a side normal to eᵢ is its product with ∇f on the side. ``assumptions``: the status of
    each hypothesis ("checked", "declared", "not established"); the boundary, the closure and the normalisation are
    left to the numeric structure (:meth:`to_numeric`), not settled here."""

    def __init__(self, coords, *, density, diffusion, drift, support, parameters=(), domain=(), assumptions=None,
                 origin=None):
        x = _symbols(coords, "coords")
        params = _symbols(parameters, "parameters")
        box = _support(support, len(x), params)
        p = _sym(density, "density")
        _check_free(p, x + params, "density")
        dom = tuple((domain,) if isinstance(domain, sp.Basic) else domain) + tuple(_interior(x, box)) + (p > 0,)
        super().__init__(x, diffusion=diffusion, drift=drift, domain=dom, parameters=params)
        self._p, self._box = p, box
        self._assumptions = dict(assumptions or {})
        self._origin = origin

    @property
    def density(self):
        """p, up to a constant."""
        return self._p

    @property
    def support(self) -> tuple:
        return self._box

    @property
    def boundary_flux(self) -> tuple:
        d = self.dim
        return tuple(tuple(self._p * self._C[i, j] for j in range(d)) for i in range(d))

    @property
    def assumptions(self) -> dict:
        return dict(self._assumptions)

    def __repr__(self) -> str:
        return f"SymbolicStructure(coords={self._coords}, density={self._p}, diffusion={self._C.tolist()}, " \
               f"support={self._box})"

    # --- conversion -----------------------------------------------------------------------------------------------
    def _values(self, parameter_values):
        names = {str(s): s for s in self._params}
        unknown = set(parameter_values) - set(names)
        if unknown:
            raise InputError(f"unknown parameters: {sorted(unknown)}")
        missing = set(names) - set(parameter_values)
        if missing:
            raise InputError(f"a value is needed for the parameters {sorted(missing)}")
        return {names[k]: _number(v) if not isinstance(v, sp.Basic) else v for k, v in parameter_values.items()}

    def to_numeric(self, **parameter_values):
        """The structure of :mod:`errorcalculus.structures` with the parameters fixed first:
        :meth:`errorcalculus.structures.ErrorStructure.from_density` with p and C as NumPy functions (``from_drift`` for a structure built from
        a drift, ``image`` of the numeric source for an image), which checks and normalises them."""
        vals = self._values(parameter_values)
        if self._origin is not None:
            kind = self._origin[0]
            if kind == "drift":
                _, c, a = self._origin
                return _st.ErrorStructure.from_drift(_scalar_fn(c.subs(vals), self._coords),
                                                     _scalar_fn(a.subs(vals), self._coords),
                                                     support=_float_box(self._box, vals)[0])
            if kind == "image":
                _, source, phi, psi = self._origin
                S = source.to_numeric(**{str(k): v for k, v in vals.items() if k in source._params})
                extra = {} if self.dim == 1 else {"support": _float_box(self._box, vals)}
                return S.image(_vector_fn([e.subs(vals) for e in phi], source._coords),
                               inverse=_vector_fn([e.subs(vals) for e in psi], self._coords), **extra)
        box = _float_box(self._box, vals)
        p = _scalar_fn(self._p.subs(vals), self._coords)
        d = self.dim
        if d == 1:
            return _st.ErrorStructure.from_density(p, _scalar_fn(self._C[0, 0].subs(vals), self._coords), support=box[0])
        return _st.ErrorStructure.from_density(p, _matrix_fn(self._C.subs(vals), self._coords), support=box)

    # --- images -----------------------------------------------------------------------------------------------------
    def image(self, phi, *, inverse, coords=None) -> SymbolicStructure:
        """The image by a diffeomorphism y = φ(x) of the support onto its image (Bouleau 2003, § IV.1, p. 51–56; Bouleau
        and Hirsch 1991, ch. V, prop. 1.1.7, p. 189): C_Y = (J C Jᵀ)∘ψ, b_Y = (ℒφ)∘ψ, p_Y = (p∘ψ)·abs(det Dψ).
        ``phi``: d expressions of the coordinates (or a callable, traced); ``inverse``: ψ, d expressions of the new
        coordinates ``coords`` (default: y, or y1, …, yd). ψ∘φ = identity is checked by :func:`equal`
        (:class:`~errorcalculus.TransportError` on a counterexample; "declared" when it is not shown). The support of
        the image is computed for a map acting coordinate by coordinate (the images of the ends); otherwise it is
        refused (:class:`~errorcalculus.StructureError`: the image support is not a box)."""
        if self._b is None:
            raise InputError("the image needs the drift of the source")
        d, x = self.dim, self._coords
        if coords is None:
            coords = ("y",) if d == 1 else tuple(f"y{k + 1}" for k in range(d))
        y = _symbols(coords, "coords")
        if set(y) & set(self._params):
            raise InputError("a new coordinate is also a parameter")
        ph = self._map(phi, x, "phi")
        ps = self._map(inverse, y, "inverse")
        sub = dict(zip(x, ps))
        conds_phi = [c for e in ph for c in _tree_conditions(e)]
        conds_psi = [c for e in ps for c in _tree_conditions(e)]
        status = "checked"
        for k in range(d):
            comp = ps[k].subs(dict(zip(y, ph)))
            r = equal(comp, x[k], domain=self._domain + self._coef_conditions + tuple(conds_phi))
            if r is False:
                raise TransportError(f"inverse is not the inverse of phi: ψ(φ(x)) ≠ x for coordinate {k + 1}")
            if r is None:
                status = "declared"
        J = sp.Matrix([[sp.diff(ph[k], x[i]) for i in range(d)] for k in range(d)])
        CY = (J * self._C * J.T).subs(sub)
        bY = [self.local_bias(Formula(ph[k], conds_phi, x + self._params)).expr.subs(sub) for k in range(d)]
        Jpsi = sp.Matrix([[sp.diff(ps[k], y[i]) for i in range(d)] for k in range(d)])
        det = Jpsi.det()
        pY = self._p.subs(sub) * sp.Abs(det)
        box = []
        for k in range(d):
            others = set(x) - {x[k]}
            if ph[k].free_symbols & others:
                raise StructureError("the image support is not a box: phi does not act coordinate by coordinate")
            lo, hi = self._box[k]
            ends = [sp.limit(ph[k], x[k], lo, "+"), sp.limit(ph[k], x[k], hi, "-")]
            if any(e.has(sp.nan, sp.zoo) for e in ends):
                raise StructureError("the image support is not a box: the images of the ends are not defined")
            box.append((sp.Min(*ends), sp.Max(*ends)))
        dom = [c.subs(sub) for c in self._domain + self._coef_conditions + tuple(conds_phi)] + conds_psi + \
              [sp.Ne(det, 0)]
        A = dict(self._assumptions)
        A["inverse"] = status
        return SymbolicStructure(y, density=pY, diffusion=CY, drift=bY, support=box, parameters=self._params,
                                 domain=[c for c in dom if c is not sp.true], assumptions=A,
                                 origin=("image", self, tuple(ph), tuple(ps)))

    def _map(self, m, x, what):
        if callable(m) and not isinstance(m, sp.Basic):
            F = expression(m, x)
            F = F if isinstance(F, tuple) else (F,)
            out = [f.expr for f in F]
        else:
            out = [_sym(t, what) for t in ((m,) if not _is_seq(m) else m)]
        if len(out) != self.dim:
            raise InputError(f"{what} must have {self.dim} components")
        for e in out:
            _check_free(e, tuple(x) + self._params, what)
        return out


def structure_from_density(p, c, coords, *, support, parameters=(), domain=()) -> SymbolicStructure:
    """The symbolic structure of density p (up to a constant) and diffusion c on ``support`` (a pair, or one pair per
    coordinate; ±oo allowed), with the drift deduced, aⱼ = ½ Σᵢ (∂ᵢcᵢⱼ + cᵢⱼ ∂ᵢp / p). ``p`` and ``c`` are SymPy
    expressions (a matrix for d ≥ 2); :meth:`SymbolicStructure.to_numeric` gives
    :meth:`errorcalculus.structures.ErrorStructure.from_density` of the same functions."""
    x = _symbols(coords, "coords")
    params = _symbols(parameters, "parameters")
    d = len(x)
    pe = _sym(p, "p")
    C = LocalOperator._matrix(c, d)
    a = [sp.Rational(1, 2) * sp.Add(*[sp.diff(C[i, j], x[i]) + C[i, j] * sp.diff(pe, x[i]) / pe for i in range(d)])
         for j in range(d)]
    return SymbolicStructure(x, density=pe, diffusion=C, drift=a, support=support, parameters=params, domain=domain,
                             assumptions={"symmetric": "checked", "density_positive": "condition",
                                          "closure_and_boundary": "left to to_numeric"})


def structure_from_drift(c, a, coord, *, support, parameters=(), domain=()) -> SymbolicStructure:
    """The symbolic structure with Γ[I] = c and A[I] = a.

    Dimension 1 (Bouleau 2003, § V.1.3, lemma p. 72–73, with its conditions corrected): p ∝ exp(∫ 2a/c)/c, the integral
    computed by SymPy (:class:`~errorcalculus.InputError` when it cannot). The three conditions of the corrected lemma —
    ∫(1 + x²) p < ∞, ∫ c p < ∞ (the energy of I) and ∫ a² p < ∞ — are given a status from SymPy's integrals ("checked",
    "refuted", "not established"); :meth:`SymbolicStructure.to_numeric` gives
    :meth:`errorcalculus.structures.ErrorStructure.from_drift`, which evaluates them by quadrature and refuses the bias
    of I when one is not established.

    Dimension d ≥ 2, on a box: 2a − div c = c ∇log p, so c⁻¹(2a − div c) must be a gradient (on a box, a field whose
    cross derivatives agree is one); its potential V gives p = exp V. A field not shown to be a gradient, or a potential
    SymPy cannot integrate, raises :class:`~errorcalculus.InputError`; det c ≠ 0 joins the conditions. The
    normalisation and the boundary are left to :meth:`SymbolicStructure.to_numeric` (``from_density`` of p and c).
    The drift of the structure is ``a`` itself."""
    x = _symbols(coord, "coord")
    params = _symbols(parameters, "parameters")
    if len(x) >= 2:
        return _from_drift_d(c, a, x, support, params, domain)
    s = x[0]
    ce, ae = _sym(c, "c"), _sym(a, "a")
    for e, nm in ((ce, "c"), (ae, "a")):
        _check_free(e, x + params, nm)
    try:
        V = sp.integrate(2 * ae / ce, s)
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"SymPy cannot integrate 2a/c ({exc})") from exc
    if V.has(sp.Integral):
        raise InputError("SymPy cannot integrate 2a/c in closed form")
    p = sp.exp(V) / ce
    box = _support(support, 1, params)
    lo, hi = box[0]
    status = {}
    for name, integrand in (("normalizable", (1 + s ** 2) * p), ("identity_energy_finite", ce * p),
                            ("drift_in_L2", ae ** 2 * p)):
        status[name] = _integral_status(integrand, s, lo, hi)
    S = SymbolicStructure(x, density=p, diffusion=ce, drift=(ae,), support=support, parameters=params, domain=domain,
                          assumptions=status, origin=("drift", ce, ae))
    return S


def _from_drift_d(c, a, x, support, params, domain):
    d = len(x)
    C = LocalOperator._matrix(c, d)
    if not _is_seq(a) or len(tuple(a)) != d:
        raise InputError(f"a must have {d} entries")
    av = [_sym(t, "a") for t in a]
    for e in list(C) + av:
        _check_free(e, x + params, "c and a")
    det = C.det()
    if _is_zero(det):
        raise InputError("c is singular: not covered")
    div = [sp.Add(*[sp.diff(C[i, j], x[i]) for i in range(d)]) for j in range(d)]
    g = C.inv() * sp.Matrix([2 * av[j] - div[j] for j in range(d)])
    g = [sp.simplify(t) for t in g]
    for i, j in itertools.combinations(range(d), 2):
        if not _is_zero(sp.diff(g[i], x[j]) - sp.diff(g[j], x[i])):
            raise InputError(f"c⁻¹(2a − div c) is not shown to be a gradient (cross derivatives {i + 1}, {j + 1}): no "
                             "density has this drift, or SymPy cannot show it")
    V = sp.Integer(0)
    for k in range(d):
        h = sp.simplify(g[k] - sp.diff(V, x[k]))
        if h.free_symbols & set(x[:k]):
            raise InputError("the potential of c⁻¹(2a − div c) cannot be built")
        try:
            I = sp.integrate(h, x[k])
        except Exception as exc:  # noqa: BLE001
            raise InputError(f"SymPy cannot integrate the potential ({exc})") from exc
        if I.has(sp.Integral):
            raise InputError("SymPy cannot integrate the potential in closed form")
        V = V + I
    for k in range(d):
        if not _is_zero(sp.diff(V, x[k]) - g[k]):
            raise InputError("the potential found does not have the gradient c⁻¹(2a − div c)")
    p = sp.exp(V)
    dom = tuple((domain,) if isinstance(domain, sp.Basic) else domain) + (sp.Ne(det, 0),)
    return SymbolicStructure(x, density=p, diffusion=C, drift=av, support=support, parameters=params, domain=dom,
                             assumptions={"gradient": "checked", "symmetric": "checked",
                                          "closure_and_boundary": "left to to_numeric"})


def _integral_status(e, s, lo, hi):
    try:
        v = sp.integrate(e, (s, lo, hi), conds="none")
    except Exception:  # noqa: BLE001
        return "not established"
    if v.has(sp.Integral) or v.has(sp.nan):
        return "not established"
    if v in (sp.oo, -sp.oo, sp.zoo):
        return "refuted"
    if v.is_finite and not v.free_symbols:
        return "checked"
    return "not established"


# --- NumPy functions of the expressions ------------------------------------------------------------------------------
def _float_box(box, vals):
    out = []
    for lo, hi in box:
        pair = []
        for e in (lo, hi):
            e = sp.sympify(e).subs(vals)
            if e.free_symbols:
                raise InputError("the support depends on parameters without a value")
            pair.append(math.inf if e == sp.oo else -math.inf if e == -sp.oo else float(e))
        out.append(tuple(pair))
    return tuple(out)


def _numpy(e, x):
    if e.free_symbols - set(x):
        raise InputError(f"a parameter has no value in {e}")
    return sp.lambdify(x, e, modules="numpy")


def _scalar_fn(e, x):
    f = _numpy(e, x)

    def fn(*a):
        v = f(*a)
        if a and isinstance(a[0], np.ndarray) and np.ndim(v) == 0:
            return np.full(np.shape(a[0]), float(v))
        return v

    return fn


def _matrix_fn(M, x):
    fs = [[_scalar_fn(M[i, j], x) for j in range(M.shape[1])] for i in range(M.shape[0])]

    def fn(*a):
        return [[f(*a) for f in row] for row in fs]

    return fn


def _vector_fn(es, x):
    fs = [_scalar_fn(e, x) for e in es]
    if len(fs) == 1:
        return fs[0]

    def fn(*a):
        return tuple(f(*a) for f in fs)

    return fn
