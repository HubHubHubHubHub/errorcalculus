"""errorcalculus.symbolic: the formal layer (provisional API; optional, needs SymPy).

Γ and the local generator ℒ of a diffusion-type error structure, as SymPy expressions: the formal twin of
:class:`errorcalculus.BiasOperator` and of the coefficients of :class:`errorcalculus.structures.ErrorStructure`.

- :class:`LocalOperator`: coordinates x = (x₁, …, x_d), a diffusion matrix C(x) = (Γ[xᵢ, xⱼ]) and a drift b(x) =
  (A[xᵢ]), both **without the gauge** (the scale ε² is applied by the user, as in layer 1). ``gamma(f, g)`` =
  Σᵢⱼ Cᵢⱼ ∂ᵢf ∂ⱼg and ``local_bias(f)`` = Σᵢ bᵢ ∂ᵢf + ½ Σᵢⱼ Cᵢⱼ ∂ᵢⱼf (Bouleau 2003, (1) p. 33).
- :class:`Formula`: an expression and its **conditions**, the declared domain together with the conditions met in the
  expressions it comes from (a divisor ≠ 0, the argument of a logarithm or of a square root > 0, …), collected on every
  input as it is received, before any evaluation. Nothing is simplified unless asked (:meth:`Formula.simplify`).
  :meth:`Formula.evaluate` refuses a point outside the conditions: Γ of the absolute value has no value at 0, although
  the form is defined almost everywhere.
- Numbers are exact: an integer, a fraction, or the exact value of a binary float (Python, NumPy or SymPy floats alike).
- :func:`expression`: a Python function written with NumPy ufuncs, operators and the functions of errorcalculus, traced
  into a :class:`Formula`. Its conditions are collected **during** the trace, before SymPy simplifies (x/x gives 1 and
  keeps x ≠ 0). The operations on traced values form a closed list; any other operation on them (a comparison or a
  branch, ``float``, a function of ``math``, ``erf`` without SciPy, :mod:`errorcalculus.linalg`, a SymPy expression of
  the coordinates) raises :class:`~errorcalculus.SymbolicTraceError`, never a partial formula. Python code made of
  traced operations is traced (``math.prod``, a function given to :func:`errorcalculus.wrap` and called without
  quantities). **Not seen**: an inspection of the type of the argument (``isinstance``, ``np.isscalar``, ``type``); a
  function that chooses its branch that way is outside what can be traced, and this is not detected. A float constant
  enters as the exact value of the float: ((x + 2⁵⁴) − 2⁵⁴)² traces to x², while the floating-point engine computes it
  with x absorbed by 2⁵⁴.
- :func:`equal`: ``True`` only on a symbolic proof; ``False`` on a counterexample at an exact point of the domain, whose
  sign SymPy establishes; ``None`` otherwise. Values at points never prove an equality.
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
from ._functions import erf as _ec_erf
from ._functions import erfc as _ec_erfc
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


# ======================================================================================================================
# Numbers, expressions and their conditions
# ======================================================================================================================
def _number(v):
    """A Python number as an exact SymPy number: an integer, a fraction, or the exact value of a binary float
    (internal). Other types raise :class:`~errorcalculus.InputError`."""
    if isinstance(v, (bool, np.bool_)):
        raise InputError("a boolean is not a number here")
    if isinstance(v, numbers.Integral):
        return sp.Integer(int(v))
    if isinstance(v, numbers.Rational):
        return sp.Rational(int(v.numerator), int(v.denominator))
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not math.isfinite(v):
            raise InputError("a constant is not finite")
        return sp.Rational(v)
    raise InputError(f"a number of type {type(v).__name__} has no exact value here (give an int, a Fraction or a "
                     "float)")


def _exact(e):
    """e with its SymPy floats replaced by the exact values of their binaries (internal)."""
    fl = e.atoms(sp.Float)
    if not fl:
        return e
    bad = [f for f in fl if not f.is_finite]
    if bad:
        raise InputError("an expression has a float that is not finite")
    return e.xreplace({f: sp.Rational(f) for f in fl})


def _integral(ex):
    """A finite number of integer value (2, or the float 2.0) (internal)."""
    return bool(ex.is_Number and ex.is_finite and sp.Rational(ex).q == 1)


def _pow_conditions(base, ex):
    """The conditions of base**ex (twice differentiable): base > 0 for a non-integer or variable exponent, base ≠ 0 for
    a negative integer one (internal)."""
    if _integral(ex):
        return (sp.Ne(base, 0),) if ex < 0 else ()
    return (base > 0,)


def _tree_conditions(e, strict=True):
    """The conditions met in the tree of a SymPy expression as it is (internal). ``strict``: a function outside the
    closed list raises :class:`~errorcalculus.InputError`; otherwise it is passed over (its own conditions unknown)."""
    out = []
    for node in sp.preorder_traversal(e):
        if isinstance(node, sp.Pow):
            out += _pow_conditions(*node.args)
        elif isinstance(node, sp.Function):
            rule = _FUNCTIONS.get(type(node))
            if rule is not None and len(node.args) != 1:       # log(a, b) left unevaluated, and the like
                if strict:
                    raise InputError(f"the expression uses {type(node).__name__} with {len(node.args)} arguments: the "
                                     "functions of the closed list take one")
                continue
            if rule is None:
                if isinstance(node, sp.atan2):
                    yy, xx = node.args
                    out.append(sp.Or(xx > 0, sp.Ne(yy, 0)))
                    continue
                if strict:
                    raise InputError(f"the expression uses {type(node).__name__}, outside the closed list of the formal "
                                     "layer (branches, Piecewise, Max, Min, sign and the like are not differentiable "
                                     "everywhere)")
                continue
            out += rule(node.args[0])
        elif strict and (isinstance(node, (sp.Piecewise, sp.Max, sp.Min))
                         or (isinstance(node, sp.Basic) and node.is_Relational)):
            raise InputError(f"the expression uses {type(node).__name__}: a branch, outside the closed list of the formal "
                             "layer")
        elif strict and not _in_grammar(node):
            raise InputError(f"the expression uses {node} ({type(node).__name__}), outside the grammar of the formal layer "
                             "(symbols, finite numbers, pi, e, sums, products, powers and the functions of the closed "
                             "list)")
    return out


def _in_grammar(node):
    """A node that is not a power nor a function may be a symbol, a finite number, a constant such as pi or e, a sum or
    a product (internal)."""
    if isinstance(node, (sp.Symbol, sp.Add, sp.Mul)) or node in (sp.pi, sp.E):
        return True
    return bool(node.is_Number and node.is_finite)


# Conditions of DEFINITION (a real finite value), not of differentiability: |u| needs nothing.
_DEFINED = {
    sp.exp: lambda u: (), sp.sin: lambda u: (), sp.cos: lambda u: (), sp.atan: lambda u: (), sp.sinh: lambda u: (),
    sp.cosh: lambda u: (), sp.tanh: lambda u: (), sp.asinh: lambda u: (), sp.erf: lambda u: (), sp.erfc: lambda u: (),
    sp.Abs: lambda u: (), sp.log: lambda u: (u > 0,), sp.tan: lambda u: (sp.Ne(sp.cos(u), 0),),
    sp.asin: lambda u: (u ** 2 <= 1,), sp.acos: lambda u: (u ** 2 <= 1,), sp.atanh: lambda u: (u ** 2 < 1,),
    sp.acosh: lambda u: (u >= 1,),
}


def _definition_conditions(e):
    """The conditions under which e has a real finite value (a power with a non-integer or variable exponent: base > 0,
    prudently), or None when a node has no known rule (internal)."""
    out = []
    for node in sp.preorder_traversal(e):
        if isinstance(node, sp.Pow):
            base, ex = node.args
            if _integral(ex):
                out += [sp.Ne(base, 0)] if ex < 0 else []
            else:
                out.append(base > 0)
        elif isinstance(node, sp.atan2):
            yy, xx = node.args
            out.append(sp.Or(xx > 0, sp.Ne(yy, 0)))
        elif isinstance(node, sp.Function):
            rule = _DEFINED.get(type(node))
            if rule is None or len(node.args) != 1:
                return None
            out += rule(node.args[0])
        elif not _in_grammar(node):
            return None
    return out


def _unique(conds):
    """The conditions without repetition and without those that hold trivially, in order (internal); a condition that
    is trivially false is kept (evaluation is refused everywhere)."""
    out = []
    for c in conds:
        c = sp.sympify(c)
        if c is sp.true or c in out:
            continue
        out.append(c)
    return tuple(out)


def _is_cond(v):
    """v is a condition (a relation, And, Or, Not, true, false), not an expression (a Symbol is both for SymPy)."""
    return isinstance(v, sp.logic.boolalg.Boolean) and not isinstance(v, sp.Expr)


def _is_seq(v):
    return isinstance(v, (list, tuple, sp.MatrixBase)) or (isinstance(v, np.ndarray) and v.ndim > 0)


def _as_list(v):
    return list(v) if not isinstance(v, sp.MatrixBase) else [t for t in v]


def _parts(value, what, strict=True):
    """(expression, conditions) of a received value: a :class:`Formula` (its conditions), a SymPy expression (the
    conditions of its tree as received, then its floats made exact) or a number (internal)."""
    if isinstance(value, Formula):
        return value.expr, value.conditions
    if isinstance(value, sp.Basic):
        if _is_cond(value):
            raise InputError(f"{what} must be an expression, not a condition")
        conds = _tree_conditions(value, strict)
        return _exact(value), tuple(_exact(sp.sympify(c)) for c in conds)
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Number):
        raise InputError(f"{what} must be a SymPy expression, a Formula or a number")
    return _number(value), ()


def _condition(c, what):
    c = sp.sympify(c)
    if not isinstance(c, sp.logic.boolalg.Boolean):
        raise InputError(f"{what} must be a sequence of SymPy conditions (relations)")
    return _exact(c)


def _received(c, what):
    """A condition received from the user, with the conditions of definition of the members of its relations, read on
    its tree as received, before its floats are made exact (internal; prudent under Or and Not)."""
    raw = sp.sympify(c)
    if not isinstance(raw, sp.logic.boolalg.Boolean):
        raise InputError(f"{what} must be a sequence of SymPy conditions (relations)")
    if isinstance(raw, sp.core.relational.Relational) and all(m.is_Symbol or m.is_Number for m in raw.args):
        return [_exact(raw)]                                   # nothing to read in the members of a plain relation
    extra, unknown = [], False
    for node in sp.preorder_traversal(raw):
        if isinstance(node, sp.core.relational.Relational):
            for m in (node.lhs, node.rhs):
                dc = _definition_conditions(m)
                unknown = unknown or dc is None
                extra += dc or []
    if unknown:                     # kept as received (its floats made exact, the tree not evaluated again), so that no
        with sp.evaluate(False):    # cancellation (0.0·cot x) removes the member whose definition is not known
            kept = _exact(raw)
        return [_exact(sp.sympify(e)) for e in extra] + [kept]
    return [_exact(sp.sympify(e)) for e in extra] + [_exact(raw)]


def _unknown_member(c) -> bool:
    """A relation of c has a member with no known rule of definition (internal)."""
    return any(_definition_conditions(m) is None for node in sp.preorder_traversal(c)
               if isinstance(node, sp.core.relational.Relational) for m in (node.lhs, node.rhs))


def _transport(c, sub):
    """The condition c with the free symbols of ``sub`` replaced (internal): a condition kept as received (a member
    of unknown definition) keeps its structure, not evaluated (0·cot x is not cancelled), its bound variables kept;
    the others by subs."""
    if _unknown_member(c):
        with sp.evaluate(False):                    # subs respects the bound variables (an index of a Sum); without
            return c.subs(sub, simultaneous=True)   # evaluation it cancels nothing on the way
    return c.subs(sub, simultaneous=True)


def _show(c) -> str:
    """c as text for a message, even where printing evaluates a pole (cot(0)) (internal)."""
    try:
        return str(c)
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — the printer evaluates a node
        try:
            return sp.srepr(c)
        except Warning:
            raise
        except Exception:  # noqa: BLE001
            return "a condition that cannot be printed"


def _symbols(coords, what, *, allow_one=True):
    """A tuple of real SymPy symbols (names give real symbols) (internal). Other assumptions of a symbol (positive,
    integer…) are kept and checked on each value given to it."""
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
    if len(set(out)) != len(out) or len({str(c) for c in out}) != len(out):
        raise InputError(f"{what}: a symbol (or a name) is repeated")
    return tuple(out)


def _check_free(e, allowed, what):
    extra = set(e.free_symbols) - set(allowed)
    if extra:
        raise InputError(f"{what} uses the symbols {sorted(map(str, extra))}, which are neither coordinates nor declared "
                         "parameters")


# --- exact decisions --------------------------------------------------------------------------------------------------
def _sign(d):
    """1, 0 or −1 when SymPy establishes the sign of the number d, None otherwise (internal)."""
    try:
        if d.is_zero:
            return 0
        if d.is_positive:
            return 1
        if d.is_negative:
            return -1
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — SymPy cannot decide
        return None
    return None


_REL = {sp.StrictGreaterThan: lambda s: s > 0, sp.GreaterThan: lambda s: s >= 0, sp.StrictLessThan: lambda s: s < 0,
        sp.LessThan: lambda s: s <= 0, sp.Equality: lambda s: s == 0, sp.Unequality: lambda s: s != 0}


def _decide(c, point):
    """True, False or None (undecided) for the condition c at the exact point, from signs that SymPy establishes
    (internal)."""
    # A connector is decided only when every member is: a member left undecided (undefined at the point, or of a sign
    # SymPy does not establish) leaves the whole condition undecided, whatever the other members say (no short circuit).
    if isinstance(c, (sp.And, sp.Or, sp.Not, sp.Implies, sp.Xor, sp.Equivalent)):
        rs = [_decide(a, point) for a in c.args]
        if None in rs:
            return None
        if isinstance(c, sp.Or):
            return any(rs)
        if isinstance(c, sp.And):
            return all(rs)
        if isinstance(c, sp.Not):
            return not rs[0]
        if isinstance(c, sp.Implies):                 # a ⇒ b is (not a) or b
            return (not rs[0]) or rs[1]
        return (sum(rs) % 2 == 1) if isinstance(c, sp.Xor) else (len(set(rs)) == 1)
    if isinstance(c, sp.core.relational.Relational):
        # xreplace, not subs(simultaneous=True): the latter turns 0·cot(x) into 0 before x is replaced, hiding a pole;
        # the bound variables (of a Sum, an Integral) are first renamed to fresh symbols, so the point does not reach them
        fresh = {}
        members = [_fresh_bound(m, fresh).xreplace(point) for m in (c.lhs, c.rhs)]
        if any(not _real_finite(m) for m in members):
            return None
        s = _sign(members[0] - members[1])
        return None if s is None else bool(_REL[type(c)](s))
    r = c.subs(point, simultaneous=True)
    if r is sp.true or r is True:
        return True
    if r is sp.false or r is False:
        return False
    return None


def _fresh_bound(e, fresh):
    """e with the variables bound by a Sum, a Product or an Integral renamed to fresh symbols (one per bound symbol,
    shared through ``fresh`` by the members of a condition), nothing evaluated, each in its scope: the body and, in the
    bounds of a limit, the variables of the limits outside it (written after it); the other symbols of the bounds
    belong to the enclosing scope and stay (internal)."""
    if not getattr(e, "args", ()):
        return e
    args = tuple(_fresh_bound(a, fresh) for a in e.args)
    with sp.evaluate(False):
        if isinstance(e, sp.concrete.expr_with_limits.ExprWithLimits):
            body, limits = args[0], args[1:]
            ren = {lim[0]: fresh.setdefault(lim[0], sp.Dummy(lim[0].name, **lim[0].assumptions0)) for lim in limits}
            out = []
            for k, lim in enumerate(limits):
                outer = {lm[0]: ren[lm[0]] for lm in limits[k + 1:]}
                out.append(sp.Tuple(ren[lim[0]], *[b.xreplace(outer) for b in lim[1:]]))
            return e.func(body.xreplace(ren), *out)
        return e if args == e.args else e.func(*args)


def _real_finite(v):
    """v is a number that SymPy establishes real and finite (internal)."""
    try:
        return not v.free_symbols and v.is_real is True and v.is_finite is True
    except Warning:
        raise
    except Exception:  # noqa: BLE001
        return False


def _holds(conditions, point):
    for c in conditions:
        r = _decide(c, point)
        if r is None:
            raise DomainError(f"the condition {_show(c)} cannot be decided at the point")
        if not r:
            return False
    return True


def _value(k, v):
    """The exact value given to the symbol named k: a real finite number, or :class:`~errorcalculus.DomainError`
    (internal)."""
    if isinstance(v, sp.Basic):
        if v.free_symbols:
            raise InputError(f"the value of {k} has free symbols")
        val = _exact(v)
        if not _real_finite(val):
            raise DomainError(f"the value {v} of {k} is not a real finite number")
        return val
    if isinstance(v, (float, np.floating)) and not math.isfinite(float(v)):
        raise DomainError(f"the value {v} of {k} is not a real finite number")
    return _number(v)


_SKIP = frozenset(("commutative", "complex", "hermitian", "antihermitian", "imaginary", "finite", "infinite", "real"))


def _check_assumptions(s, v):
    """The value v (exact) agrees with the assumptions of the symbol s, or :class:`~errorcalculus.DomainError`
    (internal)."""
    for key, flag in s.assumptions0.items():
        if key in _SKIP or key.startswith("extended_") or flag is None:
            continue
        got = getattr(v, "is_" + key, None)
        if got is None:
            raise DomainError(f"the value {v} of {s} cannot be checked against its assumption {key}={flag}")
        if bool(got) != bool(flag):
            raise DomainError(f"the value {v} of {s} contradicts its assumption {key}={flag}")


# ======================================================================================================================
# Formula
# ======================================================================================================================
class Formula:
    """An expression of the formal layer and its conditions (immutable).

    ``Formula(expr, conditions=())`` built by hand reads the tree of ``expr`` as received (a function outside the closed
    list raises :class:`~errorcalculus.InputError`), collects its conditions, adds ``conditions``, and makes the floats
    exact. ``expr``: a SymPy expression; ``conditions``: SymPy conditions, the
    declared domain together with the conditions collected on the expressions it comes from, before any
    simplification. The expression is meaningful where all the conditions hold. ``symbols``: the coordinates and
    parameters it may use."""

    __slots__ = ("_expr", "_conditions", "_symbols")

    def __init__(self, expr, conditions=(), symbols=None, *, _internal=False):
        try:
            object.__getattribute__(self, "_expr")
        except AttributeError:
            pass
        else:
            raise AttributeError("a Formula is immutable")
        if _internal:
            e, own = sp.sympify(expr), ()
        else:
            e, own = _parts(expr, "a Formula")                 # strict: the closed list, exact numbers
        if _is_cond(e):
            raise InputError("a Formula is an expression, not a condition")
        if _internal:
            conds = [_condition(c, "conditions") for c in conditions]
        else:
            conds = [cc for c in conditions for cc in _received(c, "conditions")]
        conds += list(own)
        object.__setattr__(self, "_expr", e)
        object.__setattr__(self, "_conditions", _unique(conds))
        object.__setattr__(self, "_symbols", tuple(sorted(e.free_symbols, key=str)) if symbols is None
                           else tuple(symbols))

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
        raise AttributeError("a Formula is immutable")

    def __delattr__(self, name):
        raise AttributeError("a Formula is immutable")

    def __repr__(self) -> str:
        return f"Formula({self._expr}, conditions={self._conditions})"

    def __str__(self) -> str:
        if not self._conditions:
            return str(self._expr)
        return f"{self._expr}  where  {' & '.join(str(c) for c in self._conditions)}"

    def simplify(self) -> Formula:
        """The same formula with ``sympy.simplify`` applied to the expression; the conditions are kept as they are."""
        return Formula(sp.simplify(self._expr), self._conditions, self._symbols, _internal=True)

    def _point(self, values):
        syms = set(self._symbols) | self._expr.free_symbols
        for c in self._conditions:
            syms |= c.free_symbols
        names = {str(s): s for s in syms}
        unknown = set(values) - set(names)
        if unknown:
            raise InputError(f"unknown names: {sorted(unknown)}")
        needed = {str(s) for s in self._expr.free_symbols} | {str(s) for c in self._conditions for s in c.free_symbols}
        missing = needed - set(values)
        if missing:
            raise InputError(f"a value is needed for {sorted(missing)}")
        point = {}
        for k, v in values.items():
            val = _value(k, v)
            _check_assumptions(names[k], val)
            point[names[k]] = val
        return point

    def holds(self, **values) -> bool:
        """Whether every condition holds at the point (exact numbers; a float is taken as its exact value), decided from
        signs that SymPy establishes; :class:`~errorcalculus.DomainError` if a condition cannot be decided there, or if
        a value contradicts the assumptions of its symbol."""
        return _holds(self._conditions, self._point(values))

    def evaluate(self, **values) -> float:
        """The value at the point, as a float: the expression evaluated with 30 significant digits, then rounded.
        Every condition is checked first, exactly (:class:`~errorcalculus.DomainError` outside them, or where one cannot
        be decided); :class:`~errorcalculus.NonFiniteError` if the value is not a finite real number."""
        point = self._point(values)
        if not _holds(self._conditions, point):
            raise DomainError(f"the point is outside the conditions of the formula: {self._failed(point)}")
        v = sp.N(self._expr.subs(point, simultaneous=True), 30)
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
        return " ; ".join(_show(c) for c in self._conditions if _decide(c, point) is not True)


def _formula_of(f, coords, parameters, what):
    """(expression, conditions) of f: a Formula, a SymPy expression (conditions read on its tree as received), a
    number, or a callable (traced) (internal)."""
    if callable(f) and not isinstance(f, (sp.Basic, Formula)):
        F = expression(f, coords)
        if isinstance(F, tuple):
            raise InputError(f"{what} must have one value")
        e, conds = F.expr, F.conditions
    else:
        e, conds = _parts(f, what)
    _check_free(e, coords + parameters, what)
    return e, tuple(conds)


# ======================================================================================================================
# The local operator
# ======================================================================================================================
class LocalOperator:
    """The local operator of a diffusion: coordinates, a diffusion matrix C = (Γ[xᵢ, xⱼ]) and a drift b = (A[xᵢ]), as
    SymPy expressions of the coordinates and of the declared parameters, **without the gauge**.

    ``coords``: real symbols (or names); ``diffusion``: a d × d symmetric matrix (d = 1: one expression); entries may
    be expressions, :class:`Formula` objects or numbers; ``drift``: d entries (a sequence or a SymPy vector), or None
    (then :meth:`local_bias` refuses: give ``drift=0`` explicitly for a zero drift); ``domain``: conditions declared on
    the coordinates and parameters; ``parameters``: the other symbols allowed. A symbol that is neither raises
    :class:`~errorcalculus.InputError`. The conditions of the coefficients themselves (a square root, a logarithm, those
    of a Formula…) join every formula."""

    def __init__(self, coords, *, diffusion, drift=None, domain=(), parameters=(), _lenient=False):
        self._coords = _symbols(coords, "coords")
        self._params = _symbols(parameters, "parameters")
        if set(self._coords) & set(self._params) or {str(s) for s in self._coords} & {str(s) for s in self._params}:
            raise InputError("a symbol is both a coordinate and a parameter")
        d = len(self._coords)
        if d == 0:
            raise InputError("at least one coordinate")
        allowed = self._coords + self._params
        strict = not _lenient
        C, cc = self._matrix(diffusion, d, strict)
        for e in C:
            _check_free(e, allowed, "diffusion")
        for i in range(d):
            for j in range(i + 1, d):
                if not _is_zero(C[i, j] - C[j, i]):
                    raise StructureError(f"the diffusion matrix is not shown symmetric (entries {i}, {j})")
        self._C = C
        bc = []
        if drift is None:
            self._b = None
        else:
            b = _as_list(drift) if _is_seq(drift) else [drift]
            if len(b) != d:
                raise InputError(f"drift must have {d} entries")
            parts = [_parts(t, "drift", strict) for t in b]
            self._b = sp.Matrix([p[0] for p in parts])
            bc = [c for p in parts for c in p[1]]
            for e in self._b:
                _check_free(e, allowed, "drift")
        dom = (domain,) if isinstance(domain, sp.Basic) else tuple(domain)
        dom = tuple(_condition(c, "domain") for c in dom) if _lenient else \
            tuple(cc for c in dom for cc in _received(c, "domain"))
        for c in dom:
            _check_free(c, allowed, "domain")
        self._domain = _unique(dom)
        self._coef_conditions = _unique(list(cc) + bc)
        for c in self._coef_conditions:
            _check_free(c, allowed, "a condition of a coefficient")

    @staticmethod
    def _matrix(diffusion, d, strict=True):
        """(C, conditions of its entries) (internal)."""
        if d == 1 and not _is_seq(diffusion):
            e, c = _parts(diffusion, "diffusion", strict)
            return sp.Matrix([[e]]), list(c)
        rows = diffusion.tolist() if isinstance(diffusion, (sp.MatrixBase, np.ndarray)) else diffusion
        try:
            rows = [list(r) for r in rows]
        except TypeError:
            raise InputError("diffusion must be a d × d matrix of expressions") from None
        if len(rows) != d or any(len(r) != d for r in rows):
            raise InputError(f"diffusion must be a matrix {d} × {d}")
        parts = [[_parts(t, "diffusion", strict) for t in r] for r in rows]
        return sp.Matrix([[p[0] for p in r] for r in parts]), [c for r in parts for p in r for c in p[1]]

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
                       self._coords + self._params, _internal=True)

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
        whole. ``groups``: a mapping name → coordinates, with distinct text names, a partition of the coordinates. Only
        when C is shown block diagonal for these groups (an entry between two groups that is not shown 0 raises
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
            if not isinstance(name, str):
                raise InputError(f"group names must be texts (got {name!r})")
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
            parts[name] = ids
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


def _is_zero(e):
    """e is shown 0: structurally, after expansion, or by simplify (internal)."""
    e = sp.sympify(e)
    if e == 0:
        return True
    try:
        return sp.expand(e) == 0 or sp.simplify(e) == 0
    except Warning:
        raise
    except Exception:  # noqa: BLE001 — SymPy may fail on an expression: not shown
        return False


# ======================================================================================================================
# Equality on a domain
# ======================================================================================================================
_PROBES = [sp.Rational(n, d) for n, d in ((1, 3), (1, 2), (2, 3), (1, 1), (3, 2), (2, 1), (3, 1), (5, 7), (7, 5),
                                          (-1, 3), (-1, 2), (-1, 1), (-2, 1), (-3, 2), (1, 7), (5, 2), (-5, 7), (11, 3))]


def equal(f, g, *, domain) -> bool | None:
    """Whether f = g on the domain. ``True`` only when SymPy shows f − g = 0 there (``domain`` is a sequence of
    conditions; simple bounds on a symbol are passed to SymPy as assumptions); ``False`` when, at an exact point of the
    domain where both are defined, SymPy establishes that the difference is not 0; ``None`` otherwise. Points never
    prove an equality. Floats are taken at their exact values. f and g follow the grammar of the formal layer."""
    return _equal(f, g, domain, strict=True)


def _equal(f, g, domain, strict):
    """equal; ``strict=False`` for expressions the module has already read (internal)."""
    fe, fc = _parts(f, "f", strict=strict)
    ge, gc = _parts(g, "g", strict=strict)
    conds = [cc for c in ((domain,) if isinstance(domain, sp.Basic) else domain) for cc in _received(c, "domain")]
    conds = _unique(conds + list(fc) + list(gc))
    diff = fe - ge
    if _is_zero(diff) or _is_zero(_refined(diff, conds)):
        return True
    free = sorted(diff.free_symbols | {s for c in conds for s in c.free_symbols}, key=str)
    if not free:
        try:
            admissible = all(_decide(c, {}) is True for c in conds)
        except Warning:
            raise
        except Exception:  # noqa: BLE001
            admissible = False
        return False if admissible and _sign(diff) in (1, -1) else None
    tried = 0
    for values in itertools.product(_PROBES, repeat=len(free)):
        tried += 1
        if tried > 400:
            break
        point = dict(zip(free, values))
        try:
            for sym, val in point.items():
                _check_assumptions(sym, val)
            if not all(_decide(c, point) is True for c in conds):
                continue
            if _sign(diff.subs(point, simultaneous=True)) in (1, -1):
                return False
        except Warning:
            raise
        except Exception:  # noqa: BLE001 — a point SymPy cannot evaluate: try another
            continue
    return None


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
    except Warning:
        raise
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

    __slots__ = ("_x", "_tr")
    __array_priority__ = 1000.0
    __hash__ = None

    def __init__(self, e, t):
        object.__setattr__(self, "_x", e)
        object.__setattr__(self, "_tr", t)

    def _lift(self, o):
        if isinstance(o, _Tracer):
            if o._tr is not self._tr:
                raise SymbolicTraceError("two traces are mixed")
            return o
        if isinstance(o, np.ndarray) and o.ndim == 0:
            o = o.item()
        if isinstance(o, sp.Basic):
            if _is_cond(o) or o.free_symbols:
                raise SymbolicTraceError("a SymPy expression of symbols (or a condition) enters the trace: only "
                                         "constants may (write the function of its arguments only)")
            return _Tracer(_trace_constant(o), self._tr)
        if isinstance(o, numbers.Complex) and not isinstance(o, numbers.Real):
            raise SymbolicTraceError("the tracer meets a complex number")
        try:
            return _Tracer(_number(o), self._tr)
        except InputError as exc:
            raise SymbolicTraceError(f"the tracer meets an operand of type {type(o).__name__}, outside its closed "
                                     f"list ({exc})") from None

    def _cond(self, *cs):
        self._tr.conditions.extend(cs)

    def __add__(self, o):
        return _Tracer(self._x + self._lift(o)._x, self._tr)

    def __radd__(self, o):
        return _Tracer(self._lift(o)._x + self._x, self._tr)

    def __sub__(self, o):
        return _Tracer(self._x - self._lift(o)._x, self._tr)

    def __rsub__(self, o):
        return _Tracer(self._lift(o)._x - self._x, self._tr)

    def __mul__(self, o):
        return _Tracer(self._x * self._lift(o)._x, self._tr)

    def __rmul__(self, o):
        return _Tracer(self._lift(o)._x * self._x, self._tr)

    def __truediv__(self, o):
        o = self._lift(o)
        self._cond(sp.Ne(o._x, 0))
        return _Tracer(self._x / o._x, self._tr)

    def __rtruediv__(self, o):
        return self._lift(o).__truediv__(self)

    def __pow__(self, o):
        o = self._lift(o)
        self._cond(*(_pow_conditions(self._x, o._x) if not o._x.free_symbols else (self._x > 0,)))
        return _Tracer(self._x ** o._x, self._tr)

    def __rpow__(self, o):
        return self._lift(o).__pow__(self)

    def __neg__(self):
        return _Tracer(-self._x, self._tr)

    def __pos__(self):
        return self

    def __abs__(self):
        self._cond(sp.Ne(self._x, 0))
        return _Tracer(sp.Abs(self._x), self._tr)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__" or kwargs:
            raise SymbolicTraceError(f"the tracer meets {ufunc.__name__}.{method} with keywords, outside its closed list")
        if len(inputs) == 1 and ufunc in _ONE_ARG:
            fn, conds = _ONE_ARG[ufunc]
            if conds is not None:
                self._cond(*conds(self._x))
            return _Tracer(fn(self._x), self._tr)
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
                self._cond(sp.Or(b._x > 0, sp.Ne(a._x, 0)))
                return _Tracer(sp.atan2(a._x, b._x), self._tr)
            if ufunc is np.hypot:
                self._cond(a._x ** 2 + b._x ** 2 > 0)
                return _Tracer(sp.sqrt(a._x ** 2 + b._x ** 2), self._tr)
        raise SymbolicTraceError(f"the tracer meets numpy.{ufunc.__name__}, outside its closed list (comparisons, "
                                 "maximum, minimum, sign and other branches are not traced)")

    def _refuse(self, *a, **k):
        raise SymbolicTraceError("the tracer meets a comparison, a branch or a conversion to a number (float, int, "
                                 "math.*), outside its closed list")

    def _sympy_(self):                                  # SymPy operators then defer to the tracer; a SymPy function fails
        raise sp.SympifyError("a SymPy function is applied to a traced value: use the NumPy ufuncs (np.log, …)")

    # no __float__ nor __int__: float(t) and math.* fail with a TypeError that expression() reports
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = __bool__ = __index__ = _refuse
    __round__ = __floor__ = __ceil__ = __trunc__ = __array__ = _refuse

    def __setattr__(self, name, value):
        raise SymbolicTraceError("the tracer is immutable")

    def __iter__(self):
        raise SymbolicTraceError("the tracer is a scalar: it cannot be iterated")


def _trace_constant(o):
    """A SymPy constant met by the tracer: the grammar of the formal layer, a real finite value, its conditions true
    (internal; :class:`~errorcalculus.SymbolicTraceError` otherwise)."""
    try:
        e, conds = _parts(o, "a constant", strict=True)        # the tree as received, then made exact
    except InputError as exc:
        raise SymbolicTraceError(f"the tracer meets the constant {o}, outside the grammar ({exc})") from None
    if not (e.is_real is True and e.is_finite is True):
        raise SymbolicTraceError(f"the tracer meets the constant {o}, not shown to be a real finite number")
    try:
        ok = all(_decide(sp.sympify(c), {}) is True for c in conds)
    except Warning:
        raise
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        raise SymbolicTraceError(f"the tracer meets the constant {o}, whose conditions are not shown true")
    return e


def expression(func, coords) -> Formula | tuple:
    """The formula of the Python function ``func`` of the coordinates ``coords`` (real symbols or names), by tracing:
    ``func`` is called once with tracer values. The operations on them may be the arithmetic operators, the NumPy ufuncs
    exp, expm1, log, log1p, log2, log10, sqrt, sin, cos, tan, arcsin, arccos, arctan, arctan2, sinh, cosh, tanh,
    arcsinh, arccosh, arctanh, absolute, fabs, square, reciprocal, hypot, power, the functions of errorcalculus that
    reduce to them, constants (numbers, SymPy constants), and erf and erfc when SciPy provides them as ufuncs. Any other
    operation on a traced value raises :class:`~errorcalculus.SymbolicTraceError`. Not seen: an inspection of the type
    of the argument (see the module). The conditions met (divisors ≠ 0, arguments of logarithms and roots > 0, …) are
    collected before SymPy simplifies. A function returning a sequence gives a tuple of formulas."""
    x = _symbols(coords, "coords")
    if not callable(func):
        raise InputError("func must be a callable")
    t = _Trace()
    try:
        r = func(*[_Tracer(s, t) for s in x])
    except (SymbolicTraceError, Warning):
        raise                                               # a warning the user's filters turn into an error
    except Exception as exc:  # noqa: BLE001 — the function does not run on the tracer
        raise SymbolicTraceError(f"the function does not run on the tracer ({type(exc).__name__}: {exc}); it may use "
                                 "only the closed list of operations") from exc

    def one(v):
        if isinstance(v, _Tracer):
            if v._tr is not t:
                raise SymbolicTraceError("two traces are mixed")
            return Formula(v._x, t.conditions, x, _internal=True)
        if isinstance(v, sp.Basic) and not _is_cond(v) and not v.free_symbols:
            return Formula(_trace_constant(v), t.conditions, x, _internal=True)
        if isinstance(v, numbers.Number) and not isinstance(v, (bool, np.bool_)):
            try:
                return Formula(_number(v), t.conditions, x, _internal=True)
            except InputError as exc:
                raise SymbolicTraceError(str(exc)) from None
        raise SymbolicTraceError(f"the function returns a {type(v).__name__}, not a traced value or a constant")

    if isinstance(r, (list, tuple)):
        return tuple(one(v) for v in r)
    return one(r)


# ======================================================================================================================
# Symbolic structures
# ======================================================================================================================
def _support(support, d, params):
    """((lo, hi), …) as exact SymPy numbers (±oo allowed) (internal)."""
    seq = tuple(support) if _is_seq(support) else None
    if seq is None:
        raise InputError("support must be a pair (low, high), or one pair per coordinate")
    if d == 1 and len(seq) == 2 and not _is_seq(seq[0]):
        seq = (seq,)
    if len(seq) != d or any(not _is_seq(s) or len(tuple(s)) != 2 for s in seq):
        raise InputError(f"support must give {d} pairs (low, high)")

    def end(v):
        if isinstance(v, sp.Basic):
            return _exact(v)
        if isinstance(v, (float, np.floating)) and math.isinf(v):
            return sp.oo if v > 0 else -sp.oo
        return _number(v)

    out = []
    for lo, hi in seq:
        lo, hi = end(lo), end(hi)
        for e in (lo, hi):
            if e.free_symbols - set(params):
                raise InputError("the support uses symbols that are not declared parameters")
        if lo.is_extended_real is False or hi.is_extended_real is False:
            raise InputError("the bounds of the support must be real")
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


_SIGN_OF = {sp.StrictGreaterThan: "is_positive", sp.GreaterThan: "is_nonnegative", sp.StrictLessThan: "is_negative",
            sp.LessThan: "is_nonpositive", sp.Equality: "is_zero", sp.Unequality: "is_nonzero"}


def _rel_shown(rel, d):
    """The relation of type rel between d and 0 (d an expression of positive dummies) is shown true by SymPy, as it
    is, after together and factor, or after expansion (internal)."""
    for form in (lambda t: t, lambda t: sp.factor(sp.together(t)), sp.expand):
        try:
            if getattr(form(d), _SIGN_OF[rel]) is True:
                return True
        except Warning:
            raise
        except Exception:  # noqa: BLE001 — SymPy cannot decide this form
            continue
    return False


def _defined_on_box(c, x, box, vals=None):
    """Every relation of the condition c has both members shown defined, real and finite on the open box (internal),
    read on the condition as received."""
    if c in (sp.true, sp.false):
        return True
    if isinstance(c, (sp.And, sp.Or, sp.Not, sp.Implies, sp.Xor, sp.Equivalent)):
        return all(_defined_on_box(a, x, box, vals) for a in c.args)
    if not isinstance(c, sp.core.relational.Relational):
        return False
    for m in (c.lhs, c.rhs):
        dc = _definition_conditions(m)
        if dc is None or not all(_shown_on_box(sp.sympify(cc), x, box, vals) for cc in dc):
            return False
    return True


def _shown_on_box(c, x, box, vals=None):
    """The condition c is shown true on the whole open box (internal): a conjunction member by member, a disjunction by
    one of its members once every member is shown defined on the box; a relation, and the conditions of the trees of its two members, by writing each coordinate as
    (lo + hi·u)/(1 + u) (finite side), lo + u or hi − u (half-line), u > 0 — or, with the other variants, each
    coordinate with a finite lower bound as lo + u, or with a finite upper bound as hi − u. ``vals``: values of the
    parameters, substituted only after the definition of the members has been read on the condition as received."""
    if c is sp.true:
        return True
    if isinstance(c, sp.And):
        return all(_shown_on_box(a, x, box, vals) for a in c.args)
    if isinstance(c, sp.Or):
        return (all(_defined_on_box(a, x, box, vals) for a in c.args)
                and any(_shown_on_box(a, x, box, vals) for a in c.args))
    if isinstance(c, sp.Not) and isinstance(c.args[0], sp.core.relational.Relational):
        return _shown_on_box(c.args[0].negated, x, box, vals)     # not (a = b) is a ≠ b, not (a < b) is a ≥ b, …
    if not isinstance(c, sp.core.relational.Relational):
        return False
    for m in (c.lhs, c.rhs):                                  # both members defined, real and finite on the box
        dc = _definition_conditions(m)
        if dc is None:
            return False
        for cc in dc:
            if not _shown_on_box(sp.sympify(cc), x, box, vals):
                return False
    if vals:
        c = c.subs(vals, simultaneous=True)
        if c is sp.true:
            return True
        if not isinstance(c, sp.core.relational.Relational):
            return False
    u = [sp.Dummy(f"u{k}", positive=True) for k in range(len(x))]
    inside = {}
    for k, (s, (lo, hi)) in enumerate(zip(x, box)):
        if lo.is_finite and hi.is_finite:
            inside[s] = (lo + hi * u[k]) / (1 + u[k])
        elif lo.is_finite:
            inside[s] = lo + u[k]
        elif hi.is_finite:
            inside[s] = hi - u[k]
    variants = [inside, {}]
    variants.append({s: lo + u[k] for k, (s, (lo, hi)) in enumerate(zip(x, box)) if lo.is_finite})
    variants.append({s: hi - u[k] for k, (s, (lo, hi)) in enumerate(zip(x, box)) if hi.is_finite})
    d = c.lhs - c.rhs
    for v in variants:
        try:
            if _rel_shown(type(c), d.subs(v, simultaneous=True) if v else d):
                return True
        except Warning:
            raise
        except Exception:  # noqa: BLE001
            continue
    return False


_FACTORY = object()


class SymbolicStructure(LocalOperator):
    """A symbolic error structure: a law of density ``density`` (up to a constant) on the box ``support``, the diffusion
    C, and the drift of the law, aⱼ = ½ Σᵢ (∂ᵢCᵢⱼ + Cᵢⱼ ∂ᵢp / p) (Bouleau 2003, (1) p. 33; d = 1: (pC)′/(2p)).
    Built only by :func:`structure_from_density`, :func:`structure_from_drift` and :meth:`image`; every formula carries
    the interior of the support and p > 0 among its conditions. ``boundary_flux[i]`` is the row p·(Cᵢ₁, …, C_id): the
    conormal flux of f through a side normal to eᵢ is its product with ∇f on the side. ``assumptions``: the status of
    each hypothesis ("checked", "refuted", "declared", "not established"); the boundary, the closure and the
    normalisation are left to the numeric structure (:meth:`to_numeric`), not settled here."""

    def __init__(self, *args, _token=None, **kwargs):
        if _token is not _FACTORY:
            raise TypeError("a SymbolicStructure is built by structure_from_density, structure_from_drift or image")
        self._build(*args, **kwargs)

    def _build(self, coords, *, density, diffusion, drift, support, parameters=(), declared=(), domain=(),
               assumptions=None, origin=None, exempt=(), inputs=()):
        x = _symbols(coords, "coords")
        params = _symbols(parameters, "parameters")
        box = _support(support, len(x), params)
        p, pc = _parts(density, "density", strict=False)
        _check_free(p, x + params, "density")
        declared = tuple(cc for c in ((declared,) if isinstance(declared, sp.Basic) else declared)
                         for cc in _received(c, "domain"))
        dom = declared + tuple(domain) + tuple(pc) + tuple(_interior(x, box)) + (p > 0,)
        LocalOperator.__init__(self, x, diffusion=diffusion, drift=drift, domain=dom, parameters=params, _lenient=True)
        self._p, self._box, self._declared = p, box, _unique(declared)
        # carried by the numeric structure: the interior of the box, p > 0 and p ≠ 0 (for an image, p∘ψ > 0)
        # a received condition (declared, or carried by an input) is never exempted, whatever it reads
        self._inputs = _unique(list(self._declared) + [sp.sympify(c) for c in inputs])
        self._exempt = set(_unique(list(_interior(x, box)) + [p > 0, sp.Ne(p, 0)] + list(exempt))) - set(self._inputs)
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
        out = {}
        for k, v in parameter_values.items():
            val = _value(k, v)
            _check_assumptions(names[k], val)
            out[names[k]] = val
        return out

    def to_numeric(self, **parameter_values):
        """The structure of :mod:`errorcalculus.structures` with the parameters fixed first:
        :meth:`errorcalculus.structures.ErrorStructure.from_density` with p and C as NumPy functions (``from_drift``
        for a structure built from a drift, ``image`` of the numeric source for an image), which checks and normalises
        them. Only the conditions that the module adds itself, and that no input carries, are not checked here: the
        interior of the box, and p > 0 (the convention of the drift, ∂ log p; the numeric structure evaluates Γ even
        where p vanishes, a null set, where the formula refuses). Every other condition — the declared domain, those of the coefficients, of
        the density, of the maps of an image — must be shown true on the whole box, its members defined there, or
        :class:`~errorcalculus.InputError` (narrow the support instead)."""
        vals = self._values(parameter_values)
        box_v = [(lo.subs(vals), hi.subs(vals)) for lo, hi in self._box]
        for c in _unique(self._domain + self._coef_conditions):
            if c in self._exempt:
                continue
            if not _shown_on_box(c, self._coords, box_v, vals):
                raise InputError(f"the condition {_show(c)} is not shown on the whole support: the numeric structure cannot "
                                 "carry it; narrow the support instead")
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
        ``phi``: d entries (expressions, Formula objects, or a callable, traced) of the coordinates; ``inverse``: ψ,
        likewise of the new coordinates ``coords`` (default: y, or y1, …, yd). Their conditions are carried (those of φ
        through ψ). ψ∘φ = identity is checked by :func:`equal` (:class:`~errorcalculus.TransportError` on a
        counterexample; "declared" when it is not shown). The support of the image is computed for a map acting
        coordinate by coordinate up to a permutation (the images of the ends); otherwise
        :class:`~errorcalculus.StructureError` (not handled). When the source carries the statuses of the corrected
        lemma (a structure built from a drift), they are computed again for the coordinate of the image in dimension
        1, and are "not established" in dimension ≥ 2."""
        if self._b is None:
            raise InputError("the image needs the drift of the source")
        d, x = self.dim, self._coords
        if coords is None:
            coords = ("y",) if d == 1 else tuple(f"y{k + 1}" for k in range(d))
        y = _symbols(coords, "coords")
        if len(y) != d:
            raise InputError(f"the image needs {d} target coordinate(s) (got {len(y)})")
        if set(y) & set(self._params) or {str(s) for s in y} & {str(s) for s in self._params}:
            raise InputError("a new coordinate is also a parameter")
        ph, cphi = self._map(phi, x, "phi")
        ps, cpsi = self._map(inverse, y, "inverse")
        sub = dict(zip(x, ps))
        back = dict(zip(y, ph))
        status = "checked"
        for k in range(d):
            comp = ps[k].subs(back, simultaneous=True)
            r = _equal(comp, x[k], self._domain + self._coef_conditions + tuple(cphi), strict=False)
            if r is False:
                raise TransportError(f"inverse is not the inverse of phi: ψ(φ(x)) ≠ x for coordinate {k + 1}")
            if r is None:
                status = "declared"
        J = sp.Matrix([[sp.diff(ph[k], x[i]) for i in range(d)] for k in range(d)])
        CY = (J * self._C * J.T).subs(sub, simultaneous=True)
        bY = [self.local_bias(Formula(ph[k], cphi, x + self._params, _internal=True)).expr.subs(sub, simultaneous=True)
              for k in range(d)]
        Jpsi = sp.Matrix([[sp.diff(ps[k], y[i]) for i in range(d)] for k in range(d)])
        det = Jpsi.det()
        pY = self._p.subs(sub, simultaneous=True) * sp.Abs(det)
        box = [None] * d
        used = set()
        for k in range(d):
            deps = [i for i in range(d) if x[i] in ph[k].free_symbols]
            if len(deps) != 1 or deps[0] in used:
                raise StructureError("the support of this image is not computed: phi does not act coordinate by "
                                     "coordinate (up to a permutation); this case is not handled")
            i = deps[0]
            used.add(i)
            lo, hi = self._box[i]
            ends = [sp.limit(ph[k], x[i], lo, "+"), sp.limit(ph[k], x[i], hi, "-")]
            if any(e.has(sp.nan, sp.zoo) or isinstance(e, sp.AccumBounds) for e in ends):
                raise StructureError("the support of this image is not computed: the images of the ends are not defined")
            box[k] = (sp.Min(*ends), sp.Max(*ends))
        dom = [_transport(c, sub) for c in self._domain + self._coef_conditions + tuple(cphi)]
        dom += list(cpsi) + [sp.Ne(det, 0)]
        A = {k: v for k, v in self._assumptions.items() if k in ("symmetric", "density_positive", "closure_and_boundary")}
        A["inverse"] = status
        lemma = ("normalizable", "identity_energy_finite", "drift_in_L2")
        if d == 1 and any(k in self._assumptions for k in lemma):
            lo, hi = box[0]
            s = y[0]
            for name, integrand in zip(lemma, ((1 + s ** 2) * pY, CY[0, 0] * pY, bY[0] ** 2 * pY)):
                A[name] = _integral_status(integrand, s, lo, hi)
        elif any(k in self._assumptions for k in lemma):
            A.update({k: "not established" for k in lemma})
        return SymbolicStructure(y, density=pY, diffusion=CY, drift=bY, support=box, parameters=self._params,
                                 domain=[c for c in dom if c is not sp.true], assumptions=A,
                                 origin=("image", self, tuple(ph), tuple(ps)),
                                 inputs=[_transport(c, sub) for c in list(self._inputs) + list(cphi)]
                                 + list(cpsi),
                                 exempt=(sp.sympify(self._p > 0).subs(sub, simultaneous=True),), _token=_FACTORY)

    def _map(self, m, x, what):
        """(expressions, conditions) of the d entries of a map (internal)."""
        if callable(m) and not isinstance(m, (sp.Basic, Formula)):
            F = expression(m, x)
            F = F if isinstance(F, tuple) else (F,)
            out, conds = [f.expr for f in F], [c for f in F for c in f.conditions]
        else:
            items = _as_list(m) if _is_seq(m) else [m]
            parts = [_parts(t, what) for t in items]
            out, conds = [p[0] for p in parts], [c for p in parts for c in p[1]]
        if len(out) != self.dim:
            raise InputError(f"{what} must have {self.dim} components")
        for e in out:
            _check_free(e, tuple(x) + self._params, what)
        return out, conds


def structure_from_density(p, c, coords, *, support, parameters=(), domain=()) -> SymbolicStructure:
    """The symbolic structure of density p (up to a constant) and diffusion c on ``support`` (a pair, or one pair per
    coordinate; ±oo allowed), with the drift deduced, aⱼ = ½ Σᵢ (∂ᵢcᵢⱼ + cᵢⱼ ∂ᵢp / p). ``p`` and ``c`` are SymPy
    expressions, :class:`Formula` objects or numbers (a matrix for d ≥ 2); their conditions are carried; ``domain``:
    conditions declared on the coordinates. :meth:`SymbolicStructure.to_numeric` gives
    :meth:`errorcalculus.structures.ErrorStructure.from_density` of the same functions."""
    x = _symbols(coords, "coords")
    params = _symbols(parameters, "parameters")
    d = len(x)
    pe, pc = _parts(p, "p")
    C, cc = LocalOperator._matrix(c, d)
    a = [sp.Rational(1, 2) * sp.Add(*[sp.diff(C[i, j], x[i]) + C[i, j] * sp.diff(pe, x[i]) / pe for i in range(d)])
         for j in range(d)]
    return SymbolicStructure(x, density=Formula(pe, pc, _internal=True), diffusion=C, drift=a, support=support,
                             parameters=params, declared=domain, domain=tuple(cc), inputs=tuple(pc) + tuple(cc),
                             assumptions={"symmetric": "checked", "density_positive": "condition",
                                          "closure_and_boundary": "left to to_numeric"}, _token=_FACTORY)


def structure_from_drift(c, a, coord, *, support, parameters=(), domain=()) -> SymbolicStructure:
    """The symbolic structure with Γ[I] = c and A[I] = a.

    Dimension 1 (Bouleau 2003, § V.1.3, lemma p. 72–73, with its conditions corrected): p ∝ exp(∫ 2a/c)/c, the integral
    computed by SymPy (:class:`~errorcalculus.InputError` when it cannot). The three conditions of the corrected lemma —
    ∫(1 + x²) p < ∞ (``normalizable``, the name of the numeric layer: the law, and I in L²), ∫ c p < ∞ (the energy of
    I) and ∫ a² p < ∞ — are given a status from SymPy's integrals ("checked",
    "refuted", "not established"); :meth:`SymbolicStructure.to_numeric` gives
    :meth:`errorcalculus.structures.ErrorStructure.from_drift`, which evaluates them by quadrature and refuses the bias
    of I when one is not established.

    Dimension d ≥ 2, on a box: 2a − div c = c ∇log p, so c⁻¹(2a − div c) must be a gradient. Every condition of c, of a,
    of this field, of det c ≠ 0 and of the potential found must be **shown true on the whole box** (on a box where the
    field is regular, a field whose cross derivatives agree is a gradient); then p = exp V. Otherwise, or when SymPy
    cannot build V, :class:`~errorcalculus.InputError`. The normalisation and the boundary are left to
    :meth:`SymbolicStructure.to_numeric` (``from_density`` of p and c). The drift of the structure is ``a`` itself."""
    x = _symbols(coord, "coord")
    params = _symbols(parameters, "parameters")
    if len(x) >= 2:
        return _from_drift_d(c, a, x, support, params, domain)
    s = x[0]
    ce, cc = _parts(c, "c")
    a1 = _as_list(a) if _is_seq(a) else [a]
    if len(a1) != 1:
        raise InputError("a must have 1 entry")
    ae, ac = _parts(a1[0], "a")
    for e, nm in ((ce, "c"), (ae, "a")):
        _check_free(e, x + params, nm)
    try:
        V = sp.integrate(2 * ae / ce, s)
    except Warning:
        raise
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
    return SymbolicStructure(x, density=p, diffusion=ce, drift=(ae,), support=support, parameters=params,
                             declared=domain, domain=tuple(cc) + tuple(ac), assumptions=status,
                             inputs=tuple(cc) + tuple(ac),
                             origin=("drift", ce, ae), _token=_FACTORY)


def _from_drift_d(c, a, x, support, params, domain):
    d = len(x)
    C, cc = LocalOperator._matrix(c, d)
    al = _as_list(a) if _is_seq(a) else None
    if al is None or len(al) != d:
        raise InputError(f"a must have {d} entries")
    parts = [_parts(t, "a") for t in al]
    av, ac = [p[0] for p in parts], [c_ for p in parts for c_ in p[1]]
    for e in list(C) + av:
        _check_free(e, x + params, "c and a")
    box = _support(support, d, params)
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
        except Warning:
            raise
        except Exception as exc:  # noqa: BLE001
            raise InputError(f"SymPy cannot integrate the potential ({exc})") from exc
        if I.has(sp.Integral):
            raise InputError("SymPy cannot integrate the potential in closed form")
        V = V + I
    reps = {}
    for node in V.atoms(sp.log):                                # log g with g < 0 on the box: log(−g), same gradient
        arg = node.args[0]
        if not _shown_on_box(arg > 0, x, box) and _shown_on_box(-arg > 0, x, box):
            reps[node] = sp.log(-arg)
    V = V.xreplace(reps) if reps else V
    for k in range(d):
        if not _is_zero(sp.diff(V, x[k]) - g[k]):
            raise InputError("the potential found does not have the gradient c⁻¹(2a − div c)")
    regular = list(cc) + ac + [sp.Ne(det, 0)]
    for e in g + [V]:
        regular += _tree_conditions(e, strict=False)
    for e in list(C) + av:
        regular += _tree_conditions(e, strict=False)
    for cnd in _unique(regular):
        if not _shown_on_box(cnd, x, box):
            raise InputError(f"the field c⁻¹(2a − div c) is not shown regular on the whole box ({cnd} is not shown "
                             "there): the theorem of the box does not apply")
    p = sp.exp(V)
    return SymbolicStructure(x, density=p, diffusion=C, drift=av, support=support, parameters=params, declared=domain,
                             domain=tuple(cc) + tuple(ac) + (sp.Ne(det, 0),), inputs=tuple(cc) + tuple(ac),
                             assumptions={"gradient": "checked", "symmetric": "checked",
                                          "closure_and_boundary": "left to to_numeric"}, _token=_FACTORY)


def _integral_status(e, s, lo, hi):
    try:
        v = sp.integrate(e, (s, lo, hi), conds="none")
    except Warning:
        raise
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


_MODULES = [{"erf": _ec_erf, "erfc": _ec_erfc}, "numpy"]


def _numpy(e, x):
    if e.free_symbols - set(x):
        raise InputError(f"a parameter has no value in {e}")
    return sp.lambdify(x, e, modules=_MODULES)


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
