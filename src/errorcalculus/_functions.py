"""Elementary functions, user functions (``wrap``) and sensitivities (private; public names in ``calculus``)."""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np

from . import _ext, _rules
from ._array import QuantityArray, _as_qa, _binary_fn_array, _contains_quantity, _model_of, _unary_array, array
from ._core import (
    Model,
    Quantity,
    _add_curvature,
    _apply_binary,
    _apply_unary,
    _EMPTY,
    _finite_real,
    _form_dot_checked,
    _is_number,
    _lost_products,
    _new,
    _SMALL_SUM,
    _xadd_curvature,
    _xform_dot,
)
from .errors import (
    InputError,
    ModelMismatchError,
    NumericalDerivativeError,
    NumericalDerivativeWarning,
    UnsupportedOperationError,
)

_EPS = float(np.finfo(float).eps)


# ======================================================================================================================
# Elementary functions
# ======================================================================================================================
def _make_unary(name: str, doc: str):
    def fn(x):
        if isinstance(x, Quantity):
            return _apply_unary(name, x)
        if isinstance(x, QuantityArray):
            return _unary_array(name, x)
        if (isinstance(x, np.ndarray) and x.dtype == object) or (isinstance(x, (list, tuple))
                                                                and _contains_quantity(x)):
            return _unary_array(name, array(x))
        return _rules.VALUE[name](x)

    fn.__name__ = fn.__qualname__ = name
    fn.__doc__ = (f"{doc}\n\nAccepts a number, an ndarray (plain NumPy result), a Quantity or a QuantityArray "
                  "(propagation of the sharp and, at order 2, of the bias).")
    return fn


exp = _make_unary("exp", "Exponential.")
expm1 = _make_unary("expm1", "exp(x) - 1, accurate near 0.")
log = _make_unary("log", "Natural logarithm (x > 0).")
log1p = _make_unary("log1p", "log(1 + x), accurate near 0 (x > -1).")
log2 = _make_unary("log2", "Base-2 logarithm (x > 0).")
log10 = _make_unary("log10", "Base-10 logarithm (x > 0).")
sqrt = _make_unary("sqrt", "Square root (x ≥ 0; not differentiable at 0).")
sin = _make_unary("sin", "Sine.")
cos = _make_unary("cos", "Cosine.")
tan = _make_unary("tan", "Tangent.")
asin = _make_unary("asin", "Arc sine (|x| ≤ 1; not differentiable at ±1).")
acos = _make_unary("acos", "Arc cosine (|x| ≤ 1; not differentiable at ±1).")
atan = _make_unary("atan", "Arc tangent.")
sinh = _make_unary("sinh", "Hyperbolic sine.")
cosh = _make_unary("cosh", "Hyperbolic cosine.")
tanh = _make_unary("tanh", "Hyperbolic tangent.")
asinh = _make_unary("asinh", "Inverse hyperbolic sine.")
acosh = _make_unary("acosh", "Inverse hyperbolic cosine (x ≥ 1; not differentiable at 1).")
atanh = _make_unary("atanh", "Inverse hyperbolic tangent (|x| < 1).")
erf = _make_unary("erf", "Error function.")
erfc = _make_unary("erfc", "Complementary error function.")


def _quantities_in(o):
    """A (nested) list or object array of quantities becomes a QuantityArray; anything else is left as is."""
    if (isinstance(o, (list, tuple)) and _contains_quantity(o)) or (isinstance(o, np.ndarray) and o.dtype == object):
        return array(o)
    return o


def _binary_public(name: str, a, b):
    a, b = _quantities_in(a), _quantities_in(b)
    ours = (Quantity, QuantityArray)
    if not isinstance(a, ours) and not isinstance(b, ours):
        return _rules.VALUE[name](a, b)
    if (isinstance(a, Quantity) or _is_number(a)) and (isinstance(b, Quantity) or _is_number(b)):
        return _apply_binary(name, a, b)
    m = _model_of((a, b))
    return _binary_fn_array(name, _as_qa(a, m), _as_qa(b, m))


def atan2(y, x):
    """atan2(y, x): angle of the point (x, y) (y is the first argument, as in math and NumPy).

    Not differentiable at the origin, nor on the cut y = 0, x < 0 when y carries an error.
    """
    return _binary_public("atan2", y, x)


def hypot(x, y):
    """√(x² + y²) (not differentiable at the origin)."""
    return _binary_public("hypot", x, y)


# ======================================================================================================================
# The n-ary rule (wrap)
# ======================================================================================================================
def _linear_combination(qs: list, g: np.ndarray, get) -> dict:
    """Σ_i g_i d_i[k], d_i = get(x_i) (a sharp, or a split of the bias): a normal sum of products g_i·c that underflowed
    one by one is recomputed with extended products and an exact sum."""
    out: dict = {}
    lost: set = set()
    for i, q in qs:
        gi = float(g[i])
        if gi:
            for k, c in get(q).items():
                gc = gi * c
                out[k] = out.get(k, 0.0) + gc
                if c and abs(gc) < _ext.TINY:
                    lost.add(k)
    for k in lost:
        pairs = [(float(g[i]), get(q)[k]) for i, q in qs if float(g[i]) and get(q).get(k)]
        if _lost_products(out[k], pairs):
            out[k] = _ext.xval(_ext.xsum([_ext.xprod(_ext.xf(a), _ext.xf(b)) for a, b in pairs]))
    return out


def _curvature_split_exact(kappa: dict, lin: dict, hs: list) -> dict:
    """κ_s = lin_s + Σ ½ H_ij x_i♯_s x_j♯_s, recomputed exactly (products ``xprod``, one rounding) for the sources where a
    product of non-zero factors underflowed while κ_s is small (below the number of products times 2^-1000): a normal
    sum of products that lost their digits one by one (4 096 products of a repeated source, 2 048 ulp off)."""
    if not hs:
        return kappa
    lim = (len(hs) + 1) * _SMALL_SUM
    keys = set().union(*[sx.keys() & sy.keys() for _, sx, sy in hs])
    cand = [k for k in keys if abs(kappa.get(k, 0.0)) < lim]
    if not cand:
        return kappa
    out = dict(kappa)
    for k in cand:
        lost = False
        terms = [_ext.xf(lin[k])] if lin.get(k) else []
        for h, sx, sy in hs:
            u, w = sx.get(k, 0.0), sy.get(k, 0.0)
            if u and w:
                hm, he = _ext.xf(h)
                terms.append(_ext.xprod((hm, he - 1), _ext.xf(u), _ext.xf(w)))
                with np.errstate(all="ignore"):
                    lost |= abs(0.5 * h * u * w) < _ext.TINY
        if lost:
            out[k] = _ext.xval(_ext.xsum(terms))
    return {k: v for k, v in out.items() if v}


def _rule_n(m: Model, args: list, f: float, g: np.ndarray, H: np.ndarray | None) -> Quantity:
    """F(x_1, ..., x_n) from its gradient g and (order 2) Hessian H at the nominal values."""
    qs = [(i, a) for i, a in enumerate(args) if isinstance(a, Quantity)]
    s = {k: c for k, c in _linear_combination(qs, g, lambda q: q._s).items() if c}
    if m._order == 1:
        return _new(m, f, s, None, _EMPTY, None, None)
    terms = []
    exact = False       # a term out of range: the sum is then formed exactly, every term from its factors
    lin = []            # (g_i, A[x_i])
    quad = []           # (H_ij, x_i♯, x_j♯)
    for i, q in qs:
        gi = float(g[i])
        if q._a and gi:
            lin.append((gi, q._a))
            tt = gi * q._a
            if _ext.regular(tt) and tt:
                terms.append(tt)
            else:       # g_i A[x_i] beyond the range (each factor in it)
                exact = True
    for i, qi in qs:
        for j, qj in qs:
            hij = float(H[i, j])
            if hij and qi._s and qj._s:
                quad.append((hij, qi._s, qj._s))
                if exact:
                    continue
                form, ok = _form_dot_checked(m, qi._s, qj._s)
                tt = 0.5 * hij * form if ok and _ext.regular(hij) else 0.0
                if ok and _ext.regular(hij) and (_ext.regular(tt) and (tt or not form)):
                    terms.append(tt)
                else:   # Γ[x_i, x_j], H_ij or their product out of range
                    exact = True
    if not exact:
        try:
            a = math.fsum(terms)
        except OverflowError:   # the partial sums leave the range (the sum itself may not)
            exact = True
    if exact:           # every term exactly, also those whose rounded value is a float: two of them can cancel
        xterms = [_ext.xprod(_ext.xf(gi), _ext.xf(ai)) for gi, ai in lin]
        xterms += [_ext.xprod((0.5, 0), _ext.xf(hij), _xform_dot(m, si, sj)) for hij, si, sj in quad]
        a = _ext.xval(_ext.xsum(xterms))
    z = frozenset().union(*[q._z for _, q in qs]) if qs else _EMPTY
    beta = kappa = None
    if m._bb:
        beta = _linear_combination(qs, g, lambda q: q._beta)
        lin = _linear_combination(qs, g, lambda q: q._kappa)
        kappa = lin
        hs = []
        for i, qi in qs:
            for j, qj in qs:
                hij = float(H[i, j])
                if hij and qi._s and qj._s:  # adds 2·(¼ H_ij)·x_i♯_s x_j♯_s = ½ H_ij x_i♯_s x_j♯_s
                    hs.append((hij, qi._s, qj._s))
                    if _ext.regular(hij):
                        kappa = _add_curvature(kappa, qi._s, qj._s, 0.0, 0.25 * hij, 0.0)
                    else:
                        kappa = _xadd_curvature(kappa, qi._s, qj._s, None, _ext.xmul((0.25, 0), _ext.xf(hij)), None)
        kappa = _curvature_split_exact(kappa, lin, hs)
        beta = {k: c for k, c in beta.items() if c}
        kappa = {k: c for k, c in kappa.items() if c}
    return _new(m, f, s, a, z, beta, kappa)


def _relative_gap(D1: np.ndarray, D2: np.ndarray) -> float:
    return float(np.max(np.abs(D1 - D2), initial=0.0) / max(float(np.max(np.abs(D1), initial=0.0)), 1e-300))


def _report(what: str, D1: np.ndarray, D2: np.ndarray, floor: float, rtol: float, check: bool, strict: bool) -> None:
    """Step-halving check: the gap (max norm) between the two estimates, relative to max|D1|, but never
    to less than ``floor``, the natural scale of the derivative (|f|/x for the gradient, |f|/x² for the Hessian,
    x = max(max|x_i|, 1)). Without the floor a derivative that is zero or tiny (stationary point, linear function
    at order 2) raised spurious alarms. Alarm when max|D1 − D2| > rtol·max(max|D1|,
    floor)."""
    if not (check or strict):
        return
    gap = float(np.max(np.abs(D1 - D2), initial=0.0))
    scale = float(np.max(np.abs(D1), initial=0.0))
    if gap <= rtol * max(scale, floor):
        return
    msg = (f"numerical {what}: the step-halving check gives a relative gap {gap / max(scale, 1e-300):.3g} > "
           f"{rtol:.3g} (beyond the rounding noise); give the {what} explicitly, or a step= adapted to the scale of "
           "each variable")
    if strict:
        raise NumericalDerivativeError(msg)
    warnings.warn(msg, NumericalDerivativeWarning, stacklevel=3)


def wrap(func, *, gradient=None, hessian=None, n_outputs=None, step=None, check=True, strict=False,
         gradient_rtol=1e-6, hessian_rtol=1e-3):
    """Turn ``func(*floats) -> float`` (or a sequence of ``n_outputs`` floats) into a function of quantities.

    The wrapped function accepts numbers (it then calls ``func`` directly) or quantities. ``gradient(*floats)``
    returns (n,) or (m, n), ``hessian(*floats)`` (n, n) or (m, n, n); at order 1 the Hessian is neither requested nor
    computed. Missing derivatives are computed by central differences: step ``ε^(1/3)·max(|x_i|, 1)`` for the gradient,
    differences of the gradient (exact if given) with step ``ε^(1/4)·max(|x_i|, 1)`` for the Hessian; ``step`` (a number
    or an array of n steps) replaces both. Each numerical derivative is recomputed with half the step: if the
    relative gap (max norm) exceeds ``gradient_rtol`` / ``hessian_rtol``, a :class:`NumericalDerivativeWarning` is
    issued (``check=True``), or a :class:`NumericalDerivativeError` raised (``strict=True``).
    """
    if not callable(func):
        raise InputError("wrap expects a callable")
    if gradient is not None and not callable(gradient):
        raise InputError("gradient must be a callable")
    if hessian is not None and not callable(hessian):
        raise InputError("hessian must be a callable")
    if n_outputs is not None and (not isinstance(n_outputs, int) or n_outputs < 1):
        raise InputError("n_outputs must be a positive integer")

    def values(x: np.ndarray) -> np.ndarray:
        r = func(*[float(t) for t in x])
        if n_outputs is None:
            if not _is_number(r):
                raise InputError("the wrapped function must return a number (or give n_outputs=)")
            return np.array([float(r)])
        out = np.asarray(r, dtype=float)
        if out.shape != (n_outputs,):
            raise InputError(f"the wrapped function must return {n_outputs} numbers")
        return out

    def steps(x: np.ndarray, power: float) -> np.ndarray:
        if step is None:
            return _EPS ** power * np.maximum(np.abs(x), 1.0)
        h = np.broadcast_to(np.asarray(step, dtype=float), x.shape).copy()
        if not np.all(np.isfinite(h)) or np.any(h <= 0):
            raise InputError("step must be positive and finite")
        return h

    def central(F, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Central differences of F (x -> array) along each coordinate: result (..., n)."""
        cols = []
        for i in range(len(x)):
            xp, xm = x.copy(), x.copy()
            xp[i] += h[i]
            xm[i] -= h[i]
            cols.append((F(xp) - F(xm)) / (xp[i] - xm[i]))
        return np.stack(cols, axis=-1)

    def grad_fn(x: np.ndarray) -> np.ndarray:
        g = np.asarray(gradient(*[float(t) for t in x]), dtype=float)
        mo = 1 if n_outputs is None else n_outputs
        if g.shape == (len(x),) and mo == 1:
            g = g[None, :]
        if g.shape != (mo, len(x)):
            raise InputError(f"gradient must return an array of shape ({len(x)},) or ({mo}, {len(x)})")
        return g

    def wrapped(*args):
        if any(isinstance(a, QuantityArray) for a in args):
            raise UnsupportedOperationError("a wrapped function takes scalar quantities (unpack the array)")
        qs = [a for a in args if isinstance(a, Quantity)]
        if not qs:
            return func(*args)
        m = qs[0]._m
        for q in qs[1:]:
            if q._m is not m:
                raise ModelMismatchError("these quantities belong to two different models")
        x = np.array([a._v if isinstance(a, Quantity) else _finite_real(a, "argument") for a in args])
        n = len(x)
        y = values(x)
        mo = len(y)
        fscale = float(np.max(np.abs(y)))
        xscale = max(float(np.max(np.abs(x))), 1.0)
        # gradient
        if gradient is not None:
            G = grad_fn(x)
        else:
            h1 = steps(x, 1.0 / 3.0)
            G = central(values, x, h1)
            if check or strict:
                _report("gradient", G, central(values, x, h1 / 2.0), fscale / xscale, gradient_rtol, check, strict)
        # Hessian (order 2 only)
        H = None
        if m._order == 2:
            if hessian is not None:
                H = np.asarray(hessian(*[float(t) for t in x]), dtype=float)
                if H.shape == (n, n) and mo == 1:
                    H = H[None]
                if H.shape != (mo, n, n):
                    raise InputError(f"hessian must return an array of shape ({n}, {n}) or ({mo}, {n}, {n})")
                if _relative_gap(H, np.swapaxes(H, 1, 2)) > hessian_rtol:
                    raise InputError("the Hessian given is not symmetric")
                H = 0.5 * (H + np.swapaxes(H, 1, 2))
            else:
                if gradient is not None:
                    gfun = grad_fn
                else:
                    h1 = steps(x, 1.0 / 3.0)
                    gfun = lambda t: central(values, t, h1)  # noqa: E731
                h2 = steps(x, 0.25)
                H = central(gfun, x, h2)
                H = 0.5 * (H + np.swapaxes(H, 1, 2))
                if check or strict:
                    H2 = central(gfun, x, h2 / 2.0)
                    H2 = 0.5 * (H2 + np.swapaxes(H2, 1, 2))
                    _report("Hessian", H, H2, fscale / xscale ** 2, hessian_rtol, check, strict)
        outs = [_rule_n(m, list(args), float(y[o]), G[o], None if H is None else H[o]) for o in range(mo)]
        return outs[0] if n_outputs is None else tuple(outs)

    functools.update_wrapper(wrapped, func)
    return wrapped


# ======================================================================================================================
# Sensitivities (Bouleau's "deterministic infinitesimal" case)
# ======================================================================================================================
def _scalar_result(F, what: str, model=None):
    if isinstance(F, Quantity):
        if model is not None and F._m is not model:
            # a quantity captured from outside the arguments: its sharp is indexed by another model's sources
            raise ModelMismatchError(f"{what}: the function returned a quantity of another model (computed from "
                                     "quantities outside its arguments)")
        return F
    if _is_number(F):
        return F
    raise InputError(f"{what}: the function must return a scalar (a Quantity or a number)")


def _paired_form(call, x: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Dᵀ ∇²F(x) D (p × p) for directions D (n × p), by p(p+1)/2 passes of the paired mode of the engine.

    For a ≤ b, a second-order model gets n inputs of values x, zero biases and sharps (D[:, a], D[:, b]) on two
    sources u, v, and the model's form that feeds A is <s, t>_P = s_u t_v + s_v t_u instead of Γ (forward over
    forward in the recursion of A). The second-order rule then gives A[F] = ½ Σ_ij ∂_ij F <x_i♯, x_j♯>_P
    = D[:, a]ᵀ ∇²F D[:, b], without subtraction between diagonal terms: each entry is exact in the sense of the
    guarantees G1-G2, i.e. up to the rounding of the terms of its own recursion (a polarisation identity
    would subtract diagonal terms and lose small off-diagonal ones). ``call`` maps the list of n scalar inputs to the scalar result.
    """
    n, p = D.shape
    M = np.zeros((p, p))
    for a in range(p):
        for b in range(a, p):
            m2 = Model(order=2)
            ys = m2._from_factor(x, D[:, [a, b]], np.zeros(n))
            ids = m2._grp_sources[-1]
            m2._pair = (ids[0], ids[1])
            G = _scalar_result(call(ys), "the Hessian (paired mode)", m2)
            M[a, b] = M[b, a] = G._a if isinstance(G, Quantity) else 0.0
    return M


def sensitivities(func, *, at, hessian=False):
    """Gradient of ``func`` at ``at`` (n,), computed exactly by the engine; with ``hessian=True``, also the Hessian.

    The gradient comes from a first-order model whose n inputs have the basis vectors as sharps. The Hessian comes
    from n(n+1)/2 passes of a paired mode of the second-order engine: for i ≤ j, the inputs have the sharps
    (e_i, e_j) on two sources u, v, and the form Γ[x, y] = <x♯, y♯> is replaced, in the recursion of A, by the
    indefinite form <s, t> = s_u t_v + s_v t_u; then A[F] = e_iᵀ ∇²F e_j = ∂_ij F, without subtraction between
    diagonal terms (forward over forward in the Forward Laplacian recursion). Each entry is exact in the sense of the
    guarantees G1-G2, that is, up to the rounding of the terms of its own recursion. 1 + n(n+1)/2 evaluations of
    ``func`` (cost O(n³); a RuntimeWarning beyond n = 200). ``func`` takes n positional arguments and is written
    with the functions of errorcalculus (or passed through :func:`wrap`).
    """
    x = np.atleast_1d(np.asarray(at, dtype=float))
    if x.ndim != 1:
        raise InputError("at must be a point (one-dimensional)")
    if not np.all(np.isfinite(x)):
        raise InputError("at must be finite")
    n = len(x)
    m1 = Model(order=1)
    xs = m1._from_factor(x, np.eye(n), None)
    ids = m1._grp_sources[0]
    F = _scalar_result(func(*xs), "sensitivities", m1)
    grad = np.array([F._s.get(k, 0.0) for k in ids]) if isinstance(F, Quantity) else np.zeros(n)
    if not hessian:
        return grad
    if n > 200:
        warnings.warn(f"sensitivities(hessian=True) with n = {n}: 1 + n(n+1)/2 evaluations, cost O(n³)", RuntimeWarning,
                      stacklevel=2)
    return grad, _paired_form(lambda ys: func(*ys), x, np.eye(n))
