"""Elementary functions, user functions (``wrap``) and sensitivities (private; public names in ``calculus``)."""

from __future__ import annotations

import functools
import math
import warnings
from typing import NamedTuple

import numpy as np

from . import _rules
from ._real import refuse_complex as _no_complex
from ._array import QuantityArray, _as_qa, _binary_fn_array, _contains_quantity, _model_of, _unary_array, array
from ._core import (
    Model,
    Quantity,
    _add_curvature,
    _apply_binary,
    _apply_unary,
    _EMPTY,
    _form_dot,
    _finite_real,
    _is_complex_quantity,
    _is_number,
    _new,
)
from .errors import (
    InputError,
    ModelMismatchError,
    NonFiniteError,
    NumericalDerivativeError,
    NumericalDerivativeWarning,
    UncertifiedError,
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
        from ._real import _stored_complex

        if _stored_complex(x) and (issubclass(type(x), (list, tuple)) or (
                issubclass(type(x), np.ndarray) and x.dtype == object)):
            from . import _complex_array as _ca

            if _ca._holds_quantity(x):                       # quantities with a complex element: a complex array
                return _rules.VALUE[name](_ca.array(x))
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
def _rule_n(m: Model, args: list, f: float, g: np.ndarray, H: np.ndarray | None) -> Quantity:
    """F(x_1, ..., x_n) from its gradient g and (order 2) Hessian H at the nominal values."""
    qs = [(i, a) for i, a in enumerate(args) if isinstance(a, Quantity)]
    s: dict = {}
    for i, q in qs:
        gi = float(g[i])
        if gi:
            for k, c in q._s.items():
                s[k] = s.get(k, 0.0) + gi * c
    s = {k: c for k, c in s.items() if c}
    d = any(q._d for _, q in qs)
    if m._order == 1:
        return _new(m, f, s, None, _EMPTY, None, None, d=d)
    terms = [float(g[i]) * q._a for i, q in qs if q._a and g[i]]
    for i, qi in qs:
        for j, qj in qs:
            hij = float(H[i, j])
            if hij and qi._s and qj._s:
                terms.append(0.5 * hij * (_form_dot(m, qi._s, qj._s)))
    a = math.fsum(terms)
    z = frozenset().union(*[q._z for _, q in qs]) if qs else _EMPTY
    beta = kappa = None
    if m._bb:
        beta, kappa = {}, {}
        for i, q in qs:
            gi = float(g[i])
            if gi:
                for key, c in q._beta.items():
                    beta[key] = beta.get(key, 0.0) + gi * c
                for key, c in q._kappa.items():
                    kappa[key] = kappa.get(key, 0.0) + gi * c
        for i, qi in qs:
            for j, qj in qs:
                hij = float(H[i, j])
                if hij and qi._s and qj._s:  # adds 2·(¼ H_ij)·x_i♯_s x_j♯_s = ½ H_ij x_i♯_s x_j♯_s
                    kappa = _add_curvature(kappa, qi._s, qj._s, 0.0, 0.25 * hij, 0.0)
        beta = {k: c for k, c in beta.items() if c}
        kappa = {k: c for k, c in kappa.items() if c}
    return _new(m, f, s, a, z, beta, kappa, d=d)


def _relative_gap(D1: np.ndarray, D2: np.ndarray) -> float:
    return float(np.max(np.abs(D1 - D2), initial=0.0) / max(float(np.max(np.abs(D1), initial=0.0)), 1e-300))


_WIDER = math.sqrt(18.0)      # ratio of two steps that confirm each other; irrational: no chance agreement when rounded


class _Slope(NamedTuple):
    """A central difference D, the jump J of the one-sided differences (right minus left), the rounding error E of D."""
    D: np.ndarray
    J: np.ndarray
    E: np.ndarray


def _small_steps(x: np.ndarray, sds: np.ndarray, h: np.ndarray, power: float) -> tuple:
    """Two steps (k_i, K_i) of a second scale (G80), 0 where the step h_i = ε^power·max(|x_i|, 1) is enough: for
    |x_i| ≥ 1, and where h_i is below 1e-3 of the scale L_i of the argument and below its standard deviation σ_i.

    L_i = max(|x_i|, σ_i): at 0, or next to it by accident, |x_i| says nothing of the scale of the function, and the
    linearisation has a meaning only if the function is smooth over σ_i. K_i = ε^power·L_i, the step of an argument of
    order 1 in the unit L_i, and k_i = K_i, or σ_i if it is smaller (at least 1e-8 L_i: below, rounding dominates); they
    are in a ratio of ``_WIDER`` at least. A σ_i ≥ 1 is not used (``sensitivities`` gives the inputs an error of 1)."""
    k, K = np.zeros(len(x)), np.zeros(len(x))
    for i in np.flatnonzero(np.abs(x) < 1.0):
        sd = sds[i] if sds[i] < 1.0 else 0.0
        L = max(abs(x[i]), sd)
        if L and (h[i] > 1e-3 * L or 0.0 < sd < h[i]):
            K[i] = _EPS ** power * L
            k[i] = min(K[i], max(sd, 1e-8 * L)) if sd else K[i]
            K[i] = max(K[i], _WIDER * k[i])
    return k, K


def _hidden(D1, D2, low, sds, y, rtol: float) -> np.ndarray:
    """The relative gaps of the step-halving check on the scale of each argument ``low`` (below 1), 0 where it passes:
    the derivatives, in different units, are multiplied by the standard deviations of the arguments, output by output
    (in :func:`_report`, the derivative with respect to a small argument, very large, hides the others)."""
    if not np.any(low):
        return np.zeros(D1.shape)
    w = sds
    if D1.ndim == 3:
        w, low = np.outer(sds, sds), low[:, None] | low
    y = np.abs(y).reshape((-1,) + (1,) * (D1.ndim - 1))
    size = np.max(np.abs(D1) * w, axis=tuple(range(1, D1.ndim)), keepdims=True)
    size, gap = np.maximum(size, y * w), np.abs(D1 - D2) * w
    return np.where(low & (gap > rtol * size), gap / np.maximum(size, 1e-300), 0.0)


# the advice of the warnings of wrap (measured on a bisection and on values rounded to 3 to 8 decimals)
_TIGHTEN = "tighten its tolerance, to about 1e-12 (1e-9 may do at order 1)"
_UNROUND = ("return the value before the rounding; or, only if one standard deviation moves the result by at least 100 "
            "units of its last digit, take a larger step=, one standard deviation (a warning can then come back on a "
            "right result)")


def _alarm(msg: str, strict: bool) -> None:
    if strict:
        raise NumericalDerivativeError(msg)
    warnings.warn(msg, NumericalDerivativeWarning, stacklevel=4)


def _report(what: str, D1: np.ndarray, D2: np.ndarray, floor: float, rtol: float, strict: bool, gaps,
            of: str = "func") -> None:
    """Step-halving check: the gap (max norm) between the two estimates, relative to max|D1|, but never
    to less than ``floor``, the natural scale of the derivative (|f|/x for the gradient, |f|/x² for the Hessian,
    x = max(max|x_i|, 1)). Without the floor a derivative that is zero or tiny (stationary point, linear function
    at order 2) raised spurious alarms. Alarm when max|D1 − D2| > rtol·max(max|D1|,
    floor), or for the entries where ``gaps`` is not 0 (:func:`_hidden`, or two scales of steps that disagree). ``of``
    is the function whose differences are taken, func or gradient."""
    gap = float(np.max(np.abs(D1 - D2), initial=0.0))
    scale = float(np.max(np.abs(D1), initial=0.0))
    plateau = ""
    if not gap <= rtol * max(scale, floor):
        seen = f"the step-halving check gives a relative gap {gap / max(scale, 1e-300):.3g}"
    elif np.any(gaps):
        at = ", ".join(str(i + 1) for i in np.flatnonzero(np.any(gaps, axis=tuple(range(gaps.ndim - 1)))))
        seen = f"along the argument(s) number {at}, the differences at several steps disagree, or are lost in the " \
               f"rounding of the values, relative gap {np.max(gaps):.3g}"
        plateau = "- If the function is constant around the point (saturated, clipped), a derivative 0 is right.\n"
    else:
        return
    other = ", or give gradient=, computed with a tight tolerance as well" if of == "func" else ""
    if what == "Hessian" and other:
        other += " (if this warning persists, the bias is far below the standard deviation, or needs the gradient)"
    _alarm(f"numerical {what}: {seen} > {rtol:.3g} (beyond the rounding noise).\n"
           f"- If {of} is a solver, {_TIGHTEN}{other}; a step= can hide its error without removing it.\n"
           f"- If {of} rounds its result, {_UNROUND}.\n{plateau}"
           f"- If {of} is a formula, give the {what} explicitly, or a step= small before the scale over which it "
           "varies.", strict)


def _corner(J1: np.ndarray, J2: np.ndarray, scale, strict: bool) -> None:
    """A corner (G56): the jump of the one-sided differences, right minus left, does not shrink when the step is
    halved. For a C² function it is (f(x+h) − 2f(x) + f(x−h))/h = f''·h + o(h) (O(h³) for C⁴ and symmetric steps),
    halved with the step once the step resolves the curvature; for rounding noise O(ε|f|/h) (far below 1e-3 of the
    scale); at a corner it tends to the jump of the derivative. A smooth bend much sharper than the step (√(x² + δ²),
    δ ≪ h) looks like a corner at these steps and is reported too: the evaluations cannot tell them apart. Alarm when
    |J(h/2)| > 0.75·|J(h)| and |J(h/2)| > 1e-3·max(max|G|, |f|/x), for some output and coordinate (one scale for all
    outputs: a corner small against that scale is not seen). Only evaluations already made are used."""
    a1, a2 = np.abs(J1), np.abs(J2)
    hit = (a2 > 0.75 * a1) & (a2 > 1e-3 * scale)
    if not np.any(hit):
        return
    jump = float(np.max(np.abs(J2[hit])))
    _alarm(f"numerical gradient: the one-sided derivatives differ by about {jump:.3g}, a jump that does not shrink "
           "when the step is halved, and the central difference, their mean, need not be the derivative at the point.\n"
           f"- If func is a solver, its values can be noisy: {_TIGHTEN}.\n"
           f"- If func rounds its result, {_UNROUND}.\n"
           "- If the function has a corner within the step (max at a tie, abs at 0), the error calculus does not "
           "apply: give the gradient of the branch that applies, or move away from the corner.\n"
           "- If it bends on a scale smaller than the step, and only then, give a step= below this scale, or the "
           "gradient.", strict)


def _complex_values(r, what: str) -> np.ndarray:
    """The numbers returned by the user's code, as a complex array (real ones have a zero imaginary part)."""
    try:
        raw = np.asarray(r)
        if raw.dtype.kind not in "biufcO" or (raw.dtype == object and any(e is None for e in raw.reshape(-1))):
            raise TypeError
        return raw.astype(complex)
    except (TypeError, ValueError, OverflowError):
        raise InputError(f"{what}: numbers were expected") from None


def wrap(func, *, gradient=None, hessian=None, n_outputs=None, step=None, check=True, strict=False,
         gradient_rtol=1e-6, hessian_rtol=1e-3, complex_output=False, array_input=False):
    """Turn ``func(*floats) -> float`` (or a sequence of ``n_outputs`` floats) into a function of quantities::

        m = ec.Model(order=2)
        r, c = m.input(1e3, std=10.0, bias=0.0), m.input(1e-6, std=2e-8, bias=0.0)
        gain = ec.wrap(lambda r, c: 1 / math.hypot(1, 1e3 * r * c))(r, c)   # 0.70711 ± 0.00791, bias 4.42e-05

    Without ``gradient=``, the derivatives are central differences of ``func``. Four rules:

    - A small argument (a length in metres, a capacitance) needs nothing: steps on its own scale are tried as well.
    - If ``func`` is a solver, tighten its tolerance, to about 1e-12 (1e-9 may do at order 1), or give ``gradient=``,
      computed with a tight tolerance as well. The differences amplify the error of a loose one, first in the bias, and
      a smaller step makes it worse.
    - If ``func`` rounds its result, return the value before the rounding. If you cannot, and only if one standard
      deviation moves the result by at least 100 units of its last digit, take ``step=std``: a warning can then come
      back on a right result (``gradient_rtol=`` and ``hessian_rtol=`` set its threshold).
    - If ``func`` is expensive, give ``gradient=``. For n arguments, order 1 takes 4n + 1 calls of ``func`` and order 2
      takes 8n² + 4n + 1, and small arguments take more, up to 4 times as many. With the gradient, order 2 takes 1 call
      of ``func`` and 4n + 1 of ``gradient``. The plain numbers among the arguments count as well:
      ``wrap(lambda l: f(l, 1e-6, 1.5))`` avoids them.

    A :class:`NumericalDerivativeWarning` says that a derivative is in doubt, and why; ``strict=True`` raises a
    :class:`NumericalDerivativeError` instead, and ``check=False`` gives no warning, for half of the calls (about as
    many for small arguments). Some errors give none: the page *An external solver* of the documentation lists them,
    with the details of what follows.

    The derivatives given are trusted: they are never compared with ``func``, and a wrong gradient gives a wrong Γ, and
    a wrong bias, without a message. Compare them once, at a point or two, with :func:`check_derivatives`.
    ``gradient(*floats)`` returns (n,) or (m, n), ``hessian(*floats)`` (n, n) or (m, n, n); at order 1 the Hessian is
    neither requested nor computed.

    The step is ``ε^(1/3)·max(|x_i|, 1)`` for the gradient and ``ε^(1/4)·max(|x_i|, 1)`` for the Hessian, by differences
    of the gradient; ``step`` (a number or an array of n steps) replaces both, and is used as given. Each derivative is
    computed again with half the step: a relative gap (max norm) above ``gradient_rtol`` or ``hessian_rtol`` gives the
    warning, and so does a corner of ``func`` within the step (``max``, ``abs`` at a tie). If ``func`` is a formula
    that fails, or never returns, beyond 0 or another end of its domain, ``step=0.01*std`` keeps the points within the
    errors.

    With ``array_input=True`` the wrapped function takes one argument, a one-dimensional array (or list) of n
    quantities, and ``func``, ``gradient`` and ``hessian`` are called with one argument, a new ndarray of n floats; the
    shapes of the derivatives are the same (an ndarray of numbers is passed to ``func`` as it is). With
    ``complex_output=True``, ``func`` may return a complex number (or ``n_outputs`` of them), and the derivatives
    given, taken with respect to the real inputs, may be complex; each output is a :class:`ComplexQuantity` (not in a
    certified model). Without it, a complex number is refused.
    """
    if not callable(func):
        raise InputError("wrap expects a callable")
    if gradient is not None and not callable(gradient):
        raise InputError("gradient must be a callable")
    if hessian is not None and not callable(hessian):
        raise InputError("hessian must be a callable")
    if n_outputs is not None and (not isinstance(n_outputs, int) or n_outputs < 1):
        raise InputError("n_outputs must be a positive integer")
    _no_complex(gradient_rtol, "gradient_rtol")
    _no_complex(hessian_rtol, "hessian_rtol")

    def call(fn, x):
        """``fn`` (func, gradient or hessian) at the floats x, in the form of the user's functions."""
        return fn(np.array(x, dtype=float)) if array_input else fn(*[float(t) for t in x])

    mo_in = 1 if n_outputs is None else n_outputs          # outputs of func

    def two_parts(r, what: str, shape: tuple) -> np.ndarray:
        """complex_output: the real parts of the outputs, then their imaginary parts, (2·mo_in, *shape)."""
        c = _complex_values(r, what)
        if n_outputs is None and not shape and c.shape:
            raise InputError(f"{what} must return a number (or give n_outputs=)")
        if mo_in == 1 and c.shape == shape and (n_outputs is None or shape):
            c = c[None]
        if c.shape != (mo_in, *shape):
            raise InputError(f"{what} must return " + (f"{mo_in} number(s)" if not shape else
                                                       f"an array of shape {shape} or {(mo_in, *shape)}"))
        return np.concatenate([c.real, c.imag])

    def values(x: np.ndarray) -> np.ndarray:
        r = call(func, x)
        if complex_output:
            return two_parts(r, "the wrapped function", ())
        r = _no_complex(r, "the wrapped function")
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
        h = np.broadcast_to(np.asarray(_no_complex(step, "step"), dtype=float), x.shape).copy()
        if not np.all(np.isfinite(h)) or np.any(h <= 0):
            raise InputError("step must be positive and finite")
        return h

    def along(F, x: np.ndarray, i: int, h: float, y=None) -> _Slope:
        """The central difference of F (x -> array, error of its rounding) along the coordinate i; with ``y`` = F(x),
        the jump of the one-sided differences, right minus left, from the same evaluations; and the error of the
        difference by the rounding, read at the displaced points: far from a small x_i, the values can be much larger
        than at x."""
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        (fp, ep), (fm, em) = F(xp), F(xm)
        D = (fp - fm) / (xp[i] - xm[i])
        J = D if y is None else (fp - y) / (xp[i] - x[i]) - (y - fm) / (x[i] - xm[i])
        return _Slope(D, J, np.maximum(ep, em) / h)

    def lenient(F, x, i, h, y):
        """The same where smaller steps are tried as well: nan if F is not defined, or infinite, at a displaced
        point."""
        try:
            with np.errstate(all="ignore"):
                return _Slope(*(np.where(np.isfinite(v), v, np.nan) for v in along(F, x, i, h, y)))
        except Exception:  # noqa: BLE001 (any error of the user's code; the small steps let it through)
            return _Slope(*(np.full(y.shape, np.nan),) * 3)

    def central(F, x: np.ndarray, h: np.ndarray, k: np.ndarray, y: np.ndarray, jumps: bool, known: dict) -> list:
        """``along`` for each coordinate, or what is ``known`` of it: three arrays (..., n), the second for
        the coordinates where k is not 0 or with ``jumps`` only."""
        each = [known[i] if i in known else lenient(F, x, i, h[i], y) if k[i] else
                along(F, x, i, h[i], y if jumps else None) for i in range(len(x))]
        return [np.stack(c, axis=-1) for c in zip(*each)]

    def two_scales(F, x, h, k, K, sds, y, rtol, jumps, bends=False, finer=False) -> tuple:
        """The central differences of steps h, compared where k is not 0 with those of the smaller steps k and K (G80):
        (derivatives, the same at the second step or None, their jumps, steps kept, possible errors of the doubtful
        entries). ``bends``: the step kept will also give the second derivatives; ``finer``: the values of F are
        themselves differences by small steps, noisier.

        A step h larger than the scale of the function can pass the halving check: a saturated function has the same
        values at h and h/2. A step k can be lost in the noise of the values. Where h and k agree, the difference of
        step h is kept. Where they do not, that of step K is taken if k confirms it; or that of step h is kept if it
        stands the halving and the small steps show the noise only; otherwise nothing decides. The step h is not tried
        for an argument that it takes beyond 0, against its error σ_i < |x_i|, if k and K agree: the function can be
        undefined there, or endless to compute. The factors are empirical."""
        def differ(a, b, tol, size=0.0):
            return ~(np.abs(a - b) <= rtol * np.maximum(np.maximum(np.abs(a), np.abs(b)), size) + tol)

        small = {i: (along(F, x, i, k[i], y), along(F, x, i, K[i], y))
                 for i in np.flatnonzero((k > 0) & (sds < np.abs(x)) & (np.abs(x) <= h))}
        alone = [i for i, (fine, wide) in small.items()
                 if np.all((fine.D != 0) & (np.abs(fine.D - wide.D) <= 0.1 * rtol * np.abs(fine.D)))]
        D, J, E = central(F, x, h, k, y, jumps, {i: small[i][1] for i in alone})
        D2, J2, _ = (central(F, x, h / 2.0, k, y, jumps, {i: small[i][1]._replace(J=small[i][0].J) for i in alone})
                     if check or strict else (None,) * 3)
        kept, gaps = np.broadcast_to(h, D.shape).copy(), np.zeros(D.shape)
        kept[..., alone] = K[alone]
        for i in np.setdiff1d(np.flatnonzero(k), alone):
            d, jump, err, wider = D[..., i], J[..., i], E[..., i], _WIDER * k[i]
            limited = K[i] > 1.01 * wider                            # σ_i is far below K_i
            fine, wide = small[i] if i in small else (along(F, x, i, k[i], y), None)
            s, js, blur = fine
            even = bends & (d == 0) & (s == 0) & (js != 0)
            if wide is None and (limited or np.any(even)):
                wide = along(F, x, i, K[i], y)
            if D2 is not None:                                       # the halving shows the noise only
                D2[..., i] = np.where(np.abs(d - D2[..., i]) <= 2.0 * err, d, D2[..., i])
            gaps[..., i] = np.where(finer & (d != 0) & (err > 0.25 * np.abs(d)), 0.1 * err, 0.0)
            # 1. Do the small steps contradict h? Where F changes much over h, s, perhaps 0, is judged on |F|/L_i
            moves = np.abs(jump) * h[i] > 1e-3 * np.abs(y)
            size = np.where(moves, np.abs(y) * h[i] / K[i], 0.0)
            apart = differ(d, s, blur) | (False if wide is None else differ(d, wide.D, wide.E))
            # at an even function, the differences are 0 at any step; the Hessian needs a step that sees the curvature
            bent = (even & (np.abs(js / k[i] - wide.J / K[i]) <= 0.1 * np.abs(js / k[i]))
                    & (np.abs(js / k[i]) > 10.0 * np.abs(jump / h[i]))) if np.any(even) else even
            if not np.any(apart | moves | bent):
                continue
            half, jh = lenient(F, x, i, h[i] / 2.0, y)[:2] if D2 is None else (D2[..., i], J2[..., i])
            unhalved = np.abs(jump - 2.0 * jh)                       # at a narrow peak, d is right by symmetry only
            apart |= (size > 0) & (unhalved > 0.1 * np.abs(jump))
            bent = bent | bends & moves & (unhalved > 1e-3 * np.abs(jump))
            apart |= bent
            if not np.any(apart):
                continue
            # 2. Do they confirm each other? For a structure much narrower than |x_i|, K_i may be too large, not √18 σ_i
            wide = along(F, x, i, K[i], y) if wide is None else wide
            def curved(w, step):
                return np.abs(js / k[i] - w.J / step) <= 3e-3 * np.abs(js / k[i]) + blur / k[i]

            sure, step_kept = ~differ(s, wide.D, blur, size) & (~bent | curved(wide, K[i])), K[i]
            if limited and np.any(apart & ~sure):
                other = along(F, x, i, wider, y)
                found = (~differ(s, other.D, 0.0, size) & (np.abs(s) * k[i] > 1e-5 * np.abs(y))
                         | bent & (s == 0) & (other.D == 0) & curved(other, wider))
                wide = _Slope(*(np.where(sure, u, v) for u, v in zip(wide, other)))
                step_kept, sure = np.where(sure, K[i], wider), sure | found
            near, jn, soft = wide
            # 3. Is h better? The small steps move F by no more than the halving of h shows, or not at all (a staircase)
            moved, gap = np.maximum(np.abs(d - half), unhalved), np.where(np.isnan(d), np.inf, np.abs(d - s))
            lost = ((moved <= 10.0 * rtol * np.maximum(np.abs(d), np.abs(y)))
                    & (gap * k[i] <= h[i] * np.maximum(30.0 * moved, rtol * np.abs(y))))
            still = (s == 0) & (js == 0) & (near == 0) & (jn == 0)
            flat = still & (moved <= 0.1 * np.maximum(np.abs(d), np.abs(jump)))
            take = apart & ~flat & (sure | bent & even | (~lost & (4.0 * np.abs(s - near) < gap)))
            doubt = np.fmax(np.fmax(np.abs(d - s), np.abs(s - near)), bent * (np.abs(js) + np.abs(jn)))
            gaps[..., i] = np.where(apart & ~sure & ~lost, doubt, np.where(take, 0.0, gaps[..., i]))
            # 4. The values do not change over the small steps, but over h (a rounded result, or a plateau); or what is
            #    kept is lost in the rounding (E: about ten times the usual error). A second derivative can be exactly 0
            dead = take & still & ((d != 0) | (np.abs(x[i]) > sds[i])) & (np.isfinite(d) | (y.ndim == 1))
            gaps[..., i] = np.where(dead, np.fmax(gap, np.abs(jump)), gaps[..., i])
            noisy = take & (soft > 0.25 * np.abs(near)) & ((near != 0) | (d != 0))
            gaps[..., i] = np.where(noisy, np.maximum(gaps[..., i], 0.1 * soft), gaps[..., i])
            kept[..., i], D[..., i] = np.where(take, step_kept, h[i]), np.where(take, near, d)
            if D2 is not None:
                D2[..., i], J[..., i] = np.where(take, near, half), np.where(take, jn, jump)
                J2[..., i] = np.where(take, js, jh)
        return D, D2, J, J2, kept, gaps

    def frozen(x: np.ndarray, sds: np.ndarray, y: np.ndarray, still: np.ndarray, h: np.ndarray, least) -> None:
        """``still`` (m, n): the outputs that have the same value at the point and at every point displaced along an
        argument. Alarm if one of them changes by more than ``least`` at x_i ± σ_i."""
        at = set()
        for i in np.flatnonzero(np.any(still, axis=0)):
            for t in (x[i] - sds[i], x[i] + sds[i]):
                try:
                    with np.errstate(all="ignore"):
                        v = values(np.where(np.arange(len(x)) == i, t, x))
                        changed = np.abs(v - y) > least
                except Exception:  # noqa: BLE001 (outside the domain of the function: nothing is said)
                    continue
                if np.any(still[:, i] & np.isfinite(v) & changed):
                    at.add(int(i))
        if at:
            _alarm(f"numerical gradient: along the argument(s) number {', '.join(str(i + 1) for i in sorted(at))}, the "
                   f"value does not change over the steps (up to {np.max(h[:, sorted(at)]):.3g}), and the derivative "
                   "found is 0, but it changes at one standard deviation.\n"
                   "- If the point is stationary or on a plateau along this argument, the derivative 0 is right.\n"
                   "- If this argument moves only a small term added to a large one, the term is lost in the rounding: "
                   "propagate the two terms apart.\n"
                   f"- If func is a solver, {_TIGHTEN}, or give gradient=, computed with a tight tolerance as well.\n"
                   f"- If func rounds its result, {_UNROUND}.", strict)

    def grad_fn(x: np.ndarray) -> np.ndarray:
        r = call(gradient, x)
        if complex_output:
            return two_parts(r, "gradient", (len(x),))
        g = np.asarray(_no_complex(r, "gradient"), dtype=float)
        if g.shape == (len(x),) and mo_in == 1:
            g = g[None, :]
        if g.shape != (mo_in, len(x)):
            raise InputError(f"gradient must return an array of shape ({len(x)},) or ({mo_in}, {len(x)})")
        return g

    def elements(args):
        """array_input: the elements of the only argument (a tuple), or, when it holds no quantity, the ndarray that
        ``func`` receives."""
        wanted = "with array_input=True, the wrapped function takes one argument, a one-dimensional array or list"
        if len(args) != 1:
            raise InputError(wanted)
        a = args[0]
        if type(a) is np.ndarray and a.dtype != object:
            return a
        if isinstance(a, (list, tuple)) or (isinstance(a, np.ndarray) and a.ndim):
            if any(isinstance(e, QuantityArray) or getattr(e, "_ec_complex_array", False) is True for e in a):
                raise InputError(wanted)
            if any(isinstance(e, Quantity) or _is_complex_quantity(e) for e in a):
                if any(isinstance(e, (list, tuple)) or getattr(e, "ndim", 0) for e in a):
                    raise InputError(wanted)
                return tuple(a)
            if any(_contains_quantity(e) for e in a):
                raise InputError(wanted)
            try:
                return np.array(a, dtype=float)
            except (TypeError, ValueError, OverflowError):
                return np.array(a)
        if not isinstance(a, QuantityArray) and not _is_complex_quantity(a) or getattr(a, "ndim", 0) != 1:
            raise InputError(wanted)
        return tuple(a.tolist())

    def wrapped(*args):
        if array_input:
            xs = elements(args)
            if isinstance(xs, np.ndarray):
                return func(xs)
            args = xs
        if any(_is_complex_quantity(a) for a in args):
            raise UnsupportedOperationError("a wrapped function takes real quantities: complex quantities are not "
                                            "supported by wrap in this version (pass .real and .imag)")
        if any(isinstance(a, QuantityArray) for a in args):
            raise UnsupportedOperationError("a wrapped function takes scalar quantities: unpack the array, or wrap with "
                                            "array_input=True a function of one array")
        qs = [a for a in args if isinstance(a, Quantity)]
        if not qs:
            return func(*args)
        m = qs[0]._m
        for q in qs[1:]:
            if q._m is not m:
                raise ModelMismatchError("these quantities belong to two different models")
        if m._cert:
            return _certified_call(m, args)
        x = np.array([a._v if isinstance(a, Quantity) else _finite_real(a, "argument") for a in args])
        n = len(x)
        y = values(x)
        mo = len(y)
        fscale = float(np.max(np.abs(y)))
        xscale = max(float(np.max(np.abs(x))), 1.0)
        sds = np.array([math.hypot(*a._s.values()) if isinstance(a, Quantity) else 0.0 for a in args])
        none = np.zeros(n), np.zeros(n)
        low = (np.abs(x) < 1.0) & (step is None)

        lost = []                                                    # displaced points where a value is not finite

        def where(t) -> str:
            at = ", ".join(f"the argument number {i + 1} at {float(t[i])!r} instead of {float(x[i])!r}"
                           for i in np.flatnonzero(t != x))
            return (f"errorcalculus.wrap called the function with {at}, for a numerical derivative; a smaller step=, "
                    "such as 0.01*std, keeps these points within the errors")

        def spread() -> np.ndarray:
            """The standard deviations of the outputs, correlations included."""
            sharps = [a._s if isinstance(a, Quantity) else {} for a in args]
            with np.errstate(all="ignore"):
                return np.array([math.hypot(*(np.dot(g, [s.get(key, 0.0) for s in sharps])
                                              for key in dict.fromkeys(key for s in sharps for key in s))) for g in G])

        def relevant(D, D2, gaps, own, w, tol) -> tuple:
            """D2 and the relative gaps, without the gaps that move no result by more than ``tol`` standard
            deviations (or of the largest second-order term by more than 1e-3); ``w``: the products of standard
            deviations that multiply D. Only with a small argument."""
            with np.errstate(all="ignore"):
                if np.any(own) and not m._conventional:
                    limit = tol * spread().reshape((-1,) + (1,) * (D.ndim - 1))
                    if D.ndim == 3:
                        limit = limit + 1e-3 * np.max(np.abs(D) * w, axis=(1, 2), keepdims=True)
                    gaps = np.where(gaps * w <= limit, 0.0, gaps)
                    D2 = np.where(np.abs(D - D2) * w <= limit, D, D2)
                return D2, np.where(gaps > 0, np.minimum(gaps / np.abs(D), 1.0), 0.0)

        def told(F):
            """F, with a note (from Python 3.11 on) on an error that it raises at a displaced point."""
            def at(t):
                try:
                    v = F(t)
                except Exception as e:
                    if hasattr(e, "add_note"):
                        e.add_note(where(t))
                    raise
                if not np.all(np.isfinite(v)):
                    lost.append(t.copy())
                return v
            return at

        def finite(D, F) -> None:
            """An error that names the displaced point, if D, the derivative of F (last axis: the arguments), is not
            finite because of it, and not because of F at x."""
            bad = ~np.all(np.isfinite(D), axis=tuple(range(D.ndim - 1))) & (sds > 0)
            for t in lost:
                if np.all(np.isfinite(F)) and np.any(bad) and np.all(bad | (t == x)):
                    raise (NumericalDerivativeError if strict else NonFiniteError)(
                        f"the function is not finite (nan or infinite) at a displaced point: {where(t)}")

        near = told(values)

        def rounded(t):
            v = near(t)
            return v, 8.0 * _EPS * np.abs(v)

        # gradient
        if gradient is not None:
            G = grad_fn(x)
        else:
            h1, eps3 = steps(x, 1.0 / 3.0), _EPS ** (1.0 / 3.0)
            k1, K1 = _small_steps(x, sds, h1, 1.0 / 3.0) if step is None else none
            G, G2, J1, J2, h1s, gaps = two_scales(rounded, x, h1, k1, K1, sds, y, gradient_rtol, check or strict,
                                                  m._order == 2 and hessian is None)
            finite(G, y)
            if check or strict:
                own = np.broadcast_to(k1 > 0, G.shape)               # judged on their own scale
                G2, gaps = relevant(G, G2, gaps, own, sds, gradient_rtol)
                left = np.where(own, 0.0, G)
                _report("gradient", left, np.where(own, 0.0, G2), fscale / xscale, gradient_rtol, strict,
                        np.maximum(gaps, _hidden(G, G2, low, sds, y, gradient_rtol)))
                _corner(J1, J2, np.where(own, np.maximum(np.abs(G), np.abs(y)[:, None] * eps3 / h1s),
                                         max(float(np.max(np.abs(left))), fscale / xscale)), strict)
                still = (G == 0) & (G2 == 0) & (J1 == 0) & (J2 == 0) & (sds > 0)
                if np.any(still) and not m._conventional:
                    frozen(x, sds, y, still, h1s, gradient_rtol * spread())
        # Hessian (order 2 only)
        H = None
        if m._order == 2:
            if hessian is not None:
                r = call(hessian, x)
                H = (two_parts(r, "hessian", (n, n)) if complex_output
                     else np.asarray(_no_complex(r, "hessian"), dtype=float))
                if H.shape == (n, n) and mo == 1:
                    H = H[None]
                if H.shape != (mo, n, n):
                    raise InputError(f"hessian must return an array of shape ({n}, {n}) or ({mo_in}, {n}, {n})")
                if _relative_gap(H, np.swapaxes(H, 1, 2)) > hessian_rtol:
                    raise InputError("the Hessian given is not symmetric")
                H = 0.5 * (H + np.swapaxes(H, 1, 2))
            else:
                def gfun(t):
                    """The gradient, given or by the steps kept at x (they can depend on the output), and its error."""
                    if gradient is not None:
                        D = told(grad_fn)(t)
                        return D, 8.0 * _EPS * np.abs(D)
                    D, E = np.empty_like(G), np.empty_like(G)
                    for j in range(n):
                        for h in dict.fromkeys(h1s[:, j].tolist()):
                            d, _, e = along(rounded, t, j, h)
                            D[:, j], E[:, j] = (np.where(h1s[:, j] == h, u, v) for u, v in ((d, D[:, j]), (e, E[:, j])))
                    return D, E

                h2 = steps(x, 0.25)
                k2, K2 = _small_steps(x, sds, h2, 0.25) if step is None else none
                H, H2, _, _, _, gaps = two_scales(gfun, x, h2, k2, K2, sds, G, hessian_rtol, False,
                                                  finer=gradient is None and h1s < h1)
                H = 0.5 * (H + np.swapaxes(H, 1, 2))
                finite(H, G)
                if check or strict:
                    H2 = 0.5 * (H2 + np.swapaxes(H2, 1, 2))
                    own = np.broadcast_to((k2 > 0)[:, None] | (k2 > 0), H.shape)
                    H2, gaps = relevant(H, H2, gaps, own, 0.5 * np.outer(sds, sds), 6e-10)
                    _report("Hessian", np.where(own, 0.0, H), np.where(own, 0.0, H2), fscale / xscale ** 2,
                            hessian_rtol, strict, np.maximum(gaps, _hidden(H, H2, low, sds, y, hessian_rtol)),
                            "func" if gradient is None else "gradient")
        outs = [_rule_n(m, list(args), float(y[o]), G[o], None if H is None else H[o]) for o in range(mo)]
        if complex_output:
            from ._complex import complex_quantity

            outs = [complex_quantity(outs[o], outs[mo_in + o]) for o in range(mo_in)]
        return outs[0] if n_outputs is None else tuple(outs)

    def exact_floats(r, shape, what):
        """The numbers returned by the user's code as floats, each exactly (certified mode)."""
        raw = np.asarray(r, dtype=object)
        if raw.shape != shape:
            raise InputError(f"{what} must return an array of shape {shape}")
        out = np.empty(shape)
        for i, v in np.ndenumerate(raw):
            if not _is_number(v):
                _no_complex(v, what)
                raise InputError(f"{what} must return numbers")
            try:
                f = float(v)
            except OverflowError:
                raise NonFiniteError(f"{what} returned a number beyond the largest float") from None
            if not math.isfinite(f):
                raise NonFiniteError(f"{what} returned a number that is not finite ({v!r})")
            if f != (v.item() if isinstance(v, np.generic) else v):
                raise UncertifiedError(f"certified mode: {what} returned {v!r}, which is not a floating-point "
                                       "number; it would be rounded")
            out[i] = f
        return out

    def _certified_call(m, args):
        """The certified mode: the value, the gradient and (order 2) the Hessian that the user's functions return are
        taken as exact, and each output is the float nearest to the rule they define; numerical derivatives are not
        certified."""
        from . import _certmath
        from ._array import _cert_apply

        if complex_output:
            raise UncertifiedError("certified mode: complex quantities are not supported in a certified model; "
                                   "declare the model without certified=True")
        if gradient is None or (m._order == 2 and hessian is None):
            raise UncertifiedError("certified mode: a wrapped function needs its gradient (and, at order 2, its "
                                   "Hessian): numerical derivatives are not certified")
        x = [a._v if isinstance(a, Quantity) else _finite_real(a, "argument") for a in args]
        xs = [float(t) for t in x]
        n = len(xs)
        mo = 1 if n_outputs is None else n_outputs
        r = call(func, xs)
        y = exact_floats(r if n_outputs is not None else [r], (mo,), "the wrapped function")
        g = np.asarray(call(gradient, xs), dtype=object)
        if g.shape == (n,) and mo == 1:
            g = g[None, :]
        G = exact_floats(g, (mo, n), "gradient")
        H = None
        if m._order == 2:
            h = np.asarray(call(hessian, xs), dtype=object)
            if h.shape == (n, n) and mo == 1:
                h = h[None]
            H = exact_floats(h, (mo, n, n), "hessian")
        qa = [_as_qa(a, m) for a in args]
        outs = []
        for o in range(mo):
            pt = _certmath.point_wrap(float(y[o]), G[o].tolist(), None if H is None else H[o].tolist())
            outs.append(_cert_apply([pt], qa, ())._element(0))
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
    _no_complex(F, f"{what}: the function")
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
            m2._pair, m2._conventional = (ids[0], ids[1]), True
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
    x = np.atleast_1d(np.asarray(_no_complex(at, "at"), dtype=float))
    if x.ndim != 1:
        raise InputError("at must be a point (one-dimensional)")
    if not np.all(np.isfinite(x)):
        raise InputError("at must be finite")
    n = len(x)
    m1 = Model(order=1)
    m1._conventional = True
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
