"""Elementary functions, user functions (``wrap``) and sensitivities (private; public names in ``calculus``)."""

from __future__ import annotations

import functools
import math
import warnings

import numpy as np

from . import _rules
from ._real import refuse_complex as _no_complex, unmasked as _unmasked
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


_PAIR = math.sqrt(18.0)       # ratio of the two small steps of G80; irrational: no chance agreement of rounded values


def _small_steps(x: np.ndarray, sds: np.ndarray, h: np.ndarray, power: float) -> np.ndarray:
    """The larger K_i of the two small steps of the arguments below 1 (G80), the other being K_i/√18; 0 for |x_i| ≥ 1,
    and where the step h_i = ε^power is not above K_i, or is below 1e-3 of the argument and below its standard deviation
    σ_i.

    K_i = ε^power·max(|x_i|, 200σ_i), the step of an argument of order 1 in the unit of x_i. Next to 0, |x_i| says
    nothing of the scale of the function, but it is smooth over many σ_i, or the linearisation has no meaning: 200σ_i,
    so that the steps are about σ_i/1000 (gradient) and σ_i/50 (Hessian). K_i/√18 does not exceed σ_i, unless this is
    below 1e-8 |x_i|, where rounding dominates."""
    L = np.where(np.abs(x) < 1.0, np.maximum(np.abs(x), sds), 0.0)
    K = _EPS ** power * np.maximum(L, np.where(L > 0, 200.0 * sds, 0.0))
    K = np.where(sds > 0, np.minimum(K, _PAIR * np.maximum(sds, 1e-8 * L)), K)
    return np.where(((h > 1e-3 * L) | (0 < sds) & (sds < h)) & (K < h), K, 0.0)


# the advice of the warnings of wrap (measured on a bisection and on values rounded to 3 to 8 decimals)
_TIGHTEN = "tighten its tolerance, to about 1e-12 (1e-9 may do at order 1)"
_UNROUND = ("return the value before the rounding; or, only if one standard deviation moves the result by at least "
            "1000 units of its last digit (100 at order 1), take a larger step=, one standard deviation (a warning can "
            "then come back on a right result).\n  If one standard deviation moves it less, a step= that moves it by that "
            "much is right as well, but only below 1/10 of the scale over which the function varies")


def _alarm(msg: str, strict: bool) -> None:
    if strict:
        raise NumericalDerivativeError(msg)
    warnings.warn(msg, NumericalDerivativeWarning, stacklevel=4)


def _above(gap: float, rtol: float) -> str:
    """``gap > rtol`` with 3 digits, or as many as it takes for the two numbers to be written differently."""
    for digits in range(3, 18):
        a, b = f"{gap:.{digits}g}", f"{rtol:.{digits}g}"
        if a != b:
            break
    return f"relative gap {a} > {b}"


def _report(what: str, D1: np.ndarray, D2: np.ndarray, floor: float, rtol: float, strict: bool, gaps,
            of: str = "func") -> None:
    """Step-halving check: the gap (max norm) between the two estimates, relative to max|D1|, but never
    to less than ``floor``, the natural scale of the derivative (|f|/x for the gradient, |f|/x² for the Hessian,
    x = max(max|x_i|, 1)). Without the floor a derivative that is zero or tiny (stationary point, linear function
    at order 2) raised spurious alarms. Alarm when max|D1 − D2| > rtol·max(max|D1|,
    floor), or for the entries where ``gaps``, the relative doubts of the small steps, is not 0. ``of``
    is the function whose differences are taken, func or gradient."""
    gap = float(np.max(np.abs(D1 - D2), initial=0.0))
    scale = float(np.max(np.abs(D1), initial=0.0))
    plateau = ""
    if not gap <= rtol * max(scale, floor):
        seen = f"the step-halving check gives a {_above(gap / (scale or min(gap, 1e-300)), rtol)}"
    elif np.any(gaps):
        at = ", ".join(str(i + 1) for i in np.flatnonzero(np.any(gaps, axis=tuple(range(gaps.ndim - 1)))))
        seen = f"along the argument(s) number {at}, the differences at several steps disagree, or are lost in the " \
               f"rounding of the values, {_above(float(np.max(gaps)), rtol)}"
        plateau = "- If the function is constant (saturated, clipped) or stationary at the point, a derivative 0 is right.\n"
    else:
        return
    other = ", or give gradient=, computed with a tight tolerance as well" if of == "func" else ""
    if what == "Hessian" and other:
        other += " (if this warning persists, the bias is far below the standard deviation, or needs the gradient)"
    _alarm(f"numerical {what}: {seen} (beyond the rounding noise). This gap is between two "
           "estimates of the derivative; it is not the error of the result, often much smaller.\n"
           f"- If {of} is a solver, {_TIGHTEN}{other}; a step= can hide its error without removing it.\n"
           f"- If {of} rounds its result, {_UNROUND}.\n{plateau}"
           f"- If {of} is a formula, give the {what} explicitly, or a step= of about 1/1000 of the scale over which "
           "it varies.\n"
           f"- If {of} interpolates a table linearly, give a step= of about 1/1000 of the spacing of its points, or "
           "interpolate with a cubic spline.", strict)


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
           "- If it bends on a scale smaller than the step, and only then, give a step= of about 1/1000 of this "
           "scale, or the gradient.", strict)


def _complex_values(r, what: str) -> np.ndarray:
    """The numbers returned by the user's code, as a complex array (real ones have a zero imaginary part)."""
    _unmasked(r)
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
      computed with a tight tolerance as well. The differences amplify the error of a loose one, and a smaller step
      makes it worse.
    - If ``func`` rounds its result, return the value before the rounding. If you cannot, and only if one standard
      deviation moves the result by at least 1000 units of its last digit (100 at order 1), take ``step=std``: a
      warning can then come back on a right result (``gradient_rtol=`` and ``hessian_rtol=`` set its threshold).
    - If ``func`` is expensive, give ``gradient=``. For n arguments, order 1 takes 4n + 1 calls of ``func`` and order 2
      takes 8n² + 4n + 1, and small arguments up to 2.5 times as many. With the gradient, order 2 takes 1 call
      of ``func`` and 4n + 1 of ``gradient`` (up to twice as many for small arguments). An argument
      without effect over the steps takes up to 8 more. The plain numbers among the arguments count as well:
      ``wrap(lambda l: f(l, 1e-6, 1.5))`` avoids them.

    A :class:`NumericalDerivativeWarning` says that a derivative is in doubt, and why; ``strict=True`` raises a
    :class:`NumericalDerivativeError` instead, and ``check=False`` gives no warning, for half of the calls (about as
    many for small arguments). Some errors give none: the page *An external solver* of the documentation lists them,
    with the details of what follows.

    The derivatives given are trusted: they are never compared with ``func``, and a wrong gradient gives a wrong Γ, and
    a wrong bias, without a message. Compare them once with :func:`check_derivatives`
    (``converged=True``).
    ``gradient(*floats)`` returns (n,) or (m, n), a number for one argument and one output (``hessian`` too), ``hessian(*floats)`` (n, n) or (m, n, n); at order 1 the Hessian is
    neither requested nor computed.

    The step is ``ε^(1/3)·max(|x_i|, 1)`` for the gradient and ``ε^(1/4)·max(|x_i|, 1)`` for the Hessian, by differences
    of the gradient; ``step`` (a number or an array of n steps) replaces both, and is used as given. One number serves
    all the arguments: if their sizes differ, give one step for each (above, ``step=[1.0, 1e-9]``), since a step far too
    small for an argument gives a wrong bias without a warning. Each derivative is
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
    if isinstance(step, (np.ndarray, list)):
        step = step.copy()                                 # read at each call: the array of the user may change

    def call(fn, x):
        """``fn`` (func, gradient or hessian) at the floats x, in the form of the user's functions."""
        return _unmasked(fn(np.array(x, dtype=float)) if array_input else fn(*[float(t) for t in x]))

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
                                                       f"an array of shape {shape if mo_in == 1 else (mo_in, *shape)}"))
        return np.concatenate([c.real, c.imag])

    def values(x: np.ndarray) -> np.ndarray:
        r = call(func, x)
        if complex_output:
            return two_parts(r, "the wrapped function", ())
        if type(r) is float and n_outputs is None:         # the usual case, first: this is called at every point
            return np.array([r])
        r = _no_complex(r, "the wrapped function")
        if n_outputs is None:
            if not _is_number(r):
                raise InputError("the wrapped function must return a number (or give n_outputs=)")
            return np.array([float(r)])
        out = np.asarray(r, dtype=float).copy("K")  # a copy: func may return the same array at each call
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

    def along(F, x: np.ndarray, i: int, h: float, y=None, noisy=False) -> tuple:
        """The central difference of F along the coordinate i; with ``y`` = F(x), the jump of the one-sided differences,
        right minus left, from the same evaluations. With ``noisy``, F returns its value and the error of its rounding,
        and the third result is that of the difference (0 without), read at the displaced points: far from a small x_i,
        the values can be much larger than at x."""
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        fp, fm, noise = F(xp), F(xm), 0.0
        if noisy:
            (fp, ep), (fm, em) = fp, fm
            noise = np.maximum(ep, em) / h
        D = (fp - fm) / (xp[i] - xm[i])
        J = D if y is None else (fp - y) / (xp[i] - x[i]) - (y - fm) / (x[i] - xm[i])
        return D, J, noise

    def lenient(F, x, i, h, y) -> tuple:
        """The same where small steps are tried as well: nan if F is not defined at a displaced point."""
        try:
            with np.errstate(all="ignore"):
                return along(F, x, i, h, y)
        except Exception:  # noqa: BLE001 (any error of the user's code; the small steps let it through)
            return (np.full(y.shape, np.nan),) * 3

    def plateau(F, x: np.ndarray, i: int, h: float, sd: float, y, o: int) -> bool:
        """The output o has the value y at x and at the points of the steps compared, and another one at one standard
        deviation. Is it a constant that a straight line continues (max, clip, a median: the derivative 0 is right), on
        each side where it moves?

        The line read just beyond x_i ± sd meets the constant at a corner, between h and sd from x_i; at h/2 beyond this
        corner, the value must be on the line. Rounded values fail. So does an iteration that starts from the solution
        at x, returns it while the residual is below its tolerance, and is accurate as soon as it moves (Newton): the
        line meets this value where the residual is 0; where the values do not move up to h, the tolerance spans more
        than h/2 beyond this point, and the value there is still the constant.

        Not seen: a slow iteration (under-relaxed) that stops as soon as it enters its tolerance. Its values are the
        constant, then the line shifted by the tolerance: those of a dead zone."""
        def at(side: float, c: float) -> float:
            t = x.copy()
            t[i] += side * c
            return float(F(t)[o] - y[o])

        for side in (1.0, -1.0):
            move = at(side, sd)
            if move != 0:
                slope = (at(side, sd * (1.0 + 1.0 / _PAIR)) - move) * _PAIR / sd
                corner = sd - move / slope if slope != 0 else math.inf
                if not (h <= corner <= sd
                        and abs(at(side, corner + 0.5 * h) - slope * 0.5 * h) <= 0.05 * h * abs(slope)):
                    return False
        return True

    def two_scales(F, x, h, K, y, rtol, jumps, sds) -> tuple:
        """The central differences along each coordinate, arrays (..., n): D, D2 at the second step, their jumps J and
        J2, the step kept, and the possible error of D. F(i, c) is the function whose differences along i are taken, c
        being 0 for the step h_i and its half, 1/√18 and 1 for the small steps K_i/√18 and K_i, where it returns its
        rounding error as well.

        The rule, where K_i is not 0 (G80):

        1. the difference of step h is kept as long as that of step K/√18 agrees with it (within rtol);
        2. if not, that of step K replaces it if the two small steps confirm each other and halving h moves its
           difference (or the jump J, which should be halved), each by a tenth of the gap between h and K;
        3. there is a doubt, of the size of the gap, if they disagree and the replacement is refused; or if the slope
           between x_i - σ_i and x_i + σ_i, the range the error calculus is about, does not confirm the small step kept
           (or the value that moves at no step, for any argument, unless it is a plateau of a piecewise linear
           function), beyond the curvature that σ_i explains.

        For a smooth function halving h moves the difference by 3/4 of its error: a tenth is far below, and a gap that
        the halving does not see comes from the small steps (the tolerance of a solver, a rounding), not from h. For
        x^p the slope over ±σ differs by (p-1)(p-2)/6·(σ/x)², less than 4(σ/x)² for -3 ≤ p ≤ 6. On a scale shorter than
        x_i, the curvature is read in the differences: where those of steps h, h/2 and K follow the law in h² (3/4 of
        the gap, within a tenth), the slope over ±σ differs by about (σ/h)² times the gap; 1.5 times this is allowed."""
        former = [functools.partial(lenient if K[i] else along, F(i, 0), x, i) for i in range(len(x))]
        first = [f(h[i], y if jumps or K[i] else None) for i, f in enumerate(former)]
        half = [f(h[i] / 2.0, y if jumps or K[i] else None) if check or strict or K[i] else first[i]
                for i, f in enumerate(former)]
        out = np.empty((6, *y.shape, len(x)))
        with np.errstate(all="ignore"):
            for i, ((d, j, _), (d2, j2, _)) in enumerate(zip(first, half)):
                kept, gap, bend, s, js = h[i], 0.0, 0.0, d, j
                doubt = np.abs(d - d2) * (K[i] > 0 or not jumps)     # a first derivative of step h alone: see _report
                if K[i]:
                    s, js, noise = along(F(i, 1.0 / _PAIR), x, i, K[i] / _PAIR, y, True)
                    if not np.all(np.abs(d - s) <= rtol * np.abs(s)):
                        S, jS, lost = along(F(i, 1.0), x, i, K[i], y, True)
                        gap = np.where(np.isfinite(d), np.abs(d - S), np.inf)
                        smooth = np.abs((d - d2) - 0.75 * (d - S)) <= 0.1 * gap
                        bend = np.where(smooth, 1.5 * (sds[i] / h[i]) ** 2 * gap, 0.0)
                        apart = ~(np.abs(d - s) <= rtol * np.abs(s)) & (gap > lost)
                        moved = np.fmax(doubt, np.abs(j - 2.0 * j2))
                        moves = ~(moved <= 0.1 * gap) | (np.abs(s) * h[i] > np.abs(y))      # or h beyond the scale of F
                        take = apart & moves & (np.abs(s - S) <= 0.1 * gap)
                        doubt = np.where(apart, gap, np.fmin(moved, gap))
                        sure = np.where(S != 0, np.abs(s - S) - np.minimum(noise, 1e-3 * np.abs(S)), gap)
                        new = ((S, d), (s, d2), (jS, j), (K[i], kept), (sure, doubt))
                        d, d2, j, kept, doubt = (np.where(take, u, v) for u, v in new)
                    # a corner is a jump at every step where the function moves
                    j2 = np.where(((s != 0) | (js != 0)) & (np.abs(js) < np.abs(j2)), js, j2)
                flat, small = (s == 0) & (js == 0) & (j == 0) if jumps else False, kept == K[i]
                if jumps and sds[i] > 0 and np.any(flat | small):
                    across, jump, _ = lenient(F(i, 0), x, i, sds[i], y)
                    off = np.abs(across - d) + flat * np.abs(jump)
                    off = off * ~(off <= 0.1 * gap + bend + 4.0 * (sds[i] / x[i]) ** 2 * np.abs(d))
                    frozen = np.flatnonzero(flat & (off > 0))
                    try:
                        if len(frozen) and all(plateau(F(i, 0), x, i, h[i], sds[i], y, o) for o in frozen):
                            off = np.where(flat, 0.0, off)
                    except Exception:  # noqa: BLE001 (any error of the user's code: not confirmed)
                        pass
                    doubt = np.where((flat | small) & (off > 0), np.fmax(off, gap), doubt)
                for column, v in zip(out, (d, d2, j, j2, kept, doubt)):
                    column[..., i] = v
        return tuple(out)

    def grad_fn(x: np.ndarray) -> np.ndarray:
        r = call(gradient, x)
        if complex_output:
            return two_parts(r, "gradient", (len(x),))
        if type(r) is not list or any(type(v) is not float for v in r):        # the usual case needs no search
            r = _no_complex(r, "gradient")
        g = np.asarray(r, dtype=float).copy("K")  # a copy, as for the values
        if mo_in == 1 and (g.shape == (len(x),) or g.shape == () and len(x) == 1 and r is not None):         # a number: the derivative with respect to the only one
            g = g.reshape(1, len(x))
        if g.shape != (mo_in, len(x)):
            raise InputError(f"gradient must return an array of shape {(len(x),) if mo_in == 1 else (mo_in, len(x))}")
        return g

    def elements(args):
        """array_input: the elements of the only argument (a tuple), or, when it holds no quantity, the ndarray that
        ``func`` receives."""
        wanted = "with array_input=True, the wrapped function takes one argument, a one-dimensional array or list"
        if len(args) != 1:
            raise InputError(wanted)
        a = _unmasked(args[0])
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

    def advice(n, options):
        """For a call with n arguments and options: the expression to write. A quantity must be an argument of the wrapped
        function, or an element of its array; the other options go inside."""
        for k, v in options.items():
            if _is_complex_quantity(v) or (_contains_quantity(v) and not isinstance(v, Quantity)):
                return f"{k}= holds a complex quantity or several quantities: give it by position"
        qs = [k for k, v in options.items() if isinstance(v, Quantity)]
        x = "arg" if any(k.startswith("x") for k in options) else "x"
        if array_input:
            inside = {k: f"{x}[{i - len(qs)}]" for i, k in enumerate(qs)}
            first, takes = [f"{x}[:-{len(qs)}]" if qs else x], x
            given = f"[*{x}, {', '.join(qs)}]" if qs else x
        else:
            inside, first = {k: k for k in qs}, [x] if n == 1 else [f"{x}{i + 1}" for i in range(n)]
            takes = given = ", ".join(first + qs)
        call = ", ".join(first + [f"{k}={inside.get(k, '...')}" for k in options])
        kept = "".join([f", {k}={v}" for k, v in (("array_input", array_input), ("n_outputs", n_outputs),
                                                  ("complex_output", complex_output)) if v]
                       + [f", {k}=..." for k, v in (("gradient", gradient), ("hessian", hessian), ("step", step))
                          if v is not None])
        return f"write ec.wrap(lambda {takes}: f({call}){kept})({given})"

    def wrapped(*args, **options):
        if options:
            raise TypeError(f"a wrapped function takes positional arguments only: {advice(len(args), options)}")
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
        low = step is None and bool(np.any(np.abs(x) < 1.0))
        own = np.zeros(n) if m._conventional else sds

        def small_steps(h, power) -> np.ndarray:
            return _small_steps(x, own, h, power) if low else np.zeros(n)

        def spread() -> np.ndarray:
            """The standard deviations of the outputs, correlations included."""
            sharps = [a._s if isinstance(a, Quantity) else {} for a in args]
            with np.errstate(all="ignore"):
                return np.array([math.hypot(*(np.dot(g, [s.get(key, 0.0) for s in sharps])
                                              for key in dict.fromkeys(key for s in sharps for key in s))) for g in G])

        def doubtful(D, doubt, tol, rtol) -> np.ndarray:
            """The relative doubts on the derivatives that can move a result: by more than ``tol`` standard deviations
            and ``rtol`` times its largest term or (for a derivative that is not 0) the value, w being the products of
            standard deviations that multiply D, the gradient or the Hessian. 0 for the others."""
            if not doubt.any():                  # the usual case: 0 everywhere, if largest·(1 + Σσ)² does not overflow
                largest = fscale + sum(map(abs, G.ravel().tolist())) + sum(map(abs, D.ravel().tolist()))
                if math.isfinite(largest * (1.0 + sum(sds.tolist())) * (1.0 + sum(sds.tolist()))):
                    return doubt
            w = sds if D.ndim == 2 else 0.5 * np.outer(sds, sds)
            axes = tuple(range(1, D.ndim))
            with np.errstate(all="ignore"):
                y1, spread1 = (np.expand_dims(np.abs(v), axes) for v in (y, spread()))
                largest = np.max(np.abs(D) * w, axis=axes, keepdims=True)
                limit = tol * spread1 + rtol * np.maximum(largest, y1 * w * (D != 0))
                return np.where(~(doubt * w <= limit), np.fmin(doubt / np.abs(D), 1.0), 0.0)

        def told(F, noisy=False):
            """F, and its rounding error if ``noisy``; with a note (Python 3.11 on) on an error at a displaced point."""
            def at(t):
                try:
                    v = F(t)
                    return (v, 2.0 * _EPS * np.abs(v)) if noisy else v
                except Exception as e:
                    for i in np.flatnonzero(t != x) if hasattr(e, "add_note") else ():
                        e.add_note(f"errorcalculus.wrap called the function with the argument number {i + 1} at "
                                   f"{float(t[i])!r} instead of {float(x[i])!r}, for a numerical derivative; a smaller "
                                   "step=, such as 0.01*std, keeps these points within the errors")
                    raise
            return at

        near = told(values), told(values, True)          # without and with the rounding error

        # gradient
        if gradient is not None:
            G = grad_fn(x)
        else:
            h1, eps3 = steps(x, 1.0 / 3.0), _EPS ** (1.0 / 3.0)
            K1 = small_steps(h1, 1.0 / 3.0)
            G, G2, J1, J2, h1s, doubt = two_scales(lambda i, c: near[c > 0], x, h1, K1, y, gradient_rtol,
                                                   check or strict, own)
            if check or strict:
                left, left2 = G, G2
                if K1.any():                                         # judged on their own scale
                    left, left2 = np.where(K1 > 0, 0.0, G), np.where(K1 > 0, 0.0, G2)
                _report("gradient", left, left2, fscale / xscale, gradient_rtol, strict,
                        doubtful(G, doubt, 0.0, gradient_rtol))
                scale = max(float(np.max(np.abs(left))), fscale / xscale)
                if K1.any():
                    scale = np.where(K1 > 0, np.maximum(np.abs(G), np.abs(y)[:, None] * eps3 / h1s), scale)
                _corner(J1, J2, scale, strict)
        # Hessian (order 2 only)
        H = None
        if m._order == 2:
            if hessian is not None:
                r = call(hessian, x)
                H = (two_parts(r, "hessian", (n, n)) if complex_output
                     else np.asarray(_no_complex(r, "hessian"), dtype=float).copy("K"))
                if mo == 1 and (H.shape == (n, n) or H.shape == () and n == 1 and r is not None):
                    H = H.reshape(1, n, n)
                if H.shape != (mo, n, n):
                    raise InputError(f"hessian must return an array of shape {(n, n) if mo_in == 1 else (mo_in, n, n)}")
                if _relative_gap(H, np.swapaxes(H, 1, 2)) > hessian_rtol:
                    raise InputError("the Hessian given is not symmetric")
                H = 0.5 * (H + np.swapaxes(H, 1, 2))
            else:
                def gfun(i, c):
                    """The gradient, given or by the steps kept at x (they can depend on the output), and its error if
                    c > 0; for the differences along i by the steps c·K_i, that of the argument i is c·K_i as well."""
                    if gradient is not None:
                        return told(grad_fn, c > 0)

                    def at(t):
                        D, E = np.empty_like(G), np.empty_like(G) if c else None
                        for j in range(n):
                            kept = [c * K2[i] or h1[i]] if j == i else kept1[j]
                            for h in dict.fromkeys(kept):
                                d, _, e = along(near[c > 0], t, j, h, None, c > 0)
                                rows = np.equal(kept, h) if len(kept) > 1 else slice(None)     # the outputs of step h
                                D[rows, j] = d[rows]
                                if c:
                                    E[rows, j] = e[rows]
                        return (D, E) if c else D
                    return at

                h2 = steps(x, 0.25)
                K2 = small_steps(h2, 0.25)
                kept1 = None if gradient is not None else h1s.T.tolist()
                H, H2, _, _, _, doubt = two_scales(gfun, x, h2, K2, G, hessian_rtol, False, own)
                H = 0.5 * (H + np.swapaxes(H, 1, 2))
                if check or strict:
                    H2 = 0.5 * (H2 + np.swapaxes(H2, 1, 2))
                    if K2.any():
                        small = (K2 > 0)[:, None] | (K2 > 0)
                        left, left2 = np.where(small, 0.0, H), np.where(small, 0.0, H2)
                        doubt = np.where(small, doubt, 0.0)
                    else:
                        left, left2, doubt = H, H2, np.zeros_like(H)
                    _report("Hessian", left, left2, fscale / xscale ** 2, hessian_rtol, strict,
                            doubtful(H, doubt, 6e-10, hessian_rtol),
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
