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


def _corner(J1: np.ndarray, J2: np.ndarray, scale: float, strict: bool) -> None:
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
    msg = (f"numerical gradient: the one-sided derivatives differ by about {jump:.3g}, a jump that does not shrink "
           "when the step is halved: within the step the function has a corner (max at a tie, abs at 0) or bends on "
           "a scale smaller than the step, and the central difference is the mean of the two slopes at this step, "
           "which need not be the derivative at the point. At a corner the error calculus does not apply; give the "
           "gradient (of the branch that applies), a step below the scale of the bend, or move away from the corner")
    if strict:
        raise NumericalDerivativeError(msg)
    warnings.warn(msg, NumericalDerivativeWarning, stacklevel=3)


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
    """Turn ``func(*floats) -> float`` (or a sequence of ``n_outputs`` floats) into a function of quantities.

    The wrapped function accepts numbers (it then calls ``func`` directly) or quantities. ``gradient(*floats)``
    returns (n,) or (m, n), ``hessian(*floats)`` (n, n) or (m, n, n); at order 1 the Hessian is neither requested nor
    computed. Missing derivatives are computed by central differences: step ``ε^(1/3)·max(|x_i|, 1)`` for the gradient,
    differences of the gradient (exact if given) with step ``ε^(1/4)·max(|x_i|, 1)`` for the Hessian; ``step`` (a number
    or an array of n steps) replaces both. Each numerical derivative is recomputed with half the step: if the
    relative gap (max norm) exceeds ``gradient_rtol`` / ``hessian_rtol``, a :class:`NumericalDerivativeWarning` is
    issued (``check=True``), or a :class:`NumericalDerivativeError` raised (``strict=True``). The same evaluations
    detect a corner of ``func`` within the step (``max``, ``abs`` at a tie), or a bend sharper than the step can
    resolve: the one-sided differences then differ by a jump that does not shrink with the step, and the same warning
    (or error) is given; the values are unchanged.

    The derivatives given (``gradient``, ``hessian``) are trusted: they are never compared with ``func``; ``check``
    and ``strict`` concern the numerical derivatives only. A wrong gradient gives a wrong Γ, and a wrong bias, without
    a message: compare the derivatives with ``func`` once, at a point or two, with :func:`check_derivatives`
    (``converged=True``). The steps of the numerical derivatives are too large for an argument much smaller than 1 (a
    length in metres): give ``step``.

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

    def central(F, x: np.ndarray, h: np.ndarray, jumps=None, y=None) -> np.ndarray:
        """Central differences of F (x -> array) along each coordinate: result (..., n). With ``jumps`` (a list) and
        ``y`` = F(x), also the jump of the one-sided differences, right minus left, from the same evaluations."""
        cols = []
        for i in range(len(x)):
            xp, xm = x.copy(), x.copy()
            xp[i] += h[i]
            xm[i] -= h[i]
            fp, fm = F(xp), F(xm)
            cols.append((fp - fm) / (xp[i] - xm[i]))
            if jumps is not None:
                jumps.append((fp - y) / (xp[i] - x[i]) - (y - fm) / (x[i] - xm[i]))
        return np.stack(cols, axis=-1)

    def grad_fn(x: np.ndarray) -> np.ndarray:
        r = call(gradient, x)
        if complex_output:
            return two_parts(r, "gradient", (len(x),))
        g = np.asarray(_no_complex(r, "gradient"), dtype=float)
        if g.shape == (len(x),) and mo_in == 1:
            g = g[None, :]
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
        # gradient
        if gradient is not None:
            G = grad_fn(x)
        else:
            h1 = steps(x, 1.0 / 3.0)
            if check or strict:
                J1, J2 = [], []
                G = central(values, x, h1, J1, y)
                _report("gradient", G, central(values, x, h1 / 2.0, J2, y), fscale / xscale, gradient_rtol, check,
                        strict)
                _corner(np.stack(J1, axis=-1), np.stack(J2, axis=-1), max(float(np.max(np.abs(G))), fscale / xscale),
                        strict)
            else:
                G = central(values, x, h1)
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
                    raise InputError(f"hessian must return an array of shape {(n, n) if mo_in == 1 else (mo_in, n, n)}")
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
    x = np.atleast_1d(np.asarray(_no_complex(at, "at"), dtype=float))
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
