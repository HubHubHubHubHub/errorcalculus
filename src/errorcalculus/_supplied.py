"""Derivatives supplied by the user (private; public names in ``calculus``): ``check_derivatives`` compares them with
differences of the function; ``error_directions`` and ``from_derivatives`` build a quantity from derivatives that are
already computed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial

import numpy as np

from . import _scope
from ._array import QuantityArray, _dep_mask, _partner, array
from ._core import (
    Quantity,
    _EMPTY,
    _finite_real,
    _is_complex_quantity,
    _is_number,
    _new,
    _sharp_matrix,
    covariance_matrix,
)
from ._functions import _complex_values, _relative_gap, _rule_n
from ._real import has_complex, refuse_complex as _no_complex, unmasked as _unmasked
from .errors import (
    InputError,
    ModelMismatchError,
    NonFiniteError,
    SuppliedDerivativeError,
    SuppliedDerivativeWarning,
    UncertifiedError,
    UnsupportedOperationError,
)

_EPS = float(np.finfo(float).eps)
AGREEMENT, INCOMPATIBLE, UNDETERMINED = "agreement", "incompatible", "undetermined"

# The displacements of check_derivatives, in units of the scale: h and 2h; and, before an incompatibility is declared,
# a finer step h/_FINER and the coarser steps _COARSER.
_STEP = {1: 1e-3, 2: 1e-2}
_FINER = {1: 10.0, 2: 4.0}
_COARSER = {1: (1e-2, 1e-1), 2: (3e-2, 1e-1)}
_RESOLVED = {1: (1e-4, 1e-5), 2: (2.5e-3, 1e-3)}       # steps at which the function must vary less than at h
_FINEST = {1: (1e-4, 1e-5, 1e-6), 2: (1e-3, 1e-4, 1e-5, 1e-6)}     # steps that may reproduce the supplied derivative
_ULPS = {1: 4.0, 2: 8.0}


# ======================================================================================================================
# Comparison of supplied derivatives with differences of the function
# ======================================================================================================================
@dataclass(frozen=True, eq=False)
class DerivativeCheck:
    """The result of :func:`check_derivatives`.

    ``verdict`` is ``"agreement"``, ``"incompatible"`` or ``"undetermined"``; ``first_order`` (the gradient) and
    ``second_order`` (the Hessian, the second derivatives along the directions given, or the differences of the gradient;
    ``None`` with ``order=1``) are the verdicts by order, and ``verdict`` is the worst of them, an incompatibility before
    an undetermined order. ``gradient_gap`` and ``hessian_gap`` are the largest gaps between the supplied and the
    measured derivatives along the directions, over the outputs, relative to the size of the derivatives of the output.
    ``directions`` (k, n) are the random directions, or those of ``directions=``, in units of ``scale``; ``evaluations``
    counts the calls of ``func``; ``notes`` say why an order is undetermined.

    The result has no truth value: ``assert check_derivatives(...)`` would always pass. Read ``verdict``;
    to require an agreement, test ``result.verdict == "agreement"``. ``strict=True`` raises for ``"incompatible"`` only, never
    for ``"undetermined"``; it is refused without ``converged=True``.
    """

    verdict: str
    first_order: str
    second_order: str | None
    gradient_gap: float
    hessian_gap: float | None
    directions: np.ndarray = field(repr=False)
    evaluations: int
    notes: tuple = ()

    def __bool__(self) -> bool:
        raise TypeError("a DerivativeCheck has no truth value: read its verdict ('agreement', 'incompatible' or "
                        "'undetermined')")

    def __str__(self) -> str:
        text = {AGREEMENT: "agreement: no incompatibility seen at this point, along these directions",
                INCOMPATIBLE: "incompatible: the derivatives supplied are not those of the function as it is computed",
                UNDETERMINED: "undetermined: neither an agreement nor an incompatibility is established"}[self.verdict]
        lines = [text, f"  first order:  {self.first_order} (relative gap {self.gradient_gap:.2g})"]
        if self.second_order is not None:
            lines.append(f"  second order: {self.second_order} (relative gap {self.hessian_gap:.2g})")
        lines.append(f"  {len(self.directions)} directions, {self.evaluations} evaluations of the function")
        lines.extend(f"  note: {n}" for n in self.notes)
        return "\n".join(lines)


def _numbers(o, what: str) -> np.ndarray:
    """The point: numbers, or quantities, whose values are taken."""
    _unmasked(o)
    if isinstance(o, QuantityArray):
        o = o.values
    elif isinstance(o, (list, tuple)) or (isinstance(o, np.ndarray) and o.dtype == object and o.ndim == 1):
        o = [q.value if isinstance(q, Quantity) else q for q in o]
    if has_complex(o):
        raise InputError(f"{what} must be real (a complex number or a complex quantity was given)")
    try:
        x = np.array(o, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise InputError(f"{what} must be a sequence of numbers") from None
    if x.ndim != 1 or not x.size:
        raise InputError(f"{what} must be a point: a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(x)):
        raise InputError(f"{what} must be finite")
    return x


def _tolerance(v, what: str) -> float:
    r = _finite_real(v, what)
    if r <= 0:
        raise InputError(f"{what} must be positive")
    return r


def _directions(directions, n: int, seed) -> np.ndarray:
    """Unit rows (k, n): k random ones, or those given, normalised. In dimension 1, k lengths instead (the same
    direction three times would sample the noise of the function once)."""
    if isinstance(directions, (int, np.integer)) and not isinstance(directions, (bool, np.bool_)):
        k = int(directions)
        if k < 2:
            raise InputError("directions must be at least 2 (or give the directions, one by row)")
        if n == 1:
            return np.linspace(1.0, 0.5, k)[:, None]
        z = np.random.default_rng(seed).normal(size=(k, n))
    else:
        _no_complex(directions, "directions")
        try:
            z = np.array(directions, dtype=float)
        except (TypeError, ValueError, OverflowError):
            z = np.zeros(0)
        if z.ndim != 2 or z.shape[1] != n or not z.shape[0] or not np.all(np.isfinite(z)):
            raise InputError(f"directions must be an integer, or a finite array of shape (k, {n})")
    norms = np.linalg.norm(z, axis=1)
    if np.any(norms == 0):
        raise InputError("a direction must not be zero")
    return z / norms[:, None]


def _attempt(fn, array_input: bool, x: np.ndarray) -> tuple:
    """(True, ``fn`` at x); where an ArithmeticError, a ValueError or a RuntimeError says that ``fn`` is not defined,
    (False, ""), or (False, message) for an InputError. A function of the module: a pool of processes pickles it."""
    try:
        return True, (fn(np.array(x, dtype=float)) if array_input else fn(*[float(t) for t in x]))
    except (ArithmeticError, ValueError, RuntimeError) as error:
        return False, str(error) if isinstance(error, InputError) else ""


class _Sampler:
    """The function along the directions: displaced values, each evaluated once, those of a step together. ``run`` takes a
    list of points, and gives the outputs at each of them (None where the function is not defined). Outputs as arrays
    (outputs, parts), parts = 2 when the function or a derivative is complex."""

    def __init__(self, run, x, D, y0, parts):
        self.run, self.x, self.D, self.y0, self.parts = run, x, D, y0, parts
        self.count = 1
        self.memo: dict = {}
        self.met: set = set()                                # the points used since ``start``

    def sample(self, *steps) -> None:
        """Evaluates the function at x ± t·D[j], for every direction and every step t, where it is not yet known; nan
        where the function is not defined, or not finite, or where a real function becomes complex."""
        new = [k for k in ((j, e * t) for t in steps for j in range(len(self.D)) for e in (1, -1)) if k not in self.memo]
        self.count += len(new)
        for (j, t), c in zip(new, self.run([self.x + t * self.D[j] for j, t in new])):
            y = np.full(self.y0.shape, np.nan)
            if c is not None and c.shape == self.y0.shape[:1] and np.all(np.isfinite(c)) and (
                    self.parts == 2 or not np.any(c.imag)):
                y = _split(c, self.parts)
            self.memo[j, t] = y

    def __call__(self, j: int, t: float) -> np.ndarray:
        """The values at x + t·D[j], already sampled."""
        self.met.add((j, t))
        return self.memo[j, t]

    def start(self) -> None:
        """A new order: ``largest`` and ``resolution`` read its own points only (the values are kept)."""
        self.met = set()

    def differences(self, order: int, h: float) -> np.ndarray:
        """Centred differences (k, outputs, parts) of the first or second order, of step h along each direction."""
        self.sample(h)
        k = range(len(self.D))
        if order == 1:
            return np.array([(self(j, h) - self(j, -h)) / (2 * h) for j in k])
        return np.array([((self(j, h) - self.y0) + (self(j, -h) - self.y0)) / h ** 2 for j in k])

    def jump(self, order: int, h: float) -> np.ndarray:
        """The derivative on the right minus the one on the left, by one-sided differences of step h."""
        self.sample(*(h, 2 * h)[:order])
        k = range(len(self.D))
        if order == 1:
            return np.array([((self(j, h) - self.y0) + (self(j, -h) - self.y0)) / h for j in k])
        return np.array([((self(j, 2 * h) - 2 * self(j, h) + self.y0) - (self.y0 - 2 * self(j, -h) + self(j, -2 * h)))
                         / h ** 2 for j in k])

    def resolution(self) -> np.ndarray:
        """The smallest non-zero gap between the values met, by output (0 if they are all equal)."""
        return np.max(self.units(), axis=-1)

    def units(self) -> np.ndarray:
        """The same, by output and part."""
        v = np.sort(np.array([self.y0, *(self.memo[k] for k in sorted(self.met))]), axis=0)
        gaps = np.diff(v, axis=0)
        gaps = np.where(gaps > 0, gaps, np.inf).min(axis=0, initial=np.inf)            # a nan compares False
        return np.where(np.isfinite(gaps), gaps, 0.0)

    def variation(self, t: float) -> np.ndarray:
        """max |F(x ± t d) − F(x)|, by output."""
        self.sample(t)
        k = range(len(self.D))
        return _by_output(np.array([self(j, e * t) - self.y0 for j in k for e in (1, -1)]))

    def largest(self) -> np.ndarray:
        """The largest modulus met, by output (the points where the function is not defined are left out)."""
        return np.nanmax(np.abs(np.array([self.y0, *(self.memo[k] for k in sorted(self.met))])), axis=(0, 2))


def _outputs(r) -> np.ndarray:
    """The outputs of the function, complex, of shape (outputs,)."""
    c = _complex_values(r, "the function")
    if c.ndim > 1:
        raise InputError("the function must return a number or a one-dimensional sequence of numbers")
    return c.reshape(-1)


def _split(c: np.ndarray, parts: int) -> np.ndarray:
    return c.real[..., None] if parts == 1 else np.stack([c.real, c.imag], axis=-1)


def _by_output(a: np.ndarray) -> np.ndarray:
    """max |a| over the first axis and the parts: one number by output."""
    return np.max(np.abs(a), axis=(0, 2))


def _confirmed(F: _Sampler, S, order: int, rtol: float, size, U, largest, D1) -> tuple:
    """(outputs whose incompatibility is confirmed at other steps, outputs with a corner that may explain the gap).

    An exact derivative can lie far from D(h) when the function is not smooth at the scale of the step. An
    incompatibility is kept only if all of this holds:
    - the variations of the function decrease with the step (otherwise it varies on a scale smaller than the step);
    - no corner explains the gap (the one-sided derivatives differ by as much, whatever the step; for the second order,
      any jump of the first derivative at the point);
    - no finer step reproduces the supplied derivative, that is, brings the measured one, or that of one side of the
      point, much nearer to it along every direction (a table interpolated linearly has the slope and the zero curvature
      of its segment, seen only by steps that stay in the segment; a ripple finer than the step has its own slopes);
    - along some direction, the supplied derivative is outside the range of the derivatives measured at the steps h and
      coarser (a solver of loose tolerance can have, at small steps, stable derivatives that are not those of the exact
      solution, which a coarser step finds)."""
    h, fine = _STEP[order], _STEP[order] / _FINER[order]
    D3 = F.differences(order, fine)
    J3 = _by_output(F.jump(order, fine))
    rounding = _ULPS[order] * _EPS * largest / h ** order
    margin = np.maximum(U, 3 * _by_output(D3 - D1)) + rounding * _FINER[order] ** order + rtol * size
    before, reproduced = _by_output(S - D1), np.zeros(len(U), dtype=bool)
    for e in _FINEST[order]:
        decides = _ULPS[order] * _EPS * largest / e ** order < 0.3 * before
        gaps, half = np.abs(S - F.differences(order, e)), 0.5 * np.abs(F.jump(order, e))
        gaps = np.minimum(gaps, np.abs(gaps - half))         # or the derivative of one side: a node of a table, a spline
        reproduced |= decides & (_by_output(gaps) < 0.3 * before)
    gap = _by_output(S - D3)
    corner = J3 >= gap
    # a corner at the point or next to it, however small its jump (a node of a table): when e is divided by 10,
    # F(x + e d) + F(x − e d) − 2F(x) is divided by 100 for a smooth function, by 10 at a corner (by more when e comes
    # below its distance), and not at all for a noise
    b1, b2, b3 = (_by_output(F.differences(2, e)) * e ** 2 for e in (1e-6, 1e-5, 1e-4))
    corner |= (order == 2) & (b2 > 8 * _ULPS[2] * _EPS * largest) & (4 * b1 <= b2) & (b3 <= 40 * b2)
    floor = 8 * _EPS * largest
    resolved = np.all([F.variation(e) <= 0.35 * F.variation(h) + floor for e in _RESOLVED[order]], axis=0)
    coarser = (F.differences(order, c) for c in _COARSER[order])       # not defined there: nothing is learnt
    reach = np.array([D1, D3, *(np.where(np.isfinite(E), E, D1) for E in coarser)])
    # values that do not move at the finest step are rounded (a text file, single precision): the unit of their rounding
    # is an uncertainty of the differences
    # (each part of a complex output has its own; a part that never moves, and is not 0, may hide any rounding)
    still = np.all([F(j, e) == F.y0 for j in range(len(F.D)) for e in (1e-5, -1e-5)], axis=0)
    units, all_still = F.units(), np.all(still, axis=-1, keepdims=True)
    unit = np.where(all_still, np.max(units, axis=-1, keepdims=True), units)
    unit = np.where((units == 0) & (F.y0 != 0) | np.all(units == 0, axis=-1, keepdims=True), np.inf, unit)
    margin = margin[:, None] + np.where(still, order * 2 * unit / h ** order, 0.0)
    out = np.max(np.maximum(reach.min(axis=0) - S, S - reach.max(axis=0)), axis=0) > margin
    out = np.any(out, axis=-1)
    return np.isfinite(gap) & np.isfinite(J3) & ~corner & resolved & ~reproduced & out, corner


def _judge(F: _Sampler, S: np.ndarray, order: int, rtol: float, converged: bool, supplied="gradient") -> tuple:
    """(verdict, relative gap, notes) for the supplied derivatives S (k, outputs, parts) along the directions.

    With D(h) the centred difference, the uncertainty is U = 3 max|D(h) − D(2h)| + rounding, the largest over the
    directions: it covers the truncation error (a third of the gap between h and 2h) and a noise of the function, which
    the directions sample. The supplied derivatives are incompatible when a gap exceeds U + rtol·(largest derivative),
    and when :func:`_confirmed` keeps the accusation at other steps. Unless the function is declared ``converged``, a
    confirmed gap stays undetermined, whatever its size: the solution computed by an ODE solver at a relative tolerance
    of 1e-3 can have slopes that differ by more than 100 % from those of the exact solution, and nothing in its values
    tells it."""
    h = _STEP[order]
    F.start()
    F.sample(h, 2 * h)
    D1, D2 = F.differences(order, h), F.differences(order, 2 * h)
    if not (np.all(np.isfinite(D1)) and np.all(np.isfinite(D2))):
        return UNDETERMINED, math.nan, ("the function is not defined, or not finite, at a displaced point: give a "
                                        "smaller scale=",)
    largest = F.largest()
    rounding = _ULPS[order] * _EPS * largest / h ** order
    U = 3 * _by_output(D1 - D2) + rounding
    # a derivative that vanishes at the point (a minimum) is judged on the size of the other derivative over the scale
    other = _by_output(F.jump(1, h)) / h if order == 1 else _by_output(F.differences(1, h))
    size = np.max([_by_output(D1), _by_output(S), 1e-2 * other, 2 * rounding / rtol], axis=0)
    size = np.where(size > 0, size, 1.0)
    gap = _by_output(S - D1)
    relative = float(np.max(gap / size))
    accused = gap > U + rtol * size
    notes = []
    if np.any(accused):
        confirmed, corner = _confirmed(F, S, order, rtol, size, U, largest, D1)
        if converged and np.any(accused & confirmed):
            return INCOMPATIBLE, relative, ()
        if np.any(accused & confirmed):
            return UNDETERMINED, relative, (
                f"a gap of {relative:.2g}, larger than the uncertainty of the differences: an error in the "
                f"{supplied}, or a function computed with a loose tolerance; "
                "if the function is a formula or a solver of tight tolerance, give converged=True to decide",)
        parts = np.max(np.abs(S - D1), axis=0)               # the part of a complex output that has the gap
        fixed = np.any((F.units() == 0) & (F.y0 != 0) & (parts > U[:, None] + rtol * size[:, None]), axis=-1)
        if np.any(accused & ((F.resolution() == 0) | fixed)):
            notes.append("the values of the function, or one part of a complex value, do not move, up to displacements of "
                         "a tenth of the scale: a function that does not depend on these arguments, or whose values are "
                         "rounded")
        elif np.any(accused & corner):
            notes.append("the derivatives on the two sides of the point differ (a corner of the function, or a bend "
                         "sharper than the step)")
        else:
            notes.append("the differences depend on the step: the function varies on a scale smaller than the step, is "
                         "defined by pieces (an interpolated table), has rounded values, is noisy, or is computed with "
                         "a loose tolerance; give scale=, the size of a displacement over which it varies, or tighten "
                         "the tolerance")
        return UNDETERMINED, relative, tuple(notes)
    if np.any(U > rtol * size):
        return UNDETERMINED, relative, ("the differences are too uncertain (a noise of the function, or a scale= that "
                                        "is not that of its variations)",)
    return AGREEMENT, relative, _small(size, D1, S, order, U)


def _small(size, D1, S, order: int, U=np.inf) -> tuple:
    """The note of an agreement on derivatives that are far below the size on which they are judged. When they are all given
    as 0, it needs differences beyond their uncertainty U."""
    if not (np.any(size > 10 * np.maximum(_by_output(D1), _by_output(S))) and (np.any(S) or np.any(_by_output(D1) > U))):
        return ()
    return (f"the {'gradient' if order == 1 else 'second derivative'} is small against "
            f"{'the curvature' if order == 1 else 'the gradient'} over the scale, or against the rounding of the "
            "values: it is judged on that size, and an error of a factor or of a sign in it is not seen",)


def _judge_along(run, x, D, S, columns, scale, y0, parts: int, rtol: float, converged: bool) -> tuple:
    """(verdict, relative gap, notes, evaluations) for the second derivatives S (r, outputs, parts) along the columns of
    D (n, r), of numbers ``columns`` for the caller.

    The displacements have the length of the step in units of ``scale``, whatever the length of the column. The second
    derivatives are those of D, though, so that a gap is relative to the largest of an output: ½ Σ_k S_k is its bias.
    One difference by column is enough when they all agree. If not, the worst column is judged by :func:`_judge`, as a
    function of one variable; then, with ``converged`` (nothing is incompatible without it), the next two, up to an
    incompatibility."""
    h, length = _STEP[2], np.linalg.norm(D / scale[:, None], axis=0)
    w = (length ** 2)[:, None, None]
    F = _Sampler(run, x, (D / length).T, y0, parts)
    D1, slope = w * F.differences(2, h), w * F.differences(1, h)
    if not np.all(np.isfinite(D1)):
        return UNDETERMINED, math.nan, ("the function is not defined, or not finite, at a displaced point: give a "
                                        "smaller scale=",), F.count - 1
    rounding = _ULPS[2] * _EPS * F.largest() / h ** 2 * np.max(w)
    size = np.max([_by_output(D1), _by_output(S), 1e-2 * _by_output(slope), 2 * rounding / rtol], axis=0)
    gaps = np.max(np.abs(S - D1), axis=2) / np.where(size > 0, size, 1.0)
    count, seen = F.count - 1, [(AGREEMENT, _small(size, D1, S, 2))]
    for k in np.argsort(-gaps.max(axis=1), kind="stable")[:3 if converged else 1]:
        wrong = gaps[k] > rtol                                   # the outputs to judge
        if not np.any(wrong) or seen[-1][0] == INCOMPATIBLE:
            break
        lengths = _directions(3, 1, 0)
        one = _Sampler(lambda points: (c if c is None or c.shape != wrong.shape else c[wrong] for c in run(points)), x,
                       lengths * F.D[k], y0[wrong], parts)
        verdict, gap, notes = _judge(one, lengths[..., None] ** 2 * (S[k] / w[k])[wrong], 2, rtol, converged,
                                     "second derivatives")
        count += one.count - 1
        if verdict == INCOMPATIBLE:
            notes = (f"the second derivative given differs from the differences by {gap:.2g} of the larger of the two",)
        seen.append((verdict, tuple(f"column {columns[k]} of D: {t}" for t in notes)))
    verdict, notes = next(s for v in (INCOMPATIBLE, UNDETERMINED, AGREEMENT) for s in seen if s[0] == v)
    return verdict, float(np.max(gaps)), notes, count


def _derivative(r, what: str, m: int, shape: tuple) -> np.ndarray:
    """A supplied derivative as a complex array (outputs, *shape), finite."""
    c = _complex_values(r, what)
    if m == 1 and (c.shape == shape or c.shape == () and r is not None and math.prod(shape) == 1):       # a number, for one argument
        c = c.reshape(1, *shape)
    if c.shape != (m, *shape):
        raise InputError(f"{what} must return an array of shape {shape} or {(m, *shape)}, got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise NonFiniteError(f"{what} is not finite")
    return c


def _symmetric(H: np.ndarray) -> None:
    """Refuses matrices (k, n, n), real or complex, that are not symmetric, on one scale (as ``wrap`` does)."""
    if _relative_gap(H, np.swapaxes(H, 1, 2)) > 1e-3:
        raise InputError("the Hessian given is not symmetric")


def check_derivatives(func, gradient, hessian=None, *, at, directional=None, order=2, array_input=False, directions=3,
                      scale=None, converged=False, gradient_rtol=1e-2, hessian_rtol=5e-2, strict=False, seed=0,
                      map=map) -> DerivativeCheck:
    """Compare the derivatives supplied for ``func`` with differences of ``func`` at the point ``at``.

    :func:`wrap` and :func:`from_derivatives` trust the derivatives they are given: a wrong adjoint gradient gives a
    wrong Γ without a message. This function compares them, once, with the function along a few directions, and gives
    a :class:`DerivativeCheck` with one of three verdicts:

    - ``"agreement"``: no incompatibility seen at this point, along these directions; this is not a proof;
    - ``"incompatible"``, only with ``converged=True``: the gap exceeds what the differences leave uncertain, and other
      steps confirm it. A :class:`SuppliedDerivativeWarning` is issued, or a :class:`SuppliedDerivativeError` raised
      (``strict=True``);
    - ``"undetermined"``: a gap, whatever its size, without ``converged=True``, or differences that do not
      decide (noise, a scale that is not that of the function, a corner, a displaced point outside the domain);
      ``notes`` say why, and no warning is issued.

    Give ``converged=True`` whenever ``func`` is a formula, a direct linear solver, or a solver of tight tolerance:
    without it, no error is declared, even that of a sign; a note gives the gap.

    ``func``, ``gradient`` and ``hessian`` are those given to :func:`wrap`: called with n floats, or with one array of
    n floats (``array_input=True``); one or several outputs, real or complex. ``at`` holds n numbers, or quantities,
    whose values are taken. Without ``hessian``, the second order is checked on the differences of the gradient, from
    which :func:`wrap` takes the bias; ``order=1`` checks the gradient only (``hessian`` is then not called).

    ``directional=(D, c)``, in place of ``hessian``, checks the second derivatives given to :func:`from_derivatives`: c
    (r,), or (m, r) for m outputs, along the columns of D (n, r). Every column given is checked, by two evaluations; give
    some of them only, ``(D[:, :5], c[:5])``, to check fewer. A gap is relative to the largest c of the output, so that
    an error in a column that counts little in the bias ½ Σ c is not seen; ``notes`` give the column at fault.

    ``directions`` is the number of random directions (at least 2, drawn from ``seed``; with one variable, as many
    lengths from 1 to 0.5), or an array (k, n): an error in one component among many is seen by a random direction only
    in proportion to its size, and ``np.eye(n)`` checks every component of the gradient, against the largest (but only
    the diagonal of the Hessian). ``scale`` (a number or n numbers) is the size of the displacements over which the
    function varies: the steps are 1e-3 and 2e-3 of it for the gradient, 1e-2 and 2e-2 for the Hessian and, before an
    incompatibility is declared, from 1e-6 to 0.1 of it. By default, it is ``abs(x_i)``; 10 standard deviations where
    ``at`` holds a quantity that is 0 against its error (``abs(x_i)`` below a tenth of the standard deviation); 1 for
    another x_i = 0. Give it for a value that is small by accident: moved by a fraction of itself, it would hardly be
    checked. A displaced point where the function raises an ArithmeticError, a ValueError or a RuntimeError, or is not
    finite, decides nothing; another exception is raised as it is.

    ``gradient_rtol`` and ``hessian_rtol`` are the gaps accepted, for each output, relative to the largest derivative along
    the directions or, where it is larger (near a minimum, or a linear function), to one hundredth of the derivative of the
    other order over the scale, or to the rounding of the values. A gap is accused beyond this limit plus the uncertainty
    of the differences, itself below the limit in an agreement: an agreement therefore means 1 % to 2 % for the gradient,
    5 % to 10 % for the second derivatives, of that size. Read ``gradient_gap`` and ``hessian_gap``: for derivatives that
    are right and a function computed accurately, they are far smaller. Second derivatives that are small against the slope
    over the scale, as over 10 small standard deviations around 0, are hardly checked: a wrong sign or a forgotten term can
    agree there, usually with a note. With ``hessian``, a larger ``scale`` checks them.

    Cost: 1 + 8k evaluations of ``func`` (1 + 4k with ``order=1``), one of each derivative given, 2k more of the
    gradient without ``hessian``; before an incompatibility is declared, up to 20k more evaluations of ``func``, and 2k
    of the gradient without ``hessian``. With r directions in ``directional``: 1 + 4k + 2r evaluations and one gradient;
    up to 84 more for a column that disagrees (three columns at most).

    ``map`` is a function like the ``map`` of Python (the default), such as the method ``map`` of an executor of
    ``concurrent.futures``: the evaluations of one step are given to it together, and it must return their results in
    order. A pool of processes needs functions defined at the level of a module.

    The function compared is the one that ``func`` computes: check first that a solver has converged. The derivatives of
    a solution computed with a loose tolerance (a relative tolerance of 1e-3, the default of ``solve_ivp`` in SciPy) can
    differ by more than 100 % from those of the exact solution. By default, a gap is therefore ``"undetermined"``, with a
    note that gives it, and ``strict=True`` is refused.
    ``converged=True`` declares that ``func`` is a formula or a solver of tight tolerance: as an order of magnitude, that
    its values are accurate to 1e-6 of its variation over ``scale`` for the gradient, 1e-8 for the Hessian. A gap beyond
    ``gradient_rtol`` or ``hessian_rtol`` by more than the uncertainty of the differences is then an incompatibility, if the
    other steps confirm it, and otherwise ``"undetermined"``. A structure of the function on a scale of about 1e-4 of
    ``scale`` and below, too small to be seen in its values, is not seen, and exact derivatives can then be declared
    incompatible. A table interpolated linearly is not the curve tabulated: do not declare it converged when the
    derivatives are those of the curve.
    """
    for fn, what in ((func, "func"), (gradient, "gradient"), (hessian, "hessian")):
        if not callable(fn) and not (fn is None and what == "hessian"):
            raise InputError(f"{what} must be a callable")
    if isinstance(order, bool) or order not in (1, 2):
        raise InputError("order must be 1 or 2")
    if not callable(map):
        raise InputError("map must be a function like map, for instance the method map of an executor")
    if hessian is not None and directional is not None:
        raise InputError("give either hessian or directional=, not both")
    for flag, what in ((converged, "converged"), (strict, "strict"), (array_input, "array_input")):
        if not isinstance(flag, (bool, np.bool_)):
            raise InputError(f"{what} must be True or False")
    if strict and not converged:
        raise InputError("strict=True raises an error for an incompatibility, which is declared only with converged=True: add "
                         "converged=True if func is a formula or a solver of tight tolerance; otherwise, leave strict out and "
                         "test result.verdict == \"agreement\"")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise InputError("seed must be a non-negative integer")
    grtol, hrtol = _tolerance(gradient_rtol, "gradient_rtol"), _tolerance(hessian_rtol, "hessian_rtol")
    x = _numbers(at, "at")
    n = len(x)
    if scale is None:
        std = np.array([q.std if isinstance(q, Quantity) else 0.0 for q in at])
        s = np.where(np.abs(x) < std / 10, 10 * std, np.where(x == 0, 1.0, np.abs(x)))
    else:
        s = _numbers([scale] if _is_number(scale) else scale, "scale")
        if s.shape not in ((1,), (n,)) or np.any(s <= 0):
            raise InputError(f"scale must be a positive number, or {n} positive numbers")
        s = np.broadcast_to(s, (n,))
    unit = _directions(directions, n, seed)
    D = unit * s

    def call(fn, p):
        return fn(np.array(p, dtype=float)) if array_input else fn(*[float(t) for t in p])

    def each(fn, points):
        """The results of :func:`_attempt` at the points, by ``map``."""
        count = 0
        for count, r in enumerate(map(partial(_attempt, fn, array_input), points), 1):
            yield r
        if count != len(points):
            raise InputError("map must return one result for each point, in order")

    def slopes(h):
        """The second derivatives along the directions, by differences of the gradient; None where it is not defined."""
        g = []
        for done, r in each(gradient, [x + e * h * d for e in (1, -1) for d in D]):
            if not done and r:
                raise InputError(r)
            try:
                g.append(_derivative(r, "gradient", m, (n,)) if done else None)
            except NonFiniteError:
                done = False
            if not done:
                return None
        return np.array([(p - q) @ d / (2 * h) for p, q, d in zip(g, g[len(D):], D)])

    def run(points):
        """The outputs of the function at the points, complex; None where it is not defined."""
        for done, r in each(func, points):
            yield _outputs(r) if done else None

    y0 = _outputs(call(func, x))
    if not np.all(np.isfinite(y0)):
        raise NonFiniteError("the function is not finite at the point")
    m = len(y0)
    if not m:
        raise InputError("the function must return at least one number")
    G = _derivative(call(gradient, x), "gradient", m, (n,))
    first = np.einsum("oi,ji->jo", G, D)
    second = None
    if directional is not None:
        E, c = _pair(directional)
        E, c = _direction_matrix(E, n), _complex_values(c, _ALONG)
        re, im = _finite_parts(c, _ALONG, E.shape[1:] if m == 1 and c.ndim == 1 else (m, E.shape[1]), True)
        along = (re + 1j * im).reshape(m, -1).T                  # (r, outputs)
        columns = np.flatnonzero(_no_error_along(E, along.T))
        if not len(columns):
            raise InputError("directional must hold at least one direction that is not zero")
        E, along = E[:, columns], along[columns]
    if order == 2 and directional is not None:
        second = along
    elif order == 2 and hessian is not None:
        H = _derivative(call(hessian, x), "hessian", m, (n, n))
        _symmetric(H)
        second = np.einsum("ji,oil,jl->jo", D, H, D)
    elif order == 2:
        second = slopes(_STEP[2])
    parts = 2 if any(np.any(a.imag) for a in (y0, first) + (() if second is None else (second,))) else 1
    F = _Sampler(run, x, D, _split(y0, parts), parts)
    evaluations = 0
    v1, gap1, notes = _judge(F, _split(first, parts), 1, grtol, converged)
    notes = tuple(f"first order: {t}" for t in notes)
    v2 = gap2 = None
    if order == 2 and second is None:
        v2, gap2, notes = UNDETERMINED, math.nan, (*notes, "second order: the gradient is not defined, or not finite, at a "
                                                           "displaced point: give a smaller scale=")
    elif order == 2 and directional is not None:
        v2, gap2, more, evaluations = _judge_along(run, x, E, _split(second, parts), columns, s, F.y0, parts, hrtol,
                                                   converged)
        notes += tuple(f"second order: {t}" for t in more)
    elif order == 2:
        what = "gradient (its differences give the second derivatives)" if hessian is None else "second derivatives"
        v2, gap2, more = _judge(F, _split(second, parts), 2, hrtol, converged, what)
        if v2 == INCOMPATIBLE and hessian is None:           # a corner between the two points where the gradient is read?
            again = slopes(_STEP[2] / 10)
            if again is None or _judge(F, _split(again, parts), 2, hrtol, converged)[0] != INCOMPATIBLE:
                v2, more = UNDETERMINED, ("the differences of the gradient depend on their step (a corner of the "
                                          "function near the point, or a noise of the gradient)",)
        notes += tuple(f"second order: {t}" for t in more)
    if order == 2 and directional is None and n > 1 and np.max(np.count_nonzero(unit, axis=1)) == 1:
        notes += ("directions along the axes read the diagonal of the Hessian only: its other entries are not checked",)
    verdicts = [v for v in (v1, v2) if v is not None]
    verdict = next(v for v in (INCOMPATIBLE, UNDETERMINED, AGREEMENT) if v in verdicts)
    unit.setflags(write=False)
    result = DerivativeCheck(verdict, v1, v2, gap1, gap2, unit, F.count + evaluations, notes)
    if verdict == INCOMPATIBLE:
        if strict:
            raise SuppliedDerivativeError(str(result))
        _scope.warn(str(result), SuppliedDerivativeWarning)
    return result


# ======================================================================================================================
# A quantity from its derivatives
# ======================================================================================================================
def _inputs(inputs) -> tuple:
    """(model, elements): quantities of one model, and numbers."""
    if isinstance(inputs, QuantityArray):
        if inputs.ndim != 1:
            raise InputError("inputs must be a one-dimensional array of quantities (use ravel())")
        xs = inputs.tolist()
    elif isinstance(inputs, (list, tuple)) or (isinstance(inputs, np.ndarray) and inputs.ndim == 1):
        xs = list(inputs)
    else:
        raise InputError("inputs must be a sequence of quantities")
    model = None
    for q in xs:
        if _is_complex_quantity(q):
            raise UnsupportedOperationError("the inputs must be real quantities (pass .real and .imag)")
        if isinstance(q, Quantity):
            if model is None:
                model = q._m
            elif q._m is not model:
                raise ModelMismatchError("these quantities belong to two different models")
        elif not _is_number(q):
            raise InputError("inputs must be a sequence of quantities (or numbers)")
        else:
            _finite_real(q, "an input")
    if model is None:
        raise InputError("inputs must hold at least one quantity")
    return model, xs


def _sharps(xs) -> list:
    return [q._s if isinstance(q, Quantity) else {} for q in xs]


def error_directions(inputs) -> np.ndarray:
    """The directions of the errors of the inputs: a matrix D (n × r), one column by error source, with D Dᵀ the
    covariance matrix of the inputs (row i is the sharp of input i).

    The curvature term of a bias is ½ Σ_ij H_ij Γ[x_i, x_j] = ½ Σ_k d_kᵀ H d_k, d_k the columns of D: r second
    derivatives along these directions, d²/dt² F(x + t d_k) at t = 0, replace the n(n + 1)/2 entries of the Hessian;
    see :func:`from_derivatives`. For independent inputs, d_k is σ_k times the k-th basis vector.
    """
    _, xs = _inputs(inputs)
    return _sharp_matrix(_sharps(xs))


def _finite_parts(o, what: str, shape: tuple | None, complex_output: bool) -> tuple:
    """The real and imaginary parts of a supplied array of numbers (the second is None without complex_output).
    ``shape`` None: a number, or a sequence of numbers."""
    if not complex_output:
        _no_complex(o, what, advice="Give complex_output=True for a complex quantity.")
    c = _complex_values(o, what)
    if shape is None and (c.ndim > 1 or not c.size):
        raise InputError(f"{what} must be a number, or a one-dimensional sequence of numbers (several outputs)")
    if shape is not None and c.shape != shape:
        raise InputError(f"{what} must have shape {shape}, got {c.shape}")
    if not np.all(np.isfinite(c)):
        raise NonFiniteError(f"{what} is not finite")
    return c.real, (c.imag if complex_output else None)


def from_derivatives(inputs, value, gradient, *, hessian=None, directional=None, complex_output=False):
    """The quantity F(x_1, …, x_n) from its value and its derivatives at the values of the inputs, already computed.

    ``inputs`` are n quantities of one model (inputs or not, correlated or not; a number is a constant), ``gradient``
    the n derivatives ∂_i F. A second-order model also needs the second derivatives, in one of two forms:

    - ``hessian``: the matrix (n, n);
    - ``directional=(D, c)``: directions D (n × r) with D Dᵀ the covariance matrix of the inputs, as
      :func:`error_directions` gives them, and the r second derivatives c_k = d_kᵀ H d_k along its columns. The bias is
      Σ_i ∂_i F A[x_i] + ½ Σ_k c_k. D is compared with the covariance of the inputs, and refused if it does not rebuild
      it: the diagonal of the Hessian alone is not enough for correlated inputs, and needs the variances for
      independent ones. A model with ``bias_breakdown=True`` takes the columns of :func:`error_directions` only.

    For m outputs of the same computation (a spectrum, the values at several points), ``value`` is a sequence of m
    numbers, ``gradient`` an array (m, n), ``hessian`` (m, n, n) or c (m, r), and the result a :class:`QuantityArray` of
    m elements, computed at once.

    At order 1, second derivatives are not used (their form is checked). With ``complex_output=True``, the value and
    the derivatives with respect to the real inputs may be complex, and the result is a :class:`ComplexQuantity`
    (a :class:`ComplexQuantityArray` for several outputs).
    The derivatives are trusted: see :func:`check_derivatives`. Not available in a certified model.
    """
    m, xs = _inputs(inputs)
    n = len(xs)
    if m._cert:
        raise UncertifiedError("certified mode: a quantity built from its derivatives is not certified; use wrap with "
                               "its derivatives")
    if hessian is not None and directional is not None:
        raise InputError("give either hessian= or directional=, not both")
    if m._order == 2 and hessian is None and directional is None:
        raise InputError("a second-order model needs the second derivatives: give hessian=, or directional=(D, c) with "
                         "the directions of error_directions")
    f = _finite_parts(value, "value", None, complex_output)
    out = f[0].shape                                             # (), or (outputs,)
    g = _finite_parts(gradient, "gradient", (*out, n), complex_output)
    H = c = (None, None)
    if hessian is not None:
        H = _finite_parts(hessian, "hessian", (*out, n, n), complex_output)
        for o in np.ndindex(out):
            _symmetric(np.array([P[o] for P in H if P is not None]))
        H = tuple(None if P is None else 0.5 * (P + np.swapaxes(P, -1, -2)) for P in H)
    if directional is not None:
        c = _directional(m, xs, *_pair(directional), out, complex_output)
    outs = []
    for part in range(2 if complex_output else 1):
        if out:
            outs.append(_outputs_rule(m, xs, f[part], g[part], H[part], c[part]))
            continue
        v, gp = float(f[part]), g[part]
        if m._order == 2 and directional is not None:
            outs.append(_with_curvature(m, _rule_n(m, xs, v, gp, np.zeros((n, n))), xs, c[part]))
        else:
            outs.append(_rule_n(m, xs, v, gp, H[part]))
    if not complex_output:
        return outs[0]
    from ._complex import complex_quantity

    return complex_quantity(*outs)


_ALONG = "the second derivatives along the directions"


def _pair(directional) -> tuple:
    if not isinstance(directional, (tuple, list)) or len(directional) != 2:
        raise InputError("directional must be a pair (D, c): the directions and the second derivatives along them")
    return tuple(directional)


def _direction_matrix(D, n: int) -> np.ndarray:
    _no_complex(D, "the directions")
    try:
        D = np.array(D, dtype=float)
    except (TypeError, ValueError, OverflowError):
        D = np.zeros(0)
    if D.ndim != 2 or D.shape[0] != n or not np.all(np.isfinite(D)):
        raise InputError(f"the directions must be a finite matrix with {n} rows, one column by direction")
    return D


def _no_error_along(D, c) -> np.ndarray:
    """The columns of D that are not zero; refuses a second derivative c (..., r) that is not 0 along another."""
    moved = np.any(D, axis=0)
    if np.any(c[..., ~moved]):
        raise InputError("a second derivative along a zero direction must be 0: the second derivatives are d·H·d for the "
                         "columns d of D, not the entries of the Hessian")
    return moved


def _directional(m, xs, D, c, out: tuple, complex_output: bool) -> tuple:
    """The second derivatives along the columns of D, after the comparison of D Dᵀ with the covariance."""
    D = _direction_matrix(D, len(xs))
    parts = _finite_parts(c, _ALONG, (*out, D.shape[1]), complex_output)
    if m._pair is not None:
        raise UnsupportedOperationError("second derivatives along the directions of the errors give the bias only: "
                                        "sensitivities and the method taylor2 need hessian=")
    C = covariance_matrix(xs)
    sd = np.sqrt(np.diag(C))
    if np.any(np.abs(D @ D.T - C) > 1e-9 * np.outer(sd, sd)):
        raise InputError("the directions D do not rebuild the covariance matrix of the inputs (D Dᵀ differs from it): "
                         "take D = error_directions(inputs), and the second derivatives along its columns; the "
                         "diagonal of the Hessian is not enough")
    for p in parts:
        if p is not None:
            _no_error_along(D, p)
    if m._bb and not np.array_equal(D, _sharp_matrix(_sharps(xs))):
        raise UnsupportedOperationError("a model with bias_breakdown=True needs the directions of error_directions, "
                                        "one by error source, in its order")
    return parts


def _with_curvature(m, q, xs, c) -> Quantity:
    """q (built with a zero Hessian) with the curvature terms ½ c_k added to its bias."""
    half = [0.5 * float(v) for v in c]
    terms = [float(b) for b in [q._a, *half]]
    kappa = q._kappa
    if m._bb:
        kappa = dict(kappa)
        for k, v in zip(sorted(set().union(*_sharps(xs), _EMPTY)), half):
            if v:
                kappa[k] = kappa.get(k, 0.0) + v
    return _new(m, q._v, q._s, math.fsum(terms), q._z, q._beta, kappa, d=q._d)


def _outputs_rule(m, xs, v, G, H, c) -> QuantityArray:
    """Several outputs at once: the rule of ``_rule_n`` with a gradient (outputs, n) and, at order 2, a Hessian (outputs,
    n, n) or the second derivatives c (outputs, r) along the directions of the errors."""
    x = array(xs)
    S, A, B, K = (None if P is None else G @ P for P in (x._S, x._A, x._B, x._K))
    if m._order == 2 and c is not None:
        A = A + 0.5 * c.sum(axis=1)
        if m._bb:
            K[:, np.searchsorted(x._sup, sorted(set().union(*_sharps(xs))))] += 0.5 * c
    elif m._order == 2:
        A = A + 0.5 * np.einsum("oij,ij->o", H, x._S @ _partner(m, x._S, x._sup).T)
        if m._bb:
            K = K + 0.5 * np.einsum("ik,oik->ok", x._S, H @ x._S)
    return QuantityArray._make(m, v, S, x._sup, A, np.broadcast_to(x._Z.any(axis=0), (len(v), len(x._zg))), x._zg, B, x._bg,
                               K, D=_dep_mask(x).any())
