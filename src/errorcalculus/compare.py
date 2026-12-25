"""The other cells of Bouleau's table: one model, several calculi.

:func:`compare_methods` evaluates the same function of the same inputs by several methods and reports their error
variances and biases side by side:

* ``"calculus"``: the error calculus of the model (Γ, and A at order 2), one pass;
* ``"gauss"``: the first-order calculus (Γ only), on a clone of the inputs in a first-order model;
* ``"sensitivity"``: the gradient (Bouleau's "deterministic infinitesimal" case);
* ``"sigma_points"``: 2k + 1 deterministic evaluations at finite scale s (error O(s));
* ``"monte_carlo"``: sampling at finite scale s (each input with its declared distribution, normal by default; antithetic
  pairs for the distributions of the library, independent draws for a user function), centred variance (JCGM 101, 7.6),
  standard errors by batches, coverage interval on request (:meth:`MethodResult.interval`);
* ``"taylor2"``: mean and variance of the quadratic Taylor polynomial under normal inputs (the "second-order
  variance" of soerp and R propagate).

The finite-scale methods perturb the inputs as x̃ = x + s·b + √s·L z, where x are the nominal values, b the input
biases (0 at order 1), L the sharps of the inputs (n × k, on the k sources they carry), s = ε² the scale (Bouleau's
gauge, see :meth:`Quantity.summary`) and z has independent, centred, reduced components. Their variances and biases
are at scale s; ``gamma_estimate`` and ``bias_estimate`` divide them by s, for comparison with Γ and A.

With ``complex_output=True``, func may return a complex scalar F = U + iV (its inputs stay real): each method then
gives a :class:`ComplexMethodResult`, the 2 × 2 covariance C of (U, V), the hermitian variance G = C₁₁ + C₂₂, the
pseudo-variance P = C₁₁ − C₂₂ + 2iC₁₂ and the complex bias, at scale s and divided by s.
"""

from __future__ import annotations

import math
import numbers
import warnings
from dataclasses import dataclass
from statistics import NormalDist
from types import MappingProxyType
from typing import Mapping

import numpy as np

from . import _scope
from ._array import QuantityArray
from ._core import Model, Quantity, _is_number
from ._distributions import first_three
from ._format import format_quantity
from ._functions import _paired_form
from ._intervals import NEGLIGIBLE, refused, widening
from ._real import refuse_complex as _no_complex, unmasked as _unmasked
from .errors import (
    ComparisonError,
    ErrorCalculusError,
    InputError,
    IntervalWarning,
    ModelMismatchError,
    NonFiniteError,
    NotAnInputError,
    UnsupportedDistributionError,
)

__all__ = ["compare_methods", "Comparison", "MethodResult", "ComplexMethodResult", "SimulatedInterval", "sigma_points",
           "monte_carlo", "taylor2_variance"]

METHODS = ("calculus", "gauss", "sensitivity", "sigma_points", "monte_carlo", "taylor2")
_BATCHES = 20
_MIN_PAIRS = 10  # pairs per batch, at least (Monte Carlo standard errors)
_TAYLOR2_WARN = 200  # directions beyond which taylor2 warns of its cost (as sensitivities beyond n = 200)
_CHUNK = 1 << 18  # samples per vectorised call of func (bounds the memory of the Monte Carlo method)


# ======================================================================================================================
# Results
# ======================================================================================================================
@dataclass(frozen=True)
class SimulatedInterval:
    """An interval that holds a given part of the simulated values: ``low, high = interval``. ``low_stderr`` and ``high_stderr`` are
    the standard errors of its ends, the scatter that another seed would show; ``None`` for the shortest interval.

    It prints as ``[2498.37, 2500.40] (95 %)``, with two digits of half its length; the codes of a quantity apply, as ``f"{i:.3f}"`` or
    ``f"{i:.2uL}"`` for LaTeX, except the short form ``S``. Both ends have the same number of decimals, and the same power of ten if there
    is one, written after them: ``[-0.2, 2.5]e+04 (95 %)``. An end written ``0.00`` may be a small number, which ``low`` or ``high`` gives."""

    low: float
    high: float
    low_stderr: float | None
    high_stderr: float | None
    level: float

    def __iter__(self):
        return iter((self.low, self.high))

    def __str__(self) -> str:
        return format(self, ".2u")

    def __format__(self, spec: str) -> str:
        return format_quantity(self, spec, [self.low, self.high], f" ({100 * self.level:g} %)")


@dataclass(frozen=True)
class MethodResult:
    """The result of one method. Variances and biases are at scale s; the estimates divide them by s."""

    method: str
    scale: float
    value: float                        # F(x), at the nominal values
    variance: float | None              # at scale s
    bias: float | None                  # at scale s; None if the method does not give it
    gamma_estimate: float | None        # variance / s
    bias_estimate: float | None         # bias / s
    variance_stderr: float | None       # Monte Carlo only (at scale s)
    bias_stderr: float | None
    gradient: np.ndarray | None         # "sensitivity" only: ∂F/∂x_i, in the order of the flattened inputs
    n_evaluations: int
    notes: tuple = ()
    # No annotation: these two are not fields, so that asdict, fields and replace see the numbers above only.
    # Monte Carlo only: the values of F, in two halves (the members of the antithetic pairs), for interval
    _values = None
    # for each estimate of a standard deviation (df=), which the simulation takes as known: (ν, the names of its inputs, their draws z)
    _estimated = ()
    _shaped = frozenset()

    def interval(self, level: float = 0.95, *, shortest: bool = False) -> SimulatedInterval:
        """The coverage interval of the simulated values F(x̃) (``"monte_carlo"`` only), at the scale of the result: the
        proportion ``level`` of them lies in it (JCGM 101, 7.7).

        By default the interval is probabilistically symmetric: as many values below it as above it. ``shortest=True`` gives the
        shortest one, which differs for a skewed distribution, and is the one to take when the values have a limit where they
        accumulate (a sum of squares near 0). An input bias shifts the interval, as it shifts the mean.

        The ends of the symmetric interval come with their standard errors. If the output takes separate values, as a rounded reading
        does, an end is one of them, and its standard error counts the chance that another seed gives the next one. The ends of the
        shortest interval have none: where the density is flat they are badly determined, and for a rectangular output every
        interval of the level has the same length. Try other seeds to see them move, or take the symmetric interval. At
        least 200 values must lie outside the interval, 100 on each side of the symmetric one: 4000 samples at 95 %, 20 000 at 99 %.
        The result keeps the simulated values for it: 8 MB for a million samples, also in a pickle, and 2 MB for each input declared with
        ``df=`` (4 MB if ``distribution`` is a function). In a loop, keep the numbers, not the results.

        A standard deviation declared with ``df=`` (or by ``readings``) is simulated as if it were known. The interval is then too
        narrow, 88 % instead of 95 % for the mean of 5 readings, and an :class:`~errorcalculus.IntervalWarning` says so, unless
        the input has little effect or ``df`` is large: a factor k of Student larger by less than 1 %, that is less than 0.3 point of coverage
        at 95 % for a nearly linear function, or by less than the simulation can tell. Read
        :meth:`Quantity.interval`, which is at scale 1, or, for the mean of normal readings, declare ``std=student(s, df)`` and simulate
        again, without ``distribution=``."""
        if self._values is None and self.method == "monte_carlo" and self.variance:
            raise ComparisonError("this result does not hold its simulated values: it was made by dataclasses.replace, or by a version "
                                  "before 0.8. Run the simulation again")
        if self._values is None:
            raise ComparisonError(f"no interval in this result ({self.method}): only 'monte_carlo' simulates the values, and only "
                                  "when an input has an error")
        found = _interval(*self._values, level, shortest)
        if not self._estimated:
            return found
        # 1/ν at each end, less the noise of the simulation, which so seldom gives a warning. With 4000 samples, the warning can then be
        # missed where Student's factor is larger by 1 to 5 %, seldom beyond
        squares, noise = self._shares(found.level)
        nu = np.array([e[0] for e in self._estimated])[:, None]
        parts = squares / nu
        ends = parts.sum(axis=0) - np.sqrt((noise / nu ** 2).sum(axis=0))
        if widening(min(found.level, 0.999999), float(ends.max())) > NEGLIGIBLE:
            names = [n for (_, ns, _), part in zip(self._estimated, parts) if part.max() >= 0.1 * parts.max() for n in ns]
            at = "" if self.scale == 1 else f" (at scale 1: multiply its half-width by √scale = {math.sqrt(self.scale):.4g})"
            advice = ("to simulate the mean of normal readings, declare it as one input, with std=student(s, df) in the place of std=s, df=df, "
                      "and no distribution= in the call (four readings at least); any other input keeps its distribution, and the simulation "
                      "does not count its df")
            if self._shaped.issuperset(names):
                advice = ("a simulation draws such an input from the distribution declared with it, unless distribution= is given in the call, and "
                          "does not count its df")
            _scope.warn(f"the standard deviation of {first_three(names)} is an estimate, which the simulation takes as known: this "
                        f"interval is too narrow. For Student's interval at first order, write q.interval({found.level:g}){at}, q being the "
                        f"result computed on the inputs; {advice}", IntervalWarning)
        return found

    def _shares(self, level: float) -> tuple[np.ndarray, np.ndarray]:
        """For each estimate of a standard deviation, the square of its share c of the variance at each end of the interval, and the variance of
        this square from one seed to another.

        In the Welch-Satterthwaite formula, 1/ν = Σ c²/ν_e. Here c is read at the ends q of the interval, so that an effect that the first
        order does not see counts, and an error of another shape as well: the derivative of P(F > q) with respect to the logarithm of the
        standard deviation of z_j, E[(z_j² - 1); F > q] for a normal z_j, divided by its value for F = z_j, is the share of z_j if F is
        linear and all is normal. If it is negative, the estimate does not make the interval too narrow: 0. The values equal to q are in the
        interval. c is a mean over the samples, of variance v: c² - v is then without bias (the parts of many inputs add up, and so would
        their v), with the variance 4c²v + 2v²."""
        Fp, Fm = self._values
        N, tail = 2 * Fp.size, 0.5 * (1.0 - level)
        F, m = np.concatenate([Fp, Fm]), max(int(N * tail), 1)
        low, high = np.partition(F, (m - 1, N - m))[[m - 1, N - m]]
        out = [(F < low).astype(float), (F > high).astype(float)]
        if self._estimated[0][2].shape[1] < N:                              # antithetic pairs: z² is the same for both members
            out = [v[:N // 2] + v[N // 2:] for v in out]
        squares, noises = [], []
        for _, _, z in self._estimated:
            share, noise, terms = np.zeros(2), np.zeros(2), 0.0
            for row in z:
                w = row.astype(float) ** 2 - 1.0
                t = max(int(2 * tail * w.size), 1)
                own = 0.5 * float(np.sum(np.partition(w, -t)[-t:])) / w.size
                if own > 1e-3:
                    terms = terms + w / own
                else:                                                       # signs ± 1: nothing to read, 1
                    share += 1.0
            if np.ndim(terms):
                values = [v * terms for v in out]
                share += [v.sum() / N for v in values]
                noise += [v.var() * v.size / N ** 2 for v in values]
            square = np.maximum(share, 0.0) ** 2 - noise
            squares.append(square)
            noises.append(4 * np.maximum(square, 0) * noise + 2 * noise ** 2)
        return np.array(squares), np.array(noises)


@dataclass(frozen=True, eq=False)
class ComplexMethodResult:
    """The result of one method for a complex output F = U + iV (``complex_output=True``), at scale s.

    ``real_cov`` is the 2 × 2 covariance C of (U, V) (read-only), ``hermitian_variance`` G = C₁₁ + C₂₂,
    ``pseudo_variance`` P = C₁₁ − C₂₂ + 2iC₁₂, ``bias`` the complex bias; the ``*_estimate`` fields divide them by s
    (for ``calculus`` and ``gauss``, they are the local readings Γ and A themselves, and the fields at scale s
    multiply them by s). A field that the method does not give is None (the bias of ``gauss``, of ``calculus`` at
    order 1; the covariance of ``sensitivity``). Monte Carlo gives standard errors at scale s: of G, of Re P and Im P
    (as the real and imaginary parts of ``pseudo_variance_stderr``), from the same 20 batches, and of Re B and Im B
    (``bias_stderr``), from the pair means (from the draws for a user law). ``gradient`` (``sensitivity``):
    ∂U/∂x_i + i ∂V/∂x_i, for the distinct real inputs in the order of the arguments (for conj(x + iy): 1 and −i).
    Results are compared by identity (``==`` is ``is``): their fields hold arrays."""

    method: str
    scale: float
    value: complex                          # F(x), at the nominal values
    real_cov: np.ndarray | None             # C, at scale s
    hermitian_variance: float | None        # G, at scale s
    pseudo_variance: complex | None         # P, at scale s
    bias: complex | None                    # at scale s
    hermitian_gamma_estimate: float | None  # G / s
    pseudo_gamma_estimate: complex | None   # P / s
    bias_estimate: complex | None           # bias / s
    hermitian_variance_stderr: float | None
    pseudo_variance_stderr: complex | None
    bias_stderr: complex | None
    gradient: np.ndarray | None
    n_evaluations: int
    notes: tuple = ()

    interval = refused("a complex output", "simulate one real part at a time, as in compare_methods(lambda x: f(x).real, [x])")[0]


class Comparison:
    """Results of :func:`compare_methods`, by method name (in the order requested): ``results["monte_carlo"]``. It is read as a dictionary,
    ``results`` being one that cannot be changed."""

    def __init__(self, results: dict):
        self._results = dict(results)

    @property
    def results(self) -> Mapping[str, MethodResult | ComplexMethodResult]:
        return MappingProxyType(self._results)

    def __getitem__(self, name: str) -> MethodResult | ComplexMethodResult:
        """The result of one method: ``results["monte_carlo"]`` is ``results.results["monte_carlo"]``."""
        try:
            return self._results[name]
        except KeyError:
            raise KeyError(f"no result {name!r}: this comparison has the methods {', '.join(self._results)}") from None

    def __iter__(self):
        return iter(self._results)

    def __len__(self) -> int:
        return len(self._results)

    def keys(self):
        """The names of the methods."""
        return self._results.keys()

    def __repr__(self) -> str:
        return f"Comparison({', '.join(self._results)})"

    def table(self) -> str:
        """One line per method: value, variance, std, bias (at scale s) and the number of evaluations of func."""

        def fmt(v):
            return "-" if v is None else f"{v:.6g}"

        if any(isinstance(r, ComplexMethodResult) for r in self._results.values()):
            return self._complex_table(fmt)
        head = f"{'method':<13} {'value':>13} {'variance':>13} {'std':>13} {'bias':>13} {'evaluations':>11}"
        lines = [head, "-" * len(head)]
        for name, r in self._results.items():
            std = None if r.variance is None else math.sqrt(r.variance)
            lines.append(f"{name:<13} {fmt(r.value):>13} {fmt(r.variance):>13} {fmt(std):>13} {fmt(r.bias):>13} "
                         f"{r.n_evaluations:>11}")
        return "\n".join(lines)

    def _complex_table(self, fmt) -> str:
        """One line per method for complex results: value, G, |P| and arg P (P and −P have the same modulus and
        opposite effects), bias, at scale s, and the evaluations."""

        def cfmt(z):
            return "-" if z is None else f"{z.real:.6g}{z.imag:+.6g}j"

        s = next(iter(self._results.values())).scale
        head = (f"{'method':<13} {'value':>25} {'G':>13} {'|P|':>13} {'arg P':>10} {'bias':>25} "
                f"{'evaluations':>11}")
        lines = [f"complex output, scale s = {s:.6g} (G, P, bias at scale s)", head, "-" * len(head)]
        for name, r in self._results.items():
            P = r.pseudo_variance
            lines.append(f"{name:<13} {cfmt(r.value):>25} {fmt(r.hermitian_variance):>13} "
                         f"{fmt(None if P is None else abs(P)):>13} "
                         f"{fmt(None if P is None or P == 0 else math.atan2(P.imag, P.real)):>10} "
                         f"{cfmt(r.bias):>25} {r.n_evaluations:>11}")
        return "\n".join(lines)

    def _complex_discrepancy(self, ref) -> dict:
        out = {}
        for name, r in self._results.items():
            if r is ref or r.hermitian_gamma_estimate is None:
                continue
            d = {}
            if ref.hermitian_gamma_estimate is not None:
                g0 = ref.hermitian_gamma_estimate
                dg = abs(r.hermitian_gamma_estimate - g0)
                dp = abs(r.pseudo_gamma_estimate - ref.pseudo_gamma_estimate)
                d["hermitian"], d["hermitian_abs"] = _ratio(dg, abs(g0)), dg
                d["pseudo"], d["pseudo_abs"] = _ratio(dp, abs(g0)), dp
            if ref.bias_estimate is not None and r.bias_estimate is not None:
                db = abs(r.bias_estimate - ref.bias_estimate)
                d["bias"], d["bias_abs"] = _ratio(db, abs(ref.bias_estimate)), db
            out[name] = d
        return out

    def discrepancy(self, *, reference: str = "calculus") -> dict:
        """Relative gaps ``(est − ref)/|ref|`` of Γ and A estimates, method by method, against ``reference``.

        A key is omitted when the reference or the method does not give that quantity (never nan); a zero reference
        gives 0 for an equal estimate and ±inf otherwise. The reference itself and the methods without variance
        (``"sensitivity"``) are omitted. For complex results: ``"hermitian"`` abs(ΔG)/G_ref, ``"pseudo"``
        abs(ΔP)/G_ref and ``"bias"`` abs(ΔA)/abs(A_ref) (non-negative: 0 for 0/0, +inf for a non-zero gap to a zero
        reference), with the absolute gaps ``"hermitian_abs"``, ``"pseudo_abs"``, ``"bias_abs"``; indicators, not
        bounds.
        """
        if reference not in self._results:
            raise ComparisonError(f"the reference method {reference!r} is not among the results "
                                  f"({', '.join(self._results)})")
        ref = self._results[reference]
        if isinstance(ref, ComplexMethodResult):
            return self._complex_discrepancy(ref)
        out = {}
        for name, r in self._results.items():
            if name == reference or r.gamma_estimate is None:
                continue
            d = {}
            if ref.gamma_estimate is not None:
                d["gamma"] = _rel(r.gamma_estimate, ref.gamma_estimate)
            if ref.bias_estimate is not None and r.bias_estimate is not None:
                d["bias"] = _rel(r.bias_estimate, ref.bias_estimate)
            out[name] = d
        return out


def _interval(Fp: np.ndarray, Fm: np.ndarray, level, shortest: bool) -> SimulatedInterval:
    """The ends y[i] and y[i + q] of the sorted values y (JCGM 101, 7.7.2, whose r is i + 1)."""
    if not isinstance(level, numbers.Real) or not 0.0 < level < 1.0:
        raise InputError(f"level must be a number between 0 and 1 (0.95 for 95 %), got {level!r}")
    p, M = float(level), 2 * Fp.size
    if (1.0 - p) * M < 200.0 * (1.0 - 1e-9):
        raise InputError(f"too few samples for an interval of level {p!r}: it needs n_samples of at least "
                         f"{2 * math.ceil(100.0 / (1.0 - p) * (1.0 - 1e-9))}, that is 200 values outside it")    # drawn in pairs
    y = np.sort(np.concatenate([Fp, Fm]))
    q = int(p * M + 0.5)
    if shortest:
        # The values of a linear function, in antithetic pairs, are symmetric: each interval has a mirror image of the same length.
        # The sign of the first pair chooses between them, so that neither side is favoured from one seed to another.
        lengths = y[q:] - y[:-q]
        i = int(np.flatnonzero(lengths == lengths.min())[0 if Fp[0] > Fm[0] else -1])
        return SimulatedInterval(float(y[i]), float(y[i + q]), None, None, p)
    i = (M - q + 1) // 2 - 1
    # An end is an empirical quantile. The number of values below the true one fluctuates, about normally, with the standard deviation h,
    # taken over the pairs, whose members may be correlated. The standard error is the standard deviation of the sorted values met at the
    # ranks that so fluctuate: h times the spacing of the values for a smooth output, the chance of the next value for a discrete one. Among
    # equal values, the count that matters is that of the nearer edge of their run.
    normal = NormalDist()
    z = np.array([normal.inv_cdf((k + 0.5) / 1000) for k in range(1000)])
    se = []
    for e in (i, i + q):
        below = np.less if e - np.searchsorted(y, y[e]) < np.searchsorted(y, y[e], "right") - e else np.less_equal
        h = M * float(np.std(0.5 * below(Fp, y[e]) + 0.5 * below(Fm, y[e]))) / math.sqrt(Fp.size)
        se.append(float(np.std(y[np.clip(np.rint(e + h * z).astype(int), 0, M - 1)] - y[e])))      # - y[e]: exactly 0 if they are all equal
    return SimulatedInterval(float(y[i]), float(y[i + q]), *se, p)


def _ratio(num: float, den: float) -> float:
    if den == 0.0:
        return 0.0 if num == 0.0 else math.inf
    return num / den


def _rel(est: float, ref: float) -> float:
    if ref == 0.0:
        return 0.0 if est == 0.0 else math.copysign(math.inf, est)
    return (est - ref) / abs(ref)


# ======================================================================================================================
# Inputs: x, b, L, and the structure of the arguments of func
# ======================================================================================================================
class _Inputs:
    """The inputs of a comparison: n distinct scalar inputs (values x, biases b, sharps L on k sources) and the
    structure of the arguments of func (a scalar input, or an array of inputs, per argument)."""

    def __init__(self, inputs):
        if isinstance(inputs, (Quantity, QuantityArray)) or not isinstance(inputs, (list, tuple)):
            raise InputError("inputs must be a list (or tuple) of arguments, each an input or an array of inputs; "
                             "for a single argument write [x]")
        model = None
        uniq: list = []
        pos: dict = {}
        structure = []
        for arg in inputs:
            if isinstance(arg, Quantity):
                elems, shape = [arg], None
            elif isinstance(arg, QuantityArray):
                if arg._objs is None:
                    raise NotAnInputError("an array argument must be made of inputs (Model.input_array, "
                                          "Model.correlated(as_array=True), or errorcalculus.array of inputs)")
                elems, shape = list(arg._objs.ravel()), arg.shape
            else:
                raise NotAnInputError(f"an argument of type {type(arg).__name__} is not an input of a model")
            idx = []
            for q in elems:
                if model is None:
                    model = q._m
                elif q._m is not model:
                    raise ModelMismatchError("these quantities belong to two different models")
                if not q._inp:
                    raise NotAnInputError("compare_methods takes the inputs of a model (as declared), not derived "
                                          "quantities")
                key = id(q)
                if key not in pos:
                    pos[key] = len(uniq)
                    uniq.append(q)
                idx.append(pos[key])
            structure.append(idx[0] if shape is None else np.array(idx, dtype=np.intp).reshape(shape))
        if model is None:
            raise InputError("inputs is empty")
        self.model = model
        self.quantities = uniq
        self.structure = structure
        ints = [st for st in structure if not isinstance(st, np.ndarray)]
        self.again = {st for st in ints if ints.count(st) > 1} or None               # the inputs given twice
        n = len(uniq)
        self.n = n
        self.x = np.array([q._v for q in uniq])
        self.b = np.array([q._a for q in uniq]) if model._order == 2 else np.zeros(n)
        support = sorted(set().union(*[q._s.keys() for q in uniq]))
        col = {s: j for j, s in enumerate(support)}
        L = np.zeros((n, len(support)))
        for i, q in enumerate(uniq):
            for s, c in q._s.items():
                L[i, col[s]] = c
        self.L = L
        self.k = len(support)
        self.distributions = _Declared((model._src_names[s], model._distributions.get(s)) for s in support)
        # the estimates: {e: (ν, the names of the groups, the columns of their sources)}
        self.estimates: dict = {}
        self.shaped = set()                                 # the names of those declared with a distribution
        for g in sorted({model._src_group[s] for s in support} & set(model._df)):
            e, nu = model._df[g]
            _, names, columns = self.estimates.setdefault(e, (nu, [], []))
            names.append(f"{model._grp_names[g]} (df = {round(nu, 1):g})")
            columns += [col[s] for s in model._grp_sources[g] if s in col]
            if any(s in model._distributions for s in model._grp_sources[g]):
                self.shaped.add(names[-1])
        self.estimated = first_three([name for _, names, _ in self.estimates.values() for name in names])
        groups = sorted(set().union(*[q._z for q in uniq]))
        self.assumed = tuple(model._grp_names[g] for g in groups)

    # --- arguments of func ----------------------------------------------------------------------------------------
    def args_from_quantities(self, qs: list) -> list:
        """Arguments of func from n scalar quantities (in the order of the distinct inputs)."""
        out = []
        for st in self.structure:
            if isinstance(st, np.ndarray):
                objs = np.empty(st.shape, dtype=object)
                for ix in np.ndindex(st.shape):
                    objs[ix] = qs[int(st[ix])]
                out.append(QuantityArray._from_quantities(objs, qs[0]._m if qs else None))
            else:
                out.append(qs[st])
        return out

    def args_from_values(self, X: np.ndarray) -> list:
        """Arguments of func from values X (n, ...): a scalar argument gets X[i], an array argument of shape S an
        ndarray of shape S + X.shape[1:] (the axis of samples last). func may write in its arguments: X must not be read
        again, and no two arguments share their memory (an array of inputs is a copy)."""
        if self.again is None:
            return [X[st] for st in self.structure]
        return [X[st].copy() if isinstance(st, int) and st in self.again else X[st] for st in self.structure]

    def notes(self) -> tuple:
        out = []
        if self.model._order == 1:
            out.append("first-order model: the input biases are not declared (b = 0)")
        elif self.assumed:
            out.append(f"bias assumed zero for: {', '.join(self.assumed)}")
        return tuple(out)


class _Declared(tuple):
    """The pairs (name, distribution declared with it, or None: normal) of the sources of the inputs."""

    def __str__(self) -> str:
        """The first inputs declared with a distribution, for the notes and the messages; "" if there is none."""
        return first_three([f"{name} {d!r}" for name, d in self if d is not None])


def _all_normal(inp: _Inputs) -> _Inputs:
    if str(inp.distributions):
        raise UnsupportedDistributionError(f"taylor2 assumes normal inputs, and an input was declared otherwise: {inp.distributions}. "
                                           "Simulate, or take every input as normal, with compare_methods(..., methods=(\"taylor2\",), "
                                           "distribution=\"normal\")")
    return inp


def _check_scale(scale) -> float:
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise InputError("scale must be a positive number")
    s = float(scale)
    if not (math.isfinite(s) and s > 0.0):
        raise InputError("scale must be positive and finite (the methods at finite scale divide by it)")
    return s


_FLAG = " (for a complex output, pass complex_output=True)"


def _scalar_output(F, method: str, model: Model | None = None):
    _no_complex(F, f"{method}: func{_FLAG}", ComparisonError)
    if isinstance(F, QuantityArray) or (isinstance(F, np.ndarray) and F.ndim > 0):
        raise ComparisonError(f"{method}: func must return a scalar (a vector output is not supported)")
    if isinstance(F, Quantity):
        if model is not None and F._m is not model:
            # a quantity captured from outside the arguments: its sharp is indexed by the sources of another model
            raise ModelMismatchError(f"{method}: func returned a quantity of another model (computed from "
                                     "quantities outside its arguments)")
        return F
    if _is_number(F):
        return F
    raise ComparisonError(f"{method}: func must return a scalar, got {type(F).__name__}")


def _eval_points(func, inp: _Inputs, X: np.ndarray, vectorized: bool, method: str, cplx: bool = False,
                 advice: str = "") -> np.ndarray:
    """F at the points X (n, N): one vectorised call per chunk, or a Python loop. NumPy's floating-point warnings
    are silenced: a non-finite value raises NonFiniteError below, with an explicit message. With ``cplx`` (the flag
    ``complex_output``) the values are complex (a real one promoted)."""
    with np.errstate(all="ignore"):
        return _eval_points_raw(func, inp, X, vectorized, method, cplx, advice)


def _eval_points_raw(func, inp: _Inputs, X: np.ndarray, vectorized: bool, method: str,
                     cplx: bool = False, advice: str = "") -> np.ndarray:
    N = X.shape[1]
    out = np.empty(N, dtype=complex if cplx else float)
    if vectorized:
        for start in range(0, N, _CHUNK):
            stop = min(start + _CHUNK, N)
            args = inp.args_from_values(X[:, start:stop])
            try:
                r = func(*args)
            except ErrorCalculusError:
                raise
            except (ValueError, TypeError, IndexError) as exc:      # those of a function that does not expect arrays
                raise ComparisonError(f"{method}: with vectorized=True, func receives all the samples in one call, here "
                                      f"arrays of shape {', '.join(str(a.shape) for a in args)}, the axis of samples last; "
                                      f"func raised {type(exc).__name__}: {exc}. If it is written for one sample (it "
                                      "contains an array of abscissae, a branch), pass vectorized=False") from exc
            if isinstance(r, (Quantity, QuantityArray)) or _is_complex_quantity_like(r):
                raise ComparisonError(f"{method}: func returned a quantity on plain numbers (it must be written "
                                      "with the functions of errorcalculus, which return plain NumPy results on "
                                      "numbers)")
            if not cplx:
                _no_complex(r, f"{method}: func{_FLAG}", ComparisonError)
            elif _is_bool_output(r):
                # as the loop (_complex_point): a boolean is not promoted to a complex number
                raise ComparisonError(f"{method}: func must return complex or real numbers, got booleans")
            else:
                r = _complex_values(r, method)
            try:
                r = np.asarray(r, dtype=complex if cplx else float)
            except (TypeError, ValueError) as exc:
                raise ComparisonError(f"{method}: func must return {'complex or real' if cplx else 'real'} "
                                      "numbers") from exc
            if r.ndim == 0 and stop - start == 1:
                r = r.reshape(1)
            elif r.ndim == 0:
                # a reduction over all axes (np.sum, np.linalg.norm, ... without axis=) also sums the axis of samples
                # and returns one number: copying it to every sample gave silently wrong results
                raise ComparisonError(f"{method}: with vectorized=True, func returned a single number for "
                                      f"{stop - start} samples; it must keep the axis of samples (the last one): "
                                      "reduce with axis=0 (or the axes of the argument), or pass vectorized=False")
            if r.shape != (stop - start,):
                raise ComparisonError(f"{method}: with vectorized=True, func must return one value per sample (shape "
                                      f"({stop - start},), got {r.shape}): write func for arrays of samples, or "
                                      "pass vectorized=False; an output with several components is not supported")
            out[start:stop] = r
    else:
        for t in range(N):
            r = func(*[(float(a) if np.ndim(a) == 0 else a) for a in inp.args_from_values(X[:, t])])
            if cplx:
                out[t] = _complex_point(r, method)
                continue
            r = _scalar_output(r, method)
            if isinstance(r, Quantity):
                raise ComparisonError(f"{method}: func returned a quantity on plain numbers")
            out[t] = float(r)
    if not np.all(np.isfinite(out)):
        raise NonFiniteError(f"{method}: func is not finite at some of the perturbed inputs (they may leave its "
                             f"domain): {advice}reduce the scale")
    return out


# ======================================================================================================================
# The methods
# ======================================================================================================================
_FLOAT_FIELDS = ("value", "variance", "bias", "gamma_estimate", "bias_estimate", "variance_stderr", "bias_stderr")


def _checked(method, s, *, notes=(), n_eval=1, gradient=None, values=None, estimated=(), shaped=(), **fields) -> MethodResult:
    """A MethodResult whose numbers are Python floats, all finite: an overflow raises NonFiniteError, never an inf
    returned silently (G17). ``s`` = scale."""
    out = {}
    for name in _FLOAT_FIELDS:
        v = fields.get(name)
        if v is not None:
            v = float(v)
            if not math.isfinite(v):
                raise NonFiniteError(f"{method}: the {name.replace('_', ' ')} is not finite (overflow); reduce the "
                                     "scale, or rescale the problem")
        out[name] = v
    if gradient is not None and not np.all(np.isfinite(gradient)):
        raise NonFiniteError(f"{method}: the gradient is not finite (overflow)")
    r = MethodResult(method=method, scale=s, gradient=gradient, n_evaluations=int(n_eval), notes=tuple(notes), **out)
    if values is not None:
        r.__dict__.update(_values=values, _estimated=estimated, _shaped=frozenset(shaped))      # frozen: written once, here
    return r


def _result(method, s, value, gamma=None, a=None, *, var_se=None, bias_se=None, gradient=None, n_eval=1, notes=()):
    """Result from estimates of Γ and A (gauge 1): variance = s·Γ, bias = s·A."""
    with np.errstate(all="ignore"):
        var = None if gamma is None else s * gamma
        bias = None if a is None else s * a
    return _checked(method, s, value=value, variance=var,
                    bias=bias, gamma_estimate=gamma, bias_estimate=a, variance_stderr=var_se,
                    bias_stderr=bias_se, gradient=gradient, n_eval=n_eval, notes=notes)


def _run_calculus(func, inp: _Inputs):
    """func of the quantities themselves. The close values of a maximum are not reported: the simulation shows them."""
    with _scope.quiet():
        return func(*inp.args_from_quantities(inp.quantities))


def _calculus(func, inp: _Inputs, s: float) -> MethodResult:
    F = _scalar_output(_run_calculus(func, inp), "calculus", inp.model)
    if not isinstance(F, Quantity):
        return _result("calculus", s, float(F), 0.0, None if inp.model._order == 1 else 0.0, notes=inp.notes())
    notes = list(inp.notes())
    return _result("calculus", s, F._v, F.gamma, F._a, notes=notes)


def _gauss(func, inp: _Inputs, s: float) -> MethodResult:
    m1 = Model(order=1)
    qs = m1._from_factor(inp.x, inp.L, None)
    F = _scalar_output(func(*inp.args_from_quantities(qs)), "gauss", m1)
    gamma = F.gamma if isinstance(F, Quantity) else 0.0
    value = F._v if isinstance(F, Quantity) else float(F)
    return _result("gauss", s, value, gamma, None, notes=("first-order calculus (Gauss): error variances only",))


def _sensitivity(func, inp: _Inputs, s: float) -> MethodResult:
    m1 = Model(order=1)
    qs = m1._from_factor(inp.x, np.eye(inp.n), None)
    ids = m1._grp_sources[-1]
    F = _scalar_output(func(*inp.args_from_quantities(qs)), "sensitivity", m1)
    if isinstance(F, Quantity):
        grad, value = np.array([F._s.get(k, 0.0) for k in ids]), F._v
    else:
        grad, value = np.zeros(inp.n), float(F)
    return _result("sensitivity", s, value, gradient=grad,
                   notes=("gradient with respect to the distinct inputs, in the order of the arguments",))


def _far(k: int, s: float) -> tuple[list[str], str]:
    """The note and the advice when the sigma points are more than √10 standard deviations from the nominal point."""
    if k * s < 10:
        return [], ""
    d = math.sqrt(k * s)
    d = f"{round(d, 1 if d < 10 else 0):g} standard deviations"
    return ([f"with {k} sources, each point is {d} away from the nominal point, where the errors seldom go: the estimates can be far "
             "from Γ and A if F is curved there"],
            f'with {k} sources, each point moves one of them by {d}; leave out "sigma_points" (methods=("calculus", "monte_carlo")), or ')


def _sigma_points(func, inp: _Inputs, s: float, vectorized: bool) -> MethodResult:
    x, b, L, k = inp.x, inp.b, inp.L, inp.k
    c = x + s * b
    if k == 0:
        X = np.stack([x, c], axis=1)
    else:
        D = math.sqrt(k * s) * L                         # x_j^± = x + s·b ± √(k s)·L e_j
        X = np.concatenate([x[:, None], c[:, None] + D, c[:, None] - D], axis=1)
    Fv = _eval_points(func, inp, X, vectorized, "sigma_points", advice=_far(k, s)[1])
    F0 = Fv[0]
    notes = list(inp.notes())
    if k == 0:
        return _result("sigma_points", s, F0, 0.0, (Fv[1] - F0) / s, n_eval=2, notes=notes)
    Fp, Fm = Fv[1:k + 1], Fv[k + 1:]
    with np.errstate(all="ignore"):
        a_hat = _fsum(0.5 * (Fp + Fm) - F0) / k / s
        g_hat = _fsum((0.5 * (Fp - Fm)) ** 2) / k / s
    notes.append("deterministic sigma points x + s·b ± √(k s)·L e_j: estimates of Γ and A, error O(s), exact for a "
                 "quadratic F only if b = 0; the variance of the second-order term is not in them")
    notes += _far(k, s)[0]
    return _result("sigma_points", s, F0, g_hat, a_hat, n_eval=2 * k + 1, notes=notes)


def _fsum(a) -> float:
    """math.fsum, with inf instead of OverflowError (the result is then refused by _checked)."""
    try:
        return math.fsum(np.ravel(a))
    except OverflowError:
        return math.inf


def _distribution_of(distribution, inp: _Inputs):
    """The distribution to draw: that of the call, for every input, or by default those of the declarations ("normal" if no
    input was declared with one)."""
    if distribution is None:
        return inp.distributions if str(inp.distributions) else "normal"
    if not (callable(distribution) or distribution in ("normal", "uniform")):
        _draw(None, distribution, (0,))
    return distribution


def _distribution_name(distribution) -> str:
    if isinstance(distribution, _Declared):
        others = ", normal for the others" if any(d is None for _, d in distribution) else ""
        return f"declared: {distribution}{others}"
    return distribution if isinstance(distribution, str) else "user callable"


def _draw(rng, distribution, shape) -> np.ndarray:
    if isinstance(distribution, _Declared):
        z = np.empty(shape)
        for row, (_, d) in zip(z, distribution):
            row[:] = rng.standard_normal(shape[1]) if d is None else d.draw(rng, shape[1])
        return z
    if callable(distribution):
        z = np.asarray(_no_complex(distribution(rng, shape), "the distribution callable"), dtype=float).copy("K")
        if z.shape != shape or not np.all(np.isfinite(z)):
            raise InputError(f"the distribution callable must return finite values of shape {shape}")
        return z
    if distribution == "normal":
        return rng.standard_normal(shape)
    if distribution == "uniform":
        r = math.sqrt(3.0)
        return rng.uniform(-r, r, shape)
    raise UnsupportedDistributionError(f"unknown distribution {distribution!r}: 'normal', 'uniform' or a callable "
                                       "(rng, shape) -> z, for every input; or, for each input its own, the "
                                       "distribution given in its declaration, std=rectangular(a)")


def _taken_as_known(inp: _Inputs) -> tuple:
    return (f"standard deviation taken as known, although estimated: {inp.estimated}",) if inp.estimated else ()


def _check_variance(var: float, stderr: float, real: bool) -> None:
    """A warning when the standard error of a simulated variance exceeds 30 % of it: ordinary functions stay below from 10 000
    samples on, and a variance that does not exist gives a few values that make up all of it."""
    if stderr > 0.3 * var:
        warnings.warn(f"monte_carlo: the simulated variance is known to ± {100 * stderr / var:.0f} % only, and another seed may give "
                      "quite another one: take more samples. If this remains, the variance may not exist, for example when a "
                      "denominator comes near 0: check the distributions of the inputs."
                      + (" The interval of the result does not need it." if real else ""), RuntimeWarning, stacklevel=4)


def _paired_variance(Fp: np.ndarray, Fm: np.ndarray) -> float:
    """Unbiased estimate of the variance of F(x̃) from P ≥ 2 antithetic pairs (Fp[i], Fm[i]).

    The two members of a pair are correlated (coefficient ρ), so the usual Σ(v − v̄)²/(2P − 1) over the 2P values has
    expectation σ²(2P − 1 − ρ)/(2P − 1): relative bias −ρ/(2P − 1), an overestimate by 1/(2P − 1) for a linear F
    (ρ = −1). The P pair means m_i are independent, of variance Var m, and E Σ(v − v̄)² = 2Pσ² − 2 Var m, hence the
    unbiased estimate Σ(v − v̄)²/(2P) + s²_m/P, with s²_m the empirical variance (ddof = 1) of the pair means.
    """
    allv = np.concatenate([Fp, Fm])
    P = Fp.size
    m = 0.5 * (Fp + Fm)
    return float(np.sum((allv - np.mean(allv)) ** 2) / (2 * P) + np.var(m, ddof=1) / P)


def _sample_variance(v: np.ndarray) -> float:
    """Unbiased variance of independent draws (ddof = 1)."""
    return float(np.sum((v - np.mean(v)) ** 2) / (v.size - 1))


def _monte_carlo(func, inp: _Inputs, s: float, distribution, n_samples, seed, vectorized: bool) -> MethodResult:
    n_min = 2 * _BATCHES * _MIN_PAIRS
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < n_min:
        raise InputError(f"n_samples must be an integer ≥ {n_min} ({_BATCHES} batches of {_MIN_PAIRS} pairs at "
                         "least, for the standard error of the variance)")
    distribution = _distribution_of(distribution, inp)
    x, b, L, k = inp.x, inp.b, inp.L, inp.k
    c = x + s * b
    notes = list(inp.notes())
    F0 = _eval_points(func, inp, x[:, None].copy(), vectorized, "monte_carlo")[0]
    if k == 0:  # no source: deterministic
        F1 = _eval_points(func, inp, c[:, None], vectorized, "monte_carlo")[0]
        notes.append("no error source: deterministic shift by s·b (n_samples ignored)")
        return _result("monte_carlo", s, F0, 0.0, (F1 - F0) / s, var_se=0.0, bias_se=0.0, n_eval=2, notes=notes)
    rng = np.random.default_rng(seed)
    P = int(n_samples) // 2
    # Antithetic pairs (z, −z) only for the symmetric laws of the library: for a user law, which may be asymmetric,
    # the pairs would simulate the symmetrised law (its odd moments lost, silently), so the 2P
    # samples are then independent.
    antithetic = not callable(distribution)
    with np.errstate(all="ignore"):
        if antithetic:
            z = _draw(rng, distribution, (k, P))
            D = math.sqrt(s) * (L @ z)                   # (n, P)
            Dp, Dm = c[:, None] + D, c[:, None] - D
        else:
            z = _draw(rng, distribution, (k, 2 * P))
            D = c[:, None] + math.sqrt(s) * (L @ z)      # (n, 2P)
            Dp, Dm = D[:, :P], D[:, P:]
    Fp = _eval_points(func, inp, Dp, vectorized, "monte_carlo")
    Fm = _eval_points(func, inp, Dm, vectorized, "monte_carlo")
    # variance: unbiased under the correlation of the members of a pair (antithetic pairs), or of independent draws
    variance_of = _paired_variance if antithetic else (lambda a, b: _sample_variance(np.concatenate([a, b])))
    with np.errstate(all="ignore"):
        allv = np.concatenate([Fp, Fm])
        mean = float(np.mean(allv))
        var = variance_of(Fp, Fm)
        bias = mean - F0
        # standard error of the bias: from the P pair means, which are independent (antithetic pairs), or from the
        # 2P independent draws (user law)
        units = 0.5 * (Fp + Fm) if antithetic else allv
        bias_se = float(np.std(units, ddof=1) / math.sqrt(units.size))
        # standard error of the variance: by _BATCHES batches of pairs (the two members of a pair are not
        # independent), each of ≥ _MIN_PAIRS pairs (batches of one pair gave z-scores of
        # standard deviation 1.5)
        B = _BATCHES
        edges = np.linspace(0, P, B + 1).astype(int)
        bv = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            bv.append(variance_of(Fp[lo:hi], Fm[lo:hi]))
        var_se = float(np.std(bv, ddof=1) / math.sqrt(B))
    _check_variance(var, var_se, True)
    dname = _distribution_name(distribution)
    kind = f"{P} antithetic pairs" if antithetic else "independent draws, no antithetic pairs (user law)"
    notes.append(f"Monte Carlo: {2 * P} samples ({kind}), distribution {dname}; standard error of the bias from the "
                 f"{'pair means' if antithetic else 'draws'}, of the variance from {B} batches; centred variance "
                 "Var F(x̃) (JCGM 101), estimated without bias"
                 f"{' (correlation within pairs accounted for)' if antithetic else ''}")
    return _checked("monte_carlo", s, value=F0, variance=var, bias=bias, gamma_estimate=var / s,
                    bias_estimate=bias / s, variance_stderr=var_se, bias_stderr=bias_se, n_eval=2 * P + 1,
                    notes=(*notes, *_taken_as_known(inp)), values=(Fp, Fm), estimated=tuple(
                        (nu, names, z[columns].astype(np.float32)) for nu, names, columns in inp.estimates.values() if columns), shaped=inp.shaped)


def _taylor2(func, inp: _Inputs, s: float) -> MethodResult:
    x, b, L, k, n = inp.x, inp.b, inp.L, inp.k, inp.n
    with_b = bool(np.any(b != 0.0))
    D = np.concatenate([L, b[:, None]], axis=1) if with_b else L       # directions (n × p)
    p = D.shape[1]
    if p > _TAYLOR2_WARN:
        warnings.warn(f"taylor2: {p} directions, hence {p * (p + 1) // 2} evaluations of func (cost O(p³))",
                      RuntimeWarning, stacklevel=3)
    call = lambda qs: func(*inp.args_from_quantities(qs))  # noqa: E731
    # gradient along the directions: a first-order pass with the directions as sharps
    m1 = Model(order=1)
    qs = m1._from_factor(x, D, None)
    ids = m1._grp_sources[-1]
    F = _scalar_output(call(qs), "taylor2", m1)
    value = F._v if isinstance(F, Quantity) else float(F)
    gD = np.array([F._s.get(i, 0.0) for i in ids]) if isinstance(F, Quantity) else np.zeros(p)
    M = _paired_form(call, x, D) if p else np.zeros((0, 0))            # Dᵀ ∇²F D, paired mode
    g = gD[:k]                                                          # Lᵀ ∇F
    Mk = M[:k, :k]                                                      # Lᵀ H L
    with np.errstate(all="ignore"):
        gb = gD[k] if with_b else 0.0                                   # ∇F · b
        a = gb + 0.5 * _fsum(np.diag(Mk))
        w = M[:k, k] if with_b else np.zeros(k)                         # Lᵀ H b
        beta = M[k, k] if with_b else 0.0                               # bᵀ H b
        # the variance as a sum of squares (R5): the part linear in z is √s (g + s w), the quadratic part ½ s zᵀ Mk z,
        # so variance = s ‖g + s w‖² + ½ s² ‖Mk‖²_F, which loses no term to a cancellation between s Γ, 2 s² gᵀw and
        # s³ wᵀw; with b = 0 (w = 0) the same floats as s Γ + ½ s² ‖Mk‖²_F, bit for bit
        u = g + s * w if with_b else g
        variance = s * _fsum(u * u) + s * s * (0.5 * _fsum(Mk * Mk))
        bias = s * a + 0.5 * s * s * beta
    notes = list(inp.notes())
    notes.append("mean and variance of the quadratic Taylor polynomial under normal inputs (as soerp and R propagate "
                 "when b = 0); not the s² term of the true variance, which needs third derivatives (GUM 5.1.2)")
    with np.errstate(all="ignore"):
        g_est, a_est = variance / s, bias / s
    return _checked("taylor2", s, value=value, variance=variance, bias=bias, gamma_estimate=g_est,
                    bias_estimate=a_est, n_eval=1 + p * (p + 1) // 2, notes=notes)


# ======================================================================================================================
# Complex output (complex_output=True): the same methods on Y = (Re F, Im F)
# ======================================================================================================================
def _flag(complex_output) -> bool:
    if not isinstance(complex_output, (bool, np.bool_)):
        raise InputError("complex_output must be True or False")
    return bool(complex_output)


def _is_complex_quantity_like(r) -> bool:
    from ._complex import ComplexQuantity
    from ._complex_array import ComplexQuantityArray

    return isinstance(r, (ComplexQuantity, ComplexQuantityArray))


def _is_bool_output(r) -> bool:
    """A boolean output of a vectorised call (a bool, or an array of dtype bool)."""
    if isinstance(r, (bool, np.bool_)):
        return True
    try:
        return np.asarray(r).dtype == np.bool_
    except (TypeError, ValueError):
        return False  # not an array of numbers: refused by the conversion that follows


def _is_cnumber(o) -> bool:
    """A number that the flag accepts as an output: one that the real path accepts (``_core._is_number``: a real
    number, a 0-d array of numbers), or a complex one; neither a boolean nor any other numbers.Number (Decimal)."""
    if isinstance(o, np.ndarray):
        return o.ndim == 0 and o.dtype.kind in "iufc"
    if isinstance(o, (bool, np.bool_, Quantity)):
        return False
    return isinstance(o, numbers.Complex)


def _complex_point(r, method: str) -> complex:
    """A complex output at a numerical point (a real one promoted)."""
    if isinstance(r, (Quantity, QuantityArray)) or _is_complex_quantity_like(r):
        raise ComparisonError(f"{method}: func returned a quantity on plain numbers")
    if isinstance(r, np.ndarray) and r.ndim > 0:
        raise ComparisonError(f"{method}: func must return a scalar (a vector output is not supported)")
    if not _is_cnumber(r):
        raise ComparisonError(f"{method}: func must return a complex or real scalar, got {type(r).__name__}")
    return complex(r[()] if isinstance(r, np.ndarray) else r)


def _complex_values(r, method: str):
    """The output of a vectorised call under the flag, read by the rule of the loop: an array of dtype object is read
    element by element (_complex_point: a bool, a Decimal, a str... refused, as at a single point); an array of any
    other dtype than numbers (iufc) is refused; anything else is returned as is, for the conversion that follows."""
    _unmasked(r)
    try:
        a = np.asarray(r)
    except (TypeError, ValueError):
        return r  # not an array of numbers: refused by the conversion that follows
    if a.dtype == object:
        return np.array([_complex_point(e, method) for e in a.ravel()], dtype=complex).reshape(a.shape)
    if a.dtype.kind not in "iufc":
        raise ComparisonError(f"{method}: func must return complex or real numbers, got an array of dtype {a.dtype}")
    return r


def _complex_parts(F, method: str, model: Model | None):
    """(U, V) of an analytic output: two quantities or numbers (a real output promoted, V = 0), the model of each
    part checked (a quantity captured from outside the arguments belongs to another model)."""
    from ._complex import ComplexQuantity
    from ._complex_array import ComplexQuantityArray

    if isinstance(F, (QuantityArray, ComplexQuantityArray)) or (isinstance(F, np.ndarray) and F.ndim > 0):
        raise ComparisonError(f"{method}: func must return a scalar (a vector output is not supported)")
    if isinstance(F, ComplexQuantity):
        parts = (F.real, F.imag)
    elif isinstance(F, Quantity):
        parts = (F, 0.0)
    elif not _is_cnumber(F):
        raise ComparisonError(f"{method}: func must return a complex or real scalar, got {type(F).__name__}")
    else:
        z = complex(F[()] if isinstance(F, np.ndarray) else F)
        parts = (z.real, z.imag)
    for q in parts:
        if isinstance(q, Quantity) and model is not None and q._m is not model:
            raise ModelMismatchError(f"{method}: func returned a quantity of another model (computed from "
                                     "quantities outside its arguments)")
    return parts


def _val(q) -> float:
    return q._v if isinstance(q, Quantity) else float(q)


def _sharp_of(q, ids) -> np.ndarray:
    return np.array([q._s.get(i, 0.0) for i in ids]) if isinstance(q, Quantity) else np.zeros(len(ids))


def _local_cov(U, V) -> np.ndarray:
    """[[Γ[U], Γ[U, V]], [Γ[U, V], Γ[V]]] (numbers: 0)."""
    from ._core import gamma

    gu = gamma(U) if isinstance(U, Quantity) else 0.0
    gv = gamma(V) if isinstance(V, Quantity) else 0.0
    guv = gamma(U, V) if isinstance(U, Quantity) and isinstance(V, Quantity) else 0.0
    return np.array([[gu, guv], [guv, gv]], dtype=float)


def _cpart_bias(q) -> float:
    return q._a if isinstance(q, Quantity) else 0.0


def _local_gp(U, V, method: str):
    """(G, P) read as ComplexQuantity.hermitian_gamma and pseudo_gamma: each part one sum of all the products of the
    sharps of U and V, rounded once (_complex._form), never recombined from the rounded Γ[U], Γ[V], Γ[U, V] (a
    difference Γ[U] − Γ[V] below the rounding of Γ[U] is kept). Numbers have an empty sharp."""
    from ._complex import _form

    u = U._s if isinstance(U, Quantity) else {}
    v = V._s if isinstance(V, Quantity) else {}
    try:
        G = _form([(1, u, u), (1, v, v)])
    except NonFiniteError as exc:
        raise NonFiniteError(f"{method}: the hermitian variance is not finite (overflow); reduce the scale, or "
                             "rescale the problem") from exc
    return G, complex(_form([(1, u, u), (-1, v, v)]), _form([(2, u, v)]))


_C_FIELDS = ("hermitian_variance", "pseudo_variance", "bias", "hermitian_gamma_estimate", "pseudo_gamma_estimate",
             "bias_estimate", "hermitian_variance_stderr", "pseudo_variance_stderr", "bias_stderr")


def _cresult(method, s, value, C=None, B=None, *, local=False, gp=None, se=None, gradient=None, n_eval=1,
             notes=()) -> ComplexMethodResult:
    """A ComplexMethodResult from the covariance C (2 × 2) and the bias B (complex) at scale s, divided by s for the
    estimates; with ``local`` (calculus, gauss), from the local readings C = [[Γ[U], Γ[U, V]], [Γ[U, V], Γ[V]]],
    (G, P) and B = A[U] + iA[V] (gauge 1), which are the estimates themselves, multiplied by s for the fields at scale
    s (as _result in the real path: no division of s·Γ by s, which would lose Γ to an underflow). ``gp`` = (G, P)
    computed by the method (each rounded once), else G = C₁₁ + C₂₂ and P = C₁₁ − C₂₂ + 2iC₁₂. Every number finite (an
    overflow raises NonFiniteError, never an inf returned silently). ``se`` = (se of G, of Re P, of Im P, of Re B,
    of Im B) for Monte Carlo."""
    f = dict.fromkeys(_C_FIELDS)
    with np.errstate(all="ignore"):
        if C is not None:
            C = np.array(C, dtype=float)
            C[1, 0] = C[0, 1]
            if gp is not None:
                G, P = float(gp[0]), complex(gp[1])
            else:
                G = float(C[0, 0] + C[1, 1])
                P = complex(float(C[0, 0] - C[1, 1]), float(2.0 * C[0, 1]))
            if local:
                C = s * C
                f.update(hermitian_variance=s * G, pseudo_variance=complex(s * P.real, s * P.imag),
                         hermitian_gamma_estimate=G, pseudo_gamma_estimate=P)
            else:
                f.update(hermitian_variance=G, pseudo_variance=P, hermitian_gamma_estimate=G / s,
                         pseudo_gamma_estimate=complex(P.real / s, P.imag / s))
        if B is not None:
            B = complex(B)
            if local:
                f.update(bias=complex(s * B.real, s * B.imag), bias_estimate=B)
            else:
                f.update(bias=B, bias_estimate=complex(B.real / s, B.imag / s))
        if se is not None:
            f.update(hermitian_variance_stderr=float(se[0]), pseudo_variance_stderr=complex(se[1], se[2]),
                     bias_stderr=complex(se[3], se[4]))
    value = complex(value)
    checks = [("value", value)] + [(k, v) for k, v in f.items() if v is not None]
    for name, v in checks:
        if not (math.isfinite(v.real) and math.isfinite(v.imag) if isinstance(v, complex) else math.isfinite(v)):
            raise NonFiniteError(f"{method}: the {name.replace('_', ' ')} is not finite (overflow); reduce the "
                                 "scale, or rescale the problem")
    if C is not None:
        if not np.all(np.isfinite(C)):
            raise NonFiniteError(f"{method}: the covariance is not finite (overflow)")
        C.setflags(write=False)
    if gradient is not None:
        if not np.all(np.isfinite(gradient)):
            raise NonFiniteError(f"{method}: the gradient is not finite (overflow)")
        gradient = np.array(gradient, dtype=complex)
        gradient.setflags(write=False)
    return ComplexMethodResult(method=method, scale=s, value=value, real_cov=C, gradient=gradient,
                               n_evaluations=int(n_eval), notes=tuple(notes), **f)


def _c_calculus(func, inp: _Inputs, s: float) -> ComplexMethodResult:
    U, V = _complex_parts(_run_calculus(func, inp), "calculus", inp.model)
    B = None if inp.model._order == 1 else complex(_cpart_bias(U), _cpart_bias(V))
    C = _local_cov(U, V)
    return _cresult("calculus", s, complex(_val(U), _val(V)), C, B, local=True, gp=_local_gp(U, V, "calculus"),
                    notes=inp.notes())


def _c_gauss(func, inp: _Inputs, s: float) -> ComplexMethodResult:
    m1 = Model(order=1)
    qs = m1._from_factor(inp.x, inp.L, None)
    U, V = _complex_parts(func(*inp.args_from_quantities(qs)), "gauss", m1)
    C = _local_cov(U, V)
    return _cresult("gauss", s, complex(_val(U), _val(V)), C, None, local=True, gp=_local_gp(U, V, "gauss"),
                    notes=("first-order calculus (Gauss): error covariances only",))


def _c_sensitivity(func, inp: _Inputs, s: float) -> ComplexMethodResult:
    m1 = Model(order=1)
    qs = m1._from_factor(inp.x, np.eye(inp.n), None)
    ids = m1._grp_sources[-1]
    U, V = _complex_parts(func(*inp.args_from_quantities(qs)), "sensitivity", m1)
    grad = np.empty(inp.n, dtype=complex)
    grad.real = _sharp_of(U, ids)
    grad.imag = _sharp_of(V, ids)
    return _cresult("sensitivity", s, complex(_val(U), _val(V)), gradient=grad,
                    notes=("gradient ∂U/∂x_i + i ∂V/∂x_i with respect to the distinct real inputs, in the order of "
                           "the arguments",))


def _cov2(a: np.ndarray, b: np.ndarray, den) -> np.ndarray:
    """[[a·a, a·b], [a·b, b·b]] / den (the off-diagonal entry computed once)."""
    return np.array([[np.dot(a, a), np.dot(a, b)], [np.dot(a, b), np.dot(b, b)]]) / den


def _c_sigma_points(func, inp: _Inputs, s: float, vectorized: bool) -> ComplexMethodResult:
    x, b, L, k = inp.x, inp.b, inp.L, inp.k
    c = x + s * b
    if k == 0:
        X = np.stack([x, c], axis=1)
    else:
        D = math.sqrt(k * s) * L
        X = np.concatenate([x[:, None], c[:, None] + D, c[:, None] - D], axis=1)
    Y = _eval_points(func, inp, X, vectorized, "sigma_points", cplx=True, advice=_far(inp.k, s)[1])
    Y0 = Y[0]
    notes = list(inp.notes())
    if k == 0:
        with np.errstate(all="ignore"):
            B = complex(Y[1].real - Y0.real, Y[1].imag - Y0.imag)
        return _cresult("sigma_points", s, Y0, np.zeros((2, 2)), B, n_eval=2, notes=notes)
    Yp, Ym = Y[1:k + 1], Y[k + 1:]
    with np.errstate(all="ignore"):
        dr, di = 0.5 * (Yp.real - Ym.real), 0.5 * (Yp.imag - Ym.imag)
        crr, cri, cii = _fsum(dr * dr) / k, _fsum(dr * di) / k, _fsum(di * di) / k
        C = np.array([[crr, cri], [cri, cii]])
        B = complex(_fsum(0.5 * (Yp.real + Ym.real) - Y0.real) / k, _fsum(0.5 * (Yp.imag + Ym.imag) - Y0.imag) / k)
    notes.append("deterministic sigma points x + s·b ± √(k s)·L e_j: C = mean_j d_j d_jᵀ, d_j the half difference of "
                 "(Re F, Im F) at a pair of points, not the centred covariance of the 2k + 1 outputs; error O(s)")
    notes += _far(inp.k, s)[0]
    return _cresult("sigma_points", s, Y0, C, B, n_eval=2 * k + 1, notes=notes)


def _c_monte_carlo(func, inp: _Inputs, s: float, distribution, n_samples, seed, vectorized: bool):
    n_min = 2 * _BATCHES * _MIN_PAIRS
    if isinstance(n_samples, bool) or not isinstance(n_samples, numbers.Integral) or n_samples < n_min:
        raise InputError(f"n_samples must be an integer ≥ {n_min} ({_BATCHES} batches of {_MIN_PAIRS} pairs at "
                         "least, for the standard error of the variance)")
    distribution = _distribution_of(distribution, inp)
    x, b, L, k = inp.x, inp.b, inp.L, inp.k
    c = x + s * b
    notes = list(inp.notes())
    F0 = _eval_points(func, inp, x[:, None].copy(), vectorized, "monte_carlo", cplx=True)[0]
    if k == 0:
        F1 = _eval_points(func, inp, c[:, None], vectorized, "monte_carlo", cplx=True)[0]
        notes.append("no error source: deterministic shift by s·b (n_samples ignored)")
        with np.errstate(all="ignore"):
            B = complex(F1.real - F0.real, F1.imag - F0.imag)
        return _cresult("monte_carlo", s, F0, np.zeros((2, 2)), B, se=(0.0,) * 5, n_eval=2, notes=notes)
    rng = np.random.default_rng(seed)
    P = int(n_samples) // 2
    antithetic = not callable(distribution)
    with np.errstate(all="ignore"):
        if antithetic:
            z = _draw(rng, distribution, (k, P))
            D = math.sqrt(s) * (L @ z)
            Dp, Dm = c[:, None] + D, c[:, None] - D
        else:
            z = _draw(rng, distribution, (k, 2 * P))
            D = c[:, None] + math.sqrt(s) * (L @ z)
            Dp, Dm = D[:, :P], D[:, P:]
    Fp = _eval_points(func, inp, Dp, vectorized, "monte_carlo", cplx=True)
    Fm = _eval_points(func, inp, Dm, vectorized, "monte_carlo", cplx=True)

    def cov_of(fp, fm):
        """Covariance of Y = (Re F, Im F): from antithetic pairs Σ(m − m̄)(m − m̄)ᵀ/(P − 1) + Σ d dᵀ/P (the
        extension of _paired_variance; never the covariance of the 2P outputs, which the pairs correlate), or the
        sample covariance of independent draws."""
        if antithetic:
            p = fp.size
            mr, mi = 0.5 * (fp.real + fm.real), 0.5 * (fp.imag + fm.imag)
            dr, di = 0.5 * (fp.real - fm.real), 0.5 * (fp.imag - fm.imag)
            return _cov2(mr - np.mean(mr), mi - np.mean(mi), p - 1) + _cov2(dr, di, p)
        a = np.concatenate([fp, fm])
        return _cov2(a.real - np.mean(a.real), a.imag - np.mean(a.imag), a.size - 1)

    with np.errstate(all="ignore"):
        allv = np.concatenate([Fp, Fm])
        mean_r, mean_i = float(np.mean(allv.real)), float(np.mean(allv.imag))
        C = cov_of(Fp, Fm)
        B = complex(mean_r - F0.real, mean_i - F0.imag)
        units = 0.5 * (Fp + Fm) if antithetic else allv
        se_br = float(np.std(units.real, ddof=1) / math.sqrt(units.size))
        se_bi = float(np.std(units.imag, ddof=1) / math.sqrt(units.size))
        edges = np.linspace(0, P, _BATCHES + 1).astype(int)
        stats = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            Cb = cov_of(Fp[lo:hi], Fm[lo:hi])
            stats.append((Cb[0, 0] + Cb[1, 1], Cb[0, 0] - Cb[1, 1], 2.0 * Cb[0, 1]))
        se_v = np.std(np.array(stats), axis=0, ddof=1) / math.sqrt(_BATCHES)
    _check_variance(float(C[0, 0] + C[1, 1]), float(se_v[0]), False)
    dname = _distribution_name(distribution)
    kind = f"{P} antithetic pairs" if antithetic else "independent draws, no antithetic pairs (user law)"
    notes.append(f"Monte Carlo: {2 * P} samples ({kind}), distribution {dname}; covariance of (Re F, Im F) estimated "
                 f"without bias{' (correlation within pairs accounted for)' if antithetic else ''}; standard errors "
                 f"of G, Re P, Im P from {_BATCHES} batches, of the bias from the "
                 f"{'pair means' if antithetic else 'draws'}")
    return _cresult("monte_carlo", s, F0, C, B, se=(se_v[0], se_v[1], se_v[2], se_br, se_bi), n_eval=2 * P + 1,
                    notes=(*notes, *_taken_as_known(inp)))


def _paired_forms(call, x: np.ndarray, D: np.ndarray, method: str):
    """Dᵀ ∇²U D and Dᵀ ∇²V D for a complex output U + iV, from the same p(p+1)/2 passes of the paired mode (the A of
    each part read in the same pass; see _functions._paired_form)."""
    n, p = D.shape
    MU, MV = np.zeros((p, p)), np.zeros((p, p))
    for a in range(p):
        for b in range(a, p):
            m2 = Model(order=2)
            ys = m2._from_factor(x, D[:, [a, b]], np.zeros(n))
            ids = m2._grp_sources[-1]
            m2._pair = (ids[0], ids[1])
            U, V = _complex_parts(call(ys), f"{method} (the Hessian, paired mode)", m2)
            MU[a, b] = MU[b, a] = _cpart_bias(U)
            MV[a, b] = MV[b, a] = _cpart_bias(V)
    return MU, MV


def _c_taylor2(func, inp: _Inputs, s: float) -> ComplexMethodResult:
    x, b, L, k = inp.x, inp.b, inp.L, inp.k
    with_b = bool(np.any(b != 0.0))
    D = np.concatenate([L, b[:, None]], axis=1) if with_b else L
    p = D.shape[1]
    if p > _TAYLOR2_WARN:
        warnings.warn(f"taylor2: {p} directions, hence {p * (p + 1) // 2} evaluations of func (cost O(p³))",
                      RuntimeWarning, stacklevel=3)
    call = lambda qs: func(*inp.args_from_quantities(qs))  # noqa: E731
    m1 = Model(order=1)
    qs = m1._from_factor(x, D, None)
    ids = m1._grp_sources[-1]
    U, V = _complex_parts(call(qs), "taylor2", m1)
    value = complex(_val(U), _val(V))
    gDs = (_sharp_of(U, ids), _sharp_of(V, ids))
    Ms = _paired_forms(call, x, D, "taylor2") if p else (np.zeros((0, 0)), np.zeros((0, 0)))
    us, Mks, Bs = [], [], []
    with np.errstate(all="ignore"):
        for gD, M in zip(gDs, Ms):
            g, Mk = gD[:k], M[:k, :k]
            gb = gD[k] if with_b else 0.0
            w = M[:k, k] if with_b else np.zeros(k)
            beta = M[k, k] if with_b else 0.0
            us.append(g + s * w if with_b else g)
            Mks.append(Mk)
            Bs.append(s * (gb + 0.5 * _fsum(np.diag(Mk))) + 0.5 * s * s * beta)
        # the covariance as a Gram matrix of the grouped coefficients (√s d, s M/√2): no cancellation between terms
        C = np.empty((2, 2))
        for i in range(2):
            for j in range(i, 2):
                C[i, j] = C[j, i] = s * _fsum(us[i] * us[j]) + s * s * (0.5 * _fsum(Mks[i] * Mks[j]))
        # G and Re P as the same Gram form on the coefficients of both parts (each fsum over the products of U and of
        # V together), not C₁₁ ± C₂₂: a difference Γ[U] − Γ[V] below the rounding of C₁₁ is kept; Im P = 2 C₁₂ exactly
        lin = [us[i] * us[i] for i in range(2)]
        quad = [np.ravel(Mks[i] * Mks[i]) for i in range(2)]

        def gram(sign):
            try:
                return (s * _fsum(np.concatenate([lin[0], sign * lin[1]]))
                        + s * s * (0.5 * _fsum(np.concatenate([quad[0], sign * quad[1]]))))
            except ValueError:  # inf − inf (an overflowed product): refused below as not finite
                return math.nan

        gp = (gram(1.0), complex(gram(-1.0), 2.0 * C[0, 1]))
    notes = list(inp.notes())
    notes.append("mean and covariance of the quadratic Taylor polynomial of (Re F, Im F) under normal inputs, as a "
                 "Gram matrix; not the s² term of the true covariance, which needs third derivatives (GUM 5.1.2)")
    return _cresult("taylor2", s, value, C, complex(Bs[0], Bs[1]), gp=gp, n_eval=1 + p * (p + 1) // 2, notes=notes)


# ======================================================================================================================
# Public functions
# ======================================================================================================================
def sigma_points(func, inputs, *, scale=1.0, vectorized=True, complex_output=False):
    """Deterministic sigma points at scale s: x_j^± = x + s·b ± √(k s)·L e_j, j = 1…k (2k + 1 evaluations).

    Â = mean_j[(F(x_j⁺) + F(x_j⁻))/2 − F(x)] / s and Γ̂ = mean_j[((F(x_j⁺) − F(x_j⁻))/2)²] / s. For a quadratic F of
    Hessian H: Â − A = ½ s bᵀHb and Γ̂ − Γ = 2s ∇FᵀCHb + s² bᵀHCHb, so the estimates are exact only if b = 0; for a
    general F the error is O(s), and it can grow with k: each point moves one source by √k standard deviations at scale s, 22 for 500
    sources. A relative of the unscented transform
    (Julier and Uhlmann 2004), without a weight on the central point. With ``complex_output=True`` (a complex
    output, see :func:`~errorcalculus.compare_methods`): C = mean_j d_j d_jᵀ with d_j = (Y(x_j⁺) − Y(x_j⁻))/2,
    Y = (Re F, Im F), and the bias mean_j[(Y(x_j⁺) + Y(x_j⁻))/2] − Y(x); not the centred covariance of the 2k + 1
    outputs.
    """
    if _flag(complex_output):
        return _c_sigma_points(func, _Inputs(inputs), _check_scale(scale), vectorized)
    return _sigma_points(func, _Inputs(inputs), _check_scale(scale), vectorized)


def monte_carlo(func, inputs, *, scale=1.0, distribution=None, n_samples=1_000_000, seed=None,
                vectorized=True, complex_output=False):
    """Monte Carlo at scale s: x̃ = x + s·b + √s·L z; centred variance Var F(x̃) (JCGM 101) and bias mean F(x̃) − F(x).

    ``distribution``: by default, each input has the distribution given in its declaration (``std=rectangular(a)``…), and is
    normal without one; the inputs of ``correlated`` are jointly normal. The following apply to every input:
    ``"normal"`` or ``"uniform"`` (on [−√3, √3]), sampled in antithetic pairs (z, −z) as the declared ones, or a callable
    ``(rng, shape) -> z`` of centred, reduced values, sampled by independent draws (pairs would symmetrise an
    asymmetric law). Standard error of the bias from the pair means (or the draws), of the variance from 20 batches
    of pairs; ``n_samples`` ≥ 400. A RuntimeWarning says when the latter exceeds 30 % of the variance, which may then not
    exist (a normal denominator that comes near 0). ``seed`` goes to :func:`numpy.random.default_rng`. With ``vectorized=True`` func
    receives arrays with the axis of samples last and must keep it (a total reduction raises ComparisonError).
    With ``complex_output=True`` (see :func:`~errorcalculus.compare_methods`), the covariance of Y = (Re F, Im F)
    from the P antithetic pairs is Σ(m_j − m̄)(m_j − m̄)ᵀ/(P − 1) + Σ d_j d_jᵀ/P (m_j, d_j the half sum and half
    difference of a pair), the sample covariance of the draws for a user law."""
    if _flag(complex_output):
        return _c_monte_carlo(func, _Inputs(inputs), _check_scale(scale), distribution, n_samples, seed, vectorized)
    return _monte_carlo(func, _Inputs(inputs), _check_scale(scale), distribution, n_samples, seed, vectorized)


def taylor2_variance(func, inputs, *, scale=1.0, complex_output=False):
    """Exact mean and variance of the quadratic Taylor polynomial of F under normal inputs x̃ = x + s·b + √s·L z.

    variance = s Γ + s² [½ tr((HC)²) + 2 ∇Fᵀ C H b] + s³ bᵀHCHb, bias = s A + ½ s² bᵀHb (C = L Lᵀ). With b = 0 this
    is the "second-order variance" of soerp and R propagate, s Γ + ½ s² tr((HC)²); it is not the s² term of the true
    variance, which needs the third derivatives (GUM 5.1.2). The Hessian is computed by the paired mode of the engine
    in the basis of the directions {L e_1, …, L e_k} (and b if b ≠ 0): 1 + p(p+1)/2 evaluations, p = k or k + 1.
    With ``complex_output=True`` (see :func:`~errorcalculus.compare_methods`), the covariance of (Re F, Im F) is the
    Gram matrix C_ij = d_iᵀd_j + ½⟨M_i, M_j⟩_F, d_i = √s Lᵀ(∇F_i + s H_i b), M_i = s Lᵀ H_i L, and the bias of part
    i is s ∇F_iᵀb + ½ s² bᵀH_i b + ½ tr M_i (both parts from the same evaluations). An input declared with another
    distribution is refused.
    """
    if _flag(complex_output):
        return _c_taylor2(func, _all_normal(_Inputs(inputs)), _check_scale(scale))
    return _taylor2(func, _all_normal(_Inputs(inputs)), _check_scale(scale))


def compare_methods(func, inputs, *, methods=("calculus", "sigma_points", "monte_carlo"), scale=1.0,
                    distribution=None, n_samples=1_000_000, seed=None, vectorized=True,
                    complex_output=False) -> Comparison:
    """Evaluate ``func`` of the same inputs by several methods (the cells of Bouleau's table) and compare them.

    ``inputs`` is a list of arguments, each an input of the model or an array of inputs (as declared: a derived
    quantity raises :class:`NotAnInputError`), all of the same model; ``func`` receives one argument per element of
    ``inputs``, in order, as quantities (analytic methods) or as numbers / arrays of samples, the axis of samples last
    (numerical methods), and returns a scalar. ``methods`` is an ordered subset of ``"calculus"``, ``"gauss"``,
    ``"sensitivity"``, ``"sigma_points"``, ``"monte_carlo"``, ``"taylor2"``. In a first-order model, ``"calculus"``
    gives no bias, and the bias given by the other methods is the curvature only (b = 0), which their notes say.

    ``distribution`` is that of the simulation (see :func:`errorcalculus.compare.monte_carlo`): by default, each input has the
    distribution given in its declaration, and is normal without one. The interval that holds 95 % of the simulated values is
    ``results["monte_carlo"].interval(0.95)`` (there is no interval for a complex output). ``"taylor2"`` supposes normal inputs. The
    simulation takes a standard deviation given with ``df=`` as known: see :meth:`MethodResult.interval`.

    A function that contains an array of its own (abscissae, weights), or that is written for one set of values, does not
    accept the arrays of samples: ``vectorized=False`` calls it for one sample at a time. This is slower: a smaller
    ``n_samples`` then helps (10 000 samples give the standard deviation to about 1 %).

    ``complex_output=True``: func may return a complex scalar F = U + iV of the real inputs (written ``re + 1j*im``,
    which works on quantities and numbers alike; a real output is promoted, with imaginary part 0); every method
    then gives a :class:`ComplexMethodResult`. Without the flag, a complex value returned at any point, even a single
    perturbed one, raises :class:`ComparisonError`. The flag disables no check on the real data. Complex inputs
    are not supported: pass the parts ``Z.real`` and ``Z.imag`` of a complex input as two inputs.
    """
    cplx = _flag(complex_output)
    if isinstance(methods, str):
        methods = (methods,)
    methods = tuple(methods)
    if not methods:
        raise ComparisonError("no method requested")
    for name in methods:
        if name not in METHODS:
            raise ComparisonError(f"unknown method {name!r}: choose among {', '.join(METHODS)}")
    if len(set(methods)) != len(methods):
        raise ComparisonError("a method is requested twice")
    if "taylor2" in methods and distribution is not None and distribution != "normal":
        raise UnsupportedDistributionError("taylor2 assumes normal inputs: the terms of skewness and kurtosis need "
                                           "input moments (not supported)")
    inp = _Inputs(inputs)
    if "taylor2" in methods and distribution is None:
        _all_normal(inp)
    s = _check_scale(scale)
    out = {}
    if cplx:
        for name in methods:
            if name == "calculus":
                out[name] = _c_calculus(func, inp, s)
            elif name == "gauss":
                out[name] = _c_gauss(func, inp, s)
            elif name == "sensitivity":
                out[name] = _c_sensitivity(func, inp, s)
            elif name == "sigma_points":
                out[name] = _c_sigma_points(func, inp, s, vectorized)
            elif name == "monte_carlo":
                out[name] = _c_monte_carlo(func, inp, s, distribution, n_samples, seed, vectorized)
            else:
                out[name] = _c_taylor2(func, inp, s)
        return Comparison(out)
    for name in methods:
        if name == "calculus":
            out[name] = _calculus(func, inp, s)
        elif name == "gauss":
            out[name] = _gauss(func, inp, s)
        elif name == "sensitivity":
            out[name] = _sensitivity(func, inp, s)
        elif name == "sigma_points":
            out[name] = _sigma_points(func, inp, s, vectorized)
        elif name == "monte_carlo":
            out[name] = _monte_carlo(func, inp, s, distribution, n_samples, seed, vectorized)
        else:
            out[name] = _taylor2(func, inp, s)
    return Comparison(out)
