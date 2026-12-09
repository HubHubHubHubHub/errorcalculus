"""Laws with a density in dimension 1 (internal): double exponential quadrature, normalisation, draws by inversion.

A law is given by a function q ≥ 0 on an interval (l, h) (bounds may be infinite), or by log q; it is normalised by
Z = ∫ q. Integrals use the double exponential rules of Takahasi and Mori: tanh-sinh on a bounded interval (the
distance of a node to the nearer end is computed without cancellation, so that a density singular at an end is
integrated), exp-sinh on a half-line, sinh-sinh on ℝ, with the step h = (T₋ + T₊)/n on t ∈ [−T₋, T₊]; the rule with
n/2 (one node out of two) is the check. The number of intervals is doubled from 64 until the normalisation and its
check agree (at most 1024). Nodes where the weight times the density vanishes in floating point are dropped.

``location`` and ``scale`` say where the mass is, on an infinite support (defaults: 0 and 1 on ℝ, the finite end and
1 on a half-line); a mass that the rule does not see cannot be normalised.
"""

from __future__ import annotations

import math

import numpy as np

_T_BOUNDED = 6.0        # tanh-sinh: t ∈ [−6, 6] (distance to the ends down to e^{−630}·width)
_T_END = 6.0            # exp-sinh, towards the finite end
_T_INF = 4.0            # exp-sinh and sinh-sinh, towards infinity (x up to about 2e18·scale)
_N0, _NMAX = 64, 1024
_NORM_TOL = 1e-12       # relative gap between the rule and its check at which the doubling stops
_CHECK_TOL = 1e-10      # relative gap beyond which the normalisation is not established
_EDGE_TOL = 1e-12       # relative mass of the outer tenth of the rule beyond which it is not established
_NEGLIGIBLE = 2.0 ** -100  # relative mass of a node near a finite end below which the rules drop it
_GL16 = np.polynomial.legendre.leggauss(16)


def _de(l, h, n, loc, scale):
    """Nodes and weights (of dx) of the double exponential rule with n intervals on (l, h) (internal)."""
    fl, fh = math.isfinite(l), math.isfinite(h)
    if fl and fh:
        tm = tp = _T_BOUNDED
    elif fl or fh:
        tm, tp = (_T_END, _T_INF) if fl else (_T_INF, _T_END)
    else:
        tm = tp = _T_INF
    step = (tm + tp) / n
    k = np.arange(-int(round(tm / step)), int(round(tp / step)) + 1, dtype=float)
    t = k * step
    with np.errstate(all="ignore"):
        if fl and fh:
            u = 0.5 * math.pi * np.sinh(t)
            L = h - l
            dl = L / (1.0 + np.exp(-2.0 * u))         # x − l
            dh = L / (1.0 + np.exp(2.0 * u))          # h − x
            x = np.where(u < 0.0, l + dl, h - dh)
            w = step * 0.5 * math.pi * np.cosh(t) * (L / (2.0 * np.cosh(u) ** 2))
            ok = (x > l) & (x < h)
        elif fl or fh:
            e, sgn = (l, 1.0) if fl else (h, -1.0)
            d = scale * np.exp(0.5 * math.pi * np.sinh(sgn * t))
            x = e + sgn * d
            w = step * d * 0.5 * math.pi * np.cosh(t)
            ok = np.isfinite(x) & (x != e)
        else:
            u = 0.5 * math.pi * np.sinh(t)
            x = loc + scale * np.sinh(u)
            w = step * scale * np.cosh(u) * 0.5 * math.pi * np.cosh(t)
            ok = np.isfinite(x)
    ok &= np.isfinite(w) & (w > 0.0)
    outer = (t <= -0.9 * tm) | (t >= 0.9 * tp)            # the outer tenth of [−T₋, T₊]
    return x[ok], w[ok], outer[ok]


def _evaluate(fn, X):
    """fn on an array of floats: one vectorised call, or point by point if it fails or returns another shape."""
    try:
        with np.errstate(all="ignore"):
            v = np.asarray(fn(X), dtype=float)
    except Exception:   # noqa: BLE001 — a scalar function: called point by point below
        v = None
    if v is None or v.shape != X.shape:
        out = np.empty(X.shape)
        for i, x in enumerate(X.reshape(-1)):
            with np.errstate(all="ignore"):
                out.reshape(-1)[i] = float(np.asarray(fn(float(x)), dtype=float).reshape(-1)[0])
        v = out
    return v


class LogOf:
    """log q for a density q given by the user (internal; module-level, pickles when q does)."""

    def __init__(self, q):
        self.q = q

    def __call__(self, X):
        v = _evaluate(self.q, np.asarray(X, dtype=float))
        with np.errstate(all="ignore"):
            return np.where(v > 0.0, np.log(np.where(v > 0.0, v, 1.0)), np.where(v == 0.0, -np.inf, np.nan))


def support_of(support, Err):
    """(l, h) from ``support``, l < h (internal)."""
    from .errors import InputError
    try:
        l, h = (float(v) for v in support)
    except (TypeError, ValueError) as exc:
        raise InputError("support must be a pair (low, high) of numbers (bounds may be infinite)") from exc
    if math.isnan(l) or math.isnan(h):
        raise InputError("support must be a pair (low, high) of numbers")
    if not l < h:
        raise Err("the support is empty: high must be larger than low")
    if l == math.inf or h == -math.inf:
        raise Err("the support is empty")
    return l, h


def hints(location, scale):
    from .errors import InputError
    if location is not None:
        if isinstance(location, bool) or not isinstance(location, (int, float, np.floating, np.integer)) or \
                not math.isfinite(float(location)):
            raise InputError("location must be a finite number")
    if scale is not None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating, np.integer)) or \
                not (math.isfinite(float(scale)) and float(scale) > 0.0):
            raise InputError("scale must be a positive finite number")


def build(density, support, log, location, scale, normalize, Err):
    """A DensityLaw from a user's density (internal): arguments checked (InputError), the normalisation not
    established raises ``Err``."""
    from .errors import InputError
    if not callable(density):
        raise InputError("density must be a callable")
    if not isinstance(log, bool) or not isinstance(normalize, bool):
        raise InputError("log and normalize must be True or False")
    l, h = support_of(support, Err)
    hints(location, scale)
    law = DensityLaw(density if log else LogOf(density), l, h, location=location, scale=scale, normalize=normalize,
                     what="log-density" if log else "density")
    if normalize and law.norm_status != "checked":
        raise Err(f"normalizable: the density cannot be normalised ({law.norm_detail})")
    return law


class DensityLaw:
    """A law with a density on (l, h), d = 1 (internal; module-level, it pickles when its function does).

    ``logq(X)`` gives log q on an array of floats (q unnormalised). Attributes used by the structures: low, high,
    closed, pieces, moment_exact, default_nodes; methods density, log_density, rule, piece_rule, describe, sample.
    """

    moment_exact = None
    pieces = True

    def __init__(self, logq, low, high, *, location=None, scale=None, normalize=True, what="density"):
        self.logq = logq
        self.low, self.high = float(low), float(high)
        self.closed = (math.isfinite(self.low), math.isfinite(self.high))
        fl, fh = self.closed
        self.loc = float(location) if location is not None else (self.low if fl else (self.high if fh else 0.0))
        self.scale = float(scale) if scale is not None else 1.0
        self.what = what
        self.logZ = 0.0
        self.default_nodes = _N0
        self.norm_status, self.norm_error, self.norm_detail = "declared", None, "declared by the user"
        if normalize:
            self._normalise()

    def __getstate__(self):
        return dict(self.__dict__)

    def __setstate__(self, state):
        self.__dict__.update(state)

    # --- quadrature ---------------------------------------------------------------------------------------------
    def _nodes(self, l, h, n):
        loc = self.loc if not (math.isfinite(l) or math.isfinite(h)) else 0.0
        return _de(l, h, n, loc, self.scale)

    def _logq(self, X):
        return _evaluate(self.logq, X)

    def _weights(self, x, w, _outer=None):
        with np.errstate(all="ignore"):
            lq = self._logq(x)
        if np.any(np.isnan(lq) | (lq == np.inf)):
            from .errors import NonFiniteError
            raise NonFiniteError(f"the {self.what} is not finite (or negative) at some nodes of the rule")
        with np.errstate(all="ignore"):
            m = w * np.exp(lq - self.logZ)
        keep = np.isfinite(m) & (m > 0.0)
        # near a finite end, nodes of mass below 2⁻¹⁰⁰ of the largest are dropped: they are as close to the end as
        # e⁻⁶³⁰ of the width, where the derivatives of a density singular there overflow (towards an infinite end,
        # every node is kept: heavy tails need them)
        near = np.zeros(x.shape, dtype=bool)
        half = 0.5 * (self.high - self.low) if all(self.closed) else self.scale
        for e, fin in ((self.low, self.closed[0]), (self.high, self.closed[1])):
            if fin:
                near |= np.abs(x - e) < half
        if np.any(keep):
            keep &= ~(near & (m < _NEGLIGIBLE * float(np.max(m[keep]))))
        x, m = x[keep], m[keep]
        return x, m / math.fsum(m)

    def _normalise(self):
        """Z by doubling n from 64 until the rule and its check (n/2) agree to 1e-12 (at most 1024); the status is
        "checked" if they agree to 1e-10 and the outer tenth of the rule carries at most 1e-12 of the mass."""
        n = _N0
        while True:
            x, w, outer = self._nodes(self.low, self.high, n)
            with np.errstate(all="ignore"):
                lq = self._logq(x)
            if x.size == 0 or not np.all(np.isfinite(lq) | (lq == -np.inf)):
                self.norm_status = "not established"
                self.norm_detail = (f"the {self.what} is negative, not finite or not a number at some nodes of the "
                                    "rule")
                return
            top = float(np.max(lq))
            if not math.isfinite(top):
                self.norm_status = "not established"
                self.norm_detail = (f"the {self.what} vanishes at every node of the rule: its mass is not seen (on an "
                                    "infinite support, give location= and scale=)")
                return
            with np.errstate(all="ignore"):
                m = w * np.exp(lq - top)
            Z = math.fsum(m)
            xh, wh, _ = self._nodes(self.low, self.high, n // 2)
            with np.errstate(all="ignore"):
                mh = wh * np.exp(self._logq(xh) - top)
            Zh = math.fsum(mh[np.isfinite(mh)])
            gap = abs(Z - Zh) / Z if (Z > 0 and math.isfinite(Z)) else math.inf
            if gap <= _NORM_TOL or 2 * n > _NMAX:
                break
            n *= 2
        edge = math.fsum(m[outer]) / Z if (Z > 0 and math.isfinite(Z)) else math.inf
        self.default_nodes = n
        self.norm_error = gap
        if not (Z > 0 and math.isfinite(Z)):
            self.norm_status, self.norm_detail = "not established", f"the {self.what} has no finite positive mass"
            return
        self.logZ = top + math.log(Z)
        # the nodes are rounded to the spacing of the floats near location: a narrow law far from 0 is resolved only
        # to u·|location|/scale in its own unit
        tol = _CHECK_TOL + 16.0 * 2.0 ** -53 * abs(self.loc) / self.scale
        if gap > tol or edge > _EDGE_TOL:
            self.norm_status = "not established"
            self.norm_detail = (f"double exponential rule with {n} intervals: the rule and its check differ by "
                                f"{gap:.3g} relatively and the outer tenth of the rule carries {edge:.3g} of the mass: "
                                "the integral may diverge, or the mass is not where the rule looks (on an infinite "
                                "support, give location= and scale=)")
        else:
            self.norm_status = "checked"
            self.norm_detail = (f"double exponential rule with {n} intervals, checked with {n // 2} (relative gap "
                                f"{gap:.2g}); mass of the outer tenth of the rule {edge:.2g}")

    # --- values -------------------------------------------------------------------------------------------------
    def log_density(self, x):
        X = np.asarray(x, dtype=float)
        v = _evaluate(self.logq, X.reshape(-1)).reshape(X.shape) - self.logZ
        return v if X.ndim else float(v)

    def density(self, x):
        if isinstance(self.logq, LogOf):                  # q itself, divided by Z: no exp(log q) round trip
            X = np.asarray(x, dtype=float)
            v = _evaluate(self.logq.q, X.reshape(-1)).reshape(X.shape)
            v = v if self.logZ == 0.0 else v * math.exp(-self.logZ)
            return v if X.ndim else float(v)
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(x))

    def rule(self, n):
        x, w, _ = self._nodes(self.low, self.high, n)
        return self._weights(x, w)

    def piece_rule(self, breaks, n, wide=False):
        """One double exponential rule per piece between the breaks (a break is an end of its pieces: a kink there
        costs no order); ``n`` is the number of nodes per panel asked by the structures (16, or 8 for the check),
        mapped to default_nodes·n/16 intervals per piece (internal)."""
        k = max(8, self.default_nodes * int(n) // 16)
        pts = [self.low, *breaks, self.high]
        xs, ws = [], []
        for u, v in zip(pts[:-1], pts[1:]):
            x, w, _ = self._nodes(u, v, k)
            xs.append(x)
            ws.append(w)
        return self._weights(np.concatenate(xs), np.concatenate(ws))

    def describe(self, n):
        return f"double exponential rule, {n} intervals"

    # --- draws by inversion -------------------------------------------------------------------------------------
    def _table(self):
        t = getattr(self, "_tab", None)
        if t is not None:
            return t
        x, _ = self.rule(self.default_nodes)
        x = np.unique(x)
        a, b = x[:-1], x[1:]
        F = np.concatenate([[0.0], np.cumsum(self._gl(a, b))])
        t = (x, F / F[-1], F[-1])
        self._tab = t
        return t

    def _gl(self, a, b):
        """∫_a^b p by Gauss–Legendre with 16 nodes, elementwise (internal)."""
        tt, ww = _GL16
        X = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * tt[None, :]
        with np.errstate(all="ignore"):
            P = np.exp(self.log_density(X.reshape(-1))).reshape(X.shape)
        P = np.where(np.isfinite(P), P, 0.0)
        return 0.5 * (b - a) * (P @ ww)

    def sample(self, rng, size):
        x, F, M = self._table()
        u = rng.random(size)
        k = np.clip(np.searchsorted(F, u, side="right") - 1, 0, x.size - 2)
        lo, hi = x[k].copy(), x[k + 1].copy()
        Fa, dF = F[k], F[k + 1] - F[k]
        target = (u - Fa) * M                             # mass to cover inside the bracket (unnormalised table)
        frac = np.where(dF > 0, (u - Fa) / np.where(dF > 0, dF, 1.0), 0.5)
        z = lo + (hi - lo) * np.clip(frac, 0.0, 1.0)
        a0 = lo.copy()
        for _ in range(60):
            G = self._gl(a0, z) - target
            with np.errstate(all="ignore"):
                p = np.exp(self.log_density(z))
            lo = np.where(G < 0, z, lo)
            hi = np.where(G > 0, z, hi)
            with np.errstate(all="ignore"):
                zn = z - G / p
            bad = ~(np.isfinite(zn) & (zn > lo) & (zn < hi))
            zn = np.where(bad, 0.5 * (lo + hi), zn)
            done = (np.abs(G) <= 1e-14 * M + 1e-300) | (hi - lo <= 4e-16 * np.maximum(np.abs(lo), np.abs(hi)))
            z = np.where(done, z, zn)
            if np.all(done):
                break
        return z

    # --- moments (for the flags of a Law) -----------------------------------------------------------------------
    def moments(self):
        x, w = self.rule(self.default_nodes)
        m1 = math.fsum(w * x)
        m2 = math.fsum(w * (x - m1) ** 2)
        return m1, m2, x
