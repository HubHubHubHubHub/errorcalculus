"""Laws with a density in dimension 1 (internal): double exponential quadrature, normalisation, draws by inversion.

A law is given by a function q ≥ 0 on an interval (l, h) (bounds may be infinite), or by log q; it is normalised by
Z = ∫ q. Integrals use the double exponential rules of Takahasi and Mori: tanh-sinh on a bounded interval (the
distance of a node to the nearer end is computed without cancellation, so that a density singular at an end is
integrated), exp-sinh on a half-line, sinh-sinh on ℝ, with the step h = (T₋ + T₊)/n on t ∈ [−T₋, T₊]; the rule with
n/2 (one node out of two) is the check. The number of intervals is doubled from 64 until the normalisation and its
check agree (at most 1024). Nodes where the weight times the density vanishes in floating point are dropped.

Near a finite end e ≠ 0 the floats are spaced by ulp(e): q cannot be evaluated closer to e than that. Below the
distance D = 2²⁰·ulp(e), q is extrapolated as a power of the distance, fitted at D, 4D and 16D (exact for a density
that behaves like a power there, as at the ends of a Beta law); the exponent must exceed −1 (otherwise the density is
not integrable at e), and the change of the exponent between the two fits gives the error. An end with D larger than
2⁻¹⁰ of the width is not resolved in floating point: the normalisation is not established.

``location`` and ``scale`` say where the mass is, on an infinite support (defaults: 0 and 1 on ℝ, the finite end and
1 on a half-line; on a half-line, a location given by the user farther than ``scale`` from the end splits the rule
there); a mass that the rule does not see cannot be normalised. Draws invert the distribution function, computed in
the variable t of the rule (where the integrand is smooth, even at a singular end) by Gauss–Legendre panels.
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
_EXT_ULPS = 2.0 ** 20   # extrapolation below 2²⁰ ulp(e) of a finite end e
_EXT_FRAC = 2.0 ** -10  # ... which must stay below 2⁻¹⁰ of the width
_EXT_MIN = 2.0 ** -800  # below this distance no node falls: no extrapolation (ends at 0)
_MOMENT_TOL = 1e-8      # share of the outer tenth beyond which a moment is not established
_PANEL_TAIL = 1e-10     # mass of an outer panel of the inversion table beyond which the draws are not resolved
_U = 2.0 ** -53
_GL16 = np.polynomial.legendre.leggauss(16)


class _Piece:
    """One double exponential map t ↦ x on (l, h) (internal): ``end_l``, ``end_h`` say whether l, h are ends of
    the law (an inner break is not)."""

    __slots__ = ("l", "h", "loc", "scale", "kind", "tm", "tp", "end_l", "end_h")

    def __init__(self, l, h, loc, scale, end_l=True, end_h=True):
        self.l, self.h, self.loc, self.scale, self.end_l, self.end_h = l, h, loc, scale, end_l, end_h
        fl, fh = math.isfinite(l), math.isfinite(h)
        if fl and fh:
            self.kind, self.tm, self.tp = "b", _T_BOUNDED, _T_BOUNDED
        elif fl or fh:
            self.kind = "l" if fl else "h"
            self.tm, self.tp = (_T_END, _T_INF) if fl else (_T_INF, _T_END)
        else:
            self.kind, self.tm, self.tp = "r", _T_INF, _T_INF

    def grid(self, n):
        step = (self.tm + self.tp) / n
        k = np.arange(-int(round(self.tm / step)), int(round(self.tp / step)) + 1, dtype=float)
        return k * step, step

    def map(self, t):
        """(x, distance to l, distance to h, dx/dt) on an array of t; a distance to an infinite end is inf."""
        t = np.asarray(t, dtype=float)
        inf = np.full(t.shape, math.inf)
        with np.errstate(all="ignore"):
            if self.kind == "b":
                u = 0.5 * math.pi * np.sinh(t)
                L = self.h - self.l
                dl = L / (1.0 + np.exp(-2.0 * u))         # x − l
                dh = L / (1.0 + np.exp(2.0 * u))          # h − x
                x = np.where(u < 0.0, self.l + dl, self.h - dh)
                jac = 0.5 * math.pi * np.cosh(t) * (L / (2.0 * np.cosh(u) ** 2))
            elif self.kind in ("l", "h"):
                e, sgn = (self.l, 1.0) if self.kind == "l" else (self.h, -1.0)
                d = self.scale * np.exp(0.5 * math.pi * np.sinh(sgn * t))
                x = e + sgn * d
                jac = d * 0.5 * math.pi * np.cosh(t)
                dl, dh = (d, inf) if self.kind == "l" else (inf, d)
            else:
                u = 0.5 * math.pi * np.sinh(t)
                x = self.loc + self.scale * np.sinh(u)
                jac = self.scale * np.cosh(u) * 0.5 * math.pi * np.cosh(t)
                dl = dh = inf
        return x, dl, dh, jac

    def outer(self, t):
        """The outer tenth of [−T₋, T₊] on the sides that are ends of the law."""
        return ((t <= -0.9 * self.tm) & self.end_l) | ((t >= 0.9 * self.tp) & self.end_h)


def _de(l, h, n, loc, scale):
    """Nodes and weights (of dx) of the double exponential rule with n intervals on (l, h) (internal)."""
    P = _Piece(l, h, loc, scale)
    t, step = P.grid(n)
    x, _, _, jac = P.map(t)
    w = step * jac
    ok = (x > l) & (x < h) & np.isfinite(w) & (w > 0.0)
    return x[ok], w[ok], P.outer(t)[ok]


def _evaluate(fn, X):
    """fn on an array of floats: one vectorised call, or point by point if it fails or returns another shape."""
    from .errors import InputError
    try:
        with np.errstate(all="ignore"):
            v = np.asarray(fn(X), dtype=float)
    except Exception:   # noqa: BLE001 — a scalar function: called point by point below
        v = None
    if v is None or v.shape != X.shape:
        out = np.empty(X.shape)
        for i, x in enumerate(X.reshape(-1)):
            with np.errstate(all="ignore"):
                r = np.asarray(fn(float(x)), dtype=float)
            if r.size != 1:
                raise InputError(f"the function must return one number per point (got shape {r.shape} at {x!r})")
            out.reshape(-1)[i] = float(r.reshape(-1)[0])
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
                     what="log-density" if log else "density", place=location is not None)
    if normalize and law.norm_status != "checked":
        raise Err(f"normalizable: the density cannot be normalised ({law.norm_detail})")
    return law


class DensityLaw:
    """A law with a density on (l, h), d = 1 (internal; module-level, it pickles when its function does).

    ``logq(X)`` gives log q on an array of floats (q unnormalised). Attributes used by the structures: low, high,
    closed, pieces, moment_exact, default_nodes; methods density, log_density, rule, piece_rule, describe, sample.
    ``place``: on a half-line, split the rule at ``location`` when it is farther than ``scale`` from the end.
    """

    moment_exact = None
    pieces = True

    def __init__(self, logq, low, high, *, location=None, scale=None, normalize=True, what="density", place=False):
        self.logq = logq
        self.low, self.high = float(low), float(high)
        self.closed = (math.isfinite(self.low), math.isfinite(self.high))
        fl, fh = self.closed
        self.loc = float(location) if location is not None else (self.low if fl else (self.high if fh else 0.0))
        self.scale = float(scale) if scale is not None else 1.0
        self.what = what
        self.logZ = 0.0
        self.default_nodes = _N0
        self.split = None
        if place and (fl != fh) and self.low < self.loc < self.high and \
                abs(self.loc - (self.low if fl else self.high)) > self.scale:
            self.split = self.loc
        self.uses_loc = (not fl and not fh) or self.split is not None
        self._ext = (self._end_data(0), self._end_data(1))
        self.norm_status, self.norm_error, self.norm_detail = "declared", None, "declared by the user"
        if normalize:
            self._normalise()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_tab", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)

    # --- pieces and ends ------------------------------------------------------------------------------------------
    def _pieces(self, breaks=()):
        pts = sorted(set([*breaks] + ([self.split] if self.split is not None else [])))
        if not pts:
            return [_Piece(self.low, self.high, self.loc, self.scale)]
        edges = [self.low, *pts, self.high]
        return [_Piece(u, v, self.loc, self.scale, u == self.low, v == self.high) for u, v in zip(edges[:-1], edges[1:])]

    def _end_data(self, k):
        """None (no extrapolation), a string (why the end is not resolved) or (d₁, log q(d₁), β, β′) (internal)."""
        e = (self.low, self.high)[k]
        if not math.isfinite(e):
            return None
        D = _EXT_ULPS * math.ulp(e)
        if D < _EXT_MIN:
            return None
        width = (self.high - self.low) if all(self.closed) else self.scale
        if not D <= _EXT_FRAC * width:
            return (f"the end {e!r} is not resolved in floating point (the floats near it are spaced by {math.ulp(e):.3g}"
                    f" for a width {width:.3g}): shift the variable")
        sgn = 1.0 if k == 0 else -1.0
        xs = np.array([e + sgn * m * D for m in (1.0, 4.0, 16.0)])
        ds = np.abs(xs - e)
        with np.errstate(all="ignore"):
            lq = _evaluate(self.logq, xs)
        if lq[0] == -math.inf:
            return (float(ds[0]), -math.inf, 0.0, 0.0)
        if not np.all(np.isfinite(lq)):
            return f"the {self.what} is not finite and positive near the end {e!r}"
        b1 = float((lq[0] - lq[1]) / math.log(ds[0] / ds[1]))
        b2 = float((lq[1] - lq[2]) / math.log(ds[1] / ds[2]))
        return (float(ds[0]), float(lq[0]), b1, b2)

    def _lq(self, x, dl, dh):
        """log q at x, extrapolated below 2²⁰ ulp of a finite end (dl, dh: exact distances to the ends)."""
        lq = np.full(x.shape, -math.inf)
        ext = np.zeros(x.shape, dtype=bool)
        for data, d in zip(self._ext, (dl, dh)):
            if isinstance(data, tuple):
                m = d < data[0]
                with np.errstate(all="ignore"):
                    lq[m] = data[1] + data[2] * np.log(d[m] / data[0]) if data[1] != -math.inf else -math.inf
                ext |= m
        keep = ~ext
        if np.any(keep):
            with np.errstate(all="ignore"):
                lq[keep] = _evaluate(self.logq, x[keep])
        return lq

    def _law_dist(self, P, x, dl, dh):
        with np.errstate(all="ignore"):
            return (dl if P.end_l else x - self.low), (dh if P.end_h else self.high - x)

    def _extrapolated(self, dlo, dhi):
        m = np.zeros(dlo.shape, dtype=bool)
        for data, d in zip(self._ext, (dlo, dhi)):
            if isinstance(data, tuple):
                m |= d < data[0]
        return m

    def _t_rule(self, pieces, n, inside=False):
        """For all pieces: x, log(q̂·dx/dt·step), outer mask (internal). A node rounded onto an end is kept when q is
        extrapolated there (for the integrals of the law), unless ``inside`` (the rules of the structures, which
        evaluate functions at the nodes)."""
        X, LM, OUT = [], [], []
        for P in pieces:
            t, step = P.grid(n)
            x, dl, dh, jac = P.map(t)
            dlo, dhi = self._law_dist(P, x, dl, dh)
            ok = np.isfinite(jac) & (jac > 0.0) & (dl > 0.0) & (dh > 0.0)
            strict = (x > P.l) & (x < P.h)                  # strictly inside the piece (a break is not a node)
            ok &= strict if inside else (strict | self._extrapolated(dlo, dhi))
            x, dlo, dhi, jac, t = x[ok], dlo[ok], dhi[ok], jac[ok], t[ok]
            lq = self._lq(x, dlo, dhi)
            with np.errstate(all="ignore"):
                LM.append(lq + np.log(step * jac))
            X.append(x)
            OUT.append(P.outer(t))
        return np.concatenate(X), np.concatenate(LM), np.concatenate(OUT)

    # --- quadrature ---------------------------------------------------------------------------------------------
    def _weights(self, x, lm):
        if np.any(np.isnan(lm) | (lm == np.inf)):
            from .errors import NonFiniteError
            raise NonFiniteError(f"the {self.what} is not finite (or negative) at some nodes of the rule")
        with np.errstate(all="ignore"):
            m = np.exp(lm - self.logZ)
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
        "checked" if they agree, with the error of the extrapolation at the ends, to 1e-10 and the outer tenth of the
        rule carries at most 1e-12 of the mass."""
        for data in self._ext:
            if isinstance(data, str):
                self.norm_status, self.norm_detail = "not established", data
                return
        pieces = self._pieces()
        n = _N0
        while True:
            x, lm, outer = self._t_rule(pieces, n)
            if x.size == 0 or not np.all(np.isfinite(lm) | (lm == -np.inf)):
                self.norm_status = "not established"
                self.norm_detail = (f"the {self.what} is negative, not finite or not a number at some nodes of the "
                                    "rule")
                return
            top = float(np.max(lm))
            if not math.isfinite(top):
                self.norm_status = "not established"
                self.norm_detail = (f"the {self.what} vanishes at every node of the rule: its mass is not seen (on an "
                                    "infinite support, give location= and scale=)")
                return
            with np.errstate(all="ignore"):
                m = np.exp(lm - top)
            Z = math.fsum(m)
            _, lmh, _ = self._t_rule(pieces, n // 2)
            with np.errstate(all="ignore"):
                mh = np.exp(lmh - top)
            Zh = math.fsum(mh[np.isfinite(mh)])
            gap = abs(Z - Zh) / Z if (Z > 0 and math.isfinite(Z)) else math.inf
            if gap <= _NORM_TOL or 2 * n > _NMAX:
                break
            n *= 2
        edge = math.fsum(m[outer]) / Z if (Z > 0 and math.isfinite(Z)) else math.inf
        self.default_nodes = n
        if not (Z > 0 and math.isfinite(Z)):
            self.norm_error = gap
            self.norm_status, self.norm_detail = "not established", f"the {self.what} has no finite positive mass"
            return
        ext, why = 0.0, ""
        for e, data in zip((self.low, self.high), self._ext):
            if isinstance(data, tuple) and data[1] != -math.inf:
                d1, lq1, b1, b2 = data
                if not b1 > -1.0 + 1e-6:
                    self.norm_error = gap
                    self.norm_status = "not established"
                    self.norm_detail = (f"the {self.what} behaves like |x − {e!r}|^{b1:.4g} near the end {e!r}: not "
                                        "integrable there (exponent ≤ −1)")
                    return
                with np.errstate(all="ignore"):
                    mass = math.exp(lq1 - top) * d1 / (b1 + 1.0)
                ext += 4.0 * mass * abs(b1 - b2) / Z
                why = f"; extrapolation at the ends {ext:.2g}"
        err = gap + ext
        self.norm_error = err
        self.logZ = top + math.log(Z)
        # the nodes are rounded to the spacing of the floats near location (on ℝ, or at a split): a narrow law far
        # from 0 is resolved only to u·|location|/scale in its own unit
        tol = _CHECK_TOL + (16.0 * _U * abs(self.loc) / self.scale if self.uses_loc else 0.0)
        if err > tol or edge > _EDGE_TOL:
            self.norm_status = "not established"
            self.norm_detail = (f"double exponential rule with {n} intervals: the rule and its check differ by "
                                f"{gap:.3g} relatively{why} and the outer tenth of the rule carries {edge:.3g} of the "
                                "mass: the integral may diverge, or the mass is not where the rule looks (on an "
                                "infinite support, give location= and scale=)")
        else:
            self.norm_status = "checked"
            self.norm_detail = (f"double exponential rule with {n} intervals, checked with {n // 2} (relative gap "
                                f"{gap:.2g}{why}); mass of the outer tenth of the rule {edge:.2g}")

    # --- values -------------------------------------------------------------------------------------------------
    def log_density(self, x):
        X = np.asarray(x, dtype=float)
        v = _evaluate(self.logq, X.reshape(-1)).reshape(X.shape) - self.logZ
        return v if X.ndim else float(v)

    def density(self, x):
        if isinstance(self.logq, LogOf):                  # q itself, divided by Z: no exp(log q) round trip
            X = np.asarray(x, dtype=float)
            v = _evaluate(self.logq.q, X.reshape(-1)).reshape(X.shape)
            if self.logZ != 0.0:
                if abs(self.logZ) < 700.0:
                    v = v * math.exp(-self.logZ)
                else:                                     # 1/Z not representable: 2^k e^r with r small
                    k = int(round(-self.logZ / math.log(2.0)))
                    v = np.ldexp(v * math.exp(-self.logZ - k * math.log(2.0)), k)
            return v if X.ndim else float(v)
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(x))

    def rule(self, n):
        x, lm, _ = self._t_rule(self._pieces(), n, inside=True)
        return self._weights(x, lm)

    def piece_rule(self, breaks, n, wide=False):
        """One double exponential rule per piece between the breaks (a break is an end of its pieces: a kink there
        costs no order); ``n`` is the number of nodes per panel asked by the structures (16, or 8 for the check),
        mapped to default_nodes·n/16 intervals per piece (internal)."""
        k = max(8, self.default_nodes * int(n) // 16)
        x, lm, _ = self._t_rule(self._pieces(breaks), k, inside=True)
        return self._weights(x, lm)

    def describe(self, n):
        return f"double exponential rule, {n} intervals"

    # --- draws by inversion, in the variable t of the rule ------------------------------------------------------------
    def _tmass(self, P, T):
        """The density of the mass in t (q̂ dx/dt / Z) on the piece P at the points T (internal)."""
        x, dl, dh, jac = P.map(T.reshape(-1))
        dlo, dhi = self._law_dist(P, x, dl, dh)
        ok = np.isfinite(jac) & (jac > 0.0) & (dl > 0.0) & (dh > 0.0)
        out = np.zeros(x.shape)
        if np.any(ok):
            lq = self._lq(x[ok], dlo[ok], dhi[ok])
            if np.any(np.isnan(lq) | (lq == np.inf)):
                from .errors import NonFiniteError
                raise NonFiniteError(f"the {self.what} is not finite (or negative) at a point of the inversion table")
            with np.errstate(all="ignore"):
                out[ok] = np.exp(lq - self.logZ) * jac[ok]
        out = np.where(np.isfinite(out), out, 0.0)
        return out.reshape(T.shape)

    def _gl_t(self, P, a, b):
        """∫_a^b of the mass in t, Gauss–Legendre with 16 nodes, elementwise (internal)."""
        tt, ww = _GL16
        T = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * tt[None, :]
        return 0.5 * (b - a) * (self._tmass(P, T) @ ww)

    def _table(self):
        t = getattr(self, "_tab", None)
        if t is not None:
            return t
        from .errors import NonFiniteError
        for data in self._ext:
            if isinstance(data, str):
                raise NonFiniteError(f"draws by inversion are not resolved: {data}")
        pieces = self._pieces()
        idx, A, B, masses, tails = [], [], [], [], []
        for i, P in enumerate(pieces):
            g, _ = P.grid(self.default_nodes)
            a, b = g[:-1], g[1:]
            mp = self._gl_t(P, a, b)
            idx.append(np.full(a.shape, i))
            A.append(a)
            B.append(b)
            masses.append(mp)
            if P.end_l:
                tails.append(float(mp[0]))
            if P.end_h:
                tails.append(float(mp[-1]))
        mass = np.concatenate(masses)
        F = np.concatenate([[0.0], np.cumsum(mass)])
        M = float(F[-1])
        if not (M > 0.0 and math.isfinite(M)):
            raise NonFiniteError("draws by inversion are not resolved: the table has no finite positive mass")
        if max(tails) > _PANEL_TAIL * M:
            raise NonFiniteError(f"draws by inversion are not resolved: an outer panel of the rule carries "
                                 f"{max(tails) / M:.3g} of the mass (the mass beyond the rule is not negligible)")
        t = (pieces, np.concatenate(idx), np.concatenate(A), np.concatenate(B), F, M)
        self._tab = t
        return t

    def sample(self, rng, size):
        pieces, idx, A, B, F, M = self._table()
        u = rng.random(size)
        target = u * M
        k = np.clip(np.searchsorted(F, target, side="right") - 1, 0, A.size - 1)
        z = np.empty(np.shape(u))
        for i, P in enumerate(pieces):
            sel = idx[k] == i
            if not np.any(sel):
                continue
            kk = k[sel]
            a0, lo, hi = A[kk].copy(), A[kk].copy(), B[kk].copy()
            rest = target[sel] - F[kk]                    # mass to cover inside the panel
            dF = F[kk + 1] - F[kk]
            frac = np.where(dF > 0, rest / np.where(dF > 0, dF, 1.0), 0.5)
            t = lo + (hi - lo) * np.clip(frac, 0.0, 1.0)
            for _ in range(80):
                G = self._gl_t(P, a0, t) - rest
                p = self._tmass(P, t)
                lo = np.where(G < 0, t, lo)
                hi = np.where(G > 0, t, hi)
                with np.errstate(all="ignore"):
                    tn = t - G / p
                bad = ~(np.isfinite(tn) & (tn > lo) & (tn < hi))
                tn = np.where(bad, 0.5 * (lo + hi), tn)
                done = (np.abs(G) <= 2.0 * _U * M + 1e-300) | (hi - lo <= 4.0 * _U * np.maximum(1.0, np.abs(t)))
                t = np.where(done, t, tn)
                if np.all(done):
                    break
            x, _, _, _ = P.map(t)
            z[sel] = np.clip(x, np.nextafter(self.low, self.high), np.nextafter(self.high, self.low))
        return z

    # --- moments (for the flags of a Law) -----------------------------------------------------------------------
    def moments(self):
        """(E[X], Var X, nodes): each moment NaN when it is not established (the outer tenth of the rule carries
        more than 1e-8 of E|X| or E[X²], or the rule and its check differ by more than 1e-8)."""
        pieces = self._pieces()
        vals = []
        for n in (self.default_nodes, self.default_nodes // 2):
            x, lm, outer = self._t_rule(pieces, n)
            with np.errstate(all="ignore"):
                m = np.exp(lm - self.logZ)
            ok = np.isfinite(m)
            x, m, outer = x[ok], m[ok], outer[ok]
            m = m / math.fsum(m)
            vals.append((x, m, outer))
        (x, m, outer), (xh, mh, _) = vals
        out = []
        for k in (1, 2):
            a = np.abs(x) ** k
            tot = math.fsum(m * a)
            share = math.fsum((m * a)[outer]) / tot if tot > 0 else 0.0
            v, vh = math.fsum(m * x ** k), math.fsum(mh * xh ** k)
            okk = math.isfinite(tot) and share <= _MOMENT_TOL and abs(v - vh) <= _MOMENT_TOL * max(tot, 1e-300)
            out.append(v if okk else math.nan)
        m1, m2 = out
        var = m2 - m1 * m1 if math.isfinite(m2) and math.isfinite(m1) else math.nan
        if math.isfinite(m1) and math.isfinite(var):
            var = math.fsum(m * (x - m1) ** 2)
        return m1, var, self.rule(self.default_nodes)[0]
