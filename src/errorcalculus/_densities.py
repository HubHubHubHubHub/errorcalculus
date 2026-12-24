"""Laws with a density in dimension 1 (internal): double exponential quadrature, normalisation, draws by inversion.

A law is given by a function q ≥ 0 on an interval (l, h) (bounds may be infinite), or by log q; it is normalised by
Z = ∫ q. Integrals use the double exponential rules of Takahasi and Mori: tanh-sinh on a bounded interval (the
distance of a node to the nearer end is computed without cancellation, so that a density singular at an end is
integrated), exp-sinh on a half-line, sinh-sinh on ℝ, with the step h = (T₋ + T₊)/n on t ∈ [−T₋, T₊]; the rule with
n/2 (one node out of two) is the check. The number of intervals is doubled from 64 until the normalisation and its
check agree (at most 1024). Nodes where the weight times the density vanishes in floating point are dropped.

Near a finite end e ≠ 0 the floats are spaced by ulp(e): a node closer to e than D = 2²⁰·ulp(e) is rounded by a
relative amount of its distance to e that is no longer small. There q is read at the rounded node x and corrected for
the rounding by (d/|x − e|)^β, d the exact distance of the node, β the exponent of q as a power of the distance,
fitted at D, 4D and 16D; only a node rounded onto e itself takes the fitted power. The fit must be validated: the two
exponents agree to 1e-3, and q, evaluated at points of the band whose distance to e is exact (D/4, D/16, … down to a
few ulp, and the first 8 floats inside e), agrees with it once each deviation is weighted by the share of the band's
mass at its distance, (d/D)^(β+1), to 1e-6. A validated exponent ≤ −1 means that the density is not integrable at e.
Below half a float of e (below the smallest positive float at e = 0), nothing can be read: the density is assumed to
keep there the power it shows above (a divergence that starts below the floats cannot be seen); the error of the
normalisation counts the mass there times the largest deviation from the fitted power read in the band and at the
first floats, and at e = 0 the whole mass below the smallest float (no node can carry it). An end with D larger than
2⁻¹⁰ of the width is not resolved in floating point.

``location`` and ``scale`` say where the mass is, on an infinite support (defaults: 0 and 1 on ℝ, the finite end and
1 on a half-line; on a half-line, a location given by the user farther than ``scale`` from the end splits the rule
there, and farther than 40 ``scale`` centres a sinh-sinh rule there, whose nodes beyond the end are dropped, unless
the mass reaches the end, when the split is used); a mass that the rule does not see cannot be normalised, and a mass
narrower than the floats near its location resolve (16 u |location|/scale > 1e-8) is not established. Draws invert the
distribution function, computed in the variable t of the rule (where the integrand is smooth, even at a singular end)
by Gauss–Legendre panels, each checked against its two halves above the rounding of its nodes; beyond the rule, near
a finite end, the mass is that of the power of the distance that q shows at the last nodes, checked against q at e⁻⁸,
e⁻³² and e⁻⁶⁴ of the distance of the last node (to 1e-10 relatively, else the draws are refused) when a draw can fall
there (a mass beyond 2⁻⁵³ of the total: u is a multiple of 2⁻⁵³), and a u that falls
there is inverted by that power (relatively as far as q keeps that power: the check moves the limit, it does not
prove an asymptotic, and a density that departs from its power deeper still is not seen); within the rule, the
distribution function of
the draws is accurate in absolute value only (to 1e-13 of the mass at worst, by the check of the panels; a few 1e-16
in the cases measured), so a small u inside the rule is not inverted relatively. The total must be 1 to 1e-8, and the
mass that no float near an end can represent (within half a float of it) must stay below 1e-6: it bounds the error of
the distribution function of the draws there.
"""

from __future__ import annotations

import math

import numpy as np

from ._real import has_complex as _has_complex, refuse_complex as _no_complex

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
_FIT_TOL = 1e-6        # agreement of q with the fitted power inside the band, weighted by the share of mass
_FIRST_FLOATS = 8       # the first floats inside an extrapolated end, read against the fitted power as well
_TAIL_DEPTHS = (8.0, 32.0, 64.0)   # beyond the rule, the power of the draws is checked at d₀e⁻⁸, d₀e⁻³², d₀e⁻⁶⁴
_TAIL_FIT = 1e-10       # relative deviation of q from that power beyond which the draws are refused
_RES_MAX = 1e-8         # resolution 16 u |location| / scale beyond which the mass is not resolved
_TAB_TOL = 1e-13        # agreement of the panels of the inversion table with their two halves (relative to the mass)
_MASS_TOL = 1e-8        # agreement of the mass of the table with 1
_LOST_TOL = 1e-6        # mass within half a float of an end (no draw can represent it) beyond which draws are refused
_MOMENT_TOL = 1e-8      # share of the outer tenth beyond which a moment is not established
_PANEL_TAIL = 1e-10     # mass of an outer panel of the inversion table beyond which the draws are not resolved
_CENTER = 40.0          # distances (in scales) of location to the end of a half-line beyond which the rule is centred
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
    r, complex_ = None, False
    try:
        with np.errstate(all="ignore"):
            r = fn(X.copy("K"))                         # a copy: fn may write in its argument
            complex_ = _has_complex(r)
            v = None if complex_ else np.asarray(r, dtype=float).copy("K")  # a copy: the same array may come back
    except Warning:
        raise
    except Exception:   # noqa: BLE001 — a scalar function: called point by point below
        v = None
    if complex_:                                      # outside the block, which would swallow the refusal
        _no_complex(r, "the function")
    if v is None or v.shape != X.shape:
        out = np.empty(X.shape)
        for i, x in enumerate(X.reshape(-1)):
            r = _no_complex(fn(float(x)), "the function")
            try:
                with np.errstate(all="ignore"):
                    r = np.asarray(r, dtype=float)
            except OverflowError:                         # a Python integer beyond the floats: infinite
                r = np.array(math.inf)
            except (TypeError, ValueError) as exc:
                raise InputError(f"the function must return one number per point (got {type(r).__name__} at "
                                 f"{x!r})") from exc
            if r.size != 1:
                raise InputError(f"the function must return one number per point (got shape {r.shape} at {x!r})")
            out.reshape(-1)[i] = float(r.reshape(-1)[0])
        v = out
    return v


def _log_half_float(e, sgn=None):
    """log of half the spacing of the floats at e towards the inside (the spacing itself at e = 0, where its half is
    0) (internal)."""
    if sgn is None:
        sgn = 1.0
    sp = abs(float(np.nextafter(e, sgn * math.inf)) - e)
    return math.log(sp) - (0.0 if e == 0.0 else math.log(2.0))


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
    if isinstance(support, (list, tuple, np.ndarray)):
        _no_complex(support, "support")
    try:
        l, h = (float(_no_complex(v, "support", TypeError)) for v in support)
    except OverflowError as exc:
        raise InputError("support must be a pair (low, high) of floats (a bound is beyond the floats: give inf)") from exc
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
    def fin(v):
        try:
            return math.isfinite(float(v))
        except OverflowError:
            return False

    if location is not None:
        if isinstance(location, bool) or not isinstance(location, (int, float, np.floating, np.integer)) or \
                not fin(location):
            raise InputError("location must be a finite number")
    if scale is not None:
        if isinstance(scale, bool) or not isinstance(scale, (int, float, np.floating, np.integer)) or \
                not (fin(scale) and float(scale) > 0.0):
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
    ``place``: on a half-line, split the rule at ``location`` when it is farther than ``scale`` from the end, and
    centre a sinh-sinh rule there when it is farther than 40 ``scale`` (the split again if the mass reaches the end).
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
        far = (abs(self.loc - (self.low if fl else self.high)) / self.scale
               if place and (fl != fh) and self.low < self.loc < self.high else 0.0)
        self.center = far > _CENTER and normalize        # declared: no fallback is computed, the split is kept
        self.split = self.loc if far > 1.0 and not self.center else None
        self.uses_loc = (not fl and not fh) or far > 1.0
        self._ext = (self._end_data(0), self._end_data(1))
        self.norm_status, self.norm_error, self.norm_detail = "declared", None, "declared by the user"
        if normalize:
            self._normalise()

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_tab", None)
        return state

    def __setstate__(self, state):
        state.setdefault("split", None)
        state.setdefault("center", False)
        state["_ext"] = tuple(d + (0.0,) if isinstance(d, tuple) and len(d) == 4 else d for d in state.get("_ext", ()))
        self.__dict__.update(state)

    # --- pieces and ends ------------------------------------------------------------------------------------------
    def _pieces(self, breaks=()):
        pts = sorted(set([*breaks] + ([self.split] if self.split is not None else [])))
        if not pts:
            if self.center:
                return [_Piece(-math.inf, math.inf, self.loc, self.scale)]
            return [_Piece(self.low, self.high, self.loc, self.scale)]
        edges = [self.low, *pts, self.high]
        return [_Piece(u, v, self.loc, self.scale, u == self.low, v == self.high) for u, v in zip(edges[:-1], edges[1:])]

    def _end_data(self, k):
        """None (no extrapolation), a string (why the end is not resolved) or (d₁, log q(d₁), β, β′, δ), δ the
        relative deviation of q from the fitted power at the innermost probe (internal)."""
        e = (self.low, self.high)[k]
        if not math.isfinite(e):
            return None
        if self.center:
            return None                                   # the centred rule has no node near the end
        D = _EXT_ULPS * math.ulp(e)
        P = self._pieces()[0 if k == 0 else -1]
        _, dl, dh, _ = P.map(np.array([-P.tm if k == 0 else P.tp]))
        dmin = float((dl if k == 0 else dh)[0])
        if not D > dmin:
            return None                                   # no node closer to e than D (an end at 0, for instance)
        width = (self.high - self.low) if all(self.closed) else self.scale
        if not D <= _EXT_FRAC * width:
            return (f"the end {e!r} is not resolved in floating point (the floats near it are spaced by {math.ulp(e):.3g}"
                    f" for a width {width:.3g}): shift the variable")
        sgn = 1.0 if k == 0 else -1.0
        ms = [1.0, 4.0, 16.0]
        j = 4.0
        while D / j >= 4.0 * math.ulp(e):
            ms.append(1.0 / j)
            j *= 4.0
        xs = np.array([e + sgn * m * D for m in ms])
        ds = np.abs(xs - e)                               # exact distances (Sterbenz)
        with np.errstate(all="ignore"):
            lq = _evaluate(self.logq, xs)
        bad = (f"the {self.what} does not behave like a power of the distance within {D:.3g} of the end {e!r} (where "
               "the nodes cannot be evaluated exactly): its mass there is not established")
        if lq[0] == -math.inf:
            return (float(ds[0]), -math.inf, 0.0, 0.0, 0.0) if np.all(lq[3:] == -math.inf) else bad
        if not np.all(np.isfinite(lq)):
            return f"the {self.what} is not finite and positive near the end {e!r}"
        b1 = float((lq[0] - lq[1]) / math.log(ds[0] / ds[1]))
        b2 = float((lq[1] - lq[2]) / math.log(ds[1] / ds[2]))
        if not abs(b1 - b2) <= 1e-3 * max(1.0, abs(b1)):
            return bad
        # q read inside the band against the fit, each deviation weighted by the share of the band's mass at its
        # distance, (d/D)^(β+1): a layer is seen, the rounding of q at a few ulp of e (no mass there) is not
        r = ds[3:] / ds[0]
        with np.errstate(all="ignore"):
            dev = np.abs(np.expm1(lq[3:] - (lq[0] + b1 * np.log(r)))) * r ** (b1 + 1.0)
        if not np.all(dev <= _FIT_TOL + 2.0 * abs(b1 - b2)):
            return bad
        with np.errstate(all="ignore"):
            inner = float(np.abs(np.expm1(lq[-1] - (lq[0] + b1 * math.log(r[-1]))))) if r.size else 0.0
        # the first floats inside the end, where the band ends: a layer there (above half a float) is read with the
        # same weighting, and the deviation found there, not only at the last probe, multiplies the mass below
        xf, x = [], e
        for _ in range(_FIRST_FLOATS):
            x = float(np.nextafter(x, math.inf if k == 0 else -math.inf))
            xf.append(x)
        xf = np.array(xf)
        df = np.abs(xf - e)                               # exact (Sterbenz)
        with np.errstate(all="ignore"):
            lqf = _evaluate(self.logq, xf)
            rf = df / ds[0]
            devf = np.abs(np.expm1(lqf - (lq[0] + b1 * np.log(rf))))
        if not np.all(np.isfinite(devf)) or not np.all(devf * rf ** (b1 + 1.0) <= _FIT_TOL + 2.0 * abs(b1 - b2)):
            return bad
        return (float(ds[0]), float(lq[0]), b1, b2, max(inner, float(np.max(devf))))

    def _lq(self, x, dl, dh):
        """log q at the nodes x (dl, dh: their exact distances to the ends). Below 2²⁰ ulp of a finite end e, q is
        read at the rounded node and corrected by (d/|x − e|)^β; a node rounded onto e takes the fitted power."""
        lq = np.full(x.shape, -math.inf)
        fit = np.zeros(x.shape, dtype=bool)
        corr = np.zeros(x.shape)
        for e, data, d in zip((self.low, self.high), self._ext, (dl, dh)):
            if isinstance(data, tuple):
                band = d < data[0]
                with np.errstate(all="ignore"):
                    df = np.abs(x - e)                    # exact (Sterbenz): the distance of the rounded node
                    on = band & ~(df > 0.0)
                    lq[on] = data[1] + data[2] * np.log(d[on] / data[0]) if data[1] != -math.inf else -math.inf
                    rd = band & (df > 0.0)
                    if data[1] != -math.inf:
                        corr[rd] += data[2] * np.log(d[rd] / df[rd])
                fit |= on
        keep = ~fit
        if np.any(keep):
            with np.errstate(all="ignore"):
                lq[keep] = _evaluate(self.logq, x[keep]) + corr[keep]
        return lq

    def _law_dist(self, P, x, dl, dh):
        with np.errstate(all="ignore"):
            return ((dl if (P.end_l and P.l == self.low) else x - self.low),
                    (dh if (P.end_h and P.h == self.high) else self.high - x))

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
            strict = (x > max(P.l, self.low)) & (x < min(P.h, self.high))   # inside the piece and the support
            ok &= strict if inside else (strict | self._extrapolated(dlo, dhi))
            x, dlo, dhi, jac, t = x[ok], dlo[ok], dhi[ok], jac[ok], t[ok]
            lq = self._lq(x, dlo, dhi)
            with np.errstate(all="ignore"):
                LM.append(lq + np.log(step * jac))
            X.append(x)
            OUT.append(P.outer(t))
        return np.concatenate(X), np.concatenate(LM), np.concatenate(OUT)

    # --- quadrature ---------------------------------------------------------------------------------------------
    def _weights(self, x, lm, mass=False):
        """The nodes and their weights, renormalised to 1; with ``mass``, also the mass of the rule before that
        renormalisation (1 for a rule that resolves the law: a rule too coarse for it, whose nodes have lost their
        weight, shows it there and nowhere else) (internal)."""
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
        tot = math.fsum(m)
        return (x, m / tot, tot) if mass else (x, m / tot)

    def _normalise(self):
        """Z by doubling n from 64 until the rule and its check (n/2) agree to 1e-12 (at most 1024); the status is
        "checked" if they agree, with the error of the extrapolation at the ends, to 1e-10 and the outer tenth of the
        rule carries at most 1e-12 of the mass."""
        for data in self._ext:
            if isinstance(data, str):
                self.norm_status, self.norm_detail = "not established", data
                return
        res = 16.0 * _U * abs(self.loc) / self.scale if self.uses_loc else 0.0
        if res > _RES_MAX:
            self.norm_status = "not established"
            self.norm_detail = (f"the mass is narrower than the floats near location resolve (16 u |location|/scale = "
                                f"{res:.3g}): shift the variable")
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
                d1, lq1, b1, b2, inner = data
                if not b1 > -1.0 + 1e-6:
                    self.norm_error = gap
                    self.norm_status = "not established"
                    self.norm_detail = (f"the {self.what} behaves like |x − {e!r}|^{b1:.4g} near the end {e!r}: not "
                                        "integrable there (exponent ≤ −1)")
                    return
                with np.errstate(all="ignore"):
                    mass = float(np.exp(lq1 - top + math.log(d1) - math.log(b1 + 1.0)))
                    sub = float(np.exp(lq1 - top + math.log(d1) - math.log(b1 + 1.0)
                                       + (b1 + 1.0) * (_log_half_float(e, 1.0 if e == self.low else -1.0)
                                                       - math.log(d1))))
                ext += 4.0 * mass * abs(b1 - b2) / Z + inner * sub / Z + (sub / Z if e == 0.0 else 0.0)
                why = f"; extrapolation at the ends {ext:.2g}"
        if self.center:                                   # the centred rule: the mass must not reach the end
            e = self.low if self.closed[0] else self.high
            near = np.argsort(np.abs(x - e))[:2]
            if float(np.max(m[near])) > 1e-14 * Z:        # it does: the rule split at location instead
                self.center, self.split = False, self.loc
                self._ext = (self._end_data(0), self._end_data(1))
                return self._normalise()
        err = gap + ext
        self.norm_error = err + res
        self.logZ = top + math.log(Z)
        # the nodes are rounded to the spacing of the floats near location (on ℝ, or centred on a half-line): a
        # narrow law far from 0 is resolved only to 16 u |location|/scale (at most 1e-8) in its own unit
        tol = _CHECK_TOL + res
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
                else:                                     # 1/Z not representable: mantissas and exponents apart
                    k = int(round(-self.logZ / math.log(2.0)))
                    mant, ex = np.frexp(v)
                    v = np.ldexp(mant * math.exp(-self.logZ - k * math.log(2.0)), ex + k)
            return v if X.ndim else float(v)
        with np.errstate(all="ignore"):
            return np.exp(self.log_density(x))

    def rule(self, n, mass=False):
        x, lm, _ = self._t_rule(self._pieces(), n, inside=True)
        return self._weights(x, lm, mass)

    def piece_rule(self, breaks, n, wide=False, mass=False):
        """One double exponential rule per piece between the breaks (a break is an end of its pieces: a kink there
        costs no order); ``n`` is the number of nodes per panel asked by the structures (16, or 8 for the check),
        mapped to default_nodes·n/16 intervals per piece (internal)."""
        k = max(8, self.default_nodes * int(n) // 16)
        x, lm, _ = self._t_rule(self._pieces(breaks), k, inside=True)
        return self._weights(x, lm, mass)

    def describe(self, n):
        return f"double exponential rule, {n} intervals"

    # --- draws by inversion, in the variable t of the rule ------------------------------------------------------------
    def _tmass(self, P, T):
        """The density of the mass in t (q̂ dx/dt / Z) on the piece P at the points T (internal)."""
        x, dl, dh, jac = P.map(T.reshape(-1))
        dlo, dhi = self._law_dist(P, x, dl, dh)
        ok = np.isfinite(jac) & (jac > 0.0) & (dl > 0.0) & (dh > 0.0)
        ok &= (x > self.low) & (x < self.high) | self._extrapolated(dlo, dhi)
        out = np.zeros(x.shape)
        if np.any(ok):
            lq = self._lq(x[ok], dlo[ok], dhi[ok])
            with np.errstate(all="ignore"):
                lm = lq - self.logZ + np.log(jac[ok])
                out[ok] = np.exp(lm)
            if np.any(np.isnan(lm) | (out[ok] == np.inf)):
                from .errors import NonFiniteError
                raise NonFiniteError(f"the {self.what} is not finite (or negative) at a point of the inversion table")
        return out.reshape(T.shape)

    def _gl_t(self, P, a, b):
        """∫_a^b of the mass in t, Gauss–Legendre with 16 nodes, elementwise (internal)."""
        tt, ww = _GL16
        T = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * tt[None, :]
        return 0.5 * (b - a) * (self._tmass(P, T) @ ww)

    def _noise(self, P, a, b, mp):
        """Rounding floor of each panel mass: q is read at nodes rounded to half a float, which moves log q by its
        slope times that; the slope over the panel is |Δ log q|/|Δx| (at most 1e-5 of the panel) (internal)."""
        tt = np.concatenate([a, b[-1:]])
        x, dl, dh, _ = P.map(tt)
        dlo, dhi = self._law_dist(P, x, dl, dh)
        ok = (dlo > 0.0) & (dhi > 0.0)
        lq = np.full(x.shape, np.nan)
        if np.any(ok):
            lq[ok] = self._lq(x[ok], dlo[ok], dhi[ok])
        with np.errstate(all="ignore"):
            slope = np.abs(np.diff(lq)) / np.abs(np.diff(x))
            sp = np.maximum(np.spacing(np.abs(x[:-1])), np.spacing(np.abs(x[1:])))
            r = 2.0 * slope * sp
        r = np.where(np.isfinite(r), np.minimum(r, 1e-5), 1e-5)
        return mp * r

    def _power_tail(self, P, side, T=None):
        """Beyond the rule at a finite end of the law (side −1: low, +1: high): (mass, d₀, β) with q ≈ q(d₀)(d/d₀)^β
        fitted at the last node and 1/4 inside, mass = q(d₀) d₀/(β + 1); None if the end is infinite or the fit
        fails (internal)."""
        if side < 0 and not (P.end_l and P.l == self.low and self.closed[0]):
            return None
        if side > 0 and not (P.end_h and P.h == self.high and self.closed[1]):
            return None
        if T is None:
            T = -P.tm if side < 0 else P.tp
        x, dl, dh, _ = P.map(np.array([T, T - side * 0.25]))
        dlo, dhi = self._law_dist(P, x, dl, dh)
        d = dlo if side < 0 else dhi
        if not (np.all(d > 0.0) and np.all(np.isfinite(d))):
            return None
        lq = self._lq(x, dlo, dhi)
        if not np.all(np.isfinite(lq)):
            return None
        beta = float((lq[1] - lq[0]) / math.log(d[1] / d[0]))
        if not (math.isfinite(beta) and beta > -1.0):
            return None
        with np.errstate(all="ignore"):
            mass = float(np.exp(lq[0] - self.logZ + math.log(d[0]) - math.log(beta + 1.0)))
        return (mass, float(d[0]), beta) if math.isfinite(mass) else None

    def _check_power_tail(self, e, pw, sgn, data):
        """The power q(d₀)(d/d₀)^β that inverts the draws beyond the rule, read against q at d₀e⁻⁸, d₀e⁻³², d₀e⁻⁶⁴
        (those whose distance is still read exactly, above the band of an end extrapolated by its own fit): a deviation
        beyond 1e-10 refuses the draws (internal). It moves the limit, it does not prove an asymptotic: a density that
        departs from its power still deeper is not seen."""
        from .errors import NonFiniteError
        _, d0, beta = pw
        band = data[0] if isinstance(data, tuple) else 0.0
        x0 = np.array([e + sgn * d0])
        with np.errstate(all="ignore"):
            lq0 = float(_evaluate(self.logq, x0)[0]) if abs(float(x0[0]) - e) == d0 and d0 >= band else None
        if lq0 is None or not math.isfinite(lq0):
            return
        for depth in _TAIL_DEPTHS:
            d = d0 * math.exp(-depth)
            x = e + sgn * d
            dx = abs(x - e)
            if not (dx > 0.0 and dx >= band and math.isfinite(dx)):
                return
            with np.errstate(all="ignore"):
                lq = float(_evaluate(self.logq, np.array([x]))[0])
                dev = abs(math.expm1(lq - (lq0 + beta * math.log(dx / d0))))
            if not dev <= _TAIL_FIT:
                raise NonFiniteError(f"draws by inversion are not resolved: beyond the rule near the end {e!r}, the "
                                     f"{self.what} does not follow the power of the distance (exponent {beta:.4g}) "
                                     f"that inverts the draws there (relative deviation {dev:.3g} at the distance "
                                     f"{dx:.3g}): the power-tail inversion would be wrong for small u")

    def _tail(self, P, side, T=None):
        """The mass beyond T in t (side −1: before T, default −T₋; +1: after T, default T₊), from the decay of the mass
        density in t: with g(s) = ln p(T + side·s), ∫₀^∞ e^g ≈ e^{g(0)}/|g′|·(1 + g″/g′²) (Laplace, second order;
        g′ and g″ by backward differences) (internal)."""
        if T is None:
            T = -P.tm if side < 0 else P.tp
        h = 1e-3
        pp = self._tmass(P, np.array([T, T - side * h, T - 2.0 * side * h]))
        if not np.all(pp > 0.0):
            return 0.0
        g0, g1, g2 = (math.log(v) for v in pp)
        d1 = (3.0 * g0 - 4.0 * g1 + g2) / (2.0 * h)
        d2 = (g0 - 2.0 * g1 + g2) / (h * h)
        if not d1 < 0.0:
            return 0.0
        return float(pp[0] / -d1 * max(0.0, 1.0 + d2 / (d1 * d1)))

    def _table(self):
        t = getattr(self, "_tab", None)
        if t is not None:
            return t
        from .errors import NonFiniteError
        for data in self._ext:
            if isinstance(data, str):
                raise NonFiniteError(f"draws by inversion are not resolved: {data}")
        pieces = self._pieces()
        n = max(self.default_nodes, _N0)
        while True:
            idx, A, B, masses, tails, excess, ends = [], [], [], [], [], 0.0, []
            for i, P in enumerate(pieces):
                g, _ = P.grid(n)
                ends.append((float(g[0]), float(g[-1])))      # the grid, not ±T: the tails start there
                a, b = g[:-1], g[1:]
                mp = self._gl_t(P, a, b)
                mid = 0.5 * (a + b)
                dv = np.abs(mp - self._gl_t(P, a, mid) - self._gl_t(P, mid, b))
                excess += math.fsum(np.maximum(dv - self._noise(P, a, b, mp), 0.0))
                idx.append(np.full(a.shape, i))
                A.append(a)
                B.append(b)
                masses.append(mp)
                if P.end_l:
                    tails.append(float(mp[0]))
                if P.end_h:
                    tails.append(float(mp[-1]))
            mass = np.concatenate(masses)
            pw0 = self._power_tail(pieces[0], -1, ends[0][0])
            pw1 = self._power_tail(pieces[-1], 1, ends[-1][1])
            t0 = pw0[0] if pw0 else (self._tail(pieces[0], -1, ends[0][0]) if pieces[0].end_l else 0.0)
            t1 = pw1[0] if pw1 else (self._tail(pieces[-1], 1, ends[-1][1]) if pieces[-1].end_h else 0.0)
            F = np.concatenate([[t0], t0 + np.cumsum(mass)])
            M = float(F[-1]) + t1
            if not (M > 0.0 and math.isfinite(M)):
                raise NonFiniteError("draws by inversion are not resolved: the table has no finite positive mass")
            if excess <= _TAB_TOL * M:
                break
            if 2 * n > 4 * _NMAX:
                raise NonFiniteError(f"draws by inversion are not resolved: the panels of the distribution function "
                                     f"and their halves differ by {excess / M:.3g} of the mass with {n} intervals")
            n *= 2
        if max(tails) > _PANEL_TAIL * M:
            raise NonFiniteError(f"draws by inversion are not resolved: an outer panel of the rule carries "
                                 f"{max(tails) / M:.3g} of the mass (the mass beyond the rule is not negligible)")
        if not abs(M - 1.0) <= _MASS_TOL:
            from .errors import InputError
            err = InputError if self.norm_status == "declared" else NonFiniteError
            raise err(f"draws by inversion: the {self.what} integrates to {M!r} on the rule, not 1"
                      + (" (it was declared normalised)" if self.norm_status == "declared" else ""))
        for e, data, sgn in ((self.low, self._ext[0], 1.0), (self.high, self._ext[1], -1.0)):
            if isinstance(data, tuple) and data[1] != -math.inf:
                d1, lq1, b1, _, _ = data
                with np.errstate(all="ignore"):
                    lost = float(np.exp(lq1 - self.logZ + math.log(d1) - math.log(b1 + 1.0)
                                        + (b1 + 1.0) * (_log_half_float(e, sgn) - math.log(d1))))
                if not lost <= _LOST_TOL:
                    raise NonFiniteError(f"draws by inversion are not resolved: a mass {lost:.3g} lies within half a "
                                         f"float of the end {e!r}, where no draw can be represented")
        for e, pw, sgn in ((self.low, pw0, 1.0), (self.high, pw1, -1.0)):
            # u is a multiple of 2⁻⁵³: a tail of mass at most 2⁻⁵³ M receives no draw but u = 0, and is not checked
            if pw is not None and pw[0] > _U * M:
                self._check_power_tail(e, pw, sgn, self._ext[0 if sgn > 0 else 1])
        t = (pieces, np.concatenate(idx), np.concatenate(A), np.concatenate(B), F, M, pw0, pw1)
        self._tab = t
        return t

    def sample(self, rng, size):
        pieces, idx, A, B, F, M, pw0, pw1 = self._table()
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
            rest = np.maximum(target[sel] - F[kk], 0.0)   # mass to cover inside the panel
            dF = F[kk + 1] - F[kk]
            frac = np.where(dF > 0, rest / np.where(dF > 0, dF, 1.0), 0.5)
            t = lo + (hi - lo) * np.clip(frac, 0.0, 1.0)
            goal = 8.0 * _U * np.abs(target[sel]) + 1e-300
            act = np.arange(t.size)                       # the draws still iterated (Newton, safeguarded by bisection)
            for _ in range(80):
                G = self._gl_t(P, a0[act], t[act]) - rest[act]
                p = self._tmass(P, t[act])
                ta, la, ha = t[act], lo[act], hi[act]
                la = np.where(G < 0, ta, la)
                ha = np.where(G > 0, ta, ha)
                with np.errstate(all="ignore"):
                    tn = ta - G / p
                bad = ~(np.isfinite(tn) & (tn > la) & (tn < ha))
                tn = np.where(bad, 0.5 * (la + ha), tn)
                done = (np.abs(G) <= goal[act]) | (ha - la <= 4.0 * _U * np.maximum(1.0, np.abs(ta)))
                lo[act], hi[act] = la, ha
                t[act] = np.where(done, ta, tn)
                act = act[~done]
                if act.size == 0:
                    break
            x, _, _, _ = P.map(t)
            z[sel] = x
        # beyond the rule near a finite end: the power tail inverted, mass below d = m₀ (d/d₀)^(β+1)
        with np.errstate(all="ignore"):
            if pw0 is not None:
                lo = target < F[0]
                z[lo] = self.low + pw0[1] * (target[lo] / pw0[0]) ** (1.0 / (pw0[2] + 1.0))
            if pw1 is not None:
                rest = M - target
                hi = rest < M - F[-1]
                z[hi] = self.high - pw1[1] * (rest[hi] / pw1[0]) ** (1.0 / (pw1[2] + 1.0))
        return np.clip(z, np.nextafter(self.low, math.inf), np.nextafter(self.high, -math.inf))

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
