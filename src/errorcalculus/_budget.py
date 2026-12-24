"""``budget(q)``: the contributions to the error of a quantity, as a table to print (internal)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ._core import Quantity, contributions
from .errors import InputError


class BudgetLine(NamedTuple):
    source: str                         # the group: an independent input, or the group of correlated inputs
    std: float | None                   # of the input
    sensitivity: float | None           # ∂q/∂x, with its sign
    contribution: float                 # √ of the part of Γ[q]
    share: float | None                 # of Γ[q], between 0 and 1
    bias: float | None


@dataclass(frozen=True)
class Budget:
    """The result of :func:`~errorcalculus.budget`."""

    value: float
    std: float
    bias: float | None
    lines: tuple

    def __str__(self) -> str:
        rows = [("source", "std", "sensitivity", "contribution", "share", "bias")]
        for r in (*self.lines, BudgetLine("total", None, None, self.std, 1.0 if self.std else None, self.bias)):
            share = "-" if r.share is None else f"{100 * r.share:.1f} %"
            rows.append((r.source, *("-" if v is None else f"{v:.3g}" for v in r[1:4]), share,
                         "-" if r.bias is None else f"{r.bias:.3g}"))
        rows[-1] = ("total", "", "", *rows[-1][3:])
        if self.bias is None:
            rows = [r[:-1] for r in rows]
        w = [max(map(len, column)) for column in zip(*rows)]
        return "\n".join("  ".join([r[0].ljust(w[0]), *(c.rjust(n) for c, n in zip(r[1:], w[1:]))]) for r in rows)


def budget(q):
    """The uncertainty budget of a quantity: ``print(ec.budget(q))`` gives one line per independent input, in the order of
    the declarations, and the total.

    Each line has the standard deviation of the input, the sensitivity ∂q/∂x, the contribution to the standard deviation of q
    (the product of the two, without its sign) and its share of the error variance Γ[q]. The shares add up to 100 %; the
    contributions add up by their squares. Correlated inputs (``correlated``, ``fitted``) share one line, that of their
    group, without a standard deviation nor a sensitivity. In a second-order model, the last column is the bias, line by line
    if the model was built with ``bias_breakdown=True``.

    An input whose sensitivity is 0 at this point has no line, though it can act at the second order: see the page
    *Examples: uncertainty budgets*. The numbers are in the attributes ``value``, ``std``, ``bias`` and ``lines``; each line has
    ``source``, ``std``, ``sensitivity``, ``contribution``, ``share`` (between 0 and 1) and ``bias``.
    """
    if not isinstance(q, Quantity):
        raise InputError(f"budget expects one quantity, got {type(q).__name__} (for an array, one of its elements: a[0])")
    m, total, sharp = q._m, q.std, q.sharp
    variances = contributions(q)
    biases = contributions(q, kind="bias") if m._bb else {}
    lines = []
    for name, sources in m.groups.items():
        if name not in variances and name not in biases and f"{name}:bias" not in biases:
            continue
        L, part = m.factor(name), variances.get(name, 0.0) ** 0.5
        std = float(L[0, 0]) if L.shape == (1, 1) else None
        lines.append(BudgetLine(name, std, None if std is None else sharp.get(sources[0], 0.0) / std, part,
                                (part / total) ** 2 if total else None,
                                biases.get(name, 0.0) + biases.get(f"{name}:bias", 0.0) if m._bb else None))
    return Budget(q.value, total, q._a, tuple(lines))
