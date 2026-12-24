"""``budget(q)``: the contributions to the error of a quantity, as a table to print (internal)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

from ._core import Quantity, contributions
from .errors import InputError

_NOTE = "an input without a line has no effect at first order, but may act on the bias: Model(order=2, bias_breakdown=True) tells"
_ADVICE = {"QuantityArray": ": take one of its elements, a[0]", "ComplexQuantity": ": take z.real or z.imag"}


class BudgetLine(NamedTuple):
    source: str                         # the group: an independent input, or the group of correlated inputs
    inputs: tuple                       # the names of the inputs of a group declared by correlated or fitted
    std: float | None                   # of the input
    sensitivity: float | None           # ∂q/∂x, with its sign
    contribution: float                 # √ of the part of Γ[q]
    share: float | None                 # of Γ[q], between 0 and 1
    bias: float | None

    def _label(self) -> str:
        names = self.inputs if len(self.inputs) <= 4 else (*self.inputs[:2], "...", self.inputs[-1])
        known = not names or self.source == f"fit({', '.join(self.inputs)})"
        return self.source if known else f"{self.source} ({', '.join(names)})"


@dataclass(frozen=True)
class Budget:
    """The result of :func:`~errorcalculus.budget`."""

    quantity: Quantity
    lines: tuple

    def __str__(self) -> str:
        q = self.quantity
        rows = [("source", "std", "sensitivity", "contribution", "share of variance", "bias")]
        for r in (*self.lines, BudgetLine("total", (), None, None, q.std, 1.0 if q.std else None, q._a)):
            share = "-" if r.share is None else f"{100 * r.share:.1f} %"
            rows.append((r._label(), *("-" if v is None else f"{v:.3g}" for v in r[2:5]), share,
                         "-" if r.bias is None else f"{r.bias:.3g}"))
        rows[-1] = ("total", "", "", *rows[-1][3:])
        if q._a is None:
            rows = [r[:-1] for r in rows]
        w = [max(map(len, column)) for column in zip(*rows)]
        table = ["  ".join([r[0].ljust(w[0]), *(c.rjust(n) for c, n in zip(r[1:], w[1:]))]) for r in rows]
        return "\n".join([f"result: {q:.2u}", *table, *[_NOTE] * bool(q._a and not q._m._bb)])


def budget(q):
    """The uncertainty budget of a quantity: ``print(ec.budget(q))`` gives the result, one line per independent input, in the
    order of the declarations, and the total.

    Each line has the standard deviation of the input, the sensitivity ∂q/∂x, the contribution to the standard deviation of q
    (the product of the two, without its sign) and its share of the error variance Γ[q]. The shares add up to 100 %; the
    contributions add up by their squares. Correlated inputs (``correlated``, ``fitted``) share one line, that of their
    group, without a standard deviation nor a sensitivity. In a second-order model, the last column is the bias, line by line
    if the model was built with ``bias_breakdown=True``; the value of the result is not corrected for it.

    An input whose sensitivity is 0 at this point has no line, though it can act at the second order: see the page
    *Examples: uncertainty budgets*. The numbers are in the attributes ``quantity`` (q itself) and ``lines``; each line has
    ``source``, ``inputs`` (the names of the members of a group), ``std``, ``sensitivity``, ``contribution``, ``share`` (between
    0 and 1) and ``bias``.
    """
    if not isinstance(q, Quantity):
        raise InputError(f"budget expects one quantity, got {type(q).__name__}{_ADVICE.get(type(q).__name__, '')}")
    m, total, sharp = q._m, q.std, q.sharp
    variances = contributions(q)
    biases = contributions(q, kind="bias") if m._bb else {}
    lines = []
    for name, sources in m.groups.items():
        if name not in variances and name not in biases and f"{name}:bias" not in biases:
            continue
        L, part = m.factor(name), variances.get(name, 0.0) ** 0.5
        std = float(L.sum()) if len(L) == 1 else None
        names = m.members[name]
        lines.append(BudgetLine(name, () if names == (name,) else names, std, sharp.get(sources[0], 0.0) / std if std else None, part,
                                (part / total) ** 2 if total else None,
                                biases.get(name, 0.0) + biases.get(f"{name}:bias", 0.0) if m._bb else None))
    return Budget(q, tuple(lines))
