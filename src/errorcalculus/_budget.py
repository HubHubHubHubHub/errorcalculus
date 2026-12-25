"""``budget(q)``: the contributions to the error of a quantity, as a table to print (internal)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

from ._core import Model, Quantity, contributions
from ._intervals import warn_of_student
from .errors import InputError, UnsupportedOperationError

_ADVICE = {"QuantityArray": ": take one of its elements, a[0]", "ComplexQuantity": ": take z.real or z.imag"}


class BudgetLine(NamedTuple):
    """One line of a :class:`Budget`. A field is ``None`` where the line has no such number, printed "-"."""

    group: str                          # an independent input, or a group of correlated inputs: a key of contributions
    inputs: tuple                       # the names of the inputs of a group declared by correlated or fitted
    std: float | None                   # of the input
    sensitivity: float | None           # ∂q/∂x, with its sign
    component: float                    # √ of the part of Γ[q]
    df: float                           # degrees of freedom of the estimate, inf if it is known
    share: float | None                 # of Γ[q], between 0 and 1
    bias: float | None

    def _label(self) -> str:
        names = self.inputs if len(self.inputs) <= 4 else (*self.inputs[:2], "...", self.inputs[-1])
        known = not names or self.group == f"fit({', '.join(self.inputs)})"
        return self.group if known else f"{self.group} ({', '.join(names)})"


@dataclass(frozen=True)
class Budget:
    """The result of :func:`~errorcalculus.budget`: ``quantity``, the quantity itself, and ``lines``, a tuple of
    :class:`BudgetLine`."""

    quantity: Quantity
    lines: tuple

    def __format__(self, spec: str) -> str:
        if spec:
            raise UnsupportedOperationError(f"a format code applies to a quantity, not to a budget: for a budget b, write "
                                            f'f"{{b.quantity:{spec}}}" for the result, and a loop over b.lines for a table with your own '
                                            "columns (group, component, share...)")
        return str(self)

    def __str__(self) -> str:
        q, m = self.quantity, self.quantity._m
        rows = [("input", "std", "sensitivity", "component", "df", "share of variance", "bias")]
        total = BudgetLine("total", (), None, None, q.std, q.df if q._s else None, 1.0 if q.std else None, q._a)
        for r in (*self.lines, total):
            rows.append((r._label(), *("-" if v is None else f"{v:.3g}" for v in r[2:5]), "-" if r.df is None else f"{round(r.df, 1):g}",
                         "-" if r.share is None else f"{100 * r.share:.1f} %", "-" if r.bias is None else f"{r.bias:.3g}"))
        rows[-1] = ("total of the lines" if any(r[0] == "total" for r in rows[:-1]) else "total", "", "", *rows[-1][3:])
        shown = [True] * 4 + [any(r.df < math.inf for r in self.lines), True, m._bb]
        w = [max(map(len, column)) for column in zip(*rows)]
        table = ["  ".join([r[0].ljust(w[0]), *(c.rjust(n) for c, n, s in zip(r[1:], w[1:], shown[1:]) if s)]) for r in rows]
        if not self.lines:
            table = ["no line: no input has an effect on the standard deviation at first order"]
        if q._a and not m._bb and len(self.lines) < len(m._grp_names):    # the model does not keep the origin of the bias
            table.append(f"bias {q._a:.2g}: this table does not say which inputs it comes from, and one without a line here can be among "
                         "them; Model(order=2, bias_breakdown=True) gives it line by line")
        return "\n".join([f"result: {q:.2u}", *table])


def budget(q) -> Budget:
    """The uncertainty budget of a quantity: ``print(ec.budget(q))`` gives the result, one line per independent input, in the
    order of the declarations, and the total.

    Each line has the standard deviation of the input, the sensitivity ∂q/∂x, the component of the standard deviation of q that
    comes from the input (the product of the two, without its sign: uᵢ(y) in the GUM) and its share of the error variance Γ[q].
    The shares add up to 100 %; the components add up by their squares, which are the :func:`contributions`. Correlated inputs
    (``correlated``, ``fitted``) share one line, that of their group, without a standard deviation nor a sensitivity; an input
    declared with a bias alone (``std=0``) has no sensitivity either.

    If one of these inputs was declared with ``df=``, a column gives the degrees of freedom of each (``inf``: the standard deviation
    is known), and the total has the effective number, :attr:`Quantity.df`. Inputs that share one estimate (``input_array`` with one
    ``std``) show the same ``df``, counted once. For an interval, print ``q.interval()``.
    The degrees of freedom of ``std=student(s, df)`` are not counted: they are ``inf`` in this column, with an
    :class:`~errorcalculus.IntervalWarning` if an interval at 95 % is then too narrow by more than 1 %. Without this column, only
    ``q.interval()`` gives the warning.

    In a model built with ``bias_breakdown=True``, the last column is the bias, line by line; the value of the result is not
    corrected for it.

    An input whose sensitivity is 0 at this point has no line, though it can act at the second order: see the page
    *Examples: uncertainty budgets*. The numbers are in the attributes ``quantity`` (q itself) and ``lines``, of
    :class:`BudgetLine`: ``group``, ``inputs`` (the names of the members of a group), ``std``, ``sensitivity``, ``component``,
    ``df``, ``share`` (between 0 and 1) and ``bias``.
    """
    if not isinstance(q, Quantity):
        raise InputError(f"budget expects one quantity, got {type(q).__name__}{_ADVICE.get(type(q).__name__, '')}")
    m, total = q._m, q.std
    variances = contributions(q)
    biases = contributions(q, kind="bias") if m._bb else {}
    lines = []
    for g, (name, names) in enumerate(Model.members.fget(m).items()):          # a subclass can have its own
        if name not in variances and name not in biases and f"{name}:bias" not in biases:
            continue
        L, part = m._grp_factor[g], variances.get(name, 0.0) ** 0.5
        std = float(L.sum()) if len(L) == 1 else None
        slope = q._s.get(m._grp_sources[g][0], 0.0) / std if std else None
        lines.append(BudgetLine(name, () if names == (name,) else names, std, slope, part, m._df.get(g, (g, math.inf))[1],
                                (part / total) ** 2 if total else None,
                                biases.get(name, 0.0) + biases.get(f"{name}:bias", 0.0) if m._bb else None))
    if any(r.df < math.inf for r in lines):                              # the column df is shown
        warn_of_student(q, 0.95)
    return Budget(q, tuple(lines))
