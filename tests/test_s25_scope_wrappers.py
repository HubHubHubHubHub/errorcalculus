"""The package's call of its readings through an object of the user that only looks like a bound method.

A wrapper that forwards ``__func__`` to a reading of the package runs its own code before the reading opens its
block: it must not be taken for the reading (its code would take the mark that keeps the state of the computation,
and a reading of the user would lose its warnings, or change a value chosen on them).
"""

import asyncio
import warnings

import pytest

import errorcalculus as ec
from errorcalculus import _scope
from errorcalculus import limits as lm
from errorcalculus import structures as st


def _corner():
    return st.ErrorStructure.from_density(lambda x: 1 + 0 * x, lambda x: max(x, 0.5), support=(0.0, 1.0))


class _Around:
    """A wrapper of a bound method, with a callback before it delegates (or a fixed answer)."""

    def __init__(self, bound, callback, delegate=True):
        self.bound, self.callback, self.delegate = bound, callback, delegate

    def __getattr__(self, name):
        return getattr(self.bound, name)

    def __call__(self, *a, **k):
        self.callback()
        return self.bound(*a, **k) if self.delegate else [0.5]


def _with_drift(get_drift):
    class Delegate(st.ErrorStructure):
        __slots__ = ()

        @property
        def drift(self):
            return get_drift()

    s = _corner()
    object.__setattr__(s, "__class__", Delegate)
    return s


def _computation(s):
    return lm.emergence(lambda x: x, s.germ(extend=True), at=0.5, nodes=4, scales=[0.01, 0.0025, 0.000625])


def test_a_reading_of_the_user_in_a_wrapper_keeps_its_warnings():
    target, mine = _corner(), _corner()
    seen = []

    def callback():
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", ec.TieWarning)
            mine.drift(at=0.5)
        seen.append(sum(issubclass(w.category, ec.TieWarning) for w in rec))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.TieWarning)     # the wrapper runs as it is: it may report (noise)
        _computation(_with_drift(lambda: _Around(target.drift, callback)))
    assert seen and all(n == 1 for n in seen)
    assert _scope._PASS.get() is False and not _scope.is_quiet()


def test_a_value_chosen_by_the_user_on_a_warning_is_kept():
    target, mine = st.uniform(-1.0, 1.0, gamma=1.0), _corner()

    class Choice(_Around):
        def __call__(self, *a, **k):
            try:
                mine.drift(at=0.5)
            except ec.TieWarning:
                return [3.0]
            return self.bound(*a, **k)

    s = _with_drift(lambda: Choice(target.drift, lambda: None))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.TieWarning)
        assert float(s.drift(at=0.5)[0]) == 3.0
        assert _computation(s).bias == pytest.approx(3.0, abs=1e-9)


def test_a_task_created_in_a_wrapper_does_not_take_the_mark():
    target, mine = _corner(), _corner()
    tasks, marks = [], []

    async def later():
        marks.append(_scope._PASS.get())
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always", ec.TieWarning)
            mine.drift(at=0.5)
        return len(rec)

    s = _with_drift(lambda: _Around(target.drift, lambda: tasks.append(asyncio.ensure_future(later())),
                                    delegate=False))

    async def run():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ec.TieWarning)
            _computation(s)
        return await asyncio.gather(*tasks)

    counts = asyncio.run(run())
    assert counts and all(n == 1 for n in counts) and not any(marks)


def test_a_quiet_integral_in_a_wrapper_stays_quiet():
    target, probe = st.uniform(-1.0, 1.0, gamma=1.0), _corner()
    integrator, neutral = st.ornstein_uhlenbeck(), probe.germ(extend=True)

    def callback():
        integrator.energy(lambda x: x + 0 * neutral.perturb(0.5, 0.0, 0.1), nodes=4)

    class DelegateDensity(st.ErrorStructure):
        __slots__ = ()

        @property
        def density(self):
            return _Around(target.density, callback)

    s = st.uniform(-1.0, 1.0, gamma=1.0)
    object.__setattr__(s, "__class__", DelegateDensity)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.TieWarning)
        st.product(s).density(at=(0.25,))


def test_a_reading_delegated_to_another_structure_is_the_package_s_reading():
    """A property that returns the bound reading of another structure: it is a reading of the package, and it keeps
    the state of the computation, as the reading of an ordinary structure does there."""
    with warnings.catch_warnings(record=True) as plain:
        warnings.simplefilter("always", ec.TieWarning)
        _computation(_corner())
    target = _corner()
    with warnings.catch_warnings(record=True) as delegated:
        warnings.simplefilter("always", ec.TieWarning)
        _computation(_with_drift(lambda: target.drift))
    tie = lambda ws: sum(issubclass(w.category, ec.TieWarning) for w in ws)  # noqa: E731
    assert tie(delegated) == tie(plain)
