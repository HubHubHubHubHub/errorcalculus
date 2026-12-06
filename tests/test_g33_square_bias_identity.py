"""G33 (quadrature): "the bias of the square contains the variance". At every finite scale,
square_bias_rate − 2·F(x)·bias_rate == second_moment_rate, since F̃² − F² − 2F(F̃ − F) = (F̃ − F)²: an algebraic
identity, hence a check of the code. Tolerance 1e-12 of F²/s (the scale of the differences of F²)."""

import warnings

import numpy as np
import pytest

from errorcalculus import limits as lim

GERMS = {
    "normal": lambda: lim.additive(std=0.7, bias=0.2),
    "uniform": lambda: lim.additive(std=1.3, noise=lim.Law.uniform()),
    "exponential": lambda: lim.additive(std=0.5, noise=lim.Law.exponential()),
    "signs": lambda: lim.additive(std=1.0, noise=lim.Law.signs()),
    "discrete": lambda: lim.additive(std=1.0, noise=lim.Law.discrete([-2.0, 0.5], weights=[0.2, 0.8])),
    "mehler": lambda: lim.mehler(mean=0.5, std=2.0),
    "without noise": lambda: lim.Germ(lambda x, s: x + s * np.cos(x), noise=None, expansion="scale"),
}
FUNCS = [(np.sin, 0.4), (np.exp, -1.2), (lambda t: 1.0 / (2.0 + t), 0.3), (np.tanh, 2.5)]


@pytest.mark.parametrize("germ_name", list(GERMS))
@pytest.mark.parametrize("case", range(len(FUNCS)))
def test_identity_at_every_scale(germ_name, case):
    f, x0 = FUNCS[case]
    with warnings.catch_warnings():
        # large scales on purpose (up to 0.1): the quadrature may warn (the pole of 1/(2 + t) within reach of the
        # Mehler nodes); the identity holds whatever the accuracy of the quadrature
        warnings.simplefilter("ignore", lim.LimitWarning)
        r = lim.emergence(f, GERMS[germ_name](), at=x0, scales=[0.1, 0.01, 0.001, 1e-4], keep_samples=True)
    for res in r.results:
        scale_F2 = max(np.max(res.samples ** 2), r.value**2) / res.scale
        gap = res.square_bias_rate - 2.0 * r.value * res.bias_rate - res.second_moment_rate
        assert abs(gap) <= 1e-12 * scale_F2, (germ_name, case, res.scale, gap)


def test_identity_in_two_dimensions():
    L = np.array([[0.2, 0.0, 0.1], [0.1, 0.3, -0.2]])
    r = lim.emergence(lambda X: np.exp(X[0]) * np.cos(X[1]), lim.additive(sharp=L), at=[0.1, 0.6], keep_samples=True)
    for res in r.results:
        gap = res.square_bias_rate - 2.0 * r.value * res.bias_rate - res.second_moment_rate
        assert abs(gap) <= 1e-12 * np.max(res.samples ** 2) / res.scale
