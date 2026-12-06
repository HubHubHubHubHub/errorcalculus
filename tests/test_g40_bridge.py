"""G40 (quadrature): the bridge with layer 1, and the fields of the results.

- ``emergence`` on ``Germ.from_inputs`` recovers ``gamma`` and ``bias`` of the error calculus (within 10 error
  indicators), correlated inputs, input biases, arrays and first-order models included;
- the fields of ``ScaleResult`` are recomputed from ``samples`` and ``weights`` (1e-13);
- ``compare`` is unchanged, bit for bit (references computed by version 0.1.4).
"""

import math
import warnings

import numpy as np
import pytest

import errorcalculus as ec
from errorcalculus import limits as lim


def check_bridge(F, inputs, q):
    r = lim.emergence(F, lim.Germ.from_inputs(inputs), keep_samples=True)
    assert abs(r.gamma - q.gamma) <= 10.0 * r.gamma_error + 1e-15 * abs(q.gamma), (r.gamma, q.gamma, r.gamma_error)
    assert abs(r.bias - q.bias) <= 10.0 * r.bias_error + 1e-15 * abs(q.bias), (r.bias, q.bias, r.bias_error)
    assert r.value == q.value
    return r


def test_scalar_inputs_with_biases():
    m = ec.Model(order=2)
    a = m.input(1.2, std=0.1, bias=0.01, name="a")
    b = m.input(0.7, std=0.2, bias=-0.02, name="b")
    F = lambda u, v: ec.exp(u) * ec.sin(v) + u * v * v  # noqa: E731
    r = check_bridge(F, [a, b], F(a, b))
    assert r.gamma_error < 1e-9 and r.bias_error < 1e-9


def test_correlated_inputs():
    m = ec.Model(order=2)
    x, y, z = m.correlated([0.5, -1.0, 2.0], cov=[[0.04, 0.01, 0.0], [0.01, 0.09, -0.02], [0.0, -0.02, 0.16]],
                           bias=[0.0, 0.05, -0.01], names=["x", "y", "z"])
    F = lambda u, v, w: ec.log(w) * u + ec.atan(v * u) / (1.0 + w * w)  # noqa: E731
    check_bridge(F, [x, y, z], F(x, y, z))


def test_an_input_used_twice_and_an_array_argument():
    m = ec.Model(order=2)
    v = m.input_array([0.3, 0.6, -0.2], std=[0.05, 0.1, 0.02], bias=[0.001, 0.0, -0.002], name="v")
    c = m.input(1.5, std=0.1, name="c", bias=0.0)
    F = lambda arr, k: ec.exp(k * arr[0]) + arr[1] * arr[2] * k + ec.sin(arr[1])  # noqa: E731
    r = check_bridge(F, [v, c], F(v, c))
    assert r.results[0].samples.size == 17 ** 4        # 4 sources: 17 nodes per coordinate, at most 10⁵ in all


def test_first_order_model():
    """At order 1 the input biases are not declared (b = 0): the bias of emergence is the curvature ½ tr(∇²F C)."""
    m = ec.Model(order=1)
    a = m.input(0.4, std=0.2, name="a")
    b = m.input(1.1, std=0.1, name="b")
    F = lambda u, v: ec.exp(u * v)  # noqa: E731
    r = lim.emergence(F, lim.Germ.from_inputs([a, b]), keep_samples=True)
    q2 = ec.Model(order=2)
    a2 = q2.input(0.4, std=0.2, name="a", bias=0.0)
    b2 = q2.input(1.1, std=0.1, name="b", bias=0.0)
    ref = F(a2, b2)
    assert abs(r.gamma - F(a, b).gamma) <= 10 * r.gamma_error
    assert abs(r.bias - ref.bias) <= 10 * r.bias_error
    assert any("first-order model" in n for n in r.notes)


def test_inputs_without_error_source():
    """Inputs of zero error: the germ has no noise; Γ = 0 and A = ∇F·b, the shift by s·b."""
    m = ec.Model(order=2)
    a = m.input(0.5, std=0.0, bias=0.1, name="a")
    germ = lim.Germ.from_inputs([a])
    assert germ.noise is None
    r = lim.emergence(lambda u: u * u, germ)
    assert r.gamma == pytest.approx(0.0, abs=1e-15)
    assert r.bias == pytest.approx(0.1, abs=1e-12)        # ∇F·b = 2·0.5·0.1


def test_function_of_errorcalculus_on_numbers():
    """The same F, written with the functions of errorcalculus, runs on the perturbed numbers and on the quantities."""
    m = ec.Model(order=2)
    a = m.input(2.0, std=0.3, bias=0.0, name="a")
    F = lambda u: ec.sqrt(u) * ec.log1p(u)  # noqa: E731
    check_bridge(F, [a], F(a))


def test_at_is_refused_with_inputs():
    m = ec.Model(order=2)
    a = m.input(2.0, std=0.3, name="a")
    with pytest.raises(ec.InputError, match="do not give at"):
        lim.emergence(lambda u: u, lim.Germ.from_inputs([a]), at=2.0)


@pytest.mark.parametrize("make", [lambda: lim.additive(std=0.4, bias=0.1), lambda: lim.mehler(),
                                  lambda: lim.additive(std=1.0, noise=lim.Law.exponential()),
                                  lambda: lim.additive(sharp=[[0.2, 0.1]])])
def test_fields_recomputed_from_samples_and_weights(make):
    f, x0 = np.sin, 0.8
    r = lim.emergence(f, make(), at=x0, keep_samples=True)
    F0 = r.value
    for res in r.results:
        Fv, w, s = res.samples, res.weights, res.scale
        D = Fv - F0
        assert math.fsum(w) == pytest.approx(1.0, abs=1e-14)
        scale = np.max(np.abs(Fv)) / s
        assert res.bias_rate == pytest.approx(math.fsum(w * D) / s, abs=1e-13 * scale)
        assert res.second_moment_rate == pytest.approx(math.fsum(w * D * D) / s, abs=1e-13 * scale * scale * s)
        mean = math.fsum(w * Fv)
        assert res.variance_rate == pytest.approx(math.fsum(w * (Fv - mean) ** 2) / s, abs=1e-13 * scale * scale * s)
        assert res.fourth_rate == pytest.approx(math.fsum(w * D**4) / s, abs=1e-13 * scale**4 * s**3)
        assert res.square_bias_rate == pytest.approx((math.fsum(w * Fv * Fv) - F0 * F0) / s,
                                                     abs=1e-13 * scale * scale * s)
        assert res.bias_rate_stderr is None and res.second_moment_rate_stderr is None
        assert res.noise is None and res.plus is None and res.minus is None and res.reference is None


def test_keep_samples_false():
    r = lim.emergence(np.sin, lim.additive(std=1.0), at=0.2, keep_samples=False)
    assert all(res.samples is None and res.weights is None for res in r.results)


# compare_methods at scale 1e-3, 4 000 samples, seed 12345, computed by version 0.1.4 (fields: value, variance, bias,
# gamma_estimate, bias_estimate, variance_stderr, bias_stderr). Rational F only (no libm), sources on separate inputs.
REFERENCES = {
    'rational/calculus': ('-0x1.4f9c18f9c18fap-2', '0x1.542014e2c3128p-13', '-0x1.0b06dc455696ap-15',
                          '0x1.4c27546572801p-3', '-0x1.04c4b31bb68f1p-5', None, None),
    'rational/sigma_points': ('-0x1.4f9c18f9c18fap-2', '0x1.5428c2388bfb8p-13', '-0x1.0b0a3ea4d2000p-15',
                              '0x1.4c2fcdab38b3ap-3', '-0x1.04c8012cf5140p-5', None, None),
    'rational/taylor2': ('-0x1.4f9c18f9c18fap-2', '0x1.542c33f3dc4bdp-13', '-0x1.0b0a3cc05830fp-15',
                         '0x1.4c332abc25220p-3', '-0x1.04c7ff53d61fdp-5', None, None),
    'first_order/calculus': ('0x1.5000000000000p+3', '0x1.5333333333333p-5', None, '0x1.4b40000000000p+5', None,
                             None, None),
    'first_order/sigma_points': ('0x1.5000000000000p+3', '0x1.5334741b05460p-5', '0x1.580ecf99b8000p-11',
                                 '0x1.4b41396263266p+5', '0x1.4ffe76bc1db00p-1', None, None),
    'first_order/taylor2': ('0x1.5000000000000p+3', '0x1.5335992428d43p-5', '0x1.5810624dd2f1bp-11',
                            '0x1.4b42578d4fdf3p+5', '0x1.5000000000000p-1', None, None),
}
FIELDS = ("value", "variance", "bias", "gamma_estimate", "bias_estimate", "variance_stderr", "bias_stderr")


def test_compare_unchanged_bit_for_bit():
    m = ec.Model(order=2)
    a = m.input(1.25, std=0.125, bias=0.0625, name="a")
    b = m.input(-0.75, std=0.25, bias=-0.03125, name="b")
    m1 = ec.Model(order=1)
    c = m1.input(2.0, std=0.5, name="c")
    d = m1.input(3.0, std=0.25, name="d")
    cases = {"rational": ((lambda u, v: u * v + u * u / (2.0 + v * v)), [a, b]),
             "first_order": ((lambda u, v: u * u * v - v / u), [c, d])}
    for name, (f, inputs) in cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = ec.compare_methods(f, inputs, methods=("calculus", "sigma_points", "taylor2"), scale=1e-3)
        for meth, res in r.results.items():
            got = tuple(None if getattr(res, k) is None else float(getattr(res, k)).hex() for k in FIELDS)
            assert got == REFERENCES[f"{name}/{meth}"], (name, meth)
