# Complex quantities

An amplitude, an impedance or a field is a complex number F = U + iV computed from measured, real quantities. Its
error is the pair of the errors of U and V, which are in general correlated. This page shows how the library carries
that pair, what it reads from it, and how the second-order calculus extends to the holomorphic functions. The rules
and the refusals are listed in {doc}`api` (§ Complex quantities).

Every block below runs as written, in order, in one session. A line whose comment begins with `DomainError` raises
this exception on purpose; it is the last line of its block. Every printed value is the one written in its comment, to
twelve significant digits, and the test suite (`tests/test_s38_complex_guide.py`) computes each of them again, without
the library, from the closed form written after the sign =.

## 1. Two readings of the error: G and P

A complex quantity is a pair of real quantities of the same model, which may share their sources. With two unit
sources a and b, of biases 0.5 and −0.25:

```python
import errorcalculus as ec

m = ec.Model(order=2)
a = m.input(0.0, std=1.0, bias=0.5, name="a")
b = m.input(0.0, std=1.0, bias=-0.25, name="b")
F = ec.complex_quantity(1 + 2 * a + b, 2 + a - b)
print(F.value)            # (1+2j)
print(F.hermitian_gamma)  # 7.0 = |2 + i|² + |1 − i|²
print(F.pseudo_gamma)     # (3+2j) = (2 + i)² + (1 − i)²
print(F.bias)             # (0.75+0.75j) = (2 + i)·0.5 + (1 − i)·(−0.25)
```

The sharp of F on a source is a complex number: here 2 + i on a and 1 − i on b (`F.real.sharp` and `F.imag.sharp`
give its two parts; `F.sharp`, `F.gamma` and `F.std` are refused, as ambiguous). The hermitian variance
G = Γ[U] + Γ[V] = Σ|F♯|² is the mean squared modulus of the error. The pseudo-variance
P = Γ[U] − Γ[V] + 2iΓ[U, V] = Σ(F♯)² measures how far the error is from isotropic: P = 0 when U and V have equal
variances and no correlation, |P| = G when the error lies on a line of the plane (|P| ≤ G always). G and P together
give the 2 × 2 covariance of the errors of (U, V), returned by the method `real_cov()`:

```python
C = F.real_cov()
print(C[0, 0])            # 5.0 = (G + Re P)/2
print(C[1, 1])            # 2.0 = (G − Re P)/2
print(C[0, 1])            # 1.0 = Im P/2
```

## 2. Holomorphic functions

For a holomorphic φ (`exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, and the corresponding NumPy
ufuncs), the sharp of φ(F) is φ′(F) times the sharp of F, so that G and P become |φ′|² G and φ′² P. The second-order
bias gains a term in P only: A[φ(F)] = φ′(F) A[F] + ½ φ″(F) P[F]. G does not enter it, and an error with P = 0
gives no curvature term. Here φ′ = φ″ = e^F, and A[F] + ½ P[F] = (0.75 + 0.75i) + (1.5 + i) = 2.25 + 1.75i.

```python
E = ec.exp(F)
print(E.hermitian_gamma)  # 51.72339269251455 = 7e²
print(E.pseudo_gamma)     # (-3.3053159625261976-26.435787047461716j) = e^(2 + 4i) (3 + 2i)
print(E.bias)             # (-6.870731539461263+3.5817773404364193j) = e^(1 + 2i) (2.25 + 1.75i)
```

The logarithm and the square root have a cut on the negative real axis and a singular point at 0. At 0 the logarithm
is not defined and the square root is not differentiable; the calculus refuses a quantity of nominal value 0 that
carries an error:

```python
Z0 = ec.complex_quantity(a, b)       # the nominal value 0, with an error
ec.log(Z0)                           # DomainError: log at 0
```

## 3. A complex input

A complex input is declared by its value, its hermitian variance (`variance=` or `std=`), its pseudo-variance
(mandatory; 0 means equal variances of U and V without correlation) and, at order 2, its bias. Its two parts are the
inputs `z.re` and `z.im` of one group of sources:

```python
Z = m.complex_input(1 + 2j, variance=13.0, pseudo_variance=-5 + 3j, bias=0.5j, name="z")
D = Z.real_cov()
print(D[0, 0])            # 4.0 = (13 − 5)/2
print(D[1, 1])            # 9.0 = (13 + 5)/2
print(D[0, 1])            # 1.5 = 3/2
W = Z * Z
print(W.hermitian_gamma)  # 260.0 = |2z|²·13
print(W.bias)             # (-7+4j) = 2z·0.5i + (−5 + 3i)
```

The bias of Z² is 2z A[Z] + P[Z]: the curvature term ½ φ″ P is P itself, since φ″ = 2. With a pseudo-variance 0,
the same function has no curvature term, whatever the hermitian variance:

```python
K = m.complex_input(1 + 2j, variance=2.0, pseudo_variance=0.0, bias=0.5j, name="k")
print((K * K).hermitian_gamma)  # 40.0 = |2z|²·2
print((K * K).pseudo_gamma)     # 0j = (2z)²·0
print((K * K).bias)             # (-2+1j) = 2z·0.5i
```

## 4. Arrays

`ec.array` builds a `ComplexQuantityArray` from a sequence of complex quantities. Its readings are element by
element, each that of the element alone: `values`, `bias`, `hermitian_gamma`, `pseudo_gamma`. The methods
`hermitian_cov()` and `pseudo_cov()` give the N × N matrices Γ(F_i, F̄_j) = Σ F_i♯ conj(F_j♯) and
Γ(F_i, F_j) = Σ F_i♯ F_j♯ of the flattened array, with G and P on their diagonals:

```python
X = ec.array([F, F * F, ec.exp(F)])
print(X.values[1])                  # (-3+4j) = (1 + 2i)²
print(X.hermitian_gamma[1])         # 140.0 = |2F|² G = 4·5·7
print(X.hermitian_cov()[0, 1])      # (14-28j) = conj(2F) G
print(X.pseudo_cov()[0, 1])         # (-2+16j) = 2F P
```

The covariances of F and F² follow from (F²)♯ = 2F F♯: Σ F♯ conj(2F F♯) = conj(2F) Σ|F♯|² and
Σ F♯ (2F F♯) = 2F Σ(F♯)². Arithmetic and functions on an array are computed element by element by the same calculus,
with broadcasting. The holomorphic functions and `+`, `-`, `*` take a vectorised path when the supports of the
elements have at most 256 sources together, or their sharps are dense, and, for a function, when no element lies on
the real axis or at a pole of `tan` or `tanh`; otherwise they go element by element. On the vectorised path the values
are those of the elements alone, bit for bit, and the sharps and biases agree with them up to roundings ({doc}`api`).

## 5. Comparing methods

`compare_methods` accepts a function of real inputs that returns a complex number when `complex_output=True`.
`sigma_points`, `monte_carlo` and `taylor2` then return the covariance of (U, V), G, P and the bias at the scale s;
`calculus` returns the same (the bias at order 2 only), `gauss` the same without the bias, and `sensitivity` only the
complex gradient ({doc}`comparison`, § Complex output).
For F = t² + it at t = 0, with variance 4 and bias 1, at the scale s = 1/4:

```python
m2 = ec.Model(order=2)
x = m2.input(0.0, variance=4.0, bias=1.0, name="x")
c = ec.compare_methods(lambda t: t * t + 1j * t, [x], methods=("calculus", "sigma_points", "taylor2"),
                       scale=0.25, complex_output=True)
print(c.results["calculus"].hermitian_variance)      # 1.0 = s·4
print(c.results["sigma_points"].hermitian_variance)  # 1.25 = 0.25 + 1
print(c.results["taylor2"].hermitian_variance)       # 3.25 = 2.25 + 1
print(c.results["calculus"].pseudo_variance)         # (-1+0j) = −s·4
print(c.results["sigma_points"].pseudo_variance)     # (-0.75+1j) = 0.25 − 1 + 2i·0.5
print(c.results["taylor2"].pseudo_variance)          # (1.25+1j) = 2.25 − 1 + 2i·0.5
print(c.results["calculus"].bias)                    # (1+0.25j) = s(4 + i)
print(c.results["taylor2"].bias)                     # (1.0625+0.25j) = s(4 + i) + ½ s²·2
```

The three methods agree on the imaginary part t, which is linear. They differ on the real part t², whose variance
at a finite scale comes from the curvature alone (its derivative is 0 at t = 0): the local calculus gives 0, the
sigma points the squared half difference d² = 0.25, and the second-order Taylor moments the exact variance 2.25 of
t² for t normal of mean s·1 and variance s·4. The covariance of U and V is 0 for the calculus and 0.5 for the two
other methods, hence the imaginary part of P. On the bias, the Taylor moments add to s·A the term ½ s² bᵀHb = ½ s²·2
of the input bias b = 1 (H = 2, the second derivative of t²).
