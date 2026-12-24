# Lab work

Four classic lab sessions, from the table of readings to the result that is written in the report: a pendulum, the
discharge of a capacitor, the top of a peak, a calibration line. Each section can be read alone. {doc}`getting-started`
presents the library.

## What ± means

`±` is one standard deviation of the error, not an interval that is sure to hold the true value. For normal errors, the
true value is within one standard deviation in 68 % of the cases, and within two in 95 %, if the standard deviation is
known. A standard deviation computed from a few readings is not well known, and the intervals hold less. For the mean of n
readings:

| n | within 1 standard deviation | within 2 | for 95 %, multiply by |
|---|---|---|---|
| 3 | 58 % | 82 % | 4.3 |
| 5 | 63 % | 88 % | 2.8 |
| 10 | 66 % | 92 % | 2.3 |
| known | 68 % | 95 % | 2.0 |

**With 3 to 5 readings, write their number next to the result**, and use the last column for an interval at 95 % (these are the
factors of Student's t, for n − 1 degrees of freedom). Each section below says how often ± 2 standard deviations hold the
true value, as found by repeating the whole experiment by simulation.

## A pendulum: a series of readings, and a budget

Ten oscillations are timed, ten times. The length is read on a ruler, to ± 1 mm: these are limits, and the standard deviation
is 1 mm/√3 ({doc}`examples-metrology` has the table of such conversions). The mean of the ten times has a standard deviation √10 times
smaller than that of one reading:

```python
import numpy as np
import errorcalculus as ec

t10 = np.array([17.97, 18.05, 17.88, 17.93, 18.02, 17.91, 17.99, 17.86, 18.01, 17.96])          # s
m = ec.Model(order=1)
time = m.input(t10.mean(), std=t10.std(ddof=1) / np.sqrt(len(t10)), name="timing")
length = m.input(0.801, std=0.001 / np.sqrt(3), name="ruler")                                   # m
g = 4 * np.pi**2 * length / (time / 10) ** 2
print(f"{g:.3f}")                                 # 9.806 ± 0.023
```

The budget says where the error comes from. `contributions` gives variances: their square roots are in m/s², and their
shares add up to 100 %:

```python
for name, variance in ec.contributions(g).items():
    print(f"{name:<8}{variance ** 0.5:.3f} m/s²{100 * variance / g.gamma:4.0f} %")
```

```text
timing  0.022 m/s²  90 %
ruler   0.007 m/s²  10 %
```

**Result:** g = 9.806 ± 0.023 m/s² (one standard deviation, ten series of readings), in agreement with 9.81 m/s²; timing
more oscillations would help more than a better ruler.

± 2 standard deviations hold the true value in 93 % of the cases. This counts only the errors that were declared. The formula is that
of small swings: swings of 10° on each side lengthen the period by 0.19 %, which lowers g by 0.037 m/s², more than the
standard deviation.

## A capacitor: a fit, then a half-life

A capacitor discharges through a resistor of 100 kΩ ± 1 % (limits). The voltage is read every 5 s, with a standard deviation of 0.05 V
known from the voltmeter. SciPy fits the curve, and `fitted` declares the two parameters with the covariance of their errors:

```py
from scipy.optimize import curve_fit

t = np.arange(0.0, 50.0, 5.0)                                                                   # s
U = np.array([5.97, 4.26, 3.12, 2.20, 1.46, 1.10, 0.75, 0.56, 0.31, 0.29])                      # V

def discharge(t, U0, tau):
    return U0 * np.exp(-t / tau)

m = ec.Model(order=1)
popt, pcov = curve_fit(discharge, t, U, p0=[6, 10], sigma=np.full(10, 0.05), absolute_sigma=True)
U0, tau = m.fitted(popt, pcov, names=["U0", "tau"])
half_life = tau * ec.log(2.0)
C = 1e6 * tau / m.input(100e3, std=1e3 / np.sqrt(3), name="R")
print(f"{half_life:.2f}")                         # 10.18 ± 0.12
print(f"{C:.1f}")                                 # 146.8 ± 2.0
print(round(np.sum(((U - discharge(t, *popt)) / 0.05) ** 2), 1))      # 9.3
```

The last number is χ², to be compared with the number of points minus the number of parameters, 8: the curve and the 0.05 V agree
with the readings.

**Result:** the half-life is 10.18 ± 0.12 s, and C = 146.8 ± 2.0 µF (one standard deviation).

± 2 standard deviations hold the true half-life in 95 % of the cases, because the noise is known. If it is not, call `curve_fit` without
`sigma` and without `absolute_sigma`: the noise is then estimated from the residuals, and the 95 % become 92 % for these ten
points. The other cases, and the other tools, are in {doc}`from-a-fit`. For a value of the curve at another time, write
`U0 * ec.exp(-12 / tau)`: `math.exp` does not take a quantity.

## A peak: its position and its height

An absorbance is read every 2 nm, with a standard deviation of 0.010. The largest reading is at 532 nm. Near the
top the curve is almost flat, and the errors decide which reading is the largest: its position is not that of the peak. Fit a parabola to
the readings around it, with the wavelengths counted from there. The top of a u² + b u + c is at u = −b/(2a), and its height is c − b²/(4a):

```python
x = np.arange(518.0, 548.0, 2.0)                                                                # nm
y = np.array([0.489, 0.587, 0.661, 0.748, 0.819, 0.876, 0.882, 0.912, 0.872, 0.832, 0.775, 0.694, 0.611, 0.511, 0.420])
i = y.argmax()
near = slice(i - 3, i + 4)                        # seven readings
u = x[near] - x[i]
a, b, c = ec.Model(order=1).fitted(*np.polyfit(u, y[near], 2, w=np.full(7, 1 / 0.010), cov="unscaled"), names=["a", "b", "c"])
position, height = x[i] - b / (2 * a), c - b**2 / (4 * a)
print(f"{position:.2f}")                          # 531.27 ± 0.18
print(f"{height:.4f}")                            # 0.8988 ± 0.0057
print(round(a.value / a.std, 1))                  # -10.3
```

**Result:** the peak is at 531.27 ± 0.18 nm, and its absorbance is 0.899 ± 0.006 (one standard deviation).

± 2 standard deviations hold the true position in 95 % of the cases, for a Gaussian peak of this width (28 nm at half its height). Choose the window with care:

- wide enough for the curvature to be seen: a must be negative by at least three of its standard deviations (here, ten), and the
  top must lie in the window;
- narrow enough for the peak to look like a parabola there: here, 12 nm. A window that is too wide flattens the top, and moves
  it if the peak is not symmetrical.

If the shape of the peak is known, fit it to all the readings with `curve_fit`, as for the capacitor: for a Gaussian peak read
from 500 to 560 nm, the standard deviation of the position would be three times smaller.

**Why not `argmax`?** `x[np.argmax(y)]` is one of the abscissae. When the readings move a little, it does not move at all; when they move
more, it jumps to another abscissa. Its derivative is 0 between the jumps, so that `ec.wrap` can only find a standard deviation of 0, which is
wrong: here, the position of the largest reading varies by 1.1 nm from one experiment to the next, against 0.18 nm for the top of the
parabola. The same holds for every result that is a count or a rounded number, such as a width measured in points. The largest
reading has another defect: it is too high on average (see {doc}`concepts`, "The largest of several close values").

## A calibration line, read backwards

Seven standard solutions give a line, absorbance against concentration. The sample is then read three times, and its concentration
is read on the line. The noise is not known: `cov=True` estimates it from the residuals, and so does s, for the readings of the sample.

```python
conc = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0])                                          # mg/L
absorbance = np.array([0.008, 0.148, 0.293, 0.428, 0.576, 0.709, 0.865])
sample = np.array([0.524, 0.525, 0.527])

line, line_cov = np.polyfit(conc, absorbance, 1, cov=True)
s = np.sqrt(np.sum((absorbance - np.polyval(line, conc)) ** 2) / (len(conc) - 2))

m = ec.Model(order=1)
slope, intercept = m.fitted(line, line_cov, names=["slope", "intercept"])
reading = m.input(sample.mean(), std=s / np.sqrt(len(sample)), name="sample")
c0 = (reading - intercept) / slope
print(f"{c0:.3f}")                                # 7.309 ± 0.050
```

This is the usual formula, s/b · √(1/m + 1/n + (y₀ − ȳ)²/(b² Σ(xᵢ − x̄)²)), for m readings of the sample and n standards. The slope and the
intercept must be declared together, by `fitted`: as two independent inputs, they would give ± 0.081 (see {doc}`from-a-fit`).

The standards were all diluted from one stock solution, known to 1 % (one standard deviation). This error is the same for all the points: the
residuals do not show it, and it is an input of its own:

```python
c1 = c0 * m.input(1.0, std=0.01, name="stock")
print(f"{c1:.2f}")                                # 7.31 ± 0.09
for name, variance in ec.contributions(c1).items():
    print(f"{name:<22}{variance ** 0.5:.3f} mg/L{100 * variance / c1.gamma:4.0f} %")
```

```text
fit(slope, intercept) 0.029 mg/L  10 %
sample                0.041 mg/L  22 %
stock                 0.073 mg/L  68 %
```

**Result:** the concentration is 7.31 ± 0.09 mg/L (one standard deviation); a better stock solution would help more than more standards.

For c0, ± 2 standard deviations hold the true value in 90 % of the cases only, since the noise is estimated with 7 − 2 = 5 degrees
of freedom; for 95 %, multiply by 2.6. For c1 they hold it in 95 %, because most of its error comes from the stock solution, whose
standard deviation is known. Read the sample within the range of the standards: nothing here says that the line goes on
beyond it.
