# Examples: carbon dioxide at Mauna Loa

A curve is fitted to 67 annual means, and gives the year when it reaches 450 ppm. Which error bar does this date have? Here, the two
usual ones are 16 and 2.5 times too small, because the residuals of neighbouring years are alike.

Source: NOAA Global Monitoring Laboratory, annual means at Mauna Loa, 1959 to 2025, in ppm (µmol/mol of dry air), file
[co2_annmean_mlo.csv](https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_annmean_mlo.csv) created on 16 December 2026. Its header says that the data
are "made freely available to the public and the scientific community", and asks publications to cite them. The measurements before
May 1974 were obtained by C. D. Keeling, of the Scripps Institution of Oceanography. The last year may still be corrected.

```python
import numpy as np
import errorcalculus as ec

co2 = np.array([
    315.98, 316.91, 317.64, 318.45, 318.99, 319.62, 320.04, 321.37, 322.18, 323.05, 324.62, 325.68,
    326.32, 327.46, 329.68, 330.19, 331.13, 332.03, 333.84, 335.41, 336.83, 338.76, 340.12, 341.48,
    343.15, 344.87, 346.35, 347.61, 349.31, 351.69, 353.20, 354.45, 355.70, 356.54, 357.21, 358.96,
    360.97, 362.74, 363.88, 366.84, 368.54, 369.71, 371.32, 373.45, 375.98, 377.70, 379.98, 382.09,
    384.02, 385.83, 387.64, 390.10, 391.85, 394.06, 396.74, 398.81, 401.01, 404.41, 406.76, 408.72,
    411.65, 414.21, 416.41, 418.53, 421.08, 424.61, 427.35])
year = np.arange(1959, 2026)
u = (year - 1992) / 10                            # centred and scaled, for the accuracy of the fit
```

## From the fit to the date

The curve is a polynomial of degree 2, a u² + b u + c. The file gives a standard deviation of 0.12 ppm for each mean (from the
differences between two laboratories). The date, a root of the polynomial minus 450, is not linear in a, b and c:

```python
def date(a, b, c):
    return 1992 + 10 * (ec.sqrt(b**2 - 4 * a * (c - 450)) - b) / (2 * a)

popt, pcov = np.polyfit(u, co2, 2, w=np.full(67, 1 / 0.12), cov="unscaled")
print(f"{date(*ec.Model(order=1).fitted(popt, pcov)):.2u}")     # 2033.947 ± 0.025
```

A standard deviation of nine days, eight years ahead: too good to be true.

## Look at the residuals

```python
r = co2 - np.polyval(popt, u)                     # residuals, in ppm
s = np.sqrt(np.sum(r**2) / (67 - 3))              # their standard deviation
rho = np.sum(r[1:] * r[:-1]) / np.sum(r**2)       # their autocorrelation, from one year to the next
print(round(s, 2), round((s / 0.12)**2, 1), round(rho, 2))      # 0.76 40.1 0.8
print("".join("+" if x > 0 else "-" for x in r))
```

```text
++++----------+-----++++++++++++++-----+-----------------++-+++++++
```

- **χ²/ν is 40, not 1.** 0.12 ppm is the error of the measurement; the years depart from the curve by 0.76 ppm.
- **The residuals are correlated.** Plot them against time, `plt.plot(year, r)`: they form long waves. Their signs, printed above,
  change 10 times; those of independent residuals would change about 33 times. The autocorrelation says it with one number: for n
  independent residuals, it is within ± 2/√n of 0 in about 95 % of the cases, here ± 0.24. It is 0.80.

The factor χ²/ν corrects the first fault, not the second: it supposes independent errors. The simplest noise with waves has a correlation ρ^k
between two years k years apart. This gives the covariance matrix V of the 67 means, and P V Pᵀ for the coefficients, which are P·y:

```python
X = np.vander(u, 3)
P = np.linalg.pinv(X)                             # P @ y: the coefficients that polyfit gives without weights
gap = abs(year[:, None] - year)

def three_dates(y):
    r = y - X @ (P @ y)
    s2, rho = np.sum(r**2) / (67 - 3), np.sum(r[1:] * r[:-1]) / np.sum(r**2)
    noises = [0.12**2 * np.eye(67), s2 * np.eye(67), s2 * rho**gap]
    return [date(*ec.Model(order=1).fitted(P @ y, P @ V @ P.T)) for V in noises]

given, scaled, correlated = three_dates(co2)
print(f"{given:.2f} | {scaled:.2f} | {correlated:.2f}")     # 2033.95 ± 0.03 | 2033.95 ± 0.16 | 2033.95 ± 0.39
```

The fit is the same, only the error bar changes. (To weight the fit by V too, give `sigma=V` to `curve_fit`.)

## Which bar holds the true value?

A simulation answers, because its true value is known. Take the fitted curve as the truth, add a noise of the third kind, and analyse
each series like the real one. How often is the true date within ± 2 standard deviations?

```python
rng = np.random.default_rng(1)
root = np.linalg.cholesky(s**2 * rho**gap)
hits = np.zeros(3)
for _ in range(1000):                             # a few seconds
    series = X @ popt + root @ rng.standard_normal(67)
    hits += [abs(q.value - given.value) < 2 * q.std for q in three_dates(series)]
print(hits / 1000)                                # [0.104 0.515 0.834]
```

| Error bar | Date | ± 2 standard deviations hold the true date (100 000 series) |
|---|---|---|
| σ = 0.12 ppm, as given | 2033.95 ± 0.03 | 10 % |
| multiplied by √(χ²/ν) | 2033.95 ± 0.16 | 49 % |
| correlated residuals | 2033.95 ± 0.39 | 81 % |

**The third bar is still too short**: 95 % was expected. The fitted curve follows a part of the waves, and the residuals show less
correlation than the noise has: 0.66 on average, for a noise with ρ = 0.80. To hold the true date in 95 % of the cases, take ± 3.2 standard
deviations instead of 2, that is ± 1.3 years; if the noise had ρ = 0.90, ± 4.3. With your data, run this simulation again.

## What no bar contains

These bars suppose that the polynomial is the right curve, and goes on. Another first year, or another degree, can be defended too:

```python
def crossing(first, degree):
    keep = year >= first
    t = 1992 + 10 * (np.poly1d(np.polyfit(u[keep], co2[keep], degree)) - 450).roots
    return min(t[(t.imag == 0) & (t.real > 2025)].real)

print(np.round([crossing(1959, 2), crossing(1989, 2), crossing(1959, 3), crossing(1959, 4)], 1))    # [2033.9 2032.8 2033.2 2031.7]
```

These choices move the date by more than two years, against a standard deviation of 0.39. The date is the **extrapolation of a
polynomial**: the fit does not know what will make the next annual means, and this page is not a forecast. With the result, write the
curve, the years used, and how the error bar was computed.
