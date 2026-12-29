# Changelog

All notable changes are listed here. The 0.x series has no stable API: a minor version may change names and
signatures, and says so below.

## 0.10.0 — 2026-12-29

### Added

- `Calibration.from_series([U, I])`: the variance of a function over one measurement when each quantity was read separately, a number of times of
  its own. `"direct"` evaluates F at all the combinations of the readings, with no draw and no assumption on their distributions; above 10 000
  evaluations, the check included, it is refused before it starts, and `budget=` accepts more. `"rows"` averages over measurements made up at random, for larger grids;
  `"blocks"` and `"interpolation"` are for normal readings. The result says that the target is one reading of each quantity, not F at the means.

### Changed

- `Calibration(X)` with rows of different lengths is still refused; the message now gives `Calibration.from_series(X)`.
- `Calibration(X)` warns when a quantity does not vary in X, without `shape` or for a single quantity too: its error is then counted as 0, though
  the display may be too coarse to show it. A variation of less than 1e-12 of the value, which may come from rounding errors, gives the warning too; `shape` is then
  not checked for this quantity. The estimates do not change.
- `Model.input_array` warns, with a `UserWarning`, when an array of independent errors takes more than 1 GiB, from 11 586 values on.
- `ec.wrap(f, gradient=g)` accepts a gradient and a second derivative that are numbers when f has one argument; so does `check_derivatives`.
- Messages that say what to write: `limits.emergence` with a function of two arguments, `Germ.from_sampler` and `Law.from_sampler` without `dim=`,
  and the `density` and `log_density` of a structure with the point given by position.

### Documentation

- The API reference lists the names that are kept, with the rule for changing one: at least one minor version with a `DeprecationWarning`.
- *Lab work*, the README and two other pages give `df=` to `fitted` when the noise is estimated from the residuals.

## 0.9.0 — 2026-12-25

### Added

- `errorcalculus.packets` (provisional API): the packet method, for the variance and the bias of F(x + W) when the error W is not small, or when
  F has no derivatives. `packet(F, at=x, cov=C)` evaluates F at pairs x + W and x − W, and splits the variance into an odd part, E[O²], and an
  even part, Var(E), where O and E are half the difference and half the sum of the two values. It gives the bias too, with standard errors for
  the number of pairs used. For |x|² at (√½, 0) with a covariance I, the variance is 6: the first order gives 2, the odd part, and the even part
  is 4. `scan` repeats this for smaller errors, with the same draws, and `from_pairs` takes values computed elsewhere, with F(x) for the bias. A
  random simulator is given as a `limits.RandomFunction`: with `estimand="mean"`, its internal noise is not counted in the variance. A
  non-symmetric distribution is refused, and so is a vectorised simulator whose repeated runs at x show that it uses the same random numbers
  for all its points (they cannot show it if its noise is 0 at x). A function that
  gives two different values at the same point (a random code, a solver with a coarse tolerance) gives a warning, `PacketWarning`, with the size
  of the difference.
- `errorcalculus.calibration` (provisional API): the variance of a function over one measurement, from a few measurements of its input.
  `Calibration(X)` or `Calibration(X, shape=C)`, then `variance(F, method=...)`: `"direct"` (the sample variance), `"pair"`, `"triplet"`,
  `"blocks"` (measurements drawn again given their mean and their estimated covariance), `"interpolation"`, `"simplex"`, `"reflection"` (F
  declared to be a polynomial of degree at most 2), `"control"` and `"gradient"` (F nearly quadratic, with a pilot). The result carries its cost,
  its target and the conditions under which it is unbiased. `options()` lists the methods without evaluating F, and `plan(n, d, ratio=...)`
  gives their exact risks before any measurement, for a reference function. The value is always returned as it is; `CalibrationWarning` says
  what makes it doubtful, such as a negative estimate, or a `shape` that the measurements contradict.
- `errorcalculus.applications.mri` (provisional API): the magnitude of a noisy complex signal, as in the images of magnetic resonance.
  `rice_mean`, `rice_second_moment` and `rice_variance` give the mean, the mean square and the variance of the distribution of Rice;
  `signal_from_mean` finds the signal from the mean of its magnitude; a mean below that of the noise alone is an error, or NaN with
  `below="nan"`. `rice_mean`, `rice_second_moment` and `signal_from_mean` also take quantities and arrays of quantities (an image with an
  uncertain σ), and propagate their errors with their correlations. `fitted_variance` gives the variance that a noise model centred at the mean
  of n scans finds on average for a magnitude, and the true one.
- The help of `Model.input_array` gives the memory taken by an array of n values, 8 n² bytes, and *Getting started* shows two ways to treat a
  large image: one model for each block of pixels, with the sum over the image, or one error that serves for all the pixels.

### Changed

- **`print(q)`, `str(q)` and `f"{q}"` round** to two digits of the standard deviation, as `f"{q:.2u}"`: `2.70 ± 0.15 [bias 0.01]`
  instead of `2.6997176151520064 ± 0.1453842429031768 [bias 0.014038531598790434]`, as announced in 0.8.0. No computation
  changes: `q.value`, `q.std`, `q.bias` and `repr(q)` have every digit, and arrays and `q.summary()` still print every digit. Each part
  of a complex quantity is rounded by its own standard deviation. An input declared with `std=0` and without a bias is written whole.
  - **Programs that store the printed text now lose digits, without a message**: `csv`, `to_csv` of pandas, `np.savetxt` with
    `fmt="%s"`, `json.dumps` with `default=str`, `logging`, and every `str(q)` or `f"{q}"`. Write the numbers `q.value`, `q.std` and
    `q.bias` instead. To keep the former text, character for character: `f"{q.value!r} ± {q.std!r}"` at the first order,
    `f"{q.value!r} ± {q.std!r} [bias {q.bias!r}]"` at the second.
    For a complex quantity, do this for `q.real` and `q.imag`: it has two standard deviations, and no `q.std`.
  - The text can have a power of ten, as `(1.462 ± 0.015)e+05`. A program that needs the numbers reads `q.value` and `q.std`.
  - `Model.input` reads every printed text of a real quantity whose standard deviation is not zero, to about 5 % of the standard deviation. It still refuses
    those of the former kind that have an exponent on one number only, such as `1.23 ± 4e-05`.
- **The symmetry of a covariance is judged on the correlations**, by `Model.correlated`, `limits.fit_order(covariance=)` and the diffusion
  of `BiasOperator`, as `Model.fitted` did already: two opposite correlations may differ by 1e-9, and are then averaged (1e-4 in `fitted`,
  as before, for the rounding errors of a fit). The difference of two opposite covariances was compared with 1e-12 of the largest entry of the matrix.
  - With quantities in very different units, a wrong covariance was accepted without a message, and averaged with its opposite. In
    `[[1e-12, 0.5], [0.05, 1e12]]` the two correlations are 0.5 and 0.05: this matrix is now refused with `CovarianceError`.
  - A right covariance was refused for the rounding errors of its computation, such as that of two predictions of a line fitted on the years
    2000 to 2020: it is now accepted.
  - The predictions of a parabola fitted on these years are still refused in most cases: rounding leaves an asymmetry of up to 1e-5. So can be more
    predictions than parameters: their matrix is singular, and its rounding can make an eigenvalue negative. Declare the parameters with
    `fitted`, and compute the predictions from them.
- A bias equal to half a unit of the last decimal written keeps its digit: `[bias 0.005]` beside `2.70 ± 0.15`, instead of `[bias 0.01]`, as a
  smaller one did already. A text that is read, then written again with the same format code, is now the same: `[bias 0.0005]`, written for a bias
  of 0.00049 with `.3f`, became `[bias 0.001]`.
- The messages of four refusals and warnings. `variance=ec.rectangular(a)` says to write `std=ec.rectangular(a)`; `m.readings` of a generator
  says to write `list(values)`; the warning of a simulated interval advises `student` only for an input declared without a distribution;
  and the last line of a budget is called "total of the lines" when an input is named `total`.

### Removed

- `corrected_value`, the former name of `mean_value` in a summary, as announced in 0.7.0 and 0.8.0: it raises an `AttributeError` that says to
  write `mean_value`, the same number. The summaries pickled by 0.6.0 are still read.

### Documentation

- *The packet method* begins with the bias of an angle of refraction, and *A few measurements* says which method of `calibration` to choose.
- *Bouleau's papers, computed* takes three published statements (a portfolio insensitive to the volatility, the maximum of a random walk, the
  square of a parameter) and compares them with `packets`, for an error of a given size.
- *Published cases, computed again*: five published results computed with `packets` and `calibration`, each with its reference, the printed
  number and the code: GUM H.2, Pennington 1996, JCGM 101 9.4, Clements et al. 2024, and the Ishigami function. The page says where the two
  modules bring nothing.
- *Examples: the magnitude of an MRI signal*: from which signal on the first order is enough, a region corrected for its noise, a noise model
  fitted to a few scans, and the error of a region whose pixels are correlated, from repeated scans.

## 0.8.0 — 2026-12-25

### Added

- `max` and `min` of an array of quantities give a `TieWarning` when another value is so close to the one chosen that the errors move
  the mean of the largest (or smallest) by more than a tenth of its standard deviation. A value further than two standard deviations of the
  difference is not looked at. For 1.00, 1.01 and 0.99 ± 0.2, the bias returned is 0
  and the mean of the largest is 0.16 above 1.01. The message gives the simulation to run. The numbers returned are unchanged; `max` of
  Python, on a list, still warns of equal values only. A program run with `-W error` can now stop there:
  `warnings.filterwarnings("ignore", "(max|min) of close values")` silences this warning alone, and `"once"` shows it once.
- `print(q.summary())` at order 1 says so when the standard deviation is 0 although the inputs have errors: they cancel (x - x), or their
  effect starts beyond the first order (x ** 2 at 0). `ErrorSummary` has a field `first_order_zero` for this.
- `IntervalWarning`: an interval that does not count declared degrees of freedom says so, and says what to declare. The interval of
  a simulation takes a standard deviation given with `df=` as known (88 % instead of 95 % for the mean of 5 readings): read
  `q.interval(0.95)`, or declare `std=ec.student(s, df)`. `q.interval` and `ec.budget` do not count the degrees of freedom of
  `ec.student`: declare `std=s, df=df`. The numbers are unchanged; the notes of the simulation name the inputs. There is no warning when
  the factor k of Student would be larger by less than 1 %: an input of little effect, or a large `df`.
- The two kinds of interval are read in the same way: `low, high = i`, `print(i)`, `f"{i:.3f}"`, `f"{i:.2uL}"`. A simulated interval
  prints as `[9.84, 10.56] (95 %)` and has a field `level`. Its two ends have the same number of decimals and one power of ten,
  `[-0.2, 2.5]e+04 (95 %)`: a small end can be written 0.00, as the value of a quantity can.
- A format code on a `Budget` is refused with what to write (`f"{b.quantity:.2uL}"`, a loop over `b.lines`).
- *Examples: uncertainty budgets* has a section "Which interval", and the gauge block simulated with the distributions of the Supplement.
- Degrees of freedom and coverage intervals. `df=` in `Model.input`, `input_array`, `correlated` and `fitted` gives the
  degrees of freedom of a standard deviation that is itself an estimate; without it, the standard deviation is known, and no
  result changes. `Quantity.df` is the effective number of the GUM (G.4.1), where one declaration counts as one estimate,
  and `q.interval(0.95)` gives a `CoverageInterval`, value ± k·std with the factor k of Student's t:
  `10.20 ± 0.36 (95 %, k = 2.78, df = 4)`. The bias is given beside, neither added nor subtracted. For real scalar
  quantities only.
- `Model.readings(values)` declares the mean of repeated readings, with s/√n and n − 1 degrees of freedom; `resolution=`
  adds the rounding of the display.
- `budget(q)` gives a `Budget`, which prints as the table of an uncertainty budget: for each input, its standard deviation,
  the sensitivity, the component of the standard deviation of q, the share of the variance, the degrees of freedom when one
  was declared, and the bias in a model with `bias_breakdown=True`. The numbers are in its `lines` (`BudgetLine`).
- `Model.input` reads a text that gives the standard deviation, as `format` writes it: `m.input("1.23(4)")`,
  `"1.23 ± 0.04"`, `"1.23(4)e-5"`, `"1.23(4) [bias 0.01]"`. A text with two possible readings, or with a standard deviation of
  zero, is refused, and the message says what to write.
- `Model.members` gives the names of the inputs of each group, such as `{'c0': ('a', 'b')}`.
- Distributions of the inputs: `std=ec.rectangular(a)`, `ec.triangular(a)`, `ec.u_shaped(a)` or `ec.student(scale, df)`, in
  `Model.input` and `Model.input_array`, gives the standard deviation, and the distribution to `compare_methods` and
  `compare.monte_carlo`, which draw each input from its own (correlated inputs are jointly normal). `repr` of the input shows it.
- `MethodResult.interval`: `results["monte_carlo"].interval(0.95)` gives the coverage interval of the simulated values (JCGM 101,
  7.7), a `compare.SimulatedInterval`, symmetric in probability, with the standard errors of its ends, or the shortest with
  `shortest=True`. It takes at least 4000 samples at 95 %, 20 000 at 99 %. For real outputs only.
- The result of `compare_methods` is read by the name of a method: `results["monte_carlo"]`, for `results.results["monte_carlo"]`, which
  still works. A loop over it gives the names.
- `from_derivatives` accepts several outputs: m values, a gradient (m, n) and second derivatives (m, n, n), or (m, r) along r
  directions, give an array of quantities.
- `check_derivatives(..., directional=(D, c))` compares second derivatives given along directions, as `from_derivatives` takes
  them, with differences of the function: two evaluations by direction. `map=pool.map` runs the evaluations of a step in parallel.
- The format code `L` writes the same digits for the math mode of LaTeX: `f"{q:SL}"` gives `1.23(4) \times 10^{3}`. An interval takes
  it too, as in `f"{i:.2uL}"`. Earlier versions refuse it.
- *From a fit to a result* has a section on data that already carry an error: logarithms of readings, uncertain abscissae, an error
  common to several points. The refusals met when quantities are given to `curve_fit`, `least_squares` or `np.polyfit` say what to write.

### Announced for 0.9.0

- **`print(q)`, `str(q)` and `f"{q}"` will round** to two digits of the standard deviation, as `f"{q:.2u}"` does now:
  `2.70 ± 0.15 [bias 0.01]` instead of `2.6997176151520064 ± 0.1453842429031768 [bias 0.014038531598790434]`. Nothing changes in this
  version. A program that stores or reads the printed text would lose digits without a message: write `q.value`, `q.std` and `q.bias`
  instead. To keep the present text, write `f"{q.value!r} ± {q.std!r}"`, followed at the second order by `f" [bias {q.bias!r}]"`.
- `corrected_value`, the former name of `mean_value` in a summary, will be removed in 0.9.0. The version 0.7.0 announced this for 0.8:
  the name still works here, with its `DeprecationWarning`.

### Changed

- `compare_methods` with many sources of error: the message of `"sigma_points"` out of the domain of the function, and a note of its result,
  say that each point moves one source by √k standard deviations (22 for 500 readings), and to leave this method out. The numbers are
  unchanged.
- `print(q.summary())` writes `[bias 0.25, value + bias = 4.25]` instead of `[bias 0.25, mean 4.25]`, for real and complex quantities:
  the number is not a corrected result (to correct a result computed from measurements, subtract the bias). The field `mean_value`
  and every number are unchanged. The message of `DegenerateFirstOrderWarning` says "the bias is s·A = …" instead of "the mean
  moves by s·A = …".
- `bias=` at order 1 is refused as before, and the message says what to write: leave it out if it is 0, or declare `order=2`.
- The README begins with what the library computes; the rules of the calculus come after the first computation.
- Two `TypeError` messages of the first minutes say what to write: `ec.Model()` or `ec.Model(2)` (`ec.Model(order=1)` for the standard
  deviations alone, `order=2` for the biases too), and `m.input(352.7, 0.1)` (`m.input(352.7, std=0.1)`). The same holds for
  `input_array`, for `correlated(values, cov)`, and for readings given one by one, `m.readings(10.1, 10.2, 10.3)`. The type of the
  exception and the signatures are unchanged.
- **Default of `distribution`.** In `compare_methods` and `compare.monte_carlo`, it is now `None`, and no longer `"normal"`: each input
  has the distribution declared with it, and is normal without one. If none is declared, the results are those of `"normal"`. A
  distribution given in the call still applies to every input.
- **`"taylor2"` with a declared distribution.** It supposes normal inputs, and now raises `UnsupportedDistributionError` when an input
  was declared with `rectangular`, `triangular`, `u_shaped` or `student`. `distribution="normal"` in the call of `compare_methods`
  takes every input as normal.
- **New warning.** `"monte_carlo"` gives a `RuntimeWarning` when the standard error of the simulated variance exceeds 30 % of it, as
  for a quotient whose denominator comes near 0. A program that turns warnings into errors stops there.
- The `repr` of an `ErrorSummary` ends with `first_order_zero=False`, or `True` with a sentence in its `str` when the standard deviation
  is 0 at the first order (see *Added*): a program that compares these texts sees the difference.
- **Memory.** A result of `"monte_carlo"` keeps the simulated values, for `interval`, in memory and in its pickle: 8 MB with the default
  million samples, and 2 MB more for each input declared with `df=`. In a loop, keep the numbers (`r.variance`, `r.interval()`), not the
  results. The fields of `MethodResult`, and `dataclasses.asdict`, are unchanged.
- More refusals say what to write: `ec.array` of numbers alone, of arrays or of texts, a covariance matrix rounded to a few
  digits, a name taken by a default name such as `c0`, texts given to `input_array`.
- `check_derivatives` displaces a quantity whose value is 0, or below a tenth of its standard deviation, on the scale of 10 standard
  deviations, and no longer of 1 or of the value. A note says when a Hessian given as 0 could not be checked.
- `Model.correlated` raises `InputError` or `CovarianceError`, and no longer the `ValueError` of NumPy, for a matrix that holds a text or
  whose rows have different lengths.
- *An external solver* shows several outputs at once, second derivatives along directions, and a pool.
- *Comparing methods, and other packages*: degrees of freedom and coverage intervals are no longer among what
  errorcalculus does not do, except for complex quantities.

### Fixed

- `Model.correlated(..., names=["c0", "c1"])` without `group=` raised `DuplicateNameError` in a new model: the default name of the
  group now leaves the names given. It also leaves those of the inputs already declared, such as `c0[0]`.
- `interval` on the simulation of a complex output raised a bare `AttributeError`. The refusal now says to simulate one real part at a time.

## 0.7.1 — 2026-12-24

### Fixed

- A function that **writes in its argument** (`x *= 2`, `out=x`) changed an array that the library read again afterwards, and the result
  could be wrong **without a warning**. With a drift written `w *= -0.5; return w` and the diffusion 1 + w²,
  `BiasOperator.coefficients(at=[0.7])` gave the diffusion 1.1225 instead of 1.49, and changed the array given as `at`; with a function
  that writes a·b² in `a`, and `"monte_carlo"` asked before it, `"taylor2"` gave the value 162 instead of 18. The functions now receive a
  copy wherever the array is read again: `BiasOperator`, `compare_methods` (also when one input is given for two arguments),
  `limits.additive` with functions of x, `RandomFunction` with `estimand="mean"`, the noise z of a `Germ` and both arguments of
  `Germ.perturb`, `ErrorStructure.from_density`, `from_drift`, `image` and `check_drift`, `Law.from_density`, `hamza_report`,
  `FormEvaluation` (the points, and the arrays returned by `u(x)` and `u.grad(x)`). **If one of your functions changes the array it
  receives, compute the results again.** For the other functions the results are the same.
- The arrays given as constants to `limits.additive` (`std=`, `sharp=`, `bias=`) and `limits.mehler` (`mean=`, `std=`), and the steps
  given to `wrap(step=)` as an array or a list, are copied: changing them afterwards no longer changes the germ or the function.

## 0.7.0 — 2026-12-24

### Added

- `Model.fitted(popt, pcov)` declares the parameters given by a least-squares fit, with their covariance matrix:
  `m.fitted(*curve_fit(...))`, `m.fitted(*np.polyfit(..., cov=True))`, or `m.fitted(result)` for a fit by lmfit, whose
  parameters keep their names. On a sound matrix, it gives the quantities of `Model.correlated`, bit for bit, in a group
  named after the parameters, such as `fit(a, k)`. It never rescales the matrix. It takes the matrices of `np.polyfit`
  that `correlated` refuses for an asymmetry of 1e-11 left by the inversion, and refuses, with the cause and the remedy, a
  matrix that is missing, infinite, not symmetric, has a negative variance, or is spoilt by rounding, and a parameter of
  lmfit that ended at its bound.
- `cumsum`, `max` and `min` of arrays of quantities (`a.cumsum(axis)`, `a.max(axis)`, `a.min(axis)`, `np.cumsum`,
  `np.max`, `np.min`, `np.amax`, `np.amin`), refused until now. `cumsum` is the exact linear rule on the value, the
  sharps, the bias and its breakdown, also for complex quantities. In a certified model the three are certified
  operations: each partial sum is rounded once. `max` and `min` give the element of largest or
  smallest value with all its errors; when several elements have that value and their errors differ, the first one is
  given, with one `TieWarning` per call. For close values that are not equal, no warning is given and the bias is that
  of the element: *Concepts* explains what is left out, how `compare_methods` shows it, and what to compute for the
  maximum of a measured curve. `np.cumsum` of a list of quantities, such as `fitted` and `correlated` return, still
  gives a plain NumPy array of objects (NumPy does not consult the elements of the list): write
  `np.cumsum(ec.array(p))`, or use `as_array=True`.
- The refusals of NumPy functions on arrays print what to write instead: an expression for `np.maximum`, `np.minimum`,
  `np.argmax`, `np.sort`, `np.diff`, `np.trapezoid`, `np.polyval`, `np.std` and their neighbours, for `np.add.reduce`,
  `np.add.accumulate`, `np.maximum.reduce` and `np.minimum.reduce` (`np.max` of a single quantity is one of them), for
  the functions that move elements (`np.flip`, `np.roll`, `np.take`, …) or join arrays, and for `keepdims=True`;
  otherwise `wrap` with `array_input=True`, with the zero Hessian to give at the second order for a piecewise linear
  function. The message says when it does not read the other arguments of the call. For complex arrays, only the refusals
  of `np.diff`, `np.trapezoid`, `np.polyval`, `keepdims=True` and a format code print an expression.
- `format(q, spec)` and f-strings accept a format specification for a `Quantity`, with the codes `f`, `e`, `u` and `S` of
  `uncertainties` (not `L`, `P`, `p`, `g`, `%`): `f"{q:.3f}"` and `f"{q:.3e}"` give the value, the standard deviation and,
  at the second order, the bias with three decimals; `f"{q:S}"` gives the short form 2.70(15), its digits chosen from the
  standard deviation by the rule of the Particle Data Group, and `f"{q:.2uS}"` keeps two of them. The bias follows in
  brackets, as in `0.09(30) [bias 0.25]`, and a bias that is not zero is never shown as zero (next to a common exponent
  it has its own: `4.0(8)e+02 [bias 4e+00]`). A width applies to the whole text. A code on a `QuantityArray` or a
  `ComplexQuantityArray` is refused, with the loop to write. `str(q)`, `repr(q)` and `f"{q}"` are unchanged. A
  specification that is not supported raises `InputError` (a `ValueError`); before, every one raised `TypeError`.
- Documentation:
  - the home page starts from an example and from what the reader has (measurements, a fit, a code, a solver);
  - *Getting started* says what the bias means and how to correct by it: subtract it from a result computed from
    measurements; `mean_value` (value + bias) is the mean of the results when the declared values are the true ones;
  - a page *From a fit to a result* (`docs/from-a-fit.md`): which matrix each tool returns and when to multiply it by χ²/ν,
    what to do when the noise grows with the signal or with a few readings per point, a decay from the readings to the
    half-life, the bias of the least-squares estimates and the direction of its correction, the matrices that `fitted`
    refuses, and those that it cannot tell from right ones;
  - a page *Lab work* (`docs/lab-work.md`): five classic measurements, from the readings to the written result (Ohm's
    law, with an error common to all the readings, a pendulum, a calibration line, the discharge of a capacitor, the top
    of a peak), which mistakes give no message, and how often ± 2 standard deviations hold the true value;
  - `docs/examples-metrology.md` computes again two published uncertainty budgets, the gauge block of the GUM (H.1) and the
    comparison loss of its Supplement 1 (9.4), with what the first order does not see, the sign of the correction by the
    bias, the budget of correlated inputs and the part of the shape of the distributions;
  - `docs/examples-differential-equation.md` runs a Runge–Kutta integrator on quantities (standard deviation and bias at
    each time, correlations between times, the error of the integrator apart), names three cases that give a wrong result
    without a message (an event, the maximum of a solution, a long duration), then wraps a solver that has its own
    sensitivity equations;
  - `docs/examples-carbon-dioxide.md` fits the annual means of CO₂ at Mauna Loa (NOAA) and extrapolates the date of 450 ppm: how to
    recognise correlated residuals, three error bars for this date, how often each holds the true one, and what none of them contains;
  - *Coming from uncertainties* has more equivalents (rounded printing, `umatrix`, the arguments of `wrap` that are not
    quantities, a text without loss, plots, the NumPy functions that an array of quantities refuses);
  - *Getting started* and *An external solver* show an error that the first order does not see, and *From a fit to a
    result* a check of the bias of the estimates without a simulation;
  - each value printed in the three pages of examples is checked by a test, and against closed forms or published numbers;
  - *Comparing methods, and other packages* says what fourteen other packages return and offer, and what errorcalculus does
    not do (degrees of freedom, coverage intervals, distribution of the output). A quantity can be the magnitude of a
    `pint` quantity (parity test);
  - the register of the guarantees has the rows of the complex quantities (G64 to G70).

### Changed

- `check_derivatives(..., strict=True)` without `converged=True` raises `InputError`. In 0.6.0 this call was accepted and could never raise,
  whatever the derivatives. Add `converged=True`, or test `result.verdict == "agreement"`.
- `correlated` and `fitted`: the refusal of a matrix that is not symmetric gives the asymmetry of the correlations, and the
  matrix to give when only one triangle was given, `C + C.T - np.diag(np.diag(C))`, or when the matrix was rounded,
  `(C + C.T) / 2`. The tolerances are unchanged. The refusal of a matrix that is not positive names the rounding too.
- A function given by `wrap` and called with an option, `ec.wrap(f)(x, mode="b")`, still raises `TypeError`; the message no
  longer says that `f` has no such argument, and gives the expression to write, also when the option is a quantity.
- A `TieWarning` met inside NumPy (`np.max` of a list of quantities, `np.less`), and the `DegenerateFirstOrderWarning` of
  the `summary` of an array or of a complex quantity, are attributed to the line of the user.
- The refusals of `float(q)` and of the functions that convert their argument to a float, such as `math.exp(q)`, name
  `ec.exp` and `ec.wrap` first; they advised `.value`, which loses the error. Those of the NumPy ufuncs without a rule
  (`np.cbrt`), of the functions of `scipy.special` and of the conversion of an array to numbers name `ec.wrap`. For a step
  function (`np.floor`, `np.sign`, …), they say that the result would have no error; for `np.modf` and `np.frexp`, they
  print an expression. Unchanged: `np.exp` of a list of quantities (write `np.exp(ec.array(p))`), `np.round(q)`,
  `np.sinc(q)` and `scipy.stats.norm.cdf(q)` of a single quantity end with an error of NumPy or SciPy.
- `wrap`: the error raised for a gradient or a Hessian of a wrong shape names the one shape to return, (n, n) for the
  Hessian of one output, (k, n, n) for k outputs.
- `compare_methods`: the note of `"sigma_points"` (`MethodResult.notes`) says that Γ and A are estimated with an error
  O(s), exact for a quadratic function only if b = 0, and that the variance of the second-order term is not in them. The
  errors on a vector output and on `"taylor2"` with a distribution that is not normal no longer name version 0.1.
- `compare_methods`: a function that fails on the arrays of samples (`ValueError`, `TypeError`, `IndexError`) gives a
  `ComparisonError` with the original message, which names `vectorized=False`; the help explains the option.
  `ComparisonError` is a `ValueError`: code that caught `TypeError` or `IndexError` there must be changed.
- The field `corrected_value` of `ErrorSummary` and `ComplexErrorSummary` is now called `mean_value`: the same number,
  value + s·A, the mean of the results when the value is the true one. The former name suggested the value to report; to
  correct a result computed from measurements, subtract the bias, both read on the summary `s`: `s.value - s.bias`. The
  message of `DegenerateFirstOrderWarning` says "mean" in place of "corrected value".
- This renaming breaks, without a transition: `dataclasses.asdict(s)["corrected_value"]` and
  `vars(s)["corrected_value"]` (`KeyError`); `ErrorSummary(..., corrected_value=...)`, `ComplexErrorSummary(...,
  corrected_value=...)` and `dataclasses.replace(s, corrected_value=...)` (`TypeError`); a program that parses `str(s)`,
  which says "mean" in place of "corrected value", or `repr(s)`. The order of the fields is unchanged. Summaries pickled
  by an earlier version are read; those pickled by this one are not usable in an earlier version.

### Fixed

- `wrap` without the Hessian, or without the gradient: the bias could be **wrong without a warning, also with
  `strict=True`, for an argument much smaller than 1** (a length in metres, a concentration, a capacitance), because
  the step of the numerical derivatives, proportional to max(|x|, 1), exceeded the scale of the function. The bias of
  `tanh(d/5e-8)` at d = 5e-8 with a standard deviation of 5 % and its exact gradient was 0, and is now −7.996e-4.
  Without the gradient the standard deviation was wrong as well, with a warning in nearly all cases, and functions
  such as `log` or `sqrt` failed outside their domain. Two smaller steps are now tried for an argument below 0.0061
  (first derivatives) or 0.13 (second derivatives) in modulus, and for one below 1 whose standard deviation is below
  6.1e-6 or 1.3e-4 (thresholds rounded up). The former step is kept as long as the smallest one gives the same
  derivative; if not, the small steps replace it when they confirm each other and halving the former step moves its
  result; a `NumericalDerivativeWarning` (an error with `strict=True`) is given when they disagree and the former step
  is kept all the same, or when the slope between x − σ and x + σ does not confirm the small step. **If you have used
  `wrap` without `step=` and with an argument below 1 in modulus, compute the results again, the standard deviations
  as well as the biases, whether there was a warning or not.** Calls that were silent can now give a warning, and
  raise an error with `strict=True`, on a right result as well (rounded values, solvers of loose tolerance, a corner
  within one standard deviation, a line much narrower than the former step). In one case a right result becomes wrong:
  with a small argument, a function that rounds its output can be constant over the small steps where the former one
  crossed many roundings, and the standard deviation is then 0, with a warning, or **without one with `check=False`**:
  `round(2.633 + 1.172e-4 * t, 10)` at t = 4.103e-5 ± 1.07e-5 gave 1.24e-9 and gives 0 (`step=1e-4` gives 1.25e-9).
  The cost is 4 to 10 evaluations for each derivative along such an argument instead of 4 (of 2 with `check=False`).
- `wrap` without the gradient: the standard deviation could be **0 without a warning, for an argument of any size**,
  when the function rounds its output or comes from a solver of loose tolerance, and has exactly the same value at
  every displaced point. In this case, the function is now called at x − σ and x + σ, and a
  `NumericalDerivativeWarning` is given if the value changes there, unless the constant is recognised as the plateau
  of a piecewise linear function (`max`, `np.clip`, `np.median`), with at most three more calls on each side (2 to 8
  more calls in all for one output; none with `check=False`). The results do not change. A slow iteration that starts
  from the solution and stops as soon as it enters its tolerance can look like such a plateau, and still gives 0
  without a warning. Where the derivative 0 is right at a stationary point (`1 + x**4` at 0), or on a plateau that is
  not recognised (often the median or a percentile of values much closer to each other than their errors), the warning
  can be given as well, and says so. `sensitivities` does not make these calls. Otherwise, arguments of modulus 1 and
  above, and `step=`, give the same results and calls as before.
- A function that returns **the same array at each call**, filled again (a buffer allocated once, `out=`), was read
  without a copy, and the next call overwrote the values already read. The result could be wrong **without a
  warning**: with `wrap(f, n_outputs=2)`, for f(a, b) = (ab, sin a + b) at a = 2 ± 0.1 and b = 3 ± 0.2, the first
  output was, at order 1, 5.99998 ± 0 instead of 6 ± 0.5; with a `gradient=` of this kind at order 2, the bias was 0.
  The arrays of numbers returned by the functions of the user are now copied. The same defect is corrected in
  `limits.emergence` and `limits.weak_limits` (a germ or a noise given by a function), `Germ.sample`, `Germ.perturb`
  and `Law.sample`, `ErrorStructure.from_drift` and `check_drift`, `FormEvaluation`, `hamza_report` and
  `BiasOperator`. **If one of your functions returns such an array of float64, compute the results again.** Functions
  that return numbers, lists or new arrays are not concerned.
- The warnings of `wrap` named one cause only. They now list the possible causes, one by line, with the remedy of
  each: for a solver, a tolerance of about 1e-12 (1e-9 may do at order 1) or `gradient=`, computed with a tight
  tolerance as well; for a rounded result, the value before the rounding, or a step of one standard deviation if this
  moves the result by at least 1000 units of its last digit (100 at order 1), or, if it moves it less, a step that
  moves it by that much and stays below 1/10 of the scale over which the function varies; for a formula, a step of
  about 1/1000 of the scale over which it varies; for a table interpolated linearly, of about 1/1000 of the spacing of
  its points, or a cubic spline. They say that the relative gap compares two estimates of the derivative and is not
  the error of the result, when a derivative 0 is right, and that a warning on the Hessian that persists at 1e-12
  means a bias far below the standard deviation, or a need for the gradient.
- `wrap`: when the function raises an error at a displaced point outside its domain, a note gives this point and the
  remedy, `step=0.01*std` (`math.log(x - 5)` at 5.00001; Python 3.11 and later).
- `wrap`: the fixed cost of a call, without that of the function, is higher than in 0.6.0: for two arguments above 1,
  no gradient and one output, 70 µs instead of 53 at order 1 and 181 instead of 156 at order 2 (measured on a laptop);
  for two outputs, 1.6 to 1.9 times that of 0.6.0. Where the smaller steps are tried, it is up to 4 times that of
  0.6.0 for one output and 5 times for two, the additional calls included.
- Documentation: the help of `wrap` starts with an example and four rules; the cost, the choice of the steps and the
  list of what the checks can miss are in a new section of the page on external solvers. The list now says that a
  small term added to a much larger one can give, without a warning, a bias larger than the standard deviation, made
  of rounding only (`1e7 * (1 + 1e-10 * T)`), and gives the remedy: the two terms apart, or `gradient=`.
- Declaring n inputs without names took a time proportional to n²: the search for a free name started again from 0 each
  time (`input`, `input_array`, `complex_input`, `complex_input_array`, `correlated`). 20 000 calls to `input` took about
  45 s, and now take 0.2 s. The names are the same.
- A masked array of NumPy (`np.ma`) with a masked element lost its mask without a message: the number under the mask
  entered the calculus, as in `m.input_array(np.ma.array([10.3, 9.8, 1000.0], mask=[0, 0, 1]), std=0.1)`, which declared
  three inputs. It is now refused by `InputError` (a `ValueError`), which says what to write: with `a` the masked array
  and `keep = ~np.ma.getmaskarray(a)`, give `values[keep]`, `std[keep]`, `cov[keep][:, keep]`. This holds for the
  values, standard deviations, variances, biases and matrices of `input`, `input_array`, `complex_input_array`,
  `correlated` and `fitted`, for `ec.array`, `np.stack` and `np.concatenate`, for an operand of an operation with a
  quantity or an array of quantities, for `linalg`, for `covariance_matrix`, `correlation_matrix`,
  `hermitian_covariance` and `pseudo_covariance`, for what the functions given to `wrap` return, for the derivatives
  given to `from_derivatives` and `check_derivatives`, for the point of `sensitivities` and for `compare_methods`, and for
  the volume given to `applications.thermo`; also inside a list, a tuple or an array of objects. A masked array without a
  masked element gives the same result as before.
- What this refusal changes: `a == v` and `a != v`, with `v` a masked array of numbers that has a masked element, raise
  `InputError` instead of giving an array of Booleans; a single masked element (`np.ma.masked`) in `ec.array`, or as an
  operand beside a quantity, raises `InputError` instead of `NonFiniteError`. Not detected: a masked index (`a[v > 0.5]`
  takes the masked elements too, as NumPy does), `==` and `!=` of a quantity with `np.ma.masked` or with a masked array
  of objects, and `np.ma.masked` alone in `gamma` or `contributions`, or returned to `sensitivities`, read as an exact
  number.
- `sum` and `mean` of an array of dimension 0 (`ec.array(q)`) in a certified model give its element; they raised a
  `ValueError` of NumPy.

### Deprecated

- `corrected_value`, in a summary: read `mean_value`. The former name still gives the same number, with a
  `DeprecationWarning` at the line that reads it, and will be removed in 0.8.

## 0.6.0 — 2026-12-24

### Added

- `check_derivatives(func, gradient, hessian=None, at=...)` compares the derivatives that you supply to `wrap` with
  differences of the function along a few directions, and gives one of three verdicts: `"agreement"`, `"incompatible"`
  (with a `SuppliedDerivativeWarning`, or a `SuppliedDerivativeError` with `strict=True`) or `"undetermined"`. An
  incompatibility is declared only with `converged=True`, which says that the function is computed accurately. `wrap` still
  trusts its derivatives: a wrong adjoint gradient gives a wrong standard deviation without a message.
- `wrap(..., array_input=True)`: the function, its gradient and its Hessian receive one array, and the wrapped function
  takes a one-dimensional array of quantities. `wrap(..., complex_output=True)`: they may return complex numbers, and
  the result is a `ComplexQuantity`. Without these options nothing changes.
- `from_derivatives(inputs, value, gradient, ...)` builds a quantity from derivatives already computed, with the Hessian
  or with the second derivatives along the directions of the errors, given by `error_directions(inputs)`: one per source of
  error instead of n(n + 1)/2 entries. The directions are compared with the covariance of the inputs: those that do not
  rebuild it, such as the axes, are refused.
- Documentation: a page on external solvers (`docs/external-solver.md`), a page for users of `uncertainties`
  (`docs/coming-from-uncertainties.md`), and in *Getting started* the declaration of repeated measurements, the meaning of
  `std` and "±", and the role of the names.

## 0.5.0 — 2026-12-23

### Added

- `errorcalculus.applications.thermo` (provisional API, imported by name): `fluctuation_table` gives the variances,
  covariances and biases of T, V, P, S, E, H, F, G of a body at equilibrium from its equations of state, with
  `ideal_gas`, `van_der_waals` and `EquationsOfState`; unstable states and inconsistent equations are refused
  (`StabilityError`, `InconsistentEquationsError`, defined in the module). Examples in `docs/examples-thermodynamics.md`.
- A notebook of day 5 (`docs/notebook-day5.md`: the errors of a simulation, finite forms and the domain, images and
  products), each printed value checked by a test.

### Fixed (complex quantities)

- Functions of a complex quantity (`exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`, powers with a number as exponent) could give a sharp, a bias or a breakdown term wrong, or zero, without a message where a component of a derivative underflows although its product with the sharps is a float: the bias of `log(z)` at z = 3e200 + 4e200j with standard deviations 1e150 and 2e150 was 0 and is now −1.68e-102 − 5.76e-102j; that of `z**1.7` at z = 1e-200 + 2e-200j was 0, for a second derivative of order 1e60; and the sharp of `z**3` at z = 1e-170 + 2e-170j, where z² underflows, was wrong by a third. Where such a loss is possible, the derivatives are now evaluated with an unbounded exponent and contracted exactly with the sharps; the outputs that were wrong are replaced (refused with `NonFiniteError` where the exact one exceeds the floats), and those within 2**-46 of the sum of the absolute values of their terms keep their bits. The imaginary part of the value of `z**c`, c real, was 0 for a z so close to the positive axis that its argument underflows, as at z = 1e200 + 1e-150j with c = 1.5; it is now 1.5e-50. An array that holds such an element is computed element by element, which is tens of times slower.

### Known limits

- Powers with a quantity as exponent are computed as exp(h log z): log z may have sharps or a bias that underflow before the exponential amplifies them, and an argument that underflows. With h = 1.5 without error, the bias of `z**h` at z = 3e200 + 4e200j with standard deviations 1e20 and 2e20 is wrong by a factor 3, where that of `z**1.5` is right. Pass a number for an exponent without error.
- The value of an integer power, and the products of a part of z, of an intermediate power or of a sharp with a sharp, are products of floats: what underflows there is lost. At z = 1e-200 + 1e30j with an error 1e-130 on the imaginary part, the sharp of the real part of `z**3` is −4e-300 instead of −6e-300.
- In the quotient of two complex quantities, a part of an operand, or one of its sharps, that lies far below the largest part of the divisor (by about 2**-500 or more) can still be lost to an underflow.
- Products of two sharps that underflow are still lost in `abs` and `angle`, and in the functions of a quantity whose imaginary part is the constant 0, as in the real functions that they use.
- An intermediate result that exceeds the floats is still refused with `NonFiniteError`, even where the outputs do not: `z**7.4e-19` at |z| = 1e-159, where z**-2 overflows.

## 0.4.2 — 2026-12-22

### Added

- A notebook of day 2 (`docs/notebook-day2.md`: the order of an error, three readings of Γ, ties and critical points),
  each printed value checked by a test.

### Fixed (real engine)

- Bias breakdowns (`contributions(q, kind="bias")`) of scalar binary curvatures could be far from their exact value in 0.4.1, up to losing the whole term, when a half second derivative was inexact (an odd subnormal derivative: 33% too large for 3·2**-1074 with sharp 2**500) or subnormal (its first product with a sharp rounded among the subnormals, or to zero, before the second sharp amplified it). When one of its half second derivatives is inexact or subnormal, the contribution of such a curvature to every term is now contracted without these losses, so that a term of another source of the same curvature may also move (by many units in the last place when its pieces cancel, or out of the breakdown when it rounds to zero).
- Biases, sharps and breakdown terms could be wrong, or zero, without a message in 0.4.1 where a derivative underflows although its product with the sharps is a float: the bias of `log(x)` at x = 1e200 with std 1e150 was 0 and is now −5e-101; that of `(1 + u*2**-20)/(2**500 + 2**450*u)` was −2**-570 without the term 2**-600. Division, powers, `hypot`, `atan2` and the elementary functions are concerned, for scalars and arrays. Where such a loss is possible, the derivatives are now evaluated with an unbounded exponent and contracted with the sharps before any rounding to a float; the outputs that were wrong are replaced, and refused with `NonFiniteError` where they exceed the floats. Some operations that 0.4.1 refused because the square of a sharp overflows are now given.
- Powers with a number as exponent, `x**p`: the recovery of 0.4.1 now also covers derivatives formed from a nonzero subnormal power, scalar curvatures whose half derivative is not a float, and curvatures where the square of the sharp overflows (`x**1077` at 0.5 with std 2**512 had a zero bias and an empty sharp).
- Equality of a quantity or a quantity array with an object array that holds no quantity, such as `np.array([1., None], dtype=object)` or one holding `inf` or strings, could raise `InputError` in 0.4.1 (or `NonFiniteError` with a model that is not certified); `==` and `!=` now compare such arrays leaf by leaf with scalar equality, in both directions and with broadcasting (a 0-d array gives the scalar comparison of its leaf), and incompatible shapes raise `InputError` naming both shapes. With a certified model, an array whose conversion is refused with `NonFiniteError` or `UncertifiedError` (such as `[nan]`, `[inf]` or `[Fraction(1, 3)]`) keeps that refusal; an array that also holds a leaf of another kind (such as `None`, a string or a `Decimal`) is compared leaf by leaf. Lists and tuples that are not ragged keep their 0.4.1 behavior; a leaf whose comparison raises or does not return a boolean keeps the historical refusal.
- Comparing a real array with a ragged list or tuple of other objects (`qa == [None, [1., 2.]]`), by `==` or `!=` and in both directions, raised the bare `ValueError` of NumPy in 0.4.1; it now raises `InputError` (still a `ValueError`), which says that the sequence is ragged.
- In layer 3, the check of the two sides of a tie gave the wrong sign to a derivative of `x**p` for x < 0 and an integer p outside [2 − 2**53, 2**53]: in 0.4.1, `gamma` and `flux` at −1 accepted the corner `1 + p*(x + 1) if x >= -1 else x**p` with p = 2.0**60, and refused the smooth function with slope −p; the corner now raises `NonDifferentiableError`, and the smooth function is computed. A `TieWarning` on a coefficient Γ written with such a branch could be missing at a corner, or given for a smooth passage.
- `FormEvaluation` lost the derivative of `x**p` where `x**(p - 1)` underflows although its product by p does not: the energy of `x**-1074.0 * 2.0**1000` against x at x = 2, with Γ[u, v] = u′v′, was 0.0 in 0.4.1 and is now −537·2**-75.

### Known limits

- In the bias breakdown of a scalar curvature of two arguments whose derivatives are all well above the subnormals, a product of a half second derivative with a small sharp can round among the subnormals before the second sharp amplifies it: that term keeps its historical rounding (the bias is computed from the contracted form). The second derivatives of `wrap` with a Hessian keep their historical rounding, in the bias and in its breakdown.
- An operation with a derivative close to the subnormals costs more than the others; powers with a number as exponent are then computed element by element where an output of the ordinary formula is wrong.
- Products of two sharps that underflow while every derivative is an ordinary float are still lost (the bias of `sqrt(x)` at x = 3e-181 with std 3e-204 is 0). A square of a sharp that overflows can still be refused: `log(x)` at x = 1e150 with std 1e157 raises `NonFiniteError`, and at x = 1e151 with std 1e158 has the bias −5e13.
- The elementary functions of a complex quantity keep their arithmetic: the bias of `log(z)` at z = 3e200 + 4e200j with standard deviations 1e150 and 2e150 is 0, where `angle(z)` and `log(abs(z))` are now right.
- The sign of a zero bias is not always that of its exact value.
- In `FormEvaluation`, each derivative is rounded to a float before the factors that follow: one that underflows is lost, or keeps few digits. A tie decided through a power whose derivatives underflow, such as `x**-1074.0 >= 2.0**-1074` at x = 2, is still refused as undecided. On a box with the reflecting closure, `bias` does not refute a conormal flux below the rounding floor of an underflowing power.

## 0.4.1 — 2026-12-21

### Fixed (real engine)

- Array equality with `[a, 10**400]` or `Fraction(2)` returned false for matching leaves in 0.4.0; `==` and `!=` now use scalar equality for these leaves, in both directions. Numeric NumPy operands and certified refusals keep their historical behavior.
- Scalar `hypot(x, 2**1023)` with x = 0 and sharp 2**512 raised `NonFiniteError` in 0.4.0; `hypot` and `atan2` with one number now recover finite curvatures after overflow, as with two quantities. Finite historical results and unrecovered refusals keep their bits and messages.
- A recovered negative zero curvature became positive zero when added to a zero linear bias in 0.4.0; recovered biases retain its sign when every linear term is exactly zero. Public breakdown readings still omit zero coefficients and can replace a negative zero by positive zero.
- A finite binary curvature with second derivative 2**-1074 and sharp 2**500 had bias 2**-75 but an empty breakdown in 0.4.0; its missing contribution is now retained without halving the derivative first.
- For scalar quantities and real arrays, powers such as (1 − 2**-53)**(750·2**53) lost both derivatives in 0.4.0; zero derivatives caused by zero intermediate powers are now recovered with scaled powers and exact exponent shifts. Other derivatives and nominal values keep their historical bits; no new refusal is added.
- Recovered subnormal power derivatives retain their mantissas and exponents through propagation, so large sharps do not amplify an early subnormal rounding (for example 0.5**1078 with sharp 2**500). Each recovered sharp, bias and breakdown coefficient is rounded after its products and sums.
- Recovered derivatives have ordinary derivative precision; integer powers of binary power bases use exact mantissas and binary scales. Other bases use one power evaluation with guard digits before binary rounding. As on the ordinary path, a bias from near cancellation of its linear and curvature terms inherits absolute derivative errors, not a relative error bound on that bias.

### Known limits

- A zero bias can have different signs in scalar multiplication and matrix multiplication, as in 0.4.0: the latter adds a zero contraction to the linear terms. Both follow IEEE addition for the terms they form; their zero biases are not aligned.
- If recovered power derivatives cause a non-finite propagation or an inexact unary half-derivative actually used in a scalar curvature, the complete historical power result is kept (including lost derivatives); unary contractions are not extended by this recovery. An empty sharp does not use a half-derivative and does not trigger that fallback (for example 2**-1077 with bias 1 and sharp 0).
- A linear term rounded to zero, or exact cancellation of nonzero linear terms, still follows historical IEEE addition; its sign and the final rounding need not match a single rounding of the exact full bias.
- Nonzero subnormal intermediate powers can still make derivatives inaccurate; internal dual evaluators keep their arithmetic. Finite curvature paths that lose sharp products before contraction remain unchanged, as do unary half-derivative underflows.

## 0.4.0 — 2026-12-20

### Fixed (real engine)

- `½(0 + 2·2**1023·Γ[x,y] + 0)` with Γ[x,y] = ¼ raised `NonFiniteError` in 0.3.4; binary scalar and array curvatures now rescale only after overflow (including contractions, partial sums and breakdown terms). Recovery rounds the exact products of derivatives and sharps once, retains bias groups and works in C and Fortran order; the finite historical path is unchanged, bit for bit.
- Contextual complex refusals: during the development of 0.4.0, `compare_methods` appended irrelevant `Model.complex_input` advice (absent in 0.3.4); 0.4.0 keeps `complex_output=True` there and reserves construction advice for input values.
- Real arrays: `qa == [qa[0], None]` / `[qa[0], nan]`, `array([a, np.True_])`, `q0 * 2**64` / `Fraction(1, 3)` raised in 0.3.4; equality is now elementwise and these numbers are accepted; `a * [True, 2.]` / `[1, 10**400]` still refuse, naming sequence multiplication instead of index conversion; incompatible string shapes already raised `InputError` in 0.3.4.
- `FormEvaluation.energy(lambda x: x ** 2.0**64, lambda x: x)` at −1 silently used a derivative of the wrong sign in 0.3.4; its public dual adapter now applies the real power refusals, leaving `_ties`, `_rounding` and `_diagnostics._Dual` arithmetic unchanged.
- `qa.sum(axis=1.5)`, `np.size(qa, axis=3)` and `qa.transpose(1.5)` raised bare exceptions in 0.3.4; invalid axes now raise `InputError`, and valid transpose permutations follow NumPy (empty permutations and duplicate reduction axes no longer silently mean something else).
- `x ** (2**53 + 1)` still raises `UnsupportedOperationError`; its real message said “represent” in 0.3.4 and now says “hold”, the same text as the complex refusal and the documentation.

### Added

- **Complex quantities guide.** [Construction, propagation and readings](docs/complex-quantities.md), with checked examples.
- **Complex quantities, first part: construction and readings.** `ComplexQuantity`, a pair F = U + iV of real
  quantities of the same model (`.real`, `.imag`), which may share their sources; `complex_quantity(re, im)` from two
  real quantities, or a real quantity and a real number (an exact constant, whose sign of zero is kept);
  `Model.complex_input(value, variance= or std=, pseudo_variance=, bias=)`, a complex input whose real and imaginary
  parts form a group of rank 0, 1 or 2 (sources `name[0]`, `name[1]`), built from a scaled real factor 2 × r,
  `pseudo_variance` mandatory, |p| ≤ G checked without squares, nothing registered on a refusal. Readings:
  `.value` (complex), `.bias` (complex, order 2), `.hermitian_gamma` (G = Γ(F, F̄)), `.pseudo_gamma` (P = Γ(F, F)),
  `.real_cov()`, each with its own check of finiteness; `hermitian_gamma(F, H)`, `pseudo_gamma(F, H)`,
  `hermitian_covariance(seq)`, `pseudo_covariance(seq)`. `gamma`, `std`, `sharp`, the conversions and the order
  comparisons of a complex quantity are refused by name (`UnsupportedOperationError`), as are `gamma`,
  `gamma_via_bias`, `covariance_matrix` and `contributions` of one.
- **Complex quantities, second part: arithmetic, summary, equality.** `+`, `-`, `*`, `/`, `-F`, `+F`, integer powers
  (`F ** k`, iterated squaring; a negative power is (1/F)^|k|; a base of constant imaginary part 0 gives
  the real power; `F ** 0` = 1), `F.conjugate()`, `abs(F)` (a real quantity,
  `hypot(U, V)`) and `abs2(F)` (a real quantity, U² + V²), between complex quantities, real quantities, real and
  complex numbers; a complex quantity, or a real quantity with a complex number, also through the NumPy functions
  `add`, `subtract`, `multiply`, `true_divide`, `power`, `negative`, `positive`, `conjugate`, `absolute`,
  `square`, `reciprocal`, `equal`, `not_equal`; `x + 1j * y` builds
  a complex quantity. Each part is computed by the real engine. A real operand is not promoted to a complex number
  (C99, Annex G); a divisor of constant imaginary part 0 divides part by part. The value of a quotient by another
  complex divisor comes from the robust division of Baudin and Smith (2012). `F.summary(scale=)` returns a `ComplexErrorSummary` (s·G, s·P with its modulus and phase, s·A, the corrected
  value, the summaries of the two parts, the groups of an assumed zero bias). Equality compares the propagated data
  of each part, in both directions, with numbers and real quantities. Refused by name in this version: the certified
  mode (`x * 1j` with `x` of a certified model: `UncertifiedError`).
- **Complex quantities, third part: functions, cuts, powers.** `exp`, `log`, `sqrt`, `sin`, `cos`, `tan`, `sinh`,
  `cosh`, `tanh` of a complex quantity (and the corresponding NumPy ufuncs), each part by the real engine's rule of two
  arguments from φ, φ′, φ″ at the nominal value, the value and the derivatives by a formula fixed for each function
  (log near the unit circle from an exact increment, exp finite beyond e^709, sech² of tanh and tan without
  cancellation, poles of tan and tanh refused within one ulp); on the real axis (an imaginary part that is a constant 0),
  the real engine's function of the real part and a constant zero of the sign of the limit. `angle(F)` (public), a real
  quantity. Non-integer powers `F ** c`, `F ** H`, `c ** H` (one of them complex) by exp(· log ·). The cut of log,
  sqrt, angle and the non-integer powers follows a table: a constant imaginary part fixes the side by its sign of zero,
  one that carries an error is refused (`NonDifferentiableError`), as one with a null jet that is not a constant; an
  empty sharp with a bias raises `NonFiniteError`; at 0, `DomainError` (but `sqrt(0)` = 0 for a constant). The other
  functions of a complex quantity remain unsupported.
- **Complex quantities, fourth part: arrays.** `ComplexQuantityArray`, a pair of real `QuantityArray` of the same
  shape (`.real`, `.imag`), built by `array` (from a sequence that holds a complex quantity or a complex number; the
  parts are separated before any NumPy conversion), by `complex_quantity` with an array part (broadcast), by
  `Model.complex_input_array` (independent complex inputs, one group per element, atomic), or by an operation of an
  array with something complex. Structure (`[]`, `reshape`, `T` and `transpose` without conjugation, `ravel`,
  iteration, `tolist`, `np.stack`, `np.concatenate`), `sum` and `mean` part by part; `@` and `np.dot` as four real
  matrix products. Arithmetic, powers, functions, `abs`, `abs2`, `angle`, `conjugate` and `==` element by element by
  the scalar calculus, with broadcasting: every element is the complex quantity computed alone, bit for bit, with the
  same refusals (the numbers of a sequence keep their kind; a zero of `sum`, `mean` and `@` keeps the sign of the sum
  of its terms). Readings `.values`, `.bias`, `.hermitian_gamma`, `.pseudo_gamma` (each that of the element alone),
  and the matrices `hermitian_cov()` and `pseudo_cov()` of the flattened array; `hermitian_gamma`, `pseudo_gamma`,
  `hermitian_covariance` and `pseudo_covariance` accept these arrays.
- **`compare_methods` with a complex output.** `complex_output=True` (also for `sigma_points`, `monte_carlo` and
  `taylor2_variance`): func may return a complex scalar of the real inputs; each method gives a `ComplexMethodResult`
  (covariance of the real and imaginary parts, hermitian variance, pseudo-variance, complex bias, at scale s and
  divided by s; standard errors for Monte Carlo; a complex gradient for `sensitivity`). Sigma points, Monte Carlo
  (antithetic pairs, independent draws for a user law) and `taylor2` (a Gram matrix) use the estimators of the real
  methods on the pair of parts; `table()` and `discrepancy()` read them. Without the flag a complex output is refused,
  and the message names the flag.
- **Arrays of complex quantities, vectorised.** The holomorphic functions of an array with no element on the real
  axis nor at a pole of `tan` or `tanh`, and `+`, `-`, `*` between arrays, quantities and finite numbers, are computed on the
  whole array, part by part, by the rules of the scalar calculus: the values are those of the elements alone, bit for
  bit, the sharps and biases agree with them up to the roundings, when the sources are few or the sharps dense; other
  calls go element by element.
- The curvature term of the bias of a part of a holomorphic function is computed within 2^-44 of its exact value from
  φ″ and the sharps (in floats where a bound of the error proves it, exactly otherwise): a term beyond the largest float
  that the other term compensates no longer refuses a finite bias, with or without `bias_breakdown`, and a difference
  Γ[U] − Γ[V] below the rounding of Γ[U], or a term Γ[U, V] far below the others, is kept.
- **Arrays of complex quantities behave as the real arrays at the same entry point, except equality and NumPy
  booleans in construction.** Equality compares each element as by the scalar `==` (below). An operation on a 0-d array
  (the operators, the NumPy functions, `abs`; `q0 * 1j` for a 0-d real array) gives a 0-d array, as for a real one;
  a reduction, an index that selects one element and `tolist` give the element; `==` gives a NumPy boolean; a 0-d
  complex ndarray operand keeps its shape (it gave the shape (1,)), so that `np.concatenate([ca, np.array(1j)])` now
  raises the `ValueError` of NumPy, as for a real array (a 0-d array beside a 1-d one; it was accepted with the shape
  (3,)). True and False are the numbers 1 and 0 wherever the real arrays take them (`array`, the booleans of a boolean
  array included, `complex_input_array`, the operands), and refused where the real scalar constructors refuse them.
  A standalone `np.bool_` in a construction sequence is accepted by real arrays and refused by complex arrays.
  An integer beyond the range of the floats is refused by name (`UnsupportedOperationError` as an operand, a sequence
  that holds quantities included; `InputError` in a constructor, whose message names the argument; a bare
  `OverflowError` before), and is equal to nothing. Another real number of Python that NumPy keeps as an object (an
  integer beyond int64, a `Fraction`) is an operand of a complex array as its float, alone as in a sequence
  (`ca * 2**64`, `ca * Fraction(1, 3)`: refused before by `UnsupportedOperationError`; the real arrays now accept
  these scalar operands too), and `==` compares each element with that float (`ec.array([F, 2+0j]) == Fraction(2)` gave
  `[False, False]`, and gives `[False, True]`, as the scalar `==` and the list form); a `Decimal` stays refused, by a
  message that names its type. `angle` and `abs2` of such a number take its float too (`angle(2**64)` and
  `angle(Fraction(1, 3))` raised a bare `AttributeError`; `abs2(2**2000)` raised a bare `OverflowError` and is now
  refused by name); `angle` and `abs2` of a `Decimal` raise `UnsupportedOperationError`, whose message names its type
  (an `InputError` without the type before).
  An integer exponent that the floats do not hold exactly (`2**53 + 1`, or a `Fraction` of that value; `2**60` is held)
  of a complex quantity or array is refused by name (`UnsupportedOperationError`): read as a float it lost its parity,
  so that `(-1 + 0j) ** (2**64 + 1)` gave +1 on the real axis and in every array form, without an error (a complex
  quantity off the real axis, `G ** (2**64 + 1)` at G = 1j, was computed with the exact exponent; it is refused too, one
  rule for every form); integer exponents that the floats hold (`2**60` included), floats and a `Fraction` not of
  integer value are computed as before, subject to the real engine's bound `2 - 2**53 <= k <= 2**53` on the negative
  real axis with constant imaginary part zero, even for exactly held integers. A NumPy array in a sequence is read as NumPy reads it, without its subclass, as the real `array` does: a `np.matrix` (refused before, "nested too deeply") and
  the data of a masked array under its mask (a masked element gave `NonFiniteError`); their booleans gave wrong values
  before, without an error (a matrix `[[False]]` read as 1, a masked `True` as 0, a masked 0-d `True` alone as 0, now
  refused as by the real `array`). `==` with a sequence compares element by element, each element
  as the scalar `==` compares it: an unsupported element (`ca == [F, None]`; it raised `InputError`), a number that is not finite
  (`ca == [F, nan]`; it raised `NonFiniteError`) or a complex number beside a quantity of a certified model (it raised
  `UncertifiedError`) gives False there; a quantity of another model gives False there and no longer makes the whole
  comparison False (`ca == [F, x]` with `x` of another model gave `[False, False]`, a wrong value for the first
  element; it gives `[True, False]`). `==` with an array of strings of a shape that does not broadcast raises
  `InputError` (a bare `ValueError` before).

### Changed

- An operation of a real quantity or array with a complex array (`x * np.array([1j, 2])`, `qa * 1j`) returns a
  `ComplexQuantityArray`; it was refused (`UnsupportedOperationError`). The order comparisons keep their refusal.
- The message of the refusal of a complex input value on a real construction path points to `Model.complex_input` and
  `complex_quantity`; other real paths give no construction advice. The class of the refusal is unchanged. `Model.input_array` refuses complex values by that
  message (it said "an array of real numbers").

## 0.3.4 — 2026-12-19

Defects of the real engine: a power by a large exponent returned a wrong number, and an axis out of bounds, a number
beyond the floats or shapes that do not broadcast gave a wrong result or a bare exception. Results on ordinary data
are those of 0.3.3, bit for bit; the cases below change to a named refusal. Most of them gave a wrong number or a bare
exception; some gave a right number (a constant −1 raised to `2.0**64`, which gave 1; `x ** (1 - 2**53)` at the first
order, where only p − 2 is rounded), and some another named refusal (`NonFiniteError` or `DomainError`, now
`UnsupportedOperationError`; `NonFiniteError`, now `DomainError`, for a negative base raised to an exponent that is
not an integer but whose float is one). No new value is computed.

### Fixed

- **An integer exponent that the floats do not hold exactly** lost its parity when converted: with `x` an input of
  value −1, `x ** (2**53 + 1)` returned the value +1 and the derivative −2^53 instead of −1 and 2^53 + 1;
  `x ** np.uint64(2**64 - 1)` and `x ** Fraction(2**64 + 1)` returned the value +1 instead of −1, and so did the
  first element of `xs ** [2**53 + 1, 2]` on an array of values [−1, 1].
  Such an exponent (an `int`, a NumPy integer, a `Fraction` of denominator 1 or an integral `Decimal`, alone or as an
  element of a list, a tuple, an array, an `np.matrix`, a `range`, a `collections.deque`, an `array.array` or a
  `memoryview`) is now read before its conversion and refused by `UnsupportedOperationError`, whatever the base
  (`Quantity`, `QuantityArray`, `pow`, `np.power`): with xs as above, `xs ** range(2**53 + 1, 2**53 + 3)` returned +1
  for its first element. The check reads numbers, ordinary lists, tuples and deques, NumPy arrays and subclasses,
  and the elements of a `range` of modulus above 2^53 without listing it; `array.array` objects (including subclasses with
  protocols) are read through `memoryview`, never their iterator, and buffers are checked only for simple struct
  integer formats, with optional byte order, matching `itemsize` and at least 8 bytes.
  For `list`, `tuple` and `deque` subclasses, `__array_struct__`, `__array_interface__` and `__array__` are inspected
  statically on the instance and type, without evaluating descriptors; an object whose array protocol or attribute
  lookup is customised is converted as in 0.3.3, without the check.
  A declared protocol counts even if it would raise `AttributeError`; overridden `__iter__`, `__len__` or
  `__getitem__`, other objects, non-numeric dtypes (except object arrays) and other buffer formats bypass the check,
  so an integer beyond 2^53 can still be rounded as in 0.3.3. A `Decimal` is read wherever one is accepted:
  as an element of a list, a tuple or an array, by `np.power`, and with a `QuantityArray` base; `x ** Decimal(…)` and
  `pow(x, Decimal(…))` on a `Quantity` raise the `TypeError` of Python, as in 0.3.3,
  except ordinary `sNaN` operands (`DomainError` without decimal signals, outside `==`/`!=`);
  a `Decimal` is not a real number for Python, and these calls compute nothing. This check comes before every other
  refusal: `0 ** -(2**53 + 1)`, which raised
  `DomainError`, and an integral `Decimal` beyond the floats (`Decimal("1e400")`), which raised `DomainError` as a
  non-finite exponent, raise `UnsupportedOperationError`. `2**60`, `2**53`, `Fraction(4)`, `np.int64(3)` and `True`
  are held exactly; they give the results of 0.3.3, except where the rule of the negative base below refuses them
  (`x ** 2**60` at x = −1).
- **An exponent that is not an integer, but whose float is one** was taken for an integer exponent with a negative
  base. This is any exponent given as a number that is not an integer (a `Fraction`, a `Decimal`, a NumPy float of
  extended precision) whose float is an integer: one of modulus ≥ 2^52 (`Fraction(2**53 + 1, 2)`), a tiny one read as
  0.0 (`Fraction(1, 10**400)`), or one within half an ulp of an integer (`Fraction(10**17 + 1, 10**17)`, read as
  1.0). At x = −1, `x ** Fraction(2**53 + 1, 2)` returned the value +1 and the derivative −2^52, and the first element
  of `xs ** [Fraction(2**53 + 1, 2), 2]` the same; `x ** Fraction(10**17 + 1, 10**17)` returned x; all instead of the
  refusal of any exponent that is not an integer. Where the base is negative, it now raises `DomainError`, element by
  element: after the refusals of 0.3.3 that come before the computation (non-finite exponent, domain,
  non-differentiable), before the rule of the negative base below, and before the computation itself, so that
  `(-2) ** Fraction(2**53 + 1, 2)`, and an array of values [−1, 2] raised to it, which raised `NonFiniteError`, now
  raise this `DomainError`. With a base ≥ 0 it is read as a float, as before; the certified mode already refused it
  (`UncertifiedError`).
- **Certified mode: a 0-d integer array that the floats do not hold exactly** was rounded in silence (the check
  compared a float with an array): `x ** np.array(2**53 + 1)` at x = −1 returned +1, and `x * np.array(2**53 + 1)`,
  `x + …`, `x / …` the rounded result. It is now read exactly and raises `UncertifiedError`, as the same Python
  integer did (`np.array(2**53 + 1) - x` and `np.array(2**53 + 1) ** x` already did).
- **A negative base with an integer exponent outside [2 − 2^53, 2^53]**: p − 1 and p − 2 are rounded there to the
  other parity, and the derivatives took the wrong sign (`x ** 2.0**64` at x = −1 returned the derivative +2^64
  instead of −2^64; `x ** (2.0**53 + 2)` the derivative +(2^53 + 2)). This is now refused by
  `UnsupportedOperationError`, for quantities, constants and each element of an array, after the refusals of 0.3.3
  that come before the computation (non-finite exponent, domain, non-differentiable) and the `DomainError` above, and
  before the computation (`(-2) ** 2.0**64`, and an array whose other elements overflowed, raised `NonFiniteError`).
  x > 0, x = −0.0, p = 2^53, p = 2 − 2^53 and the certified mode give the results of 0.3.3.
- **`np.stack` and `np.concatenate` with an axis out of bounds** brought it back by a modulo: on arrays of shape (2,),
  `np.stack([a, b], axis=3)` returned the result of `axis=1`, and `np.concatenate([a, b], axis=1)` that of `axis=0`.
  An axis outside [−(n + 1), n] for `np.stack`, or [−n, n − 1] for `np.concatenate` (n the dimension of the arrays),
  now raises `InputError`; so does an axis that is not an integer (`axis=1.5` raised a bare `TypeError`), and a
  boolean axis of `np.concatenate`, as NumPy refuses it. Arrays whose shapes do not combine raised a bare
  `ValueError`; they raise `InputError`.
- **A number beyond the floats** (`x * 10**400`, `x ** 10**400`, `x < 10**400`, `ec.array([x, 10**400])`,
  `m.input(10**400, std=1.0)`) raised a bare `OverflowError`, also in a certified model. An operand now raises
  `UnsupportedOperationError` when converted to a float (comparisons retaining objects keep exact ordering),
  and a value, standard deviation, variance or bias given to a model `InputError`
  (`CovarianceError` for a covariance or correlation matrix), as a non-finite one does. `x == 10**400` gives False
  and `x != 10**400` True, as for any other number.
- **Operands whose shapes cannot be broadcast** (`xs + ys` or `xs * ys` with shapes (2,) and (3,), `xs ** [1, 2, 3]`,
  `np.arctan2(xs, ys)`, `ec.gamma(xs, ys)`, `xs < [1, 2, 3]`, `xs == np.array(["a", "b", "c"])`) raised a bare
  `ValueError`; they raise `InputError` (a `ValueError`), as `xs == ys` already did.

### Known limits

Outside certified mode, if the intermediate power x^(p−1) or x^(p−2) falls below the normal floating-point range,
the computed derivative can be lost (zero) or inaccurate without a refusal, for example x = 1 − 2^−53 and
p = 750·2^53. This is unchanged since 0.3.3; a scaled computation is planned for a later version.

## 0.3.3 — 2026-12-18

Six silent defects of the real engine, present since 0.1 or 0.2: each returned a wrong number without an error.
Results on ordinary data are those of 0.3.2, bit for bit, except `taylor2` with input biases (last bits, see below);
the cases below change, from a wrong number to the right one or to a named refusal, and the refusals of R1 also
reach some cases whose null value was right (listed there).

### Changed

- **An argument with no error at the first order is no longer taken for a constant where a function is not smooth.**
  `sqrt`, `abs`, `x ** p` (p not an integer), `hypot`, `atan2`, `asin` and `acos` (at ±1) and `acosh` (at 1)
  accepted at their singular points a quantity whose sharp is empty as an exact constant. A quantity can have an
  empty sharp and still carry an error beyond the first order: `sqrt(x**4)` at x = 0 returned the bias 0, while x²
  has the bias 1; `hypot(x*x - y*y, 2*x*y)` at the origin returned the bias 0 instead of 2; `abs(s - x*x)`, with s
  an input of `std=0` and bias 1, returned the bias 0 instead of E|1 − ξ²| ≈ 0.968; `atan2(x**3, -1)` returned π
  without an error, although the function jumps from π to −π there; at order 1, `sqrt(x*x)` at 0 returned a
  standard deviation 0, while |x| has that of x; at order 2, `sqrt(s*s)` with s an input of `std=0` and bias 1
  returned the bias 0 instead of 1. Such an argument, one that depends on a source of error or, at order 2, on the
  bias of an input of `std=0`, is now refused by `NonDifferentiableError` at both orders (at order 2 it was
  sometimes refused by `NonFiniteError` through its bias; `sqrt(s)` itself, for instance, which is now refused by
  `NonDifferentiableError`). Two cases are still computed, because the null jet decides them: `abs` and `hypot` at order 1
  (a null jet gives g = O(|x|²), and so does |g|), and at order 2 in a model with a single input and a single
  source (g = O(|x|³)): `abs(x**3)` at 0 gives 0 without error, and the result still depends on x. The decision reads
  the inputs of the model at the time of the call: declaring a further input, even an unrelated constant with a
  bias, makes a later `abs(x**3)` refused. Numbers, inputs with `std=0` and no bias, and quantities computed from
  them only (`0 * x` of a quantity included) are constants and pass as before (G17). The rule also applies to a user's function that layers 2 and 3 evaluate on jets:
  `ErrorStructure.from_density` with Γ(x) = 1 + |x³| is built as before; `compare_methods` on `sqrt(x**4)` at 0
  raises, as it already did on `abs(x)` (its rows `calculus` and `taylor2` showed the bias 0, where Monte Carlo
  gives ≈ 1; on `atan2(x**3, -1)` they showed the variance 0, where Monte Carlo gives π²). In layer 3, the advice of
  `FormEvaluation` ("write it without this step") is unchanged.

  Refusals of cases whose null value was right: the jet does not tell x⁴ from x⁶, so `sqrt(x**6)` (= |x|³, no bias)
  is refused like `sqrt(x**4)`; a fractional power of a null jet is refused, as `sqrt` is (its sign is unknown, and
  the power may lower the order of vanishing: `(x**2)**1.5` at 0, so Γ(x) = 1 + (x²)^1.5 in `from_density`: write
  `abs(x**3)`); `sqrt(x - x)` and `sqrt(x * c)` with c = 0 an
  input of `std=0` are refused (the dependency is not cleared by a cancellation, nor by a product with a quantity
  of value 0); `abs(x**3)` at order 2 in a model with two inputs or more is refused (a null jet of order 2 then does
  not exclude x² − y², nor a bias in a direction without a source), and so are `sensitivities(..., hessian=True)` of
  `abs(x**3)` at 0 and the method `taylor2` of `compare_methods` on it, which work on an internal model of two
  sources. Write the function in a form that is smooth at the point (`x**2` for
  `sqrt(x**4)`), or pass a number for a constant.

### Fixed

- `==` and `!=` between arrays compare element by element: an element whose difference overflowed made every element
  unequal (`ec.array([x, 1e308]) == ec.array([x, -1e308])` gave `[False, False]`). Arrays whose shapes cannot be
  broadcast raise `InputError` (a `ValueError`, as before).
- An operand given as a list of quantities of another model (`a @ [y]`, `ec.gamma(a, [y])`, `np.stack([a, [y]])`)
  merged the error sources of the two models (Γ = 4 instead of a refusal): it raises `ModelMismatchError`. A number
  `inf` or `nan` given to `np.stack` or `np.concatenate` went into the array: it raises `NonFiniteError`.
- `atan2(y, x)` where √(x² + y²) exceeds the largest float: its derivatives were 0 (Γ and the bias lost); x and y are
  now scaled by a power of two there. Elsewhere the floats are those of 0.3.2.
- `compare_methods(..., methods=["taylor2"])` and `taylor2_variance` with input biases: the variance was a sum of three
  terms that could cancel (a variance 0 instead of 0.5, or slightly negative); it is now a sum of squares, whose last
  bits can differ from those of 0.3.2 on ordinary data. Without input biases the floats are those of 0.3.2.
- `Model.correlated`, `covariance_matrix`, `correlation_matrix`, `QuantityArray.cov` and the diffusion of
  `BiasOperator`, with a covariance near the largest float: the symmetrisation ½(C + Cᵀ) overflowed, and every error
  was lost (Γ = 0, with two `RuntimeWarning` of NumPy), or the covariance was refused (`NonFiniteError`, or "the
  diffusion must be finite" for a finite diffusion). The halves are now added where the sum overflows; elsewhere the
  floats are those of 0.3.2 (G9).

### Documentation

- G9: a direction of a covariance whose eigenvalue falls below the tolerance of the factorisation is removed, and a
  later amplification makes the removal visible (unit variances and a correlation of 1 − 10⁻¹⁵ give
  Γ[10⁸(u − v)] = 0, not 19.98).
- What is not guaranteed: the dependency on a source of error is followed through the operations of layer 1 and the
  jets of a user's function in layers 2 and 3, not through `linalg` nor through the arrays that layers 2 and 3 build
  inside; its over-approximations are listed.

## 0.3.2 — 2026-12-17

Complex numbers are refused by name on every real path, and an energy by sampling warns of a heavy tail that is not
at one finite end. No result on real data changes: values, sharps, biases, standard errors, statuses and counts of
calls are those of 0.3.1, bit for bit.

### Fixed

- A complex number on a real path was truncated to its real part, with the `ComplexWarning` of NumPy as the only
  signal (lost when warnings are filtered), or refused by a bare `TypeError`. `compare_methods`, `sigma_points` and
  `monte_carlo` with `vectorized=True` returned the value and the variance of the real part of a complex function;
  `Model.correlated`, `wrap(n_outputs=…)` and its `gradient`, `hessian` and `step`, `sensitivities`, `BiasOperator`
  and `transport`, a power with a complex NumPy exponent, `limits.emergence`, `limits.weak_limits`,
  `limits.finite_form`, `limits.ou_semigroup`, germs, samplers and discrete laws, and in `structures` the energies,
  semigroups, checks, images, densities and supports did the same. An ordering comparison of a quantity with a
  complex NumPy number followed the lexicographic order of NumPy with no warning. All of them now raise the named
  error of the place (`InputError`, `ComparisonError`, `TransportError`, `GermError`,
  `UnsupportedOperationError`), whatever the warning filters, with a message that says "complex numbers are not
  supported". The type is read before any conversion: a complex number of imaginary part 0 is refused too, as
  `Model.input` already did. To carry a complex quantity, carry its real and imaginary parts as two real
  quantities (G62).

### Added

- `structures`: an energy by sampling whose terms seem to have a heavy tail that is not at one finite end of the law
  sampled (an infinite end, two ends at once, an interior point, a product of structures; estimated tail exponent
  below 1.2) gives a `StructureWarning`, and its `message` says so. The energy of e^{x²/4} under the normal law, which
  is infinite, gave a finite estimate and a standard error with no warning in 0.3.1. The value, the standard error,
  the status and the count of calls are unchanged (G63).

### Documentation

- The accuracy of a numerical Hessian of `wrap` that raises no warning is of the order of `hessian_rtol`, not of the
  rounding (`docs/GUARANTEES.md`, "What is not guaranteed").

## 0.3.1 — 2026-12-16

Warnings and readings found by the review of 0.3.0. No numerical result changes: values, sharps, biases, standard
errors and classings are those of 0.3.0, bit for bit; warnings, messages and labels are added, `wrap(...,
strict=True)` now refuses a corner within the step, and an energy by sampling of a function with a jump between two
draws is "not established" instead of "sampled" (G61). Every other status is that of 0.3.0.

### Added

- `TieWarning` (a `UserWarning`, at the root of the package): an ordering comparison (`<`, `<=`, `>`, `>=`, hence
  `max`, `min`, `sorted`) of two operands of equal value whose errors differ. The branch it selects keeps the error
  of one operand, which need not be the error of the result at a tie (`max(x, y)` at x = y can have a bias of order
  ε). The comparison itself is unchanged, and the check, made at the tied pairs only, never refuses it. In layer 3,
  which refuses the point of a corner of the function itself, a tie met in a reading at a point (`at`), not inside an
  integral, a check or a construction, is compared on its two sides: the warning is given where they differ (a
  coefficient Γ or a density, the map of an image) or where the check cannot follow the function (G55). Each public
  method of layer 3 classed a reading or a computation declares its scope (a reading, or a computation whose nodes
  stay quiet; descriptions, results, germs and laws inherit it), the innermost one deciding: a reading asked by the
  user's code reports, wherever it runs (in a callback of an integral, a decorator, a `functools.partial`, a
  property, a wrapper that forwards `__func__`, a task or a context copied there), and the package never removes a
  warning raised by the user's code nor changes the filters the user has chosen. This holds within one state of the
  scope: removing `errorcalculus._scope` from `sys.modules` and importing it again makes a second one, and objects of
  the two mixed in one computation can stay silent or report an internal tie (`docs/GUARANTEES.md`).
- `DegenerateFirstOrderWarning` (a `UserWarning`, at the root): `summary` at order 2 when the first-order standard
  deviation is below √(2/n)·|s·A_c|, a lower bound of the standard deviation of the second-order term it leaves out
  for Gaussian input errors (A_c the curvature part of the bias, n the number of error sources): a critical point,
  or an error that is not small against the curvature (G57).
- `wrap` without the gradient, with `check` or `strict`: a corner of the function within the step (`max(x, y)` at
  x = y, `abs` at 0), or a bend sharper than the step, gives a `NumericalDerivativeWarning`, or a
  `NumericalDerivativeError` with `strict=True`, from the evaluations already made (G56).
- `np.ndim`, `np.shape` and `np.size` (with `axis=None` or an integer axis) on a `QuantityArray`.
- `structures`: an energy by sampling in dimension 1 whose terms seem to have a heavy tail at a finite end of the
  support, where they keep growing toward the end (an infinite energy, such as the length of a random chord of the
  circle), gives a `StructureWarning`, and its `message` says so; its value, standard error and status are unchanged
  (G58). A heavy tail at an infinite end is not diagnosed (see the docstring of `energy`).
- `limits.Law.nodes(n)` of a law with a density: a rule of fewer intervals than the one checked when the law was built
  can be too coarse for the density (on [−π, π] with the density e^{cos t}, `nodes(4)` puts a weight of 1 − 2·10⁻¹³
  at 0, and E cos comes out as 1.000 instead of 0.446). When the mass it finds before renormalisation differs from
  that of the checked rule by more than 1e-10 relatively, a `LimitWarning` says so. The nodes and weights are
  unchanged; the docstring gives their number (at most n + 1 on each piece of the support) (G59).
- `limits.finite_form` by quadrature: a `LimitWarning` that advises `method="sampling"` when the value is below
  the exact lower bound ℰ_τ[f] ≥ (1 − e^{−τ/2}) Var f / τ, Var f on the same nodes (tanh(x/10⁻³) at τ = 10⁻⁴ gave
  7.7·10⁻⁷¹, the bound being about 0.5), or when every product of differences of the coupling vanishes at the points
  of the rule while the function is not constant on them (1{x > 0} at τ = 10⁻⁴, where the two rules agree on 0 and
  the exact value is 15.9). The values are unchanged (G60).
- `structures`: an energy by sampling in dimension 1 of a function with a jump between two draws (Γ[f] = 0 at
  every draw; where p c does not vanish, the energy is infinite), or with a layer thinner than the draws (tanh(x/10⁻⁶): 0 instead of 2.66·10⁵), gives a
  `StructureWarning` and the status "not established", found by the search of the quadrature between neighbouring
  draws, and its `message` says so; its value, standard error and count of calls are unchanged (G61).

### Changed

- `structures`: the detail of the assumption `regular_ends` says "probably not regular (by the probes p·c ~
  K·dist^α with α ≥ 1, so ∫ dx/(p c) = ∞ near this end), treated here as regular" at an end of estimated exponent
  1 ≤ α < 1.5 where p c has no positive limit; the classing is unchanged (G58).
- A notebook of day 1 (`docs/notebook-day1.md`), each printed value checked by a test.
- The docstring of `wrap` and the guarantees state that the derivatives given (`gradient`, `hessian`) are trusted,
  never compared with `func`: `check` and `strict` concern the numerical derivatives only.
- `structures` and `limits`: their warnings point at the line of the user's code that called the library, not at a
  line inside it.

### Fixed

- A warning turned into an exception by a filter (`-W error`, `warnings.simplefilter("error")`) now propagates out of
  layer 3 and of `symbolic`: the fallbacks that evaluate a function point by point after a vectorised attempt, or
  print a condition for a message, no longer catch it.
- The probes of `energy` (also with `method="sampling"`) no longer silence the warnings raised by the user's function
  under them; only the floating-point warnings of NumPy are muted there.

## 0.3.0 — 2026-12-11

Layer 3, the error structures, and an optional formal layer. The numerical results of layers 1 and 2 are unchanged,
bit for bit, with the default arguments.

### Migration from 0.2

- Nothing to change in code written for 0.2.1: the API of layers 1 and 2 is unchanged (one addition: `mean` and `std`
  of `limits.ou_semigroup`), and so are their results, bit for bit, with the default arguments.
- New modules: `errorcalculus.structures` (imported with the package) and `errorcalculus.symbolic` (never imported by
  `import errorcalculus`; it needs SymPy 1.12 or later: `pip install "errorcalculus[symbolic]"`). Their API is
  provisional (see the guarantees, "a provisional API").
- New exceptions at the root of the package: `StructureError`, `BoundaryError`, `SymbolicTraceError`, and the warning
  `StructureWarning` (a `UserWarning`); the three exceptions derive from `errorcalculus.ErrorCalculusError`.

### Added

- `errorcalculus.structures` (layer 3, provisional API), dimension 1: `ErrorStructure`, a law with a density, a
  carré du champ Γ[u] = c u′² and the drift deduced from the law; the three objects `local_bias` (the interior
  differential expression), `check_generator` (the weak form, with its boundary part and its interior singular part at
  declared kinks) and `bias` (the value of the generator, only for a function in its domain; `BoundaryError`
  otherwise); `domain` (the conditions of the domain, checked numerically, function by function), `energy`,
  `check_drift`, `flux`, `scaled`; the status of each hypothesis in `assumptions`. Factories `ornstein_uhlenbeck`
  (with its Mehler `semigroup`), `uniform` (gamma required: a constant Γ, or the structure without border terms),
  `jacobi`, `multiplicative`, `lognormal`. `domain` and `bias` take `kinks=`: a declared kink where f′ jumps refutes
  the membership (the weak bias has a mass there); a jump located between the nodes only leaves it undecided, since
  it cannot be told from a smooth layer narrower than the floating-point resolution.
- Structures from a density or a drift: `ErrorStructure.from_density(density, gamma, *, support, log=False,
  location=None, scale=None, normalize=True)` (the drift deduced from the law, c′ and (log p)′ by the engine; finite
  ends classed by the exponent of p c) and `ErrorStructure.from_drift(gamma, drift, *, support=...)` (the lemma of
  Bouleau 2003, p. 72–73, with its three conditions: normalisable with I ∈ L², finite energy of I, and the drift in
  L²(P), which the printed lemma omits; the potential ∫ 2a/c by Gauss–Legendre on geometric panels, checked).
  `multiplicative` takes a `limits.Law` with a density on ]0, ∞[.
- `limits.Law.from_density(density, *, support, log=False, location=None, scale=None, normalize=True)`: a law of
  dimension 1 given by a density up to a constant (or its logarithm), normalised by a double exponential rule
  (tanh-sinh, exp-sinh, sinh-sinh, checked with one node out of two), with draws by inversion of its distribution
  function, computed in the variable of the rule. Within 2²⁰ ulp of a finite end other than 0, where the floats are
  too coarse, the density is read at the rounded nodes and corrected for the rounding by the power of the distance it
  shows there (fitted and validated; an exponent ≤ −1 refuses the normalisation); below half a float of the end it is
  assumed to keep that power. A mass narrower than the floats near its location resolve (16 u |location|/scale > 1e-8)
  is not established; on a half-line, a location given farther than `scale` from the end splits the rule, and farther
  than 40 `scale` centres it. The draws check their table (panels against their halves, total mass 1 to 1e-8, mass
  within half a float of an end below 1e-6) and invert the tail beyond the rule as a power of the distance to a finite
  end, read against the density at three depths below the last node (the draws are refused when it departs from it:
  relative accuracy for small u holds as far as that power holds). The first floats inside an extrapolated end are read
  against the fitted power too. `centred` and `reduced` stay False when the moment is not established (heavy tails).
- Images: `ErrorStructure.image(func, *, inverse=None, branches=None, support=None)` and `ImageStructure` (Bouleau
  2003, § IV.1): a diffeomorphism onto a box (in dimension 1 the support is the image of the ends; in dimension ≥ 2 it
  is declared; the domain transported), or finitely many inverse branches with the support declared (Γ averaged over
  the branches, the bias when f∘X is in the domain of the source, an inclusion only); the inverse and the branches are
  checked at the nodes of the source, and again at each point asked (`TransportError`): an inverse may be wrong by
  1e-9 of the local scale of each coordinate of the source (the residual is brought back by the inverse of the Jacobian),
  plus the rounding of the evaluation, followed operation by operation (for functions written with `math`, a fixed
  margin of a few units of rounding at the scale of the source); the sign and the logarithm of the Jacobian are those of its floats, exactly. An image
  of a product by a map that acts coordinate by coordinate keeps the status of its coordinates, factor by factor.
  `image(matrix, shift=b)` gives the affine image of an Ornstein–Uhlenbeck structure or of a product of them (exact sums
  of the data, rounded once), with one row in this version.
- Dimension d ≥ 2: `ErrorStructure.from_density` on a bounded box (`support` a sequence of pairs, `gamma` a matrix),
  with the drift aⱼ = ½ Σᵢ (∂ᵢcᵢⱼ + cᵢⱼ ∂ᵢ log p), the minimal closure by default and the reflecting one declared by
  `assume=("reflecting_closure",)`; `check_generator` with the conormal boundary term ½∮ p g nᵀc∇f; `bias` refuses a
  function whose conormal flux (reflecting) or trace (minimal closure, where p c
  along the normal is positive or vanishes as a power below 1 of the distance) is not 0 at the
  nodes of the sides, direction by direction, beyond the rounding of its evaluation. A layer of the density along a side
  is refused, and a layer of an integrand leaves the integral "not established" (a graded rule along two normals of each
  side). `inputs` gives correlated inputs when Γ[I] is a full matrix.
- The bridge to layer 2: `ErrorStructure.germ(kind="tangent" | "mehler", extend=False)` (the tangent germ
  x + s a + √s L z; the Mehler germ of an Ornstein–Uhlenbeck structure, to the bit) and
  `ErrorStructure.points_function(f)`; these germs pickle.
- Products: `structures.product(*structures, weights=None, names=None)` and `ProductStructure` (Γ = Σ wₙ Γₙ, weights
  kept, nested products flattened with their effective weights; pointwise Γ and ℒ, the energy by the tensor rule of
  the factors (at most 20 000 nodes, a budget counted in calls of f), the bias by sections and only when declared in
  dimension ≥ 2; a product of one factor is its factor).
- The bridge to layer 1: `ErrorStructure.inputs(model, *, at, names=None, first_order=False)` (one input per
  coordinate, of variance Γ[I] and bias A[I] at the point `at`; a certified model is refused first; nothing is created when a
  check fails) and `ErrorStructure.bias_operator()` (a `BiasOperator` whose `apply` and `gamma` are those of the
  structure, to the bit).
- `ErrorStructure.energy` takes `method` ("auto", "quadrature", "sampling"), `budget` and `seed`; a sampled energy has
  the status "sampled". `ErrorStructure.law` and `ErrorStructure.sample`.
- Diagnostics of closability, without a verdict: `structures.hamza_report(density, gamma, *, support, grid=None,
  singular_points=())` (dimension 1: at each zero of p·c, declared or detected, the local exponent on each side, whether
  the slope is constant, the distances read, and what it says if p·c is a power there; a slope that drifts, as with a
  logarithm, or a positive minimum is "indeterminate") and `structures.FormEvaluation(law, form, *, core, quadrature)`, a declared form (local or not) on its
  own law, a `structures.Measure` (atoms, densities, curves, laws of the library), with `norm`, `energy` and
  `along(sequence, ns=..., pairs="far")`: norms, energies and energies of the differences over far pairs and tail
  windows. The tests give the sequences of Bouleau 2003, Examples III.26 and III.27 (p. 48–49; the limit energy of III.27
  is ½, the book prints "≥ 1"). The gradients of `FormEvaluation` follow which values depend on the point: an operand
  that does not depend on it adds no term (its derivative may overflow), and a branch decided at a tie of a quantity
  that depends on the point (`x if x >= 0 else -x` at 0) is refused, since a branch cannot be differentiated across its
  interface.
- The formal layer, `errorcalculus.symbolic` (optional: `pip install "errorcalculus[symbolic]"`, SymPy ≥ 1.12; never
  imported by `import errorcalculus`; expressions read by a closed grammar: symbols, finite numbers, π, e, sums,
  products, powers, a closed list of functions of one argument, and atan2): `LocalOperator(coords, *, diffusion, drift,
  domain, parameters)` with `gamma`,
  `local_bias` and `by_group` (C block diagonal only); `Formula` (an expression and its conditions: the declared domain
  and the conditions met in every input as received, collected before any simplification; `evaluate` refuses a point
  outside them, or a value that contradicts the assumptions of its symbol); numbers are exact (a float enters as the
  exact value of its binary); `expression(func, coords)`, a tracer of NumPy ufuncs and operators with a closed list of
  operations on traced values (`SymbolicTraceError` on any other path, such as a branch); `equal(f, g, *, domain)`
  (`True` only on a symbolic proof, `False` on a counterexample whose sign SymPy establishes, `None` otherwise);
  `structure_from_density`, `structure_from_drift` (dimension 1: the status of the three conditions of the corrected
  lemma; dimension d ≥ 2 on a box: the potential of c⁻¹(2a − div c), every condition shown on the whole box) and
  `SymbolicStructure.image` (simultaneous substitutions, maps acting coordinate by coordinate up to a permutation),
  with `to_numeric` to the structures of `errorcalculus.structures` (a condition received with an input — a declared
  domain, the conditions of a coefficient, of the density or of a map — is carried only when it is shown on the whole
  support, the members of a relation defined there).
- Exceptions `StructureError`, `BoundaryError`, `SymbolicTraceError` and the warning `StructureWarning`, at the root.
- `limits.ou_semigroup` takes `mean` and `std`: the semigroup of N(m, σ²); the defaults take the former path itself.

### Checked before release (layer 3)

- A change of f between two neighbouring nodes of the rule that its derivatives there do not account for (a jump of
  f, found by the trapezoid or, beside a cubic, by the corrected trapezoid and kept only if it persists when the
  interval is halved; or a layer thinner than the rule) leaves `domain`, `energy` and `check_generator` "not
  established"; at a declared kink, a jump of f itself leaves the kink undecided. A step function is no longer taken
  in the domain with a zero energy. A layer that no node sees stays out of reach of any rule of fixed nodes.
- `gamma`, `local_bias` and `flux`: where f decides a branch at a tie at the point (`x if x >= 0 else -x`), f is run
  on jets of order 2 on both sides of the interface and at the point itself; the jets must agree at the order the
  form needs, within a running bound of their rounding, or `NonDifferentiableError` is raised. A plateau joined in C²
  is accepted; |x|, max(x, 0), x|x| for `local_bias`, and a branch reserved to the point are refused. Limit: the two
  sides are compared along one direction, and a kink smaller than the rounding of the jets is not seen. The null form
  is never concluded from the nodes of a callable, in any dimension (a warning). A negative Γ, a matrix that is not positive semidefinite or a negative density read at a point is refused.
- Γ = c f′ g′ without intermediate underflow; `check_drift` scaled before its squares; the check grid of a product has
  at most 6⁶ nodes.
- `symbolic`: a condition with a member of unknown definition (`cot`, `log` with a base) is kept as received, through
  `to_numeric` and through an image (0·cot x is not cancelled); the negation of a relation is kept; a message never
  evaluates a pole. A connector with an undecided member is undecided; a disjunction is converted only once every
  member is shown defined on the support; the indices of a `Sum`, a `Product` or an `Integral` keep their scope.
- `energy(f, g, budget=n)`: the budget counts the calls of f and of g together. The error bound of ∂(x^y)/∂y includes the absolute error of a subnormal x^y.
- The running bound of the rounding of the jets at a tie follows one rule per operation, each checked against an
  oracle in 80 digits: each partial derivative is computed by its own formula and carries its own bound, so that a
  derivative that is structurally zero (the second derivative of a quotient in its numerator) gets no floor; a
  computed zero keeps the bound of its terms; the floor of a product is read on its factors, not on the rounded
  product (in dimension d ≥ 2, on the outer product of the masks); a value of a library function carries a floor of
  2⁻¹⁰²² for its own underflow (erfc(27) is 0 in SciPy), except an exact value at an exact 0 or 1 (sin 0, exp 0, 0^p);
  an exact zero coefficient adds no term to the jets or to their bounds (0 times an overflowing square gave NaN: a NaN
  component of the jets was not compared, so that a kink could be accepted, and a NaN bound demanded exact equality,
  so that a smooth join could be refused); the bounds of `hypot` and `atan2` are normalised before their products; the bounds
  themselves round upward and never underflow to 0. A product keeps the product of the uncertainties of its two
  factors (two computed zeros no longer make an exact zero); a quotient whose denominator may be wrong by as much as
  its value (cosh² overflowing under 1/cosh²), and a library function, a power, `hypot` or `atan2` of a term whose
  value or bound is not finite, get an infinite bound; a coefficient of value 0 adds no term to the value of a jet,
  whatever its bound (0 times an overflowing square is not NaN), while a bound that is not a number stays one and is
  never read as a floor; and a compared component whose value or bound is not finite resolves nothing: the point is
  refused even when the values on the two sides agree (two branches of 1e308·tanh(356 ± x) both had a zero derivative,
  and were accepted). The bounds of the outer products are computed by broadcasting. A jump found between two nodes is
  kept only if, after the halvings, its last gap stays above sixteen times the rounding of the last interval and above
  10⁻⁶ of the span of f; the limit is written in the guarantees.

### Documentation

- New pages: "Choosing Γ and A" (the three ways to give a structure, and the lemma of Bouleau 2003, p. 73,
  with the condition its proof needs), "Three meanings of a bias" (the interior expression, the weak form and the value of the
  generator, on the uniform law), "Images and products", and "Examples: thermodynamic fluctuations" (fluctuations of an
  ideal gas and of a van der Waals gas at order 1, the Fisher bound of the temperature); every value printed in them is
  checked by `tests/test_s20_docs.py`, against SymPy for the thermodynamic table.
- GUARANTEES: the layer 3 guarantees G42–G54 and their written limits.
- Citations corrected after a reading of the books: the reflecting closure in dimension d ≥ 2 is Example III.6, p. 36
  (not § III.3); Remark III.5 puts the C² functions with f′ = 0 at the ends in the domain; the hypothesis `closable`
  of `from_density` asks p·c ≥ 0, which may vanish inside, not p > 0; an infinite end is treated as not regular,
  which is said to fail for some densities.

## 0.2.1 — 2026-12-09

The numerical results of 0.2.0 are unchanged, bit for bit: this version adds a warning, changes the type of two
exceptions, and completes some messages.

### Added

- `weak_limits` warns (`LimitWarning`, "Mehler germ far from the law of X") when the germ comes from `mehler` and,
  at the largest scale, s·E[(X − m)²]/σ² > 1 on a coordinate, E computed by the rule of the law under quadrature and
  estimated on the draws under sampling: the check that `emergence` makes at a point, over the law of X (the same
  number for a law of one point). In 0.2.0, a law with mass a hundred σ from the mean of the germ gave biases and
  energies wrong by more than 1 % without any warning. The check is a precaution, not a bound: a small mass very far
  away, or one that the draws miss, can escape it (see the guarantees).

### Changed

- `weak_limits`: rounding indicators of the brackets that overflow while the brackets are finite (functions of huge
  values, or a law very far from the mean of a Mehler germ) now raise `NonFiniteError` instead of
  `InputError("rounding must be finite and non-negative")`. Migration: `NonFiniteError` is an `ArithmeticError`, not
  a `ValueError`; code that caught `InputError` or `ValueError` for this overflow should catch `NonFiniteError`.
  `fit_order` still raises `InputError` for an invalid `rounding` argument.
- `emergence` and `weak_limits`: under a germ of `mehler` whose drift check exceeds its threshold, the message of a
  `NonFiniteError` adds that possible cause and the largest scale to use; the exception is the same object, of the
  same class, and every other message is unchanged.

### Fixed

- `emergence` and `check_germ` let a bare `OverflowError` of Python escape when a rounding indicator overflowed
  (values of `func` near 1e200, or a point near 1e300): they raise `NonFiniteError`.

### Documentation

- Guarantees: the threshold of the warning "Mehler germ far from its mean" of `emergence`, s·(x − m)²/σ² > 1 at the
  largest scale, is now measured at largest scales of 1e-1, 1e-2, 1e-3 and 1e-4 (1 954 830 estimates against
  mpmath), and not only at 1e-2. It stays at 1: a threshold of 3 would have left errors of up to 76 % without a
  warning. Below it, the results left without a warning, with errors above their indicator and above 1e-4 relative,
  were all for functions that vary over a tenth of σ, by at most 1.18 times their indicator for largest scales of
  1e-2 and below; the guarantees say so, with the measurements behind the new warning of `weak_limits` (313 792
  estimates against exact averaged limits).

## 0.2.0 — 2026-12-06

This version adds the second layer of the library, `errorcalculus.limits`, and a certified mode for the first.

**Provisional API (0.2).** `errorcalculus.limits` is published for the first time. Its indicators are estimates and
numerical diagnostics, not certified bounds. Until the API review announced for 1.0, a minor version may change
exception types for unsupported combinations, default values, the strings of `method`, which conditions are notes and
which are warnings, and the thresholds of `check_germ` and of the rejection of an extrapolation; this changelog will
say so, with a migration note. Germs are not picklable in this version. Numerical results are covered by the
guarantees G25–G40; names of functions and of result fields are not expected to change.

### Added

- `errorcalculus.limits` (layer 2): from an error germ to (Γ, A), after N. Bouleau, *The Mathematics
  of Errors*, section 11.1. Laws of the error (`Law`: normal, uniform, exponential, signs, sigma points, discrete, or
  given by a sampler), germs (`Germ`, `additive`, `mehler`, and `Germ.from_inputs`, the germ of the inputs of a
  model), `emergence` by Gauss quadrature (the quotients E[Δ]/s and E[Δ²]/s at each scale, their limits extrapolated
  to s = 0 with error indicators, the measured order of convergence, a rounding indicator), and `fit_order`.
  Guarantees G25, G26, G33, G36, G37 and G40. For the germs of `additive`, `mehler` and `Germ.from_inputs`, increments
  lost in x + increment (x too large for them in double precision) are warned, and so is a Mehler germ far from its
  mean (s·(x − m)²/σ² > 1 at the largest scale: its drift is not small beside its noise, and Γ and A can be wrong
  with small indicators). The error indicators, their margin and their known silences are described in the
  guarantees.
- `errorcalculus.limits`, sampling: `emergence(method="sampling")` draws the same noise at every scale and estimates
  the quotients by antithetic pairs (symmetric noise), a linear control variate on the noise (centred noise) or plain
  means, with standard errors per scale, their covariance between scales in the fitted order and in the error
  indicator, and the extrapolation kept only when it reduces the estimated error; at least 400 samples for the
  symmetric laws of the library, 10⁴ otherwise; a `LimitWarning` when the kurtosis of the samples makes a standard
  error unreliable; the declared properties of a law given by a sampler are checked on the draws. `RandomFunction`
  (a random simulator F(x, ω), with the error along a path or that of the mean function), `Germ.from_sampler` (a germ
  given as a black box, such as the empirical approximation of Glivenko–Cantelli), and `check_germ` (the three
  conditions of an error germ at a point, and its regime: strongly random, weakly random, negligible — drift and
  variance both vanish faster than s, so that Γ = 0 and A = 0 at that gauge, with the regime at the observed gauge in
  a note — or not resolved, with a second sequence of scales; `GermReport.table()` prints the notes). Guarantees G34,
  G35, G38, G39, and the sampling parts of G33 and G40.
- `errorcalculus.limits`, rounding warnings: the natural size of A, against which a rounding indicator is called not
  small, no longer changes with the unit of x or of F; a function constant on the perturbed points is not warned (a
  note says so); the rounding indicator of Γ keeps the spacing of the floats near F(x) when every F(x̃) − F(x) rounds
  to 0.
- `errorcalculus.limits`, averaged limits and finite forms: `weak_limits` (the brackets averaged over a law of x: the
  theoretical, practical, symmetric and singular biases of φ against a test function χ, the energy ℰ[φ, χ], the
  variances weighted by ψ, and the fourth moment of Δφ, with their limits, indicators, orders and, under sampling,
  standard errors; by the tensor quadrature of the law and the noise, or by sampling with antithetic pairs, the noise
  integrated for each draw, or plain means; a discontinuous germ such as a graduation is averaged by sampling, and has
  an averaged limit where it has none at a point), `WeakLimits`, `MehlerGauge` (time, quadratic gauge and correlation
  of a Mehler coupling, composition), `finite_form` (ℰ_τ of the Ornstein–Uhlenbeck semigroup of a normal law, with a
  warning when the quadrature does not settle, when the rule cannot be checked, or when rounding or lost increments
  spoil the differences) and `ou_semigroup` (P_τ f at a point). Under quadrature, `weak_limits` warns when the
  brackets fall faster than the germ allows (a function with a corner that the rule no longer sees), and `"auto"`
  samples when the rule would be too coarse to be checked. `Law.nodes` refuses a Gauss rule that is not finite in
  double precision (Gauss–Laguerre beyond 180 nodes). Guarantees G27–G32 and the averaged part of G39.
- `errorcalculus.limits`, after a review: `check_germ` checks (T1) on every coordinate of the drift (new field
  `GermReport.drift_orders`) and (T2) on every diagonal entry, gives no regime to a germ that is not local ((T3) not
  seen) or whose increments are lost in x + increment (with a `LimitWarning`), and calls a drift limit 0 only within
  the error of its Richardson step (a drift with a small non-zero limit is weakly random, not negligible); without a
  declared expansion, a slow observed order (below 0.5 in s) sets the error indicator, with a note; under quadrature,
  an extrapolation that moves the limit by more than max(10³, 3 R*) times the error of the value at the smallest
  scale (R* that ratio for a pure power of the scales) is rejected and warned, with an indicator that covers both
  readings; the same `SeedSequence` gives the same draws at every call; `Emergence.table()` says which of
  A and Γ is extrapolated; the arrays of `ScaleResult`, `OrderFit` and `GermReport` are read-only, also after
  pickling; `Law.discrete` judges `centred` and `reduced` coordinate by coordinate.
- `errorcalculus.limits`, contracts of the first release. **Provisional API**: until the API review announced for
  1.0, a minor version may change exception types for unsupported combinations, default values, the strings of
  `method`, which conditions are notes and which are warnings, and the thresholds of `check_germ` and of the
  rejection of an extrapolation (with a migration note here); names of functions and of result fields are not
  expected to change. Germs are not picklable (their factories hold closures): pass the parameters and the seed to
  separate processes. `check_germ` checks the Richardson step of the drift against the step one scale earlier, at
  the order fitted without the smallest scale; when they disagree, or with three scales only, a drift that would be
  negligible is "not resolved". `GermReport.drift_limit` and `drift_limit_radius` give the drift limit and the radius
  within which it is called 0; under sampling, "negligible" means a drift limit not distinguished from 0 at that
  radius (about 4 standard errors), which does not exclude a drift below it. A germ without noise reports the method
  `"quadrature"`. The threshold of the extrapolation rejection is max(10³, 3 R*) (above); its message names an
  empirical criterion of stability and its possible causes. A quadrature asked of a law or of a germ given by a
  sampler raises `InputError` (`GermError` is kept for invalid germs and laws and for properties they do not
  declare). `emergence` keeps no samples by default (`keep_samples=True` keeps them); `Emergence.limit_stderrs`
  gives the sampling standard error of each retained limit; a quadrature rule of fewer than 4 nodes, which is not
  checked, is warned (`LimitWarning`) in `emergence` as in `weak_limits` and `finite_form`;
  `finite_form(full_output=True)` returns a `FiniteFormResult` (value, method, standard error, gap of the check of
  the rule, rounding, notes); `ou_semigroup` checks its rule against half the nodes and warns when they differ.
- `GermError` (an invalid germ or law) and `LimitWarning` (a scale below the rounding floor, an order below that of
  the declared expansion, a quadrature that does not settle, an extrapolation rejected, lost increments), exported at
  the top level.
- A certified mode, `Model(certified=True)` (guarantee G41): every output of a certified operation (value, each
  coefficient of the sharp, bias, each term of the bias breakdown) is the floating-point number nearest to the exact
  value of its rule, the operands taken as exact. Certified: the independent inputs, −x, x + y, x − y, x ± c, c·x
  (c a number or an array of numbers that are floats exactly), the structural operations on arrays; x·y, x/y, x/c,
  c/x, `x**k` for an integer k, `sum`, `mean`, `@` (`np.matmul`, `np.dot`) and `log`, on quantities and on arrays,
  computed exactly on integers (the value of `log` from integer bounds of ln x tightened until they round to the
  same float); and `linalg.solve`, `inv` and `det`, computed exactly
  from the integer form of the matrix (`det` and its sharp without any division, its bias with one); each output is
  rounded once. Any other operation (correlated inputs included) raises the new `UncertifiedError` (a subclass of
  `NonFiniteError`), as do a number that is not exactly a float (through the operators, the NumPy functions or an
  array of numbers) and a matrix whose exact computation exceeds the budget of the mode; a number operand
  that is not finite raises `NonFiniteError`. `Model.certified` reads the mode.
- The certified mode also covers the functions (`exp`, `expm1`, `log1p`, `log2`, `log10`, `sqrt`, `sin`, `cos`,
  `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `erf`, `erfc`, `abs`, `atan2`,
  `hypot`, and their NumPy ufuncs), the powers `x**p` for any float p, `x**y` and `c**y` with a quantity exponent, and
  `wrap` given its gradient (and its Hessian at order 2), whose numbers are taken as exact. Each output is computed
  from integer bounds of e^x, ln x, π, sin x, cos x, atan, erf..., tightened until both bounds round to the same
  float; exact cases (a perfect square, a rational power, a power halfway between two floats, log2 of 2^k, log10 of
  10^k) are computed exactly; an output far below the smallest float is a zero with the sign of the exact value.
  `wrap` without its derivatives still raises `UncertifiedError`, as does an output of `erf` or `erfc` whose bounds
  would not separate at 2^16 bits, and an output far below 2^-(2^19) whose terms have opposite signs (the bias of
  `tanh` beyond |x| ≈ 1.8·10^5). A power `x**k` with a large integer k, refused before beyond a budget, is now
  computed.
- Signed zeros in the certified mode: a value that is exactly 0 carries the sign that IEEE 754 gives to the
  operation, as in the default mode (x·y and x/y by the exclusive or of the signs, `(−0)**3` = −0, sqrt(−0) = −0,
  f(±0) = ±0 for the odd functions, atan2(±0, x > 0) = ±0); `x * 2.0` and `x * y` with y = 2 now give the same zero.
  The exact zeros of the sharp, of the bias and its breakdown, of `sum`, `mean`, `@` and of `linalg` are +0.

### Fixed

- `linalg.det` at extreme scales: when an intermediate result of the formulas of its derivatives is not a normal
  number (an entry of the inverse of the equilibrated matrix, a scaled sharp or bias, a product of a trace, a trace,
  the curvature, a product by the determinant), the outputs concerned (the sharp source by source; the bias and its
  breakdown together) are now computed exactly from the integer adjugate of the matrix and rounded once, instead of
  being returned without their digits (a curvature of 2^1000 came out as 0 or inf, a bias of 2^-400 as 0). On
  ordinary inputs the results of 0.1.5 are kept, bit for bit. Above order 32, if the exact computation is too costly,
  such a determinant raises `NonFiniteError`. An output that loses its digits to the rounding of the floating-point
  inverse, without any intermediate result out of range (a cofactor that vanishes, entries of very different
  scales), is unchanged: the certified mode computes it exactly (see the guarantees).
- Certified mode with NumPy older than 1.25: `linalg.solve` with the bias, on inputs that carry no source of error,
  raised `TypeError`, and `@` over an empty inner axis could too; these empty sums are now exact zeros, whatever the
  NumPy version. Other results are unchanged, bit for bit.

### Known limitations

- `errorcalculus.limits`: the error indicators are estimates, not bounds (see the guarantees). Under the Mehler germ
  far from its mean the results of `emergence` are warned, not corrected: use scales with s·(x − m)²/σ² below 1;
  `weak_limits` does not make this check.
- The averaged brackets of `weak_limits` under sampling, at the smallest number of draws admitted, have
  underestimated standard errors for test functions with a heavy tail under the law (see the guarantees).

## 0.1.5 — 2026-12-05

### Fixed

- `linalg.solve` and `inv`: a column that the check of the componentwise backward error sends to the refinement is
  now the exact solution of the system as formed, rounded once: each entry is the floating-point number nearest to
  it, and an entry that is exactly 0 comes out as 0. In 0.1.4, above order 8, such an entry could come out as a
  rounding noise far below the other entries (from 1e-34 to 1e-137 next to 1). The exact solution is computed from
  the exact right-hand side by a fraction-free LU factorisation of the integer form of the matrix, done once per
  matrix (in place of an inverse computed on fractions, from 5 to 10 times slower), and, when the refinement of a
  quantity with many sources solves many columns of one matrix, by the integer adjugate built once from that
  factorisation (the same results). It is used up to order 8, and
  above while its estimated cost stays small (sparse integer matrices up to order about 100); otherwise the
  floating-point refinement of 0.1.4 is tried first, and the columns that it does not settle are solved exactly, as
  the rational retry of 0.1.4 did, up to order 32 (16 for a column with an entry, a term or a product out of range,
  or for a matrix whose entries underflow once scaled).
- `linalg.solve` and `inv`, results below 2^-1022: a refined entry was rounded twice, to 53 bits and then to the
  subnormal grid, and could be one subnormal step off, or 0 instead of 2^-1074; it is now rounded once.
- `linalg.solve(a, a)` and `inv` of sparse integer matrices of order 48 to 64: faster than 0.1.4, mostly through the
  exact path, also because the products of the right-hand side are formed without `einsum` (the same bits).

### Changed

- Columns accepted by the check are unchanged, bit for bit (as in 0.1.3). A refined entry that is exactly 0 is
  now +0 (0.1.4 could give -0).

### Documentation

- Concepts, "The scale": a warning on the two ways of declaring inputs (physical units at gauge 1, or Bouleau's
  convention with Γ and A free of the gauge and `scale=ε**2`), on the ε⁴ obtained by mixing them, and on keeping Γ
  normalised and the weights explicit when the gauge or the number of error sources goes to a limit.

## 0.1.4 — 2026-12-04

### Fixed

- `linalg.solve` and `inv`: the factorisation of the equilibrated matrix has its own pivots, and an entry of that
  matrix far below its row can underflow; for a matrix and a right-hand side whose entries span much of the range, a
  component of the solution (its value as well as its error) could then lose its digits without an error, while
  `numpy.linalg.solve` was right (x₀ = 2^-120 instead of −2^1020). Each solve is now checked by its componentwise
  backward error, computed from the entries of the matrix as given; where it exceeds 2^-30, the solution is refined
  from an exact residual (the iterative refinement of LAPACK's xGERFS: each product of an entry and a component formed
  exactly, as integers), up to order 8 with the exact inverse applied to the exact residual, which gives the exact
  solution rounded once. A refined solution is returned only after an exact check of its backward error. A
  column whose refinement does not settle is refined again with the exact inverse applied to the exact residual, up
  to order 32 (16 for a column with an entry, a term or a product out of range); above order 32, for a matrix of ordinary scale (its non-zero entries within a factor 2^100 of each other), a column whose normwise backward error is at most 2^-30 is returned as refined; otherwise the solve
  raises `NonFiniteError`, unless the factorisation's result has an exact componentwise backward error of at most
  2^-30.
- `linalg.solve` and `inv`, extreme scales: a right-hand side 2^1000 times smaller than its row was solved from a
  subnormal number (value, standard deviation and bias 2.27 % off); a column of the right-hand side out of range is
  now summed exactly row by row, then split by linearity into bands of 2^1000, each solved with its own scaling, and a
  right-hand side whose terms cancel beyond the range keeps its small terms. The solution is kept as mantissas and
  exponents for the terms formed from it, so that the sharp and the curvature of a solution below the range
  (x = 2^-1600 with a curvature of 2^-800) keep their digits. For a column with an entry out of the normal range in
  the units of the matrix, the check of the backward error also bounds the rounding of the right-hand side as formed
  (2^799 − (2^799 + 2^-601) = 0), and measures the error against the right-hand side as formed rather than against
  the sum of the absolute values of its terms.
- `summary` when Γ itself is out of the floating-point range while s·Γ is not: the variance and the standard deviation
  are formed with an extended exponent (0.1.3 refused a Γ that overflows, and lost the digits of a subnormal Γ), and
  so is a standard deviation whose norm overflows, or was rounded as a subnormal number before the scale brought it
  back (an error of 15 %).
- `.std` of a quantity or an array raises `NonFiniteError` when √Γ exceeds the largest float (it returned inf);
  `summary` at a smaller scale still gives √(s·Γ). The variance contribution of a group that overflows raises
  `NonFiniteError` (it raised `OverflowError` from the float sum). A bias contribution of a group whose partial sums
  overflow while the sum does not is summed exactly (it raised `OverflowError`); `NonFiniteError` is raised only when
  the contribution itself is not finite.
- Ordinary inputs give the same results as in 0.1.3, bit for bit, except the solves whose componentwise backward
  error exceeds 2^-30: those are refined. This happens at ordinary scales too, typically for small integer matrices
  whose solution has components that are exactly 0 (computed as 1e-17 by the factorisation, in a row whose exact
  terms all vanish): up to order 32, a column of `solve(a, a)` refined in rational arithmetic is then the column
  of the identity, exactly. On more than 24 000 calls with sparse integer matrices up to order 64, measured against
  exact rationals, a fifth to a third change in their last bits, and no value comes out further from the exact
  one, except entries that are exactly 0 above order 8: the correction by the factorisation is rounded there, and
  such an entry can come out as a noise far below the other entries (from 1e-34 to 1e-137 next to 1, where 0.1.3
  happened to give 0); sharps and biases change at the level of their own rounding. The extended exponents of
  `summary` are used only where Γ or the norm of the sharp is out of the normal range.

### Known limitations

- Extreme scales elsewhere than in `linalg.solve`, `inv` and the readings above are as in 0.1.3: results are checked
  to be finite, not to keep their digits through every intermediate result. A derivative or a squared sharp beyond
  the floating-point range can make a result wrong without an error (`sqrt`, `log`, `hypot`, `tanh`, `atan` with
  standard deviations near 2^±500; `linalg.det` with entries and sharps of very different exponents; `wrap` and
  `matmul` with products that underflow); terms of the bias of `wrap` that overflow and cancel raise `ValueError`
  from the float sum. Keeping the digits there, with a certified accuracy, is planned for a later version.
- Where entries of the equilibrated matrix underflowed (a row of the matrix spanning more than the floating-point
  range), or above order 8 where a component that is exactly 0 is computed as a rounding noise, the refinement of
  `linalg.solve` by the factorisation may not settle; it is then done again in rational arithmetic, up to order 32
  (16 for a column with an entry out of range). Beyond these orders, a column of a matrix of ordinary scale is
  returned where its normwise backward error is at most 2^-30 (this is what is guaranteed; on the cases measured
  the error was at the level of ε, but a small component can be less accurate than its componentwise bound); any other such solve is refused with
  `NonFiniteError` (a matrix of order above 16 whose entries span the range, for instance), where 0.1.3 returned a
  result that could be wrong. The refinement has a cost: about 0.5 s for `solve(a, a)` with a sparse integer matrix
  of order 32; up to about 10 s for `inv` or `solve(a, a)` of a sparse integer matrix of order 48 whose solution
  has exact zeros (each such column runs the 8 steps of the refinement before its normwise check); from 2 to 14 s
  at order 12 to 16 when the entries span 2^±1000; and, for a dense matrix with many
  uncertain entries, one refined column per source: `inv` of a 32 × 32 matrix with 684 uncertain entries takes about
  6 s at order 1 and 18 s at order 2 with the breakdown of the bias (0.14 s and 0.53 s in 0.1.3).
- A solve whose componentwise backward error is at most 2^-30 is kept as the factorisation gives it, bit for bit as
  in 0.1.3: a small component can then be less accurate than n ε (|a⁻¹||a||x|)ᵢ, by up to the growth of the
  factorisation (the bound of LU with |L||U| in place of |a|), without an error. This is a rounding effect at
  ordinary scales, not an underflow or overflow. Likewise, a right-hand side of the sharp or of the bias of `solve`
  that cancels at ordinary scales is formed in floating point, as in 0.1.3: with a = [[1 + 2^40 t, 2^-40 t], [0, 1]]
  and b = [1 + 2^40 t, 2^-20], the sharp −2^-60 and the bias 2^-20 of x₀ come out 0. A product counts as ordinary
  when its rounded value is a normal number: (1 − 2^-104) 2^-1022, rounded to the smallest normal number, does.
- Γ, the covariance matrix and the contributions are exactly rounded sums of products rounded one by one, as in
  0.1.3: a normal sum of products that underflowed one by one keeps only the digits of those products.

### Tests

- `tests/test_g17_extreme_scales.py`: `linalg.solve` with right-hand sides and matrices whose entries span the range,
  components of a solution swamped after equilibration, solutions below the range, right-hand sides that cancel
  beyond the range or when formed, the refinement and its exact check, against exact rationals; `summary` with Γ out
  of range, `.std` beyond the largest float, contributions of a group whose sums overflow; small integer matrices
  (solve, inv, `solve(a, a)` up to order 12, the Hessian of `sensitivities` through `solve`) against exact rationals;
  an order-10 matrix spanning 2^-474 to 2^499, and Wilkinson's growth matrix next to an integer block: right or
  refused, never wrong; `solve(a, a)` above order 32 (a 5-point Laplacian of order 36, sparse integer matrices of
  order 40 and 48).

## 0.1.3 — 2026-12-03

### Fixed

- `linalg.det`: the determinant of the equilibrated matrix was formed as a number before its exponent was restored. When
  it fell in the subnormal range, the result (value, sharp, bias) was wrong without an error, by up to several per cent
  near the bottom of the range; below that range, or above the largest float, a representable determinant was refused
  with `NonFiniteError` (the identity of order 1100). This happens when the rows and columns of the matrix span a
  wide range of scales (a 4 × 4 matrix with κ_s = 1 and entries from 1 to 2^534 returned 1.25 instead of 1.21), in
  large matrices (the identity of order 1100), or in matrices made of many ill-conditioned blocks (n = 50). The other
  results are unchanged.

### Known limitations

- A determinant within a rounding error of the smallest normal number, or of the largest float, may be refused with
  `NonFiniteError`, as before; one such case accepted by 0.1.2 is now refused.
- At extreme scales, an intermediate result that underflows or overflows can still make a result wrong without an
  error: a sharp or a bias about 2^1000 times smaller than the value it belongs to (`linalg.solve`, `linalg.det`), or
  derivatives and squared sharps beyond the floating-point range (`sqrt`, `log`, `hypot`, `tanh`, `atan` with standard
  deviations near 2^±500). This was already the case in 0.1.2; a check of the intermediate results will come in a
  later version.

### Tests

- The split of the bias by source through `matmul`, `wrap`, `sum`, `mean`, `stack`, `concatenate` and `linalg.inv`, of
  quantities that already carry a curvature: it was only tested on inputs.

## 0.1.2 — 2026-12-03

No change in the computations: tests, documentation and publication.

### Tests

- `linalg.solve` with a right-hand side that shares the error sources of `a`: `solve(a, aᵀ)`, whose bias holds a
  non-zero covariation term g (it is 0 in `solve(a, a)`), against differences of a⁻¹aᵀ at 100 digits; matrix and vector
  right-hand sides, and the split of the bias by source. The bound on the bias of `solve(a, a)` is now relative to the
  terms that cancel.
- `linalg.solve` and `linalg.det` of matrices that are themselves non-linear functions of the inputs: the split of the
  bias by source was only tested on inputs.
- The factor L that the oracles of G1, G14 and G15 (folx) take from the sharps of the inputs is checked against the
  declared covariance, L Lᵀ = C.
- G20: the scale of an entry is the sum of the absolute values of the terms of the chain rule on the expression as
  written, and no longer depends on the simplifications of sympy; a case whose derivatives cancel up to rounding.
- `docs/api.md` is compared with the public names, and its list of exceptions with `errors.__all__`.
- No comparison relies any more on the default tolerances of `numpy.allclose`.

### Documentation and publication

- The `release` workflow runs the whole `ci` workflow on the tagged commit, and publishes only if it succeeds.
- The documentation builds when docs.python.org or numpy.org does not answer (the references it needs are
  kept in `docs/_inventories/`).
- `CONTRIBUTING.md`: `inspect.getsource` does not find the source of the exceptions, an accepted consequence of their
  public module name.

## 0.1.1 — 2026-12-03

### Fixed

- `compare.monte_carlo` (and the `"monte_carlo"` method of `compare_methods`): under antithetic pairs (laws
  `"normal"` and `"uniform"`) the variance was Σ(v − v̄)²/(2P − 1) over the 2P samples, whose expectation is
  σ²(2P − 1 − ρ)/(2P − 1), ρ the correlation within a pair: a relative bias of −ρ/(2P − 1), at most 0.25 % at
  `n_samples = 400` and about 1e-6 at the default `n_samples`. The estimate is now unbiased,
  Σ(v − v̄)²/(2P) + s²/P with s² the empirical variance of the P pair means; the variances of the batches that
  give the standard error use the same estimate. Independent draws (a user-supplied law) are unchanged.
- `linalg.solve` (hence `inv`): the right-hand sides of the sharp and the bias (b♯ − a♯x, A[b] − A[a]x − g) were
  formed before the scaling of the rows; with a row of `a` in subnormal units the products lost digits and the sharp
  and the bias of the solution were wrong (by 0.4 % and 1 % in a 2 × 2 example), without any error. Each product
  (a♯ᵢⱼ xⱼ, A[a]ᵢⱼ xⱼ, …) is now formed with a single scaling, its row's included, so that neither a row in tiny units
  nor a row in huge units (a small entry times a large xⱼ) loses digits before the scaling.

### Changed

- The exceptions and the warning carry their public name, `errorcalculus.<Name>` (`__module__`), in tracebacks,
  the documentation and pickle; they are documented under that name.

### Documentation and tests

- Cross-references to Python and NumPy through intersphinx; the documentation builds with `sphinx -n -W`
  (every reference resolved), in the CI and on Read the Docs.
- Releases are published to PyPI by trusted publishing, from the `release` workflow, when a tag is pushed.
- Independent oracles (sympy) for the gradient and the Hessian in the tests of `taylor2` and of the parity with
  folx; tolerances at the scale of each term in the Hessian test across the engine; `linalg`: bias of
  `solve(a, a)`, invariance of the decisions under a change of units at order 2 and through `inv`, and matrices
  whose entries span more than the floating-point range.
- Tests compared with `pytest.approx` without an explicit absolute tolerance, whose default (1e-12) made some checks
  of small values vacuous; every such comparison now states `abs=0.0`. One expected value, hidden by that default,
  was wrong in the test (the error of a determinant: √6, not √5); the library was right.

## 0.1.0 — 2026-12-03

First release: layer 1 of the library, the error calculus in finite dimension.

- `Model(order=1 | 2)`: a registry of error sources and the order of the calculus (mandatory). Independent inputs
  (`input`, `input_array`) and correlated inputs (`correlated`: Cholesky, or a spectral factorisation of the
  correlation matrix for a singular covariance). Input biases are declared at order 2; an undeclared bias is taken as
  zero and reported (`assumed_zero_bias`), or refused with `require_bias=True`.
- `Quantity` and `QuantityArray` (NumPy protocols for the supported ufuncs and functions): value, sharp, error
  variance Γ, standard deviation, bias A (order 2; `FirstOrderError` at order 1).
- 23 elementary functions with explicit domain rules (`DomainError`, `NonDifferentiableError`, `NonFiniteError`:
  never a nan or an inf returned in silence).
- `linalg.solve`, `linalg.inv`, `linalg.det`, computed on a matrix equilibrated by powers of 2, refused above a
  scaled condition number κ_s = ρ(|a⁻¹||a|) of 1/(100 ε).
- `wrap` (user functions with given or numerical derivatives, checked by step halving) and `sensitivities` (exact
  gradient and Hessian, the latter by a paired mode of the engine).
- Readings: `gamma`, `covariance_matrix`, `correlation_matrix`, `contributions` (error variance by group or source;
  bias by source with `bias_breakdown=True`), `summary(scale=s)`.
- `BiasOperator`: the bias operator on functions, `gamma_via_bias`, transport by a diffeomorphism.
- `compare_methods` and `errorcalculus.compare`: error calculus, first order, sensitivities, sigma points, Monte Carlo
  and second-order Taylor moments of the same model.
- Guarantees G1–G24, each with its test file ([docs/GUARANTEES.md](docs/GUARANTEES.md)); parity with
  `uncertainties`, GTC, soerp and folx (G15).
