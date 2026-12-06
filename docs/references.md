# References

- **Bouleau 2003.** N. Bouleau, *Error Calculus for Finance and Physics: The Language of Dirichlet Forms*, de Gruyter
  Expositions in Mathematics 37, Walter de Gruyter, Berlin, 2003. ISBN 3-11-018036-7, doi:10.1515/9783110199291.
  Cited: chap. I § 2.1, p. 3 (error variance and bias at a gauge ε); chap. II, eq. (13), p. 27 (Γ from the
  generator); chap. II–III (generator and error structures); chap. V § 1.2, p. 71, and the preface (classification of
  error calculi); chap. V § 2, p. 78–80 (gradient and sharp).
- **Bouleau 2021.** N. Bouleau, *The Mathematics of Errors*, Springer, Cham, 2021, doi:10.1007/978-3-030-88575-5.
  Cited: chap. 4, p. 41–44 (weakly and strongly random errors); chap. 10, p. 209–210 and 215 (the theoretical,
  practical, symmetric and singular biases), section 10.2 (the empirical approximation of Glivenko–Cantelli);
  section 11.1, "The Bias Simulated by Clusters", p. 249–251 (estimating the bias by drawing points in a neighbourhood
  of x; chapter doi:10.1007/978-3-030-88575-5_11); section 18.2.1, p. 406 (which distribution to take for the
  points, left open). A French version: N. Bouleau, *Théorie des erreurs*, Spartacus-IDH, 2019.
- **Li et al. 2024.** R. Li, H. Ye, D. Jiang, X. Wen, C. Wang, Z. Li, X. Li, D. He, J. Chen, W. Ren, L. Wang,
  "A computational framework for neural network-based variational Monte Carlo with Forward Laplacian",
  *Nature Machine Intelligence* 6(2), 209–219, 2024, doi:10.1038/s42256-024-00794-x (preprint arXiv:2307.08214, 2023,
  § 4.2). The forward recursion of value, gradient and Laplacian.
- **Bauer 1963.** F. L. Bauer, "Optimally scaled matrices", *Numerische Mathematik* 5, 73–87, 1963,
  doi:10.1007/BF01385880. Theorem Ia, p. 79: the minimum of the condition number in the maximum norm over diagonal
  scalings D₁ A D₂ is the Perron root of |A||A⁻¹|.
- **Julier and Uhlmann 2004.** S. J. Julier, J. K. Uhlmann, "Unscented filtering and nonlinear estimation",
  *Proceedings of the IEEE* 92(3), 401–422, 2004, doi:10.1109/JPROC.2003.823141.
- **GUM.** JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of uncertainty in measurement*.
  5.1.2, note: the higher-order terms of the combined variance, with third derivatives.
- **JCGM 101.** JCGM 101:2008, *Evaluation of measurement data — Supplement 1 to the "Guide to the expression of
  uncertainty in measurement" — Propagation of distributions using a Monte Carlo method*. 7.6: the standard
  uncertainty from the centred sample variance (divisor M − 1).

Software compared in the tests: `uncertainties`, GTC (GUM Tree Calculator), soerp, folx.
