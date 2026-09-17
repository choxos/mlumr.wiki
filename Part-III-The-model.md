[Contents](Mathematical-Foundations) | Previous: [Part II: The indirect comparison problem](Part-II-The-indirect-comparison-problem) | Next: [Part IV: What mlumr reports](Part-IV-What-mlumr-reports)

# Part III: The ML-UMR model

<a id="sec-stc-to-mlumr"></a>

# 8 From STC and ML-NMR to ML-UMR

<a id="sec-stc-trap"></a>

## 8.1 Simulated treatment comparison and the plug-in bias

The oldest regression-based answer to Part II’s problem is the
**simulated treatment comparison** (STC) ([D. M. Phillippo et al.
2016](Appendices#ref-Phillippo2016); [Ren et al. 2024](Appendices#ref-Ren2024)): fit the GLM
of [Equation 13](Part-I-Foundations#eq-ipd) to the index
IPD, then predict what the index treatment would have done in the
comparator population, and contrast that with the comparator’s published
result. Predicting into another population by evaluating a fitted
outcome model and averaging predictions is **G-computation**, a standard
tool of causal inference.
[Section 16](Part-V-Computation-benchmarks-and-diagnostics#sec-benchmarks) describes
the package’s one-arm implementation in detail and distinguishes it from
the two-arm G-computation of Remiro-Azocar, Heath, and Baio
([2022](Appendices#ref-RemiroAzocar2022)).

The difficulty is in *how* the prediction is made. The published
baseline table gives covariate *means*, so the tempting shortcut is to
plug the mean covariate vector $`\bar x_{\mathrm{cmp}}`$ into the model:

```math
\text{plug-in prediction} \;=\;
g^{-1}\big(\hat\mu + \bar{x}_{\mathrm{cmp}}^\top \hat\beta\big).
```

But the population’s average outcome is the average of *each patient’s*
outcome,

```math
\text{actual average outcome} \;=\;
\mathbb{E}_{x \sim f_{\mathrm{cmp}}}\Big[
g^{-1}\big(\hat\mu + x^\top \hat\beta\big)\Big],
```

and by Jensen’s inequality
([Section 2.5](Part-I-Foundations#sec-jensen)) these differ
whenever $`g^{-1}`$ is curved and the population is heterogeneous. In the
worked numbers of
[Section 2.5](Part-I-Foundations#sec-jensen) the two
answers were $`0.731`$ and $`0.690`$: a gap of $`0.041`$ in absolute response
probability, caused by the plug-in shortcut alone. That gap is the
reason the integration machinery of
[Section 9](#sec-integration) is
required. The current `stc()` requires an integration distribution for
nonlinear links and uses aggregate means directly only for the normal
identity-link special case.

<a id="sec-mlnmr-idea"></a>

## 8.2 The ML-NMR idea: match the summary to the averaged model

Multilevel network meta-regression ([D. M. Phillippo et al.
2020](Appendices#ref-Phillippo2020); [David M. Phillippo
2019](Appendices#ref-PhillippoThesis2019)) removed this bias by changing *what is
matched to the aggregate data*. Instead of matching the published
summary to a plug-in prediction, match it to the individual-level model
**averaged over the covariate distribution**: the AgD likelihood is
written in terms of

<a id="eq-agd"></a>

```math
\bar\theta_{\mathrm{cmp}}
\;=\; \int g^{-1}\big(\mu_{\mathrm{cmp}} + x^\top \beta\big)\,
       f_{\mathrm{cmp}}(x)\, \mathrm{d}x
\;\approx\; \frac{1}{M} \sum_{m=1}^{M}
       g^{-1}\big(\mu_{\mathrm{cmp}} + \tilde{x}_m^\top \beta\big),
 \qquad(21)
```

where $`f_{\mathrm{cmp}}`$ is the comparator population’s covariate
density (reconstructed from its published baseline table) and
$`\tilde{x}_1, \dots, \tilde{x}_M`$ are integration points representing
it. The right-hand approximation is exactly the “weighted average as a
plain mean of $`M`$ numbers” promised in
[Section 2.4](Part-I-Foundations#sec-expectation).

Read [Equation 21](#eq-agd) term by term:

- $`g^{-1}(\mu_{\mathrm{cmp}} + x^\top \beta)`$ is the model’s expected
  outcome for one comparator patient with covariates $`x`$: the same GLM
  as [Equation 13](Part-I-Foundations#eq-ipd), with the
  comparator’s intercept.
- The integral averages that expectation over every covariate profile
  the comparator population contains, weighted by how common it is. This
  is the correct side of Jensen’s inequality.
- The sum replaces the integral by an average over $`M`$ representative
  pseudo-patients $`\tilde{x}_m`$. How to choose them well is the subject
  of [Section 9](#sec-integration).

**ML-UMR** ([Chandler and Ishak 2025](Appendices#ref-ChandlerIshak2025),
[2026](Appendices#ref-ChandlerIshak2026)) is this idea specialized to the
unanchored two-trial setting: one IPD source, one AgD source, no anchor,
with [Equation 13](Part-I-Foundations#eq-ipd) as the
individual model and
[Equation 21](#eq-agd) defining the
aggregate likelihood. The two treatment-specific intercepts
$`\mu_{\mathrm{idx}}`$ and $`\mu_{\mathrm{cmp}}`$ are estimated jointly, the
shared $`\beta`$ is informed by the IPD and constrained by the AgD, and
the treatment comparison is built from the four cells of
[Table 3](Part-II-The-indirect-comparison-problem#tbl-fourcells). The next two
sections supply the two missing ingredients: where $`\tilde{x}_m`$ comes
from, and which probability distribution links
$`\bar\theta_{\mathrm{cmp}}`$ to each kind of published summary.

<a id="sec-integration"></a>

# 9 The integration pipeline: building the points

`add_integration()` turns a published baseline table (means, SDs,
proportions, plus correlations estimated from the IPD) into the $`M`$
pseudo-patients $`\tilde{x}_1, \dots, \tilde{x}_M`$ of
[Equation 21](#eq-agd). The pipeline has
three stages: well-spread uniform points, a copula to give them the
right correlation, and quantile functions to give each column the right
marginal distribution.

<a id="sec-why-qmc"></a>

## 9.1 Why not a grid, and why not plain Monte Carlo

With one covariate you could lay a fine grid over its range and be done.
With $`p`$ covariates a grid of $`k`$ points per axis needs $`k^p`$ points;
ten covariates at a modest 10 points each is $`10^{10}`$ evaluations *per
likelihood evaluation inside the sampler*. Grids are impractical beyond
a few covariates.

Plain Monte Carlo (sample $`M`$ random patients) survives dimension but
converges slowly: its root-mean-square error shrinks as $`O(M^{-1/2})`$,
so each extra digit of accuracy costs a hundredfold more points. Random
points also arrive in clumps and leave gaps, which is wasteful: two
near-identical pseudo-patients teach the model nothing new.

**Quasi-Monte Carlo** (QMC) replaces random points with a
*low-discrepancy sequence*: a deterministic sequence engineered to fill
space as evenly as possible. The Koksma-Hlawka inequality bounds the
integration error by (roughness of the integrand) times (discrepancy of
the point set), and low-discrepancy constructions achieve discrepancy of
order $`(\log M)^p / M`$, which for integrands of bounded variation
improves on $`O(M^{-1/2})`$ once $`M`$ is large relative to $`p`$ ([Caflisch
1998](Appendices#ref-Caflisch1998)). `mlumr` uses the **Sobol sequence** ([Sobol’
1967](Appendices#ref-Sobol1967); [Joe and Kuo 2008](Appendices#ref-JoeKuo2008)) via
`randtoolbox::sobol()`. (The construction itself, from binary direction
numbers, is not needed here; the cited papers give it.)

``` r
library(randtoolbox)

set.seed(2026)
pts <- rbind(
  data.frame(matrix(runif(512), ncol = 2), method = "Plain Monte Carlo"),
  data.frame(sobol(256, dim = 2), method = "Sobol sequence")
)
names(pts)[1:2] <- c("u1", "u2")
ggplot(pts, aes(u1, u2)) +
  geom_point(size = 0.9, color = "#4477AA") +
  facet_wrap(~method) +
  coord_equal() +
  labs(x = expression(u[1]), y = expression(u[2]))
```

![256 points in the unit square. Random points (left) clump and leave
holes; Sobol points (right) spread evenly. Both are valid; the even
spread simply buys more accuracy per
point.](images/mathematical-foundations/mc-vs-sobol-1.png)

``` r
set.seed(2026)
expit <- function(eta) 1 / (1 + exp(-eta))

# Target: E[expit(0.5 + Z)], Z standard normal. Reference: midpoint rule
# on 1e6 quantile points (deterministic, accurate far beyond plot scale).
u_ref <- (1:1e6 - 0.5) / 1e6
ref <- mean(expit(0.5 + qnorm(u_ref)))

Ms <- 2^(4:11)
mc_err <- sapply(Ms, function(M) {
  errs <- replicate(50, abs(mean(expit(0.5 + qnorm(runif(M)))) - ref))
  sqrt(mean(errs^2))
})
sobol_err <- sapply(Ms, function(M) {
  abs(mean(expit(0.5 + qnorm(as.vector(sobol(M, dim = 1))))) - ref)
})

conv <- rbind(
  data.frame(M = Ms, error = mc_err, method = "Monte Carlo (RMSE)"),
  data.frame(M = Ms, error = sobol_err, method = "Sobol (absolute error)")
)
ggplot(conv, aes(M, error, color = method)) +
  geom_line(linewidth = 0.9) +
  geom_point(size = 1.8) +
  geom_vline(xintercept = 64, linetype = "dotted", color = "grey50") +
  annotate("text", x = 64, y = max(conv$error), label = "default M = 64",
           hjust = -0.05, vjust = 1, size = 3.2, color = "grey40") +
  scale_x_log10(breaks = Ms) +
  scale_y_log10() +
  scale_color_manual(values = c("#EE6677", "#4477AA")) +
  labs(x = "number of integration points M (log scale)",
       y = "error (log scale)", color = NULL) +
  theme(legend.position = "top")
```

![Error in estimating a population-average response probability, by
number of points. Monte Carlo error (root mean square over 50
replications) falls along the M^(-1/2) line; Sobol error falls much
faster. The package default M = 64 is
marked.](images/mathematical-foundations/qmc-convergence-1.png)

``` r
stopifnot(sobol_err[Ms == 64] < mc_err[Ms == 64])
```

<a id="sec-marginals"></a>

## 9.2 Marginals by the inverse-CDF transform

A Sobol point is a vector of uniforms in $`(0, 1)`$, one coordinate per
covariate. The inverse-CDF transform of
[Section 3.3](Part-I-Foundations#sec-quantile) turns each
coordinate into the covariate’s actual distribution:

<a id="eq-invcdf"></a>

```math
\tilde{x}_{mj} \;=\; F_j^{-1}(u_{mj}),
 \qquad(22)
```

where $`F_j`$ is the CDF implied by the published summary of covariate
$`j`$. You declare the marginals in `add_integration()` with `distr()`:
`qnorm` for a covariate reported as mean and SD, `qlnorm` for a
lognormal one, `qgamma` for a gamma one, `qbern`
([Equation 9](Part-I-Foundations#eq-qbern)) for a binary
covariate reported as a percentage, or any quantile function you supply.
Each AgD row gets its own transformed grid, built from its own row of
summary statistics.

> [!TIP]
>
> ### Check it by hand
>
> If Age is reported as mean 50, SD 8, the uniform value $`u = 0.9375`$
> maps to
> $`50 + 8 \times \Phi^{-1}(0.9375) = 50 + 8 \times 1.534 = 62.3`$. One
> coordinate of one Sobol point has become one pseudo-patient’s age.

``` r
u16 <- as.vector(sobol(16, dim = 1))
age16 <- qnorm(u16, mean = 60, sd = 8)
cdf_df <- data.frame(age = seq(36, 84, length.out = 300))
cdf_df$u <- pnorm(cdf_df$age, 60, 8)
pts <- data.frame(u = u16, age = age16)
ggplot(cdf_df, aes(age, u)) +
  geom_line(linewidth = 1, color = "#4477AA") +
  geom_segment(data = pts, aes(x = 36, xend = age, y = u, yend = u),
               color = "grey55", linewidth = 0.3) +
  geom_segment(data = pts, aes(x = age, xend = age, y = u, yend = 0),
               color = "grey55", linewidth = 0.3) +
  geom_point(data = pts, aes(age, u), color = "#EE6677", size = 1.8) +
  geom_rug(data = pts, aes(x = age), inherit.aes = FALSE, sides = "b", color = "#EE6677") +
  labs(x = "age (years)", y = "uniform value u = F(age)")
```

![The inverse-CDF transform for a covariate published as mean 60 and SD
8. Sixteen Sobol uniforms on the vertical axis are carried across to the
normal CDF and dropped onto the covariate axis. The resulting ages (rug)
follow the published distribution: they are densest near the mean, where
the CDF is
steepest.](images/mathematical-foundations/inverse-cdf-figure-1.png)

``` r
round(c(mean_age = mean(age16), sd_age = sd(age16)), 2)
```

    mean_age   sd_age 
       59.34     7.21 

``` r
stopifnot(abs(mean(age16) - 60) < 1, abs(sd(age16) - 8) < 1.5)
```

<a id="sec-copula"></a>

## 9.3 Correlation via the Gaussian copula

Transforming coordinates one at a time gets every *marginal* right but
leaves the coordinates independent, and real covariates are not: older
patients have longer disease duration. The publication does not report
its correlations, so `mlumr` borrows them from the IPD (the transferable
part of the assumption set) or accepts a user-supplied matrix.

The tool for imposing correlation without disturbing marginals is the
**copula**. Sklar’s theorem ([Sklar 1959](Appendices#ref-Sklar1959)) says that any
joint distribution with continuous marginals can be written as those
marginals combined through a unique copula, a joint distribution on
uniforms that carries the entire dependence structure. `mlumr` uses the
**Gaussian copula**,

<a id="eq-gausscopula"></a>

```math
C_{\Omega}(u_1, \dots, u_p)
= \Phi_{\Omega}\big(\Phi^{-1}(u_1), \dots, \Phi^{-1}(u_p)\big),
 \qquad(23)
```

the dependence pattern of a multivariate normal with correlation matrix
$`\Omega`$, applied to uniforms. Operationally
(`.generate_copula_uniforms()`): convert the independent Sobol uniforms
to normal scores $`z_m = \Phi^{-1}(u_m)`$, multiply by the Cholesky factor
$`L`$ of $`\Omega = LL^\top`$ so the scores acquire correlation $`\Omega`$,
and map back to uniforms with $`\Phi`$. This product with the Cholesky
factor is the inverse Rosenblatt transform of the Gaussian copula: the
point cloud is bent so its dependence matches $`\Omega`$ while each
coordinate stays uniform. Then apply
[Equation 22](#eq-invcdf) as before. The
result: marginals exactly as published, correlations as in the IPD.

One subtlety remains. The correlation estimated from the IPD is (by
default) **Spearman’s rank correlation** $`\rho_S`$, and the copula wants
its own Gaussian-scale parameter. `mlumr` converts with the standard
relationships ([Kurowicka and Cooke 2006](Appendices#ref-KurowickaCooke2006);
[Lebrun and Dutfoy 2009](Appendices#ref-LebrunDutfoy2009)), applied entrywise in
`cor_adjust_spearman()`:

<a id="eq-spearman-adjust"></a>

```math
\rho_{\mathrm{copula}} =
\begin{cases}
2 \sin\!\big(\pi \rho_S / 6\big) & \text{continuous-continuous (exact)} \\
\sin\!\big(\pi \rho_S / 2\big) & \text{binary-binary (heuristic)} \\
\sqrt{2}\, \sin\!\big(\pi \rho_S / (2\sqrt{3})\big) & \text{mixed (heuristic)} .
\end{cases}
 \qquad(24)
```

The mixed entries are clamped to $`(-0.999, 0.999)`$, because that
heuristic can exceed 1 in magnitude for strong correlations. If the
adjusted matrix is no longer positive definite (a valid correlation
matrix must be), it is projected to the nearest one with
`Matrix::nearPD()`, and the function stops with an error if the
projection still fails. Setting `cor_adjust = "pearson"` selects the
Pearson route, which is exact only for normal margins and is refused for
other continuous margins; `"none"` passes a user-supplied matrix through
unchanged as the copula correlation.

> [!TIP]
>
> ### Check it by hand
>
> A Spearman correlation of $`0.5`$ between two continuous covariates
> becomes $`2\sin(\pi \times 0.5 / 6) = 2 \sin(0.2618) = 0.518`$ on the
> copula scale: a small but real correction. At $`\rho_S = 0`$ all three
> formulas return 0, and they are increasing, so the sign and ordering
> of correlations always survive the adjustment.

``` r
set.seed(2026)

M <- 256
rho_s <- 0.6                          # target Spearman correlation
rho_cop <- 2 * sin(pi * rho_s / 6)    # continuous-continuous adjustment
Omega <- matrix(c(1, rho_cop, rho_cop, 1), nrow = 2)

# The Gaussian copula as the package applies it: normal scores, the
# Cholesky factor of Omega, and back to uniforms.
gaussian_copula <- function(u, Omega) pnorm(qnorm(u) %*% chol(Omega))

u_indep <- sobol(M, dim = 2)
u_corr <- gaussian_copula(u_indep, Omega)

age <- qnorm(u_corr[, 1], mean = 60, sd = 8)
biom <- qlnorm(u_corr[, 2], meanlog = log(2), sdlog = 0.5)

stages <- rbind(
  data.frame(x = u_indep[, 1], y = u_indep[, 2],
             stage = "1. Sobol uniforms (independent)"),
  data.frame(x = u_corr[, 1], y = u_corr[, 2],
             stage = "2. After Gaussian copula"),
  data.frame(x = age, y = biom,
             stage = "3. After quantile transform")
)
ggplot(stages, aes(x, y)) +
  geom_point(size = 0.8, color = "#4477AA", alpha = 0.8) +
  facet_wrap(~stage, scales = "free") +
  labs(x = NULL, y = NULL)
```

![The three-stage integration pipeline for two correlated covariates
(target Spearman correlation 0.6). Left: independent Sobol uniforms.
Middle: the Gaussian copula bends the cloud to carry the correlation,
leaving each margin uniform. Right: quantile functions give each axis
its published marginal (Age: normal with mean 60, SD 8; Biomarker:
lognormal).](images/mathematical-foundations/copula-pipeline-1.png)

``` r
achieved <- c(
  age_mean = mean(age), age_sd = sd(age),
  spearman = cor(age, biom, method = "spearman")
)
round(achieved, 3)
```

    age_mean   age_sd spearman 
      59.921    7.951    0.598 

``` r
stopifnot(abs(achieved["age_mean"] - 60) < 0.5,
          abs(achieved["age_sd"] - 8) < 0.5,
          abs(achieved["spearman"] - 0.6) < 0.05)
```

<a id="sec-check-integration"></a>

## 9.4 How many points, and how to check

The default is $`M = 64`$, and `add_integration()` warns when $`M`$ falls
below the heuristic $`2^{p + 4}`$ for $`p`$ covariates. The practical check
is empirical, and `check_integration()` automates it: rebuild the grid
with $`2M`$ points, recompute every marginal mean and SD and every
pairwise correlation, and look at how much they move. If doubling the
points barely changes the recovered moments, the grid was already
adequate; the function flags relative differences above 1% (caution) and
5% (warning), compares the grid moments with the declared AgD means and
SDs on the same scale, and flags pairwise correlations that differ by
more than 0.05 between the two resolutions. The same doubling idea
closes the loop as a *model* diagnostic in 1: refit with larger $`M`$ and
confirm the estimands hold still.

``` r
# The doubling heuristic of check_integration(), in miniature:
# rebuild the Age margin of the previous chunk at M = 64 and M = 128
# and compare the recovered moments.
set.seed(2026)
grid_at <- function(M) {
  u <- sobol(M, dim = 2)
  u <- gaussian_copula(u, Omega)
  cbind(age = qnorm(u[, 1], 60, 8),
        biom = qlnorm(u[, 2], log(2), 0.5))
}
g64 <- grid_at(64)
g128 <- grid_at(128)

moments <- function(g) c(
  age_mean = mean(g[, "age"]), age_sd = sd(g[, "age"]),
  spearman = cor(g[, "age"], g[, "biom"], method = "spearman")
)
comparison <- rbind(`M = 64` = moments(g64), `M = 128` = moments(g128),
                    `abs diff` = abs(moments(g64) - moments(g128)))
round(comparison, 4)
```

             age_mean age_sd spearman
    M = 64    59.7516 7.8067   0.5969
    M = 128   59.8584 7.9030   0.6050
    abs diff   0.1068 0.0963   0.0080

``` r
stopifnot(all(abs(moments(g64) - moments(g128)) < 0.4))
```

<a id="sec-integration-pictures"></a>

## 9.5 What the pseudo-patients do, in pictures

The pipeline ends with $`M`$ rows of covariate values. Three pictures show
what happens next: what those rows look like, how the model is evaluated
on them, and how the result meets the published summary. First the rows
themselves, for the two-covariate comparator of
[Section 9.3](#sec-copula) at the package
default $`M = 64`$.

``` r
g64 <- grid_at(64)
pseudo <- rbind(data.frame(value = g64[, "age"], covariate = "age (years)"),
                data.frame(value = g64[, "biom"], covariate = "biomarker"))
age_seq <- seq(36, 84, length.out = 200)
biom_seq <- seq(0.3, 8, length.out = 200)
dens <- rbind(
  data.frame(value = age_seq, covariate = "age (years)", density = dnorm(age_seq, 60, 8)),
  data.frame(value = biom_seq, covariate = "biomarker",
             density = dlnorm(biom_seq, log(2), 0.5))
)
ggplot(pseudo, aes(value)) +
  geom_histogram(aes(y = after_stat(density)), bins = 16, fill = "#4477AA", alpha = 0.6) +
  geom_line(data = dens, aes(value, density), color = "#EE6677", linewidth = 0.9) +
  facet_wrap(~covariate, scales = "free") +
  labs(x = NULL, y = "density")
```

![The 64 pseudo-patients built for one comparator row, one histogram per
covariate, with the published distribution drawn over each. Age
reproduces the normal with mean 60 and SD 8, the biomarker its
lognormal. These 64 rows are all the model ever sees of the comparator
population.](images/mathematical-foundations/pseudo-patients-1.png)

``` r
round(c(age_mean = mean(g64[, "age"]), age_sd = sd(g64[, "age"]),
        biom_median = median(g64[, "biom"])), 2)
```

       age_mean      age_sd biom_median 
          59.75        7.81        2.01 

``` r
stopifnot(abs(mean(g64[, "age"]) - 60) < 0.5, abs(median(g64[, "biom"]) - 2) < 0.2)
```

Now give the comparator a model: an intercept $`\mu_{\mathrm{cmp}}`$ and
two coefficients, one per SD of age and one per unit of log biomarker.
Each pseudo-patient gets a linear predictor $`\eta_m`$ and, through the
inverse link, an event probability. The aggregate likelihood of
[Equation 21](#eq-agd) uses the *mean of
those probabilities*. Plugging the mean linear predictor into the
inverse link instead gives a different number, and the gap is Jensen’s
inequality ([Section 2.5](Part-I-Foundations#sec-jensen))
made visible.

``` r
mu_cmp <- -1.2
beta_age <- 0.8       # per SD of age (8 years)
beta_biom <- 0.6      # per unit of log biomarker
eta_m <- mu_cmp + beta_age * (g64[, "age"] - 60) / 8 + beta_biom * log(g64[, "biom"] / 2)
p_m <- plogis(eta_m)
p_bar_int <- mean(p_m)                  # what the AgD likelihood uses
p_plugin <- plogis(mean(eta_m))         # the plug-in shortcut

curve_df <- data.frame(eta = seq(-4.5, 2.5, length.out = 300))
curve_df$p <- plogis(curve_df$eta)
ggplot(curve_df, aes(eta, p)) +
  geom_line(linewidth = 1, color = "grey40") +
  geom_point(data = data.frame(eta = eta_m, p = p_m), color = "#4477AA", alpha = 0.7) +
  geom_hline(yintercept = p_bar_int, color = "#EE6677") +
  geom_hline(yintercept = p_plugin, color = "#228833", linetype = "dashed") +
  annotate("text", x = -4.4, y = p_bar_int + 0.05, hjust = 0, size = 3.3,
           color = "#EE6677", label = sprintf("mean of probabilities = %.3f", p_bar_int)) +
  annotate("text", x = -4.4, y = p_plugin - 0.05, hjust = 0, size = 3.3,
           color = "#228833", label = sprintf("probability at mean eta = %.3f", p_plugin)) +
  labs(x = expression(eta[m] == mu[cmp] + tilde(x)[m]^T * beta), y = "event probability")
```

![What the integration computes. Each pseudo-patient has a linear
predictor under the comparator model and sits on the inverse-link curve
(points). The aggregate likelihood uses the mean of their probabilities
(solid line), not the probability at the mean linear predictor (dashed
line). The two differ because the curve
bends.](images/mathematical-foundations/integration-meaning-1.png)

``` r
round(c(integrated = p_bar_int, plug_in = p_plugin, gap = p_bar_int - p_plugin), 3)
```

    integrated    plug_in        gap 
         0.263      0.226      0.037 

``` r
stopifnot(p_bar_int > p_plugin)
```

Finally, how the published summary enters. Suppose the comparator
reported 24 events in 50 patients. For every candidate value of the
intercept, the model produces an integrated probability, and the
binomial likelihood scores how well that probability explains 24 out of
50. The peak of that curve is the intercept value at which the model
reproduces the published proportion, and its width is how much the row
says. Inside the sampler the same curve is traced with the coefficients
moving as well, jointly with the IPD likelihood.

``` r
mu_seq <- seq(-3.5, 1, length.out = 200)
p_bar_of_mu <- sapply(mu_seq, function(m) {
  mean(plogis(m + beta_age * (g64[, "age"] - 60) / 8 + beta_biom * log(g64[, "biom"] / 2)))
})
loglik_of_mu <- dbinom(24, size = 50, prob = p_bar_of_mu, log = TRUE)
mu_hat <- mu_seq[which.max(loglik_of_mu)]
panel_levels <- c("integrated probability", "binomial log-likelihood of 24 / 50")
agd_df <- rbind(
  data.frame(mu = mu_seq, value = p_bar_of_mu, panel = panel_levels[1]),
  data.frame(mu = mu_seq, value = loglik_of_mu, panel = panel_levels[2])
)
agd_df$panel <- factor(agd_df$panel, levels = panel_levels)
ref_df <- data.frame(panel = factor(panel_levels[1], levels = panel_levels), y = 24 / 50)
ggplot(agd_df, aes(mu, value)) +
  geom_line(linewidth = 0.9, color = "#4477AA") +
  geom_vline(xintercept = mu_hat, linetype = "dotted", color = "#EE6677") +
  geom_hline(data = ref_df, aes(yintercept = y), linetype = "dashed", color = "grey50") +
  facet_wrap(~panel, scales = "free_y") +
  labs(x = expression(mu[cmp]), y = NULL)
```

![How one aggregate row constrains the comparator intercept. Left: the
integrated comparator event probability as a function of the intercept,
with the coefficients held fixed; the dashed line is the published
proportion 24 / 50. Right: the binomial log-likelihood of 24 events in
50 patients along the same axis. The dotted line marks the intercept at
which the integrated probability equals the published
proportion.](images/mathematical-foundations/agd-likelihood-curve-1.png)

``` r
round(c(mu_at_peak = mu_hat, p_bar_at_peak = p_bar_of_mu[which.max(loglik_of_mu)]), 3)
```

       mu_at_peak p_bar_at_peak 
           -0.063         0.480 

``` r
stopifnot(abs(p_bar_of_mu[which.max(loglik_of_mu)] - 24 / 50) < 0.01)
```

<a id="sec-agd-likelihoods"></a>

# 10 The aggregate likelihoods, family by family

The integration grid delivers one model-implied comparator outcome,
$`\bar\theta_{\mathrm{cmp}}`$ from
[Equation 21](#eq-agd). This section
attaches each family’s aggregate likelihood to it, then explains the
choice between shared and relaxed coefficients that governs $`\beta`$.

The recipe is uniform across families: evaluate the linear predictor at
every integration point, push each through $`g^{-1}`$, average on the
**response** scale, and hand the published comparator summary the
matching likelihood. Only that last step differs by family, and in every
case the IPD contributes the ordinary individual-level likelihood of
[Section 4.3](Part-I-Foundations#sec-likelihood) for the
index treatment.

<a id="sec-agd-binomial"></a>

## 10.1 Binomial

For a binary outcome the integration produces the average comparator
event probability

<a id="eq-pbar"></a>

```math
\bar p_{\mathrm{cmp}}
= \frac{1}{M}\sum_{m=1}^{M}
  g^{-1}\!\big(\mu_{\mathrm{cmp}} + \tilde x_m^\top \beta\big),
 \qquad(25)
```

and the published count of $`r`$ events out of $`n`$ patients gets a
binomial likelihood, $`r \sim \mathrm{Bin}(n, \bar p_{\mathrm{cmp}})`$. In
the Stan model (`mlumr_binary_spfa.stan`) this is
`integrated_binomial_lpmf(r_agd[k] | n_agd[k], eta_int, link)`, which
forms $`\log \bar p_{\mathrm{cmp}}`$ and $`\log(1 - \bar p_{\mathrm{cmp}})`$
as log-sum-exp averages of the per-point log probabilities, so that
extreme linear predictors do not round the average to 0 or 1. The
essential point is that the average is taken on the probability scale
(the correct side of Jensen’s inequality,
[Section 2.5](Part-I-Foundations#sec-jensen)), not on the
linear-predictor scale.

> [!TIP]
>
> ### Check it by hand
>
> Take $`M = 4`$ integration points whose comparator linear predictors are
> $`\eta = (-0.8, -0.2, 0.1, 0.5)`$. The inverse logit gives
> $`p = (0.310, 0.450, 0.525, 0.622)`$, so
> $`\bar p_{\mathrm{cmp}} = (0.310 + 0.450 + 0.525 + 0.622)/4 = 0.477`$.
> If the comparator published $`r = 24`$ events out of $`n = 50`$, the
> aggregate likelihood contribution is $`\mathrm{Bin}(50, 0.477)`$
> evaluated at 24.

``` r
expit <- function(eta) 1 / (1 + exp(-eta))
eta_int <- c(-0.8, -0.2, 0.1, 0.5)          # comparator linear predictors
p_int <- expit(eta_int)
p_bar <- mean(p_int)                         # average on the RESPONSE scale
loglik_agd <- dbinom(24, size = 50, prob = p_bar, log = TRUE)
round(c(p_bar = p_bar, agd_loglik = loglik_agd), 4)
```

         p_bar agd_loglik 
        0.4769    -2.1870 

``` r
stopifnot(abs(p_bar - 0.477) < 1e-3)
```

<a id="sec-agd-normal"></a>

## 10.2 Normal

For a continuous outcome the integration averages the response-scale
mean (the linear predictor itself under the identity link, or its
exponential under the log link) to give $`\bar\theta_{\mathrm{cmp}}`$, and
the published mean $`\bar y`$ with standard error $`\mathrm{se}`$ gets a
normal likelihood that treats the standard error as a known constant:

<a id="eq-agd-normal"></a>

```math
\bar y \sim \mathrm{N}\!\big(\bar\theta_{\mathrm{cmp}},\ \mathrm{se}^2\big).
 \qquad(26)
```

(In `mlumr_normal_spfa.stan`:
`y_agd[k] ~ normal(theta_agd_bar, se_agd[k])`.) Taking the standard
error at face value is what makes a comparator mean from a large trial
constrain the model more tightly than one from a small trial, exactly as
it should. The IPD continuous outcome also carries its own residual
standard deviation $`\sigma`$, a parameter estimated from the
individual-level data and given the prior of
[Section 12](#sec-priors).

<a id="sec-agd-poisson"></a>

## 10.3 Poisson, and the log-sum-exp trick

For counts the rate must be averaged on the natural scale and then
scaled by the comparator exposure $`E`$. Because the linear predictor
lives on the log scale, that natural-scale average is a *log of a mean
of exponentials*. Computing it directly as `log(mean(exp(eta)))` would
overflow to infinity for even moderately large $`\eta`$, so the model uses
the numerically stable **log-sum-exp** identity

<a id="eq-logmeanexp"></a>

```math
\mathrm{logMeanExp}(\eta_1, \dots, \eta_M)
= \log\!\Big(\tfrac{1}{M}\textstyle\sum_m e^{\eta_m}\Big)
= \mathrm{logsumexp}(\eta) - \log M,
 \qquad(27)
```

where $`\mathrm{logsumexp}`$ subtracts the largest $`\eta_m`$ before
exponentiating and adds it back afterward, so the exponential never
overflows. The comparator log-rate is then
$`\log E + \mathrm{logMeanExp}(\eta_{\mathrm{cmp}})`$, and the
published count gets a Poisson likelihood (in `mlumr_poisson_spfa.stan`:
`r_agd[k] ~ poisson_log(log_lambda_agd_bar)`).

``` r
# A direct average-of-exponentials overflows; log-sum-exp does not.
eta <- c(800, 810)                       # large log-scale values
naive <- log(mean(exp(eta)))             # exp(800) overflows to Inf
log_mean_exp <- function(x) {            # the stable identity
  mx <- max(x)
  mx + log(mean(exp(x - mx)))
}
stable <- log_mean_exp(eta)
c(naive = naive, stable = stable)
```

       naive   stable 
         Inf 809.3069 

``` r
stopifnot(is.infinite(naive), abs(stable - 809.31) < 0.01)
```

The direct computation returns `Inf`; the stable one returns the correct
$`809.31`$. Stan’s built-in `log_sum_exp` uses the same shift.

<a id="sec-agd-survival-pointer"></a>

## 10.4 Survival

The survival aggregate likelihood obeys the same average-on-the-right-
scale logic, but each comparator pseudo-patient contributes a censored
survival term rather than a single mean, and the averaging happens over
those survival contributions.
[Section 11](#sec-survival) builds it
after developing survival analysis from first principles.

<a id="sec-spfa-relaxed"></a>

## 10.5 Shared versus relaxed: what happens to beta

Equations [Equation 13](Part-I-Foundations#eq-ipd) and
[Equation 21](#eq-agd) wrote a single
coefficient vector $`\beta`$. That is the **shared prognostic factor
assumption** (SPFA): the covariates act identically under both
treatments, so their terms cancel in the conditional contrast and the
model is maximally parsimonious. SPFA coincides with the **shared effect
modifier assumption** of the wider population-adjustment literature
([Chandler and Ishak 2025](Appendices#ref-ChandlerIshak2025)): the same covariates
modify the treatment effect in the same direction and magnitude in both
arms.

The **relaxed** model drops that assumption, giving the index and
comparator their own coefficient vectors $`\beta_{\mathrm{idx}}`$ and
$`\beta_{\mathrm{cmp}}`$ and so permitting effect modification. The
effect-modification parameter is their difference,

<a id="eq-deltabeta"></a>

```math
\Delta\beta = \beta_{\mathrm{idx}} - \beta_{\mathrm{cmp}},
 \qquad(28)
```

and SPFA is the special case $`\Delta\beta = 0`$. The price is
identifiability. The index coefficients $`\beta_{\mathrm{idx}}`$ are
estimated from the IPD, one observation per patient, and so are pinned
down well. But $`\beta_{\mathrm{cmp}}`$ is identified *only* through the
aggregate likelihood, which sees the comparator covariates only as
integrated averages. With a single AgD row there is essentially one
aggregate constraint trying to determine a whole coefficient vector, so
$`\beta_{\mathrm{cmp}}`$ is weakly identified. With $`K`$ covariates there
are $`K + 1`$ comparator parameters (the intercept and
$`\beta_{\mathrm{cmp}}`$), so at least $`K + 1`$ distinct AgD rows are
needed, and for an identity link the rows must also differ in every
covariate direction. `check_identification()` screens a data object for
both conditions: it centers and scales the subgroup mean profiles and
reports the ratio of the smallest to the largest singular value
(`cond_inv`, near 0 when the rows collapse onto fewer directions) and
their spread in IPD standard deviations. `mlumr()` warns when the
aggregate rows cannot separate the comparator coefficients and offers
the `prior_beta_comparator` argument
([Section 12](#sec-priors)) as a
regularization control. Identification improves with more subgroup rows
that differ in every covariate; for survival data the comparator
coefficients are informed only through the shape of the reconstructed
curve, so the warning is issued whatever the row count. The two models
are requested through the `model` argument of `mlumr()` and compared
with the information criteria of 1.

<a id="sec-survival"></a>

# 11 Survival analysis from zero

Time-to-event (survival) outcomes need their own machinery, because the
“outcome” is a time that is often not fully observed: a patient may
leave the study, or the study may end, before the event happens. This
section builds the survival likelihood from scratch, lists the nine
parametric distributions `mlumr` offers, develops the flexible M-spline
baseline, and assembles the aggregate survival likelihood promised in
[Section 10.4](#sec-agd-survival-pointer).

<a id="sec-shz"></a>

## 11.1 Survival, hazard, cumulative hazard

Let $`T \ge 0`$ be the time to the event. Three functions describe its
distribution, each recoverable from the others.

- The **survival function** $`S(t) = P(T > t)`$: the probability of still
  being event-free at time $`t`$. It starts at $`S(0) = 1`$ and decreases
  toward 0.
- The **hazard** $`h(t)`$: the instantaneous event rate among those still
  at risk, $`h(t) = f(t)/S(t)`$ where $`f`$ is the density of $`T`$. It is the
  “force of mortality” at time $`t`$, and it can rise, fall, or stay flat.
- The **cumulative hazard** $`H(t) = \int_0^t h(s)\,\mathrm{d}s`$: the
  hazard accumulated up to $`t`$.

The link between them is the single most useful identity in survival
analysis. Since $`h(t) = f(t)/S(t) = -\frac{\mathrm{d}}{\mathrm{d}t}\log
S(t)`$, integrating from 0 to $`t`$ gives $`-\log S(t) = H(t)`$, hence

<a id="eq-s-exp-h"></a>

```math
S(t) = \exp\big(-H(t)\big).
 \qquad(29)
```

Model the hazard and you get the survival function for free, and vice
versa. Everything below specifies a hazard (parametrically or with a
spline) and reads off $`S`$ through
[Equation 29](#eq-s-exp-h).

<a id="sec-censoring"></a>

## 11.2 Censoring and delayed entry

The reason survival needs special likelihoods is **censoring**: for many
patients we do not observe the exact event time, only a bound on it.
`mlumr` handles four status codes plus left truncation, and each
contributes a different term to the likelihood (`surv_ll_status` in the
Stan includes).

<a id="tbl-censoring"></a>

<div>

Table 6: Likelihood contributions by censoring status.

| Status | Meaning | What we know | Likelihood term |
|:---|:---|:---|:---|
| 1 | event observed at $`t`$ | $`T = t`$ | $`f(t) = h(t)\,S(t)`$ |
| 0 | right-censored at $`t`$ | $`T > t`$ | $`S(t)`$ |
| 2 | left-censored at $`t`$ | $`T \le t`$ | $`1 - S(t)`$ |
| 3 | interval-censored in $`(t_L, t_R]`$ | $`t_L < T \le t_R`$ | $`S(t_L) - S(t_R)`$ |

</div>

Right-censoring (status 0) is overwhelmingly the most common: the
patient was event-free when last seen. Its contribution $`S(t)`$ says only
“the event came later than $`t`$”. An observed event (status 1)
contributes the density $`f(t) = h(t)S(t)`$, which on the log scale is
$`\log h(t) + \log S(t)`$, neatly separating the hazard at the event from
the survival up to it.

``` r
tt <- seq(0, 15, length.out = 400)
f_t <- dweibull(tt, shape = 1.5, scale = 5)
panels <- list(
  list(name = "event at t = 4", lo = NA, hi = NA),
  list(name = "right-censored at t = 4", lo = 4, hi = 15),
  list(name = "left-censored at t = 4", lo = 0, hi = 4),
  list(name = "interval-censored in (3, 6]", lo = 3, hi = 6)
)
lev <- vapply(panels, `[[`, character(1), "name")
dens_df <- do.call(rbind, lapply(panels, function(p) {
  data.frame(t = tt, f = f_t, panel = factor(p$name, levels = lev))
}))
shade_df <- do.call(rbind, lapply(panels, function(p) {
  if (is.na(p$lo)) return(NULL)
  keep <- tt >= p$lo & tt <= p$hi
  data.frame(t = tt[keep], f = f_t[keep], panel = factor(p$name, levels = lev))
}))
bar_df <- data.frame(t = 4, f = dweibull(4, 1.5, 5), panel = factor(lev[1], levels = lev))
ggplot(dens_df, aes(t, f)) +
  geom_area(data = shade_df, fill = "#4477AA", alpha = 0.35) +
  geom_line(linewidth = 0.8, color = "grey30") +
  geom_segment(data = bar_df, aes(x = t, xend = t, y = 0, yend = f),
               color = "#EE6677", linewidth = 1.5) +
  facet_wrap(~panel, nrow = 1) +
  labs(x = "time t", y = "density f(t)")
```

![What each censoring status contributes to the likelihood, for a
Weibull event-time density. An observed event contributes the density at
its time (the bar); a right-censored patient the area beyond the
censoring time, S(t); a left-censored one the area before it, 1 - S(t);
an interval-censored one the area between the bounds, S(t_L) -
S(t_R).](images/mathematical-foundations/censoring-contributions-1.png)

``` r
contrib <- c(event = dweibull(4, 1.5, 5),
             right = pweibull(4, 1.5, 5, lower.tail = FALSE),
             left = pweibull(4, 1.5, 5),
             interval = pweibull(3, 1.5, 5, lower.tail = FALSE) -
               pweibull(6, 1.5, 5, lower.tail = FALSE))
round(contrib, 3)
```

       event    right     left interval 
       0.131    0.489    0.511    0.360 

``` r
stopifnot(abs(contrib["right"] + contrib["left"] - 1) < 1e-12)
```

**Delayed entry** (left truncation) handles patients who enter the risk
set only at some time $`t_{\text{entry}} > 0`$ (for example, time since
diagnosis when follow-up begins later). The fix is to condition on
having survived to entry: divide every contribution by
$`S(t_{\text{entry}})`$, which on the log scale subtracts
$`\log S(t_{\text{entry}})`$. The Stan code builds each contribution from
the increment $`\log S(t \mid x) - \log S(t_{\text{entry}} \mid x)`$
computed directly (`log_surv_increment()` in `survival_functions.stan`),
which avoids cancellation when both terms are large.

<a id="sec-ph-aft"></a>

## 11.3 Proportional hazards versus accelerated failure time

Covariates enter the hazard in one of two classical ways, and which one
applies depends on the distribution.

- **Proportional hazards** (PH): covariates scale the whole baseline
  hazard multiplicatively, $`h(t \mid x) = h_0(t)\exp(\eta)`$. A unit
  change in a covariate multiplies the hazard by a constant at every
  time, so the treatment contrast $`\mu_{\mathrm{idx}} -
  \mu_{\mathrm{cmp}}`$ is a **log hazard ratio**.
- **Accelerated failure time** (AFT): covariates rescale *time itself*,
  $`S(t \mid x) = S_0(t \exp(-\eta))`$, stretching or compressing the
  survival curve along the time axis. The contrast is then a **log time
  ratio**: how much longer (or shorter) event-free time runs.

`mlumr` offers both, across nine parametric distributions, plus a
flexible spline baseline.
[Table 11](Appendices#tbl-survdist) in Appendix C
lists every one with its $`S`$, $`h`$, and $`H`$; the main text derives the
two that anchor the rest.

<a id="sec-param-dists"></a>

## 11.4 Two parametric distributions in full

The **exponential** distribution has a constant hazard $`h(t) = \lambda`$,
so $`H(t) = \lambda t`$ and $`S(t) = e^{-\lambda t}`$. It is the memoryless
special case: the event rate never changes with time. Under the PH
parameterization $`\lambda = \exp(\eta)`$.

The **Weibull** distribution adds a shape parameter $`k > 0`$ that lets
the hazard rise ($`k > 1`$), fall ($`k < 1`$), or stay constant ($`k = 1`$,
recovering the exponential). In the AFT scale form with scale $`\sigma`$,

<a id="eq-weibull"></a>

```math
S(t) = \exp\!\big(-(t/\sigma)^k\big),
\qquad
h(t) = \frac{k}{\sigma}\Big(\frac{t}{\sigma}\Big)^{k-1},
\qquad
H(t) = (t/\sigma)^k .
 \qquad(30)
```

> [!TIP]
>
> ### Check it by hand
>
> For a Weibull with shape $`k = 2`$ and scale $`\sigma = 10`$:
> $`S(5) = \exp(-(5/10)^2) = \exp(-0.25) = 0.7788`$, and the hazard
> $`h(5) = (2/10)(5/10)^{1} = 0.2 \times 0.5 = 0.1`$. A rising hazard
> ($`k = 2 > 1`$): risk accumulates with time.

``` r
t <- seq(0.05, 10, length.out = 400)
haz <- rbind(
  data.frame(t = t, h = rep(0.3, length(t)),          dist = "Exponential"),
  data.frame(t = t, h = (1.8 / 4) * (t / 4)^(1.8 - 1), dist = "Weibull (k=1.8)"),
  data.frame(t = t, h = (0.6 / 4) * (t / 4)^(0.6 - 1), dist = "Weibull (k=0.6)"),
  data.frame(t = t,
             h = dlnorm(t, log(4), 0.6) / plnorm(t, log(4), 0.6,
                                                 lower.tail = FALSE),
             dist = "Log-normal")
)
ggplot(haz, aes(t, h, color = dist)) +
  geom_line(linewidth = 0.9) +
  scale_color_manual(values = c("#4477AA", "#EE6677", "#228833", "#CCBB44")) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(x = "time t", y = "hazard h(t)", color = NULL) +
  theme(legend.position = "top")
```

![Hazard shapes available to mlumr’s parametric survival models.
Constant (exponential), monotone increasing or decreasing (Weibull), and
non-monotone (log-normal, log-logistic) hazards are all reachable, which
is why the choice of distribution matters for
extrapolation.](images/mathematical-foundations/parametric-hazards-1.png)

<a id="sec-mspline"></a>

## 11.5 The M-spline flexible baseline

A parametric distribution commits to a single hazard shape. The flexible
alternative leaves the **baseline hazard** $`h_0(t)`$ unspecified and
estimates it from the data with a spline, which is the package’s
`distribution = "mspline"` (and its degree-zero special case, the
piecewise-exponential model) ([D. M. Phillippo et al.
2026](Appendices#ref-Phillippo2026mspline); [Royston and Parmar
2002](Appendices#ref-RoystonParmar2002)).

A **spline** is a smooth curve built as a weighted sum of simple “basis”
bumps. `mlumr` uses **M-spline** basis functions $`M_j(t)`$, which are
nonnegative (so the hazard they build is never negative), and writes the
baseline hazard and cumulative hazard as

<a id="eq-mspline"></a>

```math
h_0(t) = \sum_{j=1}^{J} s_j\, M_j(t),
\qquad
H_0(t) = \sum_{j=1}^{J} s_j\, I_j(t),
 \qquad(31)
```

where $`I_j(t) = \int_0^t M_j(u)\,\mathrm{d}u`$ is the integrated M-spline
(an **I-spline**), so the cumulative hazard comes for free from the same
coefficients ([Ramsay 1988](Appendices#ref-Ramsay1988)). The coefficients
$`s = (s_1, \dots, s_J)`$ are constrained to be nonnegative and to sum to
1 (a **simplex**), which fixes the overall hazard scale and lets the
intercepts carry it. The simplex is built from unconstrained parameters
by the **softmax** transform,

<a id="eq-softmax"></a>

```math
s = \mathrm{softmax}(0, \ell_1, \dots, \ell_{J-1}),
\qquad
\mathrm{softmax}(z)_j = \frac{e^{z_j}}{\sum_k e^{z_k}},
 \qquad(32)
```

with the first log-ratio pinned to 0 for identifiability (in Stan,
`scoef = softmax(append_row(0, lscoef))`).

> [!TIP]
>
> ### Check it by hand
>
> A two-step softmax with log-ratios $`(0, 0.5)`$ gives unnormalized
> weights $`(e^0, e^{0.5}) = (1, 1.6487)`$, summing to $`2.6487`$, so
> $`s = (0.3775, 0.6225)`$. The coefficients are positive and sum to 1, as
> a simplex must.

**Knots.** The basis bumps are anchored at **knots** placed along the
time axis. `make_knots()` fixes the lower boundary knot at zero, so that
$`H_0(0) = 0`$, puts the upper boundary knot at the maximum observed time
across both data sources, and places the internal knots (7 by default)
at quantiles of the pooled event times, so the spline has more
resolution where events occur; `type = "equal"` spaces them evenly
instead. The integrated basis functions all equal 1 at the upper
boundary knot, so with simplex weights $`H_0`$ equals 1 there and the
intercepts carry the hazard scale. A rule of thumb keeps the number of
coefficients below half the number of events.

**Smoothing.** Left unconstrained, a wiggly spline can overfit. `mlumr`
places a **random-walk** smoothing prior on the log-ratios $`\ell_j`$:
each is centered on its predecessor, so the prior pulls the hazard
toward smoothness, with a half-normal scale $`\sigma_{\text{smooth}}`$
controlling how much wiggle is allowed (estimated from the data). Two
refinements make this principled under uneven knots: the random-walk
steps are weighted by the square root of the knot gaps
(`.rw1_prior_weights()`), and the prior is centered on the log-ratios
that reproduce a **constant** baseline hazard
(`.mspline_constant_hazard()`), so “no information” means “flat hazard”,
not an arbitrary shape.

``` r
library(splines2)
set.seed(2026)

tt <- seq(0, 10, length.out = 400)
iknots <- c(2.5, 5, 7.5)
bknots <- c(0, 10)
Mb <- mSpline(tt, knots = iknots, degree = 3, Boundary.knots = bknots,
              intercept = TRUE)

basis_df <- do.call(rbind, lapply(seq_len(ncol(Mb)), function(j) {
  data.frame(t = tt, value = Mb[, j], fn = sprintf("M[%d]", j))
}))
p_basis <- ggplot(basis_df, aes(t, value, color = fn)) +
  geom_line(linewidth = 0.7, show.legend = FALSE) +
  labs(x = "time t", y = "basis value", title = "M-spline basis")

# Constant-hazard simplex: weights proportional to knot-gap widths.
ord <- 4L
allk <- c(rep(bknots[1], ord), iknots, rep(bknots[2], ord))
J <- ncol(Mb)
const_w <- (allk[(1:J) + ord] - allk[1:J]) / (ord * diff(bknots))
const_w <- const_w / sum(const_w)
wiggly_w <- const_w * c(0.4, 1.6, 0.5, 1.8, 0.6, 1.4, 0.7)[1:J]
wiggly_w <- wiggly_w / sum(wiggly_w)

haz_df <- rbind(
  data.frame(t = tt, h = as.vector(Mb %*% const_w),  kind = "constant-hazard weights"),
  data.frame(t = tt, h = as.vector(Mb %*% wiggly_w), kind = "other weights")
)
p_haz <- ggplot(haz_df, aes(t, h, color = kind)) +
  geom_line(linewidth = 0.9) +
  scale_color_manual(values = c("constant-hazard weights" = "#228833",
                                "other weights" = "#4477AA")) +
  labs(x = "time t", y = expression(h[0](t)), color = NULL,
       title = "Two baseline hazards") +
  theme(legend.position = "top")

patchwork_ok <- requireNamespace("patchwork", quietly = TRUE)
if (patchwork_ok) {
  patchwork::wrap_plots(p_basis, p_haz, ncol = 2)
} else {
  print(p_basis); print(p_haz)
}
```

![Left: a cubic M-spline basis on three internal knots; each bump is
nonnegative. Right: two baseline hazards built from the same basis by
different simplex weights. The constant-hazard weights (green) reproduce
a flat baseline, the prior’s center; other weights (blue) bend
it.](images/mathematical-foundations/mspline-basis-1.png)

``` r
stopifnot(abs(sum(const_w) - 1) < 1e-12)
```

<a id="sec-agd-survival"></a>

## 11.6 Pseudo-IPD and the aggregate survival likelihood

The comparator publishes a Kaplan-Meier curve, not patient records. The
**Guyot algorithm** ([Guyot et al. 2012](Appendices#ref-Guyot2012); [Leahy and
Walsh 2019](Appendices#ref-Leahy2019)) reconstructs **pseudo-IPD**, a set of
(time, status) pairs whose Kaplan-Meier curve matches the published one,
using the curve coordinates and the numbers at risk. `set_agd_surv()`
consumes this reconstruction. Each pseudo-patient is then treated like
any comparator individual: their covariates are unknown, so they are
integrated over the comparator covariate grid.

Concretely, for pseudo-patient $`j`$ the aggregate survival likelihood
averages that patient’s status-appropriate contribution
([Table 6](#tbl-censoring)) over the $`M`$
integration points, on the natural scale, via log-sum-exp:

<a id="eq-agd-survival"></a>

```math
\log L_j^{\mathrm{agd}}
= \log\!\Big(\frac{1}{M}\sum_{m=1}^{M}
   L_{\mathrm{status}(j)}\big(t_j \,\big|\,
   \mu_{\mathrm{cmp}} + \tilde x_m^\top \beta\big)\Big),
 \qquad(33)
```

which is the survival analogue of
[Equation 25](#eq-pbar) (binomial) and
[Equation 27](#eq-logmeanexp) (Poisson):
each pseudo-patient is a mixture over the unknown covariates they might
have had, weighted equally across the integration grid. In the Stan code
this is `agd_ll[j] = log_sum_exp(ll) - log(n_int)`, and every
pseudo-patient in an arm is averaged over the same covariate grid.

<a id="sec-priors"></a>

# 12 Priors: the location-scale-df contract

Bayesian inference needs a prior for every parameter
([Section 5](Part-I-Foundations#sec-bayes)). `mlumr`
exposes a single, uniform prior interface so the analyst never has to
touch Stan: every prior is a tuple of (distribution, location, scale,
degrees of freedom), constructed by the `prior_*()` functions and
translated to Stan data fields internally.

<a id="sec-prior-families"></a>

## 12.1 The four prior families

<a id="tbl-priors"></a>

<div>

Table 7: The prior families in mlumr.

| Constructor | Distribution | Shape | Typical use |
|:---|:---|:---|:---|
| `prior_normal(mean, sd)` | normal | light tails | intercepts, coefficients |
| `prior_student_t(df, mean, sd)` | Student t | heavier tails (df 3 to 7) | robust coefficients |
| `prior_cauchy(mean, sd)` | Cauchy ($`t`$ with df 1) | very heavy tails | use with care |
| `prior_exponential(rate)` | exponential | positive scalar | scale parameters |

</div>

For a parameter constrained positive (a residual standard deviation
$`\sigma`$, a survival shape, the spline smoothing scale), the same normal
or Student-t prior is simply **truncated at zero** by Stan’s `<lower=0>`
declaration, turning a normal into a half-normal with no separate object
needed. An exponential prior is accepted for these positive scale
parameters only; it is rejected for intercepts and regression
coefficients.

<a id="sec-prior-defaults"></a>

## 12.2 Default starting values

The default priors are generic starting values. Whether they are weak,
informative, or implausibly wide depends on the link, outcome scale,
predictor scaling, and available information. They therefore require
prior-predictive checking and sensitivity analysis. Gelman et al.
([2008](Appendices#ref-Gelman2008)) motivate a Cauchy prior after a particular
predictor scaling; that result does not by itself justify the package’s
normal coefficient default across all families.

<a id="tbl-prior-defaults"></a>

<div>

Table 8: Default priors.

| Parameter | Default prior |
|:---|:---|
| Intercepts $`\mu_{\mathrm{idx}}, \mu_{\mathrm{cmp}}`$ | $`\mathrm{N}(0, 10^2)`$ |
| Coefficients $`\beta`$ | $`\mathrm{N}(0, 2.5^2)`$ |
| Residual SD $`\sigma`$ (normal family) | $`\text{half-}\mathrm{N}(0, 2.5^2)`$ |
| Survival shape (aux) | $`\text{half-}\mathrm{N}(0, 2^2)`$ |
| Spline smoothing $`\sigma_{\text{smooth}}`$ | $`\text{half-}\mathrm{N}(0, 1)`$ |

</div>

> [!TIP]
>
> ### Check it by hand
>
> What does $`\mathrm{N}(0, 2.5^2)`$ imply on the logit scale? A
> coefficient is a log odds ratio, and a 95% prior interval of
> $`\pm 1.96 \times 2.5 = \pm 4.9`$ corresponds to odds ratios from
> $`e^{-4.9} = 0.0075`$ to $`e^{4.9} = 134`$. This calculation describes the
> default’s implications; it does not establish that those effects are
> plausible for a particular application.

**Autoscaling.** Covariates measured on very different scales (age in
years, a biomarker in thousands) would need different coefficient
priors. Setting `autoscale = TRUE` divides the prior scale by each
covariate’s standard deviation, so one prior specification adapts to
every covariate’s units automatically.

**The comparator prior.** The relaxed model’s weakly identified
$`\beta_{\mathrm{cmp}}`$
([Section 10.5](#sec-spfa-relaxed)) is
where the prior matters most. The `prior_beta_comparator` argument
regularizes it; tightening it pulls the relaxed model toward SPFA, and
`prior_sensitivity()` (1) shows how much the answer depends on that
choice.

<a id="sec-joint-posterior"></a>

# 13 The joint posterior, assembled

Every piece is now in place. The full model multiplies the IPD
likelihood, the aggregate likelihood, and the priors; on the log scale
(where `mlumr` and Stan work) these add. For the binomial SPFA model the
log posterior, up to a constant, is

<a id="eq-joint-posterior"></a>

```math
\underbrace{\sum_{i=1}^{n}
  \log \mathrm{Bernoulli}\!\big(y_i \mid g^{-1}(\mu_{\mathrm{idx}} + x_i^\top \beta)\big)}_{\text{IPD likelihood}}
\;+\;
\underbrace{\sum_{k}
  \log \mathrm{Bin}\!\big(r_k \mid n_k, \bar p_{\mathrm{cmp},k}\big)}_{\text{AgD likelihood}}
\;+\;
\underbrace{\log p(\mu_{\mathrm{idx}}) + \log p(\mu_{\mathrm{cmp}}) + \log p(\beta)}_{\text{priors}} .
 \qquad(34)
```

Read left to right, this is the whole document in one line: the IPD term
is the GLM of Part I
([Section 4](Part-I-Foundations#sec-glm) and
[Equation 13](Part-I-Foundations#eq-ipd)); the
$`\bar p_{\mathrm{cmp},k}`$ inside the AgD term is the integral of
[Section 9](#sec-integration) evaluated
on the grid ([Equation 25](#eq-pbar));
and the prior terms are those of
[Section 12](#sec-priors). For the other
families, swap the two likelihood terms for their
[Section 10](#sec-agd-likelihoods) and
[Section 11](#sec-survival) versions; the
structure is identical.

The parameter count is small: SPFA has $`2 + p`$ parameters (two
intercepts and the shared coefficient vector), plus any family auxiliary
($`\sigma`$, a survival shape, the $`J - 1`$ spline log-ratios and
$`\sigma_{\text{smooth}}`$). The relaxed model adds another $`p`$ for
$`\beta_{\mathrm{cmp}}`$. Stan receives this as a data list (the design
matrices, the integration grids, the prior hyperparameters) and returns
posterior draws of every parameter, plus the generated quantities of
Part IV. The pipeline, end to end:

1.  **Data in.** `set_ipd()` and `set_agd()` define the two sources;
    `add_integration()` builds the grid $`\tilde x_1, \dots, \tilde x_M`$
    ([Section 9](#sec-integration)).
2.  **Model.** `mlumr()` assembles 2 for the chosen family, link, and
    SPFA/relaxed model.
3.  **Fit.** Stan samples the posterior by Hamiltonian Monte Carlo
    ([Section 5.3](Part-I-Foundations#sec-mcmc)).
4.  **Draws out.** Every estimand
    ([Section 14](Part-IV-What-mlumr-reports#sec-estimands)) and
    every diagnostic
    1)  is computed from the draw matrix.

---

[Contents](Mathematical-Foundations) | Previous: [Part II: The indirect comparison problem](Part-II-The-indirect-comparison-problem) | Next: [Part IV: What mlumr reports](Part-IV-What-mlumr-reports)
