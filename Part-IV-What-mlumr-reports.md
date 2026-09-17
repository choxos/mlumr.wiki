[Contents](Mathematical-Foundations) | Previous: [Part III: The ML-UMR model](Part-III-The-model) | Next: [Part V: Computation, benchmarks, diagnostics](Part-V-Computation-benchmarks-and-diagnostics)

# Part IV: What mlumr reports

<a id="sec-estimands"></a>

# 14 From draws to answers: the estimands

A fitted model is a matrix of posterior draws
([Section 5.6](Part-I-Foundations#sec-returns)). An
**estimand** is a specific number we want, computed from those draws.
This section defines every estimand `mlumr` reports and shows how each
comes out of the four-cell table of
[Table 3](Part-II-The-indirect-comparison-problem#tbl-fourcells), once per
posterior draw, so that all of them inherit full Bayesian uncertainty
for free.

<a id="sec-four-cells-estimands"></a>

## 14.1 The four cells, per draw

Recall the four treatment-by-population cells
([Table 3](Part-II-The-indirect-comparison-problem#tbl-fourcells)). For a single
posterior draw, each cell is the population-averaged outcome of one
treatment in one population:

<a id="eq-cell"></a>

```math
\bar\theta_{t, P} = \frac{1}{|P|}\sum_{x \in P}
  g^{-1}\!\big(\mu_t + x^\top \beta_t\big),
 \qquad(35)
```

where the index population is represented by the IPD covariates and the
comparator population by the integration grid (with several AgD rows,
each row’s grid average is weighted by the population the row
represents: its sample size for binomial and normal rows, its exposure
for Poisson rows), $`\mu_t`$ is the intercept of treatment $`t`$, and
$`\beta_t`$ is the shared $`\beta`$ (SPFA) or the treatment-specific one
(relaxed). Computing
[Equation 35](#eq-cell) for all four
cells, on every draw, yields four columns of draws; every estimand below
is a contrast of two cells in the same population (the same column of
[Table 3](Part-II-The-indirect-comparison-problem#tbl-fourcells)), summarized
across draws into a posterior mean and credible interval. Because each
contrast is formed *within* a draw, the correlations between cells are
handled correctly and no delta method is needed.

<a id="sec-est-binomial"></a>

## 14.2 Binomial estimands

For binary outcomes, with $`p_{t,P}`$ the cell probability of
[Equation 35](#eq-cell), each population
$`P`$ yields three estimands:

<a id="eq-binomial-estimands"></a>

```math
\mathrm{LOR}_P = \mathrm{logit}(p_{\mathrm{idx},P}) - \mathrm{logit}(p_{\mathrm{cmp},P}),
\quad
\mathrm{RD}_P = p_{\mathrm{idx},P} - p_{\mathrm{cmp},P},
\quad
\mathrm{RR}_P = \frac{p_{\mathrm{idx},P}}{p_{\mathrm{cmp},P}} .
 \qquad(36)
```

A deliberate design choice: the log odds ratio is **always** computed
from the logit of the cell probabilities, even when the model was fitted
with a probit or cloglog link. The cell probabilities are link-free
(they are response-scale averages), so reporting their logit keeps the
LOR comparable across fits with different links. (In Stan the LOR is
formed from the log event and log non-event probabilities, so it stays
finite when a cell probability is close to 0 or 1.) The risk difference
and risk ratio are natural-scale contrasts with null values 0 and 1
respectively.

<a id="sec-est-other"></a>

## 14.3 Continuous and count estimands

For continuous outcomes the estimand is the **mean difference**
$`\mathrm{MD}_P = \bar\theta_{\mathrm{idx},P} - \bar\theta_{\mathrm{cmp},P}`$,
collapsible and reported on the outcome’s own scale. For counts the
estimand is the **rate ratio**
$`\mathrm{RR}_P = \bar\lambda_{\mathrm{idx},P} / \bar\lambda_{\mathrm{cmp},P}`$
on the natural scale (null value 1), with the cell rates
exposure-weighted across AgD rows.

<a id="sec-est-survival"></a>

## 14.4 Survival estimands

Survival reports both a hazard-scale and a time-scale effect, because
neither alone tells the whole story under possibly non-proportional
hazards.

- **Intercept contrast.** $`\delta_{\mathrm{cond}} = \mu_{\mathrm{idx}} -
  \mu_{\mathrm{cmp}}`$ (`delta_conditional`). It is a conditional log
  hazard ratio (PH) or log time ratio (AFT) only when the two arms share
  one baseline shape (`aux_by = "none"`) and one coefficient vector.
  Under the default `aux_by = ".study"` each arm has its own shape, and
  the contrast is an intercept difference under the model’s
  normalization, not a treatment effect.
- **Scalar marginal effect.** For the PH distributions `delta_index` and
  `delta_comparator` are marginal log hazard ratios in the $`t \to 0`$
  limit, $`\log \mathbb{E}_x[e^{\eta_{\mathrm{idx}}(x)}] - \log
  \mathbb{E}_x[e^{\eta_{\mathrm{cmp}}(x)}]`$ in each population;
  `marginal_effects()` exponentiates them and, when the arms have
  different baseline shapes, evaluates the marginal ratio at a chosen
  time instead (`at_time`). For the AFT distributions the scalar is
  $`\exp(\mathbb{E}_x[\eta_{\mathrm{idx}}(x)] -
  \mathbb{E}_x[\eta_{\mathrm{cmp}}(x)])`$, a population time ratio when
  one shape and one coefficient vector are shared.
- **Marginal survival curves.** $`\bar S_{t,P}(\cdot)`$, each cell’s
  population-averaged survival curve, the survival analogue of
  [Equation 35](#eq-cell).
- **Marginal hazard.** The population hazard is *survivor-weighted*, not
  a plain average, because at time $`t`$ only those still at risk
  contribute: <a id="eq-marginal-hazard"></a>

```math
\bar h(t) = \frac{\mathbb{E}_x[h(t \mid x) S(t \mid x)]}{\mathbb{E}_x[S(t \mid x)]} .
   \qquad(37)
```
- **Time-varying marginal log hazard ratio.**
  $`\log\big(\bar h_{\mathrm{idx}}(t) / \bar h_{\mathrm{cmp}}(t)\big)`$,
  which moves over time even when the conditional hazards are
  proportional, because the hazard ratio is non-collapsible
  ([Section 7.3](Part-II-The-indirect-comparison-problem#sec-collapsibility)),
  and moves further under the relaxed model.
- **Restricted mean survival time** (RMST) up to a horizon $`\tau`$, the
  area under the survival curve, $`\mathrm{RMST}(\tau) = \int_0^\tau
  \bar S(t)\,\mathrm{d}t`$, with the **RMST difference** as a collapsible
  time-scale contrast. `mlumr` computes the integral by the trapezoidal
  rule over a grid of `n_rmst_grid` points (default 100) from zero to
  `rmst_horizon`.
- **Median survival**, the time at which $`\bar S(t) = 0.5`$, found by
  linear interpolation of the survival curve over `pred_times`, with
  $`S(0) = 1`$ as the first point.

The RMST integral is worth seeing concretely, since it is just the area
under a curve.

``` r
lambda <- 0.1
S <- function(t) exp(-lambda * t)
tau <- 12
grid <- seq(0, tau, length.out = 200)
Svals <- S(grid)

# Trapezoidal rule: sum of (width) * (average height) over adjacent points.
trapz <- function(x, y) sum(diff(x) * (head(y, -1) + tail(y, -1)) / 2)
rmst_trapezoid <- trapz(grid, Svals)
rmst_closed <- (1 / lambda) * (1 - exp(-lambda * tau))   # exact for exponential

ggplot(data.frame(t = grid, S = Svals), aes(t, S)) +
  geom_area(fill = "#4477AA", alpha = 0.3) +
  geom_line(linewidth = 0.9, color = "#4477AA") +
  annotate("text", x = 4, y = 0.55,
           label = sprintf("RMST(12) = %.3f", rmst_trapezoid)) +
  labs(x = "time t", y = "S(t)")
```

![Restricted mean survival time as the shaded area under the survival
curve up to the horizon tau = 12. The trapezoidal rule sums the areas of
thin trapezoids; for the exponential here it matches the closed-form
RMST to three
decimals.](images/mathematical-foundations/trapezoid-rmst-1.png)

``` r
round(c(trapezoid = rmst_trapezoid, closed_form = rmst_closed,
        error = abs(rmst_trapezoid - rmst_closed)), 4)
```

      trapezoid closed_form       error 
         6.9881      6.9881      0.0000 

``` r
stopifnot(abs(rmst_trapezoid - rmst_closed) < 1e-3)
```

<a id="sec-est-transport"></a>

## 14.5 Which estimands transport, and which are population-specific

Collapsibility and transportability are different properties. A
collapsible estimand such as a mean difference, risk difference, risk
ratio, rate ratio, or RMST difference is well defined after averaging
within a named population, but it can still vary across populations when
conditional effects vary with covariates. A non-collapsible odds ratio
or hazard ratio can vary across populations even without such effect
modification. Consequently, no effect measure is assumed transportable
merely because it is collapsible. `mlumr` returns population-labeled
estimands so these differences remain visible ([D. M. Phillippo et al.
2016](Appendices#ref-Phillippo2016)).

---

[Contents](Mathematical-Foundations) | Previous: [Part III: The ML-UMR model](Part-III-The-model) | Next: [Part V: Computation, benchmarks, diagnostics](Part-V-Computation-benchmarks-and-diagnostics)
