[Contents](Mathematical-Foundations) | Previous: [Part IV: What mlumr reports](Part-IV-What-mlumr-reports) | Next: [Appendices](Appendices)

# Part V: Computation, benchmarks, diagnostics

<a id="sec-computation"></a>

# 15 Computational reparameterizations

Two transformations make the sampler of
[Section 5.3](Part-I-Foundations#sec-mcmc) faster and more
reliable. Both preserve the linear predictor algebra. The thin QR
transform also preserves the prior because the package evaluates priors
on the recovered coefficients. Centering changes which intercept a fixed
numerical intercept prior describes, so its likelihood is equivalent but
its posterior need not be identical.

<a id="sec-centering"></a>

## 15.1 Covariate centering

Raw covariates (age 60, biomarker 200) put the intercept far from the
data and couple it tightly to the slopes, producing a stretched
posterior that the sampler traverses slowly. `mlumr` centers every
covariate at a pooled mean of the IPD rows and the declared AgD means,
each AgD row weighted by the population it represents
(`.mlumr_center_covariates()`), so the intercept becomes the linear
predictor at the average patient. At the likelihood level, shifting $`x`$
by a constant $`\bar x`$ and absorbing $`\bar x^\top \beta`$ into the
intercept leaves every linear predictor,

<a id="eq-centering"></a>

```math
\mu + x^\top \beta = \underbrace{(\mu + \bar x^\top \beta)}_{\text{new intercept}} + (x - \bar x)^\top \beta,
 \qquad(38)
```

and therefore every cell of
[Equation 35](Part-IV-What-mlumr-reports#eq-cell), unchanged.
However, `mlumr` places the supplied intercept prior on the centered
intercept. Unless that prior is transformed jointly with the slopes,
`center = TRUE` and `center = FALSE` can induce different priors and
different posteriors. The package stores $`\bar x`$ so that `predict()`
can map raw covariate values back onto the model scale.

``` r
age_raw <- 60 + 8 * x                    # the covariate of Section 5, in years
log_post_raw <- function(mu, beta) {
  eta <- mu + beta * age_raw
  sum(y * eta - log1p(exp(eta))) - 0.5 * (mu / 10)^2 - 0.5 * (beta / 2.5)^2
}
grid_post <- function(f, mu_seq, beta_seq) {
  lp <- outer(mu_seq, beta_seq, Vectorize(f))
  d <- exp(lp - max(lp))
  data.frame(mu = rep(mu_seq, times = length(beta_seq)),
             beta = rep(beta_seq, each = length(mu_seq)),
             density = as.vector(d / sum(d)))
}
raw_df <- grid_post(log_post_raw, seq(-16, -4, length.out = 121),
                    seq(0.06, 0.26, length.out = 121))
cen_df <- grid_post(function(m, b) log_post(c(m, b)), seq(-1.5, 0.5, length.out = 121),
                    seq(0, 2, length.out = 121))
param_levels <- c("raw covariate (age in years)", "centered covariate")
both <- rbind(cbind(raw_df, parameterization = param_levels[1]),
              cbind(cen_df, parameterization = param_levels[2]))
both$parameterization <- factor(both$parameterization, levels = param_levels)
# Scale each panel to its own peak so both show the same contour levels.
both$density <- ave(both$density, both$parameterization, FUN = function(d) d / max(d))
ggplot(both, aes(mu, beta, z = density)) +
  geom_contour(color = "#4477AA", bins = 8) +
  facet_wrap(~parameterization, scales = "free") +
  labs(x = expression(mu), y = expression(beta))
```

![Why centering helps, on the logistic example of Section 5. Left: the
posterior of intercept and slope when the covariate is age in years
(mean 60); the two parameters are almost perfectly correlated and the
posterior is a long thin ridge that a sampler must travel along. Right:
the same model with age centered at its mean; the ridge becomes a round
hill. The likelihood is identical in both, only the parameterization
changed.](images/mathematical-foundations/centering-figure-1.png)

``` r
post_cor <- function(d) {
  m_mu <- sum(d$density * d$mu)
  m_b <- sum(d$density * d$beta)
  sum(d$density * (d$mu - m_mu) * (d$beta - m_b)) /
    sqrt(sum(d$density * (d$mu - m_mu)^2) * sum(d$density * (d$beta - m_b)^2))
}
round(c(correlation_raw = post_cor(raw_df), correlation_centered = post_cor(cen_df)), 3)
```

         correlation_raw correlation_centered 
                  -0.995               -0.125 

``` r
stopifnot(abs(post_cor(raw_df)) > 0.9, abs(post_cor(cen_df)) < 0.5)
```

<a id="sec-qr"></a>

## 15.2 The thin QR reparameterization

Correlated covariates produce correlated coefficients, another hard
shape for the sampler. The fix is the **thin QR decomposition**. Stack
the full design matrix $`D`$ (intercept dummies plus covariates, IPD rows
above integration rows) and factor it as $`D = QR`$, where $`Q`$ has
orthonormal columns (uncorrelated, unit-scale) and $`R`$ is upper
triangular. Sampling is done on the rotated coefficients $`\tilde\beta`$
and the original coefficients recovered afterward:

<a id="eq-qr"></a>

```math
D = QR, \qquad
\eta = D\beta = Q\,(R\beta) = Q\tilde\beta, \qquad
\beta = R^{-1}\tilde\beta .
 \qquad(39)
```

`mlumr` scales $`Q`$ by $`\sqrt{N - 1}`$ (and $`R`$ correspondingly) so the
rotated coefficients have a standard regression scale, then recovers
$`\texttt{allbeta} = R^{-1}\tilde\beta`$ in Stan, with the first two
entries the intercepts. Because the map $`\tilde\beta \mapsto \beta`$ is
linear and fixed (it does not depend on the parameters), the priors,
which `mlumr` places on the *original* $`\beta`$, need no Jacobian
adjustment; the transform is pure bookkeeping. QR is off by default
(`qr = FALSE`): then $`R^{-1}`$ is the identity, $`\tilde\beta = \beta`$,
and the logit and identity-link models use Stan’s fused
`bernoulli_logit_glm` and `normal_id_glm` likelihoods.

``` r
# Thin QR on a small centered design, verifying the two claims:
# (1) Q has orthonormal columns after the sqrt(N-1) scaling;
# (2) recovering beta from beta_tilde is exact.
set.seed(2026)
n <- 50
x1 <- rnorm(n)
x2 <- 0.8 * x1 + rnorm(n, sd = 0.3)        # deliberately correlated
D <- cbind(intercept = 1, x1 = x1 - mean(x1), x2 = x2 - mean(x2))

qrD <- qr(D)
Q <- qr.Q(qrD) * sqrt(n - 1)                # scaled orthonormal factor
R <- qr.R(qrD) / sqrt(n - 1)
R_inv <- solve(R)

beta_true <- c(0.5, 1.2, -0.7)              # original-scale coefficients
beta_tilde <- R %*% beta_true               # rotated coefficients Stan samples
beta_recovered <- R_inv %*% beta_tilde      # allbeta = R_inv %*% beta_tilde

orthonormality_error <- max(abs(crossprod(Q) / (n - 1) - diag(3)))
recovery_error <- max(abs(beta_recovered - beta_true))
# Same linear predictor either way:
linpred_error <- max(abs(D %*% beta_true - Q %*% beta_tilde))

round(c(orthonormality_error = orthonormality_error,
        recovery_error = recovery_error,
        linpred_error = linpred_error), 12)
```

    orthonormality_error       recovery_error        linpred_error 
                       0                    0                    0 

``` r
stopifnot(orthonormality_error < 1e-10, recovery_error < 1e-10,
          linpred_error < 1e-10)
```

Orthonormality holds to machine precision, the coefficient recovery is
exact, and the linear predictor (hence the likelihood, hence every
estimand) is identical to machine precision. The QR reparameterization
improves sampler efficiency without changing the model.

<a id="sec-benchmarks"></a>

# 16 The frequentist benchmarks: naive() and stc()

Alongside the Bayesian model, `mlumr` provides two fast frequentist
comparators. Neither is the recommended analysis; both exist to anchor
expectations and to show, in your own data, how much the population
adjustment moves the answer.

<a id="sec-delta-method"></a>

## 16.1 The delta method

Both benchmarks need standard errors for transformed quantities, and
both use the **delta method**: if an estimate $`\hat\theta`$ has standard
error $`\mathrm{se}(\hat\theta)`$, then a smooth function $`f(\hat\theta)`$
has approximate standard error

<a id="eq-delta"></a>

```math
\mathrm{se}\big(f(\hat\theta)\big) \approx \big|f'(\hat\theta)\big|\,\mathrm{se}(\hat\theta),
 \qquad(40)
```

a first-order Taylor expansion: near $`\hat\theta`$ the function looks
linear with slope $`f'`$, so it scales the standard error by $`|f'|`$. For
several parameters the scalar derivative becomes a gradient and the
variance a quadratic form $`\nabla f^\top V \nabla f`$.

<a id="sec-naive"></a>

## 16.2 naive(): the crude comparison

`naive()` is the unadjusted comparison of
[Section 6.4](Part-II-The-indirect-comparison-problem#sec-naive-toy) made
explicit. It forms the crude cross-population contrast on the link scale
and attaches a delta-method standard error. For binary outcomes under
the logit link the log odds ratio standard error is the textbook

<a id="eq-naive-lor-se"></a>

```math
\mathrm{se}(\widehat{\mathrm{LOR}}) = \sqrt{\frac{1}{a} + \frac{1}{b} + \frac{1}{c} + \frac{1}{d}}
 \qquad(41)
```

from the four cell counts (with analogous formulas for risk ratio, risk
difference, and rate ratio; an arm with zero or all events is first
moved slightly off the boundary so the variance stays finite), and for
survival a Cox proportional-hazards log hazard ratio comparing the index
IPD against the comparator pseudo-IPD. It has no single standardized
target population. A gap from an adjusted result reflects
standardization, outcome-model assumptions, and target definitions
together; it is not an estimate of bias removed by adjustment.

> [!TIP]
>
> ### Check it by hand
>
> With $`r = 24`$ events out of $`n = 50`$ in one arm, the log-odds standard
> error contribution is
> $`\sqrt{1/24 + 1/26} = \sqrt{0.0417 + 0.0385} = \sqrt{0.0801} = 0.283`$
> (here $`a = 24`$ events, $`b = 26`$ non-events).

<a id="sec-stc"></a>

## 16.3 stc(): simulated treatment comparison

`stc()` implements the G-computation of
[Section 8.1](Part-III-The-model#sec-stc-trap). It fits the
GLM of [Equation 13](Part-I-Foundations#eq-ipd) to the
single index-treatment IPD arm, predicts and averages that treatment’s
outcome in the comparator population, and contrasts the result with the
observed comparator outcome in the same population. It does not
standardize either treatment to the index population. Applying the
returned effect to the index or another decision target is a separate
effect-equality assumption ([D. M. Phillippo et al.
2016](Appendices#ref-Phillippo2016)). For non-survival families it propagates
coefficient and comparator-outcome uncertainty by a fixed-grid delta
method. Ren et al. instead bootstrap the IPD fit and reconstructed
target distribution ([Ren et al. 2024](Appendices#ref-Ren2024)). For survival it
fits a parametric distribution with `flexsurv`, computes the RMST
difference, and gets a standard error by nonparametric bootstrap.
Nonlinear models require integration over the comparator covariates
rather than substitution of their means.

> [!NOTE]
>
> ### Why both benchmarks, and what each retains
>
> `naive()` does not adjust for covariate imbalance. `stc()`
> standardizes the index-treatment outcome to the comparator covariate
> distribution, while ML-UMR jointly models both outcome sources and can
> standardize both treatment models to explicit targets. None removes
> bias from unmeasured prognostic differences, model misspecification,
> lack of overlap, or unsupported cross-treatment assumptions.
> Matching-adjusted indirect comparison (MAIC) ([Signorovitch et al.
> 2010](Appendices#ref-Signorovitch2010)), the other major population-adjustment
> method, reweights the IPD to match the comparator moments rather than
> modeling outcomes; it is outside this package’s scope but solves the
> same imbalance problem from the weighting side.

<a id="sec-diagnostics"></a>

# 17 Diagnostics

A posterior is only as trustworthy as the sampler that produced it and
the model that defined it. `mlumr` exposes the standard checks.

<a id="sec-convergence"></a>

## 17.1 Convergence: Rhat and effective sample size

The sampler runs several chains
([Section 5.3](Part-I-Foundations#sec-mcmc)). **Rhat**
compares the variance *between* chains to the variance *within* chains:
if the chains have mixed and forgotten their starting points, the two
variances agree and Rhat is near 1. Values above 1.01 ([Vehtari et al.
2021](Appendices#ref-Vehtari2021)) indicate that the chains have not fully mixed;
`mlumr` warns above 1.01 and more strongly above 1.05. The **effective
sample size** estimates how many genuinely independent draws the
autocorrelated chain is worth; small values mean wide Monte Carlo error
on the posterior summaries. Both are computed as in
[Section 5.5](Part-I-Foundations#sec-bayes-diagnostics) and
reported per parameter.

<a id="sec-model-comparison"></a>

## 17.2 Model comparison: DIC, WAIC, LOO

To compare the SPFA and relaxed models (or different covariate sets),
`mlumr` offers three information criteria, all built from the pointwise
log-likelihood columns (`log_lik_ipd` and `log_lik_agd`) that the Stan
models emit.

The **deviance information criterion** (DIC) ([Spiegelhalter et al.
2002](Appendices#ref-Spiegelhalter2002)) trades fit against complexity. With
deviance $`D = -2\log L`$ evaluated per draw, `mlumr` uses the
variance-based effective number of parameters ([Gelman et al.
2004](Appendices#ref-Gelman2004))

<a id="eq-dic"></a>

```math
p_D = \tfrac{1}{2}\mathrm{Var}(D),
\qquad
\mathrm{DIC} = \bar D + p_D,
 \qquad(42)
```

(in `R/diagnostics.R`, `pD <- 0.5 * var(D)`), which is more stable for
multimodal posteriors than the plug-in alternative. Lower DIC is better.
**WAIC** and **PSIS-LOO** ([Vehtari, Gelman, and Gabry
2017](Appendices#ref-Vehtari2017)) estimate out-of-sample predictive accuracy more
directly from the same pointwise log-likelihoods, with LOO reporting
Pareto $`k`$ diagnostics that flag observations the approximation handles
poorly.

> [!TIP]
>
> ### Check it by hand
>
> Suppose four posterior draws give deviances $`D = (100, 104, 102, 98)`$.
> Then $`\bar D = 101`$, the sample variance is
> $`\mathrm{Var}(D) = \frac{1}{3}\big[(-1)^2 + 3^2 + 1^2 + (-3)^2\big]
= 20/3 = 6.667`$, so $`p_D = 3.333`$ and
> $`\mathrm{DIC} = 101 + 3.333 = 104.333`$.

``` r
D <- c(100, 104, 102, 98)            # per-draw deviance, -2 log L
D_bar <- mean(D)
pD <- 0.5 * var(D)                   # variance-based effective parameters
DIC <- D_bar + pD
round(c(D_bar = D_bar, pD = pD, DIC = DIC), 3)
```

      D_bar      pD     DIC 
    101.000   3.333 104.333 

``` r
stopifnot(abs(DIC - 104.333) < 1e-2)
```

<a id="sec-sensitivity"></a>

## 17.3 Prior and integration sensitivity

Two model-level checks close the loop. `prior_sensitivity()` refits
under perturbed priors and reports how much each estimand moves, which
matters most for the regularized $`\beta_{\mathrm{cmp}}`$ of the relaxed
model
([Section 10.5](Part-III-The-model#sec-spfa-relaxed)). And
the integration doubling check of
[Section 9.4](Part-III-The-model#sec-check-integration)
becomes a model diagnostic: refit with a larger $`M`$ and confirm the
estimands hold still. If they drift, the integration grid, not the data,
was driving the answer.

<a id="sec-summary"></a>

# 18 The whole pipeline, and its limits

Putting all five parts together, an ML-UMR analysis is one path:

1.  **Set up the data.** `set_ipd()` for the index IPD, `set_agd()` (or
    `set_agd_surv()` for survival) for the comparator summary,
    `add_integration()` to build the grid
    ([Section 9](Part-III-The-model#sec-integration)).
2.  **Fit the model.** `mlumr()` assembles the joint posterior
    2)  for the chosen family, link, and SPFA or relaxed model, and Stan
        samples it
        ([Section 5.3](Part-I-Foundations#sec-mcmc)).
3.  **Read the estimands.** `marginal_effects()` and `predict()` report
    the four-cell contrasts of
    [Section 14](Part-IV-What-mlumr-reports#sec-estimands), per
    population.
4.  **Check.** Convergence (Rhat, ESS), model comparison (DIC, WAIC,
    LOO), and prior and integration sensitivity (1).
5.  **Benchmark.** `naive()` and `stc()` for context
    ([Section 16](#sec-benchmarks)).

What to report alongside the estimate is the assumption set of
[Section 6.5](Part-II-The-indirect-comparison-problem#sec-assumptions), and the
strongest of them, conditional exchangeability, is untestable here. The
main limitations:

- **Untestable exchangeability.** No within-trial randomized contrast
  can reveal residual confounding in the unanchored two-trial setting.
  The covariate set must be argued, not tested.
- **Weak identification of $`\beta_{\mathrm{cmp}}`$.** The relaxed model’s
  comparator coefficients lean on the prior; report prior sensitivity.
- **Positivity and extrapolation.** Where the covariate distributions do
  not overlap, the model extrapolates; the integration grid can generate
  covariate profiles the IPD never observed.
- **Spline boundaries.** The M-spline baseline is least constrained
  beyond the last knot, so survival extrapolation past the data needs
  care ([Jackson 2023](Appendices#ref-Jackson2023)).
- **Reconstruction uncertainty.** The comparator pseudo-IPD enter the
  likelihood as observed data, so survival credible intervals are
  conditional on that one reconstruction; digitize the curve more than
  once and report the spread across refits.

For deeper treatment, the package vignettes walk through each outcome
family with worked examples.

---

[Contents](Mathematical-Foundations) | Previous: [Part IV: What mlumr reports](Part-IV-What-mlumr-reports) | Next: [Appendices](Appendices)
