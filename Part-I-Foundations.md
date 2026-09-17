[Contents](Mathematical-Foundations) | Next: [Part II: The indirect comparison problem](Part-II-The-indirect-comparison-problem)

# Part I: Foundations

<a id="sec-problem"></a>

# 1 What problem mlumr solves

Imagine you have run a clinical trial of a new treatment. Call it the
**index treatment**. You have the full dataset: one row per patient,
with each patient’s outcome and baseline characteristics (age, disease
severity, prior treatment history, and so on). This is **individual
patient data**, or IPD.

A competitor drug, the **comparator treatment**, was studied in a
different trial, by different people, in a different population. You
were not given their dataset. All you have is what they published: a
single summary of one arm, such as “24 of 50 patients responded”, or
“mean change 5.2 (standard error 1.1)”, or a Kaplan-Meier curve in a
figure. This is **aggregate data**, or AgD.

You want to answer the question every health technology assessment
committee asks: *how does the index treatment compare to the
comparator?*

Two things make this hard.

1.  **The trials enrolled different patients.** If the comparator trial
    enrolled healthier patients, its arm will look better for reasons
    that have nothing to do with the drug. Simply comparing the two
    published response rates confuses the treatment with the population.
2.  **There is no common anchor.** In a connected network of trials,
    each trial compares its treatments against some shared reference arm
    (often placebo), and within-trial randomization cancels a great deal
    of between-trial difference. Here neither trial contains the other’s
    treatment, and there is no shared third arm. The comparison is
    **unanchored**: we must model absolute outcomes, not just relative
    effects, and we inherit a stronger set of assumptions for doing so
    ([David M. Phillippo et al. 2018](Appendices#ref-Phillippo2018); [D. M.
    Phillippo et al. 2016](Appendices#ref-Phillippo2016)).

``` r
nodes_anchored <- data.frame(
  x = c(0, 2, 1), y = c(0, 0, 1.6),
  label = c("A", "B", "C"), panel = "Anchored (connected)"
)
edges_anchored <- data.frame(
  x = c(0, 2), y = c(0, 0), xend = c(1, 1), yend = c(1.6, 1.6),
  panel = "Anchored (connected)"
)
nodes_unanchored <- data.frame(
  x = c(0, 2), y = c(0.8, 0.8),
  label = c("Index\n(IPD)", "Comparator\n(AgD)"),
  panel = "Unanchored (disconnected)"
)
ggplot() +
  geom_segment(
    data = edges_anchored,
    aes(x = x, y = y, xend = xend, yend = yend),
    linewidth = 0.8, color = "grey40"
  ) +
  geom_point(
    data = rbind(nodes_anchored[, c("x", "y", "panel")],
                 nodes_unanchored[, c("x", "y", "panel")]),
    aes(x = x, y = y), size = 16, shape = 21,
    fill = "#4477AA", color = "grey20"
  ) +
  geom_text(
    data = rbind(nodes_anchored, nodes_unanchored),
    aes(x = x, y = y, label = label),
    color = "white", size = 3, fontface = "bold", lineheight = 0.9
  ) +
  facet_wrap(~panel) +
  coord_cartesian(xlim = c(-0.6, 2.6), ylim = c(-0.5, 2.1)) +
  theme_void(base_size = 12) +
  theme(strip.text = element_text(face = "bold", size = 11))
```

![Anchored versus unanchored evidence. Left: an anchored network, where
both trials share a common comparator C, and the indirect comparison of
A versus B can be built from two randomized within-trial contrasts.
Right: the unanchored setting mlumr addresses, where the index trial
(IPD) and the comparator trial (AgD) share no treatment, so the network
is
disconnected.](images/mathematical-foundations/network-schematic-1.png)

The `mlumr` package implements **multilevel unanchored meta-regression**
(ML-UMR), the unanchored specialization of multilevel network
meta-regression (ML-NMR) ([D. M. Phillippo et al.
2020](Appendices#ref-Phillippo2020); [Chandler and Ishak
2025](Appendices#ref-ChandlerIshak2025), [2026](Appendices#ref-ChandlerIshak2026)). The idea
in one sentence: *fit a single individual-level outcome model to your
IPD, and force the same model, averaged over the comparator population’s
covariate distribution, to reproduce the comparator’s published
summary.* The treatment comparison then comes out of the fitted model,
adjusted for the measured differences between the two populations, with
full Bayesian uncertainty.

This document explains every piece of mathematics behind that sentence,
assuming only high-school algebra at the start. We build up in five
parts:

- **Part I (this part)** assembles the toolbox: vectors and matrices,
  probability distributions, regression with link functions, and
  Bayesian inference with hand-written samplers and diagnostics.
- **Part II** explains why crude comparisons mislead, and introduces the
  distinction between conditional and marginal effects that runs through
  everything else.
- **Part III** builds the ML-UMR model itself: the two likelihoods, the
  quasi-Monte Carlo integration machinery, and the prior distributions.
- **Part IV** explains exactly what the package reports: the estimands.
- **Part V** covers the computational devices, the frequentist benchmark
  methods `naive()` and `stc()`, and the diagnostics.
- Four appendices map every displayed equation to the line of package
  code that implements it, collect the notation, tabulate the nine
  survival distributions, and record reproducibility details.

Readers comfortable with regression and Bayesian basics can skim Part I
and start at [Section 6](Part-II-The-indirect-comparison-problem#sec-crude).

> [!NOTE]
>
> ### Notation contract
>
> Throughout, the index-treatment intercept is $`\mu_{\mathrm{idx}}`$ and
> the comparator intercept is $`\mu_{\mathrm{cmp}}`$. The prognostic
> coefficient vector is $`\beta`$ (shared between treatments under the
> SPFA model) or the pair $`\beta_{\mathrm{idx}}`$, $`\beta_{\mathrm{cmp}}`$
> (relaxed model), with effect modification parameterized as
> $`\Delta\beta = \beta_{\mathrm{idx}} - \beta_{\mathrm{cmp}}`$. The link
> function is $`g`$, the comparator covariate density is
> $`f_{\mathrm{cmp}}(x)`$, and $`\tilde{x}_1, \dots, \tilde{x}_M`$ are the
> $`M`$ integration points (the package argument `n_int`). Appendix B is a
> complete glossary.

<a id="sec-toolbox"></a>

# 2 The math toolbox

This section builds the four tools the rest of the document leans on:
the inner product (and matrix multiplication), the exponential and
logarithm, expectation, and Jensen’s inequality. If you can follow the
arithmetic here, nothing later is out of reach.

<a id="sec-innerproduct"></a>

## 2.1 Vectors, and the inner product as a weighted sum

A **vector** is just an ordered list of numbers. A patient’s covariates
form a vector: if we record age (centered, in decades) and biomarker
level, then patient $`i`$ might have

```math
x_i = \begin{pmatrix} 0.4 \\ 1.2 \end{pmatrix},
```

meaning age 4 years above the reference and biomarker 1.2 units. A
regression model attaches a **coefficient vector** $`\beta`$ of the same
length, say $`\beta = (0.5, -1)^\top`$, where the superscript $`\top`$ means
“transpose” (write the column as a row, or vice versa).

The **inner product** (also called the dot product) multiplies matching
entries and adds them up:

<a id="eq-innerproduct"></a>

```math
x_i^\top \beta \;=\; \sum_{j=1}^{p} x_{ij}\,\beta_j .
 \qquad(1)
```

For our patient:
$`x_i^\top \beta = (0.4)(0.5) + (1.2)(-1) = 0.20 - 1.20 =
-1.00`$. Read it as a *weighted sum*: each covariate contributes its
value times its weight. Every regression model in this document is built
on this operation. The coefficient $`\beta_j`$ answers: “if covariate $`j`$
increases by one unit and nothing else changes, how much does the
weighted sum change?”

<a id="sec-matmul"></a>

## 2.2 Matrices, and matrix multiplication row by row

Stack the covariate vectors of $`n`$ patients as the rows of a table and
you have the **design matrix** $`X`$, with $`n`$ rows and $`p`$ columns.
Multiplying the matrix by the coefficient vector,

<a id="eq-matvec"></a>

```math
X\beta \;=\;
\begin{pmatrix} x_1^\top \beta \\ x_2^\top \beta \\ \vdots \\ x_n^\top \beta \end{pmatrix},
 \qquad(2)
```

performs the inner product of
[Equation 1](#eq-innerproduct) once per
row and returns one weighted sum per patient. That is all matrix-vector
multiplication is: a batch of weighted sums. More generally, the product
of an $`n \times p`$ matrix $`A`$ and a $`p \times q`$ matrix $`B`$ is the
$`n \times q`$ matrix whose $`(i, k)`$ entry is the inner product of row $`i`$
of $`A`$ with column $`k`$ of $`B`$:

<a id="eq-matmat"></a>

```math
(AB)_{ik} = \sum_{j=1}^{p} A_{ij} B_{jk}.
 \qquad(3)
```

Two special matrices recur later. The **identity matrix** $`I`$ has ones
on the diagonal and zeros elsewhere; multiplying by it changes nothing
($`IB = B`$). The **inverse** $`A^{-1}`$ of a square matrix $`A`$, when it
exists, is the matrix that undoes $`A`$: $`A^{-1} A = I`$. We will meet a
third object, the QR factorization, in
[Section 15](Part-V-Computation-benchmarks-and-diagnostics#sec-computation).

> [!TIP]
>
> ### Check it by hand
>
> Take three patients with two covariates each, and
> $`\beta = (0.5, -1)^\top`$:
>
> ```math
> X = \begin{pmatrix} 0.4 & 1.2 \\ -0.6 & 0.0 \\ 1.0 & 0.5 \end{pmatrix},
> \qquad
> X\beta = \begin{pmatrix}
> (0.4)(0.5) + (1.2)(-1) \\
> (-0.6)(0.5) + (0.0)(-1) \\
> (1.0)(0.5) + (0.5)(-1)
> \end{pmatrix}
> = \begin{pmatrix} -1.0 \\ -0.3 \\ 0.0 \end{pmatrix}.
> ```
>
> The chunk below performs the same multiplication digit by digit and
> confirms that R’s `%*%` operator agrees.

``` r
X <- matrix(c(
   0.4, 1.2,
  -0.6, 0.0,
   1.0, 0.5
), nrow = 3, byrow = TRUE)
beta <- c(0.5, -1)

# Each row of X %*% beta is a weighted sum, written out explicitly:
by_hand <- c(
  X[1, 1] * beta[1] + X[1, 2] * beta[2],
  X[2, 1] * beta[1] + X[2, 2] * beta[2],
  X[3, 1] * beta[1] + X[3, 2] * beta[2]
)
builtin <- as.vector(X %*% beta)

data.frame(row = 1:3, by_hand = by_hand, `X %*% beta` = builtin,
           check.names = FALSE)
```

      row by_hand X %*% beta
    1   1    -1.0       -1.0
    2   2    -0.3       -0.3
    3   3     0.0        0.0

``` r
stopifnot(all.equal(by_hand, builtin))
```

<a id="sec-explog"></a>

## 2.3 Exponentials and logarithms

The exponential function $`\exp(x) = e^x`$ and its inverse, the natural
logarithm $`\log(x)`$, convert between additive and multiplicative scales:

<a id="eq-explog"></a>

```math
\exp(a + b) = \exp(a)\exp(b), \qquad \log(ab) = \log(a) + \log(b).
 \qquad(4)
```

Three consequences matter for us. First, $`\exp(x) > 0`$ always, which is
why models for rates and hazards put the regression on the log scale:
any weighted sum, positive or negative, maps to a valid positive rate.
Second, probabilities of independent observations *multiply*, so
log-probabilities *add*; every likelihood computation in `mlumr` happens
on the log scale, where products become sums and tiny numbers like
$`10^{-300}`$ stay representable. Third, $`\log`$ is concave and $`\exp`$ is
convex, which feeds directly into Jensen’s inequality below.

<a id="sec-expectation"></a>

## 2.4 Random variables and expectation

A **random variable** $`X`$ is a quantity whose value is uncertain,
described by a probability distribution. For a discrete variable, the
**expectation** (mean) is the probability-weighted average of its
values,

<a id="eq-expect-discrete"></a>

```math
\mathbb{E}[X] = \sum_x x \, P(X = x),
 \qquad(5)
```

and more generally, for any function $`f`$,

<a id="eq-expect-lotus"></a>

```math
\mathbb{E}[f(X)] = \sum_x f(x)\, P(X = x)
\qquad\text{or}\qquad
\mathbb{E}[f(X)] = \int f(x)\, p(x)\, \mathrm{d}x
 \qquad(6)
```

in the continuous case, where $`p(x)`$ is the probability density. The
integral is the limit of a weighted sum whose weights are the
probabilities of ever-finer slices of the $`x`$ axis. Whenever you see an
integral in this document, you may safely read it as “a weighted average
over the population”. Indeed the entire integration machinery of
[Section 9](Part-III-The-model#sec-integration) exists to
*approximate one such average by an ordinary mean of* $`M`$ numbers.

The **variance** measures spread around the mean,
$`\mathrm{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big]`$, and
its square root is the standard deviation (SD). The standard deviation
of an *estimator* is called its standard error (SE); we will use the SE
repeatedly in
[Section 16](Part-V-Computation-benchmarks-and-diagnostics#sec-benchmarks).

Expectation is **linear**: $`\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] +
b\,\mathbb{E}[Y]`$, with no assumptions about how $`X`$ and $`Y`$ relate.
This simple fact is why *collapsible* effect measures
([Section 7.3](Part-II-The-indirect-comparison-problem#sec-collapsibility))
behave so well: averaging commutes with linear operations.

<a id="sec-jensen"></a>

## 2.5 Jensen’s inequality

Linearity fails for curved functions. If $`f`$ is **convex** (curves
upward, like $`\exp`$), then

<a id="eq-jensen"></a>

```math
f\big(\mathbb{E}[X]\big) \;\le\; \mathbb{E}\big[f(X)\big],
 \qquad(7)
```

with the inequality reversed for concave $`f`$ (like $`\log`$), and equality
only when $`X`$ is constant or $`f`$ is linear. In words: **plugging the
average into a curved function is not the same as averaging the
function’s outputs.**

This inequality is the most important one in this document. The inverse
link functions of [Section 4](#sec-glm)
are curved, and the comparator population is heterogeneous (its
covariates vary from patient to patient), so

```math
g^{-1}\big(\text{average linear predictor}\big)
\;\ne\;
\text{average of } g^{-1}\big(\text{linear predictor}\big).
```

The left-hand side is what a “plug in the mean covariates” shortcut
computes. The right-hand side is the actual average outcome in the
population. The gap between them is precisely the bias that the
integration machinery of
[Section 9](Part-III-The-model#sec-integration) exists to
remove.

> [!TIP]
>
> ### Check it by hand
>
> Let the linear predictor $`\eta`$ take the values $`0`$ and $`2`$, each with
> probability one half, and let $`f`$ be the inverse logit
> $`\mathrm{expit}(\eta) = 1/(1 + e^{-\eta})`$ (defined properly in
> [Section 4](#sec-glm)). Then
>
> ```math
> \mathbb{E}[\mathrm{expit}(\eta)]
> = \tfrac{1}{2}\mathrm{expit}(0) + \tfrac{1}{2}\mathrm{expit}(2)
> = \tfrac{1}{2}(0.500) + \tfrac{1}{2}(0.881) = 0.690,
> ```
>
> but plugging in the mean $`\bar\eta = 1`$ gives
> $`\mathrm{expit}(1) = 0.731`$. The two answers differ by $`0.041`$.
> The same gap reappears in
> [Section 8](Part-III-The-model#sec-stc-to-mlumr) as the
> reason the package integrates over the covariate distribution instead
> of plugging in means.

``` r
expit <- function(eta) 1 / (1 + exp(-eta))

etas <- c(0, 2)
avg_of_outputs <- mean(expit(etas))   # the correct population average
output_of_avg <- expit(mean(etas))    # the plug-in-the-mean shortcut

curve_df <- data.frame(eta = seq(-1, 3, length.out = 200))
curve_df$p <- expit(curve_df$eta)

ggplot(curve_df, aes(eta, p)) +
  geom_line(linewidth = 1, color = "#4477AA") +
  geom_segment(
    aes(x = etas[1], y = expit(etas[1]), xend = etas[2], yend = expit(etas[2])),
    linetype = "dashed", color = "grey40"
  ) +
  annotate("point", x = mean(etas), y = avg_of_outputs, size = 3,
           color = "#EE6677") +
  annotate("point", x = mean(etas), y = output_of_avg, size = 3,
           color = "#228833") +
  annotate("text", x = 1.12, y = avg_of_outputs - 0.035, hjust = 0,
           label = sprintf("average of outputs = %.3f", avg_of_outputs),
           color = "#EE6677", size = 3.5) +
  annotate("text", x = 1.12, y = output_of_avg + 0.035, hjust = 0,
           label = sprintf("output of average = %.3f", output_of_avg),
           color = "#228833", size = 3.5) +
  labs(x = expression(eta), y = "expit(eta)")
```

![Jensen’s inequality with the inverse logit. The chord midpoint (the
correct average of the two outputs, 0.690) lies below the curve
evaluated at the average input (0.731) because the inverse logit is
concave on this
stretch.](images/mathematical-foundations/jensen-demo-1.png)

``` r
c(average_of_outputs = avg_of_outputs, output_of_average = output_of_avg,
  gap = output_of_avg - avg_of_outputs)
```

    average_of_outputs  output_of_average                gap 
            0.69039854         0.73105858         0.04066004 

``` r
stopifnot(abs(avg_of_outputs - 0.690) < 0.001,
          abs(output_of_avg - 0.731) < 0.001)
```

<a id="sec-distributions"></a>

# 3 The probability distributions mlumr uses

`mlumr` works with a small set of standard distributions: four as
outcome likelihoods and several more as covariate distributions for the
integration grid.
[Table 1](#tbl-distributions) collects
them; the subsections explain the ones that carry the most weight.

<a id="tbl-distributions"></a>

<div>

Table 1: The distributions used by mlumr, with their first two moments.

| Distribution | Type | Probability of a value | Mean | Variance | Role in mlumr |
|:---|:---|:---|:---|:---|:---|
| $`\mathrm{Bernoulli}(p)`$ | discrete | $`P(y) = p^y (1-p)^{1-y}`$, $`y \in \{0,1\}`$ | $`p`$ | $`p(1-p)`$ | IPD binary outcome; binary covariates |
| $`\mathrm{Binomial}(n, p)`$ | discrete | $`P(r) = \binom{n}{r} p^r (1-p)^{n-r}`$ | $`np`$ | $`np(1-p)`$ | AgD event count |
| $`\mathrm{Normal}(\mu, \sigma^2)`$ | continuous | $`p(y) = \frac{1}{\sigma\sqrt{2\pi}} e^{-(y-\mu)^2 / (2\sigma^2)}`$ | $`\mu`$ | $`\sigma^2`$ | continuous outcomes; AgD means; covariates |
| $`\mathrm{Poisson}(\lambda)`$ | discrete | $`P(y) = \frac{\lambda^y e^{-\lambda}}{y!}`$ | $`\lambda`$ | $`\lambda`$ | count outcomes with exposure |
| $`\mathrm{Lognormal}(\mu, \sigma^2)`$ | continuous | $`\log Y \sim \mathrm{N}(\mu, \sigma^2)`$ | $`e^{\mu + \sigma^2/2}`$ | $`(e^{\sigma^2} - 1)\, e^{2\mu + \sigma^2}`$ | skewed positive covariates; AFT survival |
| $`\mathrm{Gamma}(\alpha, \beta)`$ | continuous | $`p(y) \propto y^{\alpha-1} e^{-\beta y}`$ | $`\alpha/\beta`$ | $`\alpha/\beta^2`$ | skewed positive covariates; AFT survival |

</div>

<a id="sec-bernoulli"></a>

## 3.1 Bernoulli and binomial

A **Bernoulli** trial is a single yes/no outcome: response or no
response, with success probability $`p`$. The IPD likelihood for a binary
outcome is a product of Bernoulli terms, one per patient. A **binomial**
count $`r \sim \mathrm{Bin}(n, p)`$ is the number of successes in $`n`$
independent Bernoulli trials with a *common* $`p`$; this is exactly the
form of a published summary “24 of 50 responded”, and it is the AgD
likelihood for binary outcomes
([Section 10](Part-III-The-model#sec-agd-likelihoods)
discusses what “common $`p`$” means when the population is actually
heterogeneous).

> [!TIP]
>
> ### Check it by hand
>
> For $`r \sim \mathrm{Bin}(10, 0.3)`$, the probability of exactly 3
> successes is
>
> ```math
> P(r = 3) = \binom{10}{3}(0.3)^3 (0.7)^7
> = 120 \times 0.027 \times 0.08235 = 0.2668.
> ```
>
> In R: `dbinom(3, 10, 0.3)` returns 0.2668.

<a id="sec-normal-poisson"></a>

## 3.2 Normal, Poisson, and exposure

The **normal** distribution describes continuous outcomes; about 68% of
its mass lies within one SD of the mean and about 95% within two. It
plays a dual role in `mlumr`: as the IPD likelihood for continuous
outcomes, and as the AgD likelihood for a published mean with standard
error, since the sampling distribution of a mean is approximately normal
by the central limit theorem.

The **Poisson** distribution describes event counts. Real trials follow
patients for different lengths of time, so counts are modeled per unit
of **exposure** $`E`$ (for example, patient-years): if events occur at
rate $`\lambda`$ per unit time, the count over exposure $`E`$ is
$`y \sim \mathrm{Poisson}(E\lambda)`$. On the log scale,
$`\log(E\lambda) = \log E + \log\lambda`$, so the exposure enters the
linear predictor as a fixed additive term called an **offset**. This is
exactly how `set_ipd(exposure = )` and `set_agd(outcome_E = )` feed
exposures into the Poisson models.

<a id="sec-quantile"></a>

## 3.3 The CDF and the quantile function

Every distribution has a **cumulative distribution function** (CDF)
$`F(x) = P(X \le x)`$, which climbs from 0 to 1, and a **quantile
function**

<a id="eq-quantile"></a>

```math
F^{-1}(u) = \inf\{x : F(x) \ge u\}, \qquad u \in (0, 1),
 \qquad(8)
```

which inverts it: $`F^{-1}(u)`$ is the value below which a fraction $`u`$ of
the distribution lies. The familiar interval of $`\pm 1.96`$ standard
errors comes from $`F^{-1}(0.975) = 1.96`$ for the standard normal.

The quantile function has a property that the entire integration
pipeline of [Section 9](Part-III-The-model#sec-integration)
rests on, the **inverse-CDF transform**: if
$`U \sim \mathrm{Uniform}(0, 1)`$, then $`F^{-1}(U)`$ has exactly the
distribution with CDF $`F`$. To simulate any covariate, it suffices to
produce uniform numbers and push them through the right quantile
function: `qnorm` for a normal covariate, `qlnorm` for lognormal,
`qgamma` for gamma, and for a binary covariate with prevalence $`p`$ the
step function

<a id="eq-qbern"></a>

```math
q_{\mathrm{Bern}}(u) = \begin{cases} 0 & u \le 1 - p \\ 1 & u > 1 - p, \end{cases}
 \qquad(9)
```

which is what the package’s `qbern()` does.

> [!TIP]
>
> ### Check it by hand
>
> Suppose a comparator publication reports Age with mean 160 and SD 7
> (in months). A uniform value $`u = 0.975`$ maps to
> $`F^{-1}(0.975) = 160 + 1.96 \times 7 = 173.7`$. One uniform number in,
> one plausible patient age out.
> [Section 9](Part-III-The-model#sec-integration) does this
> with $`M = 64`$ carefully chosen uniforms per covariate.

<a id="sec-glm"></a>

# 4 Regression, link functions, and likelihood

<a id="sec-linpred"></a>

## 4.1 The linear predictor

A regression model summarizes how an outcome depends on covariates
through the **linear predictor**

<a id="eq-linpred"></a>

```math
\eta_i = \mu + x_i^\top \beta,
 \qquad(10)
```

an intercept plus the weighted sum of
[Equation 1](#eq-innerproduct). The
intercept $`\mu`$ is the linear predictor of a patient whose covariates
are all zero (after the centering of
[Section 15](Part-V-Computation-benchmarks-and-diagnostics#sec-computation): a patient
at the average covariate values), and $`\beta_j`$ is the change in $`\eta`$
per unit of covariate $`j`$.

<a id="sec-links"></a>

## 4.2 Why links: keeping predictions legal

For a continuous outcome we can model the mean directly,
$`\mathbb{E}[y_i \mid x_i] = \eta_i`$. For a probability we cannot:
$`\eta_i`$ ranges over the whole real line, while a probability must stay
in $`(0, 1)`$ and a rate must stay positive. The fix is a **link
function** $`g`$ that maps the mean’s legal range onto the real line, so
the model becomes

<a id="eq-link"></a>

```math
g\big(\mathbb{E}[y_i \mid x_i]\big) = \eta_i
\qquad\Longleftrightarrow\qquad
\mathbb{E}[y_i \mid x_i] = g^{-1}(\eta_i).
 \qquad(11)
```

The **inverse link** $`g^{-1}`$ folds the line back into the legal range.
[Table 2](#tbl-links) lists the links
`mlumr` implements (in `R/link_functions.R` and the Stan helper
`inv_link_binary_vec()`).

<a id="tbl-links"></a>

<div>

Table 2: Link functions in mlumr. $`\Phi`$ is the standard normal CDF.

| Link | $`g(\theta)`$ | $`g^{-1}(\eta)`$ | Legal range | Families |
|:---|:---|:---|:---|:---|
| identity | $`\theta`$ | $`\eta`$ | $`(-\infty, \infty)`$ | normal (default) |
| log | $`\log\theta`$ | $`e^{\eta}`$ | $`(0, \infty)`$ | normal, poisson (default), survival |
| logit | $`\log\frac{\theta}{1-\theta}`$ | $`\frac{1}{1 + e^{-\eta}}`$ | $`(0, 1)`$ | binomial (default) |
| probit | $`\Phi^{-1}(\theta)`$ | $`\Phi(\eta)`$ | $`(0, 1)`$ | binomial |
| cloglog | $`\log(-\log(1-\theta))`$ | $`1 - e^{-e^{\eta}}`$ | $`(0, 1)`$ | binomial |

</div>

The logit link is the default because its $`\eta`$ is a **log odds**:
$`\eta = \log\frac{p}{1-p}`$, so a one-unit change in any covariate
multiplies the odds by $`e^{\beta_j}`$, and treatment contrasts on the
logit scale are log odds ratios. The probit and cloglog inverse links
look similar near the middle but treat the tails differently; cloglog is
asymmetric and connects to survival analysis (it is the link under which
a binary “event by time $`t`$” outcome is consistent with proportional
hazards).

``` r
eta <- seq(-4, 4, length.out = 400)
links_df <- rbind(
  data.frame(eta = eta, p = plogis(eta), link = "logit"),
  data.frame(eta = eta, p = pnorm(eta), link = "probit"),
  data.frame(eta = eta, p = -expm1(-exp(eta)), link = "cloglog")
)
ggplot(links_df, aes(eta, p, color = link)) +
  geom_line(linewidth = 1) +
  scale_color_manual(values = c(logit = "#4477AA", probit = "#EE6677",
                                cloglog = "#228833")) +
  labs(x = expression(eta), y = expression(g^{-1}*(eta)), color = NULL) +
  theme(legend.position = "top")
```

![The three binary inverse links. All map the real line into (0, 1);
logit and probit are symmetric about zero while cloglog is
not.](images/mathematical-foundations/link-curves-1.png)

<a id="sec-likelihood"></a>

## 4.3 Likelihood

The **likelihood** is the probability of the observed data, viewed as a
function of the parameters. For independent observations it is a product
of per-observation terms; on the log scale, a sum. For three patients
with binary outcomes $`y = (0, 1, 1)`$ and modeled response probabilities
$`p_i = \mathrm{expit}(\eta_i)`$,

<a id="eq-bernoulli-lik"></a>

```math
L(\mu, \beta) = (1 - p_1)\, p_2\, p_3,
\qquad
\log L = \log(1 - p_1) + \log p_2 + \log p_3.
 \qquad(12)
```

Parameters that make the observed data probable get high likelihood; the
value maximizing it is the **maximum likelihood estimate** (MLE), used
by the frequentist benchmarks in
[Section 16](Part-V-Computation-benchmarks-and-diagnostics#sec-benchmarks). The
Bayesian machinery of
[Section 5](#sec-bayes) keeps the same
likelihood and adds a prior.

> [!TIP]
>
> ### Check it by hand
>
> Take $`\eta = (-0.5,\; 0.3,\; 1.1)`$ and outcomes $`y = (0, 1, 1)`$. The
> inverse logit gives $`p = (0.378,\; 0.574,\; 0.750)`$, so
>
> ```math
> \log L = \log(0.622) + \log(0.574) + \log(0.750)
>        = -0.474 - 0.554 - 0.288 = -1.316.
> ```
>
> In R:
> `sum(dbinom(c(0, 1, 1), 1, plogis(c(-0.5, 0.3, 1.1)), log = TRUE))`
> returns -1.316.

<a id="sec-ipd-model"></a>

## 4.4 The IPD model of mlumr

We can now state the first of the two equations that define ML-UMR. The
individual-level model for the index treatment’s IPD is a generalized
linear model (GLM): a family from
[Section 3](#sec-distributions), a link
from [Table 2](#tbl-links), and the
linear predictor of
[Equation 10](#eq-linpred) with the index
treatment’s intercept,

<a id="eq-ipd"></a>

```math
g\big(\mathbb{E}[y_i \mid x_i]\big) \;=\; \mu_{\mathrm{idx}} + x_i^\top \beta .
 \qquad(13)
```

Everything observed about the index treatment enters the model through
[Equation 13](#eq-ipd); the comparator’s
aggregate data enters through the companion equation built in
[Section 8](Part-III-The-model#sec-stc-to-mlumr), and the
treatment comparison is the contrast between the two intercepts. The
remaining question of Part I is how to estimate the parameters and
quantify their uncertainty, which is where Bayes comes in.

<a id="sec-bayes"></a>

# 5 Bayesian inference

`mlumr` estimates every parameter by Bayesian inference and delegates
the computation to Stan. This section explains what that computation
does, and does it by hand in base R on a small example: a posterior
evaluated on a grid, two samplers written from scratch, the summaries
read off the draws, and the convergence diagnostics that say whether the
draws can be trusted. No statistical package is used; `ggplot2` only
draws the figures.

<a id="sec-bayes-theorem"></a>

## 5.1 Bayes’ theorem

Bayesian inference treats the parameters $`\theta`$ (here:
$`\mu_{\mathrm{idx}}`$, $`\mu_{\mathrm{cmp}}`$, $`\beta`$, and any auxiliary
parameters) as uncertain quantities with distributions. You start with a
**prior** $`p(\theta)`$ expressing what is plausible before seeing the
data, multiply by the **likelihood** $`p(y \mid \theta)`$ from
[Section 4.3](#sec-likelihood), and
normalize:

<a id="eq-bayes"></a>

```math
p(\theta \mid y) \;=\; \frac{p(y \mid \theta)\, p(\theta)}{p(y)}
\;\propto\; p(y \mid \theta)\, p(\theta).
 \qquad(14)
```

The result, the **posterior**, is the complete answer: a distribution
over parameter values that are consistent with both the prior and the
data. Point summaries (posterior mean, median) and uncertainty summaries
(a 95% **credible interval**, an interval containing 95% of the
posterior probability) are read off it directly.

> [!TIP]
>
> ### Check it by hand
>
> Some prior-likelihood pairs have closed-form posteriors. For a
> response probability $`p`$ with a $`\mathrm{Beta}(a, b)`$ prior and $`r`$
> events in $`n`$ Bernoulli trials, the posterior is
> $`\mathrm{Beta}(a + r,\; b + n - r)`$. With the flat prior
> $`\mathrm{Beta}(1, 1)`$ and data $`r = 3`$, $`n = 10`$:
>
> ```math
> p \mid y \sim \mathrm{Beta}(4, 8), \qquad
> \mathbb{E}[p \mid y] = \frac{4}{4 + 8} = 0.333.
> ```
>
> The posterior mean $`0.333`$ sits between the MLE $`r/n = 0.3`$ and the
> prior mean $`0.5`$: the data pull the answer toward $`0.3`$, and the prior
> retains a small influence. With more data the likelihood dominates and
> the two estimates converge.

The closed form is convenient but not necessary. The posterior can
always be computed numerically: evaluate the prior times the likelihood
on a fine grid of parameter values and divide by the total, which is
[Equation 14](#eq-bayes) with the
integral in $`p(y)`$ replaced by a sum. The chunk below does this for the
Beta-Binomial example and recovers the closed form.

``` r
r <- 3; n <- 10
p_grid <- seq(0.0005, 0.9995, length.out = 1000)
dp <- p_grid[2] - p_grid[1]
prior <- rep(1, length(p_grid))                  # Beta(1, 1): flat
likelihood <- p_grid^r * (1 - p_grid)^(n - r)     # binomial kernel, constant dropped
posterior <- prior * likelihood
posterior <- posterior / sum(posterior * dp)     # normalize to a density

closed_form <- dbeta(p_grid, r + 1, n - r + 1)
post_mean_grid <- sum(p_grid * posterior * dp)

curves <- rbind(
  data.frame(p = p_grid, density = prior, curve = "prior"),
  data.frame(p = p_grid, density = likelihood / max(likelihood) * max(posterior),
             curve = "likelihood (rescaled)"),
  data.frame(p = p_grid, density = posterior, curve = "posterior")
)
ggplot(curves, aes(p, density, linetype = curve, color = curve)) +
  geom_line(linewidth = 0.9) +
  scale_linetype_manual(values = c(prior = "dotted", `likelihood (rescaled)` = "dashed",
                                   posterior = "solid")) +
  scale_color_manual(values = c(prior = "grey40", `likelihood (rescaled)` = "#EE6677",
                                posterior = "#4477AA")) +
  labs(x = "response probability p", y = "density", color = NULL, linetype = NULL) +
  theme(legend.position = "top")
```

![Bayes’ theorem on a grid for r = 3 events in n = 10 trials. The
posterior (solid) is the pointwise product of the flat prior (dotted)
and the likelihood (dashed, rescaled to the same height), renormalized;
it coincides with the closed-form Beta(4, 8)
density.](images/mathematical-foundations/posterior-grid-beta-1.png)

``` r
c(posterior_mean_grid = post_mean_grid, closed_form = 4 / 12)
```

    posterior_mean_grid         closed_form 
              0.3333333           0.3333333 

``` r
stopifnot(max(abs(posterior - closed_form)) < 0.01,
          abs(post_mean_grid - 1 / 3) < 1e-3)
```

<a id="sec-bayes-regression"></a>

## 5.2 A regression posterior, written out

The same three ingredients define the posterior of a regression model;
only the closed form disappears. Take a logistic regression with one
covariate, the smallest version of the IPD model of
[Equation 13](#eq-ipd): patient $`i`$ has
covariate $`x_i`$ and binary outcome $`y_i`$, with
$`\mathrm{logit} P(y_i = 1) = \mu + \beta x_i`$. The pieces are

- the **log prior**, here the package defaults of
  [Section 12](Part-III-The-model#sec-priors),
  $`\mu \sim \mathrm{N}(0, 10^2)`$ and $`\beta \sim \mathrm{N}(0, 2.5^2)`$;
- the **log likelihood** of
  [Section 4.3](#sec-likelihood), which
  for the logit link simplifies because
  $`\log p_i = \eta_i - \log(1 + e^{\eta_i})`$ and
  $`\log(1 - p_i) = -\log(1 + e^{\eta_i})`$;
- their sum, the **log posterior** up to a constant:

<a id="eq-logpost"></a>

```math
\log p(\mu, \beta \mid y)
= \sum_{i=1}^{n}\Big[y_i \eta_i - \log\big(1 + e^{\eta_i}\big)\Big]
  - \frac{\mu^2}{2 \cdot 10^2} - \frac{\beta^2}{2 \cdot 2.5^2} + \text{const},
\qquad \eta_i = \mu + \beta x_i .
 \qquad(15)
```

With two parameters the grid method still works: evaluate
[Equation 15](#eq-logpost) on a
$`\mu \times \beta`$ grid, exponentiate after subtracting the maximum (the
log-sum-exp device of
[Section 10.3](Part-III-The-model#sec-agd-poisson), so
nothing underflows), and normalize. The result is the whole posterior as
a picture. The data are simulated, so the true values are known and can
be marked.

``` r
set.seed(2026)
n <- 200
x <- rnorm(n)
mu_true <- -0.5
beta_true <- 1.0
y <- rbinom(n, 1, plogis(mu_true + beta_true * x))

log_prior <- function(mu, beta) -0.5 * (mu / 10)^2 - 0.5 * (beta / 2.5)^2
log_lik <- function(mu, beta) {
  eta <- mu + beta * x
  sum(y * eta - log1p(exp(eta)))
}
log_post <- function(theta) log_prior(theta[1], theta[2]) + log_lik(theta[1], theta[2])

mu_grid <- seq(-1.5, 0.5, length.out = 121)
beta_grid <- seq(0, 2, length.out = 121)
lp <- outer(mu_grid, beta_grid, Vectorize(function(m, b) log_post(c(m, b))))
post <- exp(lp - max(lp))
post <- post / sum(post)                          # probabilities on the grid

grid_mean <- c(mu = sum(rowSums(post) * mu_grid), beta = sum(colSums(post) * beta_grid))
grid_df <- data.frame(mu = rep(mu_grid, times = length(beta_grid)),
                      beta = rep(beta_grid, each = length(mu_grid)),
                      density = as.vector(post))
ggplot(grid_df, aes(mu, beta, z = density)) +
  geom_contour(color = "#4477AA", bins = 8) +
  annotate("point", x = mu_true, y = beta_true, shape = 4, size = 3, stroke = 1.2) +
  annotate("point", x = grid_mean["mu"], y = grid_mean["beta"], size = 2.5,
           color = "#EE6677") +
  labs(x = expression(mu), y = expression(beta))
```

![The posterior of a two-parameter logistic regression evaluated on a
121 by 121 grid. Contours enclose regions of equal posterior density;
the cross marks the true values used to simulate the data, the dot the
posterior
mean.](images/mathematical-foundations/posterior-grid-logistic-1.png)

``` r
round(grid_mean, 3)
```

        mu   beta 
    -0.347  1.265 

``` r
stopifnot(abs(grid_mean["mu"] - mu_true) < 0.3, abs(grid_mean["beta"] - beta_true) < 0.3)
```

The grid is accurate here, but it does not scale: a model with ten
coefficients would need $`121^{10}`$ evaluations, and the joint model of
[Section 13](Part-III-The-model#sec-joint-posterior) also
carries integration grids and spline coefficients. Sampling replaces the
grid.

<a id="sec-mcmc"></a>

## 5.3 Sampling the posterior: Metropolis and Hamiltonian Monte Carlo

**Markov chain Monte Carlo** (MCMC) produces a sequence of parameter
vectors $`\theta^{(1)}, \theta^{(2)}, \dots, \theta^{(S)}`$, called
**draws**, whose distribution converges to the posterior. Any posterior
summary then becomes ordinary arithmetic on the draws: the posterior
mean of any quantity is the average of that quantity across draws, and a
95% credible interval is the 2.5th and 97.5th percentiles. This works
for *derived* quantities too: to get the posterior of a risk ratio,
compute the risk ratio once per draw and summarize. This per-draw
push-through is how every estimand in
[Section 14](Part-IV-What-mlumr-reports#sec-estimands) inherits
full uncertainty with no extra approximation.

The simplest sampler is the **Metropolis algorithm**. From the current
draw $`\theta`$, propose $`\theta^\ast = \theta + \epsilon`$ with $`\epsilon`$
drawn from a symmetric distribution (here a normal with a small SD), and
accept the proposal with probability

<a id="eq-metropolis"></a>

```math
\alpha = \min\Big\{1,\; \frac{p(\theta^\ast \mid y)}{p(\theta \mid y)}\Big\}
      = \min\big\{1,\; \exp[\log p(\theta^\ast \mid y) - \log p(\theta \mid y)]\big\},
 \qquad(16)
```

otherwise keep $`\theta`$ as the next draw. Only the ratio of posterior
densities enters, so the normalizing constant $`p(y)`$ of
[Equation 14](#eq-bayes), the hard part
of Bayes’ theorem, is never needed. A proposal that moves to higher
posterior density is always accepted; a move downhill is accepted with
probability equal to the density ratio. That rule is what makes the
long-run frequency of visits proportional to the posterior.

``` r
metropolis <- function(log_post, start, n_iter, sd_prop) {
  draws <- matrix(NA_real_, n_iter, length(start))
  theta <- start
  lp <- log_post(theta)
  accepted <- 0
  for (s in seq_len(n_iter)) {
    proposal <- theta + rnorm(length(theta), 0, sd_prop)
    lp_prop <- log_post(proposal)
    if (log(runif(1)) < lp_prop - lp) {   # accept with probability min(1, ratio)
      theta <- proposal
      lp <- lp_prop
      accepted <- accepted + 1
    }
    draws[s, ] <- theta
  }
  list(draws = draws, acceptance = accepted / n_iter)
}

set.seed(2026)
n_iter <- 5000
warmup <- 1000
chains_m <- lapply(1:4, function(k) {
  metropolis(log_post, start = rnorm(2, 0, 2), n_iter = n_iter, sd_prop = 0.15)
})
round(sapply(chains_m, `[[`, "acceptance"), 2)
```

    [1] 0.62 0.62 0.62 0.61

``` r
trace_m <- do.call(rbind, lapply(seq_along(chains_m), function(k) {
  data.frame(iteration = seq_len(n_iter), beta = chains_m[[k]]$draws[, 2],
             chain = factor(k))
}))
ggplot(trace_m, aes(iteration, beta, color = chain)) +
  annotate("rect", xmin = 0, xmax = warmup, ymin = -Inf, ymax = Inf, alpha = 0.12) +
  geom_line(linewidth = 0.3) +
  labs(y = expression(beta), color = "chain")
```

![Four Metropolis chains for beta, started from dispersed points. The
first 1000 iterations (shaded) are warmup and are discarded. Afterwards
the chains overlap and have forgotten their starting points, but they
move slowly, because each step is small and many proposals are
rejected.](images/mathematical-foundations/metropolis-1.png)

``` r
keep <- (warmup + 1):n_iter
draws_m <- do.call(rbind, lapply(chains_m, function(ch) ch$draws[keep, ]))
colnames(draws_m) <- c("mu", "beta")
round(colMeans(draws_m), 3)
```

        mu   beta 
    -0.340  1.259 

``` r
stopifnot(abs(colMeans(draws_m) - grid_mean) < 0.05)
```

Metropolis wastes effort. Consecutive draws are strongly correlated, so
4000 draws per chain carry far fewer independent pieces of information
than their count suggests
([Section 5.5](#sec-bayes-diagnostics)
measures how many), and the waste grows quickly with the number of
parameters.

**Hamiltonian Monte Carlo** (HMC), the sampler behind Stan ([Carpenter
et al. 2017](Appendices#ref-Carpenter2017); [Hoffman and Gelman
2014](Appendices#ref-HoffmanGelman2014)), fixes this by using the gradient of the
log posterior. It introduces an auxiliary momentum vector $`m`$ and treats
the negative log posterior as potential energy,
$`U(\theta) = -\log p(\theta \mid y)`$. The total energy

<a id="eq-hamiltonian"></a>

```math
H(\theta, m) = U(\theta) + \tfrac{1}{2}\, m^\top m
 \qquad(17)
```

is preserved by Hamilton’s equations of motion, $`\dot\theta = m`$ and
$`\dot m = -\nabla U(\theta)`$, which the sampler integrates numerically
with the **leapfrog** scheme: a half step for the momentum, a full step
for the position, another half step for the momentum, repeated $`L`$ times
with step size $`\varepsilon`$. Each iteration draws a fresh momentum from
a standard normal, follows the trajectory, and accepts the end point
with probability
$`\min\{1, \exp[H(\theta, m) - H(\theta^\ast, m^\ast)]\}`$, which corrects
the small integration error. Because the trajectory follows the
gradient, one iteration can cross the whole distribution, so successive
draws are nearly independent. The gradient here has a closed form,
$`\partial \log p / \partial \mu = \sum_i (y_i - p_i) - \mu/10^2`$ and
$`\partial \log p / \partial \beta = \sum_i (y_i - p_i)\, x_i - \beta/2.5^2`$
with $`p_i = \mathrm{expit}(\eta_i)`$. Stan obtains gradients for
any model by automatic differentiation, and its No-U-Turn sampler
chooses $`L`$ adaptively; the hand-written version below fixes $`L`$ and
$`\varepsilon`$. A trajectory that runs too long turns back toward its
starting point and makes consecutive draws anticorrelated; NUTS stops
before that turn. This is also why the reparameterizations of
[Section 15](Part-V-Computation-benchmarks-and-diagnostics#sec-computation) (centering
and the QR transform) matter: the smoother the posterior geometry, the
longer a trajectory can run before the integration error grows.

``` r
grad_log_post <- function(theta) {
  eta <- theta[1] + theta[2] * x
  resid <- y - plogis(eta)
  c(sum(resid) - theta[1] / 10^2, sum(resid * x) - theta[2] / 2.5^2)
}

hmc <- function(log_post, grad_log_post, start, n_iter, eps, L) {
  draws <- matrix(NA_real_, n_iter, length(start))
  theta <- start
  accepted <- 0
  for (s in seq_len(n_iter)) {
    m <- rnorm(length(theta))                                # fresh momentum
    theta_new <- theta
    m_new <- m + 0.5 * eps * grad_log_post(theta_new)        # half step
    for (l in seq_len(L)) {
      theta_new <- theta_new + eps * m_new                   # full position step
      if (l < L) m_new <- m_new + eps * grad_log_post(theta_new)
    }
    m_new <- m_new + 0.5 * eps * grad_log_post(theta_new)    # final half step
    h_old <- -log_post(theta) + 0.5 * sum(m^2)
    h_new <- -log_post(theta_new) + 0.5 * sum(m_new^2)
    if (log(runif(1)) < h_old - h_new) {
      theta <- theta_new
      accepted <- accepted + 1
    }
    draws[s, ] <- theta
  }
  list(draws = draws, acceptance = accepted / n_iter)
}

set.seed(2026)
n_iter_h <- 1200
warmup_h <- 200
chains_h <- lapply(1:4, function(k) {
  hmc(log_post, grad_log_post, start = rnorm(2, 0, 2), n_iter = n_iter_h,
      eps = 0.04, L = 6)
})
round(sapply(chains_h, `[[`, "acceptance"), 2)
```

    [1] 0.99 0.99 0.99 0.99

``` r
trace_h <- do.call(rbind, lapply(seq_along(chains_h), function(k) {
  data.frame(iteration = seq_len(n_iter_h), beta = chains_h[[k]]$draws[, 2],
             chain = factor(k))
}))
ggplot(trace_h, aes(iteration, beta, color = chain)) +
  annotate("rect", xmin = 0, xmax = warmup_h, ymin = -Inf, ymax = Inf, alpha = 0.12) +
  geom_line(linewidth = 0.3) +
  labs(y = expression(beta), color = "chain")
```

![Four hand-written Hamiltonian Monte Carlo chains for beta. Each
iteration follows a simulated trajectory of six leapfrog steps, so
consecutive draws are nearly independent and the chains mix within a
handful of iterations. The first 200 iterations (shaded) are
warmup.](images/mathematical-foundations/hmc-1.png)

``` r
keep_h <- (warmup_h + 1):n_iter_h
draws_h <- do.call(rbind, lapply(chains_h, function(ch) ch$draws[keep_h, ]))
colnames(draws_h) <- c("mu", "beta")
round(colMeans(draws_h), 3)
```

        mu   beta 
    -0.346  1.262 

``` r
stopifnot(abs(colMeans(draws_h) - grid_mean) < 0.05)
```

In practice a sampler runs several independent **chains** (four by
default in `mlumr`) from different starting points, discards a
**warmup** phase during which Stan also tunes $`\varepsilon`$ and the mass
matrix, and keeps the rest. Agreement among the chains is the basis of
the convergence diagnostics below.

<a id="sec-bayes-draws"></a>

## 5.4 Reading the draws

After warmup the draws are treated as a sample from the posterior, and
every summary is arithmetic on them: the posterior mean is the average
of the draws, the posterior SD their standard deviation, and a 95%
credible interval runs from the 2.5th to the 97.5th percentile. A
derived quantity is computed once per draw and summarized the same way.
Two examples matter for the rest of the document: the odds ratio per
unit of $`x`$, $`e^{\beta}`$, and the **population-average response
probability**, the mean of $`\mathrm{expit}(\mu + \beta x_i)`$ over
the observed covariates within each draw. The second is the correct side
of Jensen’s inequality
([Section 2.5](#sec-jensen)) and is
exactly how the cell averages of
[Section 14](Part-IV-What-mlumr-reports#sec-estimands) are formed.

A **posterior predictive check** closes the loop with the data: simulate
a replicate of the outcome vector from each of several draws and compare
a summary of the replicates, here the number of events, with the
observed value. A model that cannot reproduce its own data is
misspecified.

``` r
summarize_draws <- function(v) {
  c(mean = mean(v), sd = sd(v), `2.5%` = unname(quantile(v, 0.025)),
    `50%` = unname(quantile(v, 0.5)), `97.5%` = unname(quantile(v, 0.975)))
}
odds_ratio <- exp(draws_h[, "beta"])
p_marginal <- apply(draws_h, 1, function(th) mean(plogis(th[1] + th[2] * x)))

tab <- rbind(mu = summarize_draws(draws_h[, "mu"]),
             beta = summarize_draws(draws_h[, "beta"]),
             odds_ratio = summarize_draws(odds_ratio),
             p_marginal = summarize_draws(p_marginal))
round(tab, 3)
```

                 mean    sd   2.5%    50%  97.5%
    mu         -0.346 0.166 -0.666 -0.344 -0.030
    beta        1.262 0.206  0.868  1.262  1.674
    odds_ratio  3.609 0.754  2.381  3.531  5.336
    p_marginal  0.435 0.031  0.376  0.435  0.495

``` r
derived <- rbind(data.frame(value = odds_ratio, quantity = "odds ratio exp(beta)"),
                 data.frame(value = p_marginal, quantity = "population-average P(y = 1)"))
lines_df <- do.call(rbind, lapply(split(derived, derived$quantity), function(d) {
  data.frame(quantity = d$quantity[1], q = quantile(d$value, c(0.025, 0.5, 0.975)),
             kind = c("lower", "median", "upper"))
}))
ggplot(derived, aes(value)) +
  geom_histogram(bins = 40, fill = "#4477AA", alpha = 0.7) +
  geom_vline(data = lines_df, aes(xintercept = q, linetype = kind), color = "#EE6677") +
  scale_linetype_manual(values = c(lower = "dashed", median = "solid", upper = "dashed"),
                        guide = "none") +
  facet_wrap(~quantity, scales = "free") +
  labs(x = NULL, y = "draws")
```

![Posterior draws of two derived quantities, each computed once per HMC
draw: the odds ratio per unit of x (left) and the population-average
response probability (right). Vertical lines mark the posterior median
and the 95% credible
interval.](images/mathematical-foundations/bayes-summaries-1.png)

``` r
set.seed(2026)
idx <- sample(nrow(draws_h), 500)
events_rep <- vapply(idx, function(s) {
  sum(rbinom(n, 1, plogis(draws_h[s, "mu"] + draws_h[s, "beta"] * x)))
}, numeric(1))
c(observed_events = sum(y), replicated_mean = mean(events_rep),
  replicated_2.5 = unname(quantile(events_rep, 0.025)),
  replicated_97.5 = unname(quantile(events_rep, 0.975)))
```

    observed_events replicated_mean  replicated_2.5 replicated_97.5 
             87.000          87.064          69.000         105.050 

``` r
stopifnot(tab["odds_ratio", "2.5%"] > 1,               # a positive effect of x is supported
          abs(mean(events_rep) - sum(y)) < 15)
```

<a id="sec-bayes-diagnostics"></a>

## 5.5 Convergence diagnostics by hand

Two numbers say whether draws like these can be trusted, and `mlumr`
reports both for every parameter
([Section 17.1](Part-V-Computation-benchmarks-and-diagnostics#sec-convergence)).

**Rhat** compares the chains with each other. Split every chain into two
halves, giving $`M`$ half-chains of $`N`$ draws; let $`B`$ be $`N`$ times the
variance of the half-chain means and $`W`$ the average within-chain
variance. If the chains have mixed, the pooled variance estimate

<a id="eq-rhat"></a>

```math
\widehat{\mathrm{var}}^{+} = \frac{N - 1}{N}\, W + \frac{1}{N}\, B,
\qquad
\hat R = \sqrt{\widehat{\mathrm{var}}^{+} / W}
 \qquad(18)
```

agrees with $`W`$ and $`\hat R`$ is 1; chains that have not found the same
region inflate $`B`$ and push $`\hat R`$ above 1. Splitting the chains also
catches a single chain that drifts.

The **effective sample size** (ESS) converts autocorrelated draws into
the number of independent draws they are worth,

<a id="eq-ess"></a>

```math
\mathrm{ESS} = \frac{M N}{1 + 2 \sum_{t = 1}^{T} \rho_t},
 \qquad(19)
```

where $`\rho_t`$ is the lag-$`t`$ autocorrelation of the draws and the sum
runs until the autocorrelation first drops below zero. Stan’s versions
of both quantities add rank normalization and a more careful cutoff
([Vehtari et al. 2021](Appendices#ref-Vehtari2021)); the simple forms below show
what they measure.

``` r
rhat <- function(chains) {
  halves <- unlist(lapply(chains, function(ch) {
    h <- floor(length(ch) / 2)
    list(ch[1:h], ch[(h + 1):(2 * h)])
  }), recursive = FALSE)
  N <- length(halves[[1]])
  means <- vapply(halves, mean, numeric(1))
  B <- N * var(means)                                # between-chain
  W <- mean(vapply(halves, var, numeric(1)))         # within-chain
  sqrt(((N - 1) / N * W + B / N) / W)
}

autocorr <- function(v, lag) cor(v[seq_len(length(v) - lag)], v[(lag + 1):length(v)])
ess <- function(chains, max_lag = 200) {
  rho <- sapply(1:max_lag, function(t) mean(vapply(chains, autocorr, numeric(1), lag = t)))
  cutoff <- which(rho < 0)[1]                        # stop where the autocorrelation turns negative
  if (!is.na(cutoff)) rho <- rho[seq_len(cutoff - 1)]
  sum(lengths(chains)) / (1 + 2 * sum(rho))
}

beta_m <- lapply(chains_m, function(ch) ch$draws[keep, 2])
beta_h <- lapply(chains_h, function(ch) ch$draws[keep_h, 2])
diag_tab <- rbind(
  Metropolis = c(draws = sum(lengths(beta_m)), Rhat = rhat(beta_m), ESS = ess(beta_m)),
  HMC        = c(draws = sum(lengths(beta_h)), Rhat = rhat(beta_h), ESS = ess(beta_h))
)
round(diag_tab, 3)
```

               draws  Rhat      ESS
    Metropolis 16000 1.003  950.556
    HMC         4000 1.000 1717.491

``` r
acf_df <- rbind(
  data.frame(lag = 1:40, sampler = "Metropolis",
             rho = sapply(1:40, function(t) mean(sapply(beta_m, autocorr, lag = t)))),
  data.frame(lag = 1:40, sampler = "HMC",
             rho = sapply(1:40, function(t) mean(sapply(beta_h, autocorr, lag = t))))
)
ggplot(acf_df, aes(lag, rho, color = sampler)) +
  geom_hline(yintercept = 0, color = "grey60") +
  geom_line(linewidth = 0.9) +
  scale_color_manual(values = c(Metropolis = "#EE6677", HMC = "#4477AA")) +
  labs(y = "autocorrelation", color = NULL) +
  theme(legend.position = "top")
```

![Autocorrelation of the beta draws by lag for the two samplers.
Metropolis draws stay correlated for dozens of lags; HMC draws lose
their correlation within a few lags, which is why they carry more
information per
draw.](images/mathematical-foundations/rhat-ess-1.png)

``` r
stopifnot(diag_tab[, "Rhat"] < 1.01,
          diag_tab["HMC", "ESS"] / diag_tab["HMC", "draws"] >
            diag_tab["Metropolis", "ESS"] / diag_tab["Metropolis", "draws"])
```

The Metropolis chains pass the $`\hat R`$ check but keep only a small
fraction of their draws as effective information; the HMC chains keep a
far larger share with a quarter of the iterations. The same two numbers,
computed by Stan, are what `mlumr` prints after every fit.

<a id="sec-returns"></a>

## 5.6 What mlumr returns

A fitted `mlumr` model is, at bottom, a matrix of posterior draws like
`draws_h` above, with many more columns: one row per draw, one column
per quantity. The columns include the model parameters
($`\mu_{\mathrm{idx}}`$ as `mu_index`, $`\mu_{\mathrm{cmp}}`$ as
`mu_comparator`, the $`\beta`$ vector, plus family-specific parameters
like the residual SD $`\sigma`$ or the spline coefficients) and, computed
inside Stan’s `generated quantities` block once per draw, every estimand
of [Section 14](Part-IV-What-mlumr-reports#sec-estimands) and the
pointwise log-likelihood columns that power the model comparison tools
of 1. The print and summary methods, the `predict()` method, and the
plotting functions are all views into this matrix.

---

[Contents](Mathematical-Foundations) | Next: [Part II: The indirect comparison problem](Part-II-The-indirect-comparison-problem)
