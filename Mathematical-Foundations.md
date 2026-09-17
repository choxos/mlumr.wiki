# The Mathematics of mlumr, From First Principles
Ahmad Sofi-Mahmudi
2026-09-17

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
    ([David M. Phillippo et al. 2018](#ref-Phillippo2018); [D. M.
    Phillippo et al. 2016](#ref-Phillippo2016)).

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
2020](#ref-Phillippo2020); [Chandler and Ishak
2025](#ref-ChandlerIshak2025), [2026](#ref-ChandlerIshak2026)). The idea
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
and start at [Section 6](#sec-crude).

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
[Section 15](#sec-computation).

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
[Section 9](#sec-integration) exists to
*approximate one such average by an ordinary mean of* $`M`$ numbers.

The **variance** measures spread around the mean,
$`\mathrm{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big]`$, and
its square root is the standard deviation (SD). The standard deviation
of an *estimator* is called its standard error (SE); we will use the SE
repeatedly in
[Section 16](#sec-benchmarks).

Expectation is **linear**: $`\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] +
b\,\mathbb{E}[Y]`$, with no assumptions about how $`X`$ and $`Y`$ relate.
This simple fact is why *collapsible* effect measures
([Section 7.3](#sec-collapsibility))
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
[Section 9](#sec-integration) exists to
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
> [Section 8](#sec-stc-to-mlumr) as the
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

<div id="tbl-distributions">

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
([Section 10](#sec-agd-likelihoods)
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
pipeline of [Section 9](#sec-integration)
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
> [Section 9](#sec-integration) does this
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
[Section 15](#sec-computation): a patient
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

<div id="tbl-links">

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
[Section 16](#sec-benchmarks). The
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
[Section 8](#sec-stc-to-mlumr), and the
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
  [Section 12](#sec-priors),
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
[Section 10.3](#sec-agd-poisson), so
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
[Section 13](#sec-joint-posterior) also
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
[Section 14](#sec-estimands) inherits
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
et al. 2017](#ref-Carpenter2017); [Hoffman and Gelman
2014](#ref-HoffmanGelman2014)), fixes this by using the gradient of the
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
[Section 15](#sec-computation) (centering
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
[Section 14](#sec-estimands) are formed.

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
([Section 17.1](#sec-convergence)).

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
([Vehtari et al. 2021](#ref-Vehtari2021)); the simple forms below show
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
of [Section 14](#sec-estimands) and the
pointwise log-likelihood columns that power the model comparison tools
of 1. The print and summary methods, the `predict()` method, and the
plotting functions are all views into this matrix.

# Part II: The indirect comparison problem

<a id="sec-crude"></a>

# 6 Why crude comparisons mislead

<a id="sec-bucher"></a>

## 6.1 The anchored world, for contrast

Before tackling the unanchored problem, look briefly at the easier one.
Suppose treatment A was compared with C in one randomized trial, and B
with C in another (the left panel of the schematic in
[Section 1](#sec-problem)). Each trial
yields a *within-trial relative effect* on some scale: an estimate
$`\hat d_{AC}`$ with standard error $`s_{AC}`$ and an estimate $`\hat d_{BC}`$
with standard error $`s_{BC}`$. The **Bucher** indirect comparison
([Bucher et al. 1997](#ref-Bucher1997)) combines them by simple
subtraction:

<a id="eq-bucher"></a>

```math
\hat d_{AB} = \hat d_{AC} - \hat d_{BC},
\qquad
\mathrm{SE}(\hat d_{AB}) = \sqrt{s_{AC}^2 + s_{BC}^2}.
 \qquad(20)
```

> [!TIP]
>
> ### Check it by hand
>
> With $`\hat d_{AC} = 0.6`$ ($`s_{AC} = 0.20`$) and $`\hat d_{BC} = 0.3`$
> ($`s_{BC} = 0.15`$), both log odds ratios:
>
> ```math
> \hat d_{AB} = 0.6 - 0.3 = 0.3,
> \qquad
> \mathrm{SE} = \sqrt{0.04 + 0.0225} = \sqrt{0.0625} = 0.25 .
> 
> ```

The subtraction works because the common anchor C appears in both
contrasts and cancels, taking most between-trial differences with it.
What survives the cancellation is any between-trial difference in
*relative* effects, which is where effect modifiers (next subsection)
enter. The unanchored setting has no anchor and therefore no
cancellation: between-trial differences in *absolute* outcomes land
directly on the estimate. ML-UMR is a method for modeling those absolute
outcomes well enough to subtract them correctly. The package never
computes [Equation 20](#eq-bucher); it is
shown here as the baseline that explains why the unanchored assumptions
in [Section 6.5](#sec-assumptions) are so
much stronger.

<a id="sec-pf-em"></a>

## 6.2 Prognostic factors and effect modifiers

Two kinds of covariates matter, and the distinction organizes everything
downstream.

- A **prognostic factor** shifts the expected outcome regardless of
  treatment. Age that worsens prognosis under every treatment is
  prognostic.
- An **effect modifier** changes the *treatment contrast itself*: the
  benefit of treatment differs by the covariate’s value. Formally,
  covariate $`x`$ modifies the effect of one treatment versus another on
  the scale of $`g`$ if the conditional contrast
  $`g(\mathbb{E}[y \mid x, \text{trt 1}]) - g(\mathbb{E}[y \mid x, \text{trt 2}])`$
  is not constant in $`x`$.

Both definitions are **scale-conditional**: a covariate can modify the
effect on one scale (say, risk difference) and not another (say, log
odds), purely as arithmetic.
[Section 7.3](#sec-collapsibility)
returns to this.

In an anchored comparison, only *imbalances in effect modifiers* between
trials bias the result; prognostic differences cancel through the
anchor. In an unanchored comparison both matter: any prognostic factor
or effect modifier that differs between the two populations and is left
unmodeled lands in the estimate as confounding. This is the fundamental
price of the disconnected network.

<a id="sec-four-cells"></a>

## 6.3 The four-cell table

A useful mental object for the whole document: a 2 by 2 table of
*treatment* by *population*.

<div id="tbl-fourcells">

Table 3: The four treatment-by-population cells. Data fill the diagonal;
the model fills the off-diagonal; a fair comparison contrasts two cells
in the *same column*.

|                          | Index population      | Comparator population      |
|:-------------------------|:----------------------|:---------------------------|
| **Index treatment**      | observed (the IPD)    | modeled (transported)      |
| **Comparator treatment** | modeled (transported) | observed (the AgD summary) |

</div>

The two trials observe the *diagonal* cells only, and those two cells
differ in both treatment and population at once. A fair comparison holds
the population fixed and contrasts treatments within a column, which
requires the model to fill in the off-diagonal cells. Every estimand
`mlumr` reports
([Section 14](#sec-estimands)) is a
contrast of two cells in the same column, and the package reports each
contrast twice, once per column, because the answer can legitimately
differ between populations.

``` r
cells <- data.frame(
  population = rep(c("index population", "comparator population"), each = 2),
  treatment = rep(c("index treatment", "comparator treatment"), 2),
  status = c("observed: IPD", "transported", "transported", "observed: AgD summary")
)
cells$population <- factor(cells$population,
                           levels = c("index population", "comparator population"))
cells$treatment <- factor(cells$treatment,
                          levels = c("comparator treatment", "index treatment"))
cells$observed <- grepl("observed", cells$status)
ggplot(cells, aes(population, treatment)) +
  geom_tile(aes(fill = observed), color = "white", linewidth = 2,
            width = 0.95, height = 0.95) +
  geom_text(aes(label = status), size = 3.6, color = "white") +
  annotate("segment", x = c(1, 2), xend = c(1, 2), y = 1.3, yend = 1.7,
           arrow = arrow(length = unit(0.1, "inches"), ends = "both"),
           color = "grey20", linewidth = 0.8) +
  scale_fill_manual(values = c(`TRUE` = "#4477AA", `FALSE` = "#99BBDD"), guide = "none") +
  labs(x = NULL, y = NULL) +
  theme(panel.grid = element_blank())
```

![The four treatment-by-population cells as a picture. The two observed
cells (dark) lie on the diagonal and differ in both treatment and
population. The model fills the two transported cells (light), and every
estimand contrasts the two cells of one column (arrows): index versus
comparator treatment within one
population.](images/mathematical-foundations/four-cells-figure-1.png)

``` r
stopifnot(sum(cells$observed) == 2)
```

<a id="sec-naive-toy"></a>

## 6.4 A toy demonstration of confounding by population

The following example shows the failure of the crude comparison with
numbers small enough to check by hand. Suppose one continuous prognostic
covariate $`x`$, and suppose the *true* model is the same in both trials:

```math
\mathrm{logit}\, P(y = 1) = -1 + 0.5\,T + 1.2\,x,
```

where $`T = 1`$ for the index treatment and $`0`$ for the comparator. The
true conditional treatment effect is $`0.5`$ on the log-odds scale,
everywhere. But the index trial population has $`x \sim \mathrm{N}(0.3,
0.5^2)`$ while the comparator population has $`x \sim \mathrm{N}(0.7,
0.5^2)`$: comparator patients carry more of the risk factor. The crude
comparison contrasts the index arm *in the index population* against the
comparator arm *in the comparator population*, the two diagonal cells of
[Table 3](#tbl-fourcells), and so mixes
the treatment effect with the population difference.

``` r
expit <- function(eta) 1 / (1 + exp(-eta))
logit <- function(p) log(p / (1 - p))

# Fine deterministic grids standing in for the two populations.
u <- (1:20000 - 0.5) / 20000
x_index      <- qnorm(u, mean = 0.3, sd = 0.5)
x_comparator <- qnorm(u, mean = 0.7, sd = 0.5)

delta_true <- 0.5   # treatment effect on the logit scale, same for all x

# Marginal response probabilities in the two observed cells:
p_idx_in_idxpop <- mean(expit(-1 + delta_true + 1.2 * x_index))
p_cmp_in_cmppop <- mean(expit(-1 + 0          + 1.2 * x_comparator))

# The crude (naive) contrast compares across different populations:
crude <- logit(p_idx_in_idxpop) - logit(p_cmp_in_cmppop)

# A fair contrast holds the population fixed (comparator population):
p_idx_in_cmppop <- mean(expit(-1 + delta_true + 1.2 * x_comparator))
fair <- logit(p_idx_in_cmppop) - logit(p_cmp_in_cmppop)

round(c(crude_estimate = crude, fair_estimate = fair,
        bias_of_crude = crude - fair), 3)
```

    crude_estimate  fair_estimate  bias_of_crude 
             0.018          0.462         -0.443 

``` r
stopifnot(abs(crude - fair) > 0.3)   # the bias is material, not rounding
```

The crude estimate is badly wrong even though *the same model generates
both trials* and the treatment effect is constant on the logit scale.
Nothing about the treatments differs between the estimates; only the
populations do. (The fair contrast is itself slightly below $`0.5`$; that
smaller, benign gap is the marginal-versus-conditional distinction of
[Section 7](#sec-marginal-conditional),
not bias.) The crude comparison is implemented in the package as
`naive()`
([Section 16](#sec-benchmarks)), so that
you can see how much the adjustment matters in your own data.

<a id="sec-assumptions"></a>

## 6.5 The identifying assumptions

When does modeling the covariates actually fix this? ML-UMR, like every
population-adjusted indirect comparison, identifies the treatment
contrast under four assumptions ([Chandler and Ishak
2025](#ref-ChandlerIshak2025); [David M. Phillippo et al.
2018](#ref-Phillippo2018); [Dias et al. 2011](#ref-TSD2)):

1.  **Conditional exchangeability.** Given the covariates $`x`$, which
    trial a patient was enrolled in carries no further information about
    their potential outcomes; $`x`$ captures every factor that jointly
    affects trial membership and outcome. In the unanchored setting this
    must hold for *absolute* outcomes, so $`x`$ must include all
    imbalanced prognostic factors **and** effect modifiers.
2.  **Positivity.** The covariate distributions of the two trials
    overlap: the model is not asked to predict at covariate values one
    population never exhibits.
3.  **Consistency.** A patient’s observed outcome equals their potential
    outcome under the treatment actually received (no interference, no
    hidden treatment versions).
4.  **Correct model specification.** The link and the covariate
    parameterization in
    [Equation 13](#eq-ipd) are right.

Conditional exchangeability is the strong one, and in a two-trial
unanchored comparison it is **untestable**: with no randomized
within-trial contrast, the data cannot reveal residual confounding. This
is why population-adjusted unanchored comparisons are treated as a last
resort when no connected evidence exists, and why sensitivity analysis
(1) is not optional.

<a id="sec-marginal-conditional"></a>

# 7 Marginal versus conditional effects, and collapsibility

<a id="sec-two-questions"></a>

## 7.1 Two different questions

A **conditional** effect answers: “for a patient with covariates $`x`$,
how does treatment change the outcome?” In the models of this document
it lives on the linear-predictor scale, where under the model with
shared $`\beta`$ it is the same for every $`x`$ (the covariate terms cancel
in the contrast).

A **marginal** effect answers: “across the whole population, how does
average outcome under treatment compare to average outcome under
control?” It is computed from *population-averaged* outcomes: first
average the response-scale outcome over the population, then contrast.

These are different questions with different answers, and neither is
wrong. Health technology assessment usually wants marginal effects (a
population-level decision needs a population-level quantity), which is
why the headline estimands of
[Section 14](#sec-estimands) are
marginal. The surprise is that for some effect measures the two answers
differ *even when the conditional effect is identical for every single
patient*. That phenomenon is non-collapsibility.

<a id="sec-noncollapse-example"></a>

## 7.2 A counterexample you can verify by hand

Take one binary covariate splitting the population 50/50, and the
following true response probabilities:

<div id="tbl-noncollapse">

Table 4: A population in which the conditional odds ratio is exactly 3.5
in both strata.

| Stratum | $`P(y=1)`$, control | $`P(y=1)`$, treated | Stratum odds ratio |
|:---|:---|:---|:---|
| $`x = 0`$ | 0.30 | 0.60 | $`\frac{0.60/0.40}{0.30/0.70} = 3.5`$ |
| $`x = 1`$ | 0.60 | 0.84 | $`\frac{0.84/0.16}{0.60/0.40} = 3.5`$ |

</div>

The conditional odds ratio is 3.5 for everyone. Now compute the marginal
probabilities by averaging over the 50/50 covariate distribution:
$`\bar p_{\mathrm{ctl}} = (0.30 + 0.60)/2 = 0.45`$ and
$`\bar p_{\mathrm{trt}} = (0.60 + 0.84)/2 = 0.72`$. The marginal odds
ratio is

```math
\frac{0.72 / 0.28}{0.45 / 0.55} = \frac{2.571}{0.818} = 3.143
\;\ne\; 3.5 .
```

On the log scale: conditional $`\log 3.5 = 1.253`$, marginal
$`\log 3.143 = 1.145`$. No bias, no confounding, no estimation error; just
two different functions of the same true probabilities. And the marginal
value depends on the covariate mix, so *the same drug has a different
marginal odds ratio in a different population*.

``` r
p_ctl <- c(0.30, 0.60)   # control probabilities by stratum
p_trt <- c(0.60, 0.84)   # treated probabilities by stratum
odds <- function(p) p / (1 - p)

conditional_lor <- log(odds(p_trt) / odds(p_ctl))   # one per stratum
marginal_lor <- log(odds(mean(p_trt)) / odds(mean(p_ctl)))

round(c(conditional_stratum0 = conditional_lor[1],
        conditional_stratum1 = conditional_lor[2],
        marginal = marginal_lor), 4)
```

    conditional_stratum0 conditional_stratum1             marginal 
                  1.2528               1.2528               1.1451 

``` r
stopifnot(abs(conditional_lor[1] - conditional_lor[2]) < 1e-12,
          abs(conditional_lor[1] - 1.2528) < 1e-3,
          abs(marginal_lor - 1.1451) < 1e-3)
```

<a id="sec-collapsibility"></a>

## 7.3 Collapsibility

An effect measure is **collapsible** when the marginal effect equals the
corresponding average of conditional effects, so that averaging over the
population and computing the contrast commute. The mean difference is
collapsible (a direct consequence of the linearity of expectation,
[Section 2.4](#sec-expectation)); the
table’s odds ratio is not.

<div id="tbl-collapsibility">

Table 5: The collapsibility scoreboard ([Remiro-Azocar, Heath, and Baio
2021](#ref-RemiroAzocar2021)).

| Effect measure | Scale | Collapsible? |
|:---|:---|:---|
| Mean difference (MD) | identity | yes |
| Risk difference (RD) | identity | yes |
| Risk ratio (RR), rate ratio | log | yes |
| RMST difference ([Section 11](#sec-survival)) | time | yes |
| Odds ratio (OR) | logit | **no** |
| Hazard ratio (HR) | log hazard | **no** |

</div>

Non-collapsibility is not a defect of the odds ratio; it is a fact about
nonlinear scales (Jensen’s inequality of
[Section 2.5](#sec-jensen) working on the
averaging step). But it has two practical consequences that shape
`mlumr`’s outputs:

1.  **Marginal OR and HR are population-specific quantities.** Reporting
    one without naming its population is ambiguous. This is why every
    estimand in
    [Section 14](#sec-estimands) carries
    a population suffix, and why the package reports each contrast in
    both populations.
2.  **Transporting a marginal OR or HR between populations is not
    automatic**, even when the conditional model transports exactly. The
    model-based route (transport the conditional model, then re-average
    in the target population) is the coherent one, and it is exactly
    what the four-cell construction of
    [Section 14](#sec-estimands) does.

> [!NOTE]
>
> ### Effect modification is also scale-relative
>
> The same arithmetic implies something stranger: whether a covariate
> *is* an effect modifier depends on the scale. In
> [Table 4](#tbl-noncollapse) the
> covariate does not modify the odds ratio (3.5 in both strata) but does
> modify the risk difference ($`0.30`$ versus $`0.24`$) and the risk ratio
> ($`2.0`$ versus $`1.4`$). A covariate balanced for one scale’s analysis
> can be a modifier on another scale. Choose the scale first; the
> covariate roles follow.

<a id="sec-transport"></a>

## 7.4 Transport in two steps

Putting Part II together: a defensible unanchored comparison needs

1.  a **conditional model** linking covariates to outcomes under each
    treatment, estimated where data exist (the diagonal of
    [Table 3](#tbl-fourcells)), under
    assumptions that make it stable across populations
    ([Section 6.5](#sec-assumptions));
    and
2.  an **averaging step** that carries the conditional model into a
    named target population and only then forms contrasts, respecting
    non-collapsibility.

Step 1 is regression (Part I). Step 2 is integration over a covariate
distribution, and doing it correctly when one population is known only
through published summary statistics is the technical core of ML-UMR.
That is Part III.

# Part III: The ML-UMR model

<a id="sec-stc-to-mlumr"></a>

# 8 From STC and ML-NMR to ML-UMR

<a id="sec-stc-trap"></a>

## 8.1 Simulated treatment comparison and the plug-in bias

The oldest regression-based answer to Part II’s problem is the
**simulated treatment comparison** (STC) ([D. M. Phillippo et al.
2016](#ref-Phillippo2016); [Ren et al. 2024](#ref-Ren2024)): fit the GLM
of [Equation 13](#eq-ipd) to the index
IPD, then predict what the index treatment would have done in the
comparator population, and contrast that with the comparator’s published
result. Predicting into another population by evaluating a fitted
outcome model and averaging predictions is **G-computation**, a standard
tool of causal inference.
[Section 16](#sec-benchmarks) describes
the package’s one-arm implementation in detail and distinguishes it from
the two-arm G-computation of Remiro-Azocar, Heath, and Baio
([2022](#ref-RemiroAzocar2022)).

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
([Section 2.5](#sec-jensen)) these differ
whenever $`g^{-1}`$ is curved and the population is heterogeneous. In the
worked numbers of
[Section 2.5](#sec-jensen) the two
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
2020](#ref-Phillippo2020); [David M. Phillippo
2019](#ref-PhillippoThesis2019)) removed this bias by changing *what is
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
[Section 2.4](#sec-expectation).

Read [Equation 21](#eq-agd) term by term:

- $`g^{-1}(\mu_{\mathrm{cmp}} + x^\top \beta)`$ is the model’s expected
  outcome for one comparator patient with covariates $`x`$: the same GLM
  as [Equation 13](#eq-ipd), with the
  comparator’s intercept.
- The integral averages that expectation over every covariate profile
  the comparator population contains, weighted by how common it is. This
  is the correct side of Jensen’s inequality.
- The sum replaces the integral by an average over $`M`$ representative
  pseudo-patients $`\tilde{x}_m`$. How to choose them well is the subject
  of [Section 9](#sec-integration).

**ML-UMR** ([Chandler and Ishak 2025](#ref-ChandlerIshak2025),
[2026](#ref-ChandlerIshak2026)) is this idea specialized to the
unanchored two-trial setting: one IPD source, one AgD source, no anchor,
with [Equation 13](#eq-ipd) as the
individual model and
[Equation 21](#eq-agd) defining the
aggregate likelihood. The two treatment-specific intercepts
$`\mu_{\mathrm{idx}}`$ and $`\mu_{\mathrm{cmp}}`$ are estimated jointly, the
shared $`\beta`$ is informed by the IPD and constrained by the AgD, and
the treatment comparison is built from the four cells of
[Table 3](#tbl-fourcells). The next two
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
1998](#ref-Caflisch1998)). `mlumr` uses the **Sobol sequence** ([Sobol’
1967](#ref-Sobol1967); [Joe and Kuo 2008](#ref-JoeKuo2008)) via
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
[Section 3.3](#sec-quantile) turns each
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
([Equation 9](#eq-qbern)) for a binary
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
**copula**. Sklar’s theorem ([Sklar 1959](#ref-Sklar1959)) says that any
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
relationships ([Kurowicka and Cooke 2006](#ref-KurowickaCooke2006);
[Lebrun and Dutfoy 2009](#ref-LebrunDutfoy2009)), applied entrywise in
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
inequality ([Section 2.5](#sec-jensen))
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
[Section 4.3](#sec-likelihood) for the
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
[Section 2.5](#sec-jensen)), not on the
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

Equations [Equation 13](#eq-ipd) and
[Equation 21](#eq-agd) wrote a single
coefficient vector $`\beta`$. That is the **shared prognostic factor
assumption** (SPFA): the covariates act identically under both
treatments, so their terms cancel in the conditional contrast and the
model is maximally parsimonious. SPFA coincides with the **shared effect
modifier assumption** of the wider population-adjustment literature
([Chandler and Ishak 2025](#ref-ChandlerIshak2025)): the same covariates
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

<div id="tbl-censoring">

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
[Table 11](#tbl-survdist) in Appendix C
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
2026](#ref-Phillippo2026mspline); [Royston and Parmar
2002](#ref-RoystonParmar2002)).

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
coefficients ([Ramsay 1988](#ref-Ramsay1988)). The coefficients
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
**Guyot algorithm** ([Guyot et al. 2012](#ref-Guyot2012); [Leahy and
Walsh 2019](#ref-Leahy2019)) reconstructs **pseudo-IPD**, a set of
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
([Section 5](#sec-bayes)). `mlumr`
exposes a single, uniform prior interface so the analyst never has to
touch Stan: every prior is a tuple of (distribution, location, scale,
degrees of freedom), constructed by the `prior_*()` functions and
translated to Stan data fields internally.

<a id="sec-prior-families"></a>

## 12.1 The four prior families

<div id="tbl-priors">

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
([2008](#ref-Gelman2008)) motivate a Cauchy prior after a particular
predictor scaling; that result does not by itself justify the package’s
normal coefficient default across all families.

<div id="tbl-prior-defaults">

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
([Section 4](#sec-glm) and
[Equation 13](#eq-ipd)); the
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
    ([Section 5.3](#sec-mcmc)).
4.  **Draws out.** Every estimand
    ([Section 14](#sec-estimands)) and
    every diagnostic
    1)  is computed from the draw matrix.

# Part IV: What mlumr reports

<a id="sec-estimands"></a>

# 14 From draws to answers: the estimands

A fitted model is a matrix of posterior draws
([Section 5.6](#sec-returns)). An
**estimand** is a specific number we want, computed from those draws.
This section defines every estimand `mlumr` reports and shows how each
comes out of the four-cell table of
[Table 3](#tbl-fourcells), once per
posterior draw, so that all of them inherit full Bayesian uncertainty
for free.

<a id="sec-four-cells-estimands"></a>

## 14.1 The four cells, per draw

Recall the four treatment-by-population cells
([Table 3](#tbl-fourcells)). For a single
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
[Table 3](#tbl-fourcells)), summarized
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
  ([Section 7.3](#sec-collapsibility)),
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
2016](#ref-Phillippo2016)).

# Part V: Computation, benchmarks, diagnostics

<a id="sec-computation"></a>

# 15 Computational reparameterizations

Two transformations make the sampler of
[Section 5.3](#sec-mcmc) faster and more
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
[Equation 35](#eq-cell), unchanged.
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
[Section 6.4](#sec-naive-toy) made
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
[Section 8.1](#sec-stc-trap). It fits the
GLM of [Equation 13](#eq-ipd) to the
single index-treatment IPD arm, predicts and averages that treatment’s
outcome in the comparator population, and contrasts the result with the
observed comparator outcome in the same population. It does not
standardize either treatment to the index population. Applying the
returned effect to the index or another decision target is a separate
effect-equality assumption ([D. M. Phillippo et al.
2016](#ref-Phillippo2016)). For non-survival families it propagates
coefficient and comparator-outcome uncertainty by a fixed-grid delta
method. Ren et al. instead bootstrap the IPD fit and reconstructed
target distribution ([Ren et al. 2024](#ref-Ren2024)). For survival it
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
> 2010](#ref-Signorovitch2010)), the other major population-adjustment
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
([Section 5.3](#sec-mcmc)). **Rhat**
compares the variance *between* chains to the variance *within* chains:
if the chains have mixed and forgotten their starting points, the two
variances agree and Rhat is near 1. Values above 1.01 ([Vehtari et al.
2021](#ref-Vehtari2021)) indicate that the chains have not fully mixed;
`mlumr` warns above 1.01 and more strongly above 1.05. The **effective
sample size** estimates how many genuinely independent draws the
autocorrelated chain is worth; small values mean wide Monte Carlo error
on the posterior summaries. Both are computed as in
[Section 5.5](#sec-bayes-diagnostics) and
reported per parameter.

<a id="sec-model-comparison"></a>

## 17.2 Model comparison: DIC, WAIC, LOO

To compare the SPFA and relaxed models (or different covariate sets),
`mlumr` offers three information criteria, all built from the pointwise
log-likelihood columns (`log_lik_ipd` and `log_lik_agd`) that the Stan
models emit.

The **deviance information criterion** (DIC) ([Spiegelhalter et al.
2002](#ref-Spiegelhalter2002)) trades fit against complexity. With
deviance $`D = -2\log L`$ evaluated per draw, `mlumr` uses the
variance-based effective number of parameters ([Gelman et al.
2004](#ref-Gelman2004))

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
2017](#ref-Vehtari2017)) estimate out-of-sample predictive accuracy more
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
([Section 10.5](#sec-spfa-relaxed)). And
the integration doubling check of
[Section 9.4](#sec-check-integration)
becomes a model diagnostic: refit with a larger $`M`$ and confirm the
estimands hold still. If they drift, the integration grid, not the data,
was driving the answer.

<a id="sec-summary"></a>

# 18 The whole pipeline, and its limits

Putting all five parts together, an ML-UMR analysis is one path:

1.  **Set up the data.** `set_ipd()` for the index IPD, `set_agd()` (or
    `set_agd_surv()` for survival) for the comparator summary,
    `add_integration()` to build the grid
    ([Section 9](#sec-integration)).
2.  **Fit the model.** `mlumr()` assembles the joint posterior
    2)  for the chosen family, link, and SPFA or relaxed model, and Stan
        samples it
        ([Section 5.3](#sec-mcmc)).
3.  **Read the estimands.** `marginal_effects()` and `predict()` report
    the four-cell contrasts of
    [Section 14](#sec-estimands), per
    population.
4.  **Check.** Convergence (Rhat, ESS), model comparison (DIC, WAIC,
    LOO), and prior and integration sensitivity (1).
5.  **Benchmark.** `naive()` and `stc()` for context
    ([Section 16](#sec-benchmarks)).

What to report alongside the estimate is the assumption set of
[Section 6.5](#sec-assumptions), and the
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
  care ([Jackson 2023](#ref-Jackson2023)).
- **Reconstruction uncertainty.** The comparator pseudo-IPD enter the
  likelihood as observed data, so survival credible intervals are
  conditional on that one reconstruction; digitize the curve more than
  once and report the spread across refits.

For deeper treatment, the package vignettes walk through each outcome
family with worked examples.

# Appendix A: Math-to-code crosswalk

Each displayed equation maps to the package code that implements it. The
locations refer to the development version of `mlumr`; search for the
quoted expression if the file has moved.

<div id="tbl-crosswalk">

Table 9: Equation-to-code crosswalk.

| Equation | What it says | Code location |
|:---|:---|:---|
| [Equation 13](#eq-ipd) | IPD GLM, $`g(\mathbb{E}[y]) = \mu_{\mathrm{idx}} + x^\top\beta`$ | `inst/stan/mlumr_binary_spfa.stan` (transformed parameters, `eta_ipd`) |
| [Equation 21](#eq-agd), [Equation 25](#eq-pbar) | binomial AgD, $`\bar p_{\mathrm{cmp}} = \mathrm{mean}(g^{-1})`$ | `inst/stan/include/binary_functions.stan`: `integrated_binomial_lpmf()` |
| [Equation 26](#eq-agd-normal) | normal AgD likelihood | `mlumr_normal_spfa.stan`: `y_agd[k] ~ normal(theta_agd_bar, se_agd[k])` |
| [Equation 27](#eq-logmeanexp) | Poisson AgD log-sum-exp | `mlumr_poisson_spfa.stan`: `log_lambda_agd_bar` |
| [Equation 29](#eq-s-exp-h), [Table 6](#tbl-censoring) | survival likelihood by status | `inst/stan/include/survival_functions.stan` (`surv_ll_status`) |
| [Equation 33](#eq-agd-survival) | integrated pseudo-IPD likelihood | `mlumr_survival_spfa.stan`: `agd_ll[j] = log_sum_exp(ll) - log(n_int)` |
| [Equation 31](#eq-mspline), [Equation 32](#eq-softmax) | M-spline hazard, simplex | `mlumr_survival_mspline_spfa.stan`: `scoef = softmax(append_row(0, lscoef))` |
| [Equation 22](#eq-invcdf), [Equation 23](#eq-gausscopula) | Sobol, copula, quantile transform | `R/integration.R`: `.generate_copula_uniforms()` (Sobol points, Cholesky factor of $`\Omega`$), `.transform_integration_points()` |
| [Equation 24](#eq-spearman-adjust) | Spearman to copula correlation | `R/utils.R`: `cor_adjust_spearman()` |
| [Equation 38](#eq-centering) | covariate centering | `R/mlumr.R`: `.mlumr_center_covariates()` |
| [Equation 39](#eq-qr) | thin QR reparameterization | `R/mlumr.R`: `.mlumr_qr_design()`; Stan `allbeta = R_inv * beta_tilde` |
| [Equation 36](#eq-binomial-estimands) | LOR (always logit), RD, RR | `mlumr_binary_spfa.stan` (generated quantities, `lor_*` from the log event and non-event probabilities) |
| [Equation 37](#eq-marginal-hazard) | survivor-weighted marginal hazard | `survival_functions.stan`: `log_mean_haz()`; `survival_mspline_functions.stan`: `mspline_log_mean_haz()` |
| RMST ([Section 14.4](#sec-est-survival)) | trapezoidal rule on $`\bar S(t)`$ | `survival_functions.stan`: `rmst_param()`; `survival_mspline_functions.stan`: `mspline_rmst()` |
| [Equation 42](#eq-dic) | DIC, $`p_D = \tfrac12\mathrm{Var}(D)`$ | `R/diagnostics.R`: `pD <- 0.5 * var(D)` |
| [Equation 41](#eq-naive-lor-se), [Equation 40](#eq-delta) | naive contrasts, delta method | `R/naive.R` |
| (STC standardization) | Comparator-population G-computation | `R/stc.R` |

</div>

# Appendix B: Notation glossary

<div id="tbl-notation">

Table 10: Notation used in this document.

| Symbol | Meaning |
|:---|:---|
| $`y_i`$, $`x_i`$ | outcome and covariate vector of IPD patient $`i`$ |
| $`p`$ | number of covariates |
| $`\mu_{\mathrm{idx}}, \mu_{\mathrm{cmp}}`$ | index and comparator treatment intercepts |
| $`\beta`$ | shared prognostic coefficient vector (SPFA) |
| $`\beta_{\mathrm{idx}}, \beta_{\mathrm{cmp}}`$ | treatment-specific coefficients (relaxed) |
| $`\Delta\beta`$ | effect modification, $`\beta_{\mathrm{idx}} - \beta_{\mathrm{cmp}}`$ |
| $`\eta_i`$ | linear predictor $`\mu + x_i^\top\beta`$ |
| $`g`$, $`g^{-1}`$ | link and inverse-link function |
| $`f_{\mathrm{cmp}}(x)`$ | comparator covariate density |
| $`\tilde x_m`$, $`M`$ | integration point $`m`$, number of points (`n_int`) |
| $`\bar\theta_{\mathrm{cmp}}`$ | model-implied comparator mean outcome ([Equation 21](#eq-agd)) |
| $`\bar p_{\mathrm{cmp}}`$ | average comparator event probability ([Equation 25](#eq-pbar)) |
| $`\Omega`$, $`\rho_S`$ | copula correlation matrix, Spearman correlation |
| $`S(t), h(t), H(t)`$ | survival, hazard, cumulative hazard |
| $`h_0(t)`$, $`M_j(t)`$, $`I_j(t)`$ | baseline hazard, M-spline and I-spline basis |
| $`s`$, $`\sigma_{\text{smooth}}`$ | spline simplex coefficients, smoothing scale |
| $`\sigma`$ | residual SD (normal family) |
| $`D`$, $`p_D`$ | deviance, effective number of parameters |
| $`Q`$, $`R`$ | thin QR factors of the design matrix |

</div>

# Appendix C: Survival distribution reference

All nine parametric survival distributions, with the linear predictor
$`\eta = \mu + x^\top\beta`$. PH distributions act on the hazard; AFT
distributions rescale time. Auxiliary shape and scale parameters carry
half-normal priors by default
([Section 12](#sec-priors)).

<div id="tbl-survdist">

Table 11: The nine parametric survival distributions. $`k`$ is a shape,
$`\gamma`$ the Gompertz rate, $`\sigma`$ a log-scale SD, $`\kappa`$ a gamma
shape, $`\gamma_{\text{reg}}`$ the regularized lower incomplete gamma
function.

| Distribution | Type | Survival $`S(t)`$ | Hazard $`h(t)`$ |
|:---|:---|:---|:---|
| Exponential | PH | $`\exp(-t\,e^{\eta})`$ | $`e^{\eta}`$ |
| Weibull | PH | $`\exp(-t^{k} e^{\eta})`$ | $`k\,t^{k-1} e^{\eta}`$ |
| Gompertz | PH | $`\exp\!\big(-\tfrac{e^{\eta}}{\gamma}(e^{\gamma t}-1)\big)`$ | $`e^{\eta} e^{\gamma t}`$ |
| Exponential | AFT | $`\exp(-t\,e^{-\eta})`$ | $`e^{-\eta}`$ |
| Weibull | AFT | $`\exp\!\big(-(t\,e^{-\eta})^{k}\big)`$ | $`k\,e^{-\eta}(t e^{-\eta})^{k-1}`$ |
| Log-normal | AFT | $`1 - \Phi\!\big(\tfrac{\log t - \eta}{\sigma}\big)`$ | $`f(t)/S(t)`$ |
| Log-logistic | AFT | $`\big(1 + (t e^{-\eta})^{k}\big)^{-1}`$ | $`\tfrac{(k/ e^{\eta})(t e^{-\eta})^{k-1}}{1 + (t e^{-\eta})^{k}}`$ |
| Gamma | AFT | $`1 - \gamma_{\text{reg}}(\kappa, t e^{-\eta})`$ | $`f(t)/S(t)`$ |
| Generalized gamma | AFT | (three-parameter; see flexsurv) | $`f(t)/S(t)`$ |

</div>

# Appendix D: Reproducibility

Every code chunk in this document runs on base R plus three packages
that are already `mlumr` dependencies: `ggplot2`, `randtoolbox`, and
`splines2` (the M-spline figure also uses `patchwork` if available). No
chunk fits a Stan model or calls `mlumr` itself, so the document renders
in seconds. Every chunk that uses randomness sets `set.seed(2026)` for
exact reproducibility.

To render:

``` bash
quarto render mathematical-foundations.qmd
```

``` r
sessionInfo()
```

    R version 4.6.0 (2026-04-24)
    Platform: aarch64-apple-darwin23
    Running under: macOS 27.0

    Matrix products: default
    BLAS:   /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRblas.0.dylib 
    LAPACK: /Library/Frameworks/R.framework/Versions/4.6/Resources/lib/libRlapack.dylib;  LAPACK version 3.12.1

    locale:
    [1] en_CA.UTF-8/en_CA.UTF-8/en_CA.UTF-8/C/en_CA.UTF-8/en_CA.UTF-8

    time zone: America/Toronto
    tzcode source: internal

    attached base packages:
    [1] stats     graphics  grDevices utils     datasets  methods   base     

    other attached packages:
    [1] splines2_0.5.4    randtoolbox_2.0.5 rngWELL_0.10-10   ggplot2_4.0.3    

    loaded via a namespace (and not attached):
     [1] gtable_0.3.6       jsonlite_2.0.0     dplyr_1.2.1        compiler_4.6.0    
     [5] tidyselect_1.2.1   Rcpp_1.1.2         scales_1.4.0       yaml_2.3.12       
     [9] fastmap_1.2.0      R6_2.6.1           labeling_0.4.3     generics_0.1.4    
    [13] patchwork_1.3.2    isoband_0.3.0      knitr_1.51         tibble_3.3.1      
    [17] pillar_1.11.1      RColorBrewer_1.1-3 rlang_1.3.0        xfun_0.60         
    [21] S7_0.2.2           otel_0.2.0         cli_3.6.6          withr_3.0.3       
    [25] magrittr_2.0.5     digest_0.6.39      grid_4.6.0         lifecycle_1.0.5   
    [29] vctrs_0.7.3        evaluate_1.0.5     glue_1.8.1         farver_2.1.2      
    [33] rmarkdown_2.32     tools_4.6.0        pkgconfig_2.0.3    htmltools_0.5.9   

<div id="refs" class="references csl-bib-body hanging-indent"
entry-spacing="0">

<div id="ref-Bucher1997" class="csl-entry">

Bucher, Heiner C., Gordon H. Guyatt, Lauren E. Griffith, and Stephen D.
Walter. 1997. “The Results of Direct and Indirect Treatment Comparisons
in Meta-Analysis of Randomized Controlled Trials.” *Journal of Clinical
Epidemiology* 50 (6): 683–91.
<https://doi.org/10.1016/s0895-4356(97)00049-8>.

</div>

<div id="ref-Caflisch1998" class="csl-entry">

Caflisch, Russel E. 1998. “Monte Carlo and Quasi-Monte Carlo Methods.”
*Acta Numerica* 7: 1–49. <https://doi.org/10.1017/S0962492900002804>.

</div>

<div id="ref-Carpenter2017" class="csl-entry">

Carpenter, Bob, Andrew Gelman, Matthew D. Hoffman, Daniel Lee, Ben
Goodrich, Michael Betancourt, Marcus A. Brubaker, Jiqiang Guo, Peter Li,
and Allen Riddell. 2017. “Stan: A Probabilistic Programming Language.”
*Journal of Statistical Software* 76 (1): 1–32.
<https://doi.org/10.18637/jss.v076.i01>.

</div>

<div id="ref-ChandlerIshak2025" class="csl-entry">

Chandler, C., and K. J. Ishak. 2025. “Anchors Away: Navigating
Unanchored Indirect Comparisons with Multilevel Unanchored
Meta-Regression.” ISPOR Europe, Glasgow, UK; abstract MSR28.

</div>

<div id="ref-ChandlerIshak2026" class="csl-entry">

———. 2026. “Surviving Unanchored Indirect Comparisons: An Extension of
Multilevel Unanchored Meta-Regression (ML-UMR) for Survival Analyses.”
ISPOR, Philadelphia, PA, USA; abstract MSR131; Value in Health.

</div>

<div id="ref-TSD2" class="csl-entry">

Dias, S., N. J. Welton, A. J. Sutton, and A. E. Ades. 2011. “NICE DSU
Technical Support Document 2: A Generalised Linear Modelling Framework
for Pair-Wise and Network Meta-Analysis of Randomised Controlled
Trials.” National Institute for Health and Care Excellence.
<https://sheffield.ac.uk/nice-dsu>.

</div>

<div id="ref-Gelman2004" class="csl-entry">

Gelman, Andrew, John B. Carlin, Hal S. Stern, and Donald B. Rubin. 2004.
*Bayesian Data Analysis*. 2nd ed. Chapman; Hall/CRC.

</div>

<div id="ref-Gelman2008" class="csl-entry">

Gelman, Andrew, Aleks Jakulin, Maria Grazia Pittau, and Yu-Sung Su.
2008. “A Weakly Informative Default Prior Distribution for Logistic and
Other Regression Models.” *The Annals of Applied Statistics* 2 (4):
1360–83. <https://doi.org/10.1214/08-AOAS191>.

</div>

<div id="ref-Guyot2012" class="csl-entry">

Guyot, Patricia, A. E. Ades, Mario J. N. M. Ouwens, and Nicky J. Welton.
2012. “Enhanced Secondary Analysis of Survival Data: Reconstructing the
Data from Published Kaplan-Meier Survival Curves.” *BMC Medical Research
Methodology* 12: 9. <https://doi.org/10.1186/1471-2288-12-9>.

</div>

<div id="ref-HoffmanGelman2014" class="csl-entry">

Hoffman, Matthew D., and Andrew Gelman. 2014. “The No-U-Turn Sampler:
Adaptively Setting Path Lengths in Hamiltonian Monte Carlo.” *Journal of
Machine Learning Research* 15: 1593–623.

</div>

<div id="ref-Jackson2023" class="csl-entry">

Jackson, Christopher. 2023. “<span class="nocase">survextrap</span>: A
Package for Flexible and Transparent Survival Extrapolation.” *BMC
Medical Research Methodology* 23: 282.
<https://doi.org/10.1186/s12874-023-02094-1>.

</div>

<div id="ref-JoeKuo2008" class="csl-entry">

Joe, Stephen, and Frances Y. Kuo. 2008. “Constructing Sobol’ Sequences
with Better Two-Dimensional Projections.” *SIAM Journal on Scientific
Computing* 30 (5): 2635–54. <https://doi.org/10.1137/070709359>.

</div>

<div id="ref-KurowickaCooke2006" class="csl-entry">

Kurowicka, Dorota, and Roger M. Cooke. 2006. *Uncertainty Analysis with
High Dimensional Dependence Modelling*. Wiley.
<https://doi.org/10.1002/0470863072>.

</div>

<div id="ref-Leahy2019" class="csl-entry">

Leahy, Joy, and Cathal Walsh. 2019. “Assessing the Impact of a
Matching-Adjusted Indirect Comparison in a Bayesian Network
Meta-Analysis.” *Research Synthesis Methods* 10 (4): 546–68.
<https://doi.org/10.1002/jrsm.1372>.

</div>

<div id="ref-LebrunDutfoy2009" class="csl-entry">

Lebrun, Régis, and Anne Dutfoy. 2009. “An Innovating Analysis of the
Nataf Transformation from the Copula Viewpoint.” *Probabilistic
Engineering Mechanics* 24 (3): 312–20.
<https://doi.org/10.1016/j.probengmech.2008.08.001>.

</div>

<div id="ref-Phillippo2016" class="csl-entry">

Phillippo, D. M., A. E. Ades, S. Dias, S. Palmer, K. R. Abrams, and N.
J. Welton. 2016. “NICE DSU Technical Support Document 18: Methods for
Population-Adjusted Indirect Comparisons in Submissions to NICE.” NICE
Decision Support Unit. <https://sheffield.ac.uk/nice-dsu>.

</div>

<div id="ref-Phillippo2020" class="csl-entry">

Phillippo, D. M., S. Dias, A. E. Ades, M. Belger, A. Brnabic, A.
Schacht, D. Saure, Z. Kadziola, and N. J. Welton. 2020. “Multilevel
Network Meta-Regression for Population-Adjusted Treatment Comparisons.”
*Journal of the Royal Statistical Society: Series A (Statistics in
Society)* 183 (3): 1189–1210. <https://doi.org/10.1111/rssa.12579>.

</div>

<div id="ref-Phillippo2026mspline" class="csl-entry">

Phillippo, D. M., A. Sadek, H. Pedder, and N. J. Welton. 2026. “Network
Meta-Analysis of Survival Outcomes with Non-Proportional Hazards Using
Flexible <span class="nocase">M-splines</span>.” *Statistics in
Medicine* 45 (18–19): e70695. <https://doi.org/10.1002/sim.70695>.

</div>

<div id="ref-PhillippoThesis2019" class="csl-entry">

Phillippo, David M. 2019. “Calibration of Treatment Effects in Network
Meta-Analysis Using Individual Patient Data.” PhD thesis, University of
Bristol.

</div>

<div id="ref-Phillippo2018" class="csl-entry">

Phillippo, David M., A. E. Ades, Sofia Dias, Stephen Palmer, Keith R.
Abrams, and Nicky J. Welton. 2018. “Methods for Population-Adjusted
Indirect Comparisons in Health Technology Appraisal.” *Medical Decision
Making* 38 (2): 200–211. <https://doi.org/10.1177/0272989X17725740>.

</div>

<div id="ref-Ramsay1988" class="csl-entry">

Ramsay, J. O. 1988. “Monotone Regression Splines in Action.”
*Statistical Science* 3 (4): 425–41.
<https://doi.org/10.1214/ss/1177012761>.

</div>

<div id="ref-RemiroAzocar2021" class="csl-entry">

Remiro-Azocar, Antonio, Anna Heath, and Gianluca Baio. 2021. “Methods
for Population Adjustment with Limited Access to Individual Patient
Data: A Review and Simulation Study.” *Research Synthesis Methods* 12
(6): 750–75. <https://doi.org/10.1002/jrsm.1511>.

</div>

<div id="ref-RemiroAzocar2022" class="csl-entry">

———. 2022. “Parametric g-Computation for Compatible Indirect Treatment
Comparisons with Limited Individual Patient Data.” *Research Synthesis
Methods* 13 (6): 716–44. <https://doi.org/10.1002/jrsm.1565>.

</div>

<div id="ref-Ren2024" class="csl-entry">

Ren, Shijie, Sa Ren, Nicky J. Welton, and Mark Strong. 2024. “Advancing
Unanchored Simulated Treatment Comparisons: A Novel Implementation and
Simulation Study.” *Research Synthesis Methods* 15 (4): 657–70.
<https://doi.org/10.1002/jrsm.1718>.

</div>

<div id="ref-RoystonParmar2002" class="csl-entry">

Royston, Patrick, and Mahesh K. B. Parmar. 2002. “Flexible Parametric
Proportional-Hazards and Proportional-Odds Models for Censored Survival
Data, with Application to Prognostic Modelling and Estimation of
Treatment Effects.” *Statistics in Medicine* 21 (15): 2175–97.
<https://doi.org/10.1002/sim.1203>.

</div>

<div id="ref-Signorovitch2010" class="csl-entry">

Signorovitch, James E., Eric Q. Wu, Andrew P. Yu, Charles M. Gerrits,
Evan Kantor, Yanjun Bao, Shiraz R. Gupta, and Parvez M. Mulani. 2010.
“Comparative Effectiveness Without Head-to-Head Trials: A Method for
Matching-Adjusted Indirect Comparisons Applied to Psoriasis Treatment
with Adalimumab or Etanercept.” *PharmacoEconomics* 28 (10): 935–45.
<https://doi.org/10.2165/11538370-000000000-00000>.

</div>

<div id="ref-Sklar1959" class="csl-entry">

Sklar, Abe. 1959. “Fonctions de répartition
<span class="nocase">à</span> n Dimensions Et Leurs Marges.”
*Publications de l’Institut de Statistique de l’Université de Paris* 8:
229–31.

</div>

<div id="ref-Sobol1967" class="csl-entry">

Sobol’, I. M. 1967. “On the Distribution of Points in a Cube and the
Approximate Evaluation of Integrals.” *USSR Computational Mathematics
and Mathematical Physics* 7 (4): 86–112.
<https://doi.org/10.1016/0041-5553(67)90144-9>.

</div>

<div id="ref-Spiegelhalter2002" class="csl-entry">

Spiegelhalter, David J., Nicola G. Best, Bradley P. Carlin, and Angelika
van der Linde. 2002. “Bayesian Measures of Model Complexity and Fit.”
*Journal of the Royal Statistical Society: Series B (Statistical
Methodology)* 64 (4): 583–639.
<https://doi.org/10.1111/1467-9868.00353>.

</div>

<div id="ref-Vehtari2017" class="csl-entry">

Vehtari, Aki, Andrew Gelman, and Jonah Gabry. 2017. “Practical Bayesian
Model Evaluation Using Leave-One-Out Cross-Validation and WAIC.”
*Statistics and Computing* 27 (5): 1413–32.
<https://doi.org/10.1007/s11222-016-9696-4>.

</div>

<div id="ref-Vehtari2021" class="csl-entry">

Vehtari, Aki, Andrew Gelman, Daniel Simpson, Bob Carpenter, and
Paul-Christian Bürkner. 2021. “Rank-Normalization, Folding, and
Localization: An Improved Rhat for Assessing Convergence of MCMC.”
*Bayesian Analysis* 16 (2): 667–718.
<https://doi.org/10.1214/20-BA1221>.

</div>

</div>
