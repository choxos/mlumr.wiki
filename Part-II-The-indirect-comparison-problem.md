[Contents](Mathematical-Foundations) | Previous: [Part I: Foundations](Part-I-Foundations) | Next: [Part III: The ML-UMR model](Part-III-The-model)

# Part II: The indirect comparison problem

<a id="sec-crude"></a>

# 6 Why crude comparisons mislead

<a id="sec-bucher"></a>

## 6.1 The anchored world, for contrast

Before tackling the unanchored problem, look briefly at the easier one.
Suppose treatment A was compared with C in one randomized trial, and B
with C in another (the left panel of the schematic in
[Section 1](Part-I-Foundations#sec-problem)). Each trial
yields a *within-trial relative effect* on some scale: an estimate
$`\hat d_{AC}`$ with standard error $`s_{AC}`$ and an estimate $`\hat d_{BC}`$
with standard error $`s_{BC}`$. The **Bucher** indirect comparison
([Bucher et al. 1997](Appendices#ref-Bucher1997)) combines them by simple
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

<a id="tbl-fourcells"></a>

<div>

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
([Section 14](Part-IV-What-mlumr-reports#sec-estimands)) is a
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
([Section 16](Part-V-Computation-benchmarks-and-diagnostics#sec-benchmarks)), so that
you can see how much the adjustment matters in your own data.

<a id="sec-assumptions"></a>

## 6.5 The identifying assumptions

When does modeling the covariates actually fix this? ML-UMR, like every
population-adjusted indirect comparison, identifies the treatment
contrast under four assumptions ([Chandler and Ishak
2025](Appendices#ref-ChandlerIshak2025); [David M. Phillippo et al.
2018](Appendices#ref-Phillippo2018); [Dias et al. 2011](Appendices#ref-TSD2)):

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
    [Equation 13](Part-I-Foundations#eq-ipd) are right.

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
[Section 14](Part-IV-What-mlumr-reports#sec-estimands) are
marginal. The surprise is that for some effect measures the two answers
differ *even when the conditional effect is identical for every single
patient*. That phenomenon is non-collapsibility.

<a id="sec-noncollapse-example"></a>

## 7.2 A counterexample you can verify by hand

Take one binary covariate splitting the population 50/50, and the
following true response probabilities:

<a id="tbl-noncollapse"></a>

<div>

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
[Section 2.4](Part-I-Foundations#sec-expectation)); the
table’s odds ratio is not.

<a id="tbl-collapsibility"></a>

<div>

Table 5: The collapsibility scoreboard ([Remiro-Azocar, Heath, and Baio
2021](Appendices#ref-RemiroAzocar2021)).

| Effect measure | Scale | Collapsible? |
|:---|:---|:---|
| Mean difference (MD) | identity | yes |
| Risk difference (RD) | identity | yes |
| Risk ratio (RR), rate ratio | log | yes |
| RMST difference ([Section 11](Part-III-The-model#sec-survival)) | time | yes |
| Odds ratio (OR) | logit | **no** |
| Hazard ratio (HR) | log hazard | **no** |

</div>

Non-collapsibility is not a defect of the odds ratio; it is a fact about
nonlinear scales (Jensen’s inequality of
[Section 2.5](Part-I-Foundations#sec-jensen) working on the
averaging step). But it has two practical consequences that shape
`mlumr`’s outputs:

1.  **Marginal OR and HR are population-specific quantities.** Reporting
    one without naming its population is ambiguous. This is why every
    estimand in
    [Section 14](Part-IV-What-mlumr-reports#sec-estimands) carries
    a population suffix, and why the package reports each contrast in
    both populations.
2.  **Transporting a marginal OR or HR between populations is not
    automatic**, even when the conditional model transports exactly. The
    model-based route (transport the conditional model, then re-average
    in the target population) is the coherent one, and it is exactly
    what the four-cell construction of
    [Section 14](Part-IV-What-mlumr-reports#sec-estimands) does.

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

---

[Contents](Mathematical-Foundations) | Previous: [Part I: Foundations](Part-I-Foundations) | Next: [Part III: The ML-UMR model](Part-III-The-model)
