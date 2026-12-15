# Inference modes

Installation is covered in [Get
started](https://gillescolling.com/tulpa/articles/tulpa.md).

``` r

library(tulpa)
```

## Why the inference choice matters

A fitted model is two things at once: a set of parameter estimates and a
claim about how certain those estimates are. The estimates often agree
across methods. The uncertainty does not. A Laplace approximation, a
gradient sampler, and a variational fit can return the same posterior
mean for a slope and still disagree about the width of its credible
interval, the shape of its tail, and whether two parameters are
correlated. The number you report as a 95% interval depends on which
method produced it, and the methods do not all mean the same thing by
“95%”.

Most fitting interfaces hide this. You call a fit function, a default
runs, and the output looks identical no matter which numerical engine
did the work. The default is usually a reasonable one. The problem is
that it is silent: when the default is wrong for your model, nothing in
the output tells you, and the failure shows up downstream as an interval
that is too narrow or a correlation that was never there.

tulpa makes the choice explicit. Every fit carries the mode it ran, the
tier that mode belongs to, and a recorded reason for the selection. The
tier carries the weight, because it pins down what the credible
intervals mean. Two backends sharing a tier offer the same epistemic
warranty; a backend one rung higher offers a weaker one. That warranty
reads straight off the fitted object, and `mode = "auto"` picks among
tiers by a rule you can inspect rather than by a buried heuristic.

This vignette walks through the tier system, the automatic selection
rule, and the backends you can drive from R. It fits one model three
ways and compares the estimates and the timing, so the
cost-versus-guarantee trade is concrete rather than abstract. It closes
with practical guidance: which mode to reach for, and at what point to
move up a tier.

## The three tiers

tulpa sorts every inference backend into one of three tiers. The tier is
not a speed label. The tier states how correct the uncertainty a backend
reports actually is.
[`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md)
prints the full map, tier by tier, with the guarantee attached to each.

``` r

inference_mode_info()
#> tulpa Inference Modes
#> ========================
#> 
#> Modes encode EPISTEMIC GUARANTEES, not just runtime characteristics.
#> 
#> TIER 1: EXACT
#>   Asymptotically correct posterior inference
#>   Guarantee: Credible intervals interpretable as posterior uncertainty
#>   Backends: hmc, ess, gibbs, re_cov_gibbs, smc, imh_laplace, mala
#>   Note: Reference standard
#> 
#> TIER 2: STRUCTURED
#>   Accurate inference conditional on structural assumptions
#>   Guarantee: Correct if model meets structural assumptions
#>   Backends: laplace, re_cov_nested, pathfinder, agq, ep, eb, nested_laplace, nested_laplace_joint, spde
#>   Note: Controlled approximation, not heuristics
#> 
#> TIER 3: OPTIMIZED
#>   Optimization-based approximate inference
#>   Guarantee: No general correctness guarantee
#>   Backends: sghmc, sgld, mclmc, vi
#>   Note: Uncertainty often underestimated; requires explicit opt-in
#> 
#> AUTO MODE
#>   Selects between Tier 1 and Tier 2 only.
#>   NEVER silently chooses Tier 3 (Optimized).
#>   Contract: 'Use the most reliable method expected to finish.'
#> 
#> Usage (by tier):
#>   tulpa(..., mode = 'auto')       # Tier 1 or 2 (default)
#>   tulpa(..., mode = 'exact')      # Tier 1
#>   tulpa(..., mode = 'structured') # Tier 2
#>   tulpa(..., mode = 'optimized')  # Tier 3 (explicit opt-in)
#> 
#> Backends ([R] = tulpa(mode =) dispatch, [C-ABI] = model-package kernel only):
#>   [R]     mode = 'hmc'               # Tier 1 (Exact)
#>   [R]     mode = 'ess'               # Tier 1 (Exact)
#>   [R]     mode = 'gibbs'             # Tier 1 (Exact)
#>   [R]     mode = 're_cov_gibbs'      # Tier 1 (Exact)
#>   [R]     mode = 'smc'               # Tier 1 (Exact)
#>   [R]     mode = 'imh_laplace'       # Tier 1 (Exact)
#>   [R]     mode = 'mala'              # Tier 1 (Exact)
#>   [R]     mode = 'laplace'           # Tier 2 (Structured)
#>   [R]     mode = 're_cov_nested'     # Tier 2 (Structured)
#>   [R]     mode = 'pathfinder'        # Tier 2 (Structured)
#>   [R]     mode = 'agq'               # Tier 2 (Structured)
#>   [R]     mode = 'ep'                # Tier 2 (Structured)
#>   [R]     mode = 'eb'                # Tier 2 (Structured)
#>   [R]     mode = 'nested_laplace'    # Tier 2 (Structured)
#>   [R]     mode = 'nested_laplace_joint' # Tier 2 (Structured)
#>   [R]     mode = 'spde'              # Tier 2 (Structured)
#>   [R]     mode = 'sghmc'             # Tier 3 (Optimized)
#>   [R]     mode = 'sgld'              # Tier 3 (Optimized)
#>   [R]     mode = 'mclmc'             # Tier 3 (Optimized)
#>   [R]     mode = 'vi'                # Tier 3 (Optimized)
```

The output names three tiers. Read them as a ladder of promises.

**Tier 1, Exact.** A Tier 1 backend draws from the posterior and its
credible intervals are interpretable as posterior uncertainty, up to
Monte Carlo error that shrinks as you draw more samples. This is the
reference standard: if you want an interval you can quote without an
asterisk, a Tier 1 fit gives it to you. The cost is iteration. Every
draw is a likelihood evaluation, sometimes a gradient evaluation, and
you need many of them. MALA and the independence-MH samplers live here,
along with the Polya-Gamma Gibbs sampler for the families that admit it.

**Tier 2, Structured.** A Tier 2 backend is accurate conditional on an
explicit structural assumption. The Laplace approximation assumes the
posterior is Gaussian near its mode. Pathfinder fits a Gaussian along an
optimisation path. When the assumption holds, and for a latent Gaussian
model with enough data it usually does, the fit is fast and its
intervals are close to the exact ones. When the assumption fails, the
failure is predictable: a skewed posterior gets symmetrised, a heavy
tail gets clipped. You can see it coming from the model, and you can
check it by comparing against a Tier 1 fit. The promise is conditional,
and the condition is stated.

**Tier 3, Optimized.** A Tier 3 backend gives a point estimate and a
covariance from an optimisation objective with no general correctness
guarantee on the uncertainty. The mode is usually good. The spread is
often too small, the tails unreliable, the correlations approximate, and
the failure is typically silent. Generic variational inference sits
here. Tier 3 is optimisation, not sampling, and tulpa treats it as a
deliberate choice rather than a fallback, reachable only by asking for
it by name.

The ladder runs from a promise you can quote, through a promise with a
stated condition, to a tool with no promise on its uncertainty. Moving
up a tier costs computation and buys a stronger guarantee. The point of
the system is that the guarantee is never traded away without a record
of the trade.

The design follows four rules, and they are worth stating because they
explain why the tier shows up on every fit. First, a mode changes the
meaning of the output, not just its runtime: an interval from the
optimised tier does not mean what an interval from the exact tier means,
so the two must be distinguishable. Second, the mode is always visible
in the result. Third, there is no silent upgrading or downgrading
between tiers; if an exact fit fails, the call errors rather than
quietly substituting a structured approximation and handing back numbers
that look the same but promise less. Fourth, adding a backend slots it
into an existing tier and never invents a new kind of promise, so the
three guarantees above are the whole vocabulary. Tier membership for
each backend is derived from a single registry, which is why
[`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md)
and the field on a fit can never drift apart.

## How `mode = "auto"` chooses

The default mode is `"auto"`. Its contract is one sentence: use the most
reliable method that is expected to finish for this model. Two parts of
that sentence carry weight. “Most reliable” means it prefers Tier 1 over
Tier 2 when both are feasible. “Expected to finish” means it steps down
to Tier 2 when a Tier 1 sampler would be too slow to be practical. The
rule never reaches Tier 3. The optimisation tier is never selected on
your behalf, because its silent under-coverage is exactly the failure an
automatic default should not introduce.

The decision is deterministic and depends on the model, not on chance.
Two properties drive it: structure and size. A latent prior block goes
to nested Laplace, the designed Tier 2 hot path for latent Gaussian
structure. A spatial field branches by its kind, with a binomial areal
field handed to the exact component-wise Polya-Gamma Gibbs sampler
(Tier 1) and most other fields sent to nested-Laplace integration of the
spatial hyperparameter (Tier 2). An ordinary model carrying neither
spatial nor latent structure heads for a full sampler, unless the
dataset grows past tens of thousands of rows, where the Laplace path
takes over because a sampler would no longer finish quickly enough to
serve as a default.

Every fit records the reason. The `selection_reason` field is a short
string explaining the branch that was taken, and `backend` and
`inference_tier` report the result. Take a binomial areal model: twenty
regions on a ring, each adjacent to its two neighbours, with a latent
field that varies smoothly around the loop.

``` r

n <- 400L; K <- 20L
W <- matrix(0, K, K)
for (i in 1:K) { j <- if (i < K) i + 1L else 1L; W[i, j] <- W[j, i] <- 1 }
x      <- rnorm(n)
region <- factor(sample(1:K, n, replace = TRUE))
field  <- as.numeric(scale(sin(2 * pi * (1:K) / K)))[region]
ds <- data.frame(y = rbinom(n, 1, plogis(-0.2 + 0.7 * x + field)),
                 x = x, region = region)
```

Fitting with `mode = "auto"` lets the rule pick. For a binomial ICAR
field it selects the exact Polya-Gamma Gibbs sampler, a Tier 1 backend,
and says so.

``` r

fit_auto <- tulpa(y ~ x + spatial(region), data = ds, family = "binomial",
                  spatial = list(type = "icar", adjacency = W), mode = "auto")
summary(fit_auto)$inference[c("backend", "inference_tier", "selection_reason")]
#> $backend
#> [1] "gibbs"
#> 
#> $inference_tier
#> [1] 1
#> 
#> $selection_reason
#> [1] "icar spatial model (binomial Polya-Gamma Gibbs)"
```

Auto reached for the most reliable method, Tier 1, because for this
model class an exact sampler is both available and fast. A binomial
likelihood with an areal field admits the Polya-Gamma data augmentation,
which turns each conditional update into a Gaussian draw, and the field
components update one at a time. Those component-wise updates sidestep
the dimensionality that would slow a general gradient sampler on a field
of this size, so the exact route is also the practical one. The rule saw
a case where the strongest guarantee was affordable and took it. Now
change the situation to a large, plain Gaussian model where a full
sampler would be slow.

``` r

nL <- 60000L
xL <- rnorm(nL)
dL <- data.frame(y = 0.5 + 1.2 * xL + rnorm(nL, sd = 0.8), x = xL)
fit_big <- tulpa(y ~ x, data = dL, family = "gaussian", mode = "auto",
                 phi = 0.8^2)
summary(fit_big)$inference[c("backend", "inference_tier", "selection_reason")]
#> $backend
#> [1] "laplace"
#> 
#> $inference_tier
#> [1] 2
#> 
#> $selection_reason
#> [1] "large dataset (n=60,000)"
big_coef <- coef(fit_big)
```

Here auto stepped down to the Laplace path. The reason names the dataset
size: at sixty thousand rows the rule judges a full sampler too slow to
be the sensible default and takes the Tier 2 route instead, which for a
Gaussian likelihood is exact anyway. The estimates land on the truth.

``` r

big_coef
#> (Intercept)           x 
#>   0.5043101   1.2011652
```

Two models, two different branches, each recorded. The same rule that
picked an exact sampler for the small spatial model picked the
structured approximation for the large plain one, and in both cases the
choice traces to a property of the model you can name in advance. That
predictability is the whole point. You are never left guessing which
engine ran, and you can reason about what auto will do before you call
it. When you disagree with the choice, override it by passing a tier
(`"exact"` or `"structured"`) or a backend name directly, and the fit
records that you overrode it rather than papering over the change.

## The R-callable backends

A backend is the concrete algorithm a mode resolves to. The
[`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md)
map tags each one: `[R]` when `tulpa(mode = )` dispatches to it, and
`[C-ABI]` when only a model package that links against tulpa can reach
its C++ kernel. In this version every backend carries the `[R]` tag.
This section covers them.

### laplace (Tier 2)

The workhorse. `mode = "laplace"` finds the posterior mode and the
curvature there, then reports a Gaussian centred at the mode with that
curvature as its precision. For a Gaussian likelihood this is exact and
returns immediately. For other families it is the Gaussian approximation
to the posterior, accurate when the posterior is close to Gaussian.

``` r

set.seed(101)
g  <- factor(sample(1:12, n, replace = TRUE))
u  <- rnorm(12, sd = 0.6)
db <- data.frame(y = rbinom(n, 1, plogis(-0.3 + 1.0 * x + u[g])),
                 x = x, g = g)
fit_lap <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                 mode = "laplace", sigma_re = 0.6)
coef(fit_lap)
#> (Intercept)           x 
#>  -0.2562997   0.7999603
```

The Laplace fit is deterministic, carries no Monte Carlo error, and its
[`logLik()`](https://rdrr.io/r/stats/logLik.html) is the approximate log
marginal likelihood, the model evidence that
[`compare_models()`](https://gillescolling.com/tulpa/reference/compare_models.md)
uses. This is the first fit to run, every time, as the fast sanity check
and the comparison baseline.

### pathfinder (Tier 2)

Pathfinder runs a quasi-Newton optimiser toward the mode, fits a
Gaussian at the optimum from the inverse-Hessian estimate it accumulates
along the way, and returns draws from that Gaussian plus an ELBO score.
It sits in the same tier as Laplace: the output is a Gaussian
approximation, not exact samples. What it adds over a plain Laplace fit
is a set of draws and a diagnostic. The draws make it a drop-in where
downstream code expects samples, and the ELBO gauges how well the
Gaussian fits.

``` r

fit_pf <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                mode = "pathfinder", sigma_re = 0.6,
                control = list(n_draws = 450))
coef(fit_pf)
#> (Intercept)           x 
#>  -0.2313448   0.7959445
summary(fit_pf)$reliability$elbo
#> [1] -252.4946
```

Pathfinder fits three situations well: you want draws but not the cost
of full MCMC, you need a warm start for a sampler, or you want a quick
check on whether the Laplace Gaussian is reasonable.

### mala (Tier 1)

The Metropolis-adjusted Langevin algorithm is a gradient sampler. Each
step proposes a move along the gradient of the log posterior and accepts
or rejects it with a Metropolis step, which makes the chain
asymptotically correct. Each iteration runs cheaper than full
Hamiltonian Monte Carlo because no leapfrog trajectory needs
integrating, and mixing beats a random walk because the drift term
nudges proposals toward higher density. The step size adapts during
warmup toward an acceptance rate near 0.574.

``` r

fit_mala <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                  mode = "mala", sigma_re = 0.6,
                  control = list(n_iter = 2000, warmup = 500))
coef(fit_mala)
#> (Intercept)           x 
#>  -0.2523402   0.8204809
summary(fit_mala)$reliability$mean_accept
#> [1] 0.6613333
```

MALA earns its keep when you want exact posterior moments at moderate
dimension and the posterior is not so badly scaled that a single step
size struggles across all directions. The acceptance rate is the
diagnostic: far below the target means the chain needs a smaller step or
more warmup.

### imh_laplace (Tier 1)

Independence Metropolis-Hastings with a Laplace proposal is the cheapest
route to exact-tier draws when Laplace is almost right. It builds the
Laplace mode and precision once, then proposes from that Gaussian and
corrects with a Metropolis step. The proposal ignores the current state,
so the iterations are nearly free and the acceptance rate doubles as a
verdict on the Laplace approximation: high acceptance means the
posterior is close to the Gaussian, low acceptance means it is far and
Laplace was biased.

``` r

fit_imh <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                 mode = "imh_laplace", sigma_re = 0.6,
                 control = list(n_iter = 2000, warmup = 500))
coef(fit_imh)
#> (Intercept)           x 
#>  -0.2401248   0.8240074
summary(fit_imh)$reliability$mean_accept
#> [1] 0.562
```

The acceptance here is high, which says the Laplace fit was already
close. Two jobs suit `imh_laplace`: debiasing a Laplace fit at low
parameter dimension, and repeated-fit workflows such as cross-validation
where a full sampler’s startup cost would dominate.

### gibbs (Tier 1)

The Gibbs backend is the Polya-Gamma sampler for binomial and negative
binomial responses, including the binomial areal spatial models that
`mode = "auto"` selects it for. It samples the random-effect standard
deviation rather than conditioning on a fixed `sigma_re`, which is why
the spatial fit earlier reported a Gibbs backend. It returns posterior
draws, so the fixed effects come through
[`coef()`](https://rdrr.io/r/stats/coef.html) and the field and its
precision are named columns of the same draws matrix, which
[`posterior_sample()`](https://gillescolling.com/tulpa/reference/posterior_sample.md)
returns.

``` r

round(coef(fit_auto), 3)
#> (Intercept)           x 
#>      -0.170       0.626
draws_auto <- posterior_sample(fit_auto)
tail(colnames(draws_auto), 3)
#> [1] "phi_spatial[18]" "phi_spatial[19]" "phi_spatial[20]"
round(colMeans(draws_auto)[c("log_tau_spatial", "phi_spatial[1]")], 3)
#> log_tau_spatial  phi_spatial[1] 
#>           0.893           0.422
```

Gibbs is the right call when the family is conjugate-friendly under the
Polya-Gamma scheme and you want an exact fit that samples the variance
rather than fixing it. For a binomial areal field, auto takes this path
on its own.

### re_cov_nested and agq (Tier 2)

Two further Tier 2 backends serve narrower roles. `re_cov_nested`
integrates a random-effect covariance matrix rather than conditioning on
a fixed standard deviation. A random-slope term such as `(1 + x | g)`
has no scalar `sigma_re` to condition on, so when a slope term is
present the Laplace path redirects to this backend automatically and
integrates the covariance on an aligned tensor grid and a PC or LKJ
prior. You reach it not by name but by writing a slope term and fitting
at `mode = "laplace"`.

``` r

set.seed(20260531)
ng <- 60; ni <- 15
g   <- rep(seq_len(ng), each = ni)
xg  <- rnorm(ng * ni)
Sig <- matrix(c(0.9^2,            0.5 * 0.9 * 0.6,
                0.5 * 0.9 * 0.6,  0.6^2), 2)
b   <- matrix(rnorm(ng * 2), ng) %*% chol(Sig)
eta <- -0.2 + 0.7 * xg + b[g, 1] + b[g, 2] * xg
dsl <- data.frame(y = rbinom(ng * ni, 1, plogis(eta)),
                  x = xg, g = factor(g))

fit_rc <- tulpa(y ~ x + (1 + x | g), data = dsl,
                family = "binomial", mode = "laplace")
summary(fit_rc)$inference$backend
#> [1] "re_cov_nested"
rc_cov <- attr(VarCorr(fit_rc), "cov")$g
rc_k <- attr(diagnostics(fit_rc), "pareto_k")
#> Device: inference=cpu, sparse_cholesky=cpu, sparse_inverse_host_factor=cpu, sparse_selected_inverse=cpu
```

The slope term routed the fit to `re_cov_nested` without being named.
What comes back is the integrated covariance, not a point estimate of
one: a 2x2 matrix carrying the intercept and slope variances on its
diagonal and their covariance off it.
[`VarCorr()`](https://gillescolling.com/tulpa/reference/VarCorr.md)
reports the standard deviations and carries the matrix in its `cov`
attribute, one per random-effect term.

``` r

round(rc_cov, 3)
#>             (Intercept)     x
#> (Intercept)       0.997 0.251
#> x                 0.251 0.551
#> attr(,"correlation")
#>             (Intercept)        x
#> (Intercept)    1.000000 0.339117
#> x              0.339117 1.000000
```

Integrating the covariance through a Gaussian grid over the
hyperparameters means the fit carries a Pareto-k-hat accuracy
diagnostic, the nested-approximation counterpart to the Rhat a sampler
reports.

``` r

round(rc_k, 2)
#> [1] 0.01
```

Here k-hat sits below the 0.7 threshold, so the Gaussian grid fits the
covariance posterior well and the integrated matrix can be trusted. With
smaller groups or sparser binary data that posterior turns skewed and
k-hat climbs past 0.7 – not a defect but the signal to escalate to the
exact debias, `control = list(re_cov = "gibbs")`, which replaces the
deterministic integration with a Metropolis-within-Gibbs sweep and a
conjugate inverse-Wishart draw for the covariance.

The adaptive Gauss-Hermite quadrature backend, `agq`, integrates a
random-intercept variance by quadrature and is callable through its
fitter
[`agq_fit()`](https://gillescolling.com/tulpa/reference/agq_fit.md) for
the single-grouping case rather than through
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md).

### ep (Tier 2)

Expectation Propagation approximates the posterior of a fixed-effect GLM
by a Gaussian whose per-observation sites match the moments of the
tilted distribution, rather than the mode curvature Laplace uses. It is
exact when the likelihood is Gaussian and is typically more accurate
than Laplace on a skewed GLM likelihood. EP fits fixed effects only (no
random-effect, spatial, or latent structure); reach it with
`mode = "ep"` or call
[`tulpa_ep()`](https://gillescolling.com/tulpa/reference/tulpa_ep.md)
directly.

``` r

fit_ep <- tulpa(y ~ x, data = d, family = "binomial", mode = "ep")
coef(fit_ep)
```

The R-callable backends span both exact tiers and the structured tier.
The next section puts three of them on the same model so the trade
between cost and guarantee is visible in numbers.

## Cost versus guarantee

The clearest way to see what a tier buys is to fit one model several
ways and lay the results side by side. Take the binomial
random-intercept model from above and fit it at Laplace, MALA, and
Pathfinder, timing each with
[`system.time()`](https://rdrr.io/r/base/system.time.html).

``` r

t_lap  <- system.time(
  f_lap  <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                  mode = "laplace", sigma_re = 0.6))[["elapsed"]]
t_mala <- system.time(
  f_mala <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                  mode = "mala", sigma_re = 0.6,
                  control = list(n_iter = 2000, warmup = 500)))[["elapsed"]]
t_pf   <- system.time(
  f_pf   <- tulpa(y ~ x + (1 | g), data = db, family = "binomial",
                  mode = "pathfinder", sigma_re = 0.6,
                  control = list(n_draws = 450)))[["elapsed"]]
```

Collect the slope estimate, its standard error, the tier, and the
elapsed time into one table.

``` r

slope_se <- function(f) coef(summary(f))["x", "std.error"]
data.frame(
  backend  = vapply(list(f_lap, f_mala, f_pf),
                    function(f) summary(f)$inference$backend, character(1)),
  tier     = vapply(list(f_lap, f_mala, f_pf),
                    function(f) summary(f)$inference$inference_tier,
                    numeric(1)),
  slope    = round(c(coef(f_lap)["x"], coef(f_mala)["x"],
                     coef(f_pf)["x"]), 3),
  slope_se = round(c(slope_se(f_lap), slope_se(f_mala),
                     slope_se(f_pf)), 3),
  seconds  = round(c(t_lap, t_mala, t_pf), 3)
)
#>      backend tier slope slope_se seconds
#> 1    laplace    2 0.800    0.128    0.03
#> 2       mala    1 0.834    0.132    0.47
#> 3 pathfinder    2 0.808    0.124    0.04
```

Three patterns sit in this table. The slope estimates agree across all
three backends to within their standard errors. That is expected: the
posterior mean is the easy quantity, and every method finds it. The
standard errors agree too, because for this model the posterior is
near-Gaussian and the Tier 2 approximation is accurate. That agreement
is the signal that Laplace was safe here, confirmed independently by the
high IMH acceptance earlier. Timing is where the methods part ways. The
deterministic Laplace fit returns fastest. Pathfinder costs an
optimisation plus a draw step. MALA pays for its full chain of gradient
evaluations, and that cost is the visible price of the exact guarantee.

The same comparison as a figure: each backend’s 95% interval for the
slope against the value it was simulated at, next to the elapsed time of
each fit.

``` r

fits  <- list(laplace = f_lap, mala = f_mala, pathfinder = f_pf)
ci    <- t(vapply(fits, function(f) confint(f)["x", ], numeric(2)))
est   <- vapply(fits, function(f) coef(f)[["x"]], numeric(1))
secs  <- c(t_lap, t_mala, t_pf)
op <- par(mfrow = c(1, 2), mar = c(4, 7, 1, 1))
plot(est, seq_along(fits), xlim = range(ci, 1.0), ylim = c(0.5, 3.5),
     pch = 19, yaxt = "n", xlab = "slope", ylab = "")
segments(ci[, 1], seq_along(fits), ci[, 2], seq_along(fits), lwd = 2)
axis(2, at = seq_along(fits), labels = names(fits), las = 1)
abline(v = 1.0, col = "darkorange", lwd = 2)
barplot(secs, names.arg = names(fits), horiz = TRUE, las = 1,
        col = adjustcolor("steelblue", 0.6), border = NA, xlab = "seconds")
```

![Left: 95% credible intervals for the slope from the Laplace, MALA and
Pathfinder fits, with a vertical line at the simulated slope of 1.
Right: elapsed seconds for each of the three fits as horizontal
bars.](inference-modes_files/figure-html/timing-plot-1.png)

``` r

par(op)
```

All three intervals cover the simulated slope (orange line) and overlap
almost entirely, so the backends agree on the width as well as the
centre. The right panel is where they differ: the bar lengths are the
price of each backend on this model, with the MALA chain the longest.

Read the table as a guarantee you bought, not effort you wasted. The
sampler purchased a promise this model did not need and another model
would. The agreement you see is itself the product of a near-Gaussian
posterior. Push the model toward a skewed or heavy-tailed posterior, by
shrinking the data to a few dozen rows, moving to a sparse binomial with
most outcomes zero, or adding a poorly identified variance component,
and the Tier 2 standard error would start to drift away from the Tier 1
one. The samplers would track the true posterior spread through that
drift, while the Gaussian approximation would keep reporting the
symmetric interval its assumption forces on it. That is the moment the
price of the sampler turns into a reason to pay it.

Laplace and Pathfinder do not report the same quantity under
[`logLik()`](https://rdrr.io/r/stats/logLik.html): the Laplace tier
gives a log marginal likelihood and Pathfinder a mean log posterior.
Their values are therefore not a model comparison, and
[`compare_models()`](https://gillescolling.com/tulpa/reference/compare_models.md)
refuses to rank quantities on different scales.

The [`glance()`](https://generics.r-lib.org/reference/glance.html)
accessor surfaces the per-fit diagnostics that matter for the sampler
tiers: the number of post-warmup draws, the acceptance rate, and the
divergence count.

``` r

glance(f_mala)[c("n_samples", "mean_accept", "n_divergent")]
#>   n_samples mean_accept n_divergent
#> 1      1500   0.6033333          NA
```

An acceptance rate inside the healthy band says the MALA chain mixed
well, which is the prerequisite for trusting its intervals.
`n_divergent` is `NA` because the MALA fit records no divergence count.
Without that check, a Tier 1 fit is only nominally exact: a stuck chain
reports a posterior it never explored.

## Choosing a mode

The tier system gives a default worth following and a small set of rules
for when to depart from it.

- **Start at `mode = "laplace"`.** The fit is deterministic, carries no
  Monte Carlo error, and returns in well under a second on the models in
  this vignette and in a fraction of a second per thousand rows on much
  larger ones. Use it for the first fit and for model comparison by
  marginal likelihood, and keep it as the baseline even when you intend
  to finish with a sampler.

- **Check Laplace before you trust its intervals.** The cheapest check
  is `mode = "imh_laplace"` on the same model: a high acceptance rate,
  above roughly 0.5, says the posterior is close to the Laplace Gaussian
  and the intervals are safe. An acceptance rate below about 0.1 says
  the posterior is far from Gaussian and the Laplace intervals are
  biased. The fit earlier accepted at a high rate, which is a clean
  pass.

- **Move to `mode = "mala"` for exact moments at moderate dimension.**
  When the posterior is visibly non-Gaussian, when imh_laplace
  acceptance is low, or when you simply need intervals you can quote
  without the Gaussian caveat, the gradient sampler is the next step.
  Budget a few thousand iterations with warmup at a third to a half of
  them, and watch the acceptance rate settle near 0.574.

- **Use `mode = "pathfinder"` when you want draws cheaply.** It costs
  more than Laplace and far less than MALA, returns a sample you can
  feed to downstream code, flags a poor Gaussian fit through its ELBO,
  and doubles as a warm start for a sampler.

- **Let `mode = "auto"` choose for structured models.** For a latent
  block or a spatial field, auto routes to the designed path: nested
  Laplace for latent and most spatial fields, exact Polya-Gamma Gibbs
  for binomial areal models, and the Laplace path for very large plain
  models past tens of thousands of rows. Read `selection_reason` to
  confirm the branch. On a small plain model with no spatial or latent
  structure auto defaults to the MALA gradient sampler (Tier 1); name
  `mode = "laplace"` instead when you want the fast deterministic fit.

- **Treat `mode = "optimized"` as a deliberate exception.** Tier 3 is
  opt-in because its uncertainty is unreliable and its failures are
  silent. It fits a narrow case: a fast point estimate when you have an
  independent handle on the uncertainty. Keep it off the default path,
  and off any interval you intend to report.

The thread through all of it is that the tier is visible and the choice
is recorded, so you are never reasoning about uncertainty you cannot
account for. Read `$backend` and `$inference_tier` off any fit to see
what ran and what its intervals promise, then read `$selection_reason`
to see why that backend was chosen; when the promise on a fit is not the
one your analysis needs, move up a tier and pay for the stronger
guarantee on purpose.

## See also

- [`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md)
  prints the full tier and backend map, with each backend’s entry point
  tagged.

- The Get started article covers the fitting workflow.

- The [`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md)
  vignette runs the same tier ladder on a user-defined latent block,
  from nested Laplace through exact sampling.

- [`?mala`](https://gillescolling.com/tulpa/reference/mala.md),
  [`?pathfinder`](https://gillescolling.com/tulpa/reference/pathfinder.md),
  [`?imh_laplace`](https://gillescolling.com/tulpa/reference/imh_laplace.md)
  for the low-level sampler interfaces that drive a `log_posterior`
  closure directly.
