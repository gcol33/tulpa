# Temporal models

Installation is covered in [Get
started](https://gillescolling.com/tulpa/articles/tulpa.md).

``` r

library(tulpa)
```

## Why a temporal field

Many datasets carry a clock. Counts of a species are taken year after
year, disease cases arrive month by month, a sensor logs a reading every
hour. The quantity you care about is usually a covariate effect: does
abundance rise with temperature, does risk fall with vaccination
coverage. The clock sits in the background, and the background moves.

When the background moves smoothly and you ignore it, the covariate pays
for the omission. Suppose abundance drifts upward over a decade for
reasons you never measured, and your covariate also happens to trend
upward over the same decade. A model with no time term will read the
shared drift as covariate signal and report a slope that is too steep.
The trend and the covariate are confounded through time. This is the
temporal twin of spatial confounding, and the fix has the same shape:
give the model a flexible function of time, let it soak up the smooth
background, and read the covariate effect off what remains.

The confounding has a mechanism worth stating plainly. A regression
slope is the covariation of the response and the covariate divided by
the variance of the covariate. If both response and covariate share a
slow drift, part of that covariation comes from the drift rather than
from any direct link between them. The slope cannot tell the two sources
apart on its own. A flexible time term gives it a way to: anything that
varies smoothly across time can be carried by the curve, so the slope is
left to explain only the part of the covariate that wiggles faster than
the background can follow. The price is that a covariate which is itself
very smooth in time becomes hard to disentangle, and its interval widens
to admit the doubt. That widening is honest. A model with no time term
would have reported a narrow interval around the wrong value.

The choice of how flexible to make the time term is the modelling
decision. Too stiff and the curve cannot absorb the background, leaving
the bias in the slope. Too loose and it chases noise, stealing signal
that belonged to the covariate. A random walk handles this by learning
its own flexibility from the data through a single smoothing parameter,
rather than asking you to pick the number of knots or the bandwidth by
hand. The data decide how much the trend is allowed to bend.

tulpa offers that flexible function as a first-order random walk. You
declare it once, hand it to
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) through
the `temporal=` argument, and the engine threads it through the same
nested-Laplace machinery that integrates a spatial field. The covariate
slope comes back with a marginalized standard error, the trend itself
can be pulled out time point by time point, and the smoothing strength
is summarised by a single hyperparameter. This vignette walks the full
path: write down the model, simulate a known trend, fit, check the
recovery, read the uncertainty honestly, predict, and compare against a
model with no time term.

A note on scope before we start. The front-door route through
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) carries
the first- and second-order random walks and the autoregressive process,
[`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md),
[`temporal_rw2()`](https://gillescolling.com/tulpa/reference/temporal_rw2.md),
and
[`temporal_ar1()`](https://gillescolling.com/tulpa/reference/temporal_ar1.md).
A panel (per-group) trend runs through the same door, and a temporal
field can sit beside an areal (ICAR, BYM2, CAR) or a continuous (GP,
NNGP, HSGP) spatial field. Pairing a panel trend with a spatial field,
or a temporal field with an SPDE spatial field, raises a clean error and
points you at the direct fitters. The main example below uses
[`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md);
the closing section runs the others.

## The model

Write the linear predictor for observation $`i`$ as

``` math
\eta_i \;=\; \beta_0 + x_i^\top \beta + \phi_{t(i)},
```

where $`t(i)`$ is the time index of observation $`i`$ and
$`\phi = (\phi_1, \dots,
\phi_T)`$ is a vector of one effect per time point. The covariate part
$`\beta_0 +
x_i^\top \beta`$ is the fixed-effect part of a generalized linear model.
The new piece is $`\phi`$, and the model is its prior.

The prior on $`\phi`$ encodes a belief about time: nearby time points
are alike. Rather than impose a parametric shape such as a line or a
polynomial, a random walk imposes only local smoothness and lets the
global shape emerge. This is why it suits a background you cannot name.
The claim is modest: the trend does not jump, and beyond that it can
take whatever shape the data support, quadratic or sinusoidal or
neither.

A first-order random walk says that consecutive time points should be
close. Formally, the increments are independent and Gaussian,

``` math
\phi_t - \phi_{t-1} \;\sim\; \mathcal{N}\!\left(0,\; \tau^{-1}\right),
\qquad t = 2, \dots, T,
```

with precision $`\tau`$. Large $`\tau`$ pins neighbouring time points
together and forces a nearly flat trend; small $`\tau`$ lets the walk
wander. The joint prior on $`\phi`$ is a Gaussian Markov random field
with precision matrix $`Q(\tau) =
\tau R`$, where $`R`$ is the structure matrix

``` math
R_{tt} =
\begin{cases}
1 & t \in \{1, T\} \\
2 & 1 < t < T,
\end{cases}
\qquad
R_{t,\,t-1} = R_{t-1,\,t} = -1,
```

and all other entries zero. Reading $`R`$ row by row reveals what it is:
the penalty on $`\phi_t`$ ties it to its two chain neighbours, exactly
the intrinsic conditional-autoregressive (ICAR) penalty you would write
for a spatial field on a graph whose graph happens to be a line. An RW1
is an ICAR on a chain. That identity is what lets tulpa reuse one
integration path for both: the chain adjacency (time $`t`$ neighbours
$`t-1`$ and $`t+1`$) produces the precision above, and the
nested-Laplace driver integrates it.

The conditional form of the prior makes the smoothing concrete.
Conditional on its neighbours, an interior time point has mean equal to
the average of the two adjacent points,

``` math
\mathbb{E}\!\left[\phi_t \mid \phi_{-t}\right]
= \tfrac{1}{2}\left(\phi_{t-1} + \phi_{t+1}\right),
\qquad
\mathrm{Var}\!\left[\phi_t \mid \phi_{-t}\right]
= \tfrac{1}{2}\,\tau^{-1}.
```

Each point is pulled toward the midpoint of its neighbours, and the
strength of the pull is set by $`\tau`$. This is the same conditional
structure an ICAR field imposes on a spatial graph, with two neighbours
instead of however many a map region happens to have. The endpoints,
having one neighbour each, are pulled toward that single neighbour with
twice the conditional variance, which is why the corner entries of $`R`$
are $`1`$ rather than $`2`$.

Why an intrinsic prior rather than a proper one. The random walk fixes
how the trend changes, not where it sits, and that is exactly the
property you want from a confounding sponge: the field should be free to
take whatever level the data imply without competing with the covariates
for it. The cost is the rank deficiency, handled below by a constraint.
The benefit is that the prior says nothing about the absolute level of
the trend, only its shape, which is the honest position when the
background is something you never measured.

The matrix $`R`$ has rank $`T - 1`$. The walk fixes increments, not
levels, so the whole trend can slide up or down by a constant without
changing any increment. That constant is the unidentified direction, and
it collides with the intercept $`\beta_0`$. tulpa resolves it with a
hard sum-to-zero constraint on $`\phi`$, so the intercept carries the
overall level, a point we return to when reading the intercept.

One switch changes the geometry. With `cyclic = TRUE` the chain closes
into a ring, so time $`T`$ becomes a neighbour of time $`1`$ and the
increment $`\phi_1 -
\phi_T`$ joins the prior. A ring is the right structure for
phase-wrapped data where the last bin really does sit next to the first:
month of year, hour of day, compass bearing. The default is the open
chain, which suits a calendar year sequence where 2010 and 2030 are not
neighbours.

The difference shows up at the boundary. On an open chain the endpoints
are weakly tied, each to a single neighbour, so the trend can swing
freely at the ends where the data are thinnest. On a ring every point
has two neighbours, the seam included, so a December estimate borrows
strength from January and the trend joins up without a discontinuity at
the wrap. For seasonal data fitted on an open chain, a spurious jump
between the last and first bin is a common artefact; the ring removes it
by construction. The rank deficiency stays at one in both cases, so the
same single constraint identifies the level either way.

## Simulating data

To check that the fit recovers what it should, simulate with a trend you
choose. Lay down $`T = 30`$ time points and a smooth seasonal-looking
trend, a single sine wave centred at zero so it does not fight the
intercept.

``` r

T_pts <- 30L
trend <- as.numeric(scale(sin(2 * pi * seq_len(T_pts) / T_pts)))
```

Scaling to mean zero and unit variance keeps the trend on a comparable
footing with the covariate effect, so neither dwarfs the other in the
linear predictor. Now draw $`n = 900`$ observations, assign each to a
time point, give each a covariate $`x`$, and build a binary response.
The true intercept is $`-0.2`$, the true slope is $`0.9`$, and each
observation picks up the trend value at its time point.

``` r

set.seed(42)
n     <- 900L
time  <- sample(seq_len(T_pts), n, replace = TRUE)
x     <- rnorm(n)
eta   <- -0.2 + 0.9 * x + trend[time]
y     <- rbinom(n, 1, plogis(eta))
df    <- data.frame(y = y, x = x, time = time)
```

The `time` column holds integer time indices, but any orderable variable
works. `validate_temporal()` sorts the unique values and maps them to a
chain in that order, so calendar years, dates, or ordered factor levels
all land on the same $`1, \dots, T`$ index internally. The trend enters
every observation that shares a time point, which is what gives the
random walk enough replication per node to be informed.

A few details in the setup are deliberate. The trend is centred, so it
carries shape but no level, which keeps it from quarrelling with the
intercept and mirrors the sum-to-zero constraint the model will apply.
The covariate is drawn independently of time here, so this simulation
tests recovery rather than confounding correction; the trend and the
slope describe genuinely separate features of the data and a good fit
should return both. The thirty time points with nine hundred
observations leave each time point about thirty observations on average,
comfortably enough to inform each $`\phi_t`$ and the smoothing precision
above them. If you wanted to study confounding directly, you would make
$`x`$ correlate with `trend[time]` and watch the no-trend slope inflate
while the temporal model holds near $`0.9`$.

The single sine wave is a convenient truth because it is smooth,
bounded, and has no preferred level, so the centred trend the model
recovers should overlay it cleanly. The walk knows nothing of sine
waves; it learns only that neighbours are close, and the sine wave is a
fair test of whether that local smoothness is enough to reconstruct a
global shape from noisy binary data.

## Fitting

Declare the temporal structure with
[`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md),
naming the time column, and pass the spec through `temporal=`. The spec
carries the time variable itself, the same way a continuous spatial spec
carries its coordinates, so there is no `temporal(col)` term in the
formula.

``` r

tspec <- temporal_rw1("time")
fit <- tulpa(y ~ x, data = df, family = "binomial",
             temporal = tspec, mode = "auto")
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/3 cells (33%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
coef(fit)
#> (Intercept)           x 
#>  -0.2169427   0.9040319
```

The slope lands near the true $`0.9`$, and the intercept near the true
$`-0.2`$, the level the sum-to-zero constraint leaves to it, covered
below. How was the fit routed?

``` r

summary(fit)$inference[c("backend", "inference_tier", "selection_reason")]
#> $backend
#> [1] "nested_laplace"
#> 
#> $inference_tier
#> [1] 2
#> 
#> $selection_reason
#> [1] "temporal rw1 field; nested-Laplace integration"
```

`mode = "auto"` recognised the temporal field, turned the RW1 into its
chain ICAR block, and sent it to the nested-Laplace backend (Tier 2).
That backend puts a grid over the smoothing precision $`\tau`$, runs an
inner Laplace fit at each grid point, and integrates over the grid. The
conditional `mode = "laplace"` path is not wired for temporal fields
yet, so every temporal selection routes to the nested integrator.

The two-layer structure is worth picturing. The inner layer is an
ordinary Laplace fit: hold $`\tau`$ fixed, find the mode of the fixed
effects and the trend together, and read the curvature there. The outer
layer treats $`\tau`$ as the unknown it is, places a grid of candidate
values across a sensible range, runs the inner fit at each, and weights
the results by how well each $`\tau`$ explains the data. Nothing is
fixed at a single best smoothness. The reported slope and its
uncertainty are an average across the grid, so a fit that is genuinely
unsure how smooth the trend should be will say so through a wider slope
interval rather than a falsely confident one.
[`summary()`](https://rdrr.io/r/base/summary.html) gives the
fixed-effect table with marginalized standard errors and credible
bounds.

``` r

summary(fit)
#> tulpa fit  (nested_laplace, tier 2) 
#> Call: tulpa(formula = y ~ x, data = df, family = "binomial", mode = "auto", temporal = tspec)
#>   inference mode: structured 
#>   selected because: temporal rw1 field; nested-Laplace integration 
#>   family: binomial 
#>   n_obs: 900 
#> 
#> Fixed effects:
#>             estimate std.error   2.5 %   97.5 %
#> (Intercept)  -0.2169   0.07855 -0.3711 -0.06318
#> x             0.9040   0.08896  0.7326  1.08133
#>   interval read: skew_map_cell 
#>   interval declined: skew_correct: gamma_3 is retained at the MAP cell only, so the mixture components carry no per-cell skew to compose; the coefficients it declines keep the read they would have had 
#> 
#> Hyperparameters:
#>  parameter mean  sd median ci_lo ci_hi
#>     b1.tau  Inf Inf  7.362 2.933 18.79
#> 
#> Fixed-effect prior: normal(0, 2.5)
#> 
#> Reliability (iid draws):
#>   outer pareto_k -1.462 (good); grid ESS 5.929 of 13 cells; inner skew 0.06985 (good)
#>   verdict: reliable (both layers good)
```

[`confint()`](https://rdrr.io/r/stats/confint.html) returns the same
bounds as a matrix.

``` r

confint(fit)
#>                  2.5 %     97.5 %
#> (Intercept) -0.3710752 -0.0631805
#> x            0.7326225  1.0813267
#> attr(,"skew_applied")
#> (Intercept)           x 
#>        TRUE        TRUE 
#> attr(,"interval_source")
#> [1] "skew_map_cell"
#> attr(,"interval_declined")
#> [1] "skew_correct: gamma_3 is retained at the MAP cell only, so the mixture components carry no per-cell skew to compose; the coefficients it declines keep the read they would have had"
#> attr(,"retained_mass")
#> [1] 1
```

### Extracting the temporal trend

The fixed-effect accessors report $`\beta`$, but the trend $`\phi`$ is
the reason you added the field.
[`tulpa_outer_grid()`](https://gillescolling.com/tulpa/reference/tulpa_outer_grid.md)
returns a nested fit’s grid: the per-grid posterior modes in `modes`, a
matrix with one row per grid point and one column per latent coordinate,
ordered as `[fixed effects, field]`, and the normalized grid `weights`.
The grid-marginalized value of the field at time $`u`$ is the
weight-averaged mode in the column for that time point.

``` r

g       <- tulpa_outer_grid(fit)
nf      <- g$n_fixed
phi_hat <- colSums(g$weights * g$modes)[nf + seq_len(T_pts)]
round(head(phi_hat), 3)
#> [1] 0.238 0.603 0.823 0.976 1.264 1.380
```

The offset `nf + u` skips the `nf` fixed-effect columns and lands on the
field column for time $`u`$. The weighted sum integrates over the
smoothing precision rather than fixing it at a point, which is the whole
reason for the grid. This recipe is identical for a spatial field; only
the meaning of the index changes.

The column ordering is the key to reading `modes`. Each row is one grid
point’s joint posterior mode for the latent vector, laid out as the
fixed effects first and the field after, so column `nf + u` is always
time point $`u`$ regardless of how many grid points the integrator
chose. Averaging down the rows with the grid weights collapses the
smoothing uncertainty into a single trend value per time point. If you
wanted a credible band on the trend rather than a point, you would carry
the per-grid curvature for the field columns through the same law of
total variance the fixed effects use, combining within-grid variance and
between-grid spread; the point estimate above is enough for the recovery
check this vignette runs.

## Checking the fit

A recovery check plots the estimated trend against the truth. Because
the random walk is identified only up to an additive constant, centre
both before comparing.

``` r

plot(seq_len(T_pts), trend - mean(trend), type = "l", lwd = 2,
     xlab = "time point", ylab = "centred temporal effect")
lines(seq_len(T_pts), phi_hat - mean(phi_hat), col = "darkorange", lwd = 2)
legend("topright", c("truth", "estimate"),
       col = c("black", "darkorange"), lwd = 2, bty = "n")
```

![Estimated RW1 trend across time points overlaid on the true simulated
trend](temporal-models_files/figure-html/trend-plot-1.png)

The estimate tracks the sine wave it was built from, smoothed a touch
where the prior pulls neighbours together. The correlation between the
two confirms it.

``` r

round(cor(phi_hat, trend), 3)
#> [1] 0.971
```

The smoothing precision $`\tau`$ controls how tightly the walk hugs a
straight line, and [`summary()`](https://rdrr.io/r/base/summary.html)
reports its posterior in the `hyperparameters` table: the posterior
median of the field’s hyperparameter, with `ci_lo` and `ci_hi` bounding
it. The table’s `mean` column reads `Inf` for a precision: the default
prior is exponential in the field’s standard deviation, which leaves the
precision a tail of $`\tau^{-3/2}`$ and no posterior mean.

``` r

summary(fit)$hyperparameters[, c("parameter", "median", "ci_lo", "ci_hi")]
#>   parameter median    ci_lo    ci_hi
#> 1    b1.tau 7.3616 2.932906 18.78675
```

A larger $`\tau`$ means a stiffer walk. Here the interval excludes the
very large values that would flatten the trend to a line, so the data
have spoken for some curvature, consistent with the sine wave
underneath.

Reading the precision interval is a useful diagnostic in its own right.
If the posterior for $`\tau`$ piled up against the upper edge of the
grid, that would say the data prefer a trend so smooth it is nearly
flat, a hint that the field is absorbing little and might be dropped. If
it piled against the lower edge, the trend would be straining to wiggle
as much as the grid allows, a hint that the prior is too restrictive or
that something faster than a smooth trend is at work. An interval
comfortably inside the grid, as here, says the smoothing strength is
identified and the trend is doing real work without overfitting. The
grid bounds themselves come from the spec, so a precision pinned at an
edge is also a cue to widen them and refit.

## Interpreting the fit

Two points deserve care when reading the table.

First, the standard error on the slope is marginalized. The nested
driver does not report the slope uncertainty at a single best $`\tau`$;
it folds the per-grid fixed-effect covariances together through the law
of total variance, so the interval already accounts for not knowing the
smoothing strength exactly.
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) keeps
the per-grid Hessians for this purpose. The practical reading is that
the slope interval is honest about the trend being estimated rather than
known.

The law of total variance is the right tool because the slope
uncertainty has two sources. Within any single grid point the inner
Laplace fit gives a covariance for the fixed effects, the curvature of
the log-posterior at that $`\tau`$. Across grid points the slope
estimate itself moves, because a stiffer or looser trend leaves a
slightly different residual for the covariate to explain. The total
variance adds two pieces: the average of the within-grid covariances,
plus the spread of the per-grid estimates. Both the conditional
uncertainty and the smoothing uncertainty land in one interval. A naive
fit that picked the single best $`\tau`$ and reported its covariance
would capture only the first term and understate the interval, sometimes
badly when the trend is hard to pin down. The coverage of the
marginalized interval is tested at its nominal rate, so the ninety-five
percent bounds mean what they say.

Second, the intercept. The random walk constrains increments, so on its
own it says nothing about the level of the trend, and $`\beta_0`$ and
$`\bar\phi`$ could trade a constant without changing the linear
predictor. The sum-to-zero constraint removes that direction:
$`\bar\phi`$ is held at zero, so the intercept is the overall level and
the trend carries only the departures from it. The data inform that
level directly, and its standard error is of the size a model with the
trend as fixed effects under sum-to-zero contrasts would give.

``` r

coef(summary(fit))["(Intercept)", c("estimate", "std.error")]
#>               estimate  std.error
#> (Intercept) -0.2169427 0.07854602
```

What the intercept means does depend on the constraint. It is the level
at the average of the time points, not the level at any one of them, and
a model that centred the trend differently (on its first time point,
say) would report a different intercept with the same slopes.
Differences in the trend between two time points do not depend on that
choice either, since the shared level cancels.

## Prediction

[`predict()`](https://rdrr.io/r/stats/predict.html) gives the
fixed-effect prediction at new covariate values, with the field held at
its population average. On the link scale the band carries the
intercept’s uncertainty as well as the slope’s.

``` r

nd <- data.frame(x = seq(-2, 2, length.out = 50))
pr <- predict(fit, newdata = nd, type = "link", se.fit = TRUE,
              include_field = FALSE)
round(head(pr, 2), 3)
#>      fit se.fit  lower  upper
#> 1 -2.025  0.199 -2.414 -1.636
#> 2 -1.951  0.192 -2.327 -1.575
```

To show how the prediction *changes* with $`x`$, plot the link-scale
prediction centred at its own mean.

``` r

ctr <- pr$fit - mean(pr$fit)
plot(nd$x, ctr, type = "l", lwd = 2,
     xlab = "x", ylab = "centred linear predictor")
band <- (pr$upper - pr$lower) / 2
polygon(c(nd$x, rev(nd$x)),
        c(ctr - band, rev(ctr + band)),
        col = adjustcolor("steelblue", 0.25), border = NA)
lines(nd$x, ctr, lwd = 2)
```

![Centred link-scale prediction across x with the covariate slope and
its credible band](temporal-models_files/figure-html/predict-plot-1.png)

The band drawn is the half-width of the raw interval, so it still
includes the intercept’s share; the contrast between two covariate
values depends on the slope alone.

[`predict()`](https://rdrr.io/r/stats/predict.html) holds the temporal
field at its population average. What you see is the covariate effect
with the trend marginalised out, not a forecast at a particular time.

### Forecasting

A prediction at a particular time, past the last one included, comes
from the fit itself. Append rows with an `NA` response at the times and
covariate values you want: the nested-Laplace fit leaves their
likelihood term out and still forms their linear predictor, and
[`posterior_linpred()`](https://gillescolling.com/tulpa/reference/posterior_linpred.md)
summarises it. The rows below sit at the last observed time and the
three after it, at $`x = 0`$.

``` r

h      <- 0:3
df_fc  <- rbind(df, data.frame(y = NA, x = 0, time = T_pts + h))
fit_fc <- tulpa(y ~ x, data = df_fc, family = "binomial",
                temporal = tspec, mode = "auto")
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/3 cells (33%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
fc <- tail(posterior_linpred(fit_fc, summary = TRUE), length(h))
data.frame(time = T_pts + h,
           round(fc[, c("estimate", "sd", "conf.low", "conf.high")], 3),
           row.names = NULL)
#>   time estimate    sd conf.low conf.high
#> 1   30   -0.418 0.324   -1.042     0.230
#> 2   31   -0.417 0.507   -1.390     0.615
#> 3   32   -0.417 0.639   -1.651     0.887
#> 4   33   -0.417 0.748   -1.869     1.109
```

At time 30 the row reads the fitted level of the walk; its interval
contains the simulated linear predictor at that time, $`-0.2`$. Past it
the RW1 carries that level forward unchanged, and the standard deviation
grows with each step of the horizon, from 0.32 at time 30 to 0.75 three
steps later. Only the nested-Laplace path masks a row with no response;
another backend refuses an `NA` response by name.

## Comparing against no temporal field

Does the trend earn its place? Fit the same model without a time term
and compare evidence. On a Laplace-tier fit
[`logLik()`](https://rdrr.io/r/stats/logLik.html) returns the
approximate log marginal likelihood, and with no hyperparameter left to
integrate that is already the model evidence.

``` r

m_nt <- tulpa(y ~ x, data = df, family = "binomial", mode = "laplace")
as.numeric(logLik(m_nt))
#> [1] -569.1084
```

A nested fit integrates over a grid of $`\tau`$, so its log marginal
likelihood (`tulpa_outer_grid(fit)$log_marginal`) is a vector with one
entry per grid point. Each point also stands for a cell of the grid, and
the cell’s prior mass is part of the integral, so the evidence is the
log of the mass-weighted sum over the cells rather than of the plain
sum. [`logLik()`](https://rdrr.io/r/stats/logLik.html) returns it, and
since both fits now report a log evidence,
[`compare_models()`](https://gillescolling.com/tulpa/reference/compare_models.md)
ranks them on it directly.

``` r

compare_models(no_temporal = m_nt, temporal = fit, criterion = "loglik")
#>         model n_params    logLik     quantity conditioned_on
#> 1 no_temporal        2 -569.1084 log_evidence               
#> 2    temporal        2 -508.2127 log_evidence
```

The temporal model carries substantially higher evidence, matching the
fact that a trend really was in the data.

A word on what this comparison settles. The marginal likelihood already
integrates over the walk and its smoothing precision, so it charges the
temporal model for the extra flexibility it brought, and a higher value
therefore means the trend paid for itself once that charge was levied.
The gain in fit outweighed the added complexity. That is the property
that makes the marginal likelihood the right yardstick for nested
specifications, where one model is the other with a structural piece
added. The raw maximised likelihood cannot do this job, since it always
rises with more parameters and would crown the temporal model even when
the curve was only chasing noise. Predictive scores such as WAIC and LOO
answer a related but separate question about out-of-sample accuracy. The
engine computes them from each fit’s pointwise log-likelihood, read off
its linear predictor with the temporal field included:

``` r

compare_models(no_temporal = m_nt, temporal = fit, criterion = "waic")
#>         model      elpd  se_elpd     p_eff        ic     delta  se_diff
#> 2    temporal -497.4293 14.10387 13.397444  994.8585   0.00000       NA
#> 1 no_temporal -564.0802 10.14962  1.968577 1128.1605 -66.65098 10.95924
#>      weight
#> 2 1.000e+00
#> 1 1.132e-29
```

## A second family

The same call shape works for a Gaussian response; only `family` and the
dispersion `phi` change. Reuse the trend and slope, swap the binary draw
for a Gaussian one.

``` r

set.seed(7)
yg  <- -0.2 + 0.9 * x + trend[time] + rnorm(n, sd = 0.5)
dfg <- data.frame(y = yg, x = x, time = time)
fitg <- tulpa(y ~ x, data = dfg, family = "gaussian",
              temporal = tspec, mode = "auto", phi = 0.5)
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 4 evals | Newton step 0.0148 sd | logpost -774.1281 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 4 evals | logpost -774.1281 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
coef(fitg)["x"]
#>        x 
#> 0.922669
```

The slope again recovers near $`0.9`$, and the same field-extraction
recipe lifts the trend out of `tulpa_outer_grid(fitg)$modes`. For the
Gaussian family the dispersion `phi` is the residual variance,
conditioned on rather than estimated on this path, so the value you pass
should reflect the noise you expect; here it matches the `sd = 0.5` the
data were drawn with. The mechanics are otherwise unchanged. The same
chain ICAR block, the same grid over $`\tau`$, the same marginalized
slope. Only the inner likelihood differs, which is the point of routing
every family through one integrator.

## Practical guidance

A handful of rules of thumb for everyday use.

- **Give the walk enough time points.** An RW1 needs at least 2 points
  to be defined, but a trend with fewer than about 8 to 10 time points
  has little room to bend, and the smoothing precision is then weakly
  informed. Below that, consider treating time as a small set of fixed
  effects instead. Replication matters as much as count: many
  observations per time point inform each $`\phi_t`$ far better than one
  observation each.

- **Pick the smoothness to match the trend you expect.** RW1 penalises
  first differences, so it favours piecewise-flat trends and can look a
  little blocky. RW2 penalises second differences and favours trends
  that are locally straight, giving a smoother curve. If the underlying
  process is a gentle long-term drift, RW2 is usually the better prior;
  for trends that genuinely change level in steps, RW1 fits the shape.
  RW2 needs at least 3 time points.

- **Use `cyclic = TRUE` for phase-wrapped data.** Month of year, hour of
  day, and compass bearing all close on themselves, so December sits
  next to January and the ring’s wrap-around increment lets the trend
  join up across the seam. Leave it `FALSE` for an open calendar
  sequence whose endpoints are not neighbours.

- **Read the intercept as the level of a centred trend.** The RW1 trend
  is constrained to sum to zero, so the intercept carries the overall
  level and the trend only the departures from it; the covariate slopes
  and the intercept are both identified, and their intervals are
  marginalized over $`\tau`$.
  [Identifiability](https://gillescolling.com/tulpa/articles/identifiability.md)
  shows the alias the constraint removes.

- **Skip the field when time carries no shared signal.** If observations
  are not clustered in time, or the response has no plausible smooth
  temporal component, a random walk only adds parameters and softens the
  slope. Fit with and without the term and compare evidence, as above;
  let the data say whether the trend earns its place.

### What is wired, and what is not yet

The front door through
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) carries
all three temporal priors.
[`temporal_rw2()`](https://gillescolling.com/tulpa/reference/temporal_rw2.md)
penalizes second differences for a smoother trend than RW1:

``` r

fit_rw2 <- tulpa(y ~ x, data = df, family = "binomial",
                 temporal = temporal_rw2("time"), mode = "auto")
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 11 evals | |step| 0.266 | logpost -504.7781 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 14 evals | Newton step 0.00375 sd | logpost -504.7781 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 14 evals | logpost -504.7781 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
coef(fit_rw2)
#> (Intercept)           x 
#>  -0.2151373   0.9074244
```

[`temporal_ar1()`](https://gillescolling.com/tulpa/reference/temporal_ar1.md)
is a stationary, full-rank alternative with an estimated correlation
parameter rather than an intrinsic walk. Panel trends through
`group_var=` fit a separate walk per group sharing one hyperparameter,
and a temporal field combined with an areal
(`icar`/`car`/`bym2`/`car_proper`) or a continuous
[`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
field (NNGP or HSGP) forms an additive space-time joint prior over the
`[spatial, temporal]` block stack:

``` r

# AR1 temporal trend
tulpa(y ~ x, data = df, family = "binomial",
      temporal = temporal_ar1("time"), mode = "auto")

# Panel: one walk per site, shared smoothness
tulpa(y ~ x, data = panel_df, family = "binomial",
      temporal = temporal_rw1("time", group_var = "site"), mode = "auto")

# Additive space-time
tulpa(y ~ x + spatial(region), data = st_df, family = "binomial",
      spatial = list(type = "icar", adjacency = W),
      temporal = temporal_rw1("time"), mode = "auto")
```

A space-time interaction on top of the two main effects, one effect per
area and time, is `spatiotemporal(type = )` with Knorr-Held types I to
IV; [Space-time
models](https://gillescolling.com/tulpa/articles/space-time.md) fits it.

Still off the front door: a panel temporal field alongside a spatial or
[`latent()`](https://gillescolling.com/tulpa/reference/latent.md) block,
a temporal field alongside an SPDE field, and a
[`temporal_gp()`](https://gillescolling.com/tulpa/reference/temporal_gp.md)
or
[`temporal_tvc()`](https://gillescolling.com/tulpa/reference/temporal_tvc.md)
field alongside any other field. Each reports an error naming the
combination rather than dropping a term.
[`fit_st_nested()`](https://gillescolling.com/tulpa/reference/fit_st_nested.md)
fits the same additive model from vectors and indices, for an areal,
HSGP or NNGP spatial field.

## See also

- [`?temporal_rw1`](https://gillescolling.com/tulpa/reference/temporal_rw1.md):
  constructor reference.

- The spatial vignette: the same nested-Laplace path on an areal ICAR
  field.

- The [`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md)
  vignette: building a custom GMRF latent block, including a periodic
  AR(1), end to end.

- The inference-modes vignette: what the Tier-2 nested-Laplace guarantee
  means.
