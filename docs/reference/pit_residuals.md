# PIT (probability integral transform) residuals

For each observation, computes the quantile of the observed value within
the posterior predictive distribution. When the observation and its
simulated replicates are exchangeable, the randomized rank is uniform.

## Usage

``` r
pit_residuals(object, ...)

# Default S3 method
pit_residuals(object, observed = NULL, nsim = 250L, seed = 123L, ...)
```

## Arguments

- object:

  A fitted model with a
  [`simulate()`](https://rdrr.io/r/stats/simulate.html) method, or a
  matrix of simulated values (n_obs x nsim)

- ...:

  Passed to methods.

- observed:

  Observed response vector (required if `object` is a matrix)

- nsim:

  Number of simulations (default 250)

- seed:

  Random seed (default 123)

## Value

Numeric vector of length n_obs with values in `[0, 1]`

## Details

With S replicates, L below the observation and E tied with it, the
residual is drawn uniformly between L/(S+1) and (L+E+1)/(S+1).

On a tulpa fit the replicates are the posterior predictive ones of
[`simulate.tulpa_fit()`](https://gillescolling.com/tulpa/reference/simulate.tulpa_fit.md),
whose linear predictor carries every fitted component (random effects
and spatial / temporal fields included), so PIT residuals are
conditional on them, as the default `effects = "conditional"` residuals
of
[`residuals.tulpa_fit()`](https://gillescolling.com/tulpa/reference/residuals.tulpa_fit.md)
are.

## Examples

``` r
# From a matrix of replicates (n_obs x nsim) and the observed response:
set.seed(1)
y <- rpois(30, 3)
sims <- matrix(rpois(30 * 100, 3), nrow = 30)
r <- pit_residuals(sims, observed = y)
summary(r)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#> 0.04991 0.28046 0.45160 0.50611 0.70964 0.99495 
# \donttest{
# From a fitted model with a simulate() method:
set.seed(1)
d <- data.frame(x = rnorm(80))
d$y <- rpois(80, exp(0.3 + 0.5 * d$x))
fit <- tulpa(y ~ x, data = d, family = "poisson", mode = "laplace")
head(pit_residuals(fit, nsim = 50))
#> [1] 0.02767181 0.91441527 0.56391853 0.72114071 0.79964278 0.51735774
# }
```
