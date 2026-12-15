# Gaussian process temporal structure

Specify a Gaussian process (GP) temporal random effect. Correlation
depends on elapsed time between observations, including irregularly
spaced times.

This is particularly useful for:

- Irregularly-spaced time series

- Continuous time (e.g., exact timestamps)

- Smooth temporal trends with uncertainty

## Usage

``` r
temporal_gp(
  time_var,
  cov = c("exponential", "matern", "gaussian", "periodic"),
  nu = 1.5,
  period = NULL,
  group_var = NULL,
  shared = NULL,
  scale_coords = TRUE,
  parameterization = c("auto", "noncentered", "centered")
)

# S3 method for class 'tulpa_temporal_gp'
print(x, ...)
```

## Arguments

- time_var:

  Name of the time variable in data. Can be a formula (e.g., `~ year`)
  or a character string (e.g., `"year"`). Should be numeric, `Date`, or
  a date-time vector such as `POSIXct`.

- cov:

  Covariance function: `"exponential"` (default, rough), `"matern"`
  (tunable smoothness), `"gaussian"` (very smooth), or `"periodic"` (for
  seasonal patterns).

- nu:

  Smoothness parameter for Matern covariance, one of:

  - 0.5: equivalent to exponential (rough)

  - 1.5: once differentiable (moderate smoothness)

  - 2.5: twice differentiable (smooth) The engine implements these three
    closed-form kernels. Ignored for non-Matern covariance functions.

- period:

  Period for periodic covariance (e.g., 12 for monthly, 365 for daily
  data with annual cycle). Only used when `cov = "periodic"`.

- group_var:

  Optional name of grouping variable for panel data. If provided,
  separate GPs are estimated for each group.

- shared:

  Logical. By default the processes share the temporal effect.

- scale_coords:

  Logical; if TRUE (default), time values are scaled to unit variance
  before computing distances. Either way the lengthscale's support is
  placed relative to the spread of the times, and
  [`temporal_corr()`](https://gillescolling.com/tulpa/reference/temporal_corr.md)
  reports the lengthscale in the original time units.

- parameterization:

  Parameterization for GP effects: `"auto"` scales covariance-whitened
  coordinates using prior and observation information. Within the
  sampler's dense parameter budget it centres and scales innovations
  using their Gaussian conditional approximation at a fixed-effects
  reference fit, with the exact likelihood correcting the approximation.
  `"noncentered"` stores z ~ N(0,1) and scales by covariance (better for
  weakly-informed effects); `"centered"` stores effects directly (better
  for strongly-informed effects).

- x:

  A `tulpa_temporal_gp` specification.

- ...:

  Ignored.

## Value

A `tulpa_temporal_gp` object

## Details

The GP temporal model adds a time-correlated random effect:

\$\$\eta(t) = X\beta + f(t)\$\$

where \\f(t)\\ follows a Gaussian process: \$\$f(t) \sim GP(0, \sigma^2
C(\|t - t'\|; \phi))\$\$

The correlation function \\C(d; \phi)\\ depends on time distance \\d\\:

- **Exponential**: \\C(d) = \exp(-d/\phi)\\ - continuous but not
  differentiable

- **Matern**: Smooth with tunable roughness via \\\nu\\

- **Gaussian**: \\C(d) = \exp(-(d/\phi)^2)\\ - infinitely differentiable

- **Periodic**: \\C(d) = \exp(-2\sin^2(\pi d/p)/\phi^2)\\ - for seasonal
  data

**Implementation**: the exponential kernel (equivalently Matern with
`nu = 0.5`) is an Ornstein-Uhlenbeck process, so its joint density
factorizes into a first-order Markov chain and evaluates in O(T) with no
matrix. For Matern smoothness 1.5 or 2.5, Gaussian and periodic kernels,
the engine factors the dense covariance matrix over the T distinct
times.

The field is fit on the sampler path: its two hyperparameters
(`log_sigma2_temporal_gp`, `logit_phi_temporal_gp`) are sampled jointly
with the field and the fixed effects, so pass a sampler `mode` such as
`mode = "hmc"`. There is no nested-Laplace kernel for it.

## See also

[`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md),
[`temporal_ar1()`](https://gillescolling.com/tulpa/reference/temporal_ar1.md)
for equally-spaced temporal effects,
[`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
for spatial GP effects

## Examples

``` r
# Create GP temporal specification
temporal_gp("timestamp")
#> tulpa Gaussian Process temporal specification
#> ==============================================
#> 
#> Time variable: timestamp 
#> Covariance: exponential 
#> Shared: Yes (enters both processes) 
temporal_gp("day", cov = "matern", nu = 1.5)
#> tulpa Gaussian Process temporal specification
#> ==============================================
#> 
#> Time variable: day 
#> Covariance: matern (nu = 1.5) 
#> Shared: Yes (enters both processes) 
temporal_gp("month", cov = "periodic", period = 12)
#> tulpa Gaussian Process temporal specification
#> ==============================================
#> 
#> Time variable: month 
#> Covariance: periodic (period = 12.0) 
#> Shared: Yes (enters both processes) 

# \donttest{
# Irregularly-spaced time series
set.seed(140)
times <- sort(runif(40, 0, 10))
df <- data.frame(
  time = times,
  x = rnorm(40),
  y = rbinom(40, 1, 0.5)
)

fit <- tulpa(
  y ~ x,
  data = df,
  family = "binomial",
  temporal = temporal_gp("time"),
  mode = "hmc",
  control = list(n_iter = 200, warmup = 100, n_chains = 1)
)
#> Warning: tulpa(): the 'hmc' chain has not converged -- log_sigma2_temporal_gp: Rhat 1.07, bulk-ESS 20; (Intercept): Rhat 1.03, bulk-ESS 41; x: Rhat 0.99, bulk-ESS 57. Its estimates and intervals are not yet the posterior. Run longer (control$n_iter / control$warmup); see check_diagnostics().
# }
```
