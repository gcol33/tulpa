# Fit a spatial model using SPDE Laplace approximation

Fits a GLM with a Matern spatial field via the SPDE approach. Uses
CHOLMOD sparse solver with optional nested Laplace for hyperparameter
integration.

## Usage

``` r
fit_spde(
  y,
  X,
  spatial,
  family = "binomial",
  n_trials = NULL,
  range = NULL,
  sigma = NULL,
  nested_laplace = is.null(range) || is.null(sigma),
  phi = 1,
  offset = NULL,
  beta_prior = NULL,
  re_idx = NULL,
  n_re_groups = 0L,
  sigma_re = 1,
  mode = c("laplace", "nuts"),
  hyperprior = c("proper", "flat"),
  control = list()
)
```

## Arguments

- y:

  Integer response vector.

- X:

  Design matrix.

- spatial:

  A `tulpa_spatial` object from
  [`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md)
  or
  [`spatial_spde_custom()`](https://gillescolling.com/tulpa/reference/spatial_spde_custom.md).

- family:

  Distribution family: `"binomial"`, `"poisson"`, `"neg_binomial_2"`, or
  `"gaussian"` (continuous-field geostatistics, with `phi` the residual
  variance on the Laplace path).

- n_trials:

  Integer vector of trial sizes (binomial only).

- range:

  Spatial range parameter. If NULL, uses nested Laplace to integrate
  over range and sigma.

- sigma:

  Marginal standard deviation. If NULL, uses nested Laplace.

- nested_laplace:

  Logical. If TRUE (default when range/sigma are NULL), use nested
  Laplace approximation over hyperparameters.

- phi:

  Dispersion passed to the family, held fixed. One convention at every
  door: for `gaussian` / `lognormal`, and for a censored or truncated
  gaussian response (`y | cens()`, `y | trunc()` in
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md)), this
  is the residual VARIANCE (the SD is `sqrt(phi)`), for `neg_binomial_2`
  the size, `gamma` the shape, `beta` the precision, `t` the scale;
  `binomial` and `poisson` ignore it. The compiled kernels parameterize
  the variance families by the residual SD and are handed `sqrt(phi)` at
  the boundary.

  Left out of a
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) call
  whose `phi` is a gaussian residual variance, on `mode = "auto"`,
  `"structured"` or a nested-Laplace mode, it is integrated as an
  outer-grid axis rather than set (see
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md)).
  Defaulted anywhere else, it conditions at 1 and says so with a
  warning, since for a family that reads a dispersion that is a
  modelling choice rather than a neutral value. `fit$phi_estimated`
  records whether the value on the fit was estimated or conditioned on.

- offset:

  Optional fixed additive term on the linear predictor
  (`eta = offset + X beta + A w`), length `length(y)`; `NULL` -\> no
  offset.

- beta_prior:

  Optional Gaussian prior on the fixed effects, as `list(mean, sd)` with
  each entry a scalar or a length-`ncol(X)` vector (`sd = Inf` leaves a
  coefficient unpenalized). `NULL` (default) is the engine default
  `beta ~ N(0, 2.5^2)`. Every inner solve carries it, so the nested
  marginal over `(range, sigma)` is the marginal under this prior. Under
  `mode = "nuts"` it must be mean-zero with one scalar `sd`.

- re_idx, n_re_groups, sigma_re:

  Optional single iid random-intercept `(1 | g)` term alongside the
  Matern field: `re_idx` is a length-`length(y)` 1-based group index,
  `n_re_groups` the number of groups, and `sigma_re` the (conditioned)
  random-effect SD. The field and the RE block are Laplace- marginalised
  jointly. `n_re_groups = 0` (default) is no RE term. Not supported for
  a fractional-nu field.

- mode:

  Inference method (the method is an argument, not a parallel verb):
  `"laplace"` (default) is the nested-Laplace integration over
  `(range, sigma)` documented here; `"nuts"` delegates to
  [`tulpa_nuts_spde()`](https://gillescolling.com/tulpa/reference/tulpa_nuts_spde.md)
  for exact HMC over the field (and, unless both `range` and `sigma` are
  fixed, the Matern hyperparameters). NUTS estimates dispersion for
  families that use it. Omit `phi` on this path. `mode = "nuts"` does
  not support an `offset` or a random-effect term, and its sampler knobs
  pass via `control` (see
  [`tulpa_nuts_spde()`](https://gillescolling.com/tulpa/reference/tulpa_nuts_spde.md));
  it returns that sampler's draws object.

- hyperprior:

  `"proper"` (default) or `"flat"`, the prior the nested integration
  puts on `(range, sigma)`. `"proper"` carries the spec's PC range and
  PC sigma priors. `"flat"` keeps only the anchors the spec was given
  explicitly (`prior_range` / `prior_sigma` passed to
  [`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md));
  an axis whose anchor was defaulted carries no density, is named in
  `log_hyperprior_declined` as `"flat_hyperprior"`, and the evidence
  declines. Not read by `mode = "nuts"`, where `"flat"` errors.

- control:

  A named list of numerical / tuning knobs (statistical arguments stay
  in the signature above). When `(range, sigma)` is integrated, an
  integer-nu field is fitted as an `spde` block of
  [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
  and `control` is that door's control: its outer grid is placed at the
  outer mode of `(log range, log sigma)`, refined, screened and scored
  by the outer Pareto-\\\hat{k}\\ as on every joint fit (`diagnose_k`,
  `k_samples`, `k_tail_points`, `prune`, `checkpoint`, `progress`, ...).
  The inner-solve knobs `max_iter` (default 100), `tol` (default 1e-6)
  and `n_threads` (default 1) also apply at fixed hyperparameters. A
  fractional-nu field integrates through
  [`tulpa_hyper_grid()`](https://gillescolling.com/tulpa/reference/tulpa_hyper_grid.md)
  on a mode-centred CCD, or on the tensor of its axes with
  `integration = "grid"`.

## Value

A list with:

- `mode`: mode of the latent field (beta + mesh node effects)

- `log_marginal`: log marginal likelihood

- `converged`: convergence flag

- `spatial`: the spatial specification (for prediction)

- `pareto_k`, `pareto_k_is_ess`: outer Pareto-\\\hat{k}\\ and its
  importance-sampling ESS (`NA` when `diagnose_k = FALSE`)

- `pareto_k_proposal_source`, `pareto_k_first_pass`: which proposal
  family the reported k-hat came from (several candidates are scored and
  the best kept), and the k-hat of the first pass – the proposal exactly
  as placed, before refinement. A large gap says the placement is poor
  even where the verdict is fine.

- `nested`: the outer-grid fit (if used), with the `(range, sigma)`
  summaries `range_mean`, `sigma_mean` and the cell of highest posterior
  density (`range_best`, `sigma_best`), whose inner mode is `mode`

## References

Lindgren, Rue & Lindstrom (2011). An explicit link between Gaussian
fields and Gaussian Markov random fields: the stochastic partial
differential equation approach. *JRSS-B* 73(4):423-498. Rue, Martino &
Chopin (2009). Approximate Bayesian inference for latent Gaussian models
by using integrated nested Laplace approximations. *JRSS-B*
71(2):319-392.

## Examples

``` r
# \donttest{
if (requireNamespace("fmesher", quietly = TRUE)) {
  set.seed(1)
  n <- 200L
  coords <- cbind(runif(n), runif(n))
  mesh <- fmesher::fm_mesh_2d(loc = coords, max.edge = c(0.15, 0.4), cutoff = 0.05)
  fem  <- fmesher::fm_fem(mesh)
  A    <- as(fmesher::fm_basis(mesh, loc = coords), "CsparseMatrix")
  spec <- spatial_spde_custom(C = fem$c0, G = fem$g1, A = A, nu = 1,
                              prior_range = c(0.3, 0.5), prior_sigma = c(0.6, 0.05))
  w <- as.numeric(rnorm(spec$n_mesh, 0, 0.6)); w <- w - mean(w)
  x <- rnorm(n)
  y <- rpois(n, exp(2.0 + 0.5 * x + as.numeric(spec$A %*% w)))
  fit <- fit_spde(y = y, X = cbind(1, x), spatial = spec, family = "poisson")
  fit$nested$range_mean
}
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 0.782 | logpost -601.4483 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.343 | logpost -594.9137 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.247 | logpost -594.1578 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.036 | logpost -594.1086 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.0182 sd | logpost -594.1086 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -594.1086 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [1] 0.07328644
# }
```
