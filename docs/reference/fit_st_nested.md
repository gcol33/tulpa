# Fit an additive spatiotemporal GLM by nested Laplace

Fits `y ~ X beta + u_spatial[s] + v_temporal[t]` with a spatial field –
areal (`icar` / `bym2` / `car_proper`) or continuous (`hsgp` / `nngp`) –
and a temporal field (`rw1` / `rw2` / `ar1`). The two fields are latent
blocks of one nested-Laplace fit
([`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
with a two-block `prior`), which integrates the spatial
hyperparameter(s), the temporal precision and (for `ar1`) the temporal
autocorrelation on its outer grid. The fixed-effect posterior is the
grid-marginalised mixture; the spatial and temporal field posterior
means are the grid-weighted per-cell latent centres (each cell's mode
plus its leading-order mean shift).

## Usage

``` r
fit_st_nested(
  y,
  X,
  spatial_idx,
  adjacency,
  temporal_idx,
  n_times,
  spatial_type = c("icar", "bym2", "car_proper", "hsgp", "nngp"),
  temporal_type = c("ar1", "rw1", "rw2"),
  family = "binomial",
  n_trials = NULL,
  phi = 1,
  cyclic = FALSE,
  re_idx = NULL,
  n_re_groups = 0L,
  sigma_re = 1,
  hyperprior = c("proper", "flat"),
  control = list(),
  coords = NULL,
  nn = 10L,
  cov_type = NULL,
  hsgp_m = NULL,
  hsgp_c = NULL,
  hsgp_cov = NULL,
  hsgp_nu = 1.5
)

# S3 method for class 'tulpa_st_nested'
print(x, ...)
```

## Arguments

- y:

  Response vector.

- X:

  Fixed-effects design matrix (`nrow(X) == length(y)`).

- spatial_idx:

  Integer per-observation spatial-unit index (1-based). For
  `spatial_type = "icar"/"bym2"/"car_proper"`, an areal unit in
  `[1, nrow(adjacency)]`; for `"nngp"`, a location in
  `[1, nrow(coords)]`. Ignored for `"hsgp"` (the field is evaluated
  directly at each observation's own coordinates); pass any placeholder
  (e.g. `seq_len(N)`).

- adjacency:

  Spatial adjacency (a symmetric 0/1 matrix or `sparseMatrix`). Required
  for `spatial_type = "icar"/"bym2"/"car_proper"`; ignored (pass `NULL`)
  for `"hsgp"`/`"nngp"`, which take `coords` instead.

- temporal_idx:

  Integer per-observation time index (1-based).

- n_times:

  Number of distinct time points.

- spatial_type:

  `"icar"` (default), `"bym2"`, `"car_proper"`, `"hsgp"` (Hilbert-space
  GP basis), or `"nngp"` (nearest-neighbour GP).

- temporal_type:

  `"ar1"` (default), `"rw1"`, or `"rw2"`.

- family:

  Response family (see
  [`family_names()`](https://gillescolling.com/tulpa/reference/family_names.md)).

- n_trials:

  Binomial denominators, or `NULL` (= 1).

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

- cyclic:

  Logical; wrap the temporal field (seasonal). Default `FALSE`.

- re_idx, n_re_groups, sigma_re:

  Optional single iid random-intercept term alongside the fields
  (conditioned on `sigma_re`); `n_re_groups = 0` (default) is no RE
  term.

- hyperprior:

  The prior an outer hyperparameter axis carries when the call states no
  density for it, `"proper"` (default) or `"flat"`. `"proper"` folds a
  normalised density on the axis's integration coordinate into
  `log_marginal`: the PC prior `P(sigma > 3) = 0.01` on a standard
  deviation, variance or precision axis, the PC range prior at 0.2 times
  the coordinates' bounding-box diagonal on a range or lengthscale axis,
  a uniform on a bounded axis, and the PC + LKJ prior over a
  free-covariance block. An axis with no sourced density is named in
  `log_hyperprior_declined`. `"flat"` folds no density of the engine's
  own, so such an axis is integrated under its cell measure alone, is
  named in `log_hyperprior_declined` as `"flat_hyperprior"`, and the
  fit's `log_evidence` declines with `"improper_hyperprior"`. A density
  the call states – a `prior_*` argument, a block's `rho_prior`,
  `prior_range` or `prior_sigma`, the copy coefficient's slab, a
  [`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md)
  block's own prior – applies under either choice. The same two choices,
  under the same names, are offered by
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md),
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md),
  [`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md)
  and
  [`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md).

- control:

  The numerical knobs of
  [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
  (`max_iter`, `tol`, `n_threads`, `auto_recenter`, `axis_refine`,
  `within_cell`, ...), passed to it unchanged. The outer grid starts
  from each block family's default axes and is placed and refined there.

- coords:

  Coordinate matrix for a continuous spatial field, required when
  `spatial_type` is `"hsgp"` or `"nngp"` (ignored otherwise). For
  `"hsgp"`, an `N x 2` matrix (one row per observation, matching
  `spatial_gp(approx = "hsgp")`'s basis convention – the basis is built
  by `cpp_hsgp_basis_2d()`, 2D only). For `"nngp"`, an `n_spatial x d`
  matrix of unique locations that `spatial_idx` indexes into (any `d`,
  matching
  [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)'s
  NNGP convention).

- nn:

  Number of nearest neighbours per location, `spatial_type = "nngp"`
  only. Default 10 (clamped to `nrow(coords) - 1`).

- cov_type:

  Integer NNGP covariance code (`spatial_type = "nngp"` only): 0 =
  exponential, 1 = Matern 3/2, 2 = Gaussian, 3 = spherical, 4 = Matern
  5/2 (the default when `cov_type = NULL`).

- hsgp_m, hsgp_c:

  Hilbert-space GP basis size per dimension (3 to 50) and boundary
  factor (`>= 1`), `spatial_type = "hsgp"` only – the parameterisation
  of `spatial_gp(approx = "hsgp")`. A value given is held as given;
  `NULL` (default) leaves it to the data by the rule and the refit loop
  [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  describes, and the fit records the bases it went through as
  `hsgp_basis`.

- hsgp_cov, hsgp_nu:

  The kernel the HSGP basis approximates, `spatial_type = "hsgp"` only,
  read as
  [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  reads `cov` / `nu`: `"matern"` (`nu` 1.5 or 2.5) or
  `"squared_exponential"`; `NULL` (default) is Matern 3/2.

- x:

  A `fit_st_nested()` fit.

- ...:

  Ignored.

## Value

A `tulpa_fit` (subclass `tulpa_st_nested` of `tulpa_nested_laplace`):
the multi-block fit
[`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
returns for the two blocks, block 1 the spatial field and block 2 the
temporal one, so its outer axes are named `b1.<axis>` / `b2.<axis>`
(`b1.tau` for an ICAR or proper-CAR field, `b1.sigma` / `b1.rho` for
BYM2, `b1.sigma2` with `b1.lengthscale` / `b1.phi_gp` for HSGP / NNGP;
`b2.tau`, and `b2.rho` under `ar1`). It also carries `spatial_effects`
and `temporal_effects` (grid-weighted field posterior means: per areal
unit or NNGP location, per observation for HSGP, per time point),
`temporal` (the time layout
[`temporal()`](https://gillescolling.com/tulpa/reference/temporal.md)
reads), `spatial_type` and `temporal_type`.

## See also

[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) (front
door),
[`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md).

## Examples

``` r
# \donttest{
set.seed(1)
n_s <- 16L; n_t <- 8L; N <- 400L
adj <- matrix(0, n_s, n_s)
for (i in 1:(n_s - 1)) adj[i, i + 1] <- adj[i + 1, i] <- 1
s <- sample(n_s, N, TRUE); tt <- sample(n_t, N, TRUE)
us <- as.numeric(scale(cumsum(rnorm(n_s)))); vt <- as.numeric(scale(cumsum(rnorm(n_t))))
x <- rnorm(N)
y <- rbinom(N, 1, plogis(0.2 + 0.5 * x + 0.7 * us[s] + 0.6 * vt[tt]))
fit <- fit_st_nested(y, cbind(1, x), s, adj, tt, n_t, family = "binomial")
#> [nested-laplace-joint] 1/225 cells (0%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 107/107 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 17/17 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/4 cells (25%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 16/16 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/4 cells (25%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 14/14 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/3 cells (33%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 11/11 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 10/10 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 8/8 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/17 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/110 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 104/104 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/159 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 46/46 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/106 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 29/29 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/273 cells (0%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 81/81 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/276 cells (0%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 213/213 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/88 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 24/24 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/88 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/109 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/134 cells (1%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] 1/54 cells (2%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 54/54 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
# }
```
