# Outer hyperparameter-grid integration with a user-supplied inner fit

Generic driver for nested-Laplace-style outer integration over a small
hyperparameter block. The user supplies per-axis specs (values +
optional log-prior + log-scale / bounds / refinable metadata) and an
`inner_fit` callback that, at every hyperparameter cell, returns the
inner log marginal and optionally the fixed-effect posterior mode +
marginal covariance. The driver builds the Cartesian outer grid,
normalises the log-marginals to integration weights, reports per-axis
posterior moments and weighted quantiles, and (when the inner fit
supplies them) law-of-total-covariance fixed-effect posterior + mixture
draws.

This factors the per-family outer-grid plumbing in
[`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
/
[`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
/
[`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md)
into one callback-driven entry point: downstream consumers (occupancy /
N-mixture / cover hurdle families in tulpaObs, custom user families)
drop in their own per-cell inner fit and get the outer integration for
free.

## Usage

``` r
tulpa_hyper_grid(
  hyper_specs,
  inner_fit,
  combine = c("law_of_total_cov", "weighted_mean_only", "none"),
  n_draws = 2000L,
  seed = NULL,
  beta_names = NULL,
  design = c("grid", "ccd"),
  ccd_start = NULL,
  control = list()
)
```

## Arguments

- hyper_specs:

  A list of axis specs. Each spec is either a
  [`hyper_axis_spec()`](https://gillescolling.com/tulpa/reference/hyper_axis_spec.md)
  object or a plain list with the same fields (the driver auto-wraps);
  see
  [`hyper_axis_spec()`](https://gillescolling.com/tulpa/reference/hyper_axis_spec.md).
  The outer grid is the Cartesian product of the per-axis grids; the
  joint log-prior is the sum of per-axis `log_prior` contributions (axes
  with `log_prior = NULL` are flat / improper).

- inner_fit:

  `function(hypers)` returning a list with:

  - `log_marginal` – scalar; the inner-solve log marginal at this cell.
    Non-finite values are mapped to `-Inf` (the cell gets zero weight).

  - `beta_mean` – numeric vector of fixed-effect posterior mean at the
    cell. Required when `combine != "none"`.

  - `beta_cov` – `p x p` numeric matrix of fixed-effect marginal
    covariance at the cell. Required when
    `combine = "law_of_total_cov"`. Fully named means and covariance
    axes follow the first cell's coefficient names. Unnamed covariance
    axes follow the cell's mean order.

  - `extras` – optional named list of numeric vectors (one length per
    name across cells): per-cell quantities the fit reports as their
    posterior mean over the grid (a latent field's mode, a
    per-observation offset), returned in `extras_mean` under the same
    weights as `beta`. `hypers` is a named numeric vector with the
    current cell's axis values (names match
    `vapply(hyper_specs, `\[\[`, character(1), "name")`). Errors thrown
    by `inner_fit` are caught and treated as a failed cell
    (`log_marginal = -Inf`, no beta contribution).

- combine:

  How to pool per-cell fixed-effect posteriors into a single posterior
  over the betas. One of:

  - `"law_of_total_cov"` (default) – compute
    `E[Cov(beta | theta)] + Cov(E[beta | theta])` from the per-cell
    `(beta_mean, beta_cov)`; synthesise `n_draws` posterior draws by
    mixture sampling. Requires `beta_mean` and `beta_cov` per cell.

  - `"weighted_mean_only"` – pool only the per-cell `beta_mean` into the
    weighted posterior mean. `beta_cov` is ignored; no draws.

  - `"none"` – do not assemble a fixed-effect posterior. Only the
    hyperparameter posterior is returned. `beta_mean` / `beta_cov` from
    `inner_fit` are ignored if supplied.

- n_draws:

  Number of posterior draws of the fixed effects to synthesise from the
  cell mixture (default 2000). Used only when
  `combine = "law_of_total_cov"`. `0` disables draw synthesis (the
  law-of-total-cov mean and covariance are still returned).

- seed:

  Optional integer seed for the draw synthesis.

- beta_names:

  Optional character vector naming the fixed-effect coordinates. When
  `NULL` (default) the names are taken from the first successful cell's
  `beta_mean` (or `beta1`, `beta2`, ... if it is unnamed).

- design:

  `"grid"` (default) integrates on the Cartesian product of the axis
  grids. `"ccd"` places a mode-centred central composite design
  ([`tulpa_ccd_outer_grid()`](https://gillescolling.com/tulpa/reference/tulpa_ccd_outer_grid.md))
  over the axes whose grid has more than one level (log-scale axes in
  the log, the grid's range as the box, the others held at their single
  level), weighting each node by its design weight times its marginal;
  when the design declines, or no node is finite, the tensor grid is
  used and `ccd_declined` says why. A varying axis with a point mass or
  declared slab bounds also uses the tensor grid so its prior measure is
  preserved. The refinement passes in `control` apply to the tensor grid
  only.

- ccd_start:

  Optional named physical starting values of the CCD mode-find; an axis
  left out starts at the centre of its grid (in its integration
  coordinate).

- control:

  Optional list of refinement / tuning knobs:

  - `progress`, `progress.every`, `progress.file`, `progress.throttle` –
    the per-cell progress reporter, as on
    [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md):
    whether to print (default `TRUE`), every how many cells, a heartbeat
    file to overwrite, and the minimum seconds between lines. Each pass
    over integration cells reports; the CCD mode-find's probes do not.

  - `adaptive_grid` (`FALSE`) – run the boundary / interior refinement
    pass on every axis whose spec has `refinable = TRUE`. New cells are
    appended along the refining axis paired with the boundary modal
    cell's other-axis values. Each new cell is measured by the part of
    its row's base cells it takes over, so the grid integrates the same
    prior measure with a finer resolution where the mass is.

  - `adaptive_grid_edge_thresh` (`0.02`) – per-axis trigger threshold.

  - `adaptive_grid_max_passes` (`1L`) – cap on refinement passes.

  - `var_of_means_consistency` (`FALSE`) – run a post-integration
    consistency pass: for refinable axes whose marginal has collapsed
    onto too few nodes to carry a spread, bisect the gaps between
    adjacent nodes that carry the axis's mass, each new point a level
    laid in every row of the other axes that holds the posterior, and
    repeat until the axis reaches `var_of_means_min_ess` or has taken
    `.nl_diag("axis_refine_nodes")` new levels inside its span. An end
    whose read places more than `.nl_diag("edge_tail_mass")` of the axis
    past it gains a level beyond it, at most
    `.nl_diag("edge_extend_max")` per end. One kernel call per round.

  - `var_of_means_min_ess` (`.nl_diag("axis_sd_ess")`) – the quadrature
    effective sample size an axis marginal has to reach for the pass to
    leave it alone. Read off the weights, so the trigger is not one SD
    estimator compared against the other.

## Value

A list of class `c("tulpa_fit", "list")` with:

- `theta_grid` – numeric matrix `[n_cells x n_axes]` of outer-grid
  hyperparameter values; columns named after the axes.

- `theta_names` – character vector of axis names.

- `log_marginal` – numeric `[n_cells]`; per-cell log integrand
  `inner$log_marginal + log_prior(theta_cell)`. Non-finite / failed
  cells are `-Inf`.

- `log_prior` – numeric `[n_cells]`; per-cell log-prior contribution
  (the sum across axes of `axis$log_prior(theta_cell[axis])`). `0` when
  all axes have `log_prior = NULL`.

- `weights` – numeric `[n_cells]` summing to 1 (or all `NA` with a
  warning when no cell carries finite mass).

- `theta_mean`, `theta_sd` – named numeric vectors; weighted posterior
  mean and SD per axis. Each SD comes from the estimator its axis's own
  resolution calls for – the weighted spread of the axis marginal where
  it is resolved, the 3-point parabola at the modal node where the
  marginal has collapsed onto too few nodes to have a spread.

- `theta_sd_source`, `theta_sd_ess`, `theta_sd_stencil_declined` – per
  axis, which estimator produced the SD, the quadrature effective sample
  size that decided it, and (where the parabola was wanted and could not
  be formed) why it declined.

- `theta_median`, `theta_ci_lo`, `theta_ci_hi` – named numeric vectors;
  weighted-quantile median and 2.5 / 97.5\\ (the recommended summary for
  right-skewed scale-like axes).

- `beta`, `beta_cov`, `draws` – fixed-effect posterior, present per
  `combine`:

  - `combine = "law_of_total_cov"`: weighted mean, total covariance
    (`E[V] + V[E]`), `[n_draws x p]` mixture draws.

  - `combine = "weighted_mean_only"`: weighted mean only; `beta_cov` and
    `draws` are `NULL`.

  - `combine = "none"`: all three are `NULL`.

- `means`, `param_names`, `process_info`, `n_samples`, `n_params`, `N` –
  the `tulpa_fit` accessor surface, populated when a fixed-effect
  posterior is assembled.

- `extras_mean` – named list, the weighted mean of each `extras`
  quantity `inner_fit` returned (`NULL` when it returned none).

- `mixture` – `list(weights, modes, covs)` over the cells carrying mass,
  the per-cell fixed-effect posteriors `beta` / `beta_cov` pool (`covs`
  `NULL` unless `combine = "law_of_total_cov"`).

- `design`, `ccd_declined`, `pareto_k` – the integration design used,
  the reason a requested CCD fell back to the grid (`NULL` otherwise),
  and the CCD's outer PSIS k-hat (`NA` on the grid).

- `hyper_specs` – echoed list of `hyper_axis_spec` objects (the
  normalised form).

- `combine`, `n_failed`, `n_grid`, `refining_axis` – diagnostic fields.

- `adaptive_grid_info`, `var_of_means_consistency_info` – present when
  the corresponding refinement pass fired.

## See also

[`hyper_axis_spec()`](https://gillescolling.com/tulpa/reference/hyper_axis_spec.md)
for the axis-spec constructor;
[`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
for the family-specific outer-grid driver that this helper generalises.

## Examples

``` r
# Integrate a Gaussian linear model's residual SD: inner_fit(hypers) returns
# the per-cell log marginal and the conditional fixed-effect posterior, and
# the axis spec names the grid. tulpa_nested_laplace() is the packaged driver
# built on this.
set.seed(1)
n <- 40L; X <- cbind(1, rnorm(n)); y <- as.numeric(X %*% c(0.5, -1) + rnorm(n))
XtX <- crossprod(X); Xty <- crossprod(X, y)
inner_fit <- function(hypers) {
  sigma <- as.numeric(hypers["sigma"])
  V <- chol2inv(chol(XtX / sigma^2 + diag(1e-4, 2)))
  mu <- as.numeric(V %*% (Xty / sigma^2))
  list(log_marginal = -n * log(sigma) - 0.5 * sum((y - X %*% mu)^2) / sigma^2 +
         0.5 * as.numeric(determinant(V)$modulus),
       beta_mean = stats::setNames(mu, c("b0", "b1")), beta_cov = V)
}
specs <- list(hyper_axis_spec("sigma", grid = exp(seq(log(0.5), log(2),
                                                      length.out = 9)),
                              log_scale = TRUE, bounds = c(0, Inf)))
res <- tulpa_hyper_grid(specs, inner_fit, n_draws = 500L, seed = 1L)
#> [nested-laplace] 1/9 cells (11%) | elapsed 0s | ETA ~0s | 0.00s/cells
#> [nested-laplace] 9/9 cells (100%) | elapsed 0s | ETA ~done | 0.00s/cells
res$theta_median
#>     sigma 
#> 0.9210447 
res$beta
#>         b0         b1 
#>  0.5982129 -0.7603655 
```
