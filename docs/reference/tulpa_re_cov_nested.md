# Nested-Laplace integration over random-effect covariances

For one or more random-effects terms (e.g. `(1 + x | g)`,
`(1 + x || g)`, or several terms together), integrate the Laplace
marginal likelihood over the random-effect covariances `Sigma` instead
of fixing them at point estimates. Reports weighted posterior summaries
(mean, SD, median, 2.5\\ `Sigma` and its derived scale (`sigma_i`) and
correlation (`rho_ij`) parameters, marginalizing the joint posterior
over an outer grid.

This corrects the plug-in-MAP ("summary") bias: the mode of a skewed
variance-component marginal is biased low relative to its median, so the
headline summary should be the marginalized median, not the mode.

## Usage

``` r
tulpa_re_cov_nested(
  y,
  n_trials = NULL,
  X,
  re_terms,
  family = "binomial",
  phi = 1,
  phi2 = NULL,
  prior_sigma = NULL,
  eta = NULL,
  hyperprior = c("proper", "flat"),
  log_prior_theta = NULL,
  beta_prior = NULL,
  offset = NULL,
  weights = NULL,
  n_quad = 1L,
  X_zi = NULL,
  zi_prior_sd = 2.5,
  control = list()
)
```

## Arguments

- y, n_trials, X, family, phi:

  The response, trials, fixed-effect design, family and dispersion of
  the one arm. `n_trials = NULL` defaults to 1 (binary / single-trial).

- re_terms:

  Either a single random-effect term or a list of them. Each term is a
  list with `idx` (1-based group index per observation), `n_groups`,
  `n_coefs` (`c`), `Z` (the `n_obs x c` RE design, e.g. `cbind(1, x)`
  for `(1 + x | g)`; only required when `c > 1`), and `correlated`
  (`TRUE` for a full `Sigma`, `FALSE` for a diagonal one; defaults to
  `TRUE`). An optional `label` / `group_var` names the block in the
  output. Any `L` / `cov` / `sigma` field is ignored – `Sigma` is what
  this function integrates over.

- phi2:

  Optional second dispersion: the Student-t degrees of freedom
  (`family = "t"`, default 4 when `NULL`) or the Tweedie variance power
  (`family = "tweedie"`, required). A `phi2` supplied for any other
  family errors rather than being ignored. It is conditioned on: the
  integration is over the random-effect covariances, not over `phi2`.

- prior_sigma, eta:

  Hyperparameters of the PC + LKJ prior used when
  `hyperprior = "proper"` (see
  [`re_cov_pc_lkj_prior()`](https://gillescolling.com/tulpa/reference/re_cov_pc_lkj_prior.md)):
  `prior_sigma = c(U, alpha)` with `P(sigma_i > U) = alpha` (`NULL`, the
  default, is `c(3, 0.01)`) and LKJ shape `eta` (`NULL` is 2). Ignored
  when `hyperprior = "flat"` or `log_prior_theta` is supplied.

- hyperprior:

  `"proper"` (default) or `"flat"`, see Details. Ignored when
  `log_prior_theta` is supplied.

- log_prior_theta:

  Optional `function(theta)` returning a scalar log prior density on the
  coordinates of a model with one outer block, overriding `hyperprior`.
  Default `NULL`, which defers to `hyperprior`.

- beta_prior:

  Optional Gaussian prior on the fixed effects (`list(mean, sd)`).
  `NULL` (default) takes the engine default `N(0, 2.5^2)`.

- offset:

  Optional observation-level offset on the linear predictor (length
  `length(y)`), e.g. `log(exposure)` for a rate model.

- weights:

  Optional non-negative observation weights (length `length(y)`), each
  scaling its row's log-likelihood, so the covariance is integrated
  under the weighted likelihood.

- n_quad:

  Quadrature order for the inner marginal. `1` (default) is the Laplace
  approximation at the joint mode. `> 1` integrates each group's random
  effects by `n_quad`-point adaptive Gauss-Hermite quadrature (the inner
  marginal of
  [`tulpa_re_aghq()`](https://gillescolling.com/tulpa/reference/tulpa_re_aghq.md))
  and the fixed effects by a Laplace step over the result, reducing the
  small-cluster variance attenuation for binary / low-count data. It
  needs a single shared grouping factor; with crossed RE terms it
  errors. The groups are integrated out, so such a fit reports
  `ranef_unavailable` in place of per-group effects.

- X_zi:

  Optional zero-inflation design matrix (`length(y)` rows), making the
  model a two-process mixture: each observation is a structural zero
  with probability `plogis(X_zi beta_zi)` and otherwise follows
  `family`. Paired with a zero-truncated family it is the hurdle model.
  The random effects enter the count predictor only. The ZI coefficients
  are reported alongside the count ones in
  [`coef()`](https://rdrr.io/r/stats/coef.html) /
  [`vcov()`](https://rdrr.io/r/stats/vcov.html), so the fixed block is
  `ncol(X) + ncol(X_zi)` wide.

- zi_prior_sd:

  Prior SD on `beta_zi`, keeping the logit identified where a level
  carries no zeros (the likelihood alone would send it to `-Inf`).
  Ignored when `X_zi` is `NULL`.

- control:

  A named list of numerical / tuning knobs (statistical arguments stay
  in the signature above). Recognized entries:

  - Every control of
    [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
    except `n_quad` (an argument here) and its retention switches
    (`store_Q`, `keep_grid_hessians`, `hessian`), passed to the joint
    door: `integration`, the screen (`prune`, `prune_tol`, ...), the
    refinement passes, `diagnose_k` / `k_samples`, `skew_correct`,
    `subspace_debias`, `checkpoint`, `max_iter`, `tol`, `n_threads`, ...
    `skew_correct` (`TRUE`) centres each cell's joint Gaussian over the
    fixed and random effects at the leading-order posterior mean,
    `mode + Sigma A' (l''' * s) / 2` (Rue, Martino & Chopin 2009, Sec
    3.2.3), instead of at the mode; the fixed effects,
    [`ranef()`](https://gillescolling.com/tulpa/reference/ranef.md),
    [`posterior_predict()`](https://gillescolling.com/tulpa/reference/posterior_predict.md)
    and the WAIC / LOO criteria read the cell centres. Which cells were
    centred is recorded in `mean_shift`.
    `checkpoint = list(path =, resume =)` caches each solved cell so a
    killed run resumes.

  - `n_draws`: posterior draws of the fixed effects synthesized from the
    cell mixture (default 2000), exposed as `draws` for the generic
    `tulpa_fit` methods.

  - `seed`: optional integer seed for the draw synthesis.

  - `outer_maxit`: round budget of the mode-find behind `theta_hat`
    (default 500). Exhausting it warns.

## Value

A list with:

- `posterior`: data frame with one row per parameter and columns `mean`,
  `sd`, `median`, `ci_lo`, `ci_hi`. Parameter names are `sigma_i`,
  `rho_ij`, `Sigma_ij` for a single block, prefixed by the block label
  (`g.sigma_1`, ...) when there are several blocks. Diagonal blocks
  report no `rho`.

- `map`: the plug-in summary at `theta_hat` (a single
  `list(Sigma, sigma, rho)` for one block, or a named list of them).

- `Sigma_mean`: the weighted posterior mean of `Sigma` (a matrix for one
  block, or a named list of matrices).

- `beta`, `draws`, `means`, `param_names`, `process_info`: the
  fixed-effect posterior from the cell mixture (drives
  `coef`/`confint`/`vcov`/`summary`).

- `re_nodes`, `re_var_nodes`: the per-group random-effect posterior at
  each cell – mean and marginal variance of every (block, group,
  coefficient), one row per cell.
  [`ranef()`](https://gillescolling.com/tulpa/reference/ranef.md)
  reports the `weights`-mixture of them. `NULL` at `n_quad > 1`, whose
  fit carries `ranef_unavailable` (the reason) instead.

- `re_debias_draws`, `re_debias_idx`: present when the subspace debias
  sampled a random-effect coordinate: its draws on the cell mixture the
  fixed-effect draws use, and its position within the random-effect
  block. [`ranef()`](https://gillescolling.com/tulpa/reference/ranef.md)
  reports those rows empirically and the rest from the Gaussian mixture.

- `latent_nodes`, `draw_nodes`: each cell's joint Gaussian over the
  fixed and random effects (`mode`, precision `H`), and the cell each
  row of `draws` was taken from.
  [`posterior_predict()`](https://gillescolling.com/tulpa/reference/posterior_predict.md)
  and the WAIC / LOO criteria draw each row's random effects from that
  cell's conditional given the row's fixed effects. `NULL` at
  `n_quad > 1`.

- `mean_shift`: per cell, `"applied"` where `control$skew_correct`
  centred the cell at the leading-order mean, otherwise the reason it
  stayed at the mode. `NULL` when the centring was off.

- `theta_hat_boundary`: one row per log-scale coordinate of `theta_hat`
  at either end of its search bracket (`block`, `coef`, `end`, `sigma`,
  as
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)'s
  `boundary`); no rows when none is.

- `theta_hat`, `theta_grid` (the cells in the stacked coordinates),
  `weights`, `log_marginal` (log marginal plus log prior per cell),
  `log_hyperprior`, `log_evidence`, `log_evidence_declined_axes`,
  `axis_support` (the span integrated on each outer axis, keyed by the
  joint door's axis label), `n_grid`, `layout`, `n_blocks`, `n_coefs`
  (vector of per-block `c`), and the outer Pareto k-hat fields of the
  joint fit (`pareto_k`, ...).

- `subspace_debias`: present only when `control$subspace_debias` was
  set.

## Details

The fit is a one-arm fit on the joint nested-Laplace door
([`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)):
the response is the arm and each covariance block is latent blocks of
it. A correlated block (`(1 + x | g)`) is one `miid` block, a full
`Sigma = L L'` whose outer axes are the log-Cholesky coordinates of its
lower Cholesky factor (the log-diagonal and the strictly-lower entries
of `L`, `c(c+1)/2` values for a `c`-coefficient block), which keep
`Sigma` positive definite for every coordinate. Each coefficient of an
uncorrelated block (`(1 + x || g)`), and a scalar `(1 | g)` term, is a
one-field `miid` block whose one axis is its log standard deviation. The
joint door lays the outer grid at the posterior, screens and refines it,
and solves the inner Laplace approximation at every cell; its settings
reach it through `control`.

Each cell carries weight proportional to its measure times
`exp(log_marginal(Sigma_k) + log_prior_theta(theta_k))`. The reported
median and 2.5\\ cells of the grid (the joint door's within-cell read);
the `mean` and `sd` columns are the weighted moments.

By default (`hyperprior = "proper"`) each block carries the
weakly-informative PC + LKJ hyperprior of
[`re_cov_pc_lkj_prior()`](https://gillescolling.com/tulpa/reference/re_cov_pc_lkj_prior.md)
(PC prior on each marginal SD via `prior_sigma`, LKJ prior on each
correlated block's correlation matrix via `eta`), in the block's own
coordinates with the exact change-of-variables Jacobian.
`hyperprior = "flat"` makes it the zero function, flat in log(theta);
that prior is improper, so the fit then reports no evidence
(`log_evidence_declined_axes` names the outer axes without a proper
density). Its support is a prior choice: each block's coordinates are
integrated flat over the span the placed nodes tile (`axis_support`),
and refinement resolves that span without following the posterior past
it, since a marginal likelihood that stays level as a standard deviation
goes to zero leaves the flat posterior's tail undecayed. A custom
`log_prior_theta` replaces either default when the model has exactly one
outer block (one correlated term, or one scalar term); a density over
the stacked coordinates of several blocks couples axes the joint door
integrates as separate blocks and is refused, and each block's prior is
then stated as its `logchol_prior` on
[`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md).

`theta_hat` and `map` are the empirical-Bayes estimate: the mode of the
same log marginal plus log prior in the stacked coordinates, the
estimate
[`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)
reports on the same data. A mode is not invariant under a change of
coordinates, so `theta_hat` is the mode in log-Cholesky coordinates (log
standard deviations and the strictly lower Cholesky entries), and `map`
is the covariance read off at that point, not a mode in `(sigma, rho)`.
Where `theta_hat` sits on the boundary of the covariance (a standard
deviation at the lower end of its search bracket, the case
[`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)
warns about as a singular fit), the hit is recorded in
`theta_hat_boundary` without a warning: the posterior summaries
integrate over the covariance and do not rest on that one point.

## References

Rue, Martino & Chopin (2009). Approximate Bayesian inference for latent
Gaussian models by using integrated nested Laplace approximations.
*JRSS-B* 71(2):319-392. Lewandowski, Kurowicka & Joe (2009). Generating
random correlation matrices based on vines and extended onion method.
*Journal of Multivariate Analysis* 100(9):1989-2001.

## See also

[`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
for the door the fit runs on;
[`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)
for the plug-in estimate;
[`tulpa_re_cov_gibbs()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_gibbs.md)
for the exact sampler.

## Examples

``` r
# \donttest{
set.seed(1)
G <- 20L; per <- 12L; n <- G * per
grp <- rep(seq_len(G), each = per); x <- rnorm(n)
b <- cbind(rnorm(G, 0, 0.7), rnorm(G, 0, 0.5))     # random intercept + slope
eta <- -0.2 + 0.5 * x + b[grp, 1] + b[grp, 2] * x
y <- rbinom(n, 1L, plogis(eta))
re_term <- list(idx = grp, n_groups = G, n_coefs = 2L, Z = cbind(1, x),
                correlated = TRUE)
fit <- tulpa_re_cov_nested(y, rep(1L, n), cbind(1, x), re_term,
                           family = "binomial")
fit$Sigma_mean        # marginalized RE covariance
#>             [,1]        [,2]
#> [1,]  0.42550794 -0.03454383
#> [2,] -0.03454383  0.24648897
# }
```
