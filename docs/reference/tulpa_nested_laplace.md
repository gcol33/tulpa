# Nested Laplace approximation for latent Gaussian models

Generic outer-grid nested Laplace driver. Builds a grid over the
hyperparameters of one latent prior block or a list of them (spatial,
temporal, iid, custom), runs an inner Laplace at each grid point with
warm-starting, and integrates over the grid to give proper
hyperparameter marginals. The fit is the one-arm fit of
[`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md):
its outer axes are labelled by block, `b<k>.<hyperparameter>` (`b1.tau`
for the precision of the first block), a single block included.

Supported priors:

- Spatial (areal): `"icar"` (1D grid on tau), `"bym2"` (2D on (sigma,
  rho)), `"car_proper"` (2D on (tau, rho); rho lives in the eigenvalue
  interval (1/lambda_min, 1/lambda_max) of `D^{-1} W`).

- Spatial (continuous): `"nngp"` (2D on (sigma2, phi_gp)), `"hsgp"` (2D
  on (sigma2, lengthscale)).

- Temporal: `"rw1"`, `"rw2"` (1D grid on tau), `"ar1"` (2D on (tau,
  rho))

- SPDE continuous spatial: see `cpp_nested_laplace_spde()` (separate
  entry, rebuilds Q via SPDE Q-builder).

## Usage

``` r
# S3 method for class 'tulpa_nested_laplace'
print(x, ...)

tulpa_nested_laplace(
  y,
  n_trials,
  X,
  prior = NULL,
  spec = NULL,
  data = NULL,
  re_idx = NULL,
  n_re_groups = 0L,
  sigma_re = 1,
  family = "binomial",
  phi = 1,
  offset = NULL,
  likelihood = NULL,
  hyperprior = c("proper", "flat"),
  beta_prior = NULL,
  control = list(),
  weights = NULL
)
```

## Arguments

- x:

  A nested-Laplace fit.

- ...:

  Ignored.

- y:

  Response vector.

- n_trials:

  Trial sizes (binomial). Pass `1L`-vector otherwise.

- X:

  Fixed-effects design matrix.

- prior:

  A list describing the latent prior block. Required field `type` one of
  {"icar", "bym2", "car_proper", "rw1", "rw2", "ar1"}. Type-specific
  fields:

  - icar: `spatial_idx`, `n_spatial_units`, `adj_row_ptr`,
    `adj_col_idx`, `n_neighbors` (CSR adjacency, 0-based); optional
    `tau_grid`.

  Any block accepts an optional `svc_weight`, one weight per
  observation, which makes it a varying coefficient: observation `i`
  contributes `svc_weight[i] * f_i` instead of `f_i`, where `f_i` is the
  block's field at that row (`z[spatial_idx[i]]` for an areal block,
  `(A u)_i` for an SPDE one). Absent, the field enters unweighted.

  - bym2: same adjacency; `scale_factor`; optional `sigma_grid`,
    `rho_grid`.

  - car_proper: same adjacency; optional `tau_grid`, `rho_grid`,
    `rho_bounds = c(lower, upper)` (defaults to (0, 1)).

  - rw1/rw2: `temporal_idx` (1-based), `n_times`; optional `tau_grid`,
    `cyclic` (default FALSE).

  - ar1: `temporal_idx`, `n_times`; optional `tau_grid`, `rho_grid`
    (each `rho_grid` value strictly inside (-1, 1)).

  An `icar`, `bym2`, `car_proper` or `nngp` block may carry `projector`,
  an `N x n_spatial_units` (`N x n_spatial` for `nngp`) matrix (dense or
  a Matrix sparse matrix), in place of `spatial_idx`: observation `i`
  then receives `(A z)_i`, so restricted spatial regression is
  `A = S P_perp` with `S` the observation-to-unit incidence. The block
  is fitted by the multi-block driver, alone or in a list of blocks. An
  intrinsic field's level is placed from `A 1`: removed with no fold
  where it is zero, folded into the intercept where it is the intercept
  column, otherwise left to the augmentation. The `nngp` and
  `car_proper` priors are proper and carry their level themselves.

  Grids of a two-axis type (`bym2`, `car_proper`, `ar1`) are PAIRED when
  both are supplied: the i-th entries of `tau_grid` / `sigma_grid` and
  `rho_grid` form the i-th outer-grid cell, so the two must have equal
  length, and a tensor grid is written as
  [`expand.grid()`](https://rdrr.io/r/base/expand.grid.html) columns. A
  single supplied axis is kept as an axis (its distinct values) and
  crossed with the default of the other.

  A default grid axis is a starting axis, not a hard ceiling: for `icar`
  (`tau_grid`) and `bym2` (`sigma_grid`) a posterior mode that rails a
  boundary node (`pareto_k_regime = "collapsed_edge"`) triggers one
  mode-Hessian recenter-and-refit, reported through
  `outer_grid_placement` / `outer_grid_recenter_declined` – see
  [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)'s
  return docs. An axis the caller pinned is never moved; mark a grid
  your own code defaulted with
  [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
  to keep the recenter live on it.

- spec:

  Optional `tulpa_temporal` or `tulpa_spatial` spec object (output of
  [`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md),
  [`temporal_rw2()`](https://gillescolling.com/tulpa/reference/temporal_rw2.md),
  [`temporal_ar1()`](https://gillescolling.com/tulpa/reference/temporal_ar1.md),
  [`spatial_car()`](https://gillescolling.com/tulpa/reference/spatial_car.md),
  [`spatial_bym2()`](https://gillescolling.com/tulpa/reference/spatial_bym2.md),
  etc.). When supplied alongside `data`, the `prior` list is built
  automatically via
  [`prior_from_spec()`](https://gillescolling.com/tulpa/reference/prior_from_spec.md)
  – pass either `prior` or `spec`, not both.

- data:

  Data frame used to validate `spec` and resolve time/group/site
  indices. Required when `spec` is supplied.

- re_idx:

  Optional 1-based RE group index per obs (defaults to no RE).

- n_re_groups:

  RE group count (default 0).

- sigma_re:

  RE standard deviation (default 1).

- family:

  `"binomial"`, `"poisson"`, `"neg_binomial_2"`, etc.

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

  Optional per-observation offset added to the linear predictor (length
  `length(y)`), as an [`offset()`](https://rdrr.io/r/stats/offset.html)
  term in a model formula. Every single- and multi-block kernel carries
  it, and `fitted_eta` includes it.

- likelihood:

  Optional model-supplied likelihood, replacing the built-in `family`.
  Pass an external pointer to a `tulpa::NestedLikelihood` (built in a
  model package's own C++ from a `LikelihoodSpec`); the inner Laplace
  solve then reads the per-observation score, Fisher weight, and
  log-likelihood from that spec instead of `family`, so `family`/`phi`
  are ignored. Used by model packages to fit a custom response without
  adding a family to tulpa – for example tulpaObs threads its
  marginalized single-season occupancy likelihood (a scaled Bernoulli,
  with the latent occupancy state integrated out) through this. Default
  `NULL` (use `family`).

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

- beta_prior:

  Optional Gaussian prior on the fixed effects, `list(mean = , sd = )`
  (or
  [`prior_normal()`](https://gillescolling.com/tulpa/reference/prior_distributions.md)),
  each scalar or of length `ncol(X)`; `sd = Inf` leaves a coefficient
  unpenalized. Every grid cell is solved under it. `NULL` (default)
  takes the engine default `N(0, 2.5^2)`, as in
  [`tulpa_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_laplace.md)
  and [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md).

- control:

  Optional list of perf/numerical tuning knobs (statistical arguments
  stay top-level), following the `control` convention of
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md).
  Recognised elements (defaults in parentheses):

  - `max_iter` (`50L`), `tol` (`1e-6`) – inner Newton iteration budget
    and tolerance.

  - `n_threads` (`1L`) – inner-loop OpenMP threads.

  - `n_threads_outer` (`1L`) – concurrent outer-grid cells, each
    retaining its own Newton state. Equal-order CUDA factors can share
    batched launches.

  - `x_init` (`NULL`) – warm-start for the first grid point's inner
    solve.

  - `keep_grid_hessians` (`TRUE`) – when `TRUE`, retain per-grid-point
    fixed-effects marginal Hessian \\H\_\beta\\ and mode \\\hat{\beta}\\
    on the return list as `$grid_hessians` (list of dense \\p\times p\\
    matrices) and `$grid_modes` (list of length-\\p\\ vectors). Used
    downstream by simplified-Laplace (SLA) callers to assemble
    skew-aware marginals – see the cumulant pooling in
    [`rubins_pool()`](https://gillescolling.com/tulpa/reference/rubins_pool.md).

  - `diagnose_k` (`TRUE`), `k_samples` (`500L`) – compute the outer
    Pareto-\\\hat{k}\\ accuracy diagnostic (`$pareto_k`) by importance
    sampling the hyperparameter posterior against the Gaussian proposal
    fitted to the grid, drawing `k_samples` extra inner-marginal
    evaluations. `k_samples` is a precision knob: the GPD tail size is
    held at the fraction the default budget implies, so a larger budget
    sharpens the same k-hat instead of moving it to a deeper quantile of
    the weight distribution (gcol33/tulpa#631). `k_tail_points`
    overrides that tail size directly (capped at 20% of the draws).
    Scored as
    [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
    scores it; an axis without a guessable coordinate is declined with
    the grid's quadrature ESS as the fallback diagnostic. See
    [`tulpa_psis()`](https://gillescolling.com/tulpa/reference/tulpa_psis.md).

  - `diagnose_skew` (`TRUE`), `skew_idx` (`NULL`) – compute the
    inner-Laplace skewness diagnostic (`$inner_skew`, gamma_3, Rue
    Martino & Chopin 2009 Sec 3.2.3) at the fitted MAP grid cell: one
    extra Newton solve, scoring the `p` fixed-effects latent indices by
    default (pass `skew_idx`, 1-based latent indices, to score
    additional ones, e.g. specific spatial units – the full latent field
    is not scored by default since it costs one linear solve per index).
    This is the complementary layer to `diagnose_k`: the outer
    diagnostic scores the hyperparameter-grid integration around a FIXED
    inner Laplace, this scores whether that inner Gaussian approximation
    is itself a good fit to the latent-field conditional posterior. See
    [`diagnostics()`](https://gillescolling.com/tulpa/reference/diagnostics.md)
    for the combined whole-fit verdict.

  - `within_cell` (`"log_quadratic"`) – the WITHIN-CELL construction the
    reported per-axis hyperparameter intervals are read with. The outer
    grid's weights say how much mass each cell holds; they do not say
    how it is spread inside the cell, and a quantile needs both.
    `"log_quadratic"` joins each row's node log densities by overlapping
    quadratics, exact for a Gaussian at any spacing, and continues the
    end quadratic past the outer node instead of stopping at the box
    edge; it runs on the rows that resolve their own conditional
    (`h / sd <= 2`) and reads every other row as boxes, declining to
    `"box_uniform"` where no row qualifies. `"box_uniform"` puts the
    cumulative FULL mass at each cell EDGE and interpolates between
    edges; `"chord"` puts the cumulative MID-mass at each cell
    coordinate and interpolates between coordinates. The default moved
    from `"box_uniform"` at gcol33/tulpa#932: a placed axis sits at 1.25
    posterior SDs per cell, where the box read is narrow by
    construction, and against dense references of a two-arm ICAR fixture
    the log-quadratic read's summed error is 0.038 against the box
    read's 0.110 on the same grids. `outer_grid_h_over_sd` is how wide a
    cell is on each axis, and `theta_within_cell` is what each axis was
    actually read with. Only a `"density"` support admits the box and
    log-quadratic reads – a CCD design, a locally refined grid and a
    posterior sample are not cell partitions that tile – and an axis
    they decline on reports the read that ran with a reason rather than
    erroring. Nothing else moves: point estimates, moments, draws and
    weights are untouched.

  - `skew_correct` (`TRUE`) – consume the inner-Laplace expansion
    instead of only grading it: report each admitted coefficient at its
    posterior mean and its Cornish-Fisher marginal quantiles at its own
    `gamma_3`, from [`coef()`](https://rdrr.io/r/stats/coef.html) /
    [`summary()`](https://rdrr.io/r/base/summary.html) /
    [`confint()`](https://rdrr.io/r/stats/confint.html) and the
    fixed-effect draws, wherever the combined inner band says the
    leading-order expansion is in its regime, and the mode mixture with
    its quantiles everywhere else. The mean is the mixture over outer
    cells of each cell's leading-order posterior mean, mode + (1/2)
    Sigma A' (l”' \* s) (Rue, Martino & Chopin 2009, eq. (22): the
    centre `gamma_1 + gamma_3 / 2` in posterior SDs), which the mode is
    not under a skewed conditional; `$grid_mean_shift` holds each cell's
    shift. Modes and weights are untouched, so a fit run with it off
    reports the mode mixture it reported before. A coefficient whose
    location term could not be formed declines rather than reading it as
    zero. The band that bounded the relocation itself
    (`centre_unreliable`) is off (`Inf`): scored over seven fixtures
    with an exact reference, every finite cutoff declines the
    coefficients the correction helps most, because a large centre
    carrying a small `gamma_3` is uniformly weak correlation rather than
    an expansion out of its regime. `$skew_correction` records the
    per-coefficient `gamma_3`, `gamma_1` and the centre they form, the
    band, the inner importance k-hat, the combined band, the eligibility
    and the reason behind it; the `skew_applied` attribute on
    [`summary()`](https://rdrr.io/r/base/summary.html) /
    [`confint()`](https://rdrr.io/r/stats/confint.html) records what was
    actually used at the requested level. RMC fit a skew normal here
    instead; the series correction is the same-order alternative, and
    unlike a skew normal its skewness does not saturate inside the band
    it is applied on.

    MEASURED. Against exact quadrature quantiles of rare-event
    binomial-logit posteriors it cuts total absolute endpoint error
    69.2%, improving both endpoints in every case. Scored over the WHOLE
    marginal – paired CRPS against the exact posterior in a
    400-replicate prior-predictive experiment – it reads -0.01643
    against the uncorrected Laplace at t = -1.89, essentially all of the
    -0.01662 the exact posterior itself achieves, and its PIT re-enters
    the simultaneous SBC band. Applied about the Laplace mode instead of
    about `gamma_1 + gamma_3 / 2` the same reshaping scored +0.00775 at
    t = +3.54, a net loss; the location term is what supplies that
    centre.

    IT IS ON BY DEFAULT, so
    [`summary()`](https://rdrr.io/r/base/summary.html) /
    [`confint()`](https://rdrr.io/r/stats/confint.html) on a
    nested-Laplace fit report the corrected quantiles wherever the
    combined inner band admits the coefficient; `skew_correct = FALSE`
    restores the uncorrected report exactly. Scored against the mixture
    read a correction-off fit gives, the flip is t = -1.895 on the
    rare-event intercept and -3.765 / -3.201 on the small-group
    Bernoulli design. Across twelve model classes read off one solve per
    seed, pooled 95% coverage moves 0.9510 -\> 0.9542 at a standard
    error of 0.0070, with every class inside the acceptance the shipped
    gates use. A fit the correction cannot help – a coupled one, whose
    location term is unreachable – reports what it reported before, to
    the bit.

  - `subspace_debias` (`FALSE`) – latent Metropolis correction, supplied
    as `TRUE` or a list. `method = "fast"` (default) samples the true
    joint density on the Gaussian conditional-mean surface of the
    selected coordinates, carries Gaussian nuisance conditionals, and
    keeps Laplace cell weights (Tier 2). Its empty selection consumes no
    randomness. `method = "exact"` proposes the full latent vector: a
    symmetric move in the selected coordinates and a fresh Gaussian
    conditional nuisance draw. The joint proposal density enters the MH
    ratio, and rejection retains the complete state. Each cell's kernel
    targets `p(x | theta_k, y)`. Independent full-dimensional t
    importance samples estimate the ratio of the true latent integral to
    its Laplace approximation. Independent pilots calibrate the particle
    count using the shared IS settings; the final unbiased integral
    estimate reweights the cell. The existing PSIS k diagnostic and gate
    assess the stratified joint correction. Finite importance and
    outer-grid errors remain, so the nested result stays Tier 2. Hard
    constraints and unusable Cholesky factors decline explicitly. Choose
    one of this exact composition and `cila`. Other settings are `band`
    (default `"ok"`), `idx` (explicit selected indices), `closure` /
    `closure_max` (precision-graph neighbours), `n_iter` (recorded
    sweeps), `warmup`, `thin`, and `n_draws` (reported mixture rows).
    The selector reads `diagnose_skew`'s per-index bands. The correction
    re-solves the settled grid. `$subspace_debias` records the selected
    set, targets, acceptance, IS diagnostics and decline reason. An
    applied exact correction retains each full latent chain, its cell
    mode and paired row indices;
    [`tulpa_posterior_draws()`](https://gillescolling.com/tulpa/reference/tulpa_posterior_draws.md)
    samples those rows.

  - `cila` (`FALSE`) – corrected integrated Laplace, the second
    inner-layer debias (after Lai, Margossian and Sheldon,
    arXiv:2605.20345). Where `subspace_debias` samples a selected
    Gaussian-conditioned subspace, this selects nothing: at every outer
    cell it draws `n_points` points from the whole inner Gaussian,
    weights each by the exact joint density it came from, and reports
    the weighted particles. Increasing particle effort corrects
    integration within each fixed cell; finite outer-grid error remains.
    This fit remains Tier 2. `TRUE` takes the defaults; a list overrides
    `n_points` (`1024L`), `variant` (`"qmc"`, a Sobol net; `"is"` for
    iid draws, `"rqmc"` for the net under `n_shift` random shifts),
    `n_shift` (`8L`), `n_draws` and `seed`. Below 512 points a cell's
    particle set is too coarse to be a marginal at all and the request
    is refused. The corrected per-cell masses become the fit's own
    `weights` / `log_marginal` and `weights_source` reports `"cila"`;
    the pre-correction pair is kept as `$cila$laplace`. A cell whose
    inner solve factorized sparsely draws through the CHOLMOD factor's
    own triangular and permutation solves; an LDL' factor has no square
    root to draw with and is declined with `"sparse_factor_not_ll"`.

  - `auto_recenter` (`TRUE`) – outer-grid placement. `TRUE` runs the
    placement pass of
    [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md):
    it re-centres the movable default axes on the posterior mode and
    refits when the grid either RAILS (an axis's own marginal is maximal
    at one of its own endpoints) or does not RESOLVE its posterior (an
    axis's node spacing exceeds 2 posterior SDs in its own coordinate).
    Both tests read the weights the fit already stored, so a grid that
    brackets and resolves its mode costs nothing beyond them; when the
    pass does fire it is a second full grid solve plus a
    finite-difference mode/Hessian stencil. `FALSE` places no axis and
    records `outer_grid_recenter_declined = "auto_recenter_disabled"`.
    It governs placement only: the refinement passes still add levels to
    an axis as `axis_refine` allows, and the at-mode pass can add them
    beyond the declared span. `axis_refine = "none"` together with
    `FALSE` integrates the grid exactly as given. Any other value is an
    error.

    Measured over 200 fixed-truth seeds on each of six configurations
    (icar chain / icar lattice / rw1 / bym2 / iid / nngp), the
    rail-or-resolve rule moves mean \|coverage - nominal\| from 0.043 to
    0.030 at the 95% level, 0.171 to 0.084 at 80% and 0.243 to 0.129 at
    50% against re-centring on a rail alone, at 0.63 times the 95%
    interval width and 0.76 times the median bias, for 1.71 times the
    wall clock.

  - `max_grid_cells` (`NULL`, no ceiling) – a ceiling on a multi-block
    outer grid's cell count, one inner Newton solve per cell; a grid
    past it is refused before any solve, naming the axes that produced
    the count. Unset, a grid of any size is solved, and one past 2048
    cells is announced with a warning first.

  - `checkpoint` (`list(path =, resume =)`) – grid-cell checkpoint /
    resume. Each solved outer cell is appended to `path`, keyed by its
    hyperparameter coordinate; `resume = TRUE` loads the finished cells
    and solves only the rest, and a fingerprint mismatch (different
    data, settings or grid) errors rather than resuming onto a stale
    result. See `?tulpa_nested_laplace` "Checkpoint / resume".

  - `progress`, `progress.every`, `progress.file`, `progress.throttle` –
    the outer-grid progress reporter: whether to print, how often (in
    cells), where to, and the minimum seconds between lines.

  - `prune` (`TRUE`), `prune_tol` (`1e-4`), `screen_iters`
    (`.NL_SCREEN$iters`, 2 – the depth gcol33/tulpa#640 measured the
    screen down to) – cheap-pass screening of the outer grid. The driver
    first sweeps the lattice running a `screen_iters`-step inner Newton
    per cell, each warm-started from the previous screened cell's
    quasi-mode, computes a screening Laplace log-marginal,
    softmax-normalises it, and skips the full inner Newton on every cell
    whose screened weight is below `prune_tol`. The neighbour warm-start
    keeps each cheap mode near its cell's own mode, so the cheap ranking
    tracks the full-solve ranking even where the latent mode moves
    across the grid. Cell-dependent basis loadings use the full
    `max_iter` budget and the fit's ordinary inner convergence
    tolerance, since their warm-start coordinates change between cells.
    Pruned cells get `log_marginal = -Inf`, `n_iter = 0` and inherit the
    pilot mode; the pilot cell is never pruned, and at least
    `prune_min_keep` cells (5) are solved in full whatever the tolerance
    says – the highest-ranked dropped cells are restored up to that
    floor, because the outer grid placement pass reads a
    finite-difference curvature off the cells that were SOLVED and a
    kept set of one carries none. After the full pass the posterior mass
    the dropped cells may carry is bounded by lifting each by the worst
    screening error measured on a kept cell
    (`prune_dropped_mass_bound`); past 1% the driver solves the dropped
    cells that contribute most to it until it is under 1%
    (`prune_n_repaired`), and a safety gate falls back to the full grid
    (with a warning) if the bound still fails. The bound assumes a
    dropped cell is screened no worse than the worst kept one. On by
    default (gcol33/tulpa#925); `FALSE` solves every cell. `prune_tol`
    must be a finite numeric in `[0, 1)` and `screen_iters` a single
    integer `>= 1`; both are validated whatever `prune` says. The screen
    is the one
    [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
    runs.

  - `prune_log_gap` (unset) – the screening cut stated in nats instead
    of as a normalised weight: keep every cell within this many nats of
    the best screened cell. `prune_tol` is a weight, so what it cuts at
    is the gap `-(log(prune_tol) + log(Z))`, and the whole range a
    caller would type (`1e-3` to `1e-12`) is 7 to 28 nats of it – on an
    outer surface whose log-marginal spans thousands of nats every
    setting returns the same kept set. Stating the gap directly keeps
    the knob's resolution wherever the surface is steep. It reaches the
    kernel as `prune_tol = exp(-gap)`, so the realised cut is the
    requested gap less `log(Z)`, at most `log(n_grid)` nats narrower;
    the fit reports the realised value. Setting both this and
    `prune_tol` is an error – they state one cut in two units.

  - `fitted_var` (`TRUE`) – fill the per-row predictive variance
    `fitted_eta_var`, the companion of `fitted_eta` a caller
    marginalises the per-row linear predictor with. It costs one
    back-solve per distinct loading vector per cell, which on a design
    with few repeated rows is the dominant cost of a cell, so a caller
    reading only `fitted_eta` or the coefficient summaries sets `FALSE`
    and the fit then carries no `fitted_eta_var`. Every block reports
    it, the NNGP, HSGP, SPDE and spatiotemporal fields included, each
    read off its cell's own precision at the mode.

  - `var_of_means_consistency` (`TRUE`) – the consistency pass of
    [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md):
    a field SD (`tau` of an `icar`, `rw1` or `rw2` block, `sigma` of an
    `iid`, `bym2` or `spde` block) whose marginal has collapsed onto too
    few nodes to carry a spread has levels added in every row of the
    other axes that holds the posterior until it resolves, and the new
    cells are solved and carried like the rest
    (`var_of_means_consistency_info` records the pass). Other axes keep
    the nodes they were laid on.

  - `adaptive_grid` (`FALSE`), `adaptive_grid_edge_thresh` (`0.02`),
    `adaptive_grid_max_passes` (`1L`) – the opt-in boundary / interior
    pass, on the same axes.

  - `integration` defaults to `"aghq"` for local/regional HSGP fields
    and pairs of local/regional NNGP blocks with freely extending axes.
    Other multiscale layouts use `"qmc"`. The ordinary default is
    `"grid"`. For NNGP pairs, the variance coordinates use the sum and
    allocation of the two exponential-reference semivariances at the
    root mean square distance between sites. The other coordinates are
    the two correlation lengths. For HSGP fields it uses nested
    Genz-Keister quadrature in jointly standardized coordinates. A
    smooth logit shift centres the regional prior-CDF coordinates at
    their placement posterior medians. A normal quantile transform maps
    their endpoints to infinity. A joint affine map uses the placement
    posterior mean and covariance in these coordinates.
    Observation-space HSGP sums use separable regional prior-CDF
    coordinates and nested Patterson rules, preserving repeated spectral
    projections. Additional HSGP and independent Gaussian blocks use
    mode-scaled log coordinates. Every varying axis must freely extend.
    With `"aghq"`, grids seed placement and integration covers the
    positive prior support. The local mode and covariance use the
    regional marginal evaluated with a five-point regional rule.
    Posterior contours two log-density units below that mode set a
    smooth per-side scale on each whitened coordinate. The transport
    includes its Jacobian and preserves both infinite tails.
    Dimension-adaptive Smolyak refinement reuses every solved node. Its
    combination of tensor cubic splines interpolates the log posterior
    ratio. Exponentiating that interpolant supplies positive posterior
    mass. Positive recombination fits conditional Gaussian CDFs,
    fixed-effect moments and hyperparameter moments to the interpolated
    posterior. Matrix scaling couples these conditional-cell masses to
    the continuous hyperparameter read. Hyperparameter draws condition
    on this positive coupling. `quad_max_level` (`5L`, between three and
    five) bounds nested refinement. Normal-rule sizes are 1, 3, 9, 19
    and 35; bounded-rule sizes are 1, 3, 7, 15 and 31. `quad_read_nodes`
    (`65536L`, divisible by eight) starts inexpensive shifted Sobol
    reads of the log spline through a seven-degree Student proposal on
    the Gaussian axes, with twice the fitted covariance. A stalled read
    refits its proposal once per grid; independent shifts check the
    refit. Each doubling tests whether uncertainty decreases at the
    sampling rate. `quad_read_max_nodes` (`524288L`, divisible by eight)
    bounds each read. The sampling-rate forecast at that bound directs
    refinement when a larger read cannot close the remaining error
    budget. A stalled read directs work to grid refinement. Reads use no
    inner solves. A coarse read fits the proposal moments; independent
    full reads check its precision once the quantile interpolation
    budget is resolved, independently of the evidence target. Read
    uncertainty uses a simultaneous delete-scramble quantile envelope.
    `quad_tol` (`0.05` posterior SD) and `quad_evidence_tol` (`0.02`
    nats) control refinement. The quantity with the largest error
    relative to its target directs both read allocation and grid
    refinement. Two attained evidence budgets give a log Bayes factor
    budget of 0.04 nats. Quantile indicators include changes in
    posterior CDFs from active subspaces, conditional-mixture resolution
    and shifted-read uncertainty. Evidence is the positive interpolant
    integral. Its indicator combines active differential integrals,
    their discrepancy from that integral, and shifted-read uncertainty.
    Three refinements precede a finite estimate. `outer_quadrature`
    records the estimates, unique solve count, index set and refinement
    history.

    `"user"` uses `outer_design = list(points =, weights =)`. `points`
    is a finite numeric matrix with the fitted outer-axis column names;
    columns may be reordered. Values use the kernel's physical
    coordinates. Weights are finite, nonnegative integration masses in
    the axes' integration coordinates (log coordinates for positive
    scale axes). They multiply the stored joint density including its
    hyperprior. They need not sum to one. Supplying `outer_design`
    selects `"user"` when `integration` is omitted. Evidence, summaries
    and predictions use these same weighted cells.

    `"qmc"` integrates continuous hyperparameters with quasi Monte Carlo
    importance quadrature in transformed coordinates. Each free
    covariance block uses its declared grid coordinates for the
    proposal. A mixture of diagonal product Student distributions is
    fitted to the placement grid and is adapted in two pilot rounds. The
    final points carry inverse-proposal-density weights. `qmc_nodes`
    (`65536L`) bounds the final proposal count; each pilot proposes at
    most `1024L` points. Independent scrambled sequences grow in blocks
    until the estimated error in log evidence (nats) and every reported
    hyperparameter and fixed-effect quantile (posterior SD units) is
    below `qmc_tol` (`0.05`). Hyperparameter errors use the proposal
    coordinates, so unbounded range axes use their finite log-coordinate
    SD. This design follows separate variance arms without crossing each
    new axis level with every other axis. Axes whose nodes the caller
    supplied retain their integration bounds; points outside those
    bounds carry zero mass and are discarded. The reported `outer_qmc`
    contains the proposal, evaluation count, effective sample size,
    error estimates, stopping history and convergence flag. A
    simultaneous 95% Student-t critical value calibrates the endpoint
    family and evidence. Scramble residuals of pooled CDFs supply
    simultaneous probability bands. Empirical CDF bands include every
    knot. Inverting each band gives endpoint uncertainty on the
    corresponding parameter's scale. The relative normalizer uncertainty
    is transformed through the logarithm to bound evidence uncertainty.
    A stopping candidate and the point ceiling receive the complete
    fixed-effect check. Earlier history entries record `complete = 0`
    and `error = Inf` when a failed hyperparameter or evidence criterion
    makes that check unnecessary; `hyper_error` retains the
    hyperparameter result. The importance points receive full inner
    solves. The placement grid uses the pruning controls.

  - `axis_refine` (`NULL`) – per-axis override of how far those axes may
    be moved, named by the grid's axes (`"b1.tau"`): `"none"`,
    `"densify"` (inside the declared span) or `"extend"`. Nodes the
    caller wrote down densify by default and an engine-placed axis
    extends, as in
    [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md).

- weights:

  Optional non-negative likelihood weights, one per observation.

## Value

A list with:

- `theta_grid`: matrix or vector of grid hyperparameter values.

- `log_marginal`: log p(y, mode \| theta_k) at each grid point.

- `weights`: integration weights normalising to sum 1.

- `theta_mean`, `theta_sd`: posterior moments per hyperparameter. A
  range or precision moment that diverges is `Inf`: a precision under
  the PC prior on its SD keeps the prior's `tau^(-3/2)` tail, so it has
  neither a mean nor an SD. `moment_existence` records each such axis's
  prior tail, likelihood boundary decay, fixed or bounded support, and
  the reason for its moment-existence result. `theta_log_mean` and
  `theta_log_sd` retain the finite log-range moments.

- `n_iter`: inner Newton iterations per grid point.

- `modes`: matrix `[n_grid x n_x]` of inner modes, when stored.

- `pareto_k`, `pareto_k_is_ess`: outer Pareto-\\\hat{k}\\ and its
  importance-sampling ESS (`NA` when not computed for the grid; see
  `control$diagnose_k`).

- `pareto_k_proposal_source`, `pareto_k_first_pass`: which proposal
  family the reported k-hat came from (the outer k-hat is scored against
  several candidates and the best is kept), and the k-hat of the FIRST
  pass – the proposal exactly as this backend placed it, before any
  candidate refined or replaced it. A large gap between the two says the
  nodes are badly scaled around the hyperparameter posterior even though
  the verdict is fine; no gap says the placement was already right.

- `inner_skew`, `inner_skew_idx`, `inner_skew_dropped`: the
  inner-Laplace skewness diagnostic (gamma_3) at each scored latent
  index and its 1-based index, plus a count of (index, observation)
  contributions dropped for a non-finite third derivative (see
  `control$diagnose_skew`).

- `timing`: named numeric of wall-clock seconds (`total`, `setup`,
  `grid`, `postproc`, `diagnostics`); the `grid` phase is the inner
  Laplace pass that scales with grid size. Surfaced one-line in `print`.

- `checkpoint_n_loaded`: present when `control$checkpoint` is set – the
  number of outer-grid cells this fit read back from the checkpoint file
  instead of solving, over every grid it solved (a recentred refit and
  refinement rounds included). `0` on a fresh run.

- `prune_cheap_log_marginal`, `prune_mask`, `prune_n_pruned`,
  `prune_tol`: present when the grid was screened and the safety gate
  did not trip – the cheap-screen log-marginal per cell (the truncated
  solve's value plus half its Newton decrement, the second-order
  estimate of the converged value the cells are ranked by; the decrement
  itself is `prune_screen_decrement`), the logical mask of pruned cells,
  the pruned-cell count, and the threshold actually applied.

- `prune_log_gap_cut`, `prune_cheap_lm_spread`, `prune_min_keep`,
  `prune_n_floor_restored`: the same screen read on the scale it
  operates on – how many nats below the best screened cell the tolerance
  cut at, how many nats the screened surface spans, the kept-cell floor
  applied, and how many cells that floor put back. A cut that is a
  sliver of the spread is a tolerance with no resolution on this grid.

- `prune_dropped_mass_bound`, `prune_n_repaired`, `prune_gate_mass`: the
  posterior mass the dropped cells may carry, with each lifted by the
  worst screening error measured on a kept cell; how many dropped cells
  the driver solved in full to bring that under the gate; and the gate.

- `prune_fallback_triggered`, `prune_fallback_reason`: present only when
  the gate did trip; the rest of the fit is then the full-grid result
  and the reason string records which check fired.

- `prior`: echoed input.

## Details

[`print()`](https://rdrr.io/r/base/print.html) shows the integrated
hyperparameters, the outer-grid size, the outer Pareto-\\\hat{k}\\
diagnostic when present and the wall-clock timing line
(`"fit in 5h 25m (grid 2h 09m)"`) when `fit$timing` is attached, then
the fixed effects.

## Computation device

`control$device` is `"auto"`, `"cpu"`, or `"cuda"`. CUDA routes are
provided by the tulpaGPU package (<https://gcol33.r-universe.dev>),
loaded when a fit asks for `"auto"` or `"cuda"`. The default `"auto"`
uses CUDA for registered operations above their measured size crossover
when tulpaGPU is installed, and the CPU otherwise. `"cuda"` requests
CUDA for each registered operation and errors with the reason when
tulpaGPU, its device, or a library is unavailable. Host inference stages
run on CPU. The fit's `device$stages` table records CPU and CUDA call
counts per stage; [`print()`](https://rdrr.io/r/base/print.html) and
[`diagnostics()`](https://gillescolling.com/tulpa/reference/diagnostics.md)
report these stages.

## References

Rue, Martino & Chopin (2009). Approximate Bayesian inference for latent
Gaussian models by using integrated nested Laplace approximations.
*JRSS-B* 71(2):319-392.

## Examples

``` r
# \donttest{
set.seed(1)
S <- 30L                                   # spatial units arranged in a chain
nb <- lapply(seq_len(S), function(s) setdiff(c(s - 1L, s + 1L), c(0L, S + 1L)))
nn <- lengths(nb)
field <- as.numeric(scale(cumsum(rnorm(S, 0, 0.4))))   # smooth spatial field
idx <- rep(seq_len(S), each = 6L); n <- length(idx); x <- rnorm(n)
y <- rbinom(n, 1L, plogis(-0.2 + 0.6 * x + field[idx]))
prior <- list(type = "icar", n_spatial_units = S, spatial_idx = idx,
              adj_row_ptr = c(0L, cumsum(nn)), adj_col_idx = unlist(nb) - 1L,
              n_neighbors = nn, tau_grid = c(0.5, 1, 2, 4, 8))
fit <- tulpa_nested_laplace(y, rep(1L, n), cbind(1, x), prior = prior,
                            family = "binomial")
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 11 evals | |step| 0.0525 | logpost -117.3172 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 14 evals | Newton step 0.000157 sd | logpost -117.3172 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 14 evals | logpost -117.3172 | elapsed 0s | 0s/eval
fit$theta_mean        # marginalized ICAR precision
#> b1.tau 
#>    Inf 
# }
```
