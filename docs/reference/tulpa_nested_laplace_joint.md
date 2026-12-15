# Joint multi-likelihood nested Laplace approximation

Outer-grid nested Laplace driver for *joint* models – one or more
response arms sharing a list of latent blocks, each block's
hyperparameters an axis of the outer grid, named `b<k>.<hyper>` for
block `k` (`b1.tau`, `b2.sigma`, ...) and `phi_<arm>` for an arm's
dispersion.

`prior` is a list of block specs. A single areal block (`"icar"`,
`"bym2"`, `"car_proper"`) may also be passed unwrapped, with each arm's
observation map on the arm's `spatial_idx` and a copy coefficient
declared on an arm's `field_coef`; it is fitted as the one-block list it
spells, so its axes carry the same `b1.` names (see `prior`).

## Usage

``` r
# S3 method for class 'tulpa_nested_laplace_joint'
print(x, ...)

# S3 method for class 'tulpa_nested_laplace_joint_multi'
print(x, ...)

tulpa_nested_laplace_joint(
  responses,
  prior,
  copy = NULL,
  phi_grid = NULL,
  prior_sigma = NULL,
  prior_alpha = NULL,
  prior_phi = NULL,
  hyperprior = c("proper", "flat"),
  cell_coupling = "separable",
  control = list()
)
```

## Arguments

- x:

  A joint nested-Laplace fit.

- ...:

  Ignored.

- responses:

  A named list of arm specs (length \>= 1). Each arm:

  - `y` – numeric `[N_arm]` response.

  - `n_trials` – integer `[N_arm]` (use `rep(1L, N_arm)` for
    non-binomial).

  - `X` – numeric matrix `[N_arm x p_arm]` fixed-effects design.

  - `spatial_idx` – integer `[N_arm]`, 1-based map obs -\> spatial unit,
    read only with an unwrapped single-block `prior` (a block list
    carries each arm's map on the block).

  - `re_idx` – optional numeric `[N_arm]` 1-based RE group index;
    defaults to `rep(0, N_arm)` (no RE).

  - `n_re_groups` – optional integer (default `0L`).

  - `sigma_re` – optional numeric (default `1`); ignored when
    `n_re_groups == 0`.

  - `family` – one of `"binomial"`, `"gaussian"`, `"poisson"`,
    `"neg_binomial_2"`, `"beta"`, `"lognormal"`, `"gamma"`,
    `"inverse_gaussian"`, `"interval_gaussian"`, `"truncated_gaussian"`.
    For `"lognormal"`, `y` is on the natural scale and the linear
    predictor `eta = E[log y]` (identity link on the log scale); the
    `-log(y)` Jacobian is included in the kernel's `log_lik`.
    `"interval_gaussian"` is an interval-censored Gaussian latent: row
    `i` records only that a `Normal(eta_i, phi)` value fell in
    `(lower[i], upper[i]]`, and contributes that probability; equal
    finite bounds record the value itself, and the row contributes its
    density. `"truncated_gaussian"` is a Gaussian `Normal(eta_i, phi)`
    response conditioned on `trunc_lower[i] <= y[i] <= trunc_upper[i]`.

  - `lower`, `upper` – numeric `[N_arm]`, the interval bounds of an
    `"interval_gaussian"` arm on the linear-predictor scale, read in
    place of `y`; `-Inf` / `Inf` are the open outer classes, each
    `lower` lies at or below its `upper`, and equal bounds are finite.
    Supplied together.

  - `trunc_lower`, `trunc_upper` – numeric `[N_arm]`, the truncation
    points of a `"truncated_gaussian"` arm on the scale of `y`, either
    one alone; an absent side or an infinite entry leaves that side of a
    row untruncated.

  - `phi` – numeric dispersion, default `1`: the residual VARIANCE for
    `"gaussian"`, `"lognormal"` (on the log scale),
    `"interval_gaussian"` and `"truncated_gaussian"` – the last two are
    the gaussian read through a bound, and keep its convention – the
    size for `"neg_binomial_2"`, the precision for `"beta"`.

  - `field_coef` – optional per-arm field coefficient controlling this
    arm's multiplier on the shared latent field's amplitude. One of: \*
    numeric scalar (default `1`) – constant multiplier. `0` means the
    arm carries NO field at all (the per-row scatter
    `eta += field_coef * sigma * z` is skipped for that arm). \* with an
    unwrapped single-block `prior` only: a character of length 1, or
    `list(name = , grid = , n = )`, declaring this arm the copy arm of
    the block. It is the copy spec
    `list(arm = <this arm>, block = 1, alpha_grid = grid, alpha_n = n)`
    (see `copy`), and the fit names the axis `b1.alpha`. At most one arm
    may declare one.

- prior:

  A list of block specs, each with a `type` field, or one unwrapped
  areal block spec. The areal blocks' fields:

  - **bym2**: `n_spatial_units`, `adj_row_ptr`, `adj_col_idx`,
    `n_neighbors`, `scale_factor` (default `1`); optional `sigma_grid`
    (field SD) and `rho_grid` (mixing weight).

  - **icar**: `n_spatial_units`, `adj_row_ptr`, `adj_col_idx`,
    `n_neighbors`; optional `tau_grid` (precision), or `sigma_grid` on a
    copy block (donor amplitude).

  - **car_proper**: same as icar plus `rho_grid` / `rho_car_grid`
    (correlation). Within a block list each block also carries its
    per-arm observation map (`spatial_idx`, a list of `n_arms` integer
    vectors). A non-copy block's grid fields are paired cells (the i-th
    entries of each form one cell); a copy block's are axes the driver
    crosses.

  An unwrapped single block reads its fields in the field-SD spelling:
  `sigma_grid` is the field SD and is crossed with `rho_grid` (bym2) or
  `rho_car_grid` (car_proper). It is translated once into the block it
  spells – a non-copy icar / car_proper SD to the precision
  `tau_grid = 1 / sigma_grid^2`, crossed axes to paired cells – so the
  fit integrates the same nodes and reports them as `b1.tau` (or
  `b1.sigma`).

  A default axis is a starting axis, not a hard ceiling: when the fitted
  posterior mode rails an end node (the axis's own marginal is maximal
  there, or the whole grid collapsed onto it:
  `pareto_k_regime = "collapsed_edge"`, see below), the driver finds the
  outer posterior mode – a damped Newton search over every outer axis,
  started at the grid's heaviest cell and read through full inner
  solves, the same mode-find the CCD integrator places its design with –
  lays the axis at that mode +/- 2.5 of the SDs its curvature there
  gives, and refits (up to two attempts, the second adding a light
  default PC(U=3, alpha=0.01) prior on sigma unless `prior_sigma` was
  pinned – see there), so a sparse or strongly-identified species is not
  silently truncated at 3.0. This engages whether or not
  `control$diagnose_k` computed the full outer Pareto-k diagnostic, and
  only when an axis actually railed. A field SD still on a boundary of
  its grid after the attempts is named in a warning, with the reason it
  stayed, in `outer_grid_axis_declined` (gcol33/tulpa#919). The mode the
  placement was laid around is on the fit as `outer_mode_u` /
  `outer_mode_cov_u` (in each axis's `outer_mode_axis_tags` coordinate),
  with `outer_mode_status`, `outer_mode_rounds` and `outer_mode_evals`.
  A grid the caller PINNED always wins: auto-recenter engages when the
  field is left `NULL`, when it is marked with
  [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
  (how a wrapper package declares an axis it defaulted rather than one
  the user chose), or when its nodes are exactly the engine's own
  default axis. Declines gracefully (keeps the fixed-grid fit) when
  another axis in the same grid has unguessable support (a multi-output
  HSGP's cross-output `rho`); whichever way it declines,
  `outer_grid_recenter_declined` says which (see below).

  On the list-of-blocks path an `icar`, `bym2`, `car_proper` or `nngp`
  block may carry `projector` in place of `spatial_idx`: a list of
  `n_arms` matrices (dense or a Matrix sparse matrix), arm `k`'s of size
  `N_k x n_spatial_units` (`N_k x n_spatial` for `nngp`), or one matrix
  shared by every arm; a `NULL` entry is an arm the field does not
  reach. Arm `k`'s predictor then receives `A_k z` with `z` on the
  block's own prior, so restricted spatial regression is
  `A_k = P_k S_k`, with `P_k = I - X_k (X_k' X_k)^-1 X_k'` and `S_k` the
  observation-to-unit incidence. An areal field's level is placed from
  `A_k 1`: where it is zero on every arm the level never reaches the
  predictor and is removed with no fold; where it is the intercept
  column it folds into the intercept. The `nngp` and `car_proper` priors
  are proper and carry their level themselves. Restricting the field
  changes the estimand to the marginal association (see
  [`spatial_rsr()`](https://gillescolling.com/tulpa/reference/spatial_rsr.md)).

  On the list-of-blocks path an `lf` block is one latent factor:
  `n_latent` units and `obs_idx`, a list of `n_arms` integer vectors
  mapping each observation of an arm to its unit (`0` = the row does not
  see the factor); optional `sigma_lambda` (prior SD of the loadings,
  default `1`). Arm `k`'s predictor receives `lambda_k u_l`, with scores
  `u_l ~ N(0, 1)` – so the loadings carry the factor's scale – and
  loadings `lambda_k ~ N(0, sigma_lambda^2)`. The f-th `lf` block of
  `prior` is factor f: it does not load on arms `1, ..., f - 1`, and its
  loading on arm `f` is positive (a half-normal prior), which fixes the
  rotation and the sign of the factors; order `responses` so that arm f
  is one the factor is known to load on. Every `lf` block of one prior
  reads the same units. The scores are integrated out unit by unit by a
  Laplace approximation inside the inner solve, so the loadings and
  every other latent coordinate sit at the mode of their posterior with
  the scores marginalised; the scores' conditional posterior is the
  Gaussian at that mode. The joint mode over scores and loadings is not
  used: it shrinks the scores and inflates the loadings by an amount
  that does not fall as units are added.

  On the list-of-blocks path an `hsgp` block is a Hilbert-space GP field
  on one shared spectrum, over the outer axes `(sigma2, lengthscale)`.
  It is given either by its basis (`phi`, a list of `n_arms`
  `N_k x m_total` matrices, with `eigenvalues`, `m_total` and
  `n_obs_per_arm`) or by its coordinates: `coords`, a list of `n_arms`
  `N_k x 2` coordinate matrices (`NULL` for an arm the field does not
  reach), `m` basis functions per dimension, the boundary factor `c` and
  the kernel the basis approximates as `cov` / `nu` (read as
  [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  reads them; Matern 3/2 when unset). Either of `m` and `c` left unset
  is chosen from the data by the rule and the refit loop
  [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)
  describes, over the pooled coordinates and the block's lengthscale
  posterior; the fit records the bases it went through as `hsgp_basis`
  (one such block). Given by its coordinates, the basis is built on the
  domain the pooled coordinates imply (the rule of
  [`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md)'s
  `approx = "hsgp"`) and the fit keeps that builder, so
  [`stats::predict()`](https://rdrr.io/r/stats/predict.html) rebuilds
  the basis at new coordinates on the same domain. `svc_column` (a
  column index into every arm's `X`) makes the field a spatially varying
  coefficient on that column: arm `k`'s predictor receives
  `X_k[i, svc_column] f(s_i)`. A fit with a builder block retains, per
  outer-grid cell, the posterior covariance of the fixed effects and the
  builder blocks' coefficients as `basis_block_cov` (`idx`, the latent
  indices; `cov`, one matrix per cell), extracted in the cell's own
  inner solve. A basis wider than the pooled training rows is integrated
  in observation coordinates using a QR factorization. New-location
  predictions include the conditional Gaussian covariance of the
  integrated coefficients.

  On the list-of-blocks path an `mcar` block is `n_fields` areal fields
  on one graph whose joint prior is \\\Sigma \otimes Q^{-}\\: `Q` the
  ICAR structure of the graph (`n_spatial_units`, `adj_row_ptr`,
  `adj_col_idx`, `n_neighbors`, as for `icar`) and \\\Sigma\\ a free
  `n_fields x n_fields` covariance across the fields. An `miid` block is
  the same with `Q = I`: `n_fields` coefficients per group, the
  correlated random effect `(1 + x | g)`, over `n_groups` groups. Their
  fields:

  - `n_fields` – the number of coupled fields `p`.

  - `spatial_idx` (`mcar`) / `obs_idx` (`miid`) – a list of `n_arms`
    integer vectors, arm `k`'s mapping each of its observations to its
    1-based unit or group; every field reads the same index.

  - `field_weight` – a list of `n_fields` entries, each a list of
    `n_arms` numeric vectors: entry `[[a]][[k]]` is the per-row weight
    with which field `a` enters arm `k`, so arm `k`'s row `i` receives
    \\\sum_a w\_{a,k,i} u_a(s_i)\\. All-ones is a field on the
    intercept, a covariate column a varying slope on it, and zeros an
    arm the field does not reach.

  - `logchol_grid` – optional outer grid over \\\Sigma = L L^\top\\, a
    matrix with one column per entry of the lower-triangular `L`, column
    by column (`L11, L21, ..., Lp1, L22, ...`): \\\log L\_{ii}\\ on the
    diagonal and the raw \\L\_{ij}\\ below it. Each row is one cell.
    Left `NULL`, the engine starts from its default grid (for two
    fields, four values of each \\\sigma_i\\ crossed with six of
    \\\rho\\) and the placement pass lays the axes at the outer
    posterior mode, as a tensor in the log-Cholesky columns, and refits;
    a grid marked with
    [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
    is treated the same way. A grid the caller supplies unmarked is
    integrated as given, and is refined by added levels only when it is
    a tensor in the log-Cholesky columns.

  - `logchol_prior` – optional hyperprior of the block: a
    `function(theta)` returning the joint log density of \\\Sigma\\ at
    one vector of the block's log-Cholesky coordinates, in the
    `logchol_grid` column order and on those coordinates (so it includes
    the Jacobian from whatever scale it was stated on, as
    [`re_cov_pc_lkj_prior()`](https://gillescolling.com/tulpa/reference/re_cov_pc_lkj_prior.md)
    does). It replaces the default PC + LKJ density, and is kept under
    `hyperprior = "flat"`.

  - `field_beta_offset` (`mcar`, optional) – integer `n_fields`: the
    0-based fixed-effect column field `a`'s level is aliased with (`0`,
    the intercept, for an all-ones field), `-1` for none.

  - `n_components` (`mcar`, optional) – the number of equal-size
    components the graph is made of, one replicate of the fields on
    each.

  The fit reports the log-Cholesky axes (`b<k>.L11`, ...) and, after
  them, each field's standard deviation `b<k>.sigma_i`, each correlation
  `b<k>.rho_ij` and each covariance `b<k>.Sigma_ij`, computed per cell
  and summarized over the cell weights, in the hyperparameter table of
  [`summary()`](https://rdrr.io/r/base/summary.html).

  Any other block type (`iid`, `mcar`, `miid`, `lf`, `hsgp`, ...) is
  passed in a list, a single one as a one-block list,
  `prior = list(list(type = "iid", n_units = , obs_idx = ))`; passed
  unwrapped it is refused.

  An empty `prior = list()` is a list of zero blocks: the model carries
  no latent field, each arm's predictor is its fixed effects, and the
  outer grid is spanned by the per-arm dispersion axes of `phi_grid`
  alone (one cell when there are none).

- copy:

  Copy specification for a list-of-blocks `prior`: one spec
  `list(arm, block, alpha_grid)` or an unnamed list of specs –
  `list(list(arm, block, alpha_grid),...)` – coupling N distinct shared
  latent fields, each onto its own arm with its own \\\alpha\\ axis,
  integrated over the product outer grid. Each spec must name a distinct
  block. With an unwrapped single-block `prior` the copy is declared on
  the arm instead (`field_coef`, see `responses`).

  The \\\alpha\\ axis takes EITHER `alpha_grid`, which states its nodes,
  OR `alpha_n` (`field_coef$n` on an unwrapped prior), which re-reads
  the engine's own axis at a higher RESOLUTION – more nodes between the
  same bounds, keeping the atom at 0 that gives the "no copy" base model
  posterior mass. They are different requests and supplying both is an
  error. Use `alpha_n` to integrate the same axis more accurately: it is
  the only outer axis a copy fit could not otherwise raise, since
  stating nodes for it also restates the prior structure it carries
  (gcol33/tulpa#633). The copy block may be any of `icar` / `bym2` /
  `car_proper` / `rw1` / `rw2` / `ar1` / `iid`; blocks with their own
  per-arm scaling (`lf`, `hsgp_mo`) or a precomputed precision (`tgmrf`)
  do not take a copy. A copy block's own `sigma_grid` (the donor field
  amplitude) auto-recenters on `collapsed_edge` the same way, one block
  per attempt.

- phi_grid:

  Optional list specifying per-arm dispersion axes on the outer grid.
  Accepts either a named list (keys = arm names) or a positional list of
  length `n_arms`. Each entry is one of:

  - `NULL` or scalar – no axis for that arm; the kernel uses the
    parse-time scalar `responses[[k]]$phi`.

  - numeric vector of length \> 1 – adds a new outer-grid axis
    `phi_<arm>` taking those values; the kernel rewrites `arms[k].phi`
    at each grid point before the inner Newton solve.

  Family-specific interpretation of `arm$phi` (the parse-time scalar and
  the grid values):

  - `gaussian` – residual VARIANCE, the one engine convention (the SD is
    `sqrt(phi)`). Use `phi_grid` to estimate it as a hyperparameter
    instead of pinning it pre-fit.

  - `interval_gaussian`, `truncated_gaussian` – residual VARIANCE of the
    latent Gaussian, as for `gaussian`.

  - `lognormal` – residual variance on the log scale; identical kernel
    parameterization as `gaussian` plus the `-log(y)` Jacobian.

  - `neg_binomial_2` – dispersion (variance is `mu + mu^2/phi`).

  - `beta` – precision (variance is `mu(1-mu)/(1+phi)`).

  - `gamma`, `inverse_gaussian` – shape / dispersion.

  - `binomial`, `poisson` – ignored.

  A dispersion axis is PLACED like a prior block's scale axis when the
  caller declares it a default with
  [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
  – `phi_grid = list(pos = auto_grid(nodes))`. The engine has no default
  dispersion axis of its own, so an unmarked vector is read as a pin and
  integrated exactly as written; the fit records that per axis in
  `outer_grid_axis_declined`. Marked, the axis is re-laid on
  `mode +/- span * sd` from the same mode/Hessian stencil the field-SD
  axes are placed from, which on a span wide enough to hold no node near
  the posterior is the difference between an estimate and an endpoint.

  Each `phi_<arm>` axis is appended to the Cartesian product and varies
  slowest (within-spatial warm starts hold). The axis appears as a
  regular hyperparameter in `theta_grid`, `theta_mean`, and `theta_sd`,
  and participates in adaptive-grid refinement.

- prior_sigma, prior_alpha:

  Optional regularizing hyperpriors on the donor field amplitude
  \\\sigma\\ and on the copy coefficient \\\alpha\\. Each is `NULL`
  (default: the axis carries what `hyperprior` gives it) or a list of
  the form `list(family, params)`:

  - `list("pc.prec", c(U, alpha))` – Penalized Complexity prior,
    calibrated by `P(theta > U) = alpha`. Closed-form density
    `lambda * exp(-lambda * theta)` with `lambda = -log(alpha)/U`.
    Drop-in for the weakly-identified small-`n_pos` regime . Pick `U` at
    the upper end of plausible values so the prior shrinks the tail
    without biasing the modal cell when the data identifies it:
    default-friendly choice on \\\sigma\\ is `c(U = 1.0, alpha = 0.01)`
    (donor amplitude); on the dimensionless copy coefficient \\\alpha\\
    the recommended choice is `c(U = 4.0, alpha = 0.01)`. What counts as
    strong is set by the measure the axis already carries, and on the
    copy scale that is not flat: with no `prior_alpha` it takes the
    engine's own exponential slab, whose rate puts 5 % of the prior
    above the largest declared node (`control$copy_slab`). A
    `prior_alpha` REPLACES that slab, so it shrinks harder than the
    default only once its own `lambda = -log(alpha)/U` beats the slab's
    – on a copy grid reaching `alpha = 2`, `lambda = 1.50`, the strength
    of `U = 3.07`. Too small a `U` over-shrinks the copy coefficient
    past the modal cell and, through the `alpha * sigma` copy axis,
    inflates the coupled donor amplitude `sigma`: on a fixture with
    truth \\\alpha = 1\\ and `sigma = 0.6`, `c(U = 2.0, alpha = 0.01)`
    pulls the \\\alpha\\ geometric mean to 0.93 and lifts `sigma` to
    0.68, and `c(U = 0.25, alpha = 0.01)` to 0.51 and 0.94.

  - `list("half_normal", scale)` – half-normal with scale `scale > 0`.
    Sharper tail decay than PC; use when stronger regularization is
    desired and the truth is well inside the prior. The contribution is
    added to `log_marginal` cell-by-cell at the kernel-call boundary, so
    refinement passes (adaptive grid, var-of-means consistency) see the
    regularized posterior. When the data identifies the parameter (e.g.
    `n_pos >= ~200`) the prior is essentially harmless – the lever is
    tail-shrinkage at small `n_pos`. `prior_alpha` only applies when
    `copy` is active; `prior_sigma` applies on every block's field-scale
    axis, a field SD `b<k>.sigma` or a precision `b<k>.tau`, carried to
    the precision by the change of variables `tau = sigma^-2`.

  WHICH AXES ONE SPEC REACHES. A list-of-blocks `prior` can carry the
  same axis on several blocks at once – two copied fields carry
  `b1.alpha` and `b2.alpha`, and each copy block carries its own donor
  `b<k>.sigma`. One spec applies to EVERY block carrying the axis it
  names, each block taking its own independent copy of the density (its
  atom / continuum split is normalised against its own axis, so nothing
  is shared between blocks). To regularize the blocks differently, or
  only some of them, key the prior by block the way a multi-block `copy`
  spec does:

      prior_alpha = list(
        list(block = 1, prior = list("pc.prec", c(4.0, 0.01))),
        list(block = 2, prior = list("half_normal", 2.0))
      )

  A block the list does not name carries no prior on that axis. An entry
  naming a block that carries no such axis is an error, and the message
  names the blocks that do; an unwrapped single-block `prior` is
  block 1. A fit reports what it applied in `hyperprior_axes`: one
  record per role with the scope the caller stated it at
  (`"every_block"` / `"per_block"`), the block indices reached, and the
  grid columns those are.

  `prior_sigma` also interacts with the auto-recenter above: its second
  attempt engages the engine's own weakly-informative PC(U = 3, alpha =
  0.01) prior on the copy block whose field SD it re-placed, and a
  `prior_sigma` the caller PINNED on that block suppresses it (the
  caller's prior stands), whether it was stated here or as the block's
  own `prior_sigma` anchor. Every other block keeps its own density: a
  prior stated on another block neither pins the escalation nor is
  replaced by it. Pinning is decided by provenance, not presence: a spec
  marked with
  [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md),
  or one equal by value to the engine's own default, is a default and
  does not suppress the escalation. When it does, the fit carries
  `outer_grid_prior_declined = "prior_pinned"`, so a second attempt that
  changed only the grid geometry is legible rather than looking like the
  full escalation.

- prior_phi:

  Optional regularizing hyperprior on the per-arm dispersion axes
  declared through `phi_grid` (e.g. a Beta precision on a cover arm, a
  negbin dispersion, a Gaussian residual variance). Same families as
  `prior_sigma` – `NULL` (default: the axis carries what `hyperprior`
  gives it), `list("pc.prec", c(U, alpha))`, or
  `list("half_normal", scale)`. A single spec re-weights every
  `phi_<arm>` axis on the grid, the way `prior_sigma` re-weights any
  sigma-named axis; with no `phi_grid` it is a no-op. The PC scale is
  the dispersion's own units (a precision for `beta`, a size for
  `neg_binomial_2`), so pick `U` at the upper end of plausible values.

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

- cell_coupling:

  Character scalar naming a per-cell coupled likelihood registered
  against tulpa's process-global registry (see
  `src/cell_coupling_registry.h`). Defaults to `"separable"`, the arm-
  separable per-obs sum every existing joint fit uses. `"zero_inflated"`
  is built in: arm 1 carries a discrete count response and arm 2 the
  logit of its structural-zero probability, both `coupled = TRUE` with
  one cell per row, and each cell reads the zero-inflated mixture of arm
  1's family (how `tulpa(ziformula =)` reaches this door). Consumer
  packages (e.g. tulpaObs) compile a `tulpa::CellCouplingSpec` subclass
  in their own `src/` and register it from `R_init_<pkg>` via the
  `tulpa_register_cell_coupling` C callable; the R driver validates the
  name against the registry and the inner Newton routes the per-cell
  contribution through `evaluate_cell()` when the spec couples at least
  one arm.

- control:

  Optional list of perf/numerical tuning knobs (statistical arguments
  stay top-level), following the `control` convention of
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md).
  Recognised elements (defaults in parentheses):

  - `max_iter` (`50L`), `tol` (`1e-6`) – inner Newton iteration budget
    and tolerance.

  - `n_threads` (`1L`) – inner-loop OpenMP threads (per-observation
    scatter, compute_eta, log-likelihood reduction). For typical joint
    workloads (`N` in the hundreds to a few thousand) inner parallelism
    is overhead-dominated; prefer `n_threads_outer`, which stacks better
    on many-core hardware. Capped at the physical performance-core count
    by default (see `n_threads_scatter`), as the inner per-observation
    loops oversubscribe a hybrid CPU's efficiency cores past that point.
    A fit is reproducible bit for bit at a GIVEN `n_threads`: the
    per-observation sum cuts its range into that many contiguous chunks
    and adds the chunk sums in chunk order, so nothing about the answer
    is left to the OpenMP runtime. Chunking imposes its own association,
    so two different `n_threads` agree only to floating-point tolerance
    (measured at 6e-14 on `log_marginal` over four families).

  - `n_threads_scatter` (performance-core count) – cap on the inner
    per-observation threads. Overrides the default performance-core cap
    on `n_threads`; raise it to use all logical cores or lower it to
    leave headroom. No effect where the core topology cannot be resolved
    (off Windows), where `n_threads` is used as requested.

  - `n_threads_outer` (`1L`) – outer-grid OpenMP threads. When `> 1`, a
    pilot Laplace at the centre cell warm-starts the remaining cells,
    each dispatched across `n_threads_outer` threads with its own
    CHOLMOD solver and NewtonScratch (inner OpenMP auto-disabled). `1L`
    is serial, chained warm-starts – bitwise identical to the
    pre-speedup driver. Recommended on multi-core workstations:
    `parallel::detectCores() - 1L`. A solve that runs alone holds every
    thread the fit was granted, the larger of `n_threads` and
    `n_threads_outer` under the `n_threads_scatter` cap, on its inner
    loop: the pilot, every cell of a refinement or var-of-means
    consistency round, and the skew probe. A fit is therefore
    reproducible bit for bit at a given pair of `n_threads` and
    `n_threads_outer`. It is a REQUEST: the driver clamps it to the team
    the OpenMP environment hands out (`omp_get_max_threads()`,
    `OMP_THREAD_LIMIT`, and the check farm's core cap), because the
    per-cell block cache sizes its slot array from that same number. A
    job script exporting `OMP_NUM_THREADS=1` to pin the INNER threads
    therefore runs the outer grid serially whatever is asked for here;
    the fit says so once, in a message, and records the pair in
    `n_threads_outer_requested` / `n_threads_outer_realised`.

  - `tile_warm` (`TRUE`) – when `n_threads_outer > 1` and a copy block
    is present, group outer cells into tiles sharing every axis except
    the copy coefficient `alpha`, solve one warm Tier-2 per tile from
    the centre pilot, and warm-start the rest from their tile pilot.
    Falls back to the single-tier path when no copy block / single tile
    / `n_threads_outer <= 1L`. `FALSE` recovers the pre-tiling behaviour
    (e.g. regression testing).

  - `prune` (`TRUE`), `prune_tol` (`1e-4`) – cheap-pass screening. The
    driver sweeps the outer lattice running a short inner Newton per
    cell, each warm-started from the previous screened cell's quasi-mode
    (lattice-adjacent), computes a screening Laplace log-marginal,
    softmax-normalises, and skips the full inner Newton on cells whose
    normalised weight is `< prune_tol`. The neighbour-warm-start sweep
    keeps every cheap mode near its cell's true mode, so the cheap
    ranking is faithful to the full-solve ranking even when the inner
    latent mode moves substantially across the grid. Pruned cells get
    `log_marginal = -Inf`, `n_iter = 0`, and inherit the pilot mode; the
    pilot cell is never pruned, and at least `prune_min_keep` cells (5)
    are solved in full whatever the tolerance says – the highest-ranked
    dropped cells are restored up to that floor, because the outer grid
    placement pass reads a finite-difference curvature off the cells
    that were SOLVED and a kept set of one carries none. After the full
    pass the kept cells say how far off the screen was, and the
    posterior mass the dropped cells may carry is bounded by lifting
    each by the worst error measured on a kept cell
    (`prune_dropped_mass_bound`). Past 1% the driver solves the dropped
    cells that contribute most to the bound until it is under 1%
    (`prune_n_repaired`), so what the fit returns holds that bound. Two
    fallbacks to the full grid remain, each with a warning: a bound the
    repair could not bring under 1%, and a screened fit whose grid
    placement declined for want of curvature. On by default: a grid
    placed around its mode crosses axes the posterior does not fill
    (gcol33/tulpa#925), and solving every one of those cells is most of
    a large fit's cost. `FALSE` solves every cell, and is the default
    when the fit asks for local CCD refinement (`local_ccd`, or
    `k_refine = "ccd"`), whose stencil reads each refined cell's axis
    neighbours. Stacks with `n_threads_outer`. `prune_tol` must be in
    `[0, 1)`.

  - `prune_log_gap` (unset) – the screening cut in nats: keep every cell
    within this many nats of the best screened cell. `prune_tol` is a
    normalised weight, so what it cuts at is the gap
    `-(log(prune_tol) + log(Z))`, and the whole range a caller would
    type is a few tens of nats – on an outer surface spanning thousands
    every setting returns the same kept set. It reaches the kernel as
    `prune_tol = exp(-gap)`, so the realised cut is the requested gap
    less `log(Z)`; the fit reports the realised value in
    `prune_log_gap_cut`. Setting both this and `prune_tol` is an error.

  - `screen_iters` (`5L`) – inner Newton steps the cheap screen takes
    per cell, read only when `prune = TRUE`. The screen only has to RANK
    the cells, and each one is warm-started from its already-screened
    lattice neighbour, so its quasi-mode is near the cell's own mode
    after very few steps. Every step is paid on every cell of the grid,
    including the cells the screen keeps and then solves in full, so a
    depth above what the ranking needs makes screening cost more than
    the solves it avoids. Must be a single integer `>= 1`.

  - `fitted_var` (`TRUE`) – also fill `fitted_eta_var`, the per-cell,
    per-observation variance of the linear predictor on a single arm.
    Computing it requires an extra solve sweep. The fit keeps
    `fitted_eta` either way. Joint predictive draws use the latent
    precision independently of this setting.

  - `x_init` (`NULL`) – warm-start for the first grid point's inner
    solve.

  - `verbose` (`FALSE`) – when `TRUE`, announce the engaged outer
    integrator for a multi-block prior in one line at selection time
    (see `integration`), and report each CCD decline reason.

  - `store_Q` (`TRUE` when `prior` carries a block or an arm carries
    random intercepts, else `FALSE`) – also return the per-grid joint
    precision Q (lower triangle, CSC) as `Q_csc_p_per_grid`,
    `Q_csc_i_per_grid`, `Q_csc_x_per_grid`, `Q_csc_n`.
    [`stats::predict()`](https://rdrr.io/r/stats/predict.html) reads it
    for the uncertainty of a new row's linear predictor, and callers can
    compute INLA-style total-variance posterior moments
    (`Var-of-means + Mean-of-Var`) on inner latent coordinates such as
    fixed-effect betas. `FALSE` keeps the fit smaller and leaves
    predict() the point prediction only (or the fixed-effect and
    basis-builder blocks it keeps per cell).

  - `keep_grid_hessians` (`TRUE`) – retain the per-grid-point
    fixed-effect mode and marginal precision as `$grid_modes` /
    `$grid_hessians`, which is what lets
    [`summary.tulpa_fit()`](https://gillescolling.com/tulpa/reference/summary.tulpa_fit.md),
    [`confint.tulpa_fit()`](https://gillescolling.com/tulpa/reference/confint.tulpa_fit.md)
    and
    [`vcov.tulpa_fit()`](https://gillescolling.com/tulpa/reference/vcov.tulpa_fit.md)
    report the grid-marginalized fixed-effect covariance instead of
    `NA`. Memory is `O(n_fixed^2)` per cell. When the retention is not
    available the reason is recorded on `$grid_fixed_declined`.

  - `adaptive_grid` (`FALSE`), `adaptive_grid_edge_thresh` (`0.02`),
    `adaptive_grid_max_passes` (`1L`) – when `adaptive_grid = TRUE`, a
    mode-tracked 1D refinement pass triggers on any axis whose marginal
    boundary weight exceeds `adaptive_grid_edge_thresh`. New points are
    added to that axis as levels (interior densification + outward
    log-spaced extension), each laid in every row of the other axes that
    holds the posterior – at most `n_new_points * n_rows` kernel solves.
    The edge score is
    `max(marginal_weight_at_boundary, exp(max_log_marginal_at _boundary - max_log_marginal_overall))`,
    catching both boundary pile-up and integrand truncation; `0.02` is
    ~4 log units of decay. `adaptive_grid_max_passes` caps the passes
    (one usually suffices). Fixes posterior CI under-coverage when truth
    sits near a grid edge. The passes run on a tensor grid; a CCD
    design, the adaptive lattice and a locally CCD-refined grid keep the
    nodes they were laid on.

    How far a given axis may be moved depends on where its nodes came
    from. An axis whose nodes the CALLER wrote down – a block's
    `sigma_grid`, `copy$alpha_grid` / `field_coef$grid`, an entry of
    `phi_grid` – states where the fit integrates, so refinement
    densifies it and never places a node past either end node; a mode
    outside that range shows up as mass at the edge. An axis the ENGINE
    placed (`alpha_n` / `field_coef$n`, or no nodes given) carries no
    such statement, so refinement may follow the posterior out past its
    ends. Nodes a wrapper package computed as a default of its own are
    declared with
    [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
    and count as engine-placed.

  - `axis_refine` (`NULL`) – per-axis override of the rule above, named
    by outer-grid axis (`"sigma"`, `"alpha"`, `"phi_<arm>"`;
    `"b<k>.sigma"`, `"b<k>.tau"` and `"b<k>.alpha"` on a multi-block
    grid): `"none"` (the axis takes no refinement nodes), `"densify"`
    (nodes inside the declared span only) or `"extend"` (nodes past the
    end nodes too). A single unnamed value applies to every refinable
    axis. An unknown axis name, or a request for nodes on an axis this
    driver does not refine, is an error rather than a silent no-op. Read
    only when `adaptive_grid = TRUE` or
    `var_of_means_consistency = TRUE`.

  - `var_of_means_consistency` (`TRUE`) – run a post-integration
    consistency pass over the refinable axes (a block's field SD, the
    copy scale and the per-arm dispersions). An axis whose marginal has
    collapsed onto too few nodes to carry a spread, such as a field SD
    narrower than its placed cell, has levels added in every row of the
    other axes that holds the posterior until its marginal resolves, so
    the reported interval is read off the posterior and not off a cell
    box. Attaches `var_of_means_consistency_info`.

  - `inner_factorization` (`"auto"`) – which factorization the dense
    inner Newton applies to the Hessian it assembled: `"auto"` by the
    latent dimension, `"sparse"` for CHOLMOD, `"dense"` for the dense
    Cholesky. Independent of `force_sparse`, which selects the assembly
    path.

  - `force_sparse` (`FALSE`) – linear-algebra backend for the inner
    joint solve. `TRUE` / `FALSE` select the sparse or dense path
    outright, regardless of the dense/sparse heuristic. `"auto"` selects
    by the latent dimension the fit will actually build, taking the
    sparse path above `n_x > 1000` and the dense one at or below it,
    where the sparse symbolic-analysis and indirection overhead
    outweighs the fill-in saving. A model whose latent dimension cannot
    be determined resolves to dense.

  - `integration` (`"auto"`) – outer-grid node layout for a multi-block
    prior. A central composite design (CCD) integrates the
    hyperparameter posterior on a centre, axial points and factorial
    points oriented by the posterior covariance at the joint
    hyperparameter mode. Higher dimensions use a fractional factorial
    design (see
    [`ccd_grid()`](https://gillescolling.com/tulpa/reference/ccd_grid.md)).
    `"auto"` (the default) keeps the tensor grid – placed from the outer
    mode and refined by the passes that add levels – at `<= 3`
    transformable axes, and at `>= 4` while the declared tensor stays
    within 2048 cells; past that, where the tensor product's `k^d`
    blow-up bites, it uses the CCD. On a four-axis BYM2-copy + IID fit
    the CCD read the BYM2 mixing weight's 97.5\\ tensor within 8\\
    product. The planner estimates storage from the axis lengths, row
    count and latent dimension before crossing blocks. For oversized
    grids with at least three axes it uses a CCD. When curvature cannot
    orient this design, its axial pairs span the declared ranges.
    `"grid_adaptive"` is the low-dimensional companion to the CCD: it
    seeds a coarse subsample of the SAME tensor lattice (latent block
    axes and phi axes together), floods outward from the posterior mode
    on the fine lattice, and evaluates only the cells within a
    log-density cutoff of the peak – a strict, uniform-weight subset of
    the dense tensor, so its posterior matches the dense grid to that
    cutoff at fewer inner solves when the hyperparameter posterior
    concentrates (a sharply-identified field SD / precision). It
    declines back to the dense tensor on a diffuse posterior (kept
    region would rival the tensor) or a degenerate lattice, so it never
    costs accuracy; tune it with `adaptive_grid_cutoff` /
    `adaptive_grid_stride` / `adaptive_grid_max_frac`. The CCD
    auto-falls back to the tensor grid for an axis whose support is not
    safely transformable (a multi-output HSGP's cross-output `rho`), or
    a flat / ridged / degenerate outer mode-find or Hessian; an active
    `phi_grid` rides as a tensor axis crossed on top of the CCD. A
    single covariance block can also use a CCD. The CCD mode-find runs
    cheap warm-started inner solves and does not write to the checkpoint
    file. Under `verbose = TRUE` the engaged integrator is announced in
    one line at selection time (e.g.
    `outer integration: CCD (4 latent axes, 25 nodes)` or
    `tensor grid (72 cells)`, or `CCD declined -> tensor grid`), so the
    auto switch to the CCD is never silent. The resolved integrator is
    also returned on the joint result as `$integration`, alongside
    `$integration_requested` and `$integration_declined` (see Value), so
    a fallback is on the fit itself and not only in a verbose message.
    `"qmc"`, `"user"` and `"aghq"` integrate a multi-block prior without
    `copy` or a `phi_grid` axis on an outer design, as in
    [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
    (see its `integration`, `qmc_nodes`, `qmc_tol`, `outer_design` and
    `quad_*` entries): the grid is placed as a tensor first, and the
    design is laid over the placed grid. Supplying `outer_design`
    selects `"user"`. `k_quality = "ok"` or `"good"`, which refines a
    tensor grid, is refused with a design.

  - `ccd_budget` (`1`) – ceiling on what PLACING a CCD may spend, as a
    multiple of the tensor grid the design replaces. Every mode-find
    probe is one full inner Newton solve, the same solve an outer grid
    cell costs, and a placement round is `1 + 2d + 4 C(d, 2)` of them
    (33 at `d = 4`), so at the round caps alone a placement can spend
    far more than the integration it avoids. At `1` a placement plus its
    design costs no more than that tensor grid; the fit declines to the
    tensor grid with `integration_declined = "placement_budget"` when
    the ceiling is reached, and reports what it spent as
    `ccd_modefind_evals` (see Value). `Inf` places without a ceiling.
    `ccd_budget_floor` (`TRUE`) exempts the designed first attempt – the
    eight rounds from the grid-median seed, whose cost is set by the
    axis count and not by the grid – so the ceiling bounds the
    escalation (grid seed, step calibration, the 30-round rescue
    mode-find) rather than the path the CCD was built for; `FALSE` makes
    `ccd_budget` a hard cap on the whole placement.

  - `local_ccd` (`NULL`) – local CCD refinement of a multi-block tensor
    grid. `TRUE` (defaults) or a
    `list(max_cells =, f0 =, skew_max =, rank =)` refines a few
    high-weight, mutually non-adjacent interior cells, replacing each
    with a small curvature-aware CCD node cloud so a coarse base grid
    resolves the sharply-peaked directions without the `k^d` tensor
    blow-up. The local curvature is a diagonal finite difference of the
    outer log-marginal over the cell's own grid neighbours (no
    mode-find; only the off-centre nodes are new solves), warm-started
    from the cell's inner mode; each refined cell's sub-nodes carry
    partition-of-unity design weights so the total integration weight is
    conserved (no double-count). `max_cells` (`8L`) caps the refined
    cells, chosen in order of `rank`: `"weight"` (default), the cell's
    integration weight, or `"mass_moved"`, the weight times
    `|exp(log_box_ratio) - 1|` the box-mass rule predicts the cell's
    midpoint atom misplaces; `f0` (`1.1`) is the CCD radius. The design
    scale is shrunk per cell so the cloud fits the cell's Voronoi box
    (the local-Gaussian mass beyond it belongs to the neighbouring
    cells). A cell keeps its cloud only while the nodes' own
    log-marginals stay within `skew_max` (the `gamma3_ok` band, `0.5`)
    of the quadratic the cloud was placed from, measured as a
    standardized cubic magnitude; above it the cell is put back as its
    own mass atom, which on a skewed outer target is measurably closer
    than the design. Engages only on the tensor path (the curvature
    stencil needs axis neighbours), at `>= 4` transformable latent axes,
    with no active `phi_grid`; otherwise it is a no-op. The applied
    refinement is summarised on the result as `$local_ccd_info`. Also
    driven automatically by `k_refine = "ccd"`.

  - `adaptive_grid_cutoff` (`10`), `adaptive_grid_stride` (`2L`),
    `adaptive_grid_max_frac` (`0.75`), `adaptive_grid_min_cells` (`48`)
    – tuning for `integration = "grid_adaptive"`. `adaptive_grid_cutoff`
    is the log-density keep / expand radius from the peak (larger keeps
    more cells, closer to the dense tensor); `adaptive_grid_stride` the
    coarse-seed subsample stride per axis; `adaptive_grid_max_frac` the
    kept-fraction ceiling past which the builder declines back to the
    dense tensor; `adaptive_grid_min_cells` the smallest dense tensor
    worth the adaptive machinery – below it the builder declines BEFORE
    any inner solve (on a small tensor the coarse seed is already most
    of the grid, so there is no tail to skip). Ignored by the other
    integrators. The kept-cell / dense / solve counts are returned as
    `$adaptive_grid_info`.

  - `hessian` (`"auto"`) – the curvature each inner Newton step is built
    from, where a cell-coupled arm makes the joint Hessian indefinite
    away from the mode. `"auto"` takes the observed Hessian wherever it
    factors as it stands, the Newton step, and the coupled cells'
    complete-data expected information (Fisher scoring, positive
    semi-definite) where it does not; `"lm"` always takes the observed
    Hessian, loading its diagonal until it factors; `"fisher"` always
    takes the expected information, which converges linearly; `"psd"`
    eigen-clamps the observed Hessian (small `n_x` only). The final
    mode-pass behind `log_det`, the log marginal and the SEs uses the
    observed Hessian under every choice, and a fit with no coupled arm
    runs `"auto"` and `"fisher"` as `"lm"`.

  - `inner_refresh` (`1L`) – inner-Newton Cholesky factor reuse interval
    (Shamanskii / chord method). For a non-quadratic positive arm (e.g.
    a beta cover arm) the latent Hessian changes every inner iteration,
    so the default re-factorizes the sparse Cholesky on each step – the
    dominant per-grid-cell cost. `inner_refresh = m > 1` re-factorizes
    only every `m`-th inner step and reuses the cached factor in between
    (refreshing early whenever a reused solve fails). The gradient is
    exact on every step and each step is line-search safeguarded, so the
    converged mode is unchanged and the final mode-pass Hessian
    (`log_det`, SEs) is always fresh; only the path to the mode uses a
    stale curvature, which may cost a few extra inner iterations.
    Applies to the sparse joint path with an LM-guarded step (`hessian`
    `"auto"`, `"lm"` or `"fisher"`); the dense small-`n_x` path
    re-factorizes a cheap Hessian and ignores it. `2L`-`4L` is a good
    range for a slow beta arm.

  - `k_quality` (`"report"`) – the reliability intent for the outer
    Pareto-\\\hat{k}\\, a single statement of how reliable the fit
    should be. `"report"` (default) computes the diagnostic and reports
    the achieved band. `"ok"` / `"good"` additionally name a TARGET band
    (the \\\hat{k}\\ confidently usable, resp. good) and raise the
    default `k_samples` (to `800L` / `2000L`, unless you set it) so the
    bootstrap CI can resolve it. `"none"` disables the diagnostic. The
    fit carries an honest verdict – `k_quality_requested`,
    `k_quality_reached`, `k_quality_best`, `k_quality_miss`,
    `k_quality_reason`, `k_quality_rounds`, `k_quality_k_trace` – and
    never silently downgrades: if the requested band is not confidently
    met it reports the band actually reached and why. For `"ok"` /
    `"good"`, when the first fit does not reach the band the engine
    escalates by REFINING THE INTEGRATION GRID (see `k_refine`),
    widening / densifying it where the posterior mass escapes its
    current bounds and re-diagnosing, up to `k_max_rounds` rounds.
    Refinement is the first lever on either kind of miss because it
    lowers \\\hat{k}\\ itself rather than the uncertainty around it.
    Once refinement is exhausted – no boundary mass left to chase – what
    remains depends on the miss (`k_quality_miss`): a `"resolution"`
    miss (\\\hat{k}\\ confidently outside the band) ends the chase,
    while a `"precision"` miss (the bootstrap CI straddling a boundary,
    so \\\hat{k}\\ may already be inside the band) spends its remaining
    rounds doubling the importance-draw budget, the one lever refinement
    does not touch.

  - `k_refine` (`"grid"`) – the integration-refinement rung for
    `k_quality` `"ok"` / `"good"`. `"grid"` (default) re-fits with
    adaptive grid refinement (`adaptive_grid`) each escalation round,
    driven by the bad \\\hat{k}\\, so a too-coarse / too-narrow grid is
    widened / densified where the importance weight concentrates until
    the band is reached or the budget is spent. `"ccd"` instead refines
    a few high-weight, mutually non-adjacent interior cells with local
    curvature-aware CCD node clouds (see `local_ccd`), the right rung
    when the grid is too coarse to resolve a sharply-peaked direction
    rather than too narrow; it forces a tensor base grid (the curvature
    stencil needs axis neighbours) and engages only on the multi-block
    path at \>= 4 transformable latent axes. `"none"` disables
    refinement: the band is reported but not chased.

  - `k_max_rounds` (`2L`) – the escalation round budget for `k_quality`
    `"ok"` / `"good"`: the maximum number of re-fit rounds after the
    first fit. A refinement round allows one more pass than the last
    refinement round did; a round taken after refinement is exhausted
    leaves the grid where it stands and doubles the importance-draw
    budget instead. `0L` disables escalation (single-shot, the band is
    reported but not chased).

  - `diagnose_k` (`TRUE`), `k_samples` (`500L`) – compute the outer
    Pareto-\\\hat{k}\\ accuracy diagnostic by importance-sampling the
    joint hyperparameter posterior against the proposal the integrator
    fits (mixed per-axis transforms: `log` for positive scales, logit
    for the BYM2 mixing weight, identity for the copy coefficient
    \\\alpha\\). `k_samples` is the number of importance draws, each one
    an extra inner joint solve, and is where more tail information comes
    from: a tighter k-hat needs MORE actual tail ratios, so increase
    `k_samples` (not `k_bootstrap`). It is not a pure precision knob,
    though. Under the automatic PSIS tail rule (`min(S/5, 3 sqrt(S))`)
    the fitted tail FRACTION shrinks as `3 / sqrt(S)`, so a larger
    budget describes a DEEPER quantile of the weight distribution and
    the reported k-hat can move materially – measured on a synthetic
    heavy-tailed outer target, 0.57 at 500 draws and 7.94 at 50000
    (gcol33/tulpa#631). Set `k_tail_points` in proportion to `k_samples`
    to hold the fraction and get a strictly sharper estimate of the same
    number; the `k_quality` escalation's draw rung does exactly that.
    The draws are RNG-restored so the fit's modes / draws are unchanged.
    A fit carrying an axis whose support is not safely known (an hsgp_mo
    cross-output `rho`) declines to the quadrature-ESS fallback
    (`pareto_k = NA`). `FALSE` skips the diagnostic. `"by_arm"`
    additionally computes a k-hat restricted to each arm's
    hyperparameter axes (the other arms held at their posterior mean),
    reported in `pareto_k_by_arm`, to localise which arm drives a
    tail-heavy joint k; the joint k itself is unchanged. Per-arm k is
    defined with two or more arms and declines when fewer than two arms
    carry an axis.

  - `k_threads` (`NULL`) – outer-thread width for the diagnostic's
    importance batch. The `k_samples` re-solves are independent and run
    after the grid (every core free), each solved single-threaded once
    the batch saturates the pool, so widening it is a bit-identical
    wall-clock speedup (the k-hat is unchanged). `NULL` follows the
    fit's own thread grant – the larger of `n_threads_outer` and the
    inner `n_threads` – so a serial fit keeps a serial diagnostic while
    a threaded fit gets a free parallel one. `"auto"` uses the physical
    performance-core count (capped at 2 under R CMD check); an integer
    pins the width (`1L` forces serial). Always capped at `k_samples`.

  - `k_bootstrap` (`1000L`) – bootstrap replicates for the outer
    Pareto-\\\hat{k}\\ uncertainty. The k-hat is a single fixed number
    for a fit + proposal; its sampling uncertainty GIVEN the proposal is
    estimated by resampling the diagnostic's raw importance log-ratios
    with replacement and re-fitting the GPD tail `k_bootstrap` times (no
    new inner solves). Reports `pareto_k_se_boot` (bootstrap SE),
    `pareto_k_ci_low` / `pareto_k_ci_high` (the 2.5\\ closed-form
    GPD-shape MLE asymptotic SE \\(1 + k)/\sqrt{M}\\, a cross-check),
    and `pareto_k_band_confident` (TRUE iff the bootstrap CI lies within
    one reliability band). The bootstrap measures how UNSTABLE the
    current tail estimate is; it cannot create tail information.
    Increase `k_samples`, not `k_bootstrap`, to obtain more tail
    information. `0L` skips it (point k-hat only). The per-arm k carries
    the same fields.

  - `k_tail_points` (`NULL`) – number of upper-tail order statistics for
    the GPD fit. `NULL` uses the automatic PSIS rule \\\lceil\min(0.2 N,
    3\sqrt{N})\rceil\\. An explicit value is an EXPERT tail-threshold
    control, capped at the 20\\ so the fit stays an extreme tail; it is
    NOT a precision knob (a request that drags body ratios into the tail
    lowers variance but biases the k-hat). The used and requested counts
    are reported in `pareto_k_tail_points` /
    `pareto_k_tail_points_requested`.

  - `k_conf_bands` (`NULL`) – the reliability-band boundaries the
    bootstrap CI is tested against for `pareto_k_band_confident`. `NULL`
    (default) uses the sample-size-dependent boundaries \\c(0.5,
    \min(1 - 1/\log\_{10} S, 0.7))\\ at the realised draw count \\S\\
    (Vehtari et al. 2024): the good cut is 0.5 and the usable cut
    tightens below 0.7 for small \\S\\ (about 0.565 at \\S = 200\\,
    reaching 0.7 only past \\S \approx 2154\\). Supply a
    strictly-increasing numeric vector to fix the boundaries instead,
    e.g. `c(0.5, 0.7)` for the size-independent good / ok / unreliable
    split.

  - `diagnose_skew` (`TRUE`), `skew_idx` (`NULL`) – compute the
    inner-Laplace skewness diagnostic (`$inner_skew`, gamma_3, Rue
    Martino & Chopin 2009 Sec 3.2.3) at the fitted MAP grid cell: one
    extra Newton solve via the same `kernel_fn` the outer diagnostic
    reuses, scoring every arm's fixed-effects coefficients by default
    (pass `skew_idx`, 1-based indices in the joint
    `[all arm betas | all arm random effects | blocks]` latent layout –
    see `$arm_layout` – to probe additional indices). This is the
    complementary layer to `diagnose_k`: that scores the outer
    hyperparameter-grid integration around a FIXED inner Laplace, this
    scores whether that inner Gaussian approximation is itself a good
    fit. A genuinely coupled arm (`cell_coupling != "separable"` on that
    arm, e.g. tulpaObs's `occu_cover`) has no per-obs likelihood for the
    separable formula to score; it is scored instead by the contraction
    of the cell third-derivative tensor, which differences the cross-arm
    Hessian the coupling spec already returns. A fit that can carry
    neither reports `NaN`, not a silently wrong 0, and
    `$inner_skew_declined` says WHY – `"coupled_arm"` marks arms the
    inner layer could not score at all, distinct from a diagnostic that
    was simply switched off – while `$inner_skew_arms_declined` names
    the arms with no oracle, including on a partially scored fit. See
    [`diagnostics()`](https://gillescolling.com/tulpa/reference/diagnostics.md)
    for the combined verdict.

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
    fixed-effect draws, wherever the combined inner band (`gamma_3` and
    the inner importance k-hat) says the leading-order expansion is in
    its regime, and the mode mixture with its quantiles everywhere else.
    The mean is the mixture over outer cells of each cell's
    leading-order posterior mean, mode + (1/2) Sigma A' (l”' \* s) (the
    centre `gamma_1 + gamma_3 / 2` in posterior SDs, the shift
    [`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md)
    centres its nodes with), formed in each cell's own solve;
    `$grid_mean_shift` holds each weighted cell's shift for the whole
    latent vector and `$grid_mean_shift_declined` why none was formed.
    The latent draws
    ([`tulpa_posterior_draws()`](https://gillescolling.com/tulpa/reference/tulpa_posterior_draws.md)),
    the random effects
    ([`ranef()`](https://gillescolling.com/tulpa/reference/ranef.md))
    and the predictions centre each cell at the same shifted mode. Modes
    and weights are untouched, so a fit run with it off reports the mode
    mixture it reported before. The band that bounded the relocation
    itself (`centre_unreliable`) is off (`Inf`): every finite cutoff was
    measured to decline the coefficients the correction helps most.
    `$skew_correction` records the per-coefficient `gamma_3`, `gamma_1`
    and the centre they form, the band, the k-hat, the combined band,
    the eligibility and the reason behind it; the `skew_applied`
    attribute on [`summary()`](https://rdrr.io/r/base/summary.html) /
    [`confint()`](https://rdrr.io/r/stats/confint.html) records what was
    actually used at the requested level. A FULLY COUPLED fit declines
    it: the location term's contraction against a covariance block is
    not reachable from the cell third-derivative oracle, and an absent
    `gamma_1` is never read as zero. Such a fit therefore reports what
    it reported before the default moved, to the bit – a declined
    coefficient keeps the grid-mixture read. See
    [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
    for the measurement behind the default.

  - `n_quad` (`1`) – the inner marginal. `1` is the Laplace
    approximation at the joint mode. Above 1, for a single arm whose
    latent blocks are random effects (`iid`, `miid`) over one grouping
    factor, each group's random effects are integrated by `n_quad`-point
    adaptive Gauss-Hermite quadrature and the fixed effects by a Laplace
    step over the result, the inner marginal of
    [`tulpa_re_aghq()`](https://gillescolling.com/tulpa/reference/tulpa_re_aghq.md)
    and of `tulpa_re_cov_nested(n_quad = )`. It reduces the
    small-cluster variance attenuation of binary and low-count data. The
    groups are integrated out, so such a fit keeps no latent precision,
    runs no cheap-pass screen, skew probe or skew correction, refuses
    `subspace_debias` / `cila`, and reports `ranef_unavailable` in place
    of per-group effects.

  - `subspace_debias` (`FALSE`) – the same `method = "fast"` or
    `method = "exact"` composition and controls as
    [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md).
    Fast correction uses the Gaussian conditional-mean surface and keeps
    Gaussian nuisance carry and Laplace cell weights. Exact correction
    applies full-latent true-density MH within cells and shared unbiased
    IS correction of their weights, gated by PSIS. Finite outer-grid and
    importance errors keep the result Tier 2. Hard constraints and a
    solver without a usable Cholesky factor decline explicitly. The
    selected set, per-cell source chains and correction diagnostics
    travel on the fit.

  - `cila` (`FALSE`) – corrected integrated Laplace, the second
    inner-layer debias (after Lai, Margossian and Sheldon,
    arXiv:2605.20345). At every outer cell it draws `n_points` points
    from the whole inner Gaussian, weights each by the exact joint
    density it came from, and reports the weighted particles. The
    conditional latent integrals converge as particle effort grows.
    Finite outer-grid error remains, so this remains Tier 2. `TRUE`
    takes the defaults; a list overrides `n_points` (`1024L`), `variant`
    (`"qmc"`, a Sobol net; `"is"` for iid draws, `"rqmc"` for the net
    under `n_shift` random shifts), `n_shift` (`8L`), `n_draws` (the
    reported draw count) and `seed` (the auxiliary stream, engine-owned
    so requesting the correction leaves every other posterior draw
    unchanged). Below 512 points a cell's particle set is too coarse to
    be a marginal at all and the request is refused. The correction
    reports DRAWS, so every coefficient-facing method reads them instead
    of the grid's Gaussian mixture, and the corrected per-cell masses
    become the fit's own `weights` / `log_marginal` with
    `weights_source` reporting `"cila"`; the pre-correction pair is kept
    as `$cila$laplace` and `$cila$retained_mass` is the original share
    of the cells that produced a usable particle set. `$cila` also
    carries the variant actually run and the PSIS grade (`pareto_k`,
    `rel_ess`) of the correction's own weights. A cell whose inner solve
    factorized SPARSELY draws through the CHOLMOD factor's own
    triangular and permutation solves; an LDL' factor carries no square
    root to draw with and is declined with `"sparse_factor_not_ll"`.

  - `auto_recenter` (`TRUE`) – re-centre a default outer grid axis on
    its posterior mode and refit when the fit rails against a boundary
    node. `FALSE` places no axis, whatever its grid is, and records
    `outer_grid_recenter_declined = "auto_recenter_disabled"`. It
    governs placement only: the refinement passes still add levels to
    each axis as `axis_refine` allows, and the at-mode pass can add them
    beyond the declared span; `axis_refine = "none"` together with
    `FALSE` integrates the grid exactly as given. The joint FIELD
    rescues trigger on the whole grid's collapsed-edge regime rather
    than on a per-axis rail, so the per-axis policy names
    [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
    takes (`"rail"`, `"resolve"`, `"always"`) are refused here with an
    error rather than accepted and ignored. A per-arm dispersion axis
    (`phi_grid`) is the exception and fires on its own sizing: it is
    crossed onto the tensor independently of the field's geometry, so
    whether the field's grid collapsed says nothing about whether the
    dispersion axis brackets its own posterior. The copy scale `alpha`
    fires the same way when its grid is the engine's own or a wrapper's
    [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
    default: its continuum is laid at the mode and its "no coupling"
    atom at 0 kept, and an axis whose posterior sits on that atom is
    left where it is. Every axis that fires is laid from the ONE outer
    mode the placement mode-find reached, and the grid is refit once
    with all of them (gcol33/tulpa#925). `FALSE` holds these axes too.

  - `recenter_pilot` (`FALSE`) – detect the placement above on a THINNED
    grid rather than on the full one. Placement reads two things, the
    argmax cell and an FD curvature stencil at it, and reads both off
    `log_marginal`; neither is read off the integration the detecting
    pass paid for, so every inner Newton solve of that pass is discarded
    the moment a placement fires. With the pilot on, the detecting grid
    keeps each axis's endpoints and at most `TRUE`'s three nodes between
    them (an integer names its own resolution), and the full grid is
    solved once, at the placed axes.

    Off by default because the trade is a property of the WORKLOAD. With
    `F` full cells, `P` pilot cells and a firing rate `p`, the
    un-piloted cost is `F + p (S + F)` against the pilot's
    `P + p S + F`, so the pilot pays exactly when `P < p F`. Measured on
    a 3-axis (sigma, alpha, phi) donor + copy fixture over 48 paired
    seeds: 0.78x the cells solved on the configuration that places on 10
    of 12 seeds, and 1.29x on the one that never places.

    A coarse detector is not the same detector. The collapse trigger is
    `ess_grid < 2`, which falls with the cell count, so a pilot fires
    somewhat more readily than the full grid: on that same sweep the two
    disagreed on 9 of 48 pairs, every one of them the pilot placing
    where the full grid did not, and 7 of the 9 reached a HIGHER maximum
    inner log-marginal after placing (+0.35 to +2.14 nats) while 2 lost
    0.46 and 0.72. It cannot go the other way: a declined pilot is
    followed by the full fit, which then gets its own detection, so the
    pilot only ever adds a placement. A fit that declines both is
    bit-identical to the same fit with the knob off. What the pilot
    detected on is recorded in `outer_grid_pilot`.

  - `max_grid_cells` (`NULL`, no ceiling) – a ceiling on a multi-block
    tensor outer grid's cell count, refused before any inner solve with
    the axes that produced the count. The count is the number of inner
    solves, so it includes an active `phi_grid`: 2500 latent cells
    crossed with 4 dispersion values are 10000 cells. It bounds the
    dense tensor, including the one a declined `"grid_adaptive"` falls
    back to. The storage planner also applies when this ceiling is
    unset.

  - `checkpoint` (`NULL`) – grid-cell checkpoint/resume. Set
    `list(path = "fit.ckpt", resume = TRUE)` to make a killed or
    interrupted fit resumable: each completed outer-grid cell is
    appended to `path`, and a later call with the same responses +
    grid + control loads the finished cells and solves only the rest.
    EVA-scale joint fits run for hours, so a wrapper teardown, reboot,
    or OOM near the end otherwise loses the whole run. `resume = TRUE`
    (the default when a `path` is given) continues from an existing
    file; `resume = FALSE` removes it first and starts over.
    Adaptive-grid refinement cells are checkpointed under their own
    coordinate keys, so resume covers them too. A file written for
    different data or solver settings is rejected (fingerprint mismatch)
    rather than resumed onto a stale result.

## Value

A list of class
`c("tulpa_nested_laplace_joint", "tulpa_nested_laplace", "list")` with:

- `theta_grid`, `theta_names` – outer-grid hyperparameter values
  (includes a copy block's `b<k>.alpha` axis when `copy` is set).

- `log_marginal`, `weights` – per-grid-point log-marginal and
  integration weights (sum to 1).

- `theta_mean`, `theta_sd` – posterior moments per hyperparameter,
  including `b<k>.alpha` when `copy` is set. Divergent range and
  precision moments are `Inf`; `moment_existence` records the prior
  tail, likelihood boundary decay and the reason. `theta_log_mean` and
  `theta_log_sd` retain finite log-range moments.

- `theta_median`, `theta_ci_lo`, `theta_ci_hi` – weighted-quantile
  median and 2.5/97.5 empirical CI per hyperparameter axis (same names
  as `theta_mean`). Recommended summary for right-skewed scale-like axes
  (alpha at small n_pos, sigma/range/phi near a boundary), where the
  posterior mean is pulled by the right tail away from the bulk and
  `mean +/- 1.96 sd` mis-states the uncertainty.

- `theta_sd_source` – per axis, what the reported SD was read off:
  `"weighted"` (the spread of the weights, on a resolved axis),
  `"stencil"` (a parabola at the modal node) or `"within_cell"` (the
  modal node's mass spread over its cell, the read the interval of an
  unresolved axis comes from). `theta_sd_stencil_declined` says why a
  parabola was not formed. `"nonexistent"` identifies a divergent SD.

- `modes` – `[n_grid x n_x]` matrix of inner modes.

- `fitted_eta` – `[n_grid x N]` matrix of the linear predictor at each
  cell's own mode, offset and latent field included. Present on a
  single-arm fit, which is the one that has a single linear predictor to
  report; a cell that was pruned or whose block preparation failed reads
  `NA`. `fitted_eta_var` is its per-cell within-cell variance, present
  under `control$fitted_var` (the default). These marginal variances
  describe each row separately.

- `n_iter` – inner Newton iterations per grid point.

- `arm_layout` – list with per-arm `beta_start`, `re_start`, spatial
  offset(s) and `n_x` for decoding modes.

- `prior`, `responses`, `copy` – echoed inputs.

- `timing` – named numeric of wall-clock seconds: `total` plus the
  `setup` (validation / encoding / grid construction), `grid` (inner
  Laplace solves, including adaptive-refinement and consistency passes),
  `postproc` (weight / moment / marginal assembly) and `diagnostics`
  (outer Pareto-\\\hat{k}\\) phases. The `grid` phase is the one that
  scales with grid size and core count. Surfaced one-line in `print`.

- `pareto_k`, `pareto_k_is_ess`, `pareto_k_scope` – outer
  Pareto-\\\hat{k}\\ accuracy diagnostic and its importance-sampling ESS
  (both `NA` when `control$diagnose_k = FALSE` or the fit declines; see
  the `diagnose_k` control knob). `pareto_k < 0.7` indicates the nested
  integration is reliable; `>= 0.7` that the (skewed / heavy- tailed)
  hyperparameter posterior is misfit by the Gaussian grid and the fit
  should escalate to an exact debias.

- `pareto_k_declined` – when `pareto_k` is `NA`, WHY: `"not_requested"`
  (`control$diagnose_k = FALSE`; nothing is wrong),
  `"unguessable_axis: <axis>"` (a support the engine will not guess,
  e.g. a multi-output HSGP's cross-output `rho` – a PERMANENT limitation
  of that family, so read the quadrature ESS instead),
  `"draws_too_few"`, `"grid_too_small"`, `"no_varying_axis"`,
  `"degenerate_proposal"` (the outer mode curvature came back non-finite
  – a signal about the fit), `"not_applicable"`, or
  `"internal_inconsistency"` (an engine bug worth reporting). `NA` on a
  fit whose \\\hat{k}\\ WAS computed.

- `pareto_k_proposal_source` – how the outer importance proposal the
  \\\hat{k}\\ scores was built: `"mode_hessian"` from the Laplace
  curvature at the hyperparameter mode (the CCD design's, or a
  finite-difference Hessian when a sharp posterior collapses the grid),
  `"grid_moment"` from the grid-weighted covariance, `"moment_matched"`
  when the moment-matching refinement improved on either,
  `"grid_mixture"` when the faithful mixture-over-grid-cells proposal
  won, or `"skew_normal"` when the skew-normal rescue did. `NA` when the
  diagnostic is off or declines. The mode-Hessian source keeps the
  \\\hat{k}\\ meaningful when the grid concentrates on ~1 cell.

- `pareto_k_regime` – whether the outer grid actually integrated
  hyperparameter uncertainty: `"spread"`, or `"collapsed_interior"` /
  `"collapsed_edge"` when the quadrature effective sample size falls
  below two cells so the integration has degenerated to a point
  evaluation at the modal hyperparameter. An interior collapse is benign
  (the grid bracketed the mode; the fit is empirical Bayes at that mode
  and only the integrated hyperparameter uncertainty is missing); an
  edge collapse means the mode sits at an extreme node, so the grid may
  be too narrow. Attached from the stored weights, so it is present even
  with `control$diagnose_k = FALSE`.

- `pareto_k_grid_edge_axes`, `pareto_k_grid_edge_sides` – for an edge
  collapse, which axes the dominant cell sits against and on which side
  (`"lower"` / `"upper"`); widen those axes and refit to confirm the
  mode is bracketed. Axes the grid pins to one value are excluded
  (pinned, not at a boundary).

- `axis_span` – per outer axis, the span the fit worked over and the two
  terms that separate it from the nodes it was given: `nodes` (the range
  of the axis's initial continuum nodes), `declared` (their support,
  i.e. those nodes plus the half node step the outermost cells own – for
  `k` equally spaced nodes that is `k / (k - 1)` times the node range on
  the axis's integration coordinate, so 2x at two nodes and 1.125x at
  nine), `integrated` (the region the final grid's cell measure
  integrates, the same interval `axis_support` reports), `refine` (the
  mode refinement ran under: `"none"` / `"densify"` / `"extend"`) and
  `n_nodes` (initial and final continuum node counts).

- `outer_grid_placement` – `"fixed"` (the default axes were used as-is)
  or `"auto_recentered"` when a railed or unresolved axis triggered the
  mode-Hessian recenter-and-refit (see the `prior` argument above).
  `outer_grid_recenter_attempts` (integer) and `outer_grid_prior_added`
  (logical: whether the light default PC(U=3, alpha=0.01) sigma prior
  was applied) are set alongside it, plus
  `outer_grid_prior_declined = "prior_pinned"` when a second attempt ran
  but a pinned `prior_sigma`, at the door or on a block, held that prior
  back.

- `outer_grid_recenter_declined` – on a `"fixed"` placement, why the
  recenter did not run: `"grid_not_collapsed"` (the grid already
  brackets the mode – the common case, no refit needed), `"axis_pinned"`
  (the caller pinned the axis's grid; mark it with
  [`auto_grid()`](https://gillescolling.com/tulpa/reference/auto_grid.md)
  if it is a default rather than a choice), `"default_axis_pinned"` (a
  wrapper package declared the nodes with `auto_grid(place = FALSE)` and
  asked for them as written – nothing you pinned), or
  `"no_usable_curvature"` (the outer mode-find the recenter lays the
  axis from did not reach a mode with a usable curvature, e.g. a
  car_proper grid whose `rho_car` axis has unguessable support). Absent
  when the fit WAS recentred. A joint fit's field SD and its per-arm
  dispersion are placed by different passes over the same grid, and this
  slot reduces over them rather than holding the last to speak: an axis
  held because it was declared does not stand as the fit's answer while
  a pass with a movable axis has one.

- `outer_grid_axis_declined` – the same question PER AXIS, as a named
  character vector. The slot above holds one reason for the whole fit
  and is written only while the fit is unplaced, so on a fit where one
  axis moved and another did not it says `auto_recentered` and nothing
  about the axis that stayed – which is the axis `grid_coarsest_axis`
  then names. Written for every block axis the pass walks (`b<k>.sigma`,
  `b<k>.tau`, ...) and for each per-arm dispersion `phi_<arm>`, and
  carried across a later pass placing a different axis; absent on a fit
  no pass declined an axis of. An axis a pass DID move that still rails
  reads `"attempts_exhausted"` (or the reason its last attempt could not
  be laid), and is the axis the railed-mode warning names.

- `outer_grid_pilot` – present only when `control$recenter_pilot` ran:
  the pilot's resolution (`n_pilot`), its cell count (`cells`), the axes
  it thinned (`axes`) and those it could not (`axes_kept`), and what the
  placement was DECIDED from – the pilot's own `regime`, `ess_grid` and
  `edge_axes`. The reported grid is never the grid the trigger was read
  on, so a two-pass fit is legible from the object rather than only from
  the progress log.
  `outer_grid_pilot_declined = "pilot_placement_declined"` records a
  pilot whose detection placed nothing and which was therefore followed
  by the full fit and the full fit's own detection.

- `outer_grid_recenter_sd_clamp`, `outer_grid_recenter_sd_raw`,
  `outer_grid_recenter_sd_used` – on a recentred fit, one entry per
  moved axis: which mode-SD bound the placement hit (`"none"` /
  `"floor"` / `"ceiling"`), the SD the finite-difference stencil
  MEASURED, and the SD the axis was actually laid from. A clamped axis
  was laid from a substituted spread rather than a measured one, and the
  reported interval is read off that span; the two used to be
  indistinguishable on the fit.

- `pareto_k_outer_skew` – per-axis skewness of the hyperparameter
  marginal in the proposal's whitened coordinate, present only when a
  \\\hat{k}\\ above the good band triggered the skew-normal rescue pass.
  It is the EXPLANATION for an inflated \\\hat{k}\\: a symmetric
  Gaussian proposal against a right-skewed variance-component marginal
  has a heavy importance-ratio tail whatever the integration's quality.
  `NULL` when the Gaussian proposal already fit.

- `pareto_k_se_boot`, `pareto_k_ci_low`, `pareto_k_ci_high`,
  `pareto_k_se_formula`, `pareto_k_tail_points`,
  `pareto_k_tail_points_requested`, `pareto_k_band_confident` – the
  outer Pareto-\\\hat{k}\\ uncertainty, present whenever the diagnostic
  ran. `pareto_k_se_boot` is the bootstrap SE of the k-hat and
  `pareto_k_ci_low` / `pareto_k_ci_high` its 2.5\\ quantiles – the
  estimator's sampling spread GIVEN the proposal, not a posterior
  credible interval; `pareto_k_se_formula` is the closed-form GPD-shape
  MLE asymptotic SE cross-check. `pareto_k_tail_points` is the GPD tail
  size used and `pareto_k_tail_points_requested` the `k_tail_points`
  request (`NA` when automatic). `pareto_k_band_confident` is TRUE iff
  the bootstrap CI lies within one reliability band, `NA` when the
  bootstrap was off or could not fit. `diagnose_draws` and
  `diagnose_cost_ratio` (the diagnostic's draw budget and its wall-clock
  cost relative to the fit) are attached at the top level.

- `pareto_k_by_arm`, `pareto_k_by_arm_is_ess`, `pareto_k_by_arm_scope` –
  present only with `control$diagnose_k = "by_arm"`. Named (by arm)
  outer Pareto-\\\hat{k}\\ restricted to each arm's hyperparameter axes,
  the other arms held at their posterior mean, so a tail-heavy joint k
  can be localised to one arm. A per-arm entry is `NA` when that arm
  carries no varying axis. Each arm carries its own bootstrap
  uncertainty: `pareto_k_by_arm_se_boot`, `pareto_k_by_arm_ci_low` /
  `pareto_k_by_arm_ci_high`, `pareto_k_by_arm_se_formula`,
  `pareto_k_by_arm_tail_points` and `pareto_k_by_arm_band_confident`.

- `k_quality_requested`, `k_quality_reached`, `k_quality_best`,
  `k_quality_miss`, `k_quality_reason`, `k_quality_rounds`,
  `k_quality_k_trace` – the reliability verdict for the
  `control$k_quality` intent. `k_quality_requested` echoes the intent;
  `k_quality_best` is the band THIS fit reached (`"good"` / `"ok"` /
  `"unreliable"`, or `"uncertain"` when the bootstrap CI crosses a
  boundary) – the band of the returned fit, not the best band seen while
  escalating, which `k_quality_k_trace` carries; `k_quality_reached` is
  `TRUE`/`FALSE` for an `"ok"` / `"good"` target (`NA` for `"report"` /
  `"none"`), never silently downgraded; `k_quality_miss` classifies a
  miss as `"resolution"` (the \\\hat{k}\\ confidently outside the band –
  a grid deficiency) or `"precision"` (the bootstrap CI straddling a
  boundary – the estimator's variance), `NA` when there is no miss to
  classify, and is what the escalation reads once refinement is
  exhausted; `k_quality_reason` records why it stopped;
  `k_quality_rounds` is the number of escalation re-fits performed (`0`
  when the first fit sufficed or escalation was off); and
  `k_quality_k_trace` is the outer \\\hat{k}\\ round by round, starting
  at the first fit's, so a chase that did not descend monotonically is
  visible. The refinement rungs rebuild the proposal from the grid they
  just changed, so a rising trace is a re-founded proposal on a strictly
  larger grid rather than a worse fit, which is why the LAST round is
  returned rather than the lowest-\\\hat{k}\\ one.

- `adaptive_grid_info` – when `adaptive_grid = TRUE`, a list with
  `triggered_axes` (character) and `n_points_added` (integer) describing
  the refinement passes. NULL otherwise.

- `local_ccd_info` – when `local_ccd` engaged (or `k_refine = "ccd"`), a
  list with `n_cells_refined`, `n_nodes_added`, the refined `cells`, the
  `n_cells_before` / `n_cells_after` grid sizes, `n_design_nodes` (the
  cells that carry an in-cell design weight rather than their own mass),
  `design_mass` (the share of the integration weight sitting on them)
  and `cell_share` (the share each refined cell held on the BASE grid,
  before any node was placed). The two shares differ: the replacement
  nodes sit nearer the peak than the cell's own coordinate did, so
  refining raises the share the refined region holds, and reading both
  separates how concentrated the base grid already was from how much the
  refinement concentrated it. Three per-cell readings come with it, on
  three orthogonal axes, none of them gating anything. Shape: `misfit`
  (the standardized cubic magnitude of the part of the cell the design
  cannot represent, the one reading `skew_max` gates on, with
  `misfit_declined` / `cells_declined` for the cells put back as their
  own mass atoms). Centring: `offset` (the norm of the whitened
  gradient, i.e. how far the cell's own peak sat from the cell's
  coordinate in units of its marginal spread) and `mode_gain` (the same
  displacement in the cell's own curvature units, `0.5 * g' (-H)^-1 g`
  in nats, read off the same fit's quadratic coefficients and comparable
  across cells whose curvature differs; `NA` where `-H` is not positive
  definite, a cell with no interior peak to be displaced from). Mass:
  `log_mass_ratio` (the cell's refined mass over the coarse atom it
  replaced, `log_mass_refined - log_mass_coarse`, both carried on the
  log scale with the cell's outer design weight in them) and
  `max_node_weight` (the share the single largest node takes of its own
  cell's refined mass). Each carries a `_declined` twin for the cells
  the gate put back, whose nodes were evaluated before the score was
  read. `misfit` certifies that the design can represent the cell's
  shape and nothing more: a cell can be exactly quadratic and still be
  read at a point that is not representative of it (`offset` /
  `mode_gain`), and refining it can still move how much mass it competes
  for against its unrefined neighbours (`log_mass_ratio`, the
  embedded-rule local error indicator of adaptive cubature). NULL when
  local CCD was off or declined (`< 4` axes, an active `phi_grid`, or no
  peaked interior cell).

- `integration_requested`, `integration_declined` – what `integration`
  asked for, and why the requested CCD or adaptive lattice did not run.
  `$integration` names the integrator that RAN, and `.nl_node_support()`
  keys the interval construction off it, so a caller who asked for a
  moment rule and received a density grid reads the reason here rather
  than inferring it. `integration_declined` is `NA_character_` when
  nothing was declined, and otherwise one of `"axis_count"` (fewer
  transformable latent axes than the requested mode's threshold),
  `"axis_scale"` (a large design uses the declared axis ranges for
  scaling), `"unguessable_axis"` (a multi-output HSGP's cross-output
  `rho`), `"degenerate_axis"` (a single-valued axis), `"modefind_ridge"`
  / `"modefind_boundary"` / `"modefind_degenerate"` /
  `"modefind_failed"`, `"hessian_singular"`, `"hessian_not_pd"`,
  `"copy_atom_components"` (more copy atoms than the design splits into,
  see `copy_atom_mass`), `"copy_atom_mass"` (a declared atom mass
  outside `[0, 1)`) or `"placement_budget"` (placing the design would
  cost more inner solves than integrating the tensor grid it replaces;
  see the `ccd_budget` control knob). Under
  `integration = "grid_adaptive"` it is one of `"adaptive_small_grid"`
  (fewer outer cells than `adaptive_grid_min_cells`),
  `"adaptive_degenerate_lattice"`, `"adaptive_seed_failed"` (no finite
  marginal in the coarse seed), `"adaptive_diffuse_seed"` /
  `"adaptive_flood_cap"` / `"adaptive_kept_cap"` (the posterior mass
  spreads over more than `adaptive_grid_max_frac` of the dense grid,
  read at the seed, during the flood, or on the closed kept region), or
  `"adaptive_error"` (the flood raised an error, reported as a warning
  carrying its message); the fit then integrates the dense tensor.
  Multi-block fits only.

- `ccd_modefind_evals`, `ccd_modefind_budget`, `ccd_modefind_rounds`,
  `ccd_modefind_seconds` – what PLACING the CCD cost: inner Newton
  solves spent by the mode-find (seed, step calibration and every round
  of every mixture component), the ceiling they were spent against, the
  rounds taken and the wall-clock seconds. Present on any multi-block
  fit that attempted a placement, including one that declined – a
  decline reports what it had already paid – and absent when no
  placement was attempted, which is not the same as a placement that
  cost nothing. Read alongside `$integration` to judge whether the CCD
  earned its design on this model rather than arguing it from the round
  caps.

- `weight_kind` – one entry per outer-grid cell, `"mass"` or `"design"`.
  A tensor cell holds the mass of its own cell and a CCD node holds a
  design weight, so a fit integrated by one rule reports one value
  throughout; a locally refined grid carries both, and this says which
  per cell instead of leaving it to be read off `integration`.

- `theta_interval_read`, `theta_interval_design_mass` – what the
  reported per-axis `theta_median` / `theta_ci_lo` / `theta_ci_hi` were
  read off, and how much of the integration weight sits on nodes whose
  cumulative sum is not a CDF. `"density"` is a weighted quantile over
  cells that discretize the posterior (`design_mass` 0), `"moment_rule"`
  an interval from the moments a central-composite design delivers
  (`design_mass` 1), and `"mixed"` the locally CCD-refined grid, which
  carries both kinds at once. A mixed support still reports the weighted
  quantile, which measured best against a converged reference in both
  `design_mass` regimes; the share is the regime variable, since on that
  part of the support the quantile is bounded by the refined cells' own
  grid neighbourhoods rather than by the posterior. Every nested path
  stamps the pair, not only the multi-block driver.

- `within_cell_requested`, `theta_within_cell`,
  `theta_within_cell_declined` – the WITHIN-CELL construction the same
  intervals were read with. The kind above says what the integrator
  left; this says how each cell's mass was spread inside its own box
  when the grid was read back. `"log_quadratic"` is the default and
  interpolates each row's node log densities; `"box_uniform"`
  (`control$within_cell`) puts the cumulative full mass at each cell
  edge; `"chord"` puts the cumulative mid-mass at each cell coordinate,
  the same masses over the same boxes with the knots moved half a cell.
  The construction is recorded per axis, and an axis whose cell
  partition could not be built falls back to `"chord"` on its own with
  the reason in `theta_within_cell_declined` (`"support_<kind>"`,
  `"single_node"`, `"boxes_do_not_tile"`, `"no_usable_node"`). A
  `"log_quadratic"` request falls back to `"box_uniform"` first, with
  `"unresolved"` (no row resolves its own conditional),
  `"not_a_grid_axis"`, `"no_node_density"` or `"floor_cell"` (a copy
  scale whose lowest continuum cell runs down to its point mass at zero,
  which has no finite width on the log coordinate the interpolation is
  taken on) as the reason.

- `theta_cell_edge_coord`, `theta_cell_edge_declined` – per axis, the
  COORDINATE that axis's outer cell edges were mirrored in, and why the
  support the axis declares did not produce them. A declared support is
  authoritative: its mirrored edge is used when finite and inside it,
  and otherwise the axis reports its extreme grid coordinate – which the
  containment test has already placed inside the support – rather than
  falling through to a coordinate guessed from the node values, which is
  what put a lower bound of 0 on a `positive` axis and a bound above 1
  on a `unit` one. An axis that declares no support at all keeps the
  guess by design, but its mirrored edge is checked for being a
  representable double that brackets the coordinates, and falls back to
  the extreme grid coordinate with `"mirrored_edge_not_representable"`
  when it is not. `theta_cell_edge_declined` is `NA` where nothing was
  declined.

- `outer_grid_cell_width`, `outer_grid_axis_sd`, `outer_grid_h_over_sd`
  – per axis, the cell width and the posterior SD in that axis's own
  coordinate, and their ratio. A within-cell reconstruction resolves an
  interval endpoint to within one cell, so how much of the reported
  width and of its realized coverage is a property of where the grid
  fell rather than of the posterior is governed by this ratio; below
  `.nl_diag("grid_resolved")` the cells are narrower than the posterior
  they discretize and the two constructions converge to each other. NA
  on an axis whose own marginal is maximal at an endpoint, which is the
  placement question `outer_grid_railed_axes` reports.

- `outer_grid_resolution_declined` – per axis, why that axis carries no
  ratio, from the closed vocabulary `too_few_nodes`, `mode_at_edge`,
  `coord_not_finite`, `spacing_not_finite`, `stencil_degenerate`,
  `curvature_not_negative`; `NA` on an axis that scored. The reasons are
  not interchangeable: `mode_at_edge` says the grid does not contain
  that axis's own posterior mode, which is a stronger statement about
  the fit than any ratio, and the whole-grid `resolved` verdict is
  withheld while one is present rather than being read off the axes that
  did score.

- `prune_cheap_log_marginal`, `prune_mask`, `prune_n_pruned`,
  `prune_tol`, `prune_screen_iters` – present only when `prune = TRUE`
  and the safety gate did not fall back. Cheap-pass log-marginals at
  every cell – the truncated solve's value plus half its Newton
  decrement, the second-order estimate of the converged value the screen
  ranks by, so a cell whose inner mode had far to move from its warm
  start is not ranked on where the truncation left it
  (gcol33/tulpa#919); that decrement is `prune_screen_decrement` – a
  logical mask of pruned cells, the pruned-cell count, the threshold
  actually applied, and the screening depth the driver actually ran at.
  Pruned cells have `log_marginal = -Inf` so they get zero weight under
  `.nl_normalise_weights_safe`.

- `prune_log_gap_cut`, `prune_cheap_lm_spread`, `prune_min_keep`,
  `prune_n_floor_restored` – the screen read on the scale it operates
  on: how many nats below the best screened cell the tolerance cut at,
  how many nats the screened surface spans, the kept-cell floor applied,
  and how many cells that floor put back. A cut that is a sliver of the
  spread is a tolerance with no resolution on this grid.

- `prune_dropped_mass_bound`, `prune_n_repaired`, `prune_gate_mass` –
  the posterior mass the dropped cells may carry, with each lifted by
  the worst screening error measured on a kept cell; how many dropped
  cells the driver solved in full to bring that under the gate; and the
  gate.

- `outer_mode_carried` – `TRUE` on a placement refit that read the outer
  mode it was laid from rather than finding it again, which it does
  unless the placed grid rails.

- `prune_fallback_triggered`, `prune_fallback_reason` – present only
  when a fallback to the full grid fired. The returned fit is the
  full-grid (unpruned) result; the reason string records whether the
  cheap-pass safety gate tripped or the screened grid left the placement
  pass no curvature.

- `n_threads_outer_requested`, `n_threads_outer_realised` – the
  outer-grid width asked for and the width the grid ran at. The driver
  clamps the request to the team the OpenMP environment hands out, so a
  fit launched under `OMP_NUM_THREADS=1` with `n_threads_outer = 10`
  runs serial; the pair is what a timing has to be recorded against.

- `converged`, `n_iter`, `score_max` – per cell, whether the inner
  Newton reached a mode within `control$max_iter`, the iterations it
  took, and the largest absolute component of the joint penalized score
  at the mode it reported (the residual a cell that stopped short
  stopped at). A cell that stopped without a mode is solved again from
  the mode of its nearest converged cell (`nonconverged_resolve` counts
  the cells that first stalled and those the re-solve recovered); one
  that still has no mode stays in the integration at the value it
  stopped at, is listed in `nonconverged_cells` with the posterior mass
  such cells carry in `nonconverged_mass`, and is named by
  [`diagnostics()`](https://gillescolling.com/tulpa/reference/diagnostics.md).
  Past the screen's mass gate the fit warns.

## Copy blocks, (sigma, alpha) parameterization

A copy block couples one field into a second arm. Each arm's linear
predictor reads \$\$\eta\_{arm} = X\_{arm} \beta\_{arm} + \sigma\_{arm}
\cdot z_s,\$\$ where \\z_s\\ is a unit-precision latent (ICAR(tau=1) for
ICAR/BYM2, or the BYM2 mix; CAR_proper uses the structure of \\D -
\rho\_{car} W\\). The donor arm carries the block's amplitude \\\sigma\\
from its `sigma_grid` axis (`b<k>.sigma`), the copy arm \\\sigma\_{arm}
= \alpha \cdot \sigma\\, where \\\alpha\\ is a direct outer-grid axis
(`b<k>.alpha`) taken from `copy$alpha_grid`. The block's grid crosses
`(sigma, alpha [, rho / rho_car])`. Direct \\\alpha\\ as an outer-grid
axis (rather than a post-hoc ratio \\\alpha = \sigma\_{pos} /
\sigma\_{occ}\\) avoids plug-in bias on the weakly-identified ratio at
small `n_pos` and lets a regularizing hyperprior land on \\\alpha\\
directly. A non-copy block keeps its own parameterization: an `icar`
field on its precision `b<k>.tau`, a `car_proper` field on
`(b<k>.tau, b<k>.rho)`, a `bym2` field on `(b<k>.sigma, b<k>.rho)`.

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

## See also

[`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
for the single-arm engine.

## Examples

``` r
# \donttest{
set.seed(1)
S <- 25L                                   # shared spatial units (chain graph)
nb <- lapply(seq_len(S), function(s) setdiff(c(s - 1L, s + 1L), c(0L, S + 1L)))
nn <- lengths(nb)
field <- as.numeric(scale(cumsum(rnorm(S, 0, 0.4))))
mk_arm <- function(m, fam) {
  si <- sample(S, m, replace = TRUE); x <- rnorm(m)
  lin <- 0.2 + 0.5 * x + 0.8 * field[si]
  y <- if (fam == "binomial") rbinom(m, 1L, plogis(lin)) else lin + rnorm(m, 0, 0.5)
  list(y = as.numeric(y), n_trials = rep(1L, m), X = cbind(1, x),
       spatial_idx = si, family = fam, phi = if (fam == "gaussian") 0.5^2 else 1)
}
prior <- list(type = "icar", n_spatial_units = S,
              adj_row_ptr = c(0L, cumsum(nn)), adj_col_idx = unlist(nb) - 1L,
              n_neighbors = nn, sigma_grid = c(0.3, 0.7, 1.4))
fit <- tulpa_nested_laplace_joint(
  responses = list(occ = mk_arm(200L, "binomial"), pos = mk_arm(200L, "gaussian")),
  prior = prior)
#> [nested-laplace-joint] 1/3 cells (33%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 11 evals | |step| 0.519 | logpost -322.646 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 21 evals | |step| 0.0248 | logpost -322.6439 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 24 evals | Newton step 0.000202 sd | logpost -322.6439 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 24 evals | logpost -322.6439 | elapsed 0s | 0s/eval
fit$theta_mean        # shared field amplitude, integrated across both arms
#> b1.tau 
#>    Inf 
# }
```
