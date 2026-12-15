# Fit a tulpa model

Single entry point for fitting a Bayesian hierarchical model. `tulpa()`
parses the formula, builds the model matrices, selects an inference
backend through the tier/mode system (see
[`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md)),
assembles the arguments that backend needs, and dispatches.

The conditional Laplace fit uses the supplied random-effect scales.
Nested Laplace integrates over free scales. Hamiltonian Monte Carlo
samples them jointly with the other parameters.

## Usage

``` r
# S3 method for class 'tulpa_factor_fit'
print(x, ...)

tulpa(
  formula,
  data,
  family = "gaussian",
  mode = "auto",
  sigma_re = NULL,
  n_trials = NULL,
  weights = NULL,
  phi = 1,
  estimate_phi = FALSE,
  phi2 = NULL,
  beta_prior = NULL,
  re_prior = NULL,
  hyperprior = c("proper", "flat"),
  ziformula = NULL,
  zi_prior = NULL,
  warm_start = NULL,
  spatial = NULL,
  temporal = NULL,
  spatiotemporal = NULL,
  factors = NULL,
  baseline = NULL,
  control = list(),
  ...
)
```

## Arguments

- x:

  A `tulpa_factor_fit`, the fit `tulpa()` returns for a `factors =`
  model.

- ...:

  Reserved for future statistical arguments. Nothing is read from it
  today, so any entry errors: a stray name here is a misspelled argument
  or a tuning knob that belongs in `control`.

- formula:

  A model formula. Fixed effects, `(1 | g)` / `(1 + x | g)` random
  effects, and `offset(...)` terms are recognised. As in
  [`stats::lm()`](https://rdrr.io/r/stats/lm.html) and lme4, aliased
  fixed-effect columns of a rank-deficient design are dropped with a
  warning, and unused levels of a grouping factor are dropped. A
  binomial response may be logical (`TRUE` a success). A `.` among the
  fixed effects stands for the columns of `data` that have no other role
  ([`tulpa_parse_formula()`](https://gillescolling.com/tulpa/reference/tulpa_parse_formula.md)
  lists them); the coordinate, time and grouping columns of a `spatial`,
  `temporal` or `spatiotemporal` spec are left out too.

  A gaussian response may carry a bound term after a `|`:

  - `y | cens(lower, upper)` – each row records that the latent value
    fell in `(lower, upper]`. `NA` (or `-Inf` / `Inf`) leaves a side
    open, so `cens(NA, L)` is left-censored at `L` and `cens(U, NA)`
    right-censored at `U`; equal bounds record the value exactly. The
    bounds are what the likelihood reads: `y` may be `NA` on a censored
    row and, where present, lies in its interval. This is the gaussian
    Tobit / interval-censored likelihood, the one
    [`survival::survreg()`](https://rdrr.io/pkg/survival/man/survreg.html)
    fits with `dist = "gaussian"` and
    `Surv(lower, upper, type = "interval2")`.

  - `y | trunc(lb, ub)` – `y` is observed only inside `[lb, ub]`, and
    its density is the gaussian one renormalized to that range. Either
    bound may be left out (`trunc(ub = 10)`) or be infinite.

  Bounds are columns of `data` or expressions of them, or scalars. Both
  take `family = "gaussian"` (identity link) and every random-effect and
  field term the joint nested-Laplace door carries (areal, NNGP / GP and
  HSGP spatial fields; RW1 / RW2 / AR1 temporal fields; smoothers), and
  are fitted on that door with `mode = "auto"`, `"structured"`,
  `"laplace"` or `"nested_laplace"`: a scale the call supplies is
  conditioned on and one it leaves out is integrated. `fit$family` is
  then `"interval_gaussian"` or `"truncated_gaussian"`.
  [`fitted()`](https://rdrr.io/r/stats/fitted.values.html) and
  [`stats::predict()`](https://rdrr.io/r/stats/predict.html) report the
  latent gaussian mean;
  [`posterior_predict()`](https://gillescolling.com/tulpa/reference/posterior_predict.md)
  draws the latent value for a censored response and a draw inside its
  row's bounds for a truncated one; the pointwise log-likelihood behind
  WAIC and LOO is the censored / truncated one. Survival responses with
  a censoring indicator (Weibull, exponential AFT) belong to tulpaObs.

- data:

  A data frame with complete predictors and grouping variables. A
  missing response (`NA`) on a nested-Laplace path retains the row for
  prediction and omits its contribution to the likelihood.

- family:

  The response family: a name from
  [`family_names()`](https://gillescolling.com/tulpa/reference/family_names.md)
  (`"binomial"`, `"poisson"`, `"neg_binomial_2"`, `"gaussian"`,
  `"beta"`, ...), a `<family>_<link>` code for a non-default link
  (`"binomial_probit"`, `"gamma_inverse"`), or a
  [`stats::family`](https://rdrr.io/r/stats/family.html) object
  ([`binomial()`](https://rdrr.io/r/stats/family.html),
  `Gamma(link = "log")`), whose link is carried. Common alternative
  spellings resolve to the registry name (`"negbin"`, `"nb2"`,
  `"nbinom2"` and `"negative_binomial"` to `"neg_binomial_2"`, `"nb1"`
  and `"nbinom1"` to `"neg_binomial_1"`, `"student_t"` to `"t"`), as
  does a capitalized name (`"Gamma"`). Also a categorical response
  family – `"multinomial"` (baseline-category logit via
  [`tulpa_multinomial()`](https://gillescolling.com/tulpa/reference/tulpa_multinomial.md)),
  `"ordinal"` (cumulative logit via
  [`tulpa_ordinal()`](https://gillescolling.com/tulpa/reference/tulpa_ordinal.md)),
  or `"ordinal_probit"` (cumulative probit). Categorical families take
  fixed-effect models only.

- mode:

  Inference mode or backend. `"auto"` (default) picks the most reliable
  Tier 1/Tier 2 method expected to finish; a tier (`"exact"`,
  `"structured"`) or a backend name (`"laplace"`, `"mala"`, ...) forces
  it. A model whose `phi` is a gaussian residual variance, fitted with
  `phi` left out, resolves under `"auto"`, `"structured"` and the
  nested-Laplace modes to the one-arm joint nested-Laplace backend
  (`"nested_laplace_joint"`), whose outer grid integrates that variance
  beside the random-effect and field scales, the axis laid at its
  posterior mode; `fit$phi` is then its posterior mean and
  `fit$phi_estimated` is `TRUE`. Where that backend cannot carry the
  call (for example, a sampler-only field) the selection stands and
  `phi` is conditioned on, with a warning. Inline
  `spatial(graph =, formula =)` and `temporal(formula =)` fields also
  use that joint backend under `mode = "laplace"`: an omitted `phi` is
  integrated and a supplied `phi` is conditioned on. `"eb"` estimates
  the random-effect covariance(s) by empirical Bayes instead of
  conditioning on `sigma_re` (see
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md));
  it is opt-in by name, because its intervals are conditional on that
  estimate rather than marginal over it. The maximized likelihood
  integrates the fixed effects out rather than profiling them, so with
  `hyperprior = "flat"` the estimate is restricted (REML-type) – it
  matches `glmmTMB(..., REML = TRUE)`, not the ML fit of
  [`lme4::glmer()`](https://rdrr.io/pkg/lme4/man/glmer.html).

- sigma_re:

  Random-effect SDs to condition on: length 1 (recycled) or one per RE
  term. Defaults to 1 per term with a warning. Ignored by every backend
  that DETERMINES the RE scale itself – by integrating it
  (`re_cov_nested`, `re_cov_gibbs`), sampling it (`gibbs` and the
  ModelData samplers, which carry `log_sigma_re` in the latent vector)
  or maximizing over it (`eb`, `agq`) – and supplying it there warns.

- n_trials:

  Binomial denominators: positive integers, length 1 (recycled) or
  `nrow(data)`; `NULL` for one trial per row. Read by `"binomial"` and
  `"beta_binomial"` only; refused for any other family, and beside a
  `cbind(successes, failures)` response, which carries the denominators
  itself.

- weights:

  Optional observation weights (non-negative numeric vector, length
  `nrow(data)`): each observation's log-likelihood contribution is
  scaled by its weight (prior / frequency weights, e.g. survey weights
  or aggregated-data counts – a weight of 2 is equivalent to duplicating
  the row). Supported on the non-spatial Laplace path
  (`mode = "laplace"`), the nested-Laplace random-effect covariance
  integrator (`re_cov_nested`, which `mode = "auto"` / `"structured"`
  pick for a weighted random-effect model, so its scale is still
  integrated) and the log-posterior samplers (`mala`, `imh_laplace`,
  `pathfinder`); other backends reject weights loudly.

- phi:

  Dispersion passed to the family, held fixed. One convention at every
  door: for `gaussian` / `lognormal`, and for a censored or truncated
  gaussian response (`y | cens()`, `y | trunc()` in `tulpa()`), this is
  the residual VARIANCE (the SD is `sqrt(phi)`), for `neg_binomial_2`
  the size, `gamma` the shape, `beta` the precision, `t` the scale;
  `binomial` and `poisson` ignore it. The compiled kernels parameterize
  the variance families by the residual SD and are handed `sqrt(phi)` at
  the boundary.

  Left out of a `tulpa()` call whose `phi` is a gaussian residual
  variance, on `mode = "auto"`, `"structured"` or a nested-Laplace mode,
  it is integrated as an outer-grid axis rather than set (see
  `tulpa()`). Defaulted anywhere else, it conditions at 1 and says so
  with a warning, since for a family that reads a dispersion that is a
  modelling choice rather than a neutral value. `fit$phi_estimated`
  records whether the value on the fit was estimated or conditioned on.

- estimate_phi:

  Estimate the dispersion from the data instead of conditioning on
  `phi`, which then supplies the starting value. `log(phi)` joins the
  empirical-Bayes maximization as one further coordinate carrying the
  exact derivative of the Laplace log-marginal, so the estimate is
  ML-II: the hyperprior covers the random-effect covariances only and
  the dispersion enters unpenalized. That marginal integrates the fixed
  effects out, so the estimate is the restricted (REML-type) one – for a
  gaussian response, the REML residual variance. `fit$phi` is the
  estimate and `fit$phi_estimated` distinguishes it from a conditioned
  value.

  Available under `mode = "eb"`, and for the families whose dispersion
  derivative is registered (see
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)).
  Any other mode errors rather than fitting at the starting value under
  a name that says otherwise.

- phi2:

  Optional second dispersion: the Student-t degrees of freedom
  (`family = "t"`; default 4 when `NULL`) or the Tweedie variance power
  (`family = "tweedie"`, required – a defaulted power would be a
  statistical decision the caller never made). Supported on the
  non-spatial Laplace path, the random-effect covariance paths
  (`mode = "eb"` and the nested `Sigma` integrator, which thread it into
  their inner Laplace solve), the log-posterior samplers, and the
  ModelData samplers. Backends without a `phi2` channel refuse it rather
  than fit at the family's default. `estimate_phi` covers `phi` alone;
  `phi2` is always conditioned on.

- beta_prior:

  Optional `list(mean, sd)` Gaussian prior on the fixed effects. `NULL`
  takes the engine default, `prior_normal(0, 2.5)`, on every backend
  that carries a fixed-effect prior – the prior is a modelling
  statement, so the backend `mode = "auto"` selects does not change it.
  The nested-Laplace path and the SPDE path
  ([`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md))
  solve every outer cell under it; the conditional spatial-Laplace paths
  for an areal, NNGP, proper-CAR or HSGP field solve under the same
  default and refuse a supplied `beta_prior`. The resolved prior is
  reported on the fit as `$beta_prior`.

- re_prior:

  Optional [`list()`](https://rdrr.io/r/base/list.html) of random-effect
  / variance-component hyperpriors (statistical, so they live in the
  signature rather than in `control`). Recognised entries, each consumed
  by the backend that needs it: `prior_sigma` (PC-prior anchor
  `c(U, alpha)` on a free RE covariance SD, used when
  `hyperprior = "proper"`), `eta` (LKJ concentration for a correlated RE
  covariance, same condition), `prior_df` / `prior_scale`
  (inverse-Wishart on the RE covariance, `control$re_cov = "gibbs"`),
  `prior_sigma_scale` (half-Cauchy scale on the RE SD for
  `mode = "gibbs"`), and `sigma_re_scale` (half-Cauchy scale on the RE
  SD for the ModelData samplers). An entry the resolved backend does not
  read is an error naming the backends that do.

- hyperprior:

  The outer hyperparameter prior, `"proper"` (default) or `"flat"`,
  forwarded to every route that integrates or maximizes over
  hyperparameters: the nested-Laplace path (see
  [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)),
  the SPDE path
  ([`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md)),
  and the random-effect covariance routes (`mode = "laplace"` with
  random slopes,
  [`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md);
  `mode = "eb"`,
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)).
  `"proper"` is each route's normalised default (the PC prior on a
  scale, the PC range prior, PC + LKJ over a free covariance); `"flat"`
  folds none of the engine's own, so the fit reports no evidence. A
  density the call states applies under either. Every other backend
  carries priors of its own, and `"flat"` there is an error rather than
  a choice that silently does nothing.

- ziformula:

  Optional one-sided formula for the zero-inflation probability, e.g.
  `~ 1` for a constant structural-zero rate or `~ x` to model it. This
  formula accepts fixed effects only and excludes offsets. The response
  becomes a mixture: with probability `plogis(X_zi beta_zi)` the
  observation is a structural zero, otherwise it is drawn from `family`.
  Available for the count families with a compiled zero-inflated kernel;
  paired with `truncated_poisson` or `truncated_neg_binomial_2` it is
  the hurdle model, since the base `P(Y = 0)` is then 0 and the mixture
  degenerates to the two-part likelihood. Backends that do not carry the
  mixture refuse it rather than fit the model without it.

- zi_prior:

  Optional `list(sd)` Gaussian prior on the zero-inflation coefficients,
  `beta_zi ~ N(0, sd^2)`; `NULL` (default) uses 2.5. One scalar SD
  applies to the whole block, and the mean is fixed at 0, because that
  is what the compiled kernels carry. The prior is what identifies the
  logit where a level contributes no zeros – there the likelihood is
  monotone in that coefficient and alone would send it to `-Inf`.
  `sd = Inf` removes the penalty. Ignored without `ziformula`.

- warm_start:

  Optional starting point for the NUTS sampler, from a cheaper fit of
  the same model: `"eb"` or `"laplace"` fits one first, or pass an
  existing fit from either mode. The sampler then starts at that mode
  with an inverse mass read off its curvature, instead of at the origin
  with a structural one. Chains after the first are dispersed around the
  mode at the fit's own scale, so between-chain spread – which `rhat()`
  compares against – is not collapsed by the shared starting point. Only
  the NUTS/HMC backends take one; the rest error rather than ignore it.
  Not available under a spatial, temporal or GP field, whose
  hyperparameters neither source fit estimates.

  The variance-component slots take an adapting mass by default, because
  a plug-in fit estimates no curvature for them. Passing a fit from
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)
  with `marginal = TRUE` supplies one: its `theta_cov` gives each
  `log_sigma_re` slot a posterior variance to start from. This applies
  to uncorrelated terms, whose hyperparameter coordinates are the log
  standard deviations the sampler holds; a correlated term stays
  adapting, since its log-Cholesky coordinates are not the sampler's.

- spatial:

  Optional spatial-field spec. How it is addressed depends on the field
  family:

  - **Areal** (`"icar"`, `"car"`, `"bym2"`, `"car_proper"`): a list with
    `type` and `adjacency`, paired with a `spatial(col)` term in
    `formula` naming the per-observation unit column. Term and spec must
    be supplied together.

  - **Continuous** (`spatial_gp(~ lon + lat)` for an NNGP field,
    `spatial_gp(~ lon + lat, approx = 'hsgp')` for a Hilbert-space GP,
    `spatial_spde(~ lon + lat, data)` for a Matern SPDE field,
    [`spatial_multiscale()`](https://gillescolling.com/tulpa/reference/spatial_multiscale.md)
    for the sum of a local and a regional field): the spec object
    carries the coordinate columns (the SPDE spec also carries the
    mesh + FEM matrices), so **no** `spatial(col)` term is used –
    observations are mapped to locations from their coordinates.

  The mode selects how the spatial hyperparameter is handled:

  - `mode = "nested_laplace"`, `"structured"`, and `"auto"` (when not
    the binomial Gibbs case below) **integrate** the hyperparameter –
    the designed Tier 2 path, mirroring `latent(...)` blocks. Areal
    `icar`/`car`/ `bym2`/`car_proper` and continuous `gp`/`nngp`/`hsgp`
    go through
    [`tulpa_nested_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md),
    and a multi-scale field goes there as two field blocks, one per
    scale; SPDE is redirected to
    [`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md),
    which integrates `(range, sigma)` with its own CCD / grid design.

  - `mode = "laplace"` **conditions** on a fixed hyperparameter via
    [`tulpa_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_laplace.md)
    (the cheap explicit fit).

  - `mode = "gibbs"` routes the areal `icar`/`bym2` cases through the
    binomial Polya-Gamma samplers (Tier 1 exact); `mode = "auto"` picks
    this for a binomial `icar`/`bym2` field.

- temporal:

  Optional temporal field spec, integrated by nested Laplace for the
  discrete walks and sampled for the continuous ones:
  [`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md),
  [`temporal_rw2()`](https://gillescolling.com/tulpa/reference/temporal_rw2.md),
  [`temporal_ar1()`](https://gillescolling.com/tulpa/reference/temporal_ar1.md)
  and
  [`temporal_multiscale()`](https://gillescolling.com/tulpa/reference/temporal_multiscale.md),
  whose components are integrated as one block each (nested Laplace);
  [`temporal_gp()`](https://gillescolling.com/tulpa/reference/temporal_gp.md),
  which is sampler-path only – its hyperparameters are sampled jointly
  with the field, so `mode = "auto"` routes it to the exact ModelData
  sampler. A plain field routes the single-block temporal kernel; a
  `group_var` panel spec fits a separate walk per group sharing one
  hyperparameter; combined with an areal `spatial` field it forms an
  additive space-time joint prior.

- spatiotemporal:

  Optional Knorr-Held space-time interaction, a
  [`spatiotemporal()`](https://gillescolling.com/tulpa/reference/spatiotemporal.md)
  spec (types I-IV): one latent value per area and time, conditioned
  exactly on the null space of its structure so that it carries nothing
  the `spatial` and `temporal` main effects model. Fit on the
  nested-Laplace path; read back with
  [`spatiotemporal_effects()`](https://gillescolling.com/tulpa/reference/spatiotemporal_effects.md).

- factors:

  Optional
  [`latent_factor()`](https://gillescolling.com/tulpa/reference/latent_factor.md)
  specification naming the `unit` and `response` columns of a
  long-format `data` (one row per unit and response level, e.g. per site
  and species). Each response level gets its own coefficients for the
  fixed effects of `formula`, and the `n_factors` latent factors over
  the units load on every level: \$\$\eta_i = X_i \beta\_{s(i)} + \sum_f
  \lambda\_{s(i) f} u\_{l(i) f}, \quad u\_{l f} \sim N(0, 1),\$\$ with
  \\s(i)\\ the response level and \\l(i)\\ the unit of row `i`. Factor
  `f` does not load on the first `f - 1` response levels and loads
  positively on the `f`-th (the levels' order, `levels(factor(...))`),
  so the loading matrix is lower-triangular with a positive diagonal;
  order the levels so that the first `n_factors` are ones the factors
  load on. \\\Lambda \Lambda^\top\\, the factors' covariance between
  response levels on the link scale, does not depend on that choice. The
  fit is a joint nested Laplace with one arm per response level and the
  scores integrated out unit by unit by a Laplace approximation; the
  loading prior is `factors$prior` (`prior_normal(0, sd)`, default
  `sd = 1`). The formula carries fixed effects only (no offset), the
  dispersion of each level is held at `phi` (a family with a dispersion
  warns when `phi` is left at its default), and `mode` is `"auto"`,
  `"laplace"` or `"nested_laplace"`. The fit (class `tulpa_factor_fit`)
  carries `$loadings` (posterior mean, levels x factors, also read by
  [`stats::loadings()`](https://rdrr.io/r/stats/loadings.html)),
  `$loadings_draws`, `$factor_cov` (posterior mean of \\\Lambda
  \Lambda^\top\\), and the per-unit scores through
  [`latent_factors()`](https://gillescolling.com/tulpa/reference/latent_factors.md);
  [`coef()`](https://rdrr.io/r/stats/coef.html),
  [`summary()`](https://rdrr.io/r/base/summary.html),
  [`fitted()`](https://rdrr.io/r/stats/fitted.values.html) (conditional
  on the scores) and [`predict()`](https://rdrr.io/r/stats/predict.html)
  (fixed effects, `newdata` carrying the response column) read it as any
  other fit.

- baseline:

  `family = "multinomial"` only: the reference class, one level of the
  response as a string (default `NULL`, the last level). See
  [`tulpa_multinomial()`](https://gillescolling.com/tulpa/reference/tulpa_multinomial.md).
  Any other family refuses it.

- control:

  Optional list of backend tuning arguments. Each backend accepts its
  own set, checked at the door: `n_iter` / `warmup` / `epsilon`
  (`mala`), `n_draws` (`pathfinder`), `n_chains` / `max_treedepth` /
  `adapt_delta` / `mass_matrix` (`hmc`), `gradient_mode` (`"auto"`,
  `"N"` / `"numerical"`, `"A_r"` / `"arena"`, `"H"` / `"handcoded"` for
  ModelData sampler kernels), the outer-grid knobs
  [`?tulpa_nested_laplace`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)
  documents (`prune`, `screen_iters`, `adaptive_grid`, `diagnose_k`,
  `within_cell`, `checkpoint`, the `progress*` family, ...), and
  `re_cov` (`"nested"` / `"gibbs"` / `"aghq"`), which selects the
  RE-covariance integrator on any random-effect model. An outer-grid
  knob the reached backend does not read (`n_grid`, `n_per_axis`,
  `integration`, ... on the nested-Laplace field path, whose nodes are
  the field spec's own `*_grid` entries) is an error rather than a
  no-op.

  `n_iter` does not count the same thing on every sampler, and `warmup`
  (alias `n_warmup`) is validated against it before any sampler runs:

  - On `hmc`, `ess`, `sghmc`, `sgld`, `gibbs`, `mala` and `imh_laplace`,
    `n_iter` is the TOTAL number of iterations, warmup included, so the
    fit keeps `n_iter - warmup` draws per chain and `warmup < n_iter` is
    required (`n_iter = 2000, warmup = 1000` keeps 1000).

  - On `re_cov_gibbs` (`control$re_cov = "gibbs"`) and `mclmc`, `n_iter`
    is the number of KEPT iterations and warmup runs on top of it, so
    any `warmup >= 0` is valid (`n_iter = 1000, warmup = 1000` keeps
    1000).

  - `smc` and `vi` read neither (`n_particles`, `vi_max_iter` instead).

  The default `warmup` is `n_iter %/% 2` on the ModelData samplers and
  1000 on `gibbs` / `re_cov_gibbs`.

  One statistical knob lives here rather than in the signature:
  `marginal` (`mode = "eb"` only) turns on the marginal-Laplace
  covariance correction, which widens the reported intervals to account
  for the hyperparameter uncertainty EB conditions on. It is a formal
  argument of
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md)
  and is forwarded from `control` by `tulpa()` alone, so it has no
  meaning on any other backend and is refused there. See
  [`tulpa_eb()`](https://gillescolling.com/tulpa/reference/tulpa_eb.md).

## Value

A `tulpa_fit` object carrying the backend's output plus
`inference_mode`, `inference_tier`, `backend`, `selection_reason`,
`formula`, and `family`. Two field-name conventions to know when
reaching into the object directly (the generic accessors handle both):
on nested-Laplace fits `$weights` is the hyperparameter GRID weights;
user observation weights are stored as `$obs_weights`. `$draws` is a
draws matrix on engine fits, while model-package fits may carry a list
(`$y_rep`, `$log_lik`) under the same name.

## Coverage

- **No random effects** and **random intercepts** (`(1 | g)`) are
  supported on the design path (`mode = "laplace"`) and the sampler path
  (`mode = "mala"`, `"pathfinder"`, `"imh_laplace"`, and the ModelData
  kernels `"hmc"` / `"sghmc"` / `"sgld"` / `"mclmc"` / `"smc"` / `"vi"`
  / `"ess"`).

- **Random slopes** are supported on the Laplace (Tier 2) path: there is
  no scalar `sigma_re` to condition on, so the RE covariance `Sigma` is
  integrated rather than fixed. This covers correlated terms
  (`(1 + x | g)`, a full `Sigma`), uncorrelated terms (`(1 + x || g)`, a
  diagonal `Sigma`), and several terms together
  (`(1 + x | g) + (1 | h)`) – each term becomes a covariance block, and
  any accompanying `(1 | g)` term is integrated as a 1x1 block (nothing
  is silently conditioned at `sigma_re = 1`). `mode = "laplace"` routes
  to the nested-Laplace `Sigma` integrator
  ([`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md),
  CCD design, PC + LKJ hyperprior by default – see `hyperprior`);
  `control$re_cov = "gibbs"` switches to the exact
  Metropolis-within-Gibbs debias
  ([`tulpa_re_cov_gibbs()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_gibbs.md)),
  and `control$re_cov = "aghq"` keeps the nested integrator but replaces
  the inner joint-Laplace marginal with adaptive Gauss-Hermite
  quadrature (`control$n_quad`, default 9 there; see `n_quad` in
  [`tulpa_re_cov_nested()`](https://gillescolling.com/tulpa/reference/tulpa_re_cov_nested.md)).
  Both also run on the sampler path (`mode = "mala"` / `"pathfinder"`).

- `mode = "gibbs"` (Polya-Gamma) fits a single random-intercept model
  for `family = "binomial"` or `"neg_binomial_2"`, and **samples** the
  RE sd rather than conditioning on `sigma_re`; tune it via
  `re_prior$prior_sigma_scale` and a mean-zero `beta_prior`.

- **Latent prior blocks** (`latent(tgmrf(...))`) route to the
  nested-Laplace path (Tier 2), which integrates over the block
  hyperparameters. `mode = "auto"` and `"structured"` select it
  automatically when latent blocks are present;
  `mode = "nested_laplace"` forces it. Several random-intercept
  `(1 | g)` terms may accompany the blocks; the one-term restriction
  belongs to the Polya-Gamma spatial Gibbs sampler (`mode = "gibbs"`),
  which updates one RE block alongside the field. Joint multi-arm nested
  models cannot be expressed by a single-response formula – call
  [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md)
  directly.

- The ModelData sampler kernels (`"hmc"`, `"ess"`, `"sghmc"`, `"sgld"`,
  `"mclmc"`, `"smc"`, `"vi"`) thread the full latent vector – fixed
  effects, random effects (all forms), areal spatial (`icar` / `bym2`),
  and temporal (`rw1` / `rw2` / `ar1`) – through one ModelData builder
  and sample the variance components jointly with the field. `ess`
  carries random effects but declines a structured spatial / temporal
  block (its isotropic Gaussian-prior block cannot represent the graph
  precision); continuous-coordinate fields (`gp` / `nngp` / `hsgp` /
  `spde`), `car_proper`, and exotic latent blocks stay on the dedicated
  nested-Laplace / SPDE / Polya-Gamma paths.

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
*JRSS-B* 71(2):319-392. Hoffman & Gelman (2014). The No-U-Turn Sampler:
adaptively setting path lengths in Hamiltonian Monte Carlo. *JMLR*
15(47):1593-1623.

## See also

[`inference_mode_info()`](https://gillescolling.com/tulpa/reference/inference_mode_info.md),
[`tulpa_laplace()`](https://gillescolling.com/tulpa/reference/tulpa_laplace.md),
[`mala()`](https://gillescolling.com/tulpa/reference/mala.md),
[`pathfinder()`](https://gillescolling.com/tulpa/reference/pathfinder.md)

## Examples

``` r
# \donttest{
set.seed(1)
n <- 200L
g <- sample(letters[1:12], n, replace = TRUE)
d <- data.frame(
  y = rbinom(n, 1, plogis(-0.3 + 0.6 * rnorm(n))),
  x = rnorm(n),
  g = g
)
# Random-intercept logistic GLMM, Laplace tier.
fit <- tulpa(y ~ x + (1 | g), data = d, family = "binomial", mode = "laplace")
#> Warning: tulpa(): `sigma_re` not supplied; conditioning on sigma_re = 1 for each of the 1 RE term(s). Pass `sigma_re` to override.
coef(fit)
#> (Intercept)           x 
#>  -0.3964454   0.1946737 
summary(fit)
#> tulpa fit  (laplace, tier 2) 
#> Call: tulpa(formula = y ~ x + (1 | g), data = d, family = "binomial", mode = "laplace")
#>   inference mode: structured 
#>   selected because: User-specified backend: laplace 
#>   family: binomial 
#>   n_obs: 200 
#> 
#> Fixed effects:
#>             estimate std.error    2.5 % 97.5 %
#> (Intercept)  -0.3964    0.3224 -1.02833 0.2354
#> x             0.1947    0.1381 -0.07591 0.4653
#> 
#> Random effects:
#>   term        coef sd      source
#> 1    g (Intercept)  1 conditioned
#> 
#> Fixed-effect prior: normal(0, 2.5)
# }
```
