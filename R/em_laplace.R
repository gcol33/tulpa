# ============================================================================
# Generic EM + Laplace engine.
#
# Model packages (tulpaObs, tulpaRatio, ...) provide callbacks for:
#   - e_step:        compute latent variable posterior weights
#   - m_step_encode: build per-submodel data blocks from weights
#
# Each block is fit independently via tulpa_laplace(); the engine reads
# `family` and `offset` per block so heterogeneous-family mixtures
# (e.g. binomial + poisson hurdle) work without engine-side changes.
# ============================================================================

# Allowed per-submodel families. Extend this list when tulpa_laplace() gains
# new family support; the validator routes off the same set.
.tulpa_em_allowed_families <- c(
  "binomial", "poisson", "gaussian", "neg_binomial_2",
  "gamma", "beta"
)


# ----------------------------------------------------------------------------
# Submodel block validator.
#
# Each entry returned by m_step_encode MUST be a list
# with these fields:
#   - y        numeric                       (required)
#   - X        matrix, nrow == length(y)     (required)
#   - family   character scalar              (required, one of allowed)
#   - n_trials numeric or NULL (default 1)   (optional; absent treated as NULL)
#   - offset   numeric or NULL               (optional; absent treated as NULL)
# Optional:
#   - phi      numeric scalar (dispersion)
#   - weights  numeric, length(y)             (per-observation likelihood weight)
#   - re_list, spatial                       (passthrough to tulpa_laplace)
#
# `weights` is the channel a soft (fractional) latent label travels on. The
# M-step maximizes the expected complete-data log-likelihood, which for a
# Bernoulli latent z_i with E-step posterior w_i is
#   Q = sum_i [ w_i log p_i + (1 - w_i) log(1 - p_i) ],
# a WEIGHTED Bernoulli log-likelihood carrying no binomial coefficient. It is
# encoded as two rows per unit -- y = 1 at weight w_i and y = 0 at weight
# 1 - w_i -- not as a fractional `y`, which is the exact binomial density at a
# non-integer response and a different objective (lchoose(1, 0.5) is not zero).
#
# Errors are deliberately specific so model packages can debug without
# stepping into the engine.
# ----------------------------------------------------------------------------
.validate_submodel_block <- function(block, idx) {
  prefix <- sprintf("m_step_encode() block %s", idx)

  if (!is.list(block)) {
    stop(sprintf("%s: must be a list, got %s", prefix, class(block)[1]),
         call. = FALSE)
  }

  required <- c("y", "X", "family")
  missing_fields <- setdiff(required, names(block))
  if (length(missing_fields) > 0) {
    stop(sprintf("%s: missing required field(s): %s",
                 prefix, paste(missing_fields, collapse = ", ")),
         call. = FALSE)
  }

  if (!is.numeric(block$y) && !is.integer(block$y)) {
    stop(sprintf("%s: `y` must be numeric, got %s",
                 prefix, class(block$y)[1]),
         call. = FALSE)
  }

  if (!is.matrix(block$X)) {
    stop(sprintf("%s: `X` must be a matrix, got %s",
                 prefix, class(block$X)[1]),
         call. = FALSE)
  }
  if (nrow(block$X) != length(block$y)) {
    stop(sprintf("%s: nrow(X) (%d) != length(y) (%d)",
                 prefix, nrow(block$X), length(block$y)),
         call. = FALSE)
  }

  if (!is.character(block$family) || length(block$family) != 1L) {
    stop(sprintf("%s: `family` must be a character scalar", prefix),
         call. = FALSE)
  }
  # Tested against the canonical name so a short spelling is accepted here on
  # the same terms tulpa_laplace() accepts it downstream; the block keeps the
  # caller's spelling, which the fitter resolves again.
  if (!.canonical_family(block$family) %in% .tulpa_em_allowed_families) {
    stop(sprintf("%s: `family` must be one of %s, got '%s'",
                 prefix,
                 paste(shQuote(.tulpa_em_allowed_families), collapse = ", "),
                 block$family),
         call. = FALSE)
  }

  if (!is.null(block$n_trials) &&
      !(is.numeric(block$n_trials) || is.integer(block$n_trials))) {
    stop(sprintf("%s: `n_trials` must be numeric or NULL", prefix),
         call. = FALSE)
  }

  # A fractional response on a count family is refused downstream by
  # .validate_family_support(), whose message is about count densities in
  # general. Soft latent labels are the reason an EM block reaches it, so name
  # the channel that carries them here rather than leaving the caller to infer
  # it from a density argument.
  if (identical(.canonical_family(block$family), "binomial")) {
    yf <- block$y[is.finite(block$y)]
    if (length(yf) && any(yf != round(yf))) {
      stop(sprintf(paste0(
        "%s: `y` on a binomial block must be integer counts; got fractional ",
        "values. Soft latent labels belong in `weights`, not in `y`: the ",
        "M-step maximizes sum_i [w_i log p_i + (1 - w_i) log(1 - p_i)], which ",
        "is a weighted Bernoulli likelihood -- encode it as two rows per unit, ",
        "y = 1 at weight w and y = 0 at weight 1 - w. A fractional `y` is the ",
        "exact binomial density at a non-integer response, a different ",
        "objective. See ?tulpa_em_laplace."), prefix), call. = FALSE)
    }
  }

  if (!is.null(block$weights)) {
    if (!is.numeric(block$weights)) {
      stop(sprintf("%s: `weights` must be numeric or NULL, got %s",
                   prefix, class(block$weights)[1]),
           call. = FALSE)
    }
    if (length(block$weights) != length(block$y)) {
      stop(sprintf("%s: length(weights) (%d) != length(y) (%d)",
                   prefix, length(block$weights), length(block$y)),
           call. = FALSE)
    }
  }

  if (!is.null(block$offset) && !is.numeric(block$offset)) {
    stop(sprintf("%s: `offset` must be numeric or NULL", prefix),
         call. = FALSE)
  }
  if (!is.null(block$offset) && length(block$offset) != length(block$y)) {
    stop(sprintf("%s: length(offset) (%d) != length(y) (%d)",
                 prefix, length(block$offset), length(block$y)),
         call. = FALSE)
  }

  if (!is.null(block$phi) &&
      (!is.numeric(block$phi) || length(block$phi) != 1L)) {
    stop(sprintf("%s: `phi` must be a numeric scalar or NULL", prefix),
         call. = FALSE)
  }

  # Optional `prior` field. When present, the block is fit via
  # tulpa_nested_laplace() with hyperparameter integration instead of
# plain tulpa_laplace(). Must be a single-block prior list (has a
  # `type` field) or a multi-block list (list of single-block lists).
  if (!is.null(block$prior)) {
    if (!is.list(block$prior) || length(block$prior) == 0L) {
      stop(sprintf("%s: `prior` must be a non-empty list", prefix),
           call. = FALSE)
    }
    is_single <- !is.null(block$prior$type)
    is_multi  <- !is_single &&
      all(vapply(block$prior,
                 function(p) is.list(p) && !is.null(p$type),
                 logical(1)))
    if (!is_single && !is_multi) {
      stop(sprintf(
        "%s: `prior` must be a single-block list (with `type`) or a list-of-blocks (each with `type`)",
        prefix), call. = FALSE)
    }
  }

  invisible(TRUE)
}


# ----------------------------------------------------------------------------
# Fit one validated block via tulpa_laplace(), forwarding family / offset
# / phi / re_list / spatial / weights from the block in every EM and correction
# phase. The full latent precision is requested for conditional MH proposals.
# ----------------------------------------------------------------------------
.fit_block_via_laplace <- function(block, n_threads, return_hessian = TRUE,
                                   beta_prior = NULL, return_joint_hessian = FALSE) {
  n_trials <- if (is.null(block$n_trials)) {
    rep(1L, length(block$y))
  } else {
    block$n_trials
  }

  # Per-block `beta_prior` overrides the EM-level default. The default is
  # applied only to non-spatial blocks (the spatial solvers carry their own
  # fixed-effect prior); an explicit per-block `beta_prior` on a spatial block
  # is forwarded and errors in tulpa_laplace().
  bp <- block$beta_prior
  if (is.null(bp) && is.null(block$spatial)) bp <- beta_prior

  args <- list(
    y         = block$y,
    n_trials = n_trials,
    X         = block$X,
    re_list   = if (is.null(block$re_list)) list() else block$re_list,
    family    = block$family,
    spatial   = block$spatial,
    weights   = block$weights,
    offset    = block$offset,
    n_threads = as.integer(n_threads),
    return_hessian = isTRUE(return_hessian),
    beta_prior = bp
  )
  if (isTRUE(return_joint_hessian)) args$return_joint_hessian <- TRUE
  if (!is.null(block$phi)) args$phi <- block$phi

  do.call(tulpa_laplace, args)
}


# ----------------------------------------------------------------------------
# Fit one validated block via tulpa_nested_laplace(). Used when the block
# carries a `prior` field (single-block list or list-of-blocks). `$mode` is
# the weighted mean of the per-cell modes, so .fits_to_param_vec()'s
# convergence check reads one latent vector per block as for a plain Laplace
# fit.
#
# `weights` / `offset` / multi-term `re_list` are not currently supported by
# tulpa_nested_laplace(); fail loudly if a block sets them. The expected
# pattern from callers is to absorb obs-level weighting into the response
# (e.g. pseudo-binomial encoding) before handing the block to the engine.
# ----------------------------------------------------------------------------
.fit_block_via_nested_laplace <- function(block, n_threads) {
  if (!is.null(block$weights)) {
    stop("`weights` on a nested-Laplace block is not supported. ",
         "Encode the weights into the response (e.g. pseudo-binomial) ",
         "or route the block through plain Laplace.", call. = FALSE)
  }
  if (!is.null(block$offset)) {
    stop("`offset` on a nested-Laplace block is not supported. ",
         "Bake the offset into a covariate column or route the block ",
         "through plain Laplace.", call. = FALSE)
  }
  if (!is.null(block$spatial)) {
    stop("Set `prior` (not `spatial`) on a nested-Laplace block. ",
         "The latent structure is passed via the `prior` field; the ",
         "`spatial` field is for single-Laplace blocks only.", call. = FALSE)
  }

  n_trials <- if (is.null(block$n_trials)) {
    rep(1L, length(block$y))
  } else {
    block$n_trials
  }

  # RE terms. The first term rides the kernel's built-in iid RE slot
  # (re_idx / n_re_groups / sigma_re); any further terms (e.g. crossed site +
  # year intercepts on one arm) become fixed-sigma `iid` latent blocks appended
  # to the prior. An iid block with a one-point sigma_grid has d_fac = sigma
  # constant, so it conditions on the term's current (EM-estimated) sigma
  # exactly like the built-in slot -- the latent stack becomes
  # [beta | RE_1 | <field block(s)> | RE_2 | ... | RE_K]. Each EM iteration
  # rebuilds the blocks at the updated per-term sigma. Single-term models keep
  # the built-in-only path (byte-identical to before). Random *slopes* on a
  # nested block stay unsupported here; only intercept terms
  # (n_coefs == 1) route this way.
  re_idx <- rep(0L, length(block$y))
  n_re_groups <- 0L
  sigma_re <- 1.0
  extra_re_blocks <- list()
  if (!is.null(block$re_list) && length(block$re_list) > 0L) {
    nc <- vapply(block$re_list, function(r) as.integer(r$n_coefs %||% 1L),
                 integer(1))
    if (any(nc > 1L)) {
      stop("Random slopes (correlated / uncorrelated `(x | g)`) on a ",
           "nested-Laplace block are not supported. ",
           "All RE terms on a nested block must be random intercepts.",
           call. = FALSE)
    }
    re_idx      <- as.integer(block$re_list[[1]]$idx)
    n_re_groups <- as.integer(block$re_list[[1]]$n_groups)
    sigma_re    <- as.numeric(block$re_list[[1]]$sigma)
    if (length(block$re_list) > 1L) {
      extra_re_blocks <- lapply(block$re_list[-1L], function(r) list(
        type       = "iid",
        obs_idx    = as.integer(r$idx),
        n_units    = as.integer(r$n_groups),
        sigma_grid = as.numeric(r$sigma)   # one-point grid -> fixed sigma
      ))
    }
  }

  # Compose the prior. A single field block stays single-block; extra RE terms
  # promote it to a multi-block list [field, iid_2, ..., iid_K].
  prior <- block$prior
  if (length(extra_re_blocks) > 0L) {
    field_blocks <- if (!is.null(prior$type)) list(prior) else prior
    prior <- c(field_blocks, extra_re_blocks)
  }

  args <- list(
    y           = block$y,
    n_trials    = n_trials,
    X           = block$X,
    prior       = prior,
    re_idx      = re_idx,
    n_re_groups = n_re_groups,
    sigma_re    = sigma_re,
    family      = block$family,
    # Retain the per-grid fixed-effect Hessians so a grid-marginalized H_beta is
    # available for the MI correction's SE pooling. An
    # M-step fit is one iterate of the EM objective, so the outer Pareto-k
    # diagnostic, which costs a batch of inner solves per cell and is read
    # from the fit a caller reports, is off unless the block asks for it. A
    # block's own `control` overrides these.
    control     = utils::modifyList(
      list(n_threads = as.integer(n_threads), keep_grid_hessians = TRUE,
           diagnose_k = FALSE),
      block$control %||% list())
  )
  if (!is.null(block$phi)) args$phi <- block$phi
  # Model-supplied likelihood (an external pointer to a tulpa::NestedLikelihood).
  # When a block carries one, the nested inner solve routes its per-observation
  # score / Fisher weight / log-lik through that spec instead of the built-in
  # `family` -- e.g. tulpaObs' marginalized single-season occupancy, whose
  # converged Hessian is the calibrated marginal curvature so fitted_eta_var
  # needs no rescaling. See tulpa_nested_laplace(likelihood=).
  if (!is.null(block$likelihood)) {
    args$likelihood <- block$likelihood
  }

  fit <- do.call(tulpa_nested_laplace, args)

  # One latent vector per block, the shape a plain Laplace fit carries, for the
  # EM convergence check and the E-step callbacks. It is the posterior mean of
  # the per-cell modes, `sum_k w_k mode_k`, and not the mode at any one cell:
  # that mean moves continuously as the weights move between iterations, where
  # the modal cell (`.nl_modal_cell()`) jumps from one cell to another and
  # would stall the convergence check on a jump.
  if (!is.matrix(fit$modes) || length(fit$weights) != nrow(fit$modes)) {
    stop("The nested-Laplace block fit returned no per-cell modes and ",
         "weights, so it has no latent vector for the EM step.", call. = FALSE)
  }
  fit$mode <- as.numeric(crossprod(fit$modes, fit$weights))

  # Grid-marginalized fixed-effect covariance -> H_beta, so .attach_beta_se can
  # report a pooled SE for a nested-prior block under correction = "mi".
  # Same law-of-total-variance mixture summary()/
  # vcov() use on a nested fit.
  fm <- .nested_fixed_moments(fit)
  if (!is.null(fm)) {
    Hb <- tryCatch(.spd_inverse(fm$cov), error = function(e) NULL)
    if (!is.null(Hb)) fit$H_beta <- Hb
  }

  fit
}


# ----------------------------------------------------------------------------
# Dispatch one block to the right engine based on whether `prior` is set.
# Single point of truth for "block -> fit" so all EM-driven code paths
# (main loop, MI/Gibbs correction) share the same routing.
# ----------------------------------------------------------------------------
.fit_em_block <- function(block, n_threads, return_hessian = TRUE,
                          beta_prior = NULL, return_joint_hessian = FALSE) {
  if (!is.null(block$prior)) {
    # Nested-Laplace blocks carry their own prior spec; `beta_prior` (a plain
    # fixed-effect penalty) does not apply and is ignored here.
    .fit_block_via_nested_laplace(block, n_threads = n_threads)
  } else {
    .fit_block_via_laplace(block, n_threads = n_threads,
                           return_hessian = return_hessian,
                           beta_prior = beta_prior,
                           return_joint_hessian = return_joint_hessian)
  }
}


# ----------------------------------------------------------------------------
# Track parameter state across iterations for convergence. We summarize each
# submodel fit by its mode vector; the engine compares max relative change
# across submodels.
# ----------------------------------------------------------------------------
.fits_to_param_vec <- function(fits) {
  parts <- lapply(fits, function(f) {
    if (is.null(f) || is.null(f$mode)) return(numeric(0))
    as.numeric(f$mode)
  })
  unlist(parts, use.names = FALSE)
}

.max_rel_change <- function(prev, curr) {
  if (length(prev) == 0 || length(curr) == 0 ||
      length(prev) != length(curr)) return(Inf)
  denom <- pmax(abs(prev), 1e-8)
  max(abs(curr - prev) / denom, na.rm = TRUE)
}


#' Fit a latent-variable model via EM + Laplace approximation
#'
#' Generic EM engine. Model packages provide callbacks for the E-step
#' (latent variable posterior) and the M-step encoding (how to assemble
#' submodel data from weights). Each M-step submodel block is fit
#' independently via [tulpa_laplace()]; the engine reads `family` and
#' `offset` per block so heterogeneous-family mixtures (e.g. a binomial
#' zero submodel + poisson positive submodel for a hurdle model) work
#' without engine changes.
#'
#' This is an engine block, not a front door: model packages call it
#' programmatically, so its tuning knobs (`max_iter`, `tol`, `damping`)
#' sit in the signature rather than in a `control` list.
#'
#' @param e_step Callback: `function(fits, ...) -> list(weights = numeric, ...)`.
#'   Called once per EM iteration with the current per-submodel
#'   [tulpa_laplace()] fits. Must return a list whose `weights` element
#'   is the latent-variable posterior used by the next M-step.
#' @param m_step_encode Callback: `function(weights, ...) -> list of blocks`.
#'   Each block is itself a list with the following fields:
#'   * `y` (numeric, required) -- response.
#'   * `X` (matrix, required) -- fixed-effects design with `nrow(X) == length(y)`.
#'   * `family` (character scalar, required) -- one of `"binomial"`,
#'     `"poisson"`, `"gaussian"`, `"negbin"` / `"neg_binomial_2"`, `"gamma"`,
#'     `"beta"`. Forwarded to [tulpa_laplace()] for that block.
#'   * `n_trials` (numeric or `NULL`, optional; absent or `NULL` defaults to 1) --
#'     binomial trial counts.
#'   * `offset` (numeric or `NULL`, optional) -- observation-level offset,
#'     length-matched to `y` when non-`NULL`.
#'   * `phi` (numeric scalar, optional) -- dispersion forwarded to
#'     [tulpa_laplace()] (used by `negbin`, `gamma`).
#'   * `weights` (numeric, optional; length `length(y)`) -- per-observation
#'     likelihood weight, scaling that row's log-density, score and Fisher
#'     information. This is the channel a soft (fractional) latent label
#'     travels on; see the section below.
#'   * `re_list`, `spatial` (optional) -- forwarded as-is.
#'   * `control` (list, optional) -- on a block with a `prior`, entries merged
#'     over the driver's own [tulpa_nested_laplace()] control (`n_threads`,
#'     `keep_grid_hessians = TRUE`, `diagnose_k = FALSE`); an M-step fit is one
#'     iterate of the EM objective, so its outer Pareto-k diagnostic is off
#'     unless the block sets `diagnose_k = TRUE`.
#' @section Soft latent labels go in `weights`, not in `y`:
#' The M-step maximizes the expected complete-data log-likelihood. For a
#' Bernoulli latent `z_i` carrying E-step posterior weight `w_i` that is
#' \deqn{Q = \sum_i [\, w_i \log p_i + (1 - w_i) \log (1 - p_i) \,],}
#' a **weighted Bernoulli** log-likelihood, which carries no binomial
#' coefficient. Encode it as two rows per unit -- `y = 1` at weight `w_i` and
#' `y = 0` at weight `1 - w_i`:
#' \preformatted{list(y       = rep(c(1, 0), each = n),
#'      X       = rbind(X, X),
#'      weights = c(w, 1 - w),
#'      family  = "binomial")}
#' A fractional `y` on a binomial block is refused, and is not the same
#' objective: it asks for the exact binomial density at a non-integer
#' response, whose normalizer `lchoose(n, y)` is not zero there and depends on
#' `w`. On the weighted encoding the block's `log_marginal` is the Laplace
#' marginal of `Q`, an EM objective that increases across iterations.
#' @section Standard errors:
#' Each entry of `fits` carries `beta` (the fixed effects) and `se`, read off
#' that block's M-step curvature `H_beta`. That curvature is the
#' complete-data information at the converged weights: it treats the latent
#' labels as known, so these `se` understate the uncertainty by the
#' information the latent variable withholds.
#'
#' The observed-data information follows from Louis' (1982) identity,
#' \deqn{I_{obs}(\theta) = E[-\nabla^2 \ell_c(\theta; z) \mid y] -
#'   \mathrm{Var}[\nabla \ell_c(\theta; z) \mid y],}
#' evaluated at the EM estimate. The first term is the blocks' `H_beta` (the
#' M-step objective is the expected complete-data log-likelihood when the
#' weights enter linearly, as in the weighted encoding below); the second,
#' the missing information, is estimated from `n_louis` hard draws
#' `z ~ draw_z(weights)`, each encoded by `m_step_encode()` and scored at
#' the estimate. The score covariance couples the blocks that share the
#' latent variable, so `vcov` is one joint matrix across blocks. The result
#' carries `vcov` (named `"<block>:<coef>"`), `se` (a named list per block)
#' and `louis` (`n_draws`, and `missing_fraction`, the share of each
#' coefficient's variance owed to the latent variable,
#' `1 - se_complete^2 / se^2`). It needs blocks without latent structure
#' (`re_list`, `spatial`, `prior`), whose fixed effects are the whole
#' parameter; otherwise, or when the estimated observed information is not
#' positive definite, `vcov` and `se` are `NULL` and `louis$unavailable`
#' says why. Dispersions set on a block (`phi`) are held at their values.
#' The draws consume the random-number stream.
#'
#' `correction = "mi"` targets the same quantity by refitting each draw and
#' pooling with Rubin's rules. Its draws are taken at the fixed estimate, an
#' improper imputation that leaves out the estimate's own uncertainty, so its
#' pooled SE can run below the observed-information one.
#'
#' @section Posterior sampling:
#' `correction = "gibbs"` alternates an exact draw from `p(Z | theta, y)`
#' with independence Metropolis-Hastings for `p(theta | Z, y)`. Here `theta`
#' contains every block's fixed effects and random-effect values. The
#' complete-data Laplace mode and full latent precision define a multivariate-t
#' proposal. The acceptance ratio uses the true complete-data density,
#' including priors, divided by the proposal density at both parameter states.
#' The current density is evaluated again after each latent update. The
#' resulting chain has invariant joint posterior `p(theta, Z | y)` under the
#' usual support and ergodicity conditions (Tanner and Wong, 1987; Robert and
#' Casella, 1999). Finite chains require convergence and Monte Carlo diagnostics.
#'
#' The engine density evaluates the native family likelihood, retaining
#' normalizing constants, and normalized Gaussian coefficient and random-effect
#' priors. It reads the hard complete-data blocks from `m_step_encode(z, ...)`.
#' These must encode every factor of `p(y, z | theta)`, including the latent
#' label model. Observation weights must be 0 or 1 on this path. Supply
#' `log_complete` when the model needs additional factors or a different joint
#' density. The callback replaces the entire density, including priors.
#'
#' Complete-data blocks currently support fixed effects and any number of
#' Gaussian random-effect terms with fixed covariance, including correlated
#' slopes. Dispersion is fixed. Nested, spatial and custom-likelihood blocks
#' are refused because their integrated fits supply no proposal for the full
#' conditional parameter vector. Deterministic `m_step_extra` updates are
#' refused on the Gibbs path. The parameter layout, coefficient order and
#' random-effect group identities must remain fixed across latent draws.
#'
#' During sampling the E-step receives per-block `mode` and `beta` containing
#' the current parameter draw. It must use those values to compute the exact
#' latent conditional of the same joint model as the density. A finite MCMC
#' approximation to that conditional does not meet this contract. A separate
#' unbiased-likelihood extended-state construction is one alternative when
#' exact latent draws are unavailable (Andrieu and Roberts, 2009).
#'
#' Each sweep costs one E-step, one complete-data Laplace solve per block,
#' and `1 + correction_control$mh_steps` joint-density evaluations. The
#' proposal factorization covers the full parameter vector. MI costs one
#' refit per block per imputation and retains the Tier 2 approximation.
#'
#' @section Tier:
#' `"none"` and `"mi"` are Tier 2. `"gibbs"` is Tier 1 for the declared
#' joint posterior, conditional on the fixed dispersion and covariance.
#'
#' @references
#' Louis, T. A. (1982). Finding the observed information matrix when using
#' the EM algorithm. *JRSS B*, 44(2), 226-233.
#'
#' Tanner, M. A., and Wong, W. H. (1987). The calculation of posterior
#' distributions by data augmentation. *JASA*, 82(398), 528-540.
#' \doi{10.1080/01621459.1987.10478458}.
#'
#' Wei, G. C. G., and Tanner, M. A. (1990). A Monte Carlo implementation of
#' the EM algorithm and the poor man's data augmentation algorithms.
#' *JASA*, 85(411), 699-704. \doi{10.1080/01621459.1990.10474930}.
#'
#' Robert, C. P., and Casella, G. (1999). *Monte Carlo Statistical Methods*.
#' Springer, sections 7.3.2-7.3.3. \doi{10.1007/978-1-4757-3071-5}.
#'
#' Andrieu, C., and Roberts, G. O. (2009). The pseudo-marginal approach for
#' efficient Monte Carlo computations. *Annals of Statistics*, 37(2), 697-725.
#' \doi{10.1214/07-AOS574}.
#'
#' @param spatial,re_list Not consumed at the driver level -- latent structure
#'   is per-submodel, set as a `spatial` / `re_list` field on each block
#'   `m_step_encode()` returns. Supplying either here is an error (rather than a
#'   silent no-op).
#' @param max_iter Maximum EM iterations.
#' @param tol Convergence tolerance on max relative parameter change.
#' @param damping EM damping factor in `[0, 1)`. With `damping = d`, the E-step
#'   weights are smoothed between iterations as `(1 - d) * new + d * prev`
#'   (`d = 0` is no damping); the M-step then refits on the smoothed weights, so
#'   the parameter update is damped indirectly through the weights rather than by
#'   mixing successive parameter vectors.
#' @param correction Post-EM correction. `"none"` returns the EM point
#'   estimate only. `"mi"` draws `n_imputations` independent hard `z` from
#'   the converged posterior weights P(z|y, theta_hat), refits each block
#'   on the hard z, and pools via [rubins_pool()]. `"gibbs"` runs true-density
#'   MH-within-Gibbs for `n_gibbs` sweeps starting from the EM fits, returning
#'   joint posterior draws. `"auto"`
#'   resolves to `"none"`.
#' @param n_imputations Number of MI draws (default `20L`). Used when
#'   `correction = "mi"`.
#' @param n_gibbs Total Gibbs sweeps including warmup (default `2000L`).
#'   Used when `correction = "gibbs"`.
#' @param correction_control List of Gibbs settings: `warmup` (default
#'   `n_gibbs %/% 2L`), `thin` (default `1L`), `mh_steps` (conditional MH
#'   transitions per sweep, default `1L`), and `scale` (t proposal scale
#'   inflation, default `1`). Unknown entries are errors.
#' @param log_complete Optional function `function(fits, z, ...) -> numeric`
#'   returning `log p(y, z, theta)`, with every complete-data likelihood
#'   normalizer, parameter prior and transformation Jacobian. Each block of
#'   `fits` carries the evaluated parameter vector in `mode` and its fixed
#'   effects in `beta`. The posterior evidence `p(y)` is unnecessary. `NULL`
#'   uses the engine density assembled from the complete-data GLMM blocks.
#'   The callback must be deterministic and return one finite value or `-Inf`.
#'   Used only with `correction = "gibbs"`.
#' @param n_louis Number of hard latent draws for the Monte Carlo estimate of
#'   the missing information in Louis' observed-information standard errors
#'   (default `1000L`; `0` skips them). Each draw costs one `m_step_encode()`
#'   call and a score evaluation, no refit. See the section below.
#' @param draw_z Optional function `function(weights) -> hard_z` that
#'   turns the E-step's continuous weights into a hard latent draw. Used
#'   by `correction %in% c("mi", "gibbs")` and by the Louis standard
#'   errors (`n_louis`). The default treats
#'   `weights` as a numeric vector of Bernoulli probabilities and draws
#'   per-observation. Multi-class / matrix-valued latent structures must
#'   supply their own callback.
#' @param m_step_extra Optional `function(fits, weights, ...) -> fits`. Fired
#'   once per M-step in the EM iterations and MI draws.
#'   Receives the freshly assembled list of [tulpa_laplace()] results (`fits`),
#'   the continuous E-step weights P(z|y, theta) (NOT the hard z draw used by
#'   MI to encode the block), and any extra arguments forwarded through
#'   `...`. Returns a list with the same length and names as the input,
#'   possibly with mutated dispersion / shape / precision fields (e.g.
#'   `fits[[k]]$phi`). Use this to update non-eta parameters that fall out of
#'   the Laplace M-step (NB overdispersion, Gamma shape, Beta precision,
#'   Gaussian sigma). Gibbs correction requires `NULL` and fixed block
#'   hyperparameters.
#' @param beta_prior Optional Gaussian prior on the fixed effects, applied to
#'   every block fit via [tulpa_laplace()] (i.e. blocks without a `prior`
#'   field). `NULL` (default) takes the engine default `N(0, 2.5^2)`. Otherwise a list
#'   with `sd` (required) and optional `mean`; see [tulpa_laplace()]. The same
#'   prior flows into the MI / Gibbs correction refits, so penalized
#'   corrections come for free. A block may override the default by setting its
#'   own `beta_prior` field in `m_step_encode` (e.g. different priors for the
#'   occupancy and detection submodels). Use scalar `mean` / `sd` here when
#'   blocks differ in width; per-coefficient vectors belong on the block.
#' @param verbose Print per-iteration progress.
#' @param ... Forwarded to `e_step`, `m_step_encode`, and `m_step_extra`.
#'
#' @return A list with:
#' \itemize{
#'   \item `fits` -- named list of [tulpa_laplace()] results, one per block,
#'     each with `beta` and its complete-data `se` attached. A block carrying a
#'     nested `prior` is a [tulpa_nested_laplace()] result, whose `mode` is the
#'     weighted mean of its per-cell modes rather than the mode of one cell.
#'   \item `vcov`, `se`, `louis` -- for EM and MI, observed-information
#'     covariance and standard errors by Louis' method. For Gibbs, `vcov`
#'     is the full sampled parameter covariance and `se` the per-block
#'     fixed-effect posterior SDs; the EM information is in `em_information`.
#'   \item `weights` -- final E-step weights.
#'   \item `n_iter` -- number of EM iterations actually run.
#'   \item `converged` -- logical.
#'   \item `history` -- `data.frame(iter, delta)` of max relative parameter
#'     change per iteration.
#'   \item `correction` -- the resolved correction mode (`"none"`, `"mi"`,
#'     or `"gibbs"`).
#'   \item `pooled` -- present when `correction = "mi"`.
#'     Named list of pooled per-submodel summaries from [rubins_pool()].
#'   \item `draws` -- for MI, per-draw fit lists with `beta` / `se`.
#'     For Gibbs, a matrix of retained full parameter draws; column names
#'     identify the block, coefficient and random-effect group.
#'   \item `latent_draws`, `log_prob`, `final_fits` -- for Gibbs, latent
#'     states paired by row with `draws`, their complete-data log densities,
#'     and the final sampled parameters in E-step form. `fits` retains the EM
#'     initialization; `converged` describes that EM loop.
#'   \item `means`, `sds` -- Gibbs posterior means and SDs over retained draws.
#'   \item `accept_prob`, `mean_accept`, `draws_kind` -- for Gibbs, acceptance
#'     indicators for the conditional MH steps on retained sweeps, their mean,
#'     and `"chain"`.
#'   \item `inference_mode`, `inference_tier`, `target` -- the actual
#'     inference class and target. Gibbs reports `"exact"`, `1L`, and
#'     `"joint posterior p(theta, Z | y), conditional on fixed block hyperparameters"`.
#' }
#'
#' @examples
#' \donttest{
#' # Zero-inflated Poisson via EM: the E-step scores the posterior probability
#' # that each zero is non-structural. Those are soft labels, so the occupancy
#' # arm is the weighted Bernoulli above -- two rows per unit -- and the
#' # abundance arm weights each count by the same w.
#' set.seed(1)
#' n <- 200
#' z <- rbinom(n, 1, 0.7)
#' y <- rpois(n, 4) * z
#' X <- cbind(1, rnorm(n))
#'
#' e_step <- function(fits, ...) {
#'   if (!length(fits)) return(list(weights = pmax(as.numeric(y > 0), 0.5)))
#'   psi <- plogis(drop(X %*% fits$occ$mode))
#'   lam <- exp(drop(X %*% fits$abund$mode))
#'   w <- ifelse(y > 0, 1, psi * exp(-lam) / (psi * exp(-lam) + (1 - psi)))
#'   list(weights = w)
#' }
#' m_step_encode <- function(weights, ...) {
#'   list(
#'     occ   = list(y = rep(c(1, 0), each = n), X = rbind(X, X),
#'                  weights = c(weights, 1 - weights), family = "binomial"),
#'     abund = list(y = y, X = X, family = "poisson", weights = weights)
#'   )
#' }
#'
#' res <- tulpa_em_laplace(e_step, m_step_encode, verbose = FALSE)
#' res$converged
#' plogis(res$fits$occ$mode[1])    # P(non-structural), truth 0.7
#' exp(res$fits$abund$mode[1])     # abundance mean, truth 4
#' }
#' @export
tulpa_em_laplace <- function(e_step, m_step_encode,
                              spatial = NULL, re_list = list(),
                              max_iter = 50L, tol = 1e-4, damping = 0.3,
                              correction = c("auto", "mi", "gibbs", "none"),
                              n_imputations = 20L, n_gibbs = 2000L,
                              n_louis = 1000L,
                              draw_z = NULL,
                              m_step_extra = NULL,
                              beta_prior = NULL,
                              verbose = TRUE,
                              log_complete = NULL,
                              correction_control = list(), ...) {
  correction <- match.arg(correction)
  if (correction == "auto") correction <- "none"

  if (!is.null(m_step_extra) && !is.function(m_step_extra)) {
    stop("`m_step_extra` must be NULL or a function(fits, weights, ...).",
         call. = FALSE)
  }
  if (!is.null(draw_z) && !is.function(draw_z)) {
    stop("`draw_z` must be NULL or a function(weights).", call. = FALSE)
  }
  if (correction == "mi") {
    n_imputations <- as.integer(n_imputations)
    if (length(n_imputations) != 1L || is.na(n_imputations) ||
        n_imputations < 2L) {
      stop("`n_imputations` must be an integer >= 2 ",
           "(Rubin's rules need at least 2 draws to estimate ",
           "between-imputation variance).", call. = FALSE)
    }
  }
  if (correction == "gibbs") {
    .em_gibbs_control(n_gibbs, correction_control)
    .em_check_exact_callbacks(log_complete, m_step_extra)
  } else if (!is.null(log_complete) || length(correction_control)) {
    stop("`log_complete` and `correction_control` require correction = 'gibbs'.",
         call. = FALSE)
  }
  draw_z_fn <- if (is.null(draw_z)) .draw_z_default else draw_z
  n_louis <- as.integer(n_louis)
  if (length(n_louis) != 1L || is.na(n_louis) || n_louis == 1L ||
      n_louis < 0L) {
    stop("`n_louis` must be 0 (no observed-information standard errors) or ",
         "an integer >= 2.", call. = FALSE)
  }

  if (!is.function(e_step)) {
    stop("`e_step` must be a function", call. = FALSE)
  }
  if (!is.function(m_step_encode)) {
    stop("`m_step_encode` must be a function", call. = FALSE)
  }
  # `spatial` / `re_list` are not read at the driver level: latent structure is
  # per-submodel, supplied as a `spatial` / `re_list` field on each block the
  # m_step_encode() callback returns. Passing them here would be silently
  # ignored, so reject rather than drop (pre-release: no silent no-ops).
  if (!is.null(spatial) || length(re_list) > 0L) {
    stop("`spatial` / `re_list` are not consumed by tulpa_em_laplace(): set a ",
         "`spatial` / `re_list` field on each block returned by ",
         "`m_step_encode()` instead.", call. = FALSE)
  }
  max_iter <- .check_count(max_iter, "max_iter")
  .check_scalar(tol, "tol", positive = TRUE)
  damping <- as.numeric(damping)
  if (length(damping) != 1L || is.na(damping) ||
      damping < 0 || damping >= 1) {
    stop("`damping` must be a numeric scalar in [0, 1)", call. = FALSE)
  }

  fits <- list()
  weights <- NULL
  prev_params <- numeric(0)
  history <- data.frame(iter = integer(0), delta = double(0))
  converged <- FALSE
  iter <- 0L
  delta <- Inf

  # Outer-grid-style progress + ETA for the EM iterations.
  # ON by default; reads the scoped `tulpa.nl_progress` option. ETA is the
  # upper bound to max_iter and is finalised by .prog$finish() on convergence.
  .prog <- tulpa_iter_progress("em-laplace", max_iter, unit = "iter")

  for (iter in seq_len(max_iter)) {
    # ---- E-step ----
    e_result <- e_step(fits, ...)
    if (!is.list(e_result) || is.null(e_result$weights)) {
      stop("`e_step` must return a list with a `weights` element",
           call. = FALSE)
    }
    weights_new <- e_result$weights

    # Damped weight update: w <- (1 - d) * w_new + d * w_prev.
    # First iteration just uses w_new (no prev to mix with).
    weights <- if (is.null(weights)) {
      weights_new
    } else {
      (1 - damping) * weights_new + damping * weights
    }

    # ---- M-step ----
    blocks <- .em_encode_blocks(weights, m_step_encode, label_prefix = "", ...)
    fits <- .fit_em_blocks(blocks, beta_prior = beta_prior)

    # ---- Optional non-eta parameter update (NB phi, Gamma shape, ...) ----
    # Fired between the M-step and the next E-step; engine is model-agnostic.
    if (!is.null(m_step_extra)) {
      fits <- apply_m_step_extra(m_step_extra, fits, weights, ...)
    }

    # ---- Convergence ----
    curr_params <- .fits_to_param_vec(fits)
    delta <- .max_rel_change(prev_params, curr_params)
    prev_params <- curr_params

    history <- rbind(history,
                     data.frame(iter = iter, delta = delta))

    .prog$tick()

    if (verbose) {
      message(sprintf("  EM iter %d: delta = %.6g", iter, delta))
    }

    if (is.finite(delta) && delta < tol) {
      converged <- TRUE
      if (verbose) {
        message(sprintf("  EM converged after %d iterations", iter))
      }
      break
    }
  }
  .prog$finish()

  result <- list(
    fits       = fits,
    weights    = weights,
    n_iter     = iter,
    converged  = converged,
    history    = history,
    correction = correction,
    inference_mode = "structured", inference_tier = 2L,
    target = "complete-data Laplace EM point estimate"
  )

  if (n_louis > 0L) {
    louis <- .em_louis_information(fits, blocks, weights, m_step_encode,
                                   draw_z_fn, n_louis, ...)
    result$vcov  <- louis$vcov
    result$se    <- louis$se
    result$louis <- louis$info
  }

  if (correction == "mi") {
    if (verbose) {
      message(sprintf("  Running MI correction with %d imputations",
                      n_imputations))
    }
    mi <- .mi_correction(
      weights        = weights,
      m_step_encode  = m_step_encode,
      draw_z         = draw_z_fn,
      n_imputations  = n_imputations,
      m_step_extra   = m_step_extra,
      beta_prior     = beta_prior,
      verbose        = verbose,
      ...
    )
    result$pooled <- mi$pooled
    result$draws  <- mi$draws
    result[c("inference_mode", "inference_tier", "target")] <-
      mi[c("inference_mode", "inference_tier", "target")]
  } else if (correction == "gibbs") {
    result$em_information <- result[intersect(c("vcov", "se", "louis"), names(result))]
    result[c("vcov", "se", "louis")] <- NULL
    if (verbose) {
      message(sprintf("  Running Gibbs correction with %d steps", n_gibbs))
    }
    gibbs <- .gibbs_correction(
      initial_fits   = fits,
      e_step         = e_step,
      m_step_encode  = m_step_encode,
      draw_z         = draw_z_fn,
      n_gibbs        = n_gibbs,
      beta_prior     = beta_prior,
      log_complete   = log_complete,
      correction_control = correction_control,
      verbose        = verbose,
      ...
    )
    result[names(gibbs)] <- gibbs
  }

  result
}


# ============================================================================
# Optional non-eta parameter update hook.
#
# The callback receives the freshly assembled M-step fits, the current E-step
# weights, and any extra arguments forwarded through `...`. It must return a
# list with the same length and per-element names as the input. Per-element
# shape is otherwise opaque to the engine -- the callback owns the update rule.
# ============================================================================
apply_m_step_extra <- function(m_step_extra, fits, weights, ...) {
  updated <- m_step_extra(fits = fits, weights = weights, ...)

  if (!is.list(updated)) {
    stop("`m_step_extra` must return a list, not ",
         paste(class(updated), collapse = "/"), ".", call. = FALSE)
  }
  if (length(updated) != length(fits)) {
    stop(sprintf(
      "`m_step_extra` returned %d submodel(s); expected %d (one per M-step fit).",
      length(updated), length(fits)
    ), call. = FALSE)
  }
  if (!is.null(names(fits))) {
    if (is.null(names(updated)) || !identical(names(updated), names(fits))) {
      got <- if (is.null(names(updated))) "<unnamed>" else paste(names(updated), collapse = ", ")
      stop("`m_step_extra` must preserve submodel names. Expected: ",
           paste(names(fits), collapse = ", "),
           "; got: ", got, ".", call. = FALSE)
    }
  }
  updated
}


# ============================================================================
# Rubin's rules pool K imputation fits for MI and Monte Carlo EM.
# ============================================================================

#' Pool multiple imputation draws via Rubin's rules
#'
#' @description
#' Pools per-imputation block fits via Rubin's rules. When every draw also
#' carries a per-coefficient skewness vector `$gamma`, the third cumulant
#' is pooled by the law of total cumulants
#' \deqn{\kappa_3 = E[\kappa_3(X | k)] + 3\,\mathrm{Cov}(\mu_k, \sigma_k^2) + \kappa_3(\mu_k),}
#' giving a pooled skewness `$gamma` alongside the usual `$mean` / `$se`.
#' If any draw is missing `$gamma`, the third-cumulant path is skipped.
#'
#' `kappa3` is the third cumulant of the equal-weight mixture of the draws, so
#' `gamma` is standardized by that mixture's variance,
#' `mean(se^2) + mean((beta - mean(beta))^2)`, not by `V_total`: Rubin's
#' `(1 + 1/K)` inflation of the between-draw variance is a correction to the
#' standard error for finite `K`, not a moment of the mixture.
#'
#' @param draws List of K draws. Each draw is a named list of submodel
#'   results, each with `beta` (numeric vector), `se` (numeric vector, same
#'   length as `beta`), and optionally `gamma` (numeric vector, same length as
#'   `beta`). Every draw of a submodel must carry the same number of
#'   coefficients. Named coefficients are matched by name. Unnamed vectors use
#'   positional order within their draw. A missing standard error makes the
#'   pooled uncertainty unavailable for that coefficient.
#'   A submodel absent from some draws is pooled over the draws
#'   that carry it; one carried by a single draw is skipped with a warning.
#' @return A named list of pooled submodel summaries (every submodel any draw
#'   carries), each with `mean`, `se`, `V_within` (the mean of `se^2`),
#'   `V_between` (the sample variance of `beta` across draws), `V_total`
#'   (`V_within + (1 + 1/K) V_between`), `df`, `K` (number of draws that
#'   contributed), and when applicable `gamma` (pooled skewness) and `kappa3`
#'   (pooled third cumulant). `df` is Rubin's (1987) degrees of freedom
#'   `(K - 1) (1 + V_within / ((1 + 1/K) V_between))^2` of the reference t
#'   distribution, so `mean + qt(0.975, df) * se` is the upper end of a 95%
#'   interval; it is `Inf` where the draws agree (`V_between = 0`).
#' @references
#' Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*.
#' Wiley.
#' @examples
#' # Three imputation draws of a two-coefficient submodel.
#' draws <- list(
#'   list(m = list(beta = c(1.0, 0.50), se = c(0.2, 0.10))),
#'   list(m = list(beta = c(1.2, 0.45), se = c(0.2, 0.10))),
#'   list(m = list(beta = c(0.9, 0.55), se = c(0.2, 0.10)))
#' )
#' pooled <- rubins_pool(draws)
#' pooled$m$mean
#' pooled$m$se
#' @export
rubins_pool <- function(draws) {
  K <- length(draws)
  if (K == 0L) return(list())
  if (K < 2L) {
    stop("rubins_pool() requires at least 2 draws to estimate ",
         "between-imputation variance; got K = ", K, ".", call. = FALSE)
  }

  if (!is.list(draws) ||
      !all(vapply(draws, function(d) {
        n <- names(d)
        is.list(d) && !is.null(n) && !anyNA(n) && all(nzchar(n)) && !anyDuplicated(n)
      }, logical(1)))) {
    stop("`draws` must be a list of named lists of submodel results.",
         call. = FALSE)
  }

  # Every submodel any draw carries, in order of first appearance: reading the
  # names off draw 1 alone dropped a submodel that draw lacked (#888).
  submodel_names <- unique(unlist(lapply(draws, names), use.names = FALSE))
  result <- list()

  for (nm in submodel_names) {
    # The draws that carry this submodel; a draw without it does not count
    # towards its K.
    sub <- Filter(Negate(is.null), lapply(draws, function(d) d[[nm]]))
    if (length(sub) < 2L) {
      warning(sprintf(paste0(
        "rubins_pool(): submodel '%s' appears in only %d draw; at least 2 are ",
        "needed for the between-draw variance, so it is not pooled."),
        nm, length(sub)), call. = FALSE)
      next
    }
    betas <- lapply(sub, `[[`, "beta")
    ses   <- lapply(sub, `[[`, "se")
    p     <- length(betas[[1]])
    # Draws of different lengths were recycled against each other by rbind(),
    # and a draw without `se` still counted in K while V_within averaged over
    # the draws that had one (#888). Each draw is one coefficient vector with
    # its standard errors, or it is not a draw of this submodel.
    ok <- vapply(seq_along(sub), function(k) {
      is.numeric(betas[[k]]) && is.null(dim(betas[[k]])) && length(betas[[k]]) == p &&
        is.numeric(ses[[k]]) && is.null(dim(ses[[k]])) && length(ses[[k]]) == p
    }, logical(1))
    if (!all(ok)) {
      stop(sprintf(paste0(
        "rubins_pool(): every draw of submodel '%s' needs a numeric `beta` ",
        "and a numeric `se` of one common length (%d in its first draw)."),
        nm, p), call. = FALSE)
    }

    K_actual <- length(betas)
    gammas <- lapply(sub, `[[`, "gamma")
    have_gamma <- all(vapply(gammas, function(g) {
      is.numeric(g) && is.null(dim(g)) && length(g) == p && all(is.finite(g))
    }, logical(1)))
    fields <- c(betas, ses, if (have_gamma) gammas)
    named <- Filter(Negate(is.null), lapply(fields, names))
    ref <- if (length(named)) named[[1L]]
    if (any(vapply(named, function(n) {
      anyNA(n) || any(!nzchar(n)) || anyDuplicated(n) > 0L || !setequal(n, ref)
    }, logical(1)))) {
      stop("Inconsistent or ambiguous coefficient names for submodel '", nm, "'.",
           call. = FALSE)
    }
    local_names <- lapply(seq_along(sub), function(k) {
      labels <- names(betas[[k]])
      if (is.null(labels)) labels <- names(ses[[k]])
      if (is.null(labels) && have_gamma) labels <- names(gammas[[k]])
      if (is.null(labels)) ref else labels
    })
    pool_matrix <- function(values) {
      if (is.null(ref)) return(do.call(rbind, values))
      rows <- Map(function(value, labels) {
        if (is.null(names(value))) names(value) <- labels
        value[ref]
      }, values, local_names)
      do.call(rbind, rows)
    }
    beta_mat <- pool_matrix(betas)
    se_mat   <- pool_matrix(ses)

    pooled_mean <- colMeans(beta_mat)
    V_within   <- colMeans(se_mat^2)
    V_between  <- apply(beta_mat, 2, var)
    V_total    <- V_within + (1 + 1 / K_actual) * V_between
    # Rubin's (1987) reference t degrees of freedom,
    # (K - 1) (1 + W / ((1 + 1/K) B))^2: K - 1 when the draws carry no
    # within-draw variance, unbounded (the normal reference) when they agree.
    df <- ifelse(V_between > 0,
                 (K_actual - 1) *
                   (1 + V_within / ((1 + 1 / K_actual) * V_between))^2,
                 Inf)

    pooled <- list(
      mean      = pooled_mean,
      se        = sqrt(V_total),
      V_within  = V_within,
      V_between = V_between,
      V_total   = V_total,
      df        = df,
      K         = K_actual
    )

    # Third-cumulant pooling. Engaged only when every draw supplies a
    # per-coefficient `gamma` vector matching `beta` in length.
    if (have_gamma) {
      gamma_mat <- pool_matrix(gammas)
      sigma_mat <- se_mat                    # K x p (sd, not variance)
      mu_centered <- sweep(beta_mat, 2L, pooled_mean, FUN = "-")
      kappa3 <- colMeans(sigma_mat^3 * gamma_mat) +
        3 * colMeans(mu_centered * sigma_mat^2) +
        colMeans(mu_centered^3)
      # kappa3 is the third cumulant of the equal-weight mixture of the K
      # draws, so its standardization is that mixture's own variance,
      # E[sigma_k^2] + Var(mu_k) with the 1/K moment -- not Rubin's V_total,
      # whose (1 + 1/K) B inflation belongs to the SE and pulled the skewness
      # towards zero (#888).
      V_mix <- colMeans(sigma_mat^2) + colMeans(mu_centered^2)
      # Guard against division when the mixture variance underflows.
      pooled$gamma  <- ifelse(V_mix > 0, kappa3 / V_mix^1.5, NA_real_)
      pooled$kappa3 <- kappa3
    }

    result[[nm]] <- pooled
  }

  result
}
