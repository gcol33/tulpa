#' Generic Monte-Carlo EM driver
#'
#' @description
#' Each iteration maximizes the Monte Carlo average of the complete-data
#' log likelihood plus one log prior. Each row of draw m receives its
#' likelihood weight divided by the number of draws. Random effects and
#' prior parameters are shared across copies. A nested block is fitted to
#' the stacked rows and summarized as in [tulpa_em_laplace()]: the
#' posterior-weighted mean of its per-cell modes and the grid-marginal
#' fixed-effect covariance.
#'
#' @section Convergence and the Monte Carlo sample size:
#' An MCEM update carries Monte Carlo error, so a rule on the raw change
#' between iterations stalls at the noise floor of the draws however long it
#' runs, and a change relative to `|theta|` asks for unbounded precision on a
#' coefficient near zero. The rule here follows Booth and Hobert (1999):
#'
#' * **Step against noise.** The Monte Carlo standard error proxy from the individual
#'   fits is `mcse_j = sqrt(V_between_j / n_mc)`. When the previous
#'   estimate lies inside the `1 - alpha` confidence ellipsoid of the update,
#'   `sum_j (theta_j - theta_prev_j)^2 / mcse_j^2 < qchisq(1 - alpha, P)`,
#'   the EM step is swamped by Monte Carlo error and the next iteration
#'   draws `n_mc * n_mc_growth` (capped at `n_mc_max`). A step clearly
#'   larger than the noise keeps the draw count.
#' * **Stopping on the posterior scale.** The change is measured against
#'   the conditional standard error `se_j` of each coefficient,
#'   `delta = max_j |theta_j - theta_prev_j| / se_j`, and the fit stops once
#'   `delta < tol` on `n_consecutive` consecutive iterations. A step of
#'   `tol` posterior SDs is small whatever the coefficient's magnitude.
#'
#' The noise in `delta` is about `sqrt(2) mcse_j / se_j`, so `tol` is also
#' the precision the draws have to reach; `history$mcse` reports
#' `max_j mcse_j / se_j` per iteration. A run that ends with `n_mc` at
#' `n_mc_max` and `delta` still at that noise level warns: the cap, not the
#' EM, is what stopped it.
#'
#' For example, two quadratic log likelihoods with maxima at 0 and 2 and
#' precisions 1 and 9 have their average maximum at 1.8.
#'
#' @section Tier:
#' Tier 2 uses conditional curvature at the M-step. Per-draw fits describe
#' the spread of complete-data estimates used to adapt the draw count.
#'
#' With `correction = "gibbs"`, the MCEM fit initializes a data-augmentation
#' chain. Each sweep calls `e_step_sample(fits, 1L, ...)` for one exact latent
#' draw and applies true-density MH to the full complete-data parameter vector
#' with a Laplace t proposal. `fits[[k]]$mode` and `$beta` then contain the
#' current sampled parameter values. The target is `p(theta, Z | y)`, conditional
#' on fixed block dispersion and random-effect covariance, and the result is
#' Tier 1. See [tulpa_em_laplace()] for the density contract, supported blocks,
#' parameter layout, computational cost and convergence requirements.
#'
#' @param e_step_sample Function `function(fits, n_mc, ...) -> list`.
#'   Must return a list of length `n_mc`, each element a weights
#'   object of the same shape `m_step_encode` consumes (typically a
#'   numeric vector of length `n_obs`, or a matrix `n_obs x K` for
#'   K-class latent variables). `fits` has the shape the `e_step` of
#'   [tulpa_em_laplace()] receives: a named list with one entry per
#'   submodel carrying the previous M-step `mode`, `beta` and `se`.
#'   On the first iteration `fits` is `list()` and the
#'   callback should return draws from the prior or a starting guess.
#' @param m_step_encode Function `function(weights, ...) -> list of blocks`.
#'   Identical to the contract used by [tulpa_em_laplace()]: each
#'   block is a list with required fields `y`, `X`, `family`, and
#'   optional `n_trials`, `offset`, `phi`, `re_list`, `spatial`,
#'   `weights`. See `?tulpa_em_laplace` for the full spec. A submodel has to
#'   keep one latent layout across draws. Named fixed-effect columns are
#'   aligned to the first design. Unnamed columns must keep their order.
#'   Every draw and iteration must carry the same set of submodels.
#' @param n_mc Initial number of Monte-Carlo draws per iteration
#'   (default `10L`).
#' @param n_mc_growth Factor by which `n_mc` grows after an iteration whose
#'   step is swamped by Monte Carlo error (default `4 / 3`, Booth and
#'   Hobert's `1 + 1/r` with `r` set to 3). `1` keeps `n_mc` constant.
#' @param n_mc_max Cap on `n_mc` (default `200L`).
#' @param max_iter Maximum EM iterations (default `30L`).
#' @param tol Convergence tolerance on the largest change between iterations
#'   in units of each coefficient's pooled standard error (default `0.1`).
#' @param alpha Level of the confidence ellipsoid that decides whether a step
#'   is swamped by Monte Carlo error (default `0.25`, Booth and Hobert's
#'   choice).
#' @param n_consecutive Number of consecutive iterations `delta < tol` has to
#'   hold for (default `3L`).
#' @param verbose Print per-iteration progress (default `TRUE`).
#' @param correction `"none"` (default) returns the Tier 2 MCEM estimator.
#'   `"gibbs"` adds true-density MH-within-Gibbs, returning paired parameter
#'   and latent draws from the joint posterior.
#' @param m_step_extra Optional function of `fits`, `weights` and `...`.
#'   Update extra parameters once from the full list of latent draws in
#'   `weights`, maximizing the same averaged objective.
#' @param m_step_stack Optional function of a list of encoded draws and
#'   `...` returning named blocks for the averaged objective. Supply this
#'   for opaque likelihoods that own observation data or custom row maps.
#' @param beta_prior Gaussian fixed-effect prior, applied once to the averaged
#'   objective. A block can supply its own `beta_prior`.
#' @inheritParams tulpa_em_laplace
#' @param ... Forwarded to `e_step_sample` and `m_step_encode`.
#'
#' @return A list with:
#'   * `pooled` -- fixed effects at the maximizer (`mean`), conditional
#'     curvature standard errors (`se`), their variances (`V_within` and
#'     `V_total`), normal reference `df`, number of draws `K` and diagnostic
#'     variance of individual fits (`V_between`).
#'   * `fits` -- the point estimate in the shape `e_step_sample` receives:
#'     per submodel, `mode`, `beta`, `se`.
#'   * `draws` -- with `correction = "none"`, per-MC-draw fit lists from the
#'     final iteration, indexed by submodel. With `"gibbs"`, a matrix of full
#'     parameter draws paired by row with `latent_draws`; `log_prob` stores
#'     the corresponding complete-data log density and `final_fits` the last
#'     sampled state in E-step form.
#'   * `em_draws`, `pooled_target` -- with `"gibbs"`, the original final
#'     MCEM refits and the Tier 2 target of the retained `pooled` summaries.
#'   * `n_iter` -- iterations actually run.
#'   * `n_mc_final` -- `n_mc` used in the last iteration.
#'   * `converged` -- logical.
#'   * `inference_mode`, `inference_tier`, `target` -- `"structured"`, `2L`,
#'     and `"Monte Carlo expected complete-data log posterior"` for `"none"`.
#'     Gibbs reports `"exact"`, `1L`, and
#'     `"joint posterior p(theta, Z | y), conditional on fixed block hyperparameters"`.
#'   * `accept_prob`, `mean_accept`, `draws_kind` -- with `"gibbs"`, conditional
#'     MH acceptance indicators on retained sweeps, their mean, and `"chain"`.
#'   * `means`, `sds`, `vcov`, `se` -- with `"gibbs"`, posterior means, SDs,
#'     full parameter covariance and per-block fixed-effect SDs from the chain.
#'   * `history` -- `data.frame(iter, n_mc, delta, mcse, swamped)`: `delta`
#'     the standardized step, `mcse` the largest Monte Carlo standard error
#'     as a fraction of the conditional standard error, `swamped` whether the step
#'     lay inside the Monte Carlo confidence ellipsoid.
#'
#' @references
#' Wei, G. C. G., & Tanner, M. A. (1990). A Monte Carlo implementation
#' of the EM algorithm and the poor man's data augmentation algorithms.
#' *Journal of the American Statistical Association*, 85(411), 699-704.
#' \doi{10.1080/01621459.1990.10474930}.
#'
#' Tanner, M. A., and Wong, W. H. (1987). The calculation of posterior
#' distributions by data augmentation. *JASA*, 82(398), 528-540.
#' \doi{10.1080/01621459.1987.10478458}.
#'
#' Robert, C. P., and Casella, G. (1999). *Monte Carlo Statistical Methods*.
#' Springer, sections 7.3.2-7.3.3. \doi{10.1007/978-1-4757-3071-5}.
#'
#' Andrieu, C., and Roberts, G. O. (2009). The pseudo-marginal approach for
#' efficient Monte Carlo computations. *Annals of Statistics*, 37(2), 697-725.
#' \doi{10.1214/07-AOS574}.
#'
#' Booth, J. G., & Hobert, J. P. (1999). Maximizing generalized linear
#' mixed model likelihoods with an automated Monte Carlo EM algorithm.
#' *JRSS B*, 61(1), 265-285.
#'
#' Caffo, B. S., Jank, W., & Jones, G. L. (2005). Ascent-based Monte Carlo
#' expectation-maximization. *JRSS B*, 67(2), 235-251.
#'
#' @seealso [tulpa_em_laplace()] for the closed-form-weights variant,
#'   [rubins_pool()] for the pooling rule.
#'
#' @examples
#' \donttest{
#' # Two-component Gaussian mixture with unit variances: the latent class z is
#' # sampled in the E-step, and each class mean is an intercept-only Gaussian
#' # block in the M-step.
#' set.seed(1)
#' z <- rbinom(100, 1, 0.4)
#' y <- ifelse(z == 0, rnorm(100, -1), rnorm(100, 2))
#'
#' e_step_sample <- function(fits, n_mc, ...) {
#'   p1 <- if (length(fits) == 0L) {
#'     ifelse(y > median(y), 0.8, 0.2)
#'   } else {
#'     l0 <- dnorm(y, fits$comp0$mode[1], log = TRUE) + log(0.6)
#'     l1 <- dnorm(y, fits$comp1$mode[1], log = TRUE) + log(0.4)
#'     1 / (1 + exp(l0 - l1))
#'   }
#'   lapply(seq_len(n_mc), function(s) rbinom(length(y), 1, p1))
#' }
#' m_step_encode <- function(weights, ...) {
#'   list(comp0 = list(y = y[weights == 0], X = matrix(1, sum(weights == 0), 1),
#'                     family = "gaussian"),
#'        comp1 = list(y = y[weights == 1], X = matrix(1, sum(weights == 1), 1),
#'                     family = "gaussian"))
#' }
#'
#' fit <- tulpa_em_mc(e_step_sample, m_step_encode, n_mc = 5L, max_iter = 8L,
#'                    verbose = FALSE)
#' sapply(fit$pooled, function(p) p$mean)
#' fit$history
#' }
#' @export
tulpa_em_mc <- function(e_step_sample, m_step_encode,
                        n_mc = 10L,
                        n_mc_growth = 4 / 3,
                        n_mc_max = 200L,
                        max_iter = 30L,
                        tol = 0.1,
                        alpha = 0.25,
                        n_consecutive = 3L,
                        verbose = TRUE,
                        correction = c("none", "gibbs"),
                        n_gibbs = 2000L,
                        log_complete = NULL,
                        correction_control = list(),
                        beta_prior = NULL,
                        m_step_extra = NULL, m_step_stack = NULL,
                        ...) {
  correction <- match.arg(correction)
  if (correction == "gibbs") {
    .em_gibbs_control(n_gibbs, correction_control)
    .em_check_exact_callbacks(log_complete, m_step_extra)
  } else if (!is.null(log_complete) || length(correction_control)) {
    stop("`log_complete` and `correction_control` require correction = 'gibbs'.",
         call. = FALSE)
  }
  if (!is.function(e_step_sample)) {
    stop("`e_step_sample` must be a function(fits, n_mc, ...).",
         call. = FALSE)
  }
  if (!is.function(m_step_encode)) {
    stop("`m_step_encode` must be a function(weights, ...).",
         call. = FALSE)
  }
  for (fn in list(m_step_extra, m_step_stack)) {
    if (!is.null(fn) && !is.function(fn)) stop("M-step hooks must be functions.")
  }
  m_step_encode <- .em_design_encoder(m_step_encode)
  n_mc <- .check_count(n_mc, "n_mc", min = 2L)
  n_mc_max <- .check_count(n_mc_max, "n_mc_max", min = n_mc)
  max_iter <- .check_count(max_iter, "max_iter")
  n_consecutive <- .check_count(n_consecutive, "n_consecutive")
  if (!.is_scalar_num(n_mc_growth) || n_mc_growth < 1) {
    stop("`n_mc_growth` must be >= 1 (use 1 for constant n_mc).",
         call. = FALSE)
  }
  .check_scalar(tol, "tol", positive = TRUE)
  .check_unit_interval(alpha, "alpha")

  fits <- list()
  fits_per_draw <- list()
  pooled <- list()
  prev_mean <- numeric(0)
  history <- data.frame(iter = integer(0L), n_mc = integer(0L),
                        delta = double(0L), mcse = double(0L),
                        swamped = logical(0L))
  converged <- FALSE
  iter <- 0L
  n_mc_curr <- n_mc
  n_small <- 0L
  n_mc_next <- n_mc

  for (iter in seq_len(max_iter)) {
    n_mc_curr <- min(n_mc_max, as.integer(ceiling(n_mc_next)))

    # ---- E-step: sample n_mc_curr weights ----
    weight_draws <- e_step_sample(fits, n_mc_curr, ...)
    if (!is.list(weight_draws) || length(weight_draws) != n_mc_curr) {
      stop(sprintf(
        "`e_step_sample` must return a list of length n_mc (%d), got %s.",
        n_mc_curr,
        if (is.list(weight_draws)) length(weight_draws)
        else paste(class(weight_draws), collapse = "/")
      ), call. = FALSE)
    }

    encoded <- lapply(seq_len(n_mc_curr), function(i) {
      .em_encode_blocks(weight_draws[[i]], m_step_encode,
                        sprintf("MCEM draw %d ", i), ...)
    })
    if (iter == 1L) block_names <- names(encoded[[1L]])
    encoded <- lapply(encoded, function(b) {
      if (!setequal(names(b), block_names) || anyDuplicated(names(b)) ||
          anyNA(names(b)) || any(!nzchar(names(b)))) {
        stop("MCEM requires the same set of uniquely named submodels in every draw.",
             call. = FALSE)
      }
      lapply(b[block_names], .em_mc_prepare, beta_prior = beta_prior)
    })
    blocks <- if (is.null(m_step_stack)) {
      lapply(stats::setNames(block_names, block_names), function(nm)
        .em_mc_stack(lapply(encoded, `[[`, nm)))
    } else {
      lapply(.em_encode_blocks(m_step_stack(encoded, ...), identity),
             .em_mc_prepare, beta_prior = beta_prior)
    }
    if (!identical(names(blocks), block_names)) stop("Inconsistent stacked submodels.")
    fits <- lapply(blocks, .em_mc_maximize)
    if (!is.null(m_step_extra)) {
      fits <- apply_m_step_extra(m_step_extra, fits, weight_draws, ...)
    }
    fits_per_draw <- lapply(encoded, .fit_em_blocks, beta_prior = beta_prior)
    pooled <- lapply(stats::setNames(block_names, block_names), function(nm) {
      f <- fits[[nm]]
      B <- do.call(rbind, lapply(fits_per_draw, function(d) d[[nm]]$beta))
      list(mean = f$beta, se = f$se, V_within = f$se^2, V_total = f$se^2,
           V_between = apply(B, 2L, stats::var), df = rep(Inf, length(f$beta)),
           K = n_mc_curr)
    })

    # ---- Step against Monte Carlo noise and against the posterior SD ----
    step <- .em_mc_step(prev_mean, pooled, n_mc_curr, alpha)
    prev_mean <- step$mean

    history <- rbind(history,
                     data.frame(iter = iter, n_mc = n_mc_curr,
                                delta = step$delta, mcse = step$mcse,
                                swamped = step$swamped))
    if (verbose) {
      message(sprintf(
        "  MCEM iter %d (n_mc = %d): delta = %.4g SE, mcse = %.4g SE%s",
        iter, n_mc_curr, step$delta, step$mcse,
        if (isTRUE(step$swamped)) ", swamped" else ""))
    }

    n_small <- if (is.finite(step$delta) && step$delta < tol) n_small + 1L
               else 0L
    if (n_small >= n_consecutive) {
      converged <- TRUE
      if (verbose) message(sprintf("  MCEM converged after %d iterations",
                                   iter))
      break
    }

    # ---- Grow n_mc when the step is swamped (Booth-Hobert) ----
    if (isTRUE(step$swamped)) n_mc_next <- min(n_mc_max, n_mc_curr * n_mc_growth)
    else n_mc_next <- n_mc_curr
  }

  if (!converged && n_mc_curr >= n_mc_max && nrow(history) &&
      isTRUE(history$swamped[nrow(history)])) {
    warning(sprintf(paste0(
      "tulpa_em_mc() did not converge: the last step (%.3g SE) lies inside ",
      "the Monte Carlo error of its update at n_mc = n_mc_max = %d ",
      "(mcse %.3g SE against tol = %.3g). Raise `n_mc_max` or `tol`."),
      history$delta[nrow(history)], n_mc_max,
      history$mcse[nrow(history)], tol), call. = FALSE)
  }

  result <- list(
    pooled = pooled,
    fits = fits,
    draws = fits_per_draw,
    n_iter = iter,
    n_mc_final = as.integer(n_mc_curr),
    converged = converged,
    inference_mode = "structured",
    inference_tier = 2L,
    target = "Monte Carlo expected complete-data log posterior",
    correction = correction,
    history = history
  )
  if (correction == "gibbs") {
    e_step <- function(fits, ...) {
      draw <- e_step_sample(fits, 1L, ...)
      if (!is.list(draw) || length(draw) != 1L) {
        stop("`e_step_sample` must return a list of length 1 in Gibbs correction.",
             call. = FALSE)
      }
      list(weights = draw[[1L]])
    }
    result$em_draws <- result$draws
    result$pooled_target <- result$target
    gibbs <- .gibbs_correction(fits, e_step, m_step_encode, identity,
                                n_gibbs = n_gibbs, verbose = verbose,
                                beta_prior = beta_prior,
                                log_complete = log_complete,
                                correction_control = correction_control, ...)
    result[names(gibbs)] <- gibbs
  }
  result
}


# A conditional field has one hyperparameter cell. The registry solver
# accepts both the row weights and the fixed-effect prior on that cell.
.em_mc_prepare <- function(b, beta_prior) {
  b$beta_prior <- b$beta_prior %||% beta_prior
  sp <- b$spatial
  if (is.null(sp) || !is.null(b$prior) || identical(sp$type, "spde")) return(b)
  if (sp$type %in% .NL_FRONTDOOR_AREAL && is.null(sp$spatial_idx))
    sp$spatial_idx <- seq_len(nrow(sp$adjacency))
  theta <- .laplace_field_theta(sp)
  if (is.null(theta)) return(b)
  b$prior <- .laplace_fixed_block(sp, theta)
  b$spatial <- NULL
  b
}

# Row maps are stacked in the same order as y. Group numbers and latent
# precision coordinates refer to one common latent vector across all draws.
.em_mc_stack_maps <- function(parts, sizes) {
  out <- parts[[1L]]
  missing <- vapply(parts, is.null, TRUE)
  if (all(missing)) return(NULL)
  if (any(missing)) stop("Every MCEM draw must share one latent layout.")
  if (isTRUE(out$type %in% c("nngp", "gp", "icar", "bym2", "car_proper")) &&
      is.null(out$spatial_idx) && is.null(out$projector)) {
    parts <- Map(function(p, n) { p$spatial_idx <- seq_len(n); p }, parts, sizes)
  }
  if (identical(out$type, "tgmrf") && is.null(out$obs_idx)) {
    parts <- Map(function(p, n) { p$obs_idx <- seq_len(n); p }, parts, sizes)
  }
  maps <- c("idx", "Z", "obs_idx", "spatial_idx", "temporal_idx", "phi_basis",
            "projector", "svc_weight", "field_weight")
  rows <- maps
  if (!is.null(out$A_p)) {
    mats <- Map(function(p, n) Matrix::sparseMatrix(
      i = p$A_i, p = p$A_p, x = p$A_x, index1 = FALSE,
      dims = c(n, length(p$A_p) - 1L)), parts, sizes)
    A <- do.call(rbind, mats)
    if (!is.null(out$A)) out$A <- A
    out$A_x <- A@x
    out$A_p <- A@p
    out$A_i <- A@i
    out$n_obs <- sum(sizes)
    rows <- c(rows, "A", "A_i", "A_p", "A_x", "n_obs")
  }
  shared <- function(p) p[setdiff(names(p), rows)]
  if (!all(vapply(parts, function(p) identical(shared(p), shared(parts[[1L]])), TRUE)))
    stop("Every MCEM draw must share one latent layout and prior.")
  bind <- function(x) {
    if (all(vapply(x, is.null, TRUE))) return(NULL)
    if (any(vapply(x, is.null, TRUE))) stop("Inconsistent MCEM observation maps.")
    if (is.list(x[[1L]])) {
      if (length(unique(lengths(x))) != 1L) stop("Inconsistent MCEM field counts.")
      return(lapply(seq_along(x[[1L]]), function(i) bind(lapply(x, `[[`, i))))
    }
    if (is.null(dim(x[[1L]]))) do.call(c, x) else do.call(rbind, x)
  }
  for (nm in maps) out[[nm]] <- bind(lapply(parts, `[[`, nm))
  out
}

.em_mc_stack <- function(parts) {
  b <- parts[[1L]]
  sizes <- vapply(parts, function(x) length(x$y), 0L)
  for (key in c("family", "phi", "beta_prior", "control")) {
    if (!all(vapply(parts, function(x) identical(x[[key]], b[[key]]), TRUE)))
      stop("Draw-specific ", key, " requires an averaged m_step_stack block.")
  }
  if (any(vapply(parts, function(x) !is.null(x$likelihood), TRUE)))
    stop("Supply m_step_stack to build the likelihood on all MCEM rows.")
  collect <- function(key, default) unlist(Map(function(x, n)
    x[[key]] %||% rep(default, n), parts, sizes), use.names = FALSE)
  b$X <- do.call(rbind, lapply(parts, `[[`, "X"))
  b$y <- collect("y", NA_real_)
  b$n_trials <- collect("n_trials", 1L)
  b$offset <- collect("offset", 0)
  b$weights <- collect("weights", 1) / length(parts)
  stack_terms <- function(terms) {
    if (length(unique(lengths(terms))) != 1L) stop("Inconsistent MCEM latent layout.")
    lapply(seq_along(terms[[1L]]), function(i)
      .em_mc_stack_maps(lapply(terms, `[[`, i), sizes))
  }
  b$re_list <- stack_terms(lapply(parts, `[[`, "re_list"))
  b$spatial <- .em_mc_stack_maps(lapply(parts, `[[`, "spatial"), sizes)
  if (any(vapply(parts, function(x) !is.null(x$prior), TRUE))) {
    pr <- stack_terms(lapply(parts, function(x)
      if (is.null(x$prior$type)) x$prior else list(x$prior)))
    b$prior <- if (length(pr) == 1L) pr[[1L]] else pr
  }
  b
}

.em_mc_maximize <- function(b) {
  f <- .fit_em_block(b, n_threads = 1L)
  .attach_beta_se(f, ncol(b$X))[c("mode", "beta", "se")]
}


# One MCEM step read against its Monte Carlo error. `mcse_j` is the standard
# error of a proxy from the individual complete-data fits. The step is
# swamped when the previous estimate lies inside the 1 - alpha ellipsoid of
# the update (Booth & Hobert 1999); `delta` is the step in units of each
# coefficient's conditional SE (their SE-scaled stopping rule).
.em_mc_step <- function(prev_mean, pooled, n_mc, alpha) {
  mean <- unlist(lapply(pooled, `[[`, "mean"), use.names = FALSE)
  se   <- unlist(lapply(pooled, `[[`, "se"), use.names = FALSE)
  vb   <- unlist(lapply(pooled, `[[`, "V_between"), use.names = FALSE)
  mcse <- sqrt(vb / n_mc)
  mcse_rel <- suppressWarnings(max(mcse / se, na.rm = TRUE))
  if (!is.finite(mcse_rel)) mcse_rel <- NA_real_
  if (!length(prev_mean) || length(prev_mean) != length(mean)) {
    return(list(mean = mean, delta = Inf, mcse = mcse_rel, swamped = NA))
  }
  d <- mean - prev_mean
  delta <- max(abs(d) / se)
  if (!is.finite(delta)) delta <- Inf
  # A coordinate with no Monte Carlo spread contributes nothing when it did
  # not move and makes the step unmistakable when it did.
  z2 <- ifelse(mcse > 0, d^2 / mcse^2, ifelse(d == 0, 0, Inf))
  swamped <- sum(z2) < stats::qchisq(1 - alpha, df = length(d))
  list(mean = mean, delta = delta, mcse = mcse_rel, swamped = swamped)
}
