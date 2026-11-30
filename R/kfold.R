# kfold.R
# ------------------------------------------------------------------------------
# Refit-based K-fold cross-validation: the exact (refit) counterpart to the
# importance-sampling PSIS-LOO in tulpa_criteria(). When the outer Pareto k-hat
# gate flags PSIS-LOO as unreliable, K-fold recomputes the held-out predictive
# density by actually refitting on each training partition. The model is refit
# through its stored call (tulpa()'s `$call`), so only fixed-effect / GLMM fits
# are supported -- subsetting the observations would break a spatial / temporal
# field's structure, so those are rejected loudly.
# ------------------------------------------------------------------------------

#' K-fold cross-validation for a tulpa fit
#'
#' @description
#' Splits the data into `K` folds, refits the model on each `K - 1` training
#' partition (via the fit's stored `tulpa()` call), and accumulates the held-out
#' fold's pointwise log predictive density
#' \eqn{\log \frac{1}{S}\sum_s p(y_i \mid \eta_i^{(s)})} over the training
#' posterior draws. The summed `elpd_kfold` is directly comparable to the
#' `elpd_loo` from [tulpa_criteria()] -- the refit counterpart to the
#' PSIS-LOO approximation, for when the Pareto k-hat gate flags LOO as
#' unreliable.
#'
#' Fixed-effect and GLMM fits only, including multinomial and ordinal regressions.
#' Subsetting the observations breaks spatial, temporal and other latent fields,
#' so those fits are rejected (use PSIS-LOO via
#' [tulpa_criteria()]). A held-out row of a random-effect group the training
#' rows saw is scored at that group's effect, and one of a group they did not
#' see integrates a new effect over the term's covariance, as
#' [posterior_predict()] does at new data. The held-out density is the
#' training refit's own response process, at the dispersion each draw was taken
#' at, and a `y | cens(lower, upper)` / `y | trunc(lb, ub)` response is scored
#' through each held-out row's bounds. An observation weight raises that
#' row's likelihood to its weight before averaging over the posterior draws.
#' Response expressions and bounds must evaluate to the same values after
#' subsetting the training rows.
#'
#' @param object A `tulpa_fit` fitted through [tulpa()] (must carry `$call`).
#' @param data The data frame the model was fit to.
#' @param K Number of folds (default 10).
#' @param folds Optional integer vector of fold ids, length `nrow(data)`; a
#'   random balanced partition is drawn when `NULL`.
#' @param n_trials Optional binomial denominators (length `nrow(data)`);
#'   defaults to the trials stored on the fit, else 1 (Bernoulli). Each fold's
#'   refit receives the training rows' trials, and the held-out density is
#'   scored at the test rows' trials.
#' @param seed Optional seed for the random partition.
#'
#' @return A list with `elpd_kfold` (summed held-out elpd), `se_elpd_kfold` (its
#'   standard error), `pointwise` (per-observation held-out elpd), `folds`, and
#'   `K`.
#'
#' @seealso [tulpa_criteria()] for PSIS-LOO / WAIC on a single fit.
#' @examples
#' \donttest{
#' set.seed(1)
#' d <- data.frame(x = rnorm(120))
#' d$y <- rpois(120, exp(0.4 + 0.6 * d$x))
#' fit <- tulpa(y ~ x, data = d, family = "poisson", mode = "laplace")
#' cv  <- tulpa_kfold(fit, data = d, K = 5, seed = 1)
#' cv$elpd_kfold
#' }
#' @export
tulpa_kfold <- function(object, data, K = 10L, folds = NULL,
                        n_trials = NULL, seed = NULL) {
  su <- .cv_refit_setup(object, data, n_trials, "Refit-based K-fold")
  n <- su$n

  .seed_scoped(seed)
  if (is.null(folds)) {
    K <- .check_count(K, "K")
    if (K < 2L || K > n) stop("`K` must be between 2 and nrow(data).", call. = FALSE)
    folds <- sample(rep(seq_len(K), length.out = n))
  } else {
    if (length(folds) != n) {
      stop("`folds` must have length nrow(data) (", n, ").", call. = FALSE)
    }
    if (!is.numeric(folds) || any(!is.finite(folds)) ||
        any(folds != trunc(folds)) || length(unique(folds)) < 2L) {
      stop("`folds` must contain at least two distinct integer fold IDs and no NA.",
           call. = FALSE)
    }
  }
  fold_ids <- sort(unique(folds))
  K <- length(fold_ids)

  refit_env <- parent.frame()
  pointwise <- rep(NA_real_, n)

  for (k in fold_ids) {
    test  <- which(folds == k)
    train <- which(folds != k)
    fit_k <- .cv_refit(su, train, refit_env, paste0("K-fold refit on fold ", k))
    pointwise[test] <- .cv_heldout_lpd(fit_k, su, test, paste0("Fold ", k))
  }

  elpd <- sum(pointwise)
  se   <- sqrt(n * stats::var(pointwise))
  list(elpd_kfold = elpd, se_elpd_kfold = se,
       pointwise = pointwise, folds = folds, K = K)
}

# The refit contract both resampling verbs share. A refit-based estimator needs
# a fit it can rebuild (a recorded call and formula) whose observations are
# exchangeable, so a spatial or temporal field -- whose structure a row subset
# would break -- is refused up front. `what` names the calling verb in that
# message; everything else is identical between them.
#
# Returns the pieces the caller works from: the stored call, the coerced data
# and its row count, the family, the response evaluated on `data`, the
# resolved trial counts, and for a `y | cens()` / `y | trunc()` response the
# bounds evaluated on `data` (NULL otherwise). A bounded response is the value
# its kernel reads (`y_kernel`), the one the fit itself was scored at.
.cv_refit_setup <- function(object, data, n_trials, what) {
  if (!inherits(object, "tulpa_fit")) {
    stop("`object` must be a tulpa_fit.", call. = FALSE)
  }
  if (!is.null(object$spatial) || !is.null(object$temporal) ||
      !is.null(object$temporal_field) || length(.field_latent_terms(object))) {
    stop(what, " is not supported for spatial / temporal-field or other latent-field fits: ",
         "subsetting the observations breaks the field structure. Use ",
         "tulpa_criteria() (PSIS-LOO) for those.", call. = FALSE)
  }
  if (is.null(object$call)) {
    stop("`object` carries no `$call` to refit from; fit through tulpa().",
         call. = FALSE)
  }
  if (is.null(object$formula)) {
    stop("`object` carries no `$formula`; cannot recover the response.",
         call. = FALSE)
  }

  data <- as.data.frame(data)
  n    <- nrow(data)
  parsed <- tulpa_parse_formula(object$formula)
  bundle <- tulpa_build_model_data(parsed, data)
  y <- bundle$y
  pair_trials <- bundle$n_trials
  n_trials <- .resolve_pair_trials(object$family, pair_trials, n_trials)
  if (length(y) != n) {
    stop("The response evaluated on `data` has length ", length(y),
         " but `data` has ", n, " rows.", call. = FALSE)
  }
  # Stored draws, weights and trial counts are indexed by training row.
  # Check the data before mixing any of those records with a refit.
  X <- object[["model_matrix"]]
  same_design <- function(x, z) {
    identical(dim(x), dim(z)) && identical(colnames(x), colnames(z)) &&
      .cv_same_response(x, z)
  }
  stored_y <- object[["y"]]
  bounds <- bundle$response_bounds
  prior_bounds <- object[["response_bounds"]]
  trials <- .cv_trials(object, n_trials, n)
  if (is.numeric(stored_y) || is.factor(stored_y)) {
    zi <- .zi_design(object$ziformula, data, n)
    stored_re <- object[["re_design"]]
    same_re <- function(i) {
      term <- stored_re[[i]]
      rebuilt <- bundle$re_terms[[i]]
      identical(term$levels[term$group_idx], rebuilt$levels[rebuilt$group_idx]) &&
        same_design(term$slope_matrix, rebuilt$slope_matrix)
    }
    rebuilt_X <- bundle$X
    if (inherits(object, "tulpa_ordinal")) {
      rebuilt_X <- rebuilt_X[, colnames(rebuilt_X) != "(Intercept)", drop = FALSE]
    } else if (!is.null(X) && ncol(rebuilt_X) != ncol(X)) {
      rebuilt_X <- .drop_aliased_fixed(rebuilt_X)
    }
    if ((!is.null(X) && !same_design(X, rebuilt_X)) ||
        !.cv_same_response(object$offset %||% rep(0, n), bundle$offset %||% rep(0, n)) ||
        !same_design(object$zi_model_matrix, zi) ||
        (!is.null(stored_re) && (length(stored_re) != length(bundle$re_terms) ||
         !all(vapply(seq_along(stored_re), same_re, logical(1)))))) {
      stop(what, " needs the original predictors in training row order.",
           call. = FALSE)
    }
  }
  if ((!is.null(X) && !is.null(rownames(X)) &&
       !identical(rownames(X), rownames(bundle$X))) ||
      (!is.null(stored_y) && !.cv_same_response(stored_y, y)) ||
      !.cv_same_bounds(prior_bounds, bounds)) {
    stop(what, " needs the original observations in training row order.",
         call. = FALSE)
  }
  if (!is.null(pair_trials) && !is.null(object$n_trials) &&
      !.cv_same_response(trials, rep_len(object$n_trials, n))) {
    stop(what, " needs the original trial counts in training row order.",
         call. = FALSE)
  }
  if (!is.null(bounds)) y <- bounds$y_kernel

  # Refit the fitted formula and response process even if a symbol in the
  # original call has been reassigned since fitting.
  cl <- object$call
  cl$formula <- object$formula
  cl$family <- if (is.null(bounds)) object$family else "gaussian"
  cl$ziformula <- object$ziformula
  if (inherits(object, "tulpa_multinomial")) cl$baseline <- object$baseline
  list(cl = cl, data = data, n = n, y = y, bounds = bounds, weights = object$obs_weights,
       nt = trials, pair = !is.null(pair_trials),
       reads_trials = .family_reads_trials(object$family))
}

.cv_same_response <- function(x, y) {
  if (is.factor(x) || is.character(x) || is.factor(y) || is.character(y)) {
    return(identical(as.character(x), as.character(y)))
  }
  identical(as.numeric(x), as.numeric(y))
}

.cv_same_bounds <- function(x, y) {
  identical(x$kind, y$kind) &&
    .cv_same_response(x$lower, y$lower) && .cv_same_response(x$upper, y$upper)
}

# Resolve the full-data trial counts for a refit-CV verb: the caller's
# `n_trials`, else the trials stored on the fit, else 1 (Bernoulli).
.cv_trials <- function(object, n_trials, n) {
  nt <- if (!is.null(n_trials)) .normalize_n_trials(object$family, n_trials, n)
        else if (!is.null(object$n_trials)) as.integer(object$n_trials)
        else rep(1L, n)
  if (length(nt) == 1L) nt <- rep(nt, n)
  if (length(nt) != n) {
    stop("`n_trials` must have length nrow(data) (", n, "); got ",
         length(nt), ".", call. = FALSE)
  }
  nt
}

# Refit the stored tulpa() call on a row subset of `data`. The training rows'
# trial counts and observation weights are injected as literals so a stored
# `n_trials = <expr>` / `weights = <expr>` argument (which would evaluate to
# the full-length vector) cannot misalign against the subset data.
#
# Whether to inject trials is decided from the FAMILY (`.family_reads_trials()`), not
# from whether the fit carries a `$n_trials` field: every fit carries one since
# gcol33/tulpa#781, so reading the field injected an `n_trials =` argument into
# a poisson / gaussian refit, which tulpa() refuses (gcol33/tulpa#837). For a
# binomial family the resolved counts default to 1 where the call supplied
# none, so injecting them unconditionally restates what the call already meant.
# A cbind response carries its own denominators when the refit reads the formula.
.cv_refit <- function(su, train, env, label) {
  cl <- su$cl
  cl$data <- su$data[train, , drop = FALSE]
  if (su$reads_trials && !su$pair) cl$n_trials <- su$nt[train]
  if (!is.null(su$weights)) cl$weights <- su$weights[train]
  fit <- tryCatch(eval(cl, envir = env),
                  error = function(e) {
                    stop(label, " failed: ", conditionMessage(e), ". The stored ",
                         "call's arguments must be resolvable in the calling scope.",
                         call. = FALSE)
                  })
  bounds <- fit$response_bounds
  y <- bounds$y_kernel %||% fit$y
  nt <- rep_len(fit$n_trials %||% 1L, length(train))
  if (!.cv_same_response(y, su$y[train]) ||
      !.cv_same_bounds(bounds, .cv_subset_bounds(su$bounds, train)) ||
      (su$reads_trials && !.cv_same_response(nt, su$nt[train]))) {
    stop(label, ": response values, trial counts or bounds changed after subsetting ",
         "the training rows. Supply row-wise values in the data.", call. = FALSE)
  }
  fit
}

.cv_subset_bounds <- function(bounds, rows) {
  if (is.null(bounds)) return(NULL)
  list(kind = bounds$kind, lower = bounds$lower[rows], upper = bounds$upper[rows])
}

# Exact held-out log predictive density log 1/S sum_s p(y_i | eta_i^(s)) at
# the rows `test`, over the training refit's posterior draws of the linear
# predictor there (`.tulpa_eta_draws()`): the fixed effects and, for a
# random-effect term, the effect of a group the training rows saw drawn with
# them, and the effect of a group they did not see drawn from the term's
# covariance. The draws are pinned, so a fold scores the same on every call.
#
# The response process is the training refit's own: its family, and the
# dispersion each draw was taken at (`.tulpa_phi_draws()`, the cell's value
# where the refit integrated a dispersion axis), so nothing estimated on the
# held-out rows enters their score. A bounded response is read through each
# held-out row's own bounds.
.cv_heldout_lpd <- function(fit_k, su, test, label) {
  .seed_scoped(.DIAGNOSTIC_SEED$criteria)
  ll <- tryCatch(
    .cv_heldout_loglik(fit_k, su, test),
    error = function(e) stop(label, ": ", conditionMessage(e), call. = FALSE))
  apply(ll, 2L, logmeanexp)
}

.cv_heldout_loglik <- function(fit_k, su, test) {
  newdata <- su$data[test, , drop = FALSE]
  y <- su$y[test]
  if (inherits(fit_k, "tulpa_categorical")) {
    X <- .categorical_design(fit_k, newdata)
    return(.categorical_loglik(fit_k, fit_k$draws, X, y))
  }
  eta <- .tulpa_eta_draws(fit_k, newdata = newdata)
  logit_zi <- attr(eta, "logit_zi")
  proc <- .tulpa_response_process(fit_k, "held-out log predictive density")
  phi  <- .tulpa_phi_draws(fit_k, proc, attr(eta, "cells"), nrow(eta),
                          rows = attr(eta, "draw_rows"))
  proc$bounds <- .cv_subset_bounds(su$bounds, test)
  proc$n_trials <- su$nt[test]
  proc$obs_weights <- su$weights[test]
  .response_loglik_matrix(eta, logit_zi, y, proc, phi)
}

#' Selective refit of high-Pareto-k observations (reloo)
#'
#' @description
#' PSIS-LOO with refits where the importance sampling is unreliable:
#' observations whose Pareto k-hat exceeds `k_threshold` are re-scored by
#' refitting the model without that observation (through the fit's stored
#' [tulpa()] call, as in [tulpa_kfold()]) and estimating the held-out
#' log predictive density from that fit's posterior draws. The refit retains
#' its backend's inference target and approximation error. All other observations keep their PSIS-LOO value,
#' so the cost is one refit per flagged observation rather than per fold.
#'
#' The same restrictions as [tulpa_kfold()] apply. Refit CV supports fixed-effect
#' and GLMM fits, including ordinal and multinomial regressions. A held-out row is
#' scored at its group's effect as there.
#'
#' @param object A `tulpa_fit` fitted through [tulpa()] (must carry `$call`).
#' @param data The data frame the model was fit to.
#' @param k_threshold Pareto k-hat above which an observation is refit
#'   (default 0.7, the standard PSIS reliability gate).
#' @param n_trials Optional binomial denominators (length `nrow(data)`);
#'   must match the original fit's trials so the refits and baseline score
#'   the same observations. Defaults to the stored trials, else 1.
#' @param ndraws Number of posterior draws used for the PSIS-LOO baseline
#'   (defaults to all stored draws, or 400 on the draw-free Laplace tier).
#'
#' @return A list with `elpd_loo` (corrected), `se_elpd_loo`, `looic`,
#'   `pointwise` (per-observation elpd, recomputed at the refit observations),
#'   `reloo_idx` (indices refit), `pareto_k` (the original k-hat values), and
#'   `k_threshold`.
#'
#' @seealso [tulpa_kfold()] for the full refit-CV; [tulpa_criteria()] for
#'   PSIS-LOO / WAIC without refits.
#' @examples
#' \donttest{
#' set.seed(1)
#' d <- data.frame(x = rnorm(120))
#' d$y <- rpois(120, exp(0.4 + 0.6 * d$x))
#' fit <- tulpa(y ~ x, data = d, family = "poisson", mode = "laplace")
#' rl  <- tulpa_reloo(fit, data = d)
#' rl$elpd_loo
#' }
#' @export
tulpa_reloo <- function(object, data, k_threshold = .nl_diag("k_usable"),
                        n_trials = NULL, ndraws = NULL) {
  if (!is.numeric(k_threshold) || length(k_threshold) != 1L || is.na(k_threshold)) {
    stop("`k_threshold` must be one numeric value.", call. = FALSE)
  }
  su <- .cv_refit_setup(object, data, n_trials, "reloo")
  n <- su$n
  if (!is.null(object$n_trials) &&
      !.cv_same_response(su$nt, rep_len(object$n_trials, n))) {
    stop("reloo needs the original trial counts for its PSIS-LOO baseline.",
         call. = FALSE)
  }

  # PSIS-LOO baseline from the fit's own pointwise log-likelihood.
  ll  <- .tulpa_pointwise_loglik(object, ndraws = ndraws,
                                 caller = "tulpa_reloo()")
  if (ncol(ll) != n) {
    stop("reloo needs one row of data per pointwise likelihood contribution.",
         call. = FALSE)
  }
  cr  <- tulpa_criteria(ll, criteria = "loo", pointwise = TRUE)
  pointwise <- cr$pointwise$elpd_loo
  pareto_k  <- cr$pointwise$pareto_k

  flagged <- which(pareto_k > k_threshold)
  refit_env <- parent.frame()
  for (i in flagged) {
    fit_i <- .cv_refit(su, setdiff(seq_len(n), i), refit_env,
                       paste0("reloo refit without observation ", i))
    pointwise[i] <- .cv_heldout_lpd(fit_i, su, i, paste0("Observation ", i))
  }

  elpd <- sum(pointwise)
  se   <- sqrt(n * stats::var(pointwise))
  list(elpd_loo = elpd, se_elpd_loo = se, looic = -2 * elpd,
       pointwise = pointwise, reloo_idx = flagged, pareto_k = pareto_k,
       k_threshold = k_threshold)
}
