# ============================================================================
# Generic spatial/temporal diagnostics and model comparison
# These operate on residuals or fit objects -- not model-specific.
# ============================================================================

# Assign default model<N> names to an unnamed / partially-named `list(...)`.
.name_models <- function(models) {
  if (!length(models)) stop("Supply at least one fitted model.", call. = FALSE)
  nm <- names(models)
  auto <- paste0("model", seq_along(models))
  names(models) <- if (is.null(nm)) auto else ifelse(nzchar(nm), nm, auto)
  if (anyDuplicated(names(models))) {
    stop("Supply unique model names for comparison or averaging.", call. = FALSE)
  }
  # A non-fit in `...` is almost always a mistyped option (e.g. passing
  # `criterion =` to model_average(), whose option is `weights =`); reject it
  # loudly rather than weight a character string as a candidate model.
  for (k in seq_along(models)) {
    if (is.atomic(models[[k]])) {
      stop(sprintf(paste0("Argument `%s` is not a fitted model. Model-",
                          "comparison options are named parameters (e.g. ",
                          "`criterion` / `weights`), not `...` entries."),
                   names(models)[k]), call. = FALSE)
    }
  }
  models
}

# A fit's [n_draws x n_obs] pointwise log-likelihood, or NULL when it carries
# none (a deterministic / point fit). Dispatches through pointwise_loglik()
# so a model package's own method (e.g. tobs_fit) is reached, not just the
# engine's tulpa_fit layout.
.compare_fit_loglik <- function(fit) {
  withCallingHandlers(
    tryCatch(pointwise_loglik(fit), error = function(e) NULL),
    tulpa_unconverged_criterion = function(w) invokeRestart("muffleWarning"))
}

# Compare the observation counts and row metadata that each scored fit provides.
.check_comparison_rows <- function(models, n = rep(NA_integer_, length(models))) {
  same <- function(values) {
    values <- Filter(Negate(is.null), values)
    length(values) < 2L || all(vapply(values[-1L], identical, logical(1), values[[1L]]))
  }
  if (length(models) < 2L) return(invisible(NULL))
  # Direct joint fits keep the response and its observation weights on each
  # arm. The formula door exposes one observed response, also for a ZI model.
  arms <- lapply(models, function(f) {
    if (inherits(f, "tulpa_nested_laplace_joint") && is.null(f$formula) &&
        length(f$responses)) {
      return(lapply(f$responses, function(a) list(
        y = a$y, model_matrix = a$X, n_trials = a$n_trials,
        obs_weights = a$weights, response_bounds = .joint_arm_bounds(a),
        beta_y = a$beta_y)))
    }
    list(f)
  })
  if (length(unique(lengths(arms))) > 1L) {
    stop("All models must score the same response arms.", call. = FALSE)
  }
  if (length(arms[[1L]]) > 1L) {
    if (!same(lapply(arms, names))) stop("Response arm names and order must match.", call. = FALSE)
    for (j in seq_along(arms[[1L]])) .check_comparison_rows(lapply(arms, `[[`, j))
    return(invisible(NULL))
  }
  models <- lapply(arms, `[[`, 1L)
  missing_n <- is.na(n)
  if (any(missing_n)) {
    n[missing_n] <- vapply(models[missing_n], function(f) {
      f[["N"]] %||% NROW(f[["y"]] %||% f[["model_matrix"]])
    }, numeric(1))
  }
  known_n <- unique(n[is.finite(n) & n > 0])
  censored <- any(vapply(models, function(f) identical(f$response_bounds$kind, "cens"),
                         logical(1)))
  response <- lapply(models, function(f) {
    y <- f[["y"]]
    if (is.factor(y) || is.character(y)) return(as.character(y))
    if (!is.numeric(y) && !is.logical(y)) return(NULL)
    if (censored) {
      bounds <- f$response_bounds
      if (!identical(bounds$kind, "cens")) return(cbind(as.numeric(y), as.numeric(y)))
      intervals <- cbind(as.numeric(bounds$lower), as.numeric(bounds$upper))
      intervals[is.na(bounds$y_kernel %||% y), ] <- NA_real_
      return(intervals)
    }
    as.numeric(y)
  })
  truncation <- lapply(models, function(f) {
    bounds <- f$response_bounds
    if (identical(bounds$kind, "trunc"))
      cbind(as.numeric(bounds$lower), as.numeric(bounds$upper))
  })
  matching_counts <- function(field) {
    same(lapply(models, function(f) {
      v <- as.numeric(f[[field]] %||% 1)
      if (length(v) == 1L && length(known_n) == 1L) rep(v, known_n) else v
    }))
  }
  if (length(known_n) > 1L ||
      !same(lapply(models, function(f) rownames(f[["model_matrix"]]))) ||
      !same(response) || !same(truncation) || !same(lapply(models, `[[`, "beta_y")) ||
      !matching_counts("n_trials") || !matching_counts("obs_weights")) {
    stop("All models must be fitted to the same observations in the same order ",
         "with matching trials and observation weights.", call. = FALSE)
  }
  invisible(NULL)
}

# Per-model criterion summary (elpd, its SE, the effective number of parameters,
# and the pointwise elpd vector for SE-of-difference / stacking). Computed
# natively from the pointwise log-likelihood via tulpa_criteria() + tulpa_psis();
# falls back to a model-supplied WAIC (fit$waic_fn) when there are no pointwise
# draws, and to all-NA when neither is available -- so the comparison degrades
# gracefully to one row per model rather than erroring.
.model_criterion <- function(fit, criterion) {
  na <- list(elpd = NA_real_, se_elpd = NA_real_, p_eff = NA_real_,
             elpd_pw = NULL)
  ll <- .compare_fit_loglik(fit)
  if (!is.null(ll)) {
    cr <- tulpa_criteria(ll, criteria = criterion, pointwise = TRUE)
    if (criterion == "loo")
      return(list(elpd = cr$elpd_loo, se_elpd = cr$se_elpd_loo,
                  p_eff = cr$p_loo, elpd_pw = cr$pointwise$elpd_loo))
    return(list(elpd = cr$elpd_waic, se_elpd = cr$se_elpd_waic,
                p_eff = cr$p_waic, elpd_pw = cr$pointwise$elpd_waic))
  }
  if (criterion == "waic" && !is.null(fit$waic_fn)) {
    w <- tryCatch(fit$waic_fn(fit), error = function(e) NULL)
    if (!is.null(w))
      return(list(elpd = -0.5 * w$waic, se_elpd = NA_real_,
                  p_eff = w$p_waic %||% NA_real_, elpd_pw = NULL))
  }
  na
}

#' Compare models by information criteria
#'
#' @description
#' Rank fitted models best-first by an information criterion. `"waic"` and
#' `"loo"` use the native pointwise log-likelihood layer ([tulpa_criteria()] /
#' [tulpa_psis()]) -- WAIC and PSIS-LOO respectively, computed from each fit's
#' `[n_draws x n_obs]` pointwise log-likelihood (`fit$draws$log_lik`), with no
#' `loo` package dependency. `"loglik"` returns the (integrated) joint
#' log-likelihood with the parameter count. A fit carrying no pointwise
#' log-likelihood (a deterministic / point approximation) yields `NA` criterion
#' columns rather than an error, so the table always has one row per model.
#'
#' `"wbic"` ranks by [wbic()], an estimate of each fit's negative log evidence,
#' and needs every fit to carry its tempered draws (`mode = "smc"`,
#' `control = list(wbic = TRUE)`); a fit without them gets an `NA` row.
#'
#' An evidence (`"wbic"`, and `"loglik"` wherever [logLik()] reports a log
#' marginal likelihood) integrates the likelihood against the prior, so it
#' moves with the prior's width in a way the posterior hardly does: widening a
#' prior SD by a factor `c` on a parameter the data pin down lowers the log
#' evidence by about `log(c)` per parameter. Two model types fitted under
#' different default priors are therefore compared with their priors, not only
#' their likelihoods. An ordinal fit, for instance, puts a `N(0, 10^2)` ridge
#' on its cutpoint parameters (the first cutpoint and the log gaps,
#' `cut_prior_sd` of [tulpa_ordinal()]) where a multinomial fit's class
#' intercepts carry the fixed-effect `N(0, 2.5^2)`, so part of the evidence gap
#' between the two is the gap between those priors. Set the priors to
#' statements you would defend for both models before ranking by evidence, or
#' rank by `"waic"` / `"loo"`, which read the posterior predictive and depend
#' on the prior only through the posterior.
#'
#' @param ... Named `tulpa_fit` objects fitted to the same observations in the
#'   same order, with matching trial counts and observation weights.
#' @param criterion `"waic"` (default), `"loo"`, `"wbic"`, or `"loglik"`.
#' @return A data frame. For `"wbic"` (ranked best-first): `model`, `wbic`,
#'   `delta` (WBIC gap to the best model, >= 0), and `weight`
#'   (`exp(-delta)` normalized: the posterior model probability under equal
#'   prior model weights, with each log evidence read off its WBIC).
#'   For `"loglik"`: `model`, `n_params`, `logLik`,
#'   `quantity` and `conditioned_on` (which log-scale quantity [logLik()]
#'   reports, and the hyperparameters it holds fixed; fits that disagree on
#'   either are refused rather than ranked). For
#' `"waic"` / `"loo"` (ranked best-first): `model`, `elpd`, `se_elpd`,
#' `p_eff`, `ic` (`-2 * elpd`), `delta` (elpd gap to the best model),
#' `se_diff` (SE of that pointwise elpd difference), and `weight` (the
#' Akaike-style weight on the criterion).
#' @seealso [model_average()] for model-averaged predictions, [tulpa_criteria()]
#' and [tulpa_psis()] for the native criteria layer.
#' @examples
#' \donttest{
#' set.seed(1)
#' df <- data.frame(x = rnorm(120))
#' df$y <- rpois(120, exp(0.4 + 0.5 * df$x))
#' f1 <- tulpa(y ~ x, data = df, family = "poisson")
#' f2 <- tulpa(y ~ 1, data = df, family = "poisson")
#' compare_models(full = f1, null = f2, criterion = "waic")
#' }
#' @export
compare_models <- function(..., criterion = c("waic", "loo", "wbic", "loglik")) {
  criterion <- match.arg(criterion)
  models <- .name_models(list(...))

  if (criterion == "wbic") {
    w <- vapply(models, function(fit) {
      tryCatch(wbic(fit)$wbic, error = function(e) NA_real_)
    }, numeric(1))
    .check_comparison_rows(models[is.finite(w)])
    ord   <- order(w, na.last = TRUE)
    delta <- w - w[ord[1]]
    rel   <- exp(-delta)
    out <- data.frame(model = names(models), wbic = w, delta = delta,
                      weight = rel / sum(rel, na.rm = TRUE),
                      row.names = NULL, stringsAsFactors = FALSE)
    return(out[ord, , drop = FALSE])
  }

  if (criterion == "loglik") {
    rows <- lapply(names(models), function(nm) {
      fit <- models[[nm]]
      l <- tryCatch(logLik(fit), error = function(e) NULL)
      n_par <- fit$n_params %||% fit$n_fixed %||%
        (if (is.matrix(fit$draws)) ncol(fit$draws) else NA_integer_)
      cond <- if (is.null(l)) character(0) else attr(l, "conditioned_on") %||% character(0)
      data.frame(model = nm, n_params = n_par,
                 logLik = if (is.null(l)) NA_real_ else as.numeric(l),
                 quantity = if (is.null(l)) NA_character_
                            else attr(l, "quantity") %||% NA_character_,
                 conditioned_on = paste(sort(cond), collapse = ", "),
                 stringsAsFactors = FALSE)
    })
    out <- do.call(rbind, rows)
    .check_comparison_rows(models[is.finite(out$logLik)])
    # A mean log posterior, a log evidence and a log marginal likelihood
    # conditional on some hyperparameters are different quantities on different
    # scales, and so are two conditional ones holding different hyperparameters
    # fixed. Ranking them in one table is a model choice made on an artefact of
    # how each was fitted (gcol33/tulpa#712, #723). Refuse rather than order.
    key <- ifelse(is.na(out$quantity), NA_character_,
                  paste0(out$quantity, " | ", out$conditioned_on))
    if (length(unique(key[!is.na(key)])) > 1L) {
      lab <- ifelse(nzchar(out$conditioned_on),
                    sprintf("%s = %s (conditional on %s)", out$model,
                            out$quantity, out$conditioned_on),
                    sprintf("%s = %s", out$model, out$quantity))
      stop("compare_models(criterion = \"loglik\") was given fits reporting ",
           "different quantities under logLik(): ", paste(lab, collapse = ", "),
           ". They are not on one scale. Use criterion = \"waic\" or ",
           "\"loo\", which score the pointwise predictive density on every ",
           "tier.", call. = FALSE)
    }
    return(out)
  }

  per <- lapply(models, .model_criterion, criterion = criterion)
  .predictive_comparison(models, per, criterion)
}

.predictive_comparison <- function(models, per, criterion) {
  unconverged <- names(models)[vapply(models, function(fit) {
    is.list(fit) && is.list(fit[["convergence"]]) &&
      isFALSE(fit[["convergence"]]$ok)
  }, logical(1))]
  if (length(unconverged)) {
    warning(sprintf(paste0(
      "compare_models(): the fits behind %s have not converged. Check their ",
      "convergence diagnostics before interpreting the %s ranking."),
      paste(sprintf("'%s'", unconverged), collapse = ", "), criterion),
      call. = FALSE)
  }

  elpd    <- vapply(per, `[[`, numeric(1), "elpd")
  se_elpd <- vapply(per, `[[`, numeric(1), "se_elpd")
  p_eff   <- vapply(per, `[[`, numeric(1), "p_eff")
  elpd_pw <- lapply(per, `[[`, "elpd_pw")
  scored <- is.finite(elpd)
  comparable <- scored | lengths(elpd_pw) > 0L
  n <- lengths(elpd_pw[comparable])
  n[n == 0L] <- NA_integer_
  .check_comparison_rows(models[comparable], n)

  relative <- elpd
  if (any(scored) && all(lengths(elpd_pw[scored]) > 0L)) {
    # Subtract the common observation scores before summing. A large shared
    # log density can otherwise erase a small, identifiable model difference.
    reference <- elpd_pw[[which(scored)[1L]]]
    relative[scored] <- vapply(elpd_pw[scored], function(x) sum(x - reference),
                               numeric(1))
  }
  ord  <- order(relative, decreasing = TRUE, na.last = TRUE)
  best <- ord[1]
  delta   <- relative - relative[best]
  se_diff <- vapply(seq_along(models), function(k) {
    if (k == best || is.null(elpd_pw[[k]]) || is.null(elpd_pw[[best]]))
      return(NA_real_)
    dd <- elpd_pw[[k]] - elpd_pw[[best]]
    sqrt(length(dd) * stats::var(dd))
  }, numeric(1))
  rel <- exp(delta)                             # delta <= 0 -> Akaike weight on elpd
  weight <- rel / sum(rel, na.rm = TRUE)

  out <- data.frame(model = names(models), elpd = elpd, se_elpd = se_elpd,
                    p_eff = p_eff, ic = -2 * elpd, delta = delta,
                    se_diff = se_diff, weight = weight,
                    row.names = NULL, stringsAsFactors = FALSE)
  out[ord, , drop = FALSE]
}

# Native stacking weights (Yao, Vehtari, Simpson & Gelman 2018): the
# simplex-constrained model combination maximizing the leave-one-out stacked log
# predictive score. Optimize directly in the first K-1 weights. A logit
# parameterization can saturate and strand the optimizer at a simplex vertex.
# `lpd` contains the row-centered pointwise elpd from model_average().
# No `loo` dependency.
.tulpa_stacking_weights <- function(lpd) {
  K <- ncol(lpd)
  if (K == 1L) return(1)
  E <- exp(lpd)
  weights <- function(par) c(par, 1 - sum(par))
  mixture <- function(par) as.numeric(E %*% weights(par))
  gradient <- function(par) {
    score <- as.numeric(crossprod(1 / mixture(par), E)) / nrow(E)
    score[K] - score[-K]
  }
  opt <- stats::constrOptim(rep(1 / K, K - 1L),
    function(par) -mean(log(mixture(par))), gradient,
    ui = rbind(diag(K - 1L), rep(-1, K - 1L)), ci = c(rep(0, K - 1L), -1))
  if (opt$convergence != 0L) stop("Stacking weights failed to converge.", call. = FALSE)
  weights(opt$par)
}

# Native pseudo-BMA / pseudo-BMA+ weights (Yao et al. 2018): a softmax of the
# per-model summed elpd; `bb = TRUE` (pseudo-BMA+) averages that softmax over
# Bayesian-bootstrap (Dirichlet(1)) reweightings of the observations to propagate
# the elpd's sampling uncertainty. The bootstrap draws are pinned to the criteria
# seed and the caller's stream restored, so the weights are a function of the
# fits alone, as every other criteria read is.
.tulpa_pbma_weights <- function(lpd, bb = FALSE, n_boot = 1000L) {
  K <- ncol(lpd); N <- nrow(lpd)
  if (!bb) return(.nl_normalise_weights_safe(colSums(lpd)))
  .seed_scoped(.DIAGNOSTIC_SEED$criteria)
  W <- matrix(0, n_boot, K)
  for (b in seq_len(n_boot)) {
    g <- stats::rexp(N); g <- N * g / sum(g)    # Dirichlet(1,...,1) * N
    W[b, ] <- .nl_normalise_weights_safe(colSums(lpd * g))
  }
  colMeans(W)
}

# Latent block types (lower-case) that classify an UNTAGGED nested-Laplace
# block as a spatial or a temporal field (`.nl_block_roles()`); a block tulpa()
# built for `spatial =` / `temporal =` carries its role instead. `iid` is not
# temporal: it is how a `(1 | g)` term rides the nested path, and reading it as
# one reported a random-intercept SD as `sigma_temporal` (gcol33/tulpa#906).
.SPATIAL_NL_TYPES <- c("icar", "bym2", "car_proper", "gp", "nngp", "hsgp",
                       "spde", "rsr", "rsr_spde")
.TEMPORAL_NL_TYPES <- c("rw1", "rw2", "ar1", "seasonal")

# One row per outer-grid axis of a nested-Laplace fit: the bare hyperparameter
# name, the role of the field it belongs to ("spatial" / "temporal" /
# "other"), that block's type, and its index in the prior list. Multi-block
# grids prefix each axis with its block (`b<k>.<axis>`); a single block's axes
# are bare and belong to it.
.nested_axis_map <- function(object, axes) {
  pr <- object$prior
  blocks <- if (is.null(pr)) list() else if (!is.null(pr$type)) list(pr) else pr
  roles <- .nl_block_roles(pr)
  types <- vapply(blocks, function(b) tolower(b$type %||% ""), character(1))
  bi <- .axis_block(axes)
  bi[is.na(bi) & length(blocks) >= 1L] <- 1L
  ok <- !is.na(bi) & bi >= 1L & bi <= length(blocks)
  out <- data.frame(bare  = .axis_bare(axes),
                    role  = ifelse(ok, roles[pmax(bi, 1L)], "other"),
                    type  = ifelse(ok, types[pmax(bi, 1L)], NA_character_),
                    block = ifelse(ok, bi, NA_integer_),
                    lo = NA_real_, hi = NA_real_,
                    stringsAsFactors = FALSE)
  # A proper-CAR correlation lives on its adjacency's eigenvalue interval, which
  # the block carries.
  for (j in which(ok & out$type == "car_proper" & out$bare == "rho")) {
    rb <- blocks[[out$block[j]]]$rho_bounds
    if (length(rb) == 2L) { out$lo[j] <- min(rb); out$hi[j] <- max(rb) }
  }
  out
}

# Natural-scale -> interpretable-quantity maps for the nested-Laplace grid axes,
# so spatial_range() / temporal_corr() report the SAME quantity + row label at
# Tier 2 (nested grid) as at Tier 1 (sampler draws). Each entry composes the
# sampler's own log/logit -> interpretable transform with exp/expit, evaluated
# on the natural-scale grid axis. The derived quantity is computed PER GRID CELL
# and then weighted-summarized (marginalize the derived quantity, not the raw
# axis). Spatial: tau (precision) -> sigma = 1/sqrt(tau); sigma2 -> sigma =
# sqrt(sigma2); phi_gp (NNGP lengthscale) -> range = 3 * ell (the distance at
# which exp(-d/ell) ~ 0.05); lengthscale (HSGP) -> range = the distance at
# which the kernel the basis approximates falls to correlation 0.05.
# Temporal mirrors the temporal sampler (tau reported as precision, ar1 rho,
# GP sigma / lengthscale).
# Natural-scale maps from a hyperparameter to its interpretable quantity.
# Single-sourced so the nested-grid path (the registries below) and the
# sampler-draw path (the transform_fn closures in spatial_range/temporal_corr)
# cannot drift -- both consume these, differing only in whether they first
# strip a log/logit link.
.hyper_nat <- list(
  range_from_lengthscale = function(v) 3 * v,   # exp(-d/ell) ~ 0.05 at d ~= 3*ell
  # The HSGP / HSGP-SVC basis approximates a Matern 3/2, Matern 5/2 or
  # squared-exponential kernel (src/hsgp_spectral.h), each a different decay
  # from the exponential one range_from_lengthscale() calibrates: the range is
  # where the kernel's own correlation is 0.05.
  range_from_hsgp_lengthscale = function(v, kernel)
    .hsgp_kernel_range_factor(kernel, 0.05) * v,
  sigma_from_var         = function(v) sqrt(v),
  sigma_from_precision   = function(v) 1 / sqrt(v),
  identity               = function(v) v
)

# A continuous-time GP's lengthscale is sampled as a logit onto a declared
# interval, so the draw column is a position in that interval and not the
# lengthscale. These are the engine's own defaults
# (`temporal_gp_phi_prior_lower` / `_upper` and the TVC pair beside them in
# `inst/include/tulpa/model_data.h`), stated for STANDARDIZED times: both GP
# doors lay the interval out as `.gp_phi_bounds()` of the data's spread in the
# units the kernel measures lag in, and send it on the spec.
.GP_PHI_PRIOR_BOUNDS <- c(lower = 0.01, upper = 10)

# The lengthscale support in kernel units, for times whose spread (sd) in those
# units is `spread`. Scaled times (`scale_coords = TRUE`) have spread 1 and get
# the defaults; raw times get the same interval measured in their own spread,
# so the support is one statement about the data whichever units the kernel
# runs in. It used to stay (0.01, 10) in raw units, where a true lengthscale of
# 15 was unreachable (gcol33/tulpa#907).
.gp_phi_bounds <- function(spread = 1) {
  s <- if (is.numeric(spread) && length(spread) == 1L && is.finite(spread) &&
           spread > 0) spread else 1
  .GP_PHI_PRIOR_BOUNDS * s
}

# A lengthscale draw on the natural scale, in the USER's time units: the logit
# mapped onto the spec's own support (kernel units), times the scale the times
# were divided by before they reached the kernel (`time_scale`, 1 when they
# were not). `spec` is the validated temporal_gp() / temporal_tvc() spec.
#' @keywords internal
.gp_phi_from_logit <- function(raw, spec = NULL) {
  lo <- spec$phi_prior_lower %||% .GP_PHI_PRIOR_BOUNDS[["lower"]]
  hi <- spec$phi_prior_upper %||% .GP_PHI_PRIOR_BOUNDS[["upper"]]
  (lo + (hi - lo) / (1 + exp(-raw))) * (spec$time_scale %||% 1)
}
#
# A transformed entry also names the DOMAIN of the quantity it produces, which
# is what a moment-matched interval is formed on when the grid is a quadrature
# design rather than a discretized density (`.nl_summary_quantile`).
# A standard deviation and a range are `positive` whatever
# axis they came from. An identity entry carries no domain of its own and takes
# the AXIS's, from the same registry the outer Pareto-k unconstrains with, so a
# proper-CAR `rho` on the adjacency eigenvalue interval is declined rather than
# guessed.
.SPATIAL_HYPER_TRANSFORM <- list(
  tau         = list(name = "sigma", fn = .hyper_nat$sigma_from_precision,
                     domain = "positive", moment_power = -0.5),
  sigma2      = list(name = "sigma", fn = .hyper_nat$sigma_from_var,
                     domain = "positive"),
  phi_gp      = list(name = "range", fn = .hyper_nat$range_from_lengthscale,
                     domain = "positive"),
  # The `lengthscale` axis is an HSGP field's: the conversion the sampler route
  # applies to the same field's `log_lengthscale_hsgp` draws, at the kernel
  # the fit's basis approximates (`.spatial_hyper_transform()`).
  lengthscale = list(name = "range",
                     fn = function(v) .hyper_nat$range_from_hsgp_lengthscale(
                       v, .HSGP_DEFAULT_KERNEL),
                     domain = "positive"),
  sigma       = list(name = "sigma", fn = .hyper_nat$identity),
  range       = list(name = "range", fn = .hyper_nat$identity),
  rho         = list(name = "rho",   fn = .hyper_nat$identity)
)
.TEMPORAL_HYPER_TRANSFORM <- list(
  tau         = list(name = "precision",      fn = .hyper_nat$identity),
  rho         = list(name = "rho_ar1",        fn = .hyper_nat$identity),
  sigma       = list(name = "sigma_temporal", fn = .hyper_nat$identity),
  lengthscale = list(name = "lengthscale",    fn = .hyper_nat$identity)
)
# A multi-scale temporal field states its priors on each component's SD, and
# both routes report it there: `sigma[<component>]` for every component and
# `rho[short_term]` for an AR1 short-term one, whichever axis (an RW / AR1
# block's precision, an iid block's SD) the nested grid laid.
.MS_TEMPORAL_HYPER_TRANSFORM <- list(
  tau   = list(name = "sigma", fn = .hyper_nat$sigma_from_precision,
               domain = "positive", moment_power = -0.5),
  sigma = list(name = "sigma", fn = .hyper_nat$identity),
  rho   = list(name = "rho",   fn = .hyper_nat$identity)
)

# Weighted per-axis mean / sd / `probs`-quantile summary of a nested-Laplace
# fit's hyperparameter posterior, read from the outer grid + weights. With
# `transform` (an axis-name -> list(name, fn) map) each axis is mapped to its
# interpretable quantity PER CELL before the weighted summary, and the row is
# renamed; axes absent from the map are summarized raw. Two rows reporting the
# same quantity are tagged with their block's name, and with `tag_blocks` every
# row is. NULL when the grid is not retained.
.nested_hyper_summary <- function(object, probs, transform = NULL,
                                  keep_role = NULL, tag_blocks = FALSE) {
  object <- .nl_outer_hyper_view(object)
  tg <- object$theta_grid
  w  <- object$weights
  if (is.null(tg) || is.null(w)) return(NULL)
  w <- w / sum(w)
  if (!is.matrix(tg)) {
    tg <- matrix(tg, ncol = 1L,
                 dimnames = list(NULL, object$theta_names %||% "theta"))
  }
  axes <- colnames(tg) %||% object$theta_names %||%
    paste0("theta", seq_len(ncol(tg)))
  # Map every axis to the field it belongs to, so a mixed / spatiotemporal fit
  # can be restricted to just its spatial (or temporal) axes -- by the block's
  # ROLE, since its type does not say (an s(x) smoother is an rw2 block).
  amap <- .nested_axis_map(object, axes)
  bare_axes <- amap$bare
  keep <- if (is.null(keep_role)) seq_along(axes)
          else which(amap$role %in% keep_role)
  if (length(keep) == 0L) return(NULL)
  blocks <- object$prior
  if (!is.null(blocks$type)) blocks <- list(blocks)
  # The outer integrator decides how a quantile may be read off these weights: a
  # tensor grid's uniform cells discretize the density, a CCD is a moment rule
  # whose node positions carry no mass of their own.
  support <- .nl_node_support(object$integration, object$weight_kind)
  # Supplied whatever the support: a moment rule needs the domain to form its
  # interval at all, and a density read needs it to place its outer cell edges
  # inside the quantity's own support.
  geo <- .joint_axis_geometry(object)
  # The node density on each axis's read coordinate. A derived row's map is a
  # power of a positive axis, whose log is an affine map of the axis's own, so
  # the axis's density serves the derived row too.
  lm_all <- if (length(object$log_marginal) == nrow(tg)) object$log_marginal
  lmd <- .nl_read_log_density(tg, lm_all, object$outer_axis_specs,
                              geo$domain, geo$atom)
  # And the WITHIN-CELL construction the fit's own reported intervals were read
  # with, so a derived-axis summary and `theta_ci_lo` /
  # `theta_ci_hi` on the same fit cannot be built two different ways.
  within <- .nl_within_cell_mode(object$within_cell_requested)
  moment_models <- .hyper_range_models(object)
  rows <- lapply(keep, function(j) {
    v   <- tg[, j]
    tr  <- if (!is.null(transform)) transform[[bare_axes[j]]] else NULL
    nm  <- bare_axes[j]
    dm  <- if (length(geo$domain) < j) NA_character_ else geo$domain[[j]]
    at  <- if (length(geo$atom) < j) NA_real_ else geo$atom[[j]]
    if (!is.null(tr)) {                                 # marginalize derived
      v  <- tr$fn(v)
      nm <- tr$name
      if (!is.null(tr$domain)) dm <- tr$domain
      # A declared point mass is a LEVEL of the axis, so it maps with it -- the
      # same rule the cell values take.
      if (is.finite(at)) at <- tr$fn(at)
    }
    moments <- .nl_wtd_mean_sd(v, w)
    m <- moments$mean
    s <- moments$sd
    # A correlation on a bounded interval other than (0, 1) -- a proper CAR's
    # eigenvalue interval, a spatiotemporal AR1's (-1, 1) -- has no name in the
    # domain vocabulary, so the axis is undeclared and its outer cells were
    # mirrored past the support (q97.5 = 1.04 on an interval ending at 1;
    # gcol33/tulpa#906). Read it on that interval mapped to the unit one, whose
    # domain the partition does honour, and map back.
    lo <- amap$lo[j]; hi <- amap$hi[j]
    dcl_j  <- .nl_axis_declared_levels(tg, j, object$refining_axis)
    rid_j  <- .nl_axis_row_id(tg, j)
    qs <- if (is.finite(lo) && is.finite(hi) && hi > lo &&
              all(v > lo & v < hi)) {
      # Read on the logit of the unit interval, so the axis's density is
      # carried there: onto its natural scale (`unbounded` reads it as it is),
      # then through the logit's own change of coordinate.
      p_u <- (v - lo) / (hi - lo)
      dom_u <- as.list(geo$domain)
      dom_u[[j]] <- "unbounded"
      lmd_u <- .nl_read_log_density(tg, lm_all, object$outer_axis_specs,
                                    dom_u, geo$atom)
      if (!is.null(lmd_u) && axes[j] %in% vapply(object$outer_axis_specs,
            function(s) s$name %||% "", character(1))) {
        lmd_u <- lmd_u + .NL_DOMAIN_TRANSFORM$unit$log_dfrom(stats::qlogis(p_u))
      }
      lo + (hi - lo) * .nl_summary_quantile(p_u, w, probs,
                                            "unit", support, within, NA_real_,
                                            dcl_j, rid_j, lmd_u)
    } else {
      .nl_summary_quantile(v, w, probs, dm, support, within, at, dcl_j, rid_j,
                           lmd)
    }
    # The SD is the one the fit reports for the axis (its estimator and its
    # source), carried to the reported quantity when the row is derived.
    fn <- if (!is.null(tr) && !identical(tr$fn, .hyper_nat$identity)) tr$fn
    sr <- .nl_axis_reported_sd(
      object, axes[j], fn, weighted = s,
      read = if (!is.null(fn)) .nl_read_sd(v, w, dm, support, within, at,
                                           dcl_j, rid_j, lmd))
    if (is.numeric(sr) && length(sr) == 1L && is.finite(sr)) s <- sr
    mm <- .hyper_moment_read(moment_models[[axes[j]]], m, s,
      power = tr$moment_power %||% 1, logarithm = isTRUE(tr$moment_log))
    out <- data.frame(mean = mm$mean, sd = mm$sd, stringsAsFactors = FALSE)
    out[.quantile_colnames(probs)] <- as.list(qs)
    log_moments <- if (!is.null(moment_models[[axes[j]]]) && !isTRUE(tr$moment_log)) {
      z <- log(v); lm <- sum(w * z)
      c(mean = lm, sd = sqrt(sum(w * (z - lm)^2)))
    }
    list(row = out, name = nm, existence = mm$existence, log_moments = log_moments)
  })
  out <- do.call(rbind, lapply(rows, `[[`, "row"))
  # Two fields reporting the same quantity (the per-column blocks of an inline
  # spatial() / temporal() field, each with its own `sigma`) are told apart by
  # the block they came from, not by a positional suffix.
  nms <- vapply(rows, `[[`, character(1), "name")
  dup <- if (tag_blocks) rep(TRUE, length(nms)) else nms %in% nms[duplicated(nms)]
  if (any(dup)) {
    tag <- vapply(keep, function(j) {
      b <- amap$block[j]
      bn <- if (!is.na(b) && length(blocks) >= b) blocks[[b]]$name else NULL
      if (is.character(bn) && length(bn) == 1L) bn
      else if (!is.na(b)) paste0("b", b) else axes[j]
    }, character(1))
    nms[dup] <- paste0(nms[dup], "[", tag[dup], "]")
  }
  rownames(out) <- make.unique(nms)
  .hyper_summary_attributes(out, rows)
}

#' Extract spatial range and variance from a fitted spatial model
#'
#' Summarises the posterior of spatial hyperparameters. For sampler-tier fits
#' this reads the raw hyperparameter draws; for a nested-Laplace spatial fit it
#' summarises the outer hyperparameter grid. Works with ICAR, BYM2, GP (NNGP),
#' CAR, SPDE, and SVC spatial types.
#'
#' A range is reported in the units of the coordinates as supplied, also when
#' the field was fitted on standardized coordinates (`scale_coords = TRUE`,
#' the default of [spatial_gp()] and [spatial_svc()]). A `mode = "laplace"` fit
#' conditions on the field's hyperparameters rather than inferring them, so it
#' carries no posterior for this function to summarise.
#'
#' Physical range moments are determined by the model's prior tail and
#' likelihood limit. A divergent mean or SD is reported as `Inf`.
#' `object$moment_existence` carries the reason. Quantiles remain available;
#' the summary's `log_moments` attribute gives finite log-range means and SDs.
#'
#' @param object A `tulpa_fit` object fitted with a spatial component.
#' @param probs Quantile probabilities for the summary (default 0.025, 0.975).
#' @return A data.frame with rows for each spatial hyperparameter and columns
#'   `mean`, `sd`, and one quantile column per entry of `probs` (named from the
#'   probability, e.g. `q2.5`, `q97.5` for the defaults).
#' @examples
#' \donttest{
#' set.seed(1)
#' S <- 12L
#' adj <- matrix(0, S, S)
#' for (i in 1:(S - 1)) adj[i, i + 1] <- adj[i + 1, i] <- 1
#' d <- data.frame(region = factor(rep(1:S, each = 5)), x = rnorm(S * 5))
#' field <- as.numeric(scale(cumsum(rnorm(S, 0, 0.5))))
#' d$y <- rpois(nrow(d), exp(0.3 + 0.4 * d$x + field[d$region]))
#' fit <- tulpa(y ~ x + spatial(region), data = d, family = "poisson",
#'              spatial = spatial_car(adj, level = "group", group_var = "region"))
#' spatial_range(fit)
#' }
#' @export
spatial_range <- function(object, probs = c(0.025, 0.975)) {
  # The kernel ran on coordinates divided by one common factor; a range is a
  # distance, so it converts back to the user's units by that factor
  # (gcol33/tulpa#907).
  .range_to_data_units(.spatial_range_kernel_units(object, probs),
                       .coord_scale(object$spatial))
}

# Multiply the `range*` rows of a hyperparameter summary by the coordinate
# scale `k`. Every column is a location or scale statistic of a positive
# quantity, so each maps by the same factor.
.range_to_data_units <- function(s, k) {
  if (!is.data.frame(s) || identical(k, 1)) return(s)
  r <- startsWith(rownames(s), "range")
  s[r, ] <- s[r, , drop = FALSE] * k
  lm <- attr(s, "log_moments")
  for (a in rownames(s)[r]) {
    if (!is.null(lm[[a]])) lm[[a]][["mean"]] <- lm[[a]][["mean"]] + log(k)
  }
  attr(s, "log_moments") <- lm
  s
}

# Outer-grid axes that measure a distance on a spatial field's coordinates: the
# GP / NNGP lengthscale, the HSGP lengthscale and a range. Every one is a
# positive length, so standardized coordinates divided it by the same common
# factor the coordinates were divided by.
.SPATIAL_LENGTH_AXES <- c("phi_gp", "lengthscale", "range", "ell")

# Per-axis factor taking an outer-grid axis from the units the kernel measured
# it in to the units of the coordinates as supplied: `.coord_scale()` on a
# spatial length axis of a field fitted on standardized coordinates
# (`scale_coords = TRUE`), 1 on every other axis. The grid itself stays in
# kernel units, which is what the kernels and the predictor re-read it in; the
# reporting doors (`summary()$hyperparameters`, `tulpa_outer_grid()`,
# `tulpa_hyper_draws()`, `spatial_range()`) apply this one factor.
.hyper_axis_data_scale <- function(object, axes) {
  out <- rep(1, length(axes))
  k <- .coord_scale(object$spatial)
  if (identical(k, 1) || !length(axes)) return(out)
  amap <- .nested_axis_map(object, axes)
  out[amap$bare %in% .SPATIAL_LENGTH_AXES & amap$role == "spatial"] <- k
  out
}

# The empty-draws message of spatial_range() / temporal_corr(). A fit that
# carries the field (`what` names it) but no hyperparameter posterior is one
# that conditioned on the hyperparameters -- `mode = "laplace"` -- which is what
# to say rather than asking whether the model has the field at all
# (gcol33/tulpa#906).
.hyper_empty_msg <- function(object, field, what) {
  if (is.null(object[[field]])) {
    return(sprintf("No %s hyperparameters found. Is this a %s model?", what, what))
  }
  sprintf(paste0(
    "This fit carries a %s field but no posterior over its hyperparameters: ",
    "mode = \"laplace\" conditions on them rather than inferring them. Refit ",
    "with mode = \"nested_laplace\" (integrates them) or a sampler mode ",
    "(e.g. \"hmc\") to summarise them."), what)
}

# The kernel an HSGP fit's basis approximates: the basis spec the fit records
# (`hsgp_basis`), else its spatial spec.
.fit_hsgp_kernel <- function(object) {
  sp <- object$hsgp_basis %||% object$spatial
  if (!is.list(sp)) return(.HSGP_DEFAULT_KERNEL)
  .hsgp_spec_kernel(.hsgp_basis_parts(sp)[[1L]])
}

# `.SPATIAL_HYPER_TRANSFORM` with the HSGP lengthscale read at the fit's own
# kernel.
.spatial_hyper_transform <- function(object) {
  tr <- .SPATIAL_HYPER_TRANSFORM
  kern <- .fit_hsgp_kernel(object)
  tr$lengthscale$fn <- function(v) .hyper_nat$range_from_hsgp_lengthscale(v, kern)
  tr
}

.spatial_range_kernel_units <- function(object, probs) {
  # Nested-Laplace fits carry the hyperparameter posterior on the outer grid,
  # not as draw columns; summarize the grid for a pure-spatial nested fit.
  if (!is.null(object$theta_grid)) {
    s <- .nested_hyper_summary(object, probs,
                               transform = .spatial_hyper_transform(object),
                               keep_role = "spatial")
    if (!is.null(s)) return(s)
  }
  # fit_spde() integrating (range, sigma) carries its outer-grid fit in $nested;
  # $range / $sigma on the fit are the cell of highest posterior density, a
  # point rather than a posterior. The record is read by the same summary as
  # every other nested grid.
  if (is.list(object$nested) && !is.null(object$nested$theta_grid)) {
    s <- .nested_hyper_summary(object$nested, probs,
                               transform = .SPATIAL_HYPER_TRANSFORM)
    if (!is.null(s)) return(s)
  }
  # The sampler's own column names (src/sampler_model_data.h): BYM2 samples
  # its total SD as `log_sigma_spatial` and its mixing weight as
  # `logit_rho_bym2`; a proper CAR its precision as `log_tau_spatial` and its
  # correlation as `logit_rho_car`. The BYM2 SD and the proper-CAR correlation
  # were missing from this table, so those fits reported one hyperparameter of
  # two (gcol33/tulpa#906).
  # A multi-scale field's rows carry the scale as a tag, `sigma[local]`, the
  # label the nested route gives the same axis.
  patterns <- c(
    range = "^(log_phi_gp|phi_gp|log_kappa)$",
    sigma = "^(log_sigma2_gp|log_sigma_bym2|log_sigma_spatial|log_tau_spatial|log_tau)$",
    rho   = "^(logit_rho_bym2|logit_rho_car)$",
    "sigma[local]"    = "^(log_sigma2_gp_local)$",
    "sigma[regional]" = "^(log_sigma2_gp_regional)$",
    "range[local]"    = "^(log_phi_gp_local)$",
    "range[regional]" = "^(log_phi_gp_regional)$",
    # HSGP basis: src/tulpa_priors_hsgp.h.
    sigma_hsgp = "^log_sigma2_hsgp$",
    range_hsgp = "^log_lengthscale_hsgp$",
    # SVC: src/tulpa_priors_svc.h. The NNGP approximation's phi is a direct
    # exponential-kernel range like log_phi_gp; the HSGP approximation's is the
    # lengthscale of its basis's kernel like log_lengthscale_hsgp above -- same
    # draw-column name, different kernel, so the transform below reads
    # object$spatial$approx (spatial_svc()'s own spec, carried on every SVC
    # fit regardless of inference mode) to pick the right one.
    sigma_svc = "^log_sigma2_svc\\[[0-9]+\\]$",
    range_svc = "^log_phi_svc\\[[0-9]+\\]$"
  )
  transform_fn <- function(nm, raw, label) {
    if (identical(label, "log_kappa")) {
      list(vals = object$range_draws, row = "range")
    } else if (identical(label, "log_tau")) {
      list(vals = object$sigma_draws, row = "sigma")
    } else if (grepl("^log_lengthscale_hsgp$", label)) {
      list(vals = .hyper_nat$range_from_hsgp_lengthscale(
             exp(raw), .fit_hsgp_kernel(object)), row = "range")
    } else if (grepl("^log_phi_svc", label)) {
      hs <- identical(tolower(object$spatial$approx %||% "nngp"), "hsgp")
      vals <- if (hs) {
        .hyper_nat$range_from_hsgp_lengthscale(exp(raw),
                                               .fit_hsgp_kernel(object))
      } else .hyper_nat$range_from_lengthscale(exp(raw))
      list(vals = vals, row = if ((object$spatial$n_svc %||% 1L) > 1L)
        paste0("range_svc", sub("^log_phi_svc", "", label)) else "range_svc")
    } else if (grepl("^log_phi_gp", label)) {
      # phi is the range: every kernel is exp(-d / phi), so correlation decays
      # to ~0.05 at d = -phi * log(0.05) ~= 3 * phi.
      list(vals = .hyper_nat$range_from_lengthscale(exp(raw)), row = nm)
    } else if (grepl("^log_sigma2", label)) {
      list(vals = .hyper_nat$sigma_from_var(exp(raw)), row = if (startsWith(label, "log_sigma2_svc") &&
        (object$spatial$n_svc %||% 1L) > 1L)
        sub("log_sigma2_svc", "sigma_svc", label) else nm)
    } else if (grepl("^log_tau", label)) {
      list(vals = .hyper_nat$sigma_from_precision(exp(raw)), row = "sigma")
    } else if (grepl("^log_sigma", label)) {
      list(vals = exp(raw), row = nm)                  # log_sigma -> sigma
    } else if (identical(label, "logit_rho_car")) {
      # rho = lower + (upper - lower) * invlogit, on the adjacency's eigenvalue
      # interval (src/tulpa_priors_icar.h), not the unit one.
      rb <- object$spatial$rho_bounds %||%
        compute_car_rho_bounds(object$spatial$adjacency)
      list(vals = min(rb) + abs(diff(rb)) / (1 + exp(-raw)), row = nm)
    } else if (grepl("^logit_rho", label)) {
      list(vals = 1 / (1 + exp(-raw)), row = nm)       # logit_rho -> rho
    } else {
      list(vals = raw, row = nm)
    }
  }
  .hyperparam_summary(.fit_draws(object), patterns, transform_fn, probs,
                      .hyper_empty_msg(object, "spatial", "spatial"), object)
}

# Column names for a set of quantile probabilities, e.g. c(0.025, 0.975) ->
# c("q2.5", "q97.5"). Shared by spatial_range() and temporal_corr() so the
# reported columns always match the requested `probs`.
.quantile_colnames <- function(probs) {
  pct <- sprintf("%.6f", probs * 100)
  paste0("q", sub("\\.?0+$", "", pct))
}

# Shared scaffold for the spatial_range() / temporal_corr() hyperparameter
# summaries: find the first draw column matching each anchored `patterns` entry,
# map its draws to the natural scale via `transform_fn(nm, raw, label)` (returns
# `list(vals, row)`), and stack the per-parameter mean / sd / `probs`-quantile
# summaries. Errors with `empty_msg` when no hyperparameter column is present.
.hyperparam_summary <- function(draws, patterns, transform_fn, probs, empty_msg,
                                object = NULL) {
  cn <- colnames(draws)
  found <- list()
  for (nm in names(patterns)) {
    idx <- grep(patterns[[nm]], cn)
    if (length(idx) > 0) found[[nm]] <- idx
  }
  if (length(found) == 0) stop(empty_msg, call. = FALSE)
  models <- .hyper_range_models(object)
  indices <- unlist(found, use.names = FALSE)
  labels <- rep(names(found), lengths(found))
  rows <- lapply(seq_along(indices), function(i) {
    axis <- cn[indices[i]]
    tr <- transform_fn(labels[i], draws[, indices[i]], axis)
    qs  <- stats::quantile(tr$vals, probs = probs)
    model <- models[[axis]]
    # A precision sampled under the PC prior on its SD keeps the prior's
    # tau^(-1 - 1/2) tail wherever the likelihood stays positive as the field
    # vanishes, the case `.hp_axis_default()` records for a grid's `tau` axis.
    if (is.null(model) && isTRUE(tr$pc_precision)) {
      model <- list(prior_power = 0.5, field = "temporal", fixed = FALSE,
                    likelihood_power = if (.hyper_positive_boundary(object)) 0
                                       else NA_real_)
    }
    mm <- .hyper_moment_read(model, mean(tr$vals), stats::sd(tr$vals))
    out <- data.frame(mean = mm$mean, sd = mm$sd,
                      row.names = tr$row, stringsAsFactors = FALSE)
    out[.quantile_colnames(probs)] <- as.list(qs)
    list(row = out, existence = mm$existence,
      log_moments = if (!is.null(model))
        c(mean = mean(log(tr$vals)), sd = stats::sd(log(tr$vals))))
  })
  out <- do.call(rbind, lapply(rows, `[[`, "row"))
  .hyper_summary_attributes(out, rows)
}

# Weighted quantile by interpolated ECDF, for a weighted outer-grid posterior
# that carries no density/volume of its own (a CCD moment-rule design), so the
# grid-cell machinery `.nl_summary_quantile()` reads is not applicable. `v` and
# `w` are the grid's own points and (already-normalized) weights.
.ps_wtd_quantile <- function(v, w, probs) {
  keep <- which(w > 0)
  ord <- keep[order(v[keep])]
  v <- v[ord]; w <- w[ord]
  if (!length(v)) return(rep(NA_real_, length(probs)))
  if (length(v) == 1L) return(rep(v, length(probs)))
  cw <- cumsum(w) / sum(w)
  stats::approx(cw, v, xout = probs, rule = 2, ties = "ordered")$y
}

# Weighted mean / sd / `probs`-quantile summary row for a named [range, sigma,
# ...] list of outer-grid quantities sharing one weight vector `w`.
.wtd_grid_summary <- function(named_vals, w, probs) {
  w <- w / sum(w)
  rows <- lapply(names(named_vals), function(nm) {
    v  <- named_vals[[nm]]
    moments <- .nl_wtd_mean_sd(v, w)
    qs <- .ps_wtd_quantile(v, w, probs)
    out <- data.frame(mean = moments$mean, sd = moments$sd,
                      row.names = nm, stringsAsFactors = FALSE)
    out[.quantile_colnames(probs)] <- as.list(qs)
    out
  })
  do.call(rbind, rows)
}


#' Extract temporal correlation parameters from a fitted model
#'
#' Returns posterior summary for temporal hyperparameters (tau, rho for AR1,
#' sigma/lengthscale for temporal GP).
#'
#' @param object A `tulpa_fit` object fitted with a temporal component.
#' @param probs Quantile probabilities (default 0.025, 0.975).
#' @return A data.frame with rows for each temporal hyperparameter.
#' @examples
#' \donttest{
#' set.seed(127)
#' df <- data.frame(year = rep(1:20, each = 3), x = rnorm(60))
#' f <- as.numeric(arima.sim(list(ar = 0.7), 20, sd = 0.4))
#' df$count <- rpois(60, exp(1 + 0.3 * df$x + f[df$year]))
#' fit <- tulpa(count ~ x, data = df, family = "poisson",
#'              temporal = temporal_ar1("year"))
#' temporal_corr(fit)
#' }
#' @export
temporal_corr <- function(object, probs = c(0.025, 0.975)) {
  multiscale <- inherits(object$temporal, "tulpa_temporal_multiscale")
  # Nested-Laplace fits carry the hyperparameter posterior on the outer grid,
  # not as draw columns; summarize the grid for a pure-temporal nested fit.
  if (!is.null(object$theta_grid)) {
    s <- .nested_hyper_summary(object, probs,
                               transform = if (multiscale)
                                 .MS_TEMPORAL_HYPER_TRANSFORM
                               else .TEMPORAL_HYPER_TRANSFORM,
                               keep_role = "temporal", tag_blocks = multiscale)
    if (!is.null(s)) return(s)
    # latent(temporal_ar2()) / latent(temporal_ar()): a user-defined tgmrf
    # block tagged tulpa_temporal_latent_block (R/temporal_ar2.R) rather than
    # one of the built-in temporal block types above, so `.nl_block_roles()`
    # classifies its generic type = "tgmrf" as neither field.
    s <- .nl_ar_p_hyper_summary(object, probs)
    if (!is.null(s)) return(s)
  }
  patterns <- c(
    tau   = "^log_tau_temporal$",
    rho   = "^logit_rho_ar1$",
    sigma = "^log_sigma2_temporal_gp$",
    lengthscale = "^logit_phi_temporal_gp$",
    # temporal_multiscale(): src/tulpa_priors_mstemporal.h, reported as the
    # nested route reports it (.MS_TEMPORAL_HYPER_TRANSFORM).
    "sigma[trend]"      = "^log_sigma2_trend$",
    "sigma[seasonal]"   = "^log_sigma2_seasonal$",
    "sigma[short_term]" = "^log_sigma2_short$",
    "rho[short_term]"   = "^logit_rho_short$",
    # temporal_tvc(): src/tulpa_priors_tvc.h. The discrete structures sample a
    # log-precision (+ AR1's correlation); a GP-evolving coefficient samples an
    # amplitude and a lengthscale per coefficient instead (gcol33/tulpa#847).
    tau_tvc = "^log_tau_tvc\\[[0-9]+\\]$",
    rho_tvc = "^logit_rho_tvc\\[[0-9]+\\]$",
    sigma_tvc_gp       = "^log_sigma2_tvc_gp\\[[0-9]+\\]$",
    lengthscale_tvc_gp = "^logit_phi_tvc_gp\\[[0-9]+\\]$"
  )
  transform_fn <- function(nm, raw, label) {
    if (nm == "tau") {
      # log_tau -> tau (precision), sampled under the PC prior on its SD
      # (src/tulpa_priors_temporal.h).
      list(vals = exp(raw), row = "precision", pc_precision = TRUE)
    } else if (nm == "rho") {
      list(vals = 1 / (1 + exp(-raw)), row = "rho_ar1") # logit -> rho in (0,1)
    } else if (nm == "sigma") {
      list(vals = .hyper_nat$sigma_from_var(exp(raw)), row = "sigma_temporal")
    } else if (nm == "lengthscale") {
      list(vals = .gp_phi_from_logit(raw, object$temporal), row = "lengthscale")
    } else if (grepl("^log_sigma2_tvc_gp", label)) {
      list(vals = .hyper_nat$sigma_from_var(exp(raw)), row = nm)
    } else if (grepl("^logit_phi_tvc_gp", label)) {
      list(vals = .gp_phi_from_logit(raw, object$temporal), row = nm)
    } else if (grepl("^log_sigma2_(trend|seasonal|short)$", label)) {
      list(vals = .hyper_nat$sigma_from_var(exp(raw)), row = nm)
    } else if (identical(label, "logit_rho_short")) {
      # rho = 2 * invlogit(logit_rho_short) - 1, mapped to (-1, 1)
      # (src/tulpa_priors_mstemporal.h), not the (0, 1) of logit_rho_ar1 above.
      list(vals = 2 / (1 + exp(-raw)) - 1, row = nm)
    } else if (grepl("^log_tau_tvc", label)) {
      # log_tau -> tau (precision), sampled under the PC prior on its SD
      # (src/tulpa_priors_tvc.h).
      list(vals = exp(raw), row = nm, pc_precision = TRUE)
    } else if (grepl("^logit_rho_tvc", label)) {
      list(vals = 2 / (1 + exp(-raw)) - 1, row = nm)     # (-1, 1), like rho_short
    } else {
      list(vals = raw, row = nm)
    }
  }
  .hyperparam_summary(.fit_draws(object), patterns, transform_fn, probs,
                      .hyper_empty_msg(object, "temporal", "temporal"),
                      object = object)
}

# spatial_range()/temporal_corr()'s draw-column table and `.nl_block_roles()`
# both key off a block's string `type` or role tag; a latent(temporal_ar2()
# / temporal_ar()) block is a generic tgmrf() (type = "tgmrf") rather than one of
# the named built-in types, so it matches neither and is found instead via its
# class tag (R/temporal_ar2.R, the same tag temporal.tulpa_fit() uses through
# .nl_temporal_latent_block(), R/temporal_rtr_posteriors.R). Its grid axes are on
# the block's own unconstrained scale (log_tau, atanh_psi1..atanh_psi<p>) rather
# than the natural scale the built-in temporal blocks lay their grid on, so the
# transform composes exp() / tanh() with the natural-quantity map instead of
# reading .TEMPORAL_HYPER_TRANSFORM's identity entries.
.nl_ar_p_hyper_summary <- function(object, probs) {
  blocks <- object$blocks
  tg <- object$theta_grid
  w  <- object$weights
  if (!is.list(blocks) || !length(blocks) || is.null(tg) || is.null(w)) {
    return(NULL)
  }
  k <- which(vapply(blocks, inherits, logical(1),
                    what = "tulpa_temporal_latent_block"))
  if (!length(k)) return(NULL)
  k <- k[1L]
  if (!is.matrix(tg)) {
    tg <- matrix(tg, ncol = 1L,
                 dimnames = list(NULL, object$theta_names %||% "theta"))
  }
  axes <- colnames(tg) %||% paste0("theta", seq_len(ncol(tg)))
  sel  <- .axis_block(axes) %in% k
  if (!any(sel)) return(NULL)
  bare <- .axis_bare(axes[sel])
  cols <- which(sel)
  w    <- w / sum(w)
  rows <- lapply(seq_along(bare), function(j) {
    raw <- tg[, cols[j]]
    if (identical(bare[j], "log_tau")) {
      list(vals = exp(raw), row = "precision")
    } else if (grepl("^atanh_psi[0-9]+$", bare[j])) {
      list(vals = tanh(raw), row = sub("^atanh_", "", bare[j]))
    } else {
      list(vals = raw, row = bare[j])
    }
  })
  .wtd_grid_summary(stats::setNames(lapply(rows, `[[`, "vals"),
                                    vapply(rows, `[[`, character(1), "row")),
                    w, probs)
}


#' Fit a post-hoc linear model on estimated parameters
#'
#' Useful for exploring drivers of occupancy/detection/abundance variation
#' after model fitting. Fits a weighted linear model and optionally generates
#' bootstrap confidence intervals.
#'
#' @param formula Model formula (e.g., `psi_hat ~ trait1 + trait2`).
#' @param data A data.frame with response and predictors.
#' @param weights Optional weights (e.g., inverse of standard errors).
#' @param n_boot Number of bootstrap replicates for CI (default 1000, 0 to skip).
#' @param probs The lower and upper quantile probabilities of the bootstrap
#'   interval (default 0.025, 0.975).
#'
#' @importFrom stats lm quantile
#' @return A list of class `"post_hoc_lm"` with:
#'   \describe{
#'     \item{summary}{data.frame of coefficient estimates and CIs}
#'     \item{lm_fit}{the underlying `lm` object}
#'     \item{boot_coefs}{matrix of bootstrap coefficient samples (if `n_boot > 0`)}
#'     \item{R2}{R-squared from the fitted model}
#'   }
#' @examples
#' # Explore drivers of per-site estimates after fitting a model.
#' site <- data.frame(
#'   psi_hat = c(0.2, 0.5, 0.8, 0.4, 0.6, 0.3),
#'   se      = c(0.05, 0.04, 0.06, 0.05, 0.03, 0.05),
#'   trait   = c(1.0, 2.5, 3.8, 1.9, 3.1, 1.2)
#' )
#' fit <- post_hoc_lm(psi_hat ~ trait, data = site,
#'                    weights = 1 / site$se^2, n_boot = 200L)
#' fit
#' @export
post_hoc_lm <- function(formula, data, weights = NULL,
                        n_boot = 1000L, probs = c(0.025, 0.975)) {
  if (!is.numeric(probs) || length(probs) != 2L || anyNA(probs) ||
      any(probs <= 0 | probs >= 1) || probs[1L] >= probs[2L]) {
    stop("`probs` must be two increasing probabilities strictly between 0 ",
         "and 1: the lower and upper bootstrap interval limits.",
         call. = FALSE)
  }
  # lm() resolves a bare `weights` symbol in the formula's environment, not this
  # function's, so a local weights vector is passed as a data column referenced
  # by name in the model frame.
  lm_fit <- if (is.null(weights)) {
    lm(formula, data = data)
  } else {
    fit_data <- data
    fit_data[[".phl_w"]] <- weights
    lm(formula, data = fit_data, weights = .phl_w)
  }

  coefs <- summary(lm_fit)$coefficients
  result_summary <- data.frame(
    term = rownames(coefs),
    estimate = coefs[, "Estimate"],
    std.error = coefs[, "Std. Error"],
    statistic = coefs[, "t value"],
    p.value = coefs[, "Pr(>|t|)"],
    stringsAsFactors = FALSE, row.names = NULL
  )

  boot_coefs <- NULL
  if (n_boot > 0) {
    n <- nrow(data)
    boot_coefs <- matrix(NA_real_, n_boot, length(coef(lm_fit)))
    colnames(boot_coefs) <- names(coef(lm_fit))
    for (b in seq_len(n_boot)) {
      idx <- sample.int(n, n, replace = TRUE)
      boot_data <- data[idx, , drop = FALSE]
      boot_wts <- if (!is.null(weights)) weights[idx] else NULL
      boot_fit <- tryCatch(
        if (is.null(boot_wts)) {
          lm(formula, data = boot_data)
        } else {
          boot_data[[".phl_w"]] <- boot_wts
          lm(formula, data = boot_data, weights = .phl_w)
        },
        error = function(e) NULL
      )
      # A resample that lost a factor level estimates fewer coefficients; the
      # ones it has are placed by name and the rest stay missing.
      if (!is.null(boot_fit)) {
        cf <- coef(boot_fit)
        boot_coefs[b, names(cf)] <- cf
      }
    }
    qs <- apply(boot_coefs[, result_summary$term, drop = FALSE], 2L, quantile,
                probs = probs, na.rm = TRUE)
    result_summary$conf.low <- unname(qs[1L, ])
    result_summary$conf.high <- unname(qs[2L, ])
  }

  out <- list(
    summary = result_summary,
    lm_fit = lm_fit,
    boot_coefs = boot_coefs,
    R2 = summary(lm_fit)$r.squared
  )
  class(out) <- "post_hoc_lm"
  out
}

#' @rdname post_hoc_lm
#' @param x A `post_hoc_lm` result.
#' @param ... Ignored.
#' @export
print.post_hoc_lm <- function(x, ...) {
  cat("Post-hoc linear model\n")
  cat(sprintf("R-squared: %.3f\n\n", x$R2))
  print(x$summary, row.names = FALSE, ...)
  invisible(x)
}


#' Model-averaged predictions
#'
#' @description
#' Combine fitted values from several models using native model weights computed
#' from the pointwise PSIS-LOO (or WAIC) elpd via [tulpa_psis()] -- no `loo`
#' package dependency. `"loo"` / `"waic"` give stacking weights (the
#' simplex-optimal predictive combination); `"pbma"` / `"pbma+"` give
#' pseudo-BMA(+) weights. Every model must carry an `[n_draws x n_obs]` pointwise
#' log-likelihood (`fit$draws$log_lik`) over the same observations.
#'
#' @param ... Named `tulpa_fit` objects fitted to the same observations.
#' @param weights `"loo"` (stacking, default), `"waic"`, `"pbma"`, or `"pbma+"`.
#' @param fitted_fn Function extracting a length-`n_obs` fitted vector from a fit
#' (default [fitted()]).
#' @return A list with `averaged` (the weighted fitted vector), `weights` (the
#' named model weights), and `comparison` (the [compare_models()] table).
#' @seealso [compare_models()].
#' @references Yao, Vehtari, Simpson & Gelman (2018). Using stacking to average
#' Bayesian predictive distributions. \emph{Bayesian Analysis} 13(3):917-1007.
#' @examples
#' \donttest{
#' set.seed(1)
#' df <- data.frame(x = rnorm(120))
#' df$y <- rpois(120, exp(0.4 + 0.5 * df$x))
#' f1 <- tulpa(y ~ x, data = df, family = "poisson", mode = "hmc",
#'             control = list(n_iter = 500L, warmup = 250L, seed = 1L))
#' f2 <- tulpa(y ~ 1, data = df, family = "poisson", mode = "hmc",
#'             control = list(n_iter = 500L, warmup = 250L, seed = 1L))
#' ma <- model_average(full = f1, null = f2, weights = "waic")
#' ma$weights
#' }
#' @export
model_average <- function(..., weights = c("loo", "waic", "pbma", "pbma+"),
                          fitted_fn = fitted) {
  weights <- match.arg(weights)
  models  <- .name_models(list(...))
  crit    <- if (weights == "waic") "waic" else "loo"

  per <- lapply(models, .model_criterion, criterion = crit)
  pw <- lapply(per, `[[`, "elpd_pw")
  if (any(vapply(pw, is.null, logical(1)))) {
    stop("Model averaging needs every fit's pointwise log-likelihood ",
         "(fit$draws$log_lik); a model without it cannot be weighted.",
         call. = FALSE)
  }
  comparison <- .predictive_comparison(models, per, crit)
  if (any(vapply(pw, function(x) anyNA(x) || any(x == Inf), logical(1)))) {
    stop("Model averaging needs defined pointwise predictive scores for every model.",
         call. = FALSE)
  }
  if (weights %in% c("pbma", "pbma+") &&
      !any(vapply(pw, function(x) all(is.finite(x)), logical(1)))) {
    stop("Pseudo-BMA needs at least one model with a finite total score.", call. = FALSE)
  }
  lpd <- do.call(cbind, pw)                     # [n_obs x n_models]
  row_best <- apply(lpd, 1L, max)
  if (any(row_best == -Inf)) {
    stop("Every model assigns zero predictive density to the same observation.",
         call. = FALSE)
  }
  lpd <- lpd - row_best

  w <- switch(weights,
              loo     = .tulpa_stacking_weights(lpd),
              waic    = .tulpa_stacking_weights(lpd),
              pbma    = .tulpa_pbma_weights(lpd, bb = FALSE),
              `pbma+` = .tulpa_pbma_weights(lpd, bb = TRUE))
  names(w) <- names(models)

  fits <- lapply(models, fitted_fn)
  first_vals <- lapply(fits, function(f) if (is.list(f)) f[[1]] else f)
  ref <- first_vals[[1L]]
  avg <- 0 * ref
  for (k in seq_along(models)) {
    v <- first_vals[[k]]
    if (NROW(v) != nrow(lpd) || !identical(dim(v), dim(ref))) {
      stop("Fitted values must have matching dimensions with one row per observation.",
           call. = FALSE)
    }
    if (is.matrix(ref) && !identical(colnames(v), colnames(ref))) {
      if (is.null(colnames(v)) || !setequal(colnames(v), colnames(ref))) {
        stop("Fitted matrices must have matching response columns.", call. = FALSE)
      }
      v <- v[, colnames(ref), drop = FALSE]
    }
    avg <- avg + w[k] * v
  }
  list(averaged = avg, weights = w,
       comparison = comparison)
}
