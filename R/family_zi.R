# family_zi.R
# Zero-inflation as a composition over the base family registry, not as a
# family of its own. A ZI model adds a second linear predictor -- the logit of
# the structural-zero probability -- on top of any family that has an atom at
# zero:
#
#   pi_i = plogis(logit_zi_i)          structural-zero probability
#   p0_i = P_base(Y = 0 | eta_i)
#
#   y = 0:  loglik = log(pi + (1 - pi) p0)
#   y > 0:  loglik = log(1 - pi) + loglik_base(y | eta)
#
# The hurdle model is the same mixture over a zero-truncated base. There
# p0 == 0, so the y = 0 branch collapses to log(pi), and the count-side
# gradient, count-side curvature, and the cross term all vanish identically --
# leaving exactly the two-part hurdle likelihood. Hurdle models therefore need
# no separate families: pair `ziformula` with `truncated_poisson` or
# `truncated_neg_binomial_2` and this code produces them.
#
# Derivatives are returned in the two-process eta ordering the compiled
# Laplace path uses, eta = [eta_count, logit_zi], so `zi_neg_hessian()`
# columns map onto the row-major 2 x 2 block the EtaWeightsFn contract fills.


# Families admitting a zero atom, hence a structural-zero mixture. Continuous
# families put no mass at any single point, so mixing in one is not identified.
#' @keywords internal
.ZI_FAMILIES <- .COUNT_FAMILIES


# Default prior SD on the zero-inflation coefficients, beta_zi ~ N(0, sd^2).
# Weakly informative on the logit scale, and load-bearing rather than
# decorative: where a level contributes no zeros the likelihood is monotone in
# its beta_zi and drives it to -Inf, so the prior is what identifies the logit.
# Mirrored by `ModelData::zi_prior_sd` (inst/include/tulpa/model_data.h) and by
# `cpp_laplace_fit_multi_re`'s `zi_prior_sd` default; the three must agree, or
# the same `ziformula` fits a different model per backend.
#' @keywords internal
.ZI_PRIOR_SD_DEFAULT <- 2.5


# Backends carrying the mixture, read off the registry's `zi` field. "laplace"
# reaches it as process 1 of the two-process spec; "eb" and "re_cov_nested"
# reach it through the same spec, since their inner solve IS tulpa_laplace() and
# the mixture changes that solve rather than the covariance coordinates they
# search over; every `tulpa_sample_glmm` backend reaches it through the
# `logit_zi` callback argument, which the generic log-posterior builds from
# X_zi_flat and the beta_zi block. A function, not a constant: this file sources
# before inference_modes.R.
#' @keywords internal
.zi_backends <- function() {
  names(Filter(function(e) isTRUE(e$zi), BACKEND_REGISTRY))
}


# Families whose compiled kernels carry the zero-inflated mixture. Narrower than
# .ZI_FAMILIES on two independent counts, both of them read off the compiled
# predicate (`compiled_zi_supported` in src/builtin_family_zi.h) rather than
# restated here: the base has to be DISCRETE, since the mixture's y = 0 branch
# reads the log density at zero as log P(Y = 0), and it has to register an
# OBSERVED curvature, since that branch differentiates through P(Y = 0). The R
# composition in this file covers every family in .ZI_FAMILIES for density work
# regardless.
#
# Paired with a zero-truncated base this is the hurdle model: the mixture
# degenerates exactly, so hurdle needs no family of its own.
#' @keywords internal
.zi_compiled_families <- function() {
  Filter(function(f) isTRUE(tryCatch(cpp_family_compiled_zi_supported(f),
                                     error = function(e) FALSE)),
         family_names())
}


#' Reject a ZI request the compiled kernels cannot fit
#'
#' @noRd
.validate_family_zi_compiled <- function(family) {
  # The canonical spelling, not the base: a `<family>_<link>` code is supported
  # or not on its own terms, since the observed curvature the mixture needs is
  # only exact for links both derivative ladders cover.
  if (isTRUE(tryCatch(cpp_family_compiled_zi_supported(
        .canonical_family(family)), error = function(e) FALSE))) {
    return(invisible(TRUE))
  }
  stop(sprintf(paste0(
    "`ziformula` with family = '%s' has no compiled kernel, so tulpa() ",
    "cannot fit it. Zero inflation is compiled for: %s. The R-level mixture ",
    "(zi_loglik() and friends) covers this family for density evaluation."),
    family, paste(.zi_compiled_families(), collapse = ", ")), call. = FALSE)
}


#' Reject a ZI request against a family with no atom at zero
#'
#' @noRd
.validate_family_zi <- function(family) {
  if (.family_base(family) %in% .ZI_FAMILIES) return(invisible(TRUE))
  stop(sprintf(paste0(
    "family = '%s' has no probability atom at zero, so a zero-inflation ",
    "component is not identified. `ziformula` applies to: %s."),
    family, paste(.ZI_FAMILIES, collapse = ", ")), call. = FALSE)
}


# log(1 + exp(x)) and the two logistic log-probabilities, via stats::plogis so
# the tail behaviour is R's rather than hand-rolled.
.log_pi   <- function(z) stats::plogis(z, log.p = TRUE)
.log_1mpi <- function(z) stats::plogis(-z, log.p = TRUE)

# log(exp(a) + exp(b)) without intermediate overflow.
.logspace_add <- function(a, b) {
  m <- pmax(a, b)
  ifelse(is.infinite(m), m, m + log1p(exp(-abs(a - b))))
}


# Align observations and evaluate the base log probability of zero.
.zi_pieces <- function(eta, logit_zi, y, family, n_trials, phi, phi2) {
  n <- max(length(eta), length(logit_zi), length(y), length(n_trials))
  eta <- rep_len(eta, n)
  z   <- rep_len(logit_zi, n)
  y   <- rep_len(y, n)
  lp0 <- family_loglik(eta, rep_len(0, n), family, n_trials, phi, phi2)
  list(eta = eta, z = z, y = y, is0 = y == 0, lp0 = lp0)
}


#' Elementwise log-likelihood of the zero-inflated mixture
#'
#' @noRd
zi_loglik <- function(eta, logit_zi, y, family, n_trials = NULL, phi = 1.0,
                      phi2 = NULL) {
  .validate_family_zi(family)
  p <- .zi_pieces(eta, logit_zi, y, family, n_trials, phi, phi2)
  ll_zero <- .logspace_add(.log_pi(p$z), .log_1mpi(p$z) + p$lp0)
  ll_pos  <- .log_1mpi(p$z) +
    family_loglik(p$eta, p$y, family, n_trials, phi, phi2)
  ifelse(p$is0, ll_zero, ll_pos)
}


#' Score of the zero-inflated mixture in the two-process eta ordering
#'
#' Returns an `n x 2` matrix with columns `count` (d loglik / d eta_count) and
#' `zi` (d loglik / d logit_zi).
#'
#' @noRd
zi_score_eta <- function(eta, logit_zi, y, family, n_trials = NULL, phi = 1.0,
                         phi2 = NULL) {
  .validate_family_zi(family)
  p  <- .zi_pieces(eta, logit_zi, y, family, n_trials, phi, phi2)
  # Conditional on a zero, structural-to-count log odds are z - log(p0).
  count <- stats::plogis(p$lp0 - p$z)
  structural <- stats::plogis(p$z - p$lp0)
  s0 <- family_score_eta(p$eta, 0, family, n_trials, phi, phi2)
  g_count <- ifelse(p$is0, count * s0,
                    family_score_eta(p$eta, p$y, family, n_trials, phi, phi2))
  g_zi <- ifelse(p$is0, structural * stats::plogis(-p$z) * (-expm1(p$lp0)),
                 -stats::plogis(p$z))
  cbind(count = g_count, zi = g_zi)
}


#' Negative Hessian of the zero-inflated mixture in eta space
#'
#' Returns an `n x 3` matrix with columns `count` (-d2/d eta_count^2), `zi`
#' (-d2/d logit_zi^2) and `cross` (-d2/d eta_count d logit_zi), i.e. the
#' distinct entries of the symmetric 2 x 2 block per observation.
#'
#' This is the observed negative Hessian, exact wherever the base family
#' registers `obs_weight`. At y > 0 the mixture is additively separable, so the
#' count block is the base family's own curvature and the cross term is zero;
#' the coupling lives entirely in the y = 0 branch, where both components can
#' explain the zero.
#'
#' @noRd
zi_neg_hessian <- function(eta, logit_zi, y, family, n_trials = NULL,
                           phi = 1.0, phi2 = NULL) {
  .validate_family_zi(family)
  p  <- .zi_pieces(eta, logit_zi, y, family, n_trials, phi, phi2)
  count <- stats::plogis(p$lp0 - p$z)
  mix <- count * stats::plogis(p$z - p$lp0)
  prior_var <- stats::plogis(p$z) * stats::plogis(-p$z)
  s0 <- family_score_eta(p$eta, 0, family, n_trials, phi, phi2)
  w0 <- .family_obs_weight(p$eta, 0, family, n_trials, phi, phi2)
  nh_count0 <- count * w0 - (mix * s0) * s0
  nh_zi0 <- prior_var - mix
  nh_cross0 <- mix * s0

  cbind(
    count = ifelse(p$is0, nh_count0,
                   .family_obs_weight(p$eta, p$y, family, n_trials, phi, phi2)),
    zi    = ifelse(p$is0, nh_zi0, prior_var),
    cross = ifelse(p$is0, nh_cross0, 0)
  )
}


#' Response-scale mean of the zero-inflated mixture
#'
#' @noRd
zi_response_mean <- function(eta, logit_zi, family, n_trials = NULL,
                             phi = 1.0) {
  .validate_family_zi(family)
  n  <- max(length(eta), length(logit_zi), length(n_trials))
  q <- stats::plogis(-rep_len(logit_zi, n))
  q * family_response_mean(rep_len(eta, n), family, n_trials, phi)
}


#' Response variance of the zero-inflated mixture
#'
#' Law of total variance over the mixture indicator: with probability `pi` the
#' response is a structural zero, otherwise it is a base-family draw.
#'
#' @noRd
zi_variance <- function(eta, logit_zi, family, n_trials = NULL, phi = 1.0,
                        phi2 = NULL) {
  .validate_family_zi(family)
  n   <- max(length(eta), length(logit_zi), length(n_trials))
  eta <- rep_len(eta, n)
  pi  <- stats::plogis(rep_len(logit_zi, n))
  m   <- family_response_mean(eta, family, n_trials, phi)
  v   <- family_variance(eta, family, n_trials, phi, phi2)
  q <- stats::plogis(-rep_len(logit_zi, n))
  q * v + (q * m) * (pi * m)
}


#' One draw per element from the zero-inflated mixture
#'
#' @noRd
zi_sample <- function(eta, logit_zi, family, n_trials = NULL, phi = 1.0,
                      phi2 = NULL) {
  .validate_family_zi(family)
  n   <- max(length(eta), length(logit_zi), length(n_trials))
  eta <- rep_len(eta, n)
  pi  <- stats::plogis(rep_len(logit_zi, n))
  structural <- stats::runif(n) < pi
  out <- family_sample(eta, family, n_trials, phi, phi2)
  out[structural] <- 0
  out
}


# The response distribution of a fitted observation given its linear
# predictors: the base family when `logit_zi` is NULL, the structural-zero
# mixture over it otherwise. Every observation-level accessor (fitted,
# residuals, predict, posterior_predict, the pointwise log-likelihood) reads the
# response through these four, so a zero-inflated fit cannot be scored by one
# accessor as a mixture and by another as its base family.
#
# A censored / truncated Gaussian response (`.family_reads_bounds()`) reads
# its per-observation `bounds` here too. Its mean and variance are the latent
# Gaussian's, `eta` and the residual variance `phi`, the quantity the bounds
# are recorded on.
#' @keywords internal
.response_mean <- function(eta, logit_zi, family, n_trials = NULL, phi = 1.0) {
  if (.family_reads_bounds(family)) return(eta)
  if (is.null(logit_zi)) {
    return(family_response_mean(eta, family, n_trials = n_trials, phi = phi))
  }
  zi_response_mean(eta, logit_zi, family, n_trials = n_trials, phi = phi)
}

#' @keywords internal
.response_variance <- function(eta, logit_zi, family, n_trials = NULL,
                               phi = 1.0, phi2 = NULL) {
  if (.family_reads_bounds(family)) return(rep_len(as.numeric(phi), length(eta)))
  if (is.null(logit_zi)) {
    return(family_variance(eta, family, n_trials = n_trials, phi = phi,
                           phi2 = phi2))
  }
  zi_variance(eta, logit_zi, family, n_trials = n_trials, phi = phi,
              phi2 = phi2)
}

#' @keywords internal
.response_sample <- function(eta, logit_zi, family, n_trials = NULL,
                             phi = 1.0, phi2 = NULL, bounds = NULL) {
  if (.family_reads_bounds(family)) {
    # A censored response is drawn as the latent value, which no bound
    # shapes; a truncated one is drawn inside its row's bounds.
    if (identical(family, "truncated_gaussian")) {
      bounds <- .bounds_or_stop(family, bounds)
    }
    return(.bound_sample(eta, family, bounds, phi))
  }
  if (is.null(logit_zi)) {
    return(family_sample(eta, family, n_trials = n_trials, phi = phi,
                         phi2 = phi2))
  }
  zi_sample(eta, logit_zi, family, n_trials = n_trials, phi = phi, phi2 = phi2)
}

#' @keywords internal
.response_loglik <- function(eta, logit_zi, y, family, n_trials = NULL,
                             phi = 1.0, phi2 = NULL, bounds = NULL) {
  if (.family_reads_bounds(family)) {
    return(.bound_loglik(eta, y, family, .bounds_or_stop(family, bounds), phi))
  }
  if (is.null(logit_zi)) {
    return(family_loglik(eta, y, family, n_trials = n_trials, phi = phi,
                         phi2 = phi2))
  }
  zi_loglik(eta, logit_zi, y, family, n_trials = n_trials, phi = phi,
            phi2 = phi2)
}
