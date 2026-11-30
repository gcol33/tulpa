# ============================================================================
# Skew-normal utilities for simplified Laplace approximation (SLA).
#
# Downstream model packages (tulpaObs, tulpaglmm) build per-coefficient
# marginal posteriors with three cumulants (mu, sigma, gamma) and need to
# convert them into a skew-normal (xi, omega, alpha) parameterisation for
# quantile / CDF evaluation. All three helpers are pure R and depend only
# on base / stats.
#
# Reference: Azzalini (1985) "A class of distributions which includes the
# normal ones". Scand. J. Statist. 12: 171-178. Moment formulas as given
# in Azzalini & Capitanio (2014, Ch. 2).
# ============================================================================


# Maximum |skewness| attainable by a univariate skew-normal. Derived from
# delta = 1 in gamma = (4 - pi)/2 * (delta sqrt(2/pi))^3 / (1 - 2 delta^2/pi)^{3/2}.
.SN_GAMMA_MAX <- ((4 - pi) / 2) * (2 / (pi - 2))^(3 / 2)


# For a positive shape the short tail is the angular integral between the
# two rays bounding a bivariate normal wedge. Integrating its mass directly
# avoids subtracting nearly equal normal and Owen's T probabilities.
.sn_standard_cdf <- function(z, alpha) {
  if (is.na(z)) return(z)
  if (!is.finite(z) || alpha == 0) return(stats::pnorm(z))
  width <- atan2(1, abs(alpha))
  if (z == 0) return(atan2(1, alpha) / pi)
  if (abs(z) <= 0.5 * sin(width)) {
    # Integrate from zero where the CDF is known. The density is smooth on
    # this short interval, even for a very large shape.
    mass <- stats::integrate(function(t)
      2 * stats::dnorm(z * t) * stats::pnorm((alpha * z) * t), 0, 1)$value
    return(atan2(1, alpha) / pi + z * mass)
  }
  peak <- -0.5 * (z / sin(width))^2
  short <- if (peak < -746) 0 else {
    integral <- stats::integrate(function(t)
      exp(-0.5 * (z / sin(width * t))^2 - peak), 0, 1, rel.tol = 1e-11)$value
    width / pi * exp(peak) * integral
  }
  if (alpha < 0) {
    if (z < 0) 2 * stats::pnorm(z) - short else 1 - short
  } else if (z < 0) short else {
    # P(-z < Z < z) is the same as under a standard normal for any shape.
    stats::pgamma(z^2 / 2, shape = 0.5) + short
  }
}


#' Skew-normal distribution matched to three cumulants
#'
#' @description
#' `sn_match()` inverts the skew-normal moment formulas to convert
#' \code{(mu, sigma, gamma)} into \code{(xi, omega, alpha)} parameters.
#' It returns \code{NULL} with a warning when \code{|gamma|} exceeds the
#' skew-normal ceiling (~0.9953) -- in that regime the third cumulant
#' cannot be matched by any skew-normal and the caller should fall back
#' to direct-quadrature quantiles.
#'
#' `sn_cdf()` is the cumulative distribution function of the univariate
#' skew-normal,
#' \deqn{F(q; \xi, \omega, \alpha) = \Phi(z) - 2 T(z, \alpha),}
#' where \eqn{z = (q - \xi) / \omega} and \eqn{T} is Owen's T function.
#' Owen's T is evaluated by base R numerical quadrature; no extra
#' dependencies are required.
#'
#' `sn_quantile()` inverts the skew-normal CDF by Newton iteration on
#' `sn_cdf()`, with a Brent-style bracket fallback when Newton fails to
#' converge.
#'
#' @param mu Posterior mean (numeric, length 1).
#' @param sigma Posterior standard deviation (positive numeric, length 1).
#' @param gamma Posterior skewness (numeric, length 1).
#' @return `sn_match()`: a named list with elements \code{xi}, \code{omega},
#'   \code{alpha}; or \code{NULL} if \code{|gamma| >= .SN_GAMMA_MAX}.
#'   `sn_cdf()`: a numeric vector of CDF values, same length as \code{q}.
#'   `sn_quantile()`: a numeric vector of quantiles, same length as \code{p}.
#' @references Azzalini, A. (1985). A class of distributions which
#'   includes the normal ones. \emph{Scand. J. Statist.} \strong{12}: 171-178.
#' @keywords internal
#' @name skew_normal
NULL


#' @rdname skew_normal
#' @export
sn_match <- function(mu, sigma, gamma) {
  .check_scalar(mu, "mu")
  .check_scalar(sigma, "sigma", positive = TRUE)
  .check_scalar(gamma, "gamma")
  if (abs(gamma) >= .SN_GAMMA_MAX) {
    warning(
      "|gamma| = ", format(abs(gamma), digits = 5),
      " exceeds skew-normal ceiling (", format(.SN_GAMMA_MAX, digits = 5),
      "); returning NULL. Use direct-quadrature quantiles instead.",
      call. = FALSE
    )
    return(NULL)
  }

  c1       <- ((4 - pi) / 2)^(2 / 3)
  abs_g23  <- abs(gamma)^(2 / 3)
  delta_sq <- (pi / 2) * abs_g23 / (abs_g23 + c1)
  delta    <- sign(gamma) * sqrt(delta_sq)
  omega    <- sigma / sqrt(1 - 2 * delta_sq / pi)
  xi       <- mu - omega * delta * sqrt(2 / pi)
  # Near the ceiling, subtracting rounded delta_sq from one loses the shape.
  gap <- -expm1((2 / 3) * log1p((abs(gamma) - .SN_GAMMA_MAX) / .SN_GAMMA_MAX))
  alpha <- delta / sqrt(c1 * gap / (abs_g23 + c1))

  list(xi = xi, omega = omega, alpha = alpha)
}


#' @rdname skew_normal
#' @param q Numeric vector of quantiles.
#' @param sn Skew-normal parameter list from `sn_match()` with elements
#'   \code{xi}, \code{omega}, \code{alpha}.
#' @export
sn_cdf <- function(q, sn) {
  .check_sn(sn)
  z <- (as.numeric(q) - sn$xi) / sn$omega
  vapply(z, .sn_standard_cdf, numeric(1), alpha = sn$alpha)
}


#' @rdname skew_normal
#' @param p Numeric vector of probabilities in \eqn{[0, 1]}.
#' @param tol Relative tolerance on the smaller tail probability (default \code{1e-10}).
#' @param max_iter Maximum Newton iterations (default \code{60}).
#' @export
sn_quantile <- function(p, sn, tol = 1e-10, max_iter = 60L) {
  .check_sn(sn)
  .check_scalar(tol, "tol", positive = TRUE)
  max_iter <- .check_count(max_iter, "max_iter", min = 0L)
  quantile_one <- function(prob) {
    if (!is.finite(prob) || prob < 0 || prob > 1) return(NaN)
    if (prob == 0) return(-Inf)
    if (prob == 1) return(Inf)
    if (sn$alpha == 0) return(stats::qnorm(prob, sn$xi, sn$omega))

    # Reflect upper tails so the residual retains the requested tail mass.
    direction <- if (prob > 0.5) -1 else 1
    target <- min(prob, 1 - prob)
    shape <- direction * sn$alpha
    # The absolute value of a standard skew-normal is half-normal.
    bound <- 1 - stats::qnorm(log(target) - log(2), log.p = TRUE)
    lo <- -bound
    hi <- bound
    z <- 0
    residual <- function(x) .sn_standard_cdf(x, shape) - target
    for (iter in seq_len(max_iter)) {
      err <- residual(z)
      if (abs(err) <= tol * target) return(sn$xi + direction * sn$omega * z)
      if (err > 0) hi <- z else lo <- z
      density <- 2 * stats::dnorm(z) * stats::pnorm(shape * z)
      candidate <- z - err / density
      z <- if (is.finite(candidate) && candidate > lo && candidate < hi)
        candidate else (lo + hi) / 2
    }
    z <- stats::uniroot(residual, c(lo, hi), tol = .Machine$double.xmin,
                        maxiter = 1200L)$root
    sn$xi + direction * sn$omega * z
  }
  vapply(as.numeric(p), quantile_one, numeric(1))
}

.check_sn <- function(sn) {
  if (!is.list(sn) || !all(c("xi", "omega", "alpha") %in% names(sn)) ||
      !.is_scalar_num(sn$xi) || !.is_scalar_num(sn$omega) || sn$omega <= 0 ||
      !.is_scalar_num(sn$alpha)) {
    stop("`sn` must have finite numeric scalars xi, omega (>0), and alpha.",
         call. = FALSE)
  }
  invisible(TRUE)
}


# ============================================================================
# Skew-normal as an IMPORTANCE-PROPOSAL family.
#
# The outer Pareto-k-hat scores the hyperparameter posterior against a Gaussian
# proposal. A variance-component marginal stays right-skewed even after the log
# unconstraining transform, and a SYMMETRIC proposal against a skewed target has
# a heavy importance-ratio tail whatever the fit's quality -- so the k-hat reads
# unreliable for a reason living in the proposal, not in the integration. The
# skew-normal is the smallest family that removes that particular mismatch: it
# nests the Gaussian at zero skewness and keeps GAUSSIAN TAILS on both sides, so
# it absorbs skew but cannot absorb a genuinely heavy tail. A k-hat that stays
# high against it is a real signal, not a proposal artefact.
#
# The d-dimensional proposal is the PRODUCT of d univariate skew-normals, one
# per coordinate. In the whitened coordinate the diagnostic works in, the
# target's Gaussian part is isotropic and its leading Edgeworth correction is
# per-axis cubic (the cross terms cancel from the third cumulant to leading
# order -- see .joint_pareto_mode_skew), so the independent product is the right
# leading-order family there. It also sidesteps the multivariate skew-normal's
# single-skewing-latent constraint (delta' Omega_bar^-1 delta < 1), which caps
# the joint skewness an Azzalini-Dalla Valle vector can carry across d axes.
#
# Sampling and density are separate from sn_cdf() / sn_quantile() above by
# necessity: those route through Owen's T by stats::integrate() per point, which
# is right for a handful of reported quantiles and unusable for the hundreds of
# proposal draws scored here.
# ============================================================================

# Safety margin on the skewness clamp. At |delta| = 1 the shape `alpha` is
# infinite and the density degenerates to a half-normal with a hard edge -- a
# poor importance proposal, since a target draw on the truncated side would get
# zero proposal mass. Clamping a little inside sn_match()'s ceiling keeps
# `alpha` finite and both tails alive.
.SN_PROP_CLAMP <- 0.95

# Per-coordinate direct parameters of the product proposal matching the supplied
# centred moments. `mu` / `sd` / `skew` are length-d numerics. Each coordinate
# goes through sn_match() -- the single source of truth for the cumulant
# inversion -- after clamping the skewness inside the representable ceiling, so
# an over-skewed axis yields the most-skewed proposal available rather than
# sn_match()'s NULL (the proposal only has to COVER the target, not match it).
# Returns list(xi, omega, alpha, delta), each length d, or NULL when any
# coordinate's scale is unusable.
.sn_prop_from_moments <- function(mu, sd, skew) {
  d <- length(mu)
  if (length(sd) != d || length(skew) != d) return(NULL)
  if (any(!is.finite(mu)) || any(!is.finite(sd)) || any(sd <= 0)) return(NULL)
  skew <- as.numeric(skew)
  skew[!is.finite(skew)] <- 0
  lim  <- .SN_PROP_CLAMP * .SN_GAMMA_MAX
  skew <- pmax(pmin(skew, lim), -lim)

  ps <- lapply(seq_len(d), function(j) sn_match(mu[j], sd[j], skew[j]))
  if (any(vapply(ps, is.null, logical(1)))) return(NULL)
  alpha <- vapply(ps, function(p) p$alpha, numeric(1))
  out <- list(xi    = vapply(ps, function(p) p$xi,    numeric(1)),
              omega = vapply(ps, function(p) p$omega, numeric(1)),
              alpha = alpha,
              delta = alpha / sqrt(1 + alpha^2))
  if (any(!is.finite(unlist(out, use.names = FALSE)))) return(NULL)
  out
}

# Draw `n` points from the product proposal, by the Azzalini stochastic
# representation Z = delta |U0| + sqrt(1 - delta^2) U1 with U0, U1 independent
# standard normals (so Z ~ SN(0, 1, alpha)), then X = xi + omega Z. Returns an
# [n x d] matrix and consumes 2 * n * d variates from the caller's RNG stream.
.sn_prop_rand <- function(n, dp) {
  d  <- length(dp$xi)
  U0 <- matrix(abs(stats::rnorm(n * d)), n, d)
  U1 <- matrix(stats::rnorm(n * d), n, d)
  Z  <- sweep(U0, 2L, dp$delta, `*`) +
        sweep(U1, 2L, sqrt(pmax(1 - dp$delta^2, 0)), `*`)
  sweep(sweep(Z, 2L, dp$omega, `*`), 2L, dp$xi, `+`)
}

# Log-density of the product proposal at the rows of `U` ([n x d]), summed over
# coordinates. `pnorm(log.p = TRUE)` keeps the truncated side finite instead of
# underflowing to -Inf, which would send an importance ratio there to +Inf and
# manufacture a spurious tail. Returns a length-n numeric.
.sn_prop_logpdf <- function(U, dp) {
  Z <- sweep(sweep(U, 2L, dp$xi, `-`), 2L, dp$omega, `/`)
  lp <- stats::dnorm(Z, log = TRUE) +
        stats::pnorm(sweep(Z, 2L, dp$alpha, `*`), log.p = TRUE)
  as.numeric(rowSums(lp) + sum(log(2) - log(dp$omega)))
}
