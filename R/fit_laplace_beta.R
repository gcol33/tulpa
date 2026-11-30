#' Fit a beta-regression model via Laplace, estimating the precision
#'
#' @description
#' Thin wrapper around [tulpa_laplace()] for `family = "beta"`. The
#' Laplace engine treats `phi` as fixed per fit (same contract as gamma
#' and neg_binomial_2); this wrapper does an outer 1-D optimisation of
#' the Laplace-approximated log-marginal over `phi`, then refits at the
#' optimum to return betas and Hessian.
#'
#' The mean-precision parameterisation is `y ~ Beta(mu * phi, (1 - mu) * phi)`
#' with default logit link; `y` must be strictly in `(0, 1)`.
#'
#' @param y Response in `(0, 1)`.
#' @param X Fixed-effects design matrix.
#' @param re_list,spatial,weights,offset,max_iter,tol,n_threads,beta_prior
#'   Passed to [tulpa_laplace()] verbatim. `beta_prior` places a Gaussian
#'   penalty on the fixed effects (a list with `sd`, optional `mean`; see
#'   [tulpa_laplace()]). It is included in the Laplace log-marginal that the
#'   precision `phi` is optimised against, so the penalised model is fit
#'   consistently across the outer `phi` search. Not supported with `spatial`
#'   (the spatial solver carries its own prior).
#' @param phi_init Precision evaluated before the bounded Brent search and
#'   retained if its log marginal is higher. Defaults to a moment estimate
#'   within the bounds, or their geometric midpoint for a single response.
#' @param phi_bounds Numeric length-2 vector with lower/upper bounds on
#'   `phi` for the outer optimisation. Default `c(0.1, 1e4)`.
#' @param outer_tol Tolerance for the outer optimisation. Default 1e-4.
#' @param mode Inference method (the method is an argument, not a parallel
#'   verb): `"laplace"` (default) is the Laplace + Brent-over-`phi` point fit
#'   documented here; `"nuts"` delegates to [tulpa_nuts_beta()], which samples
#'   `phi` jointly with the coefficients via NUTS. In `"nuts"` mode the
#'   Laplace-only arguments (`re_list`, `spatial`, `weights`, `offset`,
#'   `phi_init`, `phi_bounds`, `outer_tol`) are not used, and NUTS knobs are
#'   passed via `control` (see [tulpa_nuts_beta()]).
#' @param control Passed to [tulpa_nuts_beta()] when `mode = "nuts"` (ignored
#'   for `mode = "laplace"`).
#'
#' @return For `mode = "laplace"`, the list returned by [tulpa_laplace()] at the
#'   optimum, augmented with `phi` (the optimised precision), `phi_trace` (the
#'   optimisation trace: a matrix with one row per objective evaluation and
#'   columns `phi` and `log_marginal`) and `phi_converged` (`TRUE` when the
#'   Brent search reported convergence). For `mode = "nuts"`, the draws object
#'   returned by [tulpa_nuts_beta()].
#'
#' @examples
#' set.seed(1)
#' n <- 200L
#' X <- cbind(1, rnorm(n))
#' mu <- plogis(X %*% c(0.2, 0.7)); phi <- 8
#' y <- rbeta(n, mu * phi, (1 - mu) * phi)
#' fit <- tulpa_laplace_beta(y, X)
#' fit$mode
#' @export
tulpa_laplace_beta <- function(y, X,
                               re_list   = list(),
                               spatial   = NULL,
                               weights   = NULL,
                               offset    = NULL,
                               max_iter  = 100L,
                               tol       = 1e-6,
                               n_threads = 1L,
                               beta_prior = NULL,
                               phi_init   = NULL,
                               phi_bounds = c(0.1, 1e4),
                               outer_tol  = 1e-4,
                               mode       = c("laplace", "nuts"),
                               control    = list()) {

  mode <- match.arg(mode)
  stopifnot(is.numeric(y), is.matrix(X), nrow(X) == length(y))
  .assert_finite_model_inputs(NULL, y)
  .validate_family_support("beta", y)
  if (mode == "nuts") {
    # The inference method is an argument, not a parallel verb: delegate to the
    # NUTS engine. The Laplace-only structure (RE / spatial / weights / offset /
    # the phi outer-opt controls) has no place on the sampler path.
    if (length(re_list) > 0L || !is.null(spatial) || !is.null(weights) ||
        !is.null(offset)) {
      stop("mode = 'nuts' fits a fixed-effect beta GLM: re_list / spatial / ",
           "weights / offset are not supported (they are Laplace-path only).",
           call. = FALSE)
    }
    return(tulpa_nuts_beta(
      y = y, X = X,
      beta_prior = beta_prior %||% .tulpa_default_beta_prior("laplace"),
      control = control))
  }
  if (!is.numeric(phi_bounds) || length(phi_bounds) != 2L ||
      any(!is.finite(phi_bounds)) || phi_bounds[1] <= 0 ||
      phi_bounds[2] <= phi_bounds[1]) {
    stop("`phi_bounds` must be a positive, increasing length-2 vector.",
         call. = FALSE)
  }

  .check_scalar(outer_tol, "outer_tol", positive = TRUE)
  fit_at <- function(phi, hessian = FALSE) {
    tulpa_laplace(
      y = y, n_trials = NULL, X = X, re_list = re_list,
      family = "beta", phi = phi, spatial = spatial,
      weights = weights, offset = offset,
      max_iter = max_iter, tol = tol, n_threads = n_threads,
      return_hessian = hessian, beta_prior = beta_prior
    )
  }

  if (is.null(phi_init)) {
    # Method-of-moments warm start from the intercept-only mean.
    mu0  <- mean(y)
    v0   <- stats::var(y)
    phi0 <- if (is.finite(v0)) {
      max(mu0 * (1 - mu0) / max(v0, 1e-8) - 1, 1)
    } else {
      exp(mean(log(phi_bounds)))
    }
    phi_init <- min(max(phi0, phi_bounds[1]), phi_bounds[2])
  } else if (!.is_scalar_num(phi_init) || phi_init < phi_bounds[1] ||
             phi_init > phi_bounds[2]) {
    stop("`phi_init` must be a finite precision within `phi_bounds`.", call. = FALSE)
  }

  trace <- list()
  obj <- function(log_phi) {
    phi <- exp(log_phi)
    fit <- tryCatch(fit_at(phi), error = function(e) NULL)
    lm  <- if (is.null(fit)) -Inf else fit$log_marginal
    trace[[length(trace) + 1L]] <<- c(phi = phi, log_marginal = lm)
    if (!is.finite(lm)) Inf else -lm
  }

  initial <- obj(log(phi_init))
  op <- stats::optim(
    par     = log(phi_init),
    fn      = obj,
    method  = "Brent",
    lower   = log(phi_bounds[1]),
    upper   = log(phi_bounds[2]),
    control = list(reltol = outer_tol)
  )
  phi_hat <- if (initial < op$value) phi_init else exp(op$par)
  fit <- fit_at(phi_hat, hessian = TRUE)
  fit$phi <- phi_hat
  fit$phi_trace <- do.call(rbind, trace)
  fit$phi_converged <- op$convergence == 0L && is.finite(fit$log_marginal)
  fit
}
