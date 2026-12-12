#' Fit a beta-regression model via NUTS (joint sampling of beta + log_phi)
#'
#' @description
#' Bayesian counterpart to [tulpa_laplace_beta()]. Routes the Beta GLM
#' through tulpa's full NUTS backend via the generic `LikelihoodSpec`
#' interface. NUTS samples the log precision and regression coefficients
#' jointly. The coefficient draws include uncertainty in the precision.
#'
#' Mean-precision parameterisation, default logit link:
#' `y_i ~ Beta(mu_i * phi, (1 - mu_i) * phi)` with
#' `mu_i = 1 / (1 + exp(-eta_i))` and `eta_i = X_i %*% beta`.
#'
#' @param y Response vector, strictly in `(0, 1)`.
#' @param X Fixed-effects design matrix.
#' @param beta_prior Fixed-effect prior as `list(mean, sd)`: a mean-zero
#'   (`mean = 0`) Gaussian on each coefficient with SD `sd` (default
#'   the engine default, `prior_normal(0, 2.5)`).
#' @param log_phi_prior_sd Prior SD on `log(phi)`
#'   (`log_phi ~ N(0, log_phi_prior_sd)`). Default `3` (very weak;
#'   covers `phi` from ~0.001 to ~1000 within +-2 SD).
#' @param log_phi_init Starting value for `log(phi)`. Default `0`
#'   (i.e. `phi = 1`); a method-of-moments warm start can speed warmup
#'   in highly concentrated regimes.
#' @template device
#' @param control A named list of numerical / sampler knobs (statistical
#'   arguments stay in the signature): `n_iter` (default 2000), `n_warmup`
#'   (default 1000), `max_treedepth` (default 10), `adapt_delta` (default 0.8),
#'   `seed` (`NULL` draws from the session RNG), `verbose` (default FALSE).
#'
#' @return A `tulpa_fit` object with:
#'   * `draws` -- `n_samples x (p + 1)` matrix of post-warmup draws,
#'     columns named from `colnames(X)` (falling back to `beta[1] ...
#'     beta[p]`) then `log_phi`.
#'   * `means` -- posterior means.
#'   * `phi_summary` -- posterior mean / median / quantiles of
#'     `phi = exp(log_phi)`.
#'   * `accept_prob`, `divergent`, `treedepth`, `epsilon` -- NUTS
#'     diagnostics from the underlying chain.
#'
#' @seealso [tulpa_laplace_beta()] for the Laplace + Brent point
#'   estimate; [tulpa_laplace()] for the underlying Laplace engine.
#'
#' @examples
#' set.seed(1)
#' n <- 150L
#' X <- cbind(1, rnorm(n))
#' mu <- plogis(X %*% c(0.2, 0.7)); phi <- 8
#' y <- rbeta(n, mu * phi, (1 - mu) * phi)
#' \donttest{
#' fit <- tulpa_nuts_beta(y, X, control = list(n_iter = 500L, n_warmup = 250L))
#' colMeans(fit$draws)
#' }
#' @export
tulpa_nuts_beta <- function(y, X,
                            beta_prior       = .tulpa_default_beta_prior("beta_nuts"),
                            log_phi_prior_sd = 3,
                            log_phi_init     = 0,
                            control          = list()) {

  tulpa_check_control(control, .CONTROL_KEYS$nuts_beta, "tulpa_nuts_beta")
  .device_session <- .device_start(control)
  on.exit(cpp_device_end(.device_session), add = TRUE)
  stopifnot(is.numeric(y), is.matrix(X), nrow(X) == length(y))
  .assert_finite_model_inputs(X, y)
  .validate_family_support("beta", y)
  sigma_beta <- .beta_prior_ridge_sd(beta_prior, .tulpa_prior_sd("beta_nuts"))
  .check_scalar(log_phi_prior_sd, "log_phi_prior_sd", positive = TRUE)
  .check_scalar(log_phi_init, "log_phi_init")
  n_iter   <- control$n_iter %||% 2000L
  n_warmup <- control$n_warmup %||% 1000L
  .check_run_length(n_iter, n_warmup, "tulpa_nuts_beta",
                    warmup_name = "n_warmup")

  res <- cpp_tulpa_fit_beta_nuts(
    y_r              = as.numeric(y),
    X_r              = X,
    sigma_beta       = sigma_beta,
    log_phi_prior_sd = log_phi_prior_sd,
    log_phi_init     = log_phi_init,
    n_iter           = as.integer(n_iter),
    n_warmup         = as.integer(n_warmup),
    max_treedepth    = .check_count(control$max_treedepth %||% 10L, "control$max_treedepth"),
    adapt_delta      = .check_unit_interval(control$adapt_delta %||% 0.8, "control$adapt_delta"),
    seed             = as.integer(control$seed %||% sample.int(.Machine$integer.max, 1L)),
    verbose          = isTRUE(control$verbose)
  )

  p <- ncol(X)
  res <- .nuts_name_fixed_effects(res, colnames(X), p)

  res <- .nuts_attach_phi(res, "beta")

  .finalize_fit(res, backend = "hmc_beta_nuts", draws_kind = "chain",
               n_fixed = p, fixed_names = colnames(res$draws)[seq_len(p)],
               param_names = colnames(res$draws),
               data = list(y = y, model_matrix = X, family = "beta",
                          phi = unname(res$phi_summary["mean"])))
}

# The beta and SPDE samplers store log dispersion after the fixed effects.
# A covariate may itself be named log_phi.
.nuts_phi <- function(draws, family) {
  idx <- which(colnames(draws) == "log_phi")
  if (!length(idx)) stop("Missing log_phi in the dispersion sampler draws.", call. = FALSE)
  natural <- exp(draws[, idx[length(idx)]])
  list(natural = natural, phi = if (family == "gaussian") natural^2 else natural)
}

# The beta and SPDE fits record a natural-scale summary of a log coordinate.
# Other samplers supply dispersion draws directly on the likelihood scale.
.sampled_phi <- function(object, family) {
  if (!is.null(object[["phi_summary"]])) return(.nuts_phi(object$draws, family)$phi)
  object[["phi_draws"]]
}

.nuts_summary <- function(x) {
  c(mean = mean(x), median = stats::median(x),
    q05 = unname(stats::quantile(x, 0.05)), q95 = unname(stats::quantile(x, 0.95)))
}

.nuts_attach_phi <- function(res, family) {
  dispersion <- .nuts_phi(res$draws, family)
  res$phi_draws <- dispersion$phi
  res$phi_summary <- .nuts_summary(dispersion$natural)
  res
}
