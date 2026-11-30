#' Metropolis-adjusted Langevin algorithm (MALA)
#'
#' @description
#' Sample from a posterior using MALA: a Langevin proposal driven by
#' the gradient of the log posterior, corrected by a Metropolis-
#' Hastings accept/reject step. Each iteration is one log-posterior +
#' one gradient evaluation. The natural stepping stone between
#' random-walk MH and HMC: cheaper per iteration than HMC (no leapfrog
#' integration), better-mixing than RWMH because the drift term moves
#' toward higher density.
#'
#' Step size `epsilon` is adapted via dual averaging during warmup to
#' target an acceptance rate of 0.574 (Roberts & Rosenthal 1998 optimal
#' for high-dimensional Gaussians).
#'
#' @section Tier:
#' Tier 1 (Exact) for the supplied `log_posterior`. The MH ratio must use
#' the true density for posterior exactness. A Laplace, EP or VI density
#' supplied here remains an approximate target after the MH step.
#' Mixing depends on whether the gradient gives useful local geometry --
#' poor for posteriors with very different scales across dimensions
#' (use a preconditioner or HMC instead).
#'
#' @param log_posterior Function `function(theta) -> numeric` returning
#'   the *unnormalized* log posterior.
#' @param grad_log_posterior Function `function(theta) -> numeric vector`
#'   returning the gradient at `theta`.
#' @param init Numeric vector: initial state (must give finite
#'   log_posterior).
#' @param n_iter Total iterations including warmup (default 2000).
#' @param warmup Warmup iterations (step-size adaptation + discarded;
#'   default `n_iter / 2`).
#' @param epsilon Initial step size (default 0.1). Adapted during warmup.
#' @param target_accept Target acceptance during warmup adaptation
#'   (default 0.574, the Roberts & Rosenthal 1998 optimum).
#' @param mass_diag Optional preconditioner: a length-`d` vector of
#'   per-dimension **variances**, used as the diagonal inverse-mass
#'   `M^-1`. The proposal is
#'   `N(theta + (eps^2/2) * M^-1 * grad, eps^2 * M^-1)`, so entry `j`
#'   scales the proposal variance along dimension `j` and the noise
#'   standard deviation is `eps * sqrt(mass_diag[j])`. Default
#'   `rep(1, d)`. For posteriors with very different scales across
#'   dimensions, set this to (an estimate of) the posterior variances,
#'   i.e. the squared posterior SDs.
#' @param mass_matrix Optional dense preconditioner: a `d x d` symmetric
#'   positive-definite inverse mass `M^-1`, typically (an estimate of) the
#'   posterior covariance. The proposal is then
#'   `N(theta + (eps^2/2) * M^-1 * grad, eps^2 * M^-1)`, which also reaches the
#'   correlations a diagonal cannot: in a random-effect model the fixed
#'   intercept and the group effects are strongly correlated a posteriori, and
#'   an identity or diagonal metric crosses that ridge at the rate of its
#'   narrowest direction. Supply at most one of `mass_diag` / `mass_matrix`.
#' @param thin Keep every `thin`-th post-warmup sample (default 1).
#' @param seed Optional integer RNG seed. Scoped to this call: the caller's
#'   `.Random.seed` is restored on exit, so two calls with the same `seed`
#'   give identical draws regardless of the surrounding RNG stream.
#' @param verbose Print acceptance + step-size summary at end (default
#'   FALSE).
#'
#' @return A list with class `tulpa_fit` carrying:
#'   * `draws`: post-warmup draws.
#'   * `means`, `n_params`, `n_samples`, `log_prob`.
#'   * `accept_prob`: per-iteration accepted indicators (post-warmup).
#'   * `mean_accept`: post-warmup acceptance rate.
#'   * `epsilon`: final adapted step size.
#'   * `inference_mode`: `"exact"`.
#'   * `inference_tier`: `1L`.
#'   * `backend`: `"mala"`.
#'
#' @references
#' Roberts, G. O., & Tweedie, R. L. (1996). Exponential convergence of
#' Langevin distributions and their discrete approximations.
#' *Bernoulli*, 2(4), 341-363.
#'
#' Roberts, G. O., & Rosenthal, J. S. (1998). Optimal scaling of
#' discrete approximations to Langevin diffusions. *JRSS B*, 60(1),
#' 255-268.
#'
#' @examples
#' log_post <- function(t) -0.5 * sum((t - c(1, 2))^2)
#' grad <- function(t) -(t - c(1, 2))
#' fit <- mala(log_post, grad, init = c(0, 0), n_iter = 1000)
#' colMeans(fit$draws)  # near c(1, 2)
#' fit$mean_accept      # should adapt toward 0.574
#'
#' @export
mala <- function(log_posterior,
                 grad_log_posterior,
                 init,
                 n_iter = 2000L,
                 warmup = n_iter %/% 2L,
                 epsilon = 0.1,
                 target_accept = 0.574,
                 mass_diag = NULL,
                 mass_matrix = NULL,
                 thin = 1L,
                 seed = NULL,
                 verbose = FALSE) {

  if (!is.function(log_posterior) || !is.function(grad_log_posterior)) {
    stop("`log_posterior` and `grad_log_posterior` must be functions.",
         call. = FALSE)
  }
  .seed_scoped(seed)
  d <- length(init)
  .check_run_length(n_iter, warmup, "mala")
  thin <- .check_count(thin, "thin")
  .check_scalar(epsilon, "epsilon", positive = TRUE)
  .check_unit_interval(target_accept, "target_accept")

  if (!is.null(mass_diag) && !is.null(mass_matrix)) {
    stop("Supply at most one of `mass_diag` and `mass_matrix`.", call. = FALSE)
  }
  # The inverse mass enters three places -- the drift, the noise, and the
  # proposal density's whitening -- and the diagonal and dense metrics differ
  # only in how each is applied, so both reduce to the same three closures.
  if (!is.null(mass_matrix)) {
    mass_matrix <- as.matrix(mass_matrix)
    if (!identical(dim(mass_matrix), c(d, d)) || !is.numeric(mass_matrix) ||
        any(!is.finite(mass_matrix))) {
      stop("`mass_matrix` must be a finite d x d matrix.", call. = FALSE)
    }
    if (!isSymmetric(mass_matrix, check.attributes = FALSE)) {
      stop("`mass_matrix` must be symmetric positive definite.", call. = FALSE)
    }
    mass_matrix <- 0.5 * mass_matrix + 0.5 * t(mass_matrix)
    R_chol <- tryCatch(chol(mass_matrix), error = function(e) NULL)
    if (is.null(R_chol)) {
      stop("`mass_matrix` must be symmetric positive definite.", call. = FALSE)
    }
    L_mass <- t(R_chol)
    apply_minv <- function(v) drop(mass_matrix %*% v)
    apply_half <- function(z) drop(L_mass %*% z)
    whiten     <- function(r) forwardsolve(L_mass, r)
  } else {
    if (is.null(mass_diag)) mass_diag <- rep(1, d)
    if (!is.numeric(mass_diag) || !is.null(dim(mass_diag)) ||
        length(mass_diag) != d || any(!is.finite(mass_diag) | mass_diag <= 0)) {
      stop("`mass_diag` must be a positive vector of length d.",
           call. = FALSE)
    }
    # Diagonal inverse mass: a variance per dimension, so the proposal noise
    # scale is eps * sqrt(M_inv).
    apply_minv <- function(v) mass_diag * v
    apply_half <- function(z) sqrt(mass_diag) * z
    whiten     <- function(r) r / sqrt(mass_diag)
  }

  # The gradient enters the drift elementwise against d-vectors, so a short
  # return value was recycled and the chain ran on a wrong drift in silence
  # (gcol33/tulpa#886). Checked at every evaluation: a gradient can change
  # shape with its argument.
  grad_at <- function(th) {
    g <- grad_log_posterior(th)
    if (!is.numeric(g) || length(g) != d) {
      stop(sprintf(paste0(
        "`grad_log_posterior()` must return a numeric vector of length %d ",
        "(one entry per element of `init`); got %s of length %d."),
        d, class(g)[1L], length(g)), call. = FALSE)
    }
    as.numeric(g)
  }

  theta <- as.numeric(init)
  log_p_curr <- log_posterior(theta)
  if (!is.numeric(log_p_curr) || length(log_p_curr) != 1L ||
      !is.finite(log_p_curr)) {
    stop("`log_posterior(init)` is not finite.", call. = FALSE)
  }
  grad_curr <- grad_at(theta)
  if (!all(is.finite(grad_curr))) {
    stop("`grad_log_posterior(init)` is not finite.", call. = FALSE)
  }

  draws_all <- matrix(NA_real_, nrow = n_iter, ncol = d)
  log_prob_all <- numeric(n_iter)
  accept_all <- logical(n_iter)
  alpha_all <- numeric(n_iter)

  # Dual-averaging adaptation (Hoffman & Gelman 2014, eqn 6) on
  # log_eps. Same scheme as our NUTS warmup; here we target the MH
  # acceptance directly.
  log_eps <- log(epsilon)
  log_eps_bar <- log_eps
  H_bar <- 0
  mu <- log(10 * epsilon)
  gamma <- 0.05
  t0 <- 10
  kappa <- 0.75

  # MALA proposal density q(theta' | theta), up to the metric's log-determinant
  # (the same in both directions, so it cancels in the MH ratio).
  # theta' ~ N(theta + (eps^2/2) * M_inv * grad, eps^2 * M_inv)
  log_q <- function(to, from, grad_from, eps) {
    drift <- from + 0.5 * eps^2 * apply_minv(grad_from)
    z <- whiten(to - drift) / eps
    -0.5 * d * log(2 * pi) - d * log(eps) - 0.5 * sum(z^2)
  }

  for (t in seq_len(n_iter)) {
    eps <- exp(log_eps)
    z <- rnorm(d)
    prop <- theta + 0.5 * eps^2 * apply_minv(grad_curr) +
      eps * apply_half(z)

    log_p_prop <- log_posterior(prop)
    if (!is.finite(log_p_prop)) {
      # Rejected outright, so the reverse proposal density is never needed and
      # the gradient at `prop` is not evaluated.
      log_alpha <- -Inf
      grad_prop <- grad_curr
    } else {
      grad_prop <- grad_at(prop)
      log_alpha <- (log_p_prop + log_q(theta, prop, grad_prop, eps)) -
        (log_p_curr + log_q(prop, theta, grad_curr, eps))
    }

    accepted <- log(stats::runif(1L)) < log_alpha
    if (accepted) {
      theta <- prop
      log_p_curr <- log_p_prop
      grad_curr <- grad_prop
    }
    draws_all[t, ] <- theta
    log_prob_all[t] <- log_p_curr
    accept_all[t] <- accepted
    alpha_all[t] <- min(1, exp(log_alpha))

    if (t <= warmup) {
      eta <- 1 / (t + t0)
      H_bar <- (1 - eta) * H_bar +
        eta * (target_accept - alpha_all[t])
      log_eps <- mu - sqrt(t) / gamma * H_bar
      eta_bar <- t^(-kappa)
      log_eps_bar <- eta_bar * log_eps + (1 - eta_bar) * log_eps_bar
      if (t == warmup) log_eps <- log_eps_bar
    }
  }

  keep_idx <- seq.int(warmup + 1L, n_iter, by = thin)
  draws <- draws_all[keep_idx, , drop = FALSE]
  log_prob <- log_prob_all[keep_idx]
  accept_kept <- accept_all[keep_idx]
  mean_accept <- mean(accept_kept)

  if (verbose) {
    cat(sprintf("mala: epsilon = %.4f (adapted), accept = %.3f\n",
                exp(log_eps), mean_accept))
  }

  fit <- list(
    draws = draws,
    means = colMeans(draws),
    n_params = d,
    n_samples = nrow(draws),
    log_prob = log_prob,
    accept_prob = accept_kept,
    mean_accept = mean_accept,
    epsilon = exp(log_eps),
    mass_diag = mass_diag,
    mass_matrix = mass_matrix,
    inference_mode = "exact",
    inference_tier = 1L,
    backend = "mala"
  )
  .finalize_fit(fit, param_names = names(init))
}
