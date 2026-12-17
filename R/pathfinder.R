#' Pathfinder: quasi-Newton variational inference
#'
#' @description
#' Pathfinder (Zhang, Carpenter, Gelman, Vehtari 2022) runs L-BFGS from
#' `init` and, at every point of the optimization path, builds a Gaussian
#' whose covariance is the L-BFGS inverse-Hessian estimate there and whose
#' mean is the quasi-Newton step from that point. It scores each Gaussian by
#' a Monte-Carlo estimate of the evidence lower bound (ELBO) and returns
#' draws from the best one. On a skewed or heavy-tailed target the best
#' Gaussian is often centred away from the mode, which is what distinguishes
#' it from a Laplace approximation.
#'
#' With `n_paths > 1` this is multi-path Pathfinder: the single-path
#' algorithm runs from each start, and the pooled draws are importance
#' resampled with Pareto-smoothed weights ([tulpa_psis()]), so the result
#' approximates the target by a mixture of the paths' Gaussians and a path
#' stuck in a minor mode receives little weight.
#'
#' Cheap and derivative-only: meant as an HMC warm-start, an initialiser for
#' [imh_laplace()], or a quick look at the posterior.
#'
#' @section Algorithm:
#' The steps follow the paper's Algorithms 1-5: an L-BFGS path with a
#' strong-Wolfe line search (constants `c1 = 1e-4`, `c2 = 0.9`); the
#' diagonal inverse-Hessian recovery of Algorithm 3, which keeps the update
#' pair `(s, z)` when `s'z > 1e-12 |z|^2` (the condition in the paper's
#' Algorithm 7 and the authors' code; Algorithm 3 prints it reversed); the
#' factored covariance `diag(alpha) + beta gamma beta'` of equation (1),
#' sampled through a thin QR and a Cholesky factor (Algorithm 4); and
#' Pareto-smoothed importance resampling across paths (Algorithm 5). A path
#' point with no accepted update pair yet carries no curvature estimate and
#' is not scored, as in the authors' implementation. All paths start at the
#' same `init` unless `init` is a matrix with one row per path.
#'
#' @section Tier:
#' Tier 2 (Structured). The output approximates the posterior by Gaussians,
#' not samples from the exact posterior. Pair with [imh_laplace()] for an
#' exact-tier upgrade when its acceptance ratio evaluates the true density.
#'
#' @param log_posterior Function `function(theta) -> numeric` returning
#'   the *unnormalized* log posterior at `theta`. A point where it errors or
#'   returns `NaN` is read as outside the support (log density `-Inf`).
#' @param init Numeric vector: the start of every path, where
#'   `log_posterior` must be finite. A matrix with `n_paths` rows gives each
#'   path its own start.
#' @param grad_log_posterior Optional function returning the gradient
#'   of `log_posterior` at `theta`. If `NULL`, gradients are central
#'   differences with step 1e-3 in each coordinate.
#' @param n_draws Number of draws returned (default 1000). Each path draws
#'   this many from its best Gaussian; with several paths, `n_draws` are
#'   resampled from the pool.
#' @param n_paths Number of Pathfinder runs (default 1, single-path).
#' @param history_size Number of L-BFGS update pairs used for the
#'   inverse-Hessian estimate (`J`, default 6 as in the paper).
#' @param n_elbo_draws Monte-Carlo draws per ELBO estimate along the path
#'   (`K`, default 5 as in the paper).
#' @param max_iter L-BFGS iteration cap per path (default 1000).
#' @param tol Relative tolerance on the change of the log density between
#'   L-BFGS iterations (default 1e-13 as in the paper).
#' @param seed Optional integer RNG seed. Scoped to this call: the caller's
#'   `.Random.seed` is restored on exit, so two calls with the same `seed`
#'   give identical draws regardless of the surrounding RNG stream.
#' @param verbose Print a per-path summary (default FALSE).
#'
#' @return A list with class `tulpa_fit` carrying:
#'   * `draws`: `n_draws x d` matrix of draws.
#'   * `means`: column means of `draws`.
#'   * `mode`: the last L-BFGS iterate of the path that reached the highest
#'     log density.
#'   * `mean`, `cov`: with one path, the mean and covariance of the selected
#'     Gaussian; with several, the mean and covariance of the resampled draws.
#'   * `elbo`: with one path, the Monte-Carlo ELBO `E_q[log p - log q]` over
#'     the returned draws (`-Inf` if a draw falls outside the support); with
#'     several, the largest of the paths' ELBOs.
#'   * `log_prob`: `log_posterior` at the returned draws.
#'   * `paths`: per path, the selected iteration, its ELBO, the ELBO
#'     estimates along the path (`path_elbo`, `NA` where a point was not
#'     scored), the L-BFGS iteration count, the convergence flag and
#'     `stop_reason`: `"tolerance"`, `"zero_gradient"`, `"line_search"` (no
#'     step met the Wolfe conditions, common near the optimum with
#'     central-difference gradients) or `"max_iter"`.
#'   * `psis`: the Pareto-smoothed importance-sampling diagnostic of the
#'     returned draws against the target (`pareto_k`, `is_ess`).
#'   * `n_iter`: total L-BFGS iterations; `converged`: every path stopped on
#'     the tolerance or a zero gradient; `n_evals`: log-density evaluations.
#'   * `inference_mode`: `"structured"`, `inference_tier`: `2L`,
#'     `backend`: `"pathfinder"`.
#'
#' @references
#' Zhang, L., Carpenter, B., Gelman, A., & Vehtari, A. (2022).
#' Pathfinder: parallel quasi-Newton variational inference.
#' *Journal of Machine Learning Research*, 23(306), 1-49.
#'
#' Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization*, 2nd ed.,
#' Algorithms 3.5, 3.6 (strong-Wolfe line search) and 7.4 (L-BFGS
#' two-loop recursion). Springer.
#'
#' @seealso [imh_laplace()] for an exact-tier MH with a Student-t
#'   proposal at the mode; [tulpa_psis()] for the importance-sampling
#'   diagnostic; [bridge_sampling()] for marginal-likelihood estimation on
#'   the resulting draws.
#'
#' @examples
#' # Toy: 2-D conjugate normal.
#' y <- c(0.5, -0.7)
#' log_post <- function(t) {
#'   sum(dnorm(y, t, 1, log = TRUE)) +
#'     sum(dnorm(t, 0, sqrt(10), log = TRUE))
#' }
#' pf <- pathfinder(log_post, init = c(2, 2), n_draws = 2000, seed = 1)
#' pf$mean      # near c(0.45, -0.64)
#' pf$elbo
#'
#' @export
pathfinder <- function(log_posterior,
                       init,
                       grad_log_posterior = NULL,
                       n_draws = 1000L,
                       n_paths = 1L,
                       history_size = 6L,
                       n_elbo_draws = 5L,
                       max_iter = 1000L,
                       tol = 1e-13,
                       seed = NULL,
                       verbose = FALSE) {

  if (!is.function(log_posterior)) {
    stop("`log_posterior` must be a function(theta) -> numeric.",
         call. = FALSE)
  }
  .check_count(n_draws, "n_draws", min = 2L)
  .check_count(n_paths, "n_paths")
  .check_count(history_size, "history_size")
  .check_count(n_elbo_draws, "n_elbo_draws")
  .check_count(max_iter, "max_iter")
  .check_scalar(tol, "tol", positive = TRUE)
  n_draws <- as.integer(n_draws); n_paths <- as.integer(n_paths)

  inits <- if (is.matrix(init)) init else
    matrix(as.numeric(init), nrow = n_paths, ncol = length(init), byrow = TRUE)
  if (nrow(inits) != n_paths) {
    stop(sprintf("`init` has %d rows; a matrix `init` needs one row per path (%d).",
                 nrow(inits), n_paths), call. = FALSE)
  }
  d <- ncol(inits)
  if (d < 1L || !all(is.finite(inits))) {
    stop("`init` must be a finite numeric vector or matrix.", call. = FALSE)
  }
  par_names <- if (is.matrix(init)) colnames(init) else names(init)
  .seed_scoped(seed)

  target <- .pf_target(log_posterior, grad_log_posterior, d)
  for (i in seq_len(n_paths)) {
    if (!is.finite(target$lp(inits[i, ]))) {
      stop("`log_posterior(init)` is not finite; pick a different init.",
           call. = FALSE)
    }
  }

  runs <- lapply(seq_len(n_paths), function(i) {
    .pf_single_path(target, inits[i, ], n_draws, as.integer(history_size),
                    as.integer(n_elbo_draws), as.integer(max_iter), tol)
  })
  ok <- vapply(runs, function(r) !is.null(r$draws), logical(1L))
  if (!any(ok)) {
    stop("Pathfinder found no curvature estimate along any L-BFGS path: ",
         "every path stopped before an update pair passed the curvature ",
         "check (a start at the mode, or a flat or non-smooth log density). ",
         "Start away from the mode or check `grad_log_posterior`.",
         call. = FALSE)
  }

  if (n_paths == 1L) {
    best <- runs[[1L]]
    draws <- best$draws
    log_p <- best$log_p
    log_q <- best$log_q
    mean_out <- best$mean
    cov_out <- best$cov
    elbo <- mean(log_p - log_q)
    if (is.nan(elbo)) elbo <- -Inf
  } else {
    pool <- runs[ok]
    all_draws <- do.call(rbind, lapply(pool, `[[`, "draws"))
    all_lp <- unlist(lapply(pool, `[[`, "log_p"))
    all_lq <- unlist(lapply(pool, `[[`, "log_q"))
    ratio <- all_lp - all_lq
    if (all(ratio == -Inf)) {
      stop("Every Pathfinder draw falls outside the support of `log_posterior`.",
           call. = FALSE)
    }
    w <- exp(tulpa_psis(ratio)$log_weights)
    pick <- sample.int(length(w), n_draws, replace = TRUE, prob = w)
    draws <- all_draws[pick, , drop = FALSE]
    log_p <- all_lp[pick]
    log_q <- all_lq[pick]
    mean_out <- colMeans(draws)
    cov_out <- stats::cov(draws)
    elbo <- max(vapply(pool, `[[`, numeric(1L), "elbo"))
  }

  ratio <- log_p - log_q
  psis <- if (any(ratio > -Inf)) tulpa_psis(ratio) else
    list(pareto_k = Inf, is_ess = 0)
  mode_run <- runs[[which.max(vapply(runs, `[[`, numeric(1L), "lp_last"))]]

  if (verbose) {
    for (i in seq_along(runs)) {
      r <- runs[[i]]
      cat(sprintf(paste0("pathfinder path %d: %d L-BFGS iterations (stopped: %s), ",
                         "selected iteration %s, ELBO %.3f\n"),
                  i, r$n_iter, r$stop_reason,
                  if (is.na(r$l_star)) "none" else r$l_star, r$elbo))
    }
    cat(sprintf("pathfinder: PSIS pareto_k %.2f\n", psis$pareto_k))
  }

  colnames(draws) <- par_names
  fit <- list(
    draws = draws,
    means = colMeans(draws),
    n_params = d,
    n_samples = nrow(draws),
    mode = stats::setNames(mode_run$theta_last, par_names),
    mean = stats::setNames(mean_out, par_names),
    cov = cov_out,
    elbo = elbo,
    log_prob = log_p,
    paths = lapply(runs, function(r) {
      r[c("l_star", "elbo", "path_elbo", "n_iter", "converged", "stop_reason")]
    }),
    psis = list(pareto_k = psis$pareto_k, is_ess = psis$is_ess),
    n_iter = sum(vapply(runs, `[[`, integer(1L), "n_iter")),
    converged = all(vapply(runs, `[[`, logical(1L), "converged")),
    n_evals = target$n_evals(),
    inference_mode = "structured",
    inference_tier = 2L,
    backend = "pathfinder"
  )
  if (!is.null(par_names)) dimnames(fit$cov) <- list(par_names, par_names)
  .finalize_fit(fit, param_names = par_names)
}

# The target as Pathfinder reads it: `lp()` with an error or NaN read as
# outside the support, `grad()` checked for shape, central differences when
# no gradient is supplied, and a running count of density evaluations.
.pf_target <- function(log_posterior, grad_log_posterior, d) {
  n <- 0L
  lp <- function(theta) {
    n <<- n + 1L
    v <- tryCatch(log_posterior(theta), error = function(e) NaN)
    if (!is.numeric(v) || length(v) != 1L) {
      stop("`log_posterior()` must return a single number.", call. = FALSE)
    }
    if (is.nan(v)) -Inf else as.numeric(v)
  }
  h <- .pf_setting("ndeps")
  grad <- if (!is.null(grad_log_posterior)) {
    function(theta) {
      g <- grad_log_posterior(theta)
      if (!is.numeric(g) || length(g) != d) {
        stop(sprintf(paste0(
          "`grad_log_posterior()` must return a numeric vector of length %d ",
          "(one entry per element of `init`); got %s of length %d."),
          d, class(g)[1L], length(g)), call. = FALSE)
      }
      as.numeric(g)
    }
  } else {
    function(theta) {
      vapply(seq_len(d), function(j) {
        e <- numeric(d); e[j] <- h
        (lp(theta + e) - lp(theta - e)) / (2 * h)
      }, numeric(1L))
    }
  }
  list(lp = lp, grad = grad, n_evals = function() n)
}

.pf_setting <- function(par) {
  .settings_get(.PATHFINDER, par, "Pathfinder setting", "tulpa.pathfinder.")
}

# One Pathfinder run (Algorithm 1): the L-BFGS path, the diagonal recovery,
# an ELBO estimate at every scored path point, and `n_draws` draws from the
# best Gaussian. `draws` is NULL when no path point could be scored.
.pf_single_path <- function(target, theta0, n_draws, J, K, max_iter, tol) {
  path <- .pf_lbfgs(target, theta0, J, max_iter, tol)
  L <- nrow(path$theta) - 1L
  rec <- .pf_alpha_recover(path$theta, path$grad)
  path_elbo <- rep(NA_real_, L)
  approx <- vector("list", L)
  for (l in seq_len(L)) {
    keep <- which(rec$xi[seq_len(l)])
    if (!length(keep)) next
    keep <- utils::tail(keep, J)
    g <- .pf_gaussian(path$theta[l + 1L, ], path$grad[l + 1L, ],
                      rec$alpha[l, ], rec$s[keep, , drop = FALSE],
                      rec$z[keep, , drop = FALSE])
    if (is.null(g)) {
      path_elbo[l] <- -Inf
      next
    }
    smp <- .pf_draw(g, K)
    lp <- apply(smp$phi, 1L, target$lp)
    e <- mean(lp - smp$log_q)
    path_elbo[l] <- if (is.nan(e)) -Inf else e
    approx[[l]] <- g
  }
  base <- list(path_elbo = path_elbo, n_iter = L, converged = path$converged,
               stop_reason = path$stop_reason,
               theta_last = path$theta[L + 1L, ],
               lp_last = path$lp[L + 1L])
  scored <- which(!is.na(path_elbo) & !vapply(approx, is.null, logical(1L)))
  if (!length(scored)) {
    return(c(base, list(l_star = NA_integer_, elbo = -Inf, draws = NULL)))
  }
  l_star <- scored[which.max(path_elbo[scored])]
  g <- approx[[l_star]]
  smp <- .pf_draw(g, n_draws)
  log_p <- apply(smp$phi, 1L, target$lp)
  c(base, list(l_star = l_star, elbo = path_elbo[l_star],
               draws = smp$phi, log_p = log_p, log_q = smp$log_q,
               mean = g$mu, cov = g$cov))
}

# L-BFGS maximising the log density, recording every iterate and its
# gradient. Search direction by the two-loop recursion (Nocedal & Wright,
# Algorithm 7.4) with initial scaling s'y / y'y; a pair enters the memory
# when s'z > eps |z|^2 (Byrd, Lu, Nocedal & Zhu 1995, condition 3.9). Stops
# when the relative change of the log density falls below `tol`, when the
# line search finds no acceptable step, or after `max_iter` iterations.
.pf_lbfgs <- function(target, theta0, J, max_iter, tol) {
  eps <- .pf_setting("lbfgs_pair_eps")
  theta <- theta0
  lp <- target$lp(theta)
  g <- target$grad(theta)
  thetas <- list(theta); grads <- list(g); lps <- lp
  S <- list(); Y <- list()
  stop_reason <- "max_iter"
  for (it in seq_len(max_iter)) {
    if (!any(g != 0)) {
      stop_reason <- "zero_gradient"
      break
    }
    dir <- .pf_two_loop(g, S, Y)
    if (sum(dir * g) <= 0) dir <- g
    ls <- .pf_wolfe_search(target, theta, lp, g, dir)
    if (is.null(ls)) {
      stop_reason <- "line_search"
      break
    }
    s <- ls$theta - theta
    z <- g - ls$grad
    rel <- abs(ls$lp - lp)
    theta <- ls$theta; lp <- ls$lp; g <- ls$grad
    thetas[[length(thetas) + 1L]] <- theta
    grads[[length(grads) + 1L]] <- g
    lps <- c(lps, lp)
    if (sum(s * z) > eps * sum(z * z)) {
      S[[length(S) + 1L]] <- s; Y[[length(Y) + 1L]] <- z
      if (length(S) > J) { S <- S[-1L]; Y <- Y[-1L] }
    }
    if (rel < tol * abs(lps[length(lps) - 1L])) {
      stop_reason <- "tolerance"
      break
    }
  }
  list(theta = do.call(rbind, thetas), grad = do.call(rbind, grads),
       lp = lps, stop_reason = stop_reason,
       converged = stop_reason %in% c("tolerance", "zero_gradient"))
}

# Ascent direction H g for the inverse-Hessian estimate H held in the pairs
# (s_j, y_j), y_j the change of the gradient of -log p.
.pf_two_loop <- function(g, S, Y) {
  m <- length(S)
  if (!m) return(g)
  q <- g
  a <- numeric(m)
  rho <- vapply(seq_len(m), function(j) 1 / sum(S[[j]] * Y[[j]]), numeric(1L))
  for (j in rev(seq_len(m))) {
    a[j] <- rho[j] * sum(S[[j]] * q)
    q <- q - a[j] * Y[[j]]
  }
  r <- q * sum(S[[m]] * Y[[m]]) / sum(Y[[m]] * Y[[m]])
  for (j in seq_len(m)) {
    b <- rho[j] * sum(Y[[j]] * r)
    r <- r + S[[j]] * (a[j] - b)
  }
  r
}

# Strong-Wolfe line search on phi(t) = -log p(theta + t dir) (Nocedal &
# Wright, Algorithms 3.5 and 3.6), with c1 and c2 from Pathfinder's
# Algorithm 7. A trial point outside the support counts as violating the
# sufficient-decrease condition. Returns the accepted point, or NULL when no
# acceptable step is found within the evaluation budget.
.pf_wolfe_search <- function(target, theta, lp0, g0, dir) {
  c1 <- .pf_setting("wolfe_c1"); c2 <- .pf_setting("wolfe_c2")
  budget <- .pf_setting("max_linesearch")
  phi0 <- -lp0
  dphi0 <- -sum(g0 * dir)
  eval_at <- function(t) {
    th <- theta + t * dir
    v <- target$lp(th)
    if (!is.finite(v)) return(list(t = t, phi = Inf, dphi = NA_real_))
    gr <- target$grad(th)
    if (!all(is.finite(gr))) return(list(t = t, phi = Inf, dphi = NA_real_))
    list(t = t, phi = -v, dphi = -sum(gr * dir), theta = th, lp = v, grad = gr)
  }
  armijo_fails <- function(p) {
    !is.finite(p$phi) || p$phi > phi0 + c1 * p$t * dphi0
  }
  curvature_ok <- function(p) abs(p$dphi) <= -c2 * dphi0
  zoom <- function(lo, hi, used) {
    while (used < budget) {
      used <- used + 1L
      t <- .pf_zoom_trial(lo, hi)
      p <- eval_at(t)
      if (armijo_fails(p) || p$phi >= lo$phi) {
        hi <- p
      } else {
        if (curvature_ok(p)) return(p)
        if (p$dphi * (hi$t - lo$t) >= 0) hi <- lo
        lo <- p
      }
    }
    NULL
  }
  prev <- list(t = 0, phi = phi0, dphi = dphi0)
  t <- 1
  for (i in seq_len(budget)) {
    p <- eval_at(t)
    if (armijo_fails(p) || (i > 1L && p$phi >= prev$phi)) {
      return(zoom(prev, p, i))
    }
    if (curvature_ok(p)) return(p)
    if (p$dphi >= 0) return(zoom(p, prev, i))
    prev <- p
    t <- 2 * t
  }
  NULL
}

# Trial step inside the bracket [lo, hi]: the minimiser of the quadratic
# through phi(lo), phi'(lo) and phi(hi), kept at least a tenth of the
# bracket from either end, otherwise the midpoint.
.pf_zoom_trial <- function(lo, hi) {
  w <- hi$t - lo$t
  mid <- lo$t + 0.5 * w
  if (!is.finite(hi$phi)) return(mid)
  denom <- 2 * (hi$phi - lo$phi - lo$dphi * w)
  if (!is.finite(denom) || denom <= 0) return(mid)
  t <- lo$t - lo$dphi * w * w / denom
  a <- min(lo$t, hi$t) + 0.1 * abs(w)
  b <- max(lo$t, hi$t) - 0.1 * abs(w)
  if (!is.finite(t) || t < a || t > b) mid else t
}

# Algorithm 3: the diagonal of the initial inverse-Hessian estimate at every
# path point, and which update pairs (s, z), z = grad log p(theta_{l-1}) -
# grad log p(theta_l), enter the estimate (s'z > 1e-12 |z|^2).
.pf_alpha_recover <- function(theta, grad) {
  eps <- .pf_setting("recover_pair_eps")
  L <- nrow(theta) - 1L
  d <- ncol(theta)
  s <- theta[-1L, , drop = FALSE] - theta[-(L + 1L), , drop = FALSE]
  z <- grad[-(L + 1L), , drop = FALSE] - grad[-1L, , drop = FALSE]
  alpha <- matrix(1, L, d)
  xi <- logical(L)
  a_prev <- rep(1, d)
  for (l in seq_len(L)) {
    sl <- s[l, ]; zl <- z[l, ]
    b <- sum(sl * zl)
    if (b > eps * sum(zl * zl)) {
      xi[l] <- TRUE
      a <- sum(a_prev * zl^2)
      c <- sum(sl^2 / a_prev)
      a_prev <- 1 / (a / (b * a_prev) + zl^2 / b - a * sl^2 / (b * c * a_prev^2))
    }
    alpha[l, ] <- a_prev
  }
  list(alpha = alpha, xi = xi, s = s, z = z)
}

# The Gaussian at a path point (equations 1-6, Algorithm 4): covariance
# diag(alpha) + beta gamma beta' from the retained pairs (rows of S, Z,
# oldest first), mean theta + Sigma grad, and the thin-QR / Cholesky factors
# that draw from it. NULL when I + R gamma R' is not positive definite.
.pf_gaussian <- function(theta, grad, alpha, S, Z) {
  St <- t(S); Zt <- t(Z)
  StZ <- crossprod(St, Zt)
  E <- StZ
  E[lower.tri(E)] <- 0
  eta <- diag(StZ)
  Einv <- tryCatch(backsolve(E, diag(nrow(E))), error = function(e) NULL)
  if (is.null(Einv) || !all(is.finite(Einv))) return(NULL)
  m <- ncol(St)
  aZ <- alpha * Zt
  beta <- cbind(aZ, St)
  gamma <- rbind(cbind(matrix(0, m, m), -Einv),
                 cbind(-t(Einv), t(Einv) %*% (diag(eta, m) + crossprod(Zt, aZ)) %*% Einv))
  qrb <- qr(beta / sqrt(alpha))
  Q <- qr.Q(qrb)
  R <- qr.R(qrb)[, order(qrb$pivot), drop = FALSE]
  M <- diag(nrow(R)) + R %*% gamma %*% t(R)
  M <- 0.5 * (M + t(M))
  Lt <- tryCatch(t(chol(M)), error = function(e) NULL)
  if (is.null(Lt)) return(NULL)
  bg <- beta %*% gamma
  mu <- theta + alpha * grad + drop(bg %*% crossprod(beta, grad))
  list(mu = mu, alpha = alpha, Q = Q, Lt = Lt,
       logdet = sum(log(alpha)) + 2 * sum(log(diag(Lt))),
       cov = diag(alpha, length(alpha)) + bg %*% t(beta))
}

# Algorithm 4 lines 9-12: n draws from a path Gaussian and their log density.
.pf_draw <- function(g, n) {
  d <- length(g$mu)
  u <- matrix(stats::rnorm(n * d), n, d)
  Qu <- u %*% g$Q
  inner <- Qu %*% t(g$Lt - diag(ncol(g$Lt))) %*% t(g$Q) + u
  phi <- sweep(sweep(inner, 2L, sqrt(g$alpha), `*`), 2L, g$mu, `+`)
  log_q <- -0.5 * (g$logdet + rowSums(u^2) + d * log(2 * pi))
  list(phi = phi, log_q = log_q)
}
