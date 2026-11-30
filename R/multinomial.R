# multinomial.R
# ------------------------------------------------------------------------------
# Baseline-category multinomial (nominal, unordered K-class) logistic regression
# via a Laplace fit. The per-observation coupled multinomial log-likelihood,
# score and (K-1)x(K-1) Fisher information come from the validated native kernel
# (cpp_multinomial_logit_terms, src/multinomial_logit.h); this driver assembles
# them into the joint Newton solve over the (K-1) coefficient blocks and returns
# a Laplace-approximated posterior. No engine change -- it consumes the existing
# multi-process likelihood unit directly.
#
#   eta_i = (X beta)_i  in R^{K-1};  class c_i in 1..K (K = baseline)
#   grad wrt beta_{.j} = X' g_{.j},  g_{ij} = [c_i == j] - p_{ij}
#   Hessian block (j,l) = X' diag(nh_{i,jl}) X,  nh = p_j([j==l] - p_l) (PSD)
# ------------------------------------------------------------------------------

#' Multinomial (nominal K-class) logistic regression via Laplace
#'
#' @description
#' Fits a baseline-category multinomial logit model: for a K-level unordered
#' response, classes `1..K-1` each get their own linear predictor and class `K`
#' is the baseline. The coupled multinomial likelihood is solved by a Newton
#' step to the penalized mode (a Gaussian ridge prior on the coefficients) and
#' summarized by a Laplace approximation, reusing the native multinomial kernel.
#'
#' @param formula Model formula; the response must be a factor (or coercible to
#'   one) with >= 3 levels.
#' @param data A data frame.
#' @param beta_prior Fixed-effect prior as `list(mean, sd)`: a mean-zero
#'   (`mean = 0`) Gaussian ridge on every coefficient with scalar SD `sd`
#'   (default the engine default, `prior_normal(0, 2.5)`). A finite SD keeps the mode finite
#'   under separation.
#' @param baseline The reference class, one level of the response given as a
#'   string; `NULL` (default) takes the last level. The other classes each get
#'   a linear predictor on the log-odds against it. The ridge prior sits on
#'   those contrasts, so the choice changes the prior and, slightly, the
#'   posterior, not only the labelling. The fit lists its classes in the order
#'   it used, the baseline last (`$classes`), and the probability columns of
#'   [fitted()] and [stats::predict()] follow that order.
#' @param control List of numerical knobs: `max_iter` (default 100), `tol`
#'   (default 1e-8), `n_draws` (posterior draws, default 2000), `seed`.
#'
#' @return A `tulpa_fit` (subclass `tulpa_multinomial`) with `means` (the
#'   posterior mode, named `class:term`) and `cov` of the Laplace Gaussian, which
#'   is the posterior [coef()], [vcov()], [summary.tulpa_fit()] and [confint()] report;
#'   `draws` sampled from that Gaussian; `log_marginal`, `classes`, `baseline`,
#'   and the standard generic-method support.
#'
#' @seealso [tulpa()] for single-process GLMMs.
#' @examples
#' \donttest{
#' set.seed(1)
#' n <- 300L; x <- rnorm(n)
#' eta <- cbind(0.5 + 1.0 * x, -0.3 - 0.8 * x)          # classes 1, 2 vs baseline 3
#' P <- cbind(exp(eta), 1); P <- P / rowSums(P)
#' y <- factor(apply(P, 1, function(pr) sample.int(3L, 1L, prob = pr)))
#' fit <- tulpa_multinomial(y ~ x, data = data.frame(y = y, x = x))
#' coef(fit)
#' }
#' @export
tulpa_multinomial <- function(formula, data,
                              beta_prior = .tulpa_default_beta_prior("multinomial"),
                              baseline = NULL,
                              control = list()) {
  tulpa_check_control(control, .CONTROL_KEYS$multinomial, "tulpa_multinomial")
  .device_session <- .device_start(control)
  on.exit(cpp_device_end(.device_session), add = TRUE)
  beta_prior_sd <- .beta_prior_ridge_sd(beta_prior, .tulpa_prior_sd("multinomial"))
  max_iter <- .check_count(control$max_iter %||% 100L, "control$max_iter")
  tol      <- control$tol %||% 1e-8
  .check_scalar(tol, "control$tol", positive = TRUE)
  n_draws  <- .check_count(control$n_draws %||% 2000L, "control$n_draws")

  cm <- .categorical_model_frame(formula, data, "tulpa_multinomial",
                                 ordered = FALSE)
  y  <- cm$y
  K  <- nlevels(y)
  if (K < 3L) {
    stop("tulpa_multinomial() needs a response with >= 3 levels; for 2 use ",
         "family = \"binomial\".", call. = FALSE)
  }
  y   <- .multinomial_set_baseline(y, baseline)
  K1  <- K - 1L
  cls <- as.integer(y)                       # 1..K, K = baseline
  X   <- cm$X
  n   <- nrow(X); p <- ncol(X)
  tau <- 1 / (beta_prior_sd^2)               # ridge precision

  beta <- matrix(0, p, K1)                   # [p x (K-1)]
  dim_b <- p * K1

  terms_at <- function(beta) {
    eta <- X %*% beta
    G   <- matrix(0, p, K1)                  # score
    H   <- matrix(0, dim_b, dim_b)
    ll  <- 0
    # Per-observation kernel terms, assembled by the chain rule into (beta) space.
    nh_store <- array(0, c(n, K1, K1))
    g_store  <- matrix(0, n, K1)
    for (i in seq_len(n)) {
      out <- cpp_multinomial_logit_terms(eta[i, ], cls[i])
      ll  <- ll + out$ll
      g_store[i, ]   <- out$grad
      nh_store[i, , ] <- out$neg_hess
    }
    for (j in seq_len(K1)) {
      G[, j] <- crossprod(X, g_store[, j]) - tau * beta[, j]
      for (l in seq_len(K1)) {
        Hjl <- crossprod(X, nh_store[, j, l] * X)   # X' diag(nh_jl) X
        if (j == l) Hjl <- Hjl + diag(tau, p)
        H[((j - 1) * p + 1):(j * p), ((l - 1) * p + 1):(l * p)] <- Hjl
      }
    }
    list(loglik = ll, score = as.numeric(G), info = H)
  }

  converged <- FALSE
  terms <- terms_at(beta)
  for (it in seq_len(max_iter)) {
    step <- tryCatch(solve(terms$info, terms$score),
                     error = function(e) solve(terms$info + diag(1e-6, dim_b),
                                               terms$score))
    beta <- beta + matrix(step, p, K1)
    terms <- terms_at(beta)
    if (max(abs(step)) < tol) {
      converged <- TRUE
      break
    }
  }

  # The curvature and likelihood must both be evaluated at the returned beta.
  ch <- chol(terms$info)
  logdetH <- 2 * sum(log(diag(ch)))
  log_prior <- -0.5 * dim_b * log(2 * pi * beta_prior_sd^2) -
    0.5 * tau * sum(beta^2)
  log_marginal <- terms$loglik + log_prior + 0.5 * dim_b * log(2 * pi) - 0.5 * logdetH

  # Names: "class:term" in class-major, term-within order.
  lev <- levels(y)
  cn  <- colnames(X)
  pn  <- as.vector(vapply(seq_len(K1), function(j) paste0(lev[j], ":", cn),
                          character(p)))
  bhat <- setNames(as.numeric(beta), pn)
  V <- chol2inv(ch); dimnames(V) <- list(pn, pn)

  .seed_scoped(control$seed)
  draws <- .ps_rmvnorm(n_draws, bhat, V)     # reuse the Cholesky sampler

  # The Laplace Gaussian N(bhat, V) is the posterior this fit reports; the
  # draws are samples from it for the draw-consuming accessors.
  fit <- list(
    means = bhat, cov = V, reported_posterior = "gaussian", draws = draws,
    param_names = pn,
    log_marginal = log_marginal, converged = converged, n_iter = it,
    classes = lev, baseline = lev[K], n_classes = K,
    family = "multinomial", formula = formula, design_spec = cm$design_spec,
    model_matrix = X, y = y, N = n, backend = "multinomial_laplace",
    inference_tier = 2L, inference_mode = "structured",
    draws_kind = "iid"
  )
  class(fit) <- c("tulpa_multinomial", "tulpa_categorical", "tulpa_fit")
  fit <- .device_attach(fit)
  .tulpa_check_mode_convergence(fit, "tulpa_multinomial()")
}

# The response re-levelled so `baseline` is its last level, which is the class
# the driver and every accessor treat as the reference (its logit is 0). The
# other levels keep their order. NULL keeps the last level as the baseline.
#' @keywords internal
.multinomial_set_baseline <- function(y, baseline) {
  if (is.null(baseline)) return(y)
  lev <- levels(y)
  if (!is.character(baseline) && !is.factor(baseline)) {
    stop("`baseline` must be one level of the response, given as a string.",
         call. = FALSE)
  }
  baseline <- as.character(baseline)
  if (length(baseline) != 1L || is.na(baseline) || !baseline %in% lev) {
    stop(sprintf("`baseline` must be one level of the response: one of %s.",
                 paste0("'", lev, "'", collapse = ", ")), call. = FALSE)
  }
  factor(y, levels = c(setdiff(lev, baseline), baseline))
}

# Log class probabilities [n x K] of the baseline-category logit. Shifting
# keeps the normalizer finite even if a class probability underflows.
.multinomial_class_log_probs <- function(eta) {
  E <- cbind(eta, 0)
  E <- E - apply(E, 1L, max)
  E - log(rowSums(exp(E)))
}

#' @rdname tulpa_multinomial
#' @param x A `tulpa_multinomial` fit.
#' @param ... Ignored.
#' @export
print.tulpa_multinomial <- function(x, ...) {
  cat(sprintf("Multinomial logit (%d classes, baseline '%s'), Laplace fit\n",
              x$n_classes, x$baseline))
  cat(sprintf("log marginal: %.2f\n\n", x$log_marginal))
  print(round(stats::coef(x), 4))
  .print_device(x$device)
  invisible(x)
}
