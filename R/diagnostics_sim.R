#' Simulation-based diagnostics for tulpa models
#'
#' @description
#' Model-checking tools based on posterior predictive simulation.
#' These are native R implementations equivalent to DHARMa's test suite,
#' with no external dependencies. They work with any model that provides
#' `simulate()`, `fitted()`, and `residuals()` methods.
#'
#' @return The diagnostic functions documented in this family return their
#'   individual results (a test-statistic object, a data frame of residuals, or
#'   a `check_model` summary); see each function's own help page.
#'
#' @name tulpa_diagnostics
NULL

# The simulation diagnostics order, count and take variances of a scalar
# response against its replicates. A categorical fit's response is a class
# label: an unordered label has no order, variance or zero to compare, so these
# statistics are not defined for it.
.require_scalar_response <- function(object, caller) {
  if (inherits(object, "tulpa_categorical")) {
    stop(sprintf(paste0(
      "%s compares a scalar response with its simulated replicates; a %s fit ",
      "models a categorical response. Use posterior_predict() for class ",
      "replicates and fitted() for the class probabilities."),
      caller, class(object)[1L]), call. = FALSE)
  }
  invisible(NULL)
}

# Resolve the observed response from an explicit argument, on a tulpa fit the
# response process its replicates are drawn from (`.tulpa_response_process()`:
# flat on a `tulpa()` fit, on the arm of a joint fit, whose `$y` is the per-arm
# list), and on any other model with a simulate() method its `$y`, erroring
# clearly when it cannot be found (rather than letting a NULL fall through to
# sum(NULL == 0) == 0 or an opaque var(NULL) error downstream).
.resolve_obs <- function(object, observed, caller) {
  obs <- observed %||% if (inherits(object, "tulpa_fit")) {
    .tulpa_response_process(object, sub("\\(\\)$", "", caller))$y
  } else {
    object$y
  }
  if (is.null(obs)) {
    stop("Cannot extract the observed response from the fit. ",
         "Provide the `observed` argument.", call. = FALSE)
  }
  obs
}


# Match observations to simulation rows before R can recycle either input.
.diagnostic_replicates <- function(object, observed, nsim, seed, caller,
                                   from_matrix = FALSE) {
  .require_scalar_response(object, caller)
  if (from_matrix) {
    sims <- object
    if (is.null(observed)) stop("observed required when object is a matrix", call. = FALSE)
    obs <- observed
  } else {
    sims <- as.matrix(simulate(object, nsim = nsim, seed = seed))
    obs <- .resolve_obs(object, observed, caller)
  }
  if (is.matrix(obs) && ncol(obs) == 1L) obs <- drop(obs)
  if (!(is.numeric(sims) || is.logical(sims)) ||
      !(is.numeric(obs) || is.logical(obs)) || !is.null(dim(obs)) ||
      !ncol(sims) || !nrow(sims) || length(obs) != nrow(sims)) {
    stop(caller, " requires a numeric simulation matrix with at least one ",
         "replicate and one observed value per simulation row.", call. = FALSE)
  }
  list(sims = sims, obs = obs)
}

# ==============================================================================
# PIT Residuals
# ==============================================================================

#' PIT (probability integral transform) residuals
#'
#' For each observation, computes the quantile of the observed value within
#' the posterior predictive distribution. When the observation and its
#' simulated replicates are exchangeable, the randomized rank is uniform.
#'
#' With S replicates, L below the observation and E tied with it, the
#' residual is drawn uniformly between L/(S+1) and (L+E+1)/(S+1).
#'
#' On a tulpa fit the replicates are the posterior predictive ones of
#' [simulate.tulpa_fit()], whose linear predictor carries every fitted
#' component (random effects and spatial / temporal fields included), so PIT
#' residuals are conditional on them, as the default `effects = "conditional"`
#' residuals of [residuals.tulpa_fit()] are.
#'
#' @param object A fitted model with a `simulate()` method, or a matrix
#'   of simulated values (n_obs x nsim)
#' @param observed Observed response vector (required if `object` is a matrix)
#' @param nsim Number of simulations (default 250)
#' @param seed Random seed (default 123)
#' @param ... Passed to methods.
#'
#' @return Numeric vector of length n_obs with values in `[0, 1]`
#'
#' @examples
#' # From a matrix of replicates (n_obs x nsim) and the observed response:
#' set.seed(1)
#' y <- rpois(30, 3)
#' sims <- matrix(rpois(30 * 100, 3), nrow = 30)
#' r <- pit_residuals(sims, observed = y)
#' summary(r)
#' \donttest{
#' # From a fitted model with a simulate() method:
#' set.seed(1)
#' d <- data.frame(x = rnorm(80))
#' d$y <- rpois(80, exp(0.3 + 0.5 * d$x))
#' fit <- tulpa(y ~ x, data = d, family = "poisson", mode = "laplace")
#' head(pit_residuals(fit, nsim = 50))
#' }
#' @export
pit_residuals <- function(object, ...) {
  UseMethod("pit_residuals")
}

#' @rdname pit_residuals
#' @export
pit_residuals.default <- function(object, observed = NULL, nsim = 250L,
                                  seed = 123L, ...) {

  d <- .diagnostic_replicates(object, observed, nsim, seed, "pit_residuals()",
                              from_matrix = is.matrix(object))
  .pit_from_replicates(d$sims, d$obs, seed)
}

.pit_from_replicates <- function(sims, obs, seed) {
  if (!is.null(seed)) {
    .seed_scoped(if (seed == .Machine$integer.max) 0L else seed + 1L)
  }
  .randomized_rank_pit(rowSums(sims < obs), rowSums(sims == obs),
                       ncol(sims), stats::runif(length(obs)))
}


# ==============================================================================
# Test Uniformity (KS test on PIT residuals)
# ==============================================================================

#' Simulation-based residual tests
#'
#' @description
#' Tests of a fitted model against data simulated from it, the
#' simulation-based residual checks of the DHARMa package:
#'
#' - `test_uniformity()`: if the model is correct, PIT residuals follow
#'   Uniform(0, 1). Applies a Kolmogorov-Smirnov test against that null.
#'   Equivalent to `DHARMa::testUniformity()`.
#' - `test_dispersion()`: compares the variance of the observed data to the
#'   variance expected under the fitted model (via simulation). Ratio > 1 =
#'   overdispersion; < 1 = underdispersion. Equivalent to
#'   `DHARMa::testDispersion()`.
#' - `test_outliers()`: counts how many observations fall outside the
#'   min-to-max range of all simulations. Under a correct model, the expected
#'   number for a continuous response is `2 * N / (S + 1)`, where `S` is
#'   the number of returned replicates. Ties can reduce this count. Equivalent to
#'   `DHARMa::testOutliers()`.
#' - `test_zero_inflation()`: compares the number of zeros in the observed data
#'   to the distribution expected under the fitted model. The ratio divides
#'   the observed count by the mean simulated count. When every replicate
#'   has zero such observations, the ratio is infinite for a positive observed
#'   count and undefined when the observed count is also zero. Equivalent to
#'   `DHARMa::testZeroInflation()`.
#'
#' @param object A fitted model with a `simulate()` method. For
#'   `test_uniformity()` also a numeric vector of PIT residuals, or a matrix
#'   of simulations.
#' @param observed Observed response vector (optional -- extracted from the
#'   fit; required by `test_uniformity()` when `object` is a simulations
#'   matrix).
#' @param nsim Number of simulations (default 250)
#' @param seed Random seed (default 123)
#' @param plot If TRUE, `test_uniformity()` draws a QQ plot
#' @param alternative `"two.sided"`, `"greater"`, or `"less"`
#' @param ... Passed to methods.
#'
#' @return An `htest` object: the KS test (`test_uniformity()`), the
#'   dispersion ratio and its p-value (`test_dispersion()`), the binomial test
#'   on the count outside the envelope (`test_outliers()`), the zero-inflation
#'   ratio and its p-value (`test_zero_inflation()`).
#'
#' @examples
#' set.seed(1)
#' test_uniformity(runif(50))   # PIT residuals supplied directly
#' \donttest{
#' set.seed(1)
#' d <- data.frame(x = rnorm(80))
#' d$y <- rpois(80, exp(0.3 + 0.5 * d$x))
#' fit <- tulpa(y ~ x, data = d, family = "poisson", mode = "laplace")
#' test_uniformity(fit, nsim = 50)
#' test_dispersion(fit, nsim = 50)
#' test_outliers(fit, nsim = 50)
#' test_zero_inflation(fit, nsim = 50)
#' }
#' @name simulation_tests
NULL

#' @rdname simulation_tests
#' @export
test_uniformity <- function(object, observed = NULL, nsim = 250L, seed = 123L,
                            plot = FALSE) {

  if (is.numeric(object) && is.null(dim(object))) {
    r <- object
  } else {
    r <- pit_residuals(object, observed = observed, nsim = nsim, seed = seed)
  }

  result <- ks.test(r, "punif")

  if (plot) .plot_qq_uniform(r, result$p.value)

  result
}

# The uniform QQ panel of PIT residuals `r`: sorted residuals against the
# uniform plotting positions, with the identity line, titled with the
# Kolmogorov-Smirnov p-value `ks_p`.
.plot_qq_uniform <- function(r, ks_p, cex = 0.6, col = "black", lwd = 1) {
  n <- length(r)
  plot(sort(r), (seq_len(n) - 0.5) / n,
       xlab = "PIT residuals", ylab = "Expected Uniform",
       main = sprintf("QQ Uniform (KS p = %.3f)", ks_p),
       pch = 19, cex = cex, col = col)
  abline(0, 1, col = "red", lty = 2, lwd = lwd)
}


# ==============================================================================
# Test Dispersion
# ==============================================================================

#' @rdname simulation_tests
#' @export
test_dispersion <- function(object, ...) {
  UseMethod("test_dispersion")
}

.dispersion_summary <- function(d) {
  obs <- var(d$obs)
  sims <- apply(d$sims, 2, var)
  list(obs = obs, sims = sims, ratio = obs / median(sims))
}

#' @rdname simulation_tests
#' @export
test_dispersion.default <- function(object, observed = NULL, nsim = 250L,
                                    seed = 123L,
                                    alternative = c("two.sided", "greater",
                                                    "less"), ...) {
  alternative <- match.arg(alternative)
  d <- .diagnostic_replicates(object, observed, nsim, seed, "test_dispersion()")
  dispersion <- .dispersion_summary(d)
  p_greater <- mean(dispersion$sims >= dispersion$obs)
  p_less <- mean(dispersion$sims <= dispersion$obs)
  p_val <- switch(alternative,
    two.sided = min(2 * min(p_greater, p_less), 1),
    greater = p_greater,
    less = p_less
  )

  structure(
    list(
      statistic = c("dispersion ratio" = dispersion$ratio),
      p.value = p_val,
      alternative = alternative,
      method = "Simulation-based dispersion test",
      data.name = deparse(substitute(object))
    ),
    class = "htest"
  )
}


# ==============================================================================
# Test Outliers
# ==============================================================================

#' @rdname simulation_tests
#' @export
test_outliers <- function(object, ...) {
  UseMethod("test_outliers")
}

#' @rdname simulation_tests
#' @export
test_outliers.default <- function(object, observed = NULL, nsim = 250L,
                                  seed = 123L, ...) {
  d <- .diagnostic_replicates(object, observed, nsim, seed, "test_outliers()")
  sims <- d$sims
  obs <- d$obs
  N <- length(obs)

  sim_min <- apply(sims, 1, min)
  sim_max <- apply(sims, 1, max)
  n_outliers <- sum(obs < sim_min | obs > sim_max)

  p_expected <- 2 / (ncol(sims) + 1)
  result <- binom.test(n_outliers, N, p = p_expected, alternative = "greater")
  result$method <- sprintf("Simulation outlier test (%d/%d outside envelope)",
                           n_outliers, N)
  result
}


# ==============================================================================
# Test Zero Inflation
# ==============================================================================

#' @rdname simulation_tests
#' @export
test_zero_inflation <- function(object, ...) {
  UseMethod("test_zero_inflation")
}

#' @rdname simulation_tests
#' @export
test_zero_inflation.default <- function(object, observed = NULL, nsim = 250L,
                                        seed = 123L, ...) {
  d <- .diagnostic_replicates(object, observed, nsim, seed, "test_zero_inflation()")
  sims <- d$sims
  obs <- d$obs

  n_zero_obs <- sum(obs == 0)
  n_zero_sim <- colSums(sims == 0)
  expected <- mean(n_zero_sim)
  ratio <- n_zero_obs / expected

  p_greater <- mean(n_zero_sim >= n_zero_obs)
  p_less <- mean(n_zero_sim <= n_zero_obs)
  p_val <- min(2 * min(p_greater, p_less), 1)

  structure(
    list(
      statistic = c("zero-inflation ratio" = ratio),
      parameter = c("observed zeros" = n_zero_obs,
                     "expected zeros" = expected),
      p.value = p_val,
      alternative = "two.sided",
      method = "Simulation-based zero-inflation test",
      data.name = deparse(substitute(object))
    ),
    class = "htest"
  )
}


# ==============================================================================
# Residuals read by the structure diagnostics
# ==============================================================================

# The residual vector moran_i(), durbin_watson(), tulpa_variogram() and
# check_model() test: a numeric vector is taken as the residuals themselves; a
# tulpa fit is read through residuals() at `effects`, conditional on its
# random effects and latent fields by default, so a pattern the model's field
# absorbed is absent and one it left behind is present; any other object with
# a residuals() method is read through that method.
#' @keywords internal
.diag_residuals <- function(object, type, effects, caller) {
  if (is.numeric(object) && is.null(dim(object))) return(as.numeric(object))
  if (inherits(object, "tulpa_fit")) {
    return(as.numeric(residuals(object, type = type, effects = effects)))
  }
  has_method <- vapply(class(object), function(cl) {
    !is.null(utils::getS3method("residuals", cl, optional = TRUE))
  }, logical(1L))
  if (any(has_method)) {
    return(as.numeric(residuals(object, type = type)))
  }
  stop(sprintf(paste0("%s: `object` must be a fitted model or a numeric ",
                      "vector of residuals; got an object of class '%s'."),
               caller, class(object)[1L]), call. = FALSE)
}

# ==============================================================================
# Moran's I
# ==============================================================================

# One row of `coords` per residual, checked in one place so the spatial
# diagnostics cannot drift apart. Residuals from a fit that dropped incomplete
# rows against coordinates taken from the original data frame is the ordinary
# way the two lengths diverge, and R would recycle rather than object.
.check_coords_rows <- function(coords, n_resid, where) {
  coords <- as.matrix(coords)
  if (nrow(coords) != n_resid) {
    stop(sprintf("coords has %d rows but residuals has length %d",
                 nrow(coords), n_resid), call. = FALSE)
  }
  if (n_resid < 2L) {
    stop(sprintf("%s needs at least 2 observations; got %d.",
                 where, n_resid), call. = FALSE)
  }
  coords
}


#' Moran's I test for spatial autocorrelation in residuals
#'
#' Tests whether residuals exhibit spatial structure after model fitting.
#' Supports inverse-distance and k-nearest-neighbour weight matrices.
#' Uses a normal approximation with the randomisation variance. When all
#' permutations give the same statistic, the inclusive tail probability is 1.
#'
#' @param object A fitted model, or a numeric vector of residuals
#' @param coords N x 2 coordinate matrix (required)
#' @param weights Weight scheme: `"inverse"` or `"knn"`
#' @param k Number of neighbours for knn (default 10)
#' @param resid_type Residual type if extracting from model (default `"pearson"`)
#' @param alternative `"two.sided"`, `"greater"`, or `"less"`
#' @param effects For a tulpa fit, the linear predictor the residuals are read
#'   against ([residuals.tulpa_fit()]): `"conditional"` (default) includes the
#'   fitted random effects and spatial / temporal fields, so the test asks
#'   whether structure remains after the model's own field; `"population"`
#'   holds them at zero and tests what the fixed effects alone leave.
#'
#' @return An `htest` object with Moran's I, expected I, and p-value
#'
#' @examples
#' set.seed(1)
#' coords <- cbind(runif(50), runif(50))
#' resid  <- rnorm(50)
#' moran_i(resid, coords)
#'
#' @export
moran_i <- function(object, coords,
                    weights = c("inverse", "knn"), k = 10L,
                    resid_type = "pearson",
                    alternative = c("two.sided", "greater", "less"),
                    effects = c("conditional", "population")) {
  alternative <- match.arg(alternative)
  weights <- match.arg(weights)
  effects <- match.arg(effects)
  x <- .diag_residuals(object, resid_type, effects, "moran_i()")

  N <- length(x)
  coords <- .check_coords_rows(coords, N, "moran_i()")
  # The randomisation variance of I divides by (N - 1)(N - 2)(N - 3).
  if (N < 4L) {
    stop("moran_i() needs at least 4 observations: the variance of Moran's I ",
         "under randomisation is undefined below that (got ", N, ").",
         call. = FALSE)
  }

  D <- as.matrix(dist(coords))
  if (weights == "inverse") {
    valid <- is.finite(D) & D > 0
    W <- matrix(0, N, N)
    if (any(valid)) W[valid] <- min(D[valid]) / D[valid]
    method_str <- "Moran's I (inverse-distance weights)"
  } else {
    k <- min(.check_count(k, "k"), N - 1L)
    W <- matrix(0, N, N)
    for (i in seq_len(N)) {
      # Drop self explicitly rather than assuming the zero self-distance sorts
      # first: a coincident coordinate (another point at distance 0) can outrank
      # it, which would make a point its own neighbour and drop a true one.
      nn <- setdiff(order(D[i, ]), i)[seq_len(k)]
      W[i, nn] <- 1
    }
    method_str <- sprintf("Moran's I (k=%d nearest neighbours)", k)
  }

  # I is scale invariant. Bound the fourth moment before taking powers.
  dx <- x - mean(x)
  dx <- dx / max(abs(dx))
  ss <- sum(dx^2)
  S0 <- sum(W)
  EI <- -1 / (N - 1)

  # A constant off-diagonal weight contributes the same quadratic form
  # under every permutation. Removing the mean weight gives I - E[I]
  # directly and eliminates cancellation of E[I]^2 in the variance.
  W <- W - S0 / (N * (N - 1))
  diag(W) <- 0
  delta <- (N / S0) * (as.numeric(dx %*% W %*% dx) / ss)
  I <- EI + delta
  S1 <- 0.5 * sum((W + t(W))^2)
  S2 <- sum((rowSums(W) + colSums(W))^2)
  n2 <- N^2
  k2 <- (sum(dx^4) / N) / (ss / N)^2
  VI <- (N * ((n2 - 3 * N + 3) * S1 - N * S2) -
         k2 * (N * (N - 1) * S1 - 2 * N * S2)) /
        ((N - 1) * (N - 2) * (N - 3) * S0^2)

  Z <- delta / sqrt(max(VI, 0))
  p_val <- if (isTRUE(VI <= 0)) 1 else switch(alternative,
    two.sided = 2 * pnorm(abs(Z), lower.tail = FALSE),
    greater = pnorm(Z, lower.tail = FALSE),
    less = pnorm(Z, lower.tail = TRUE)
  )

  structure(
    list(
      statistic = c("Moran's I" = I),
      parameter = c("Expected I" = EI),
      p.value = p_val,
      alternative = alternative,
      method = method_str,
      data.name = deparse(substitute(object))
    ),
    class = "htest"
  )
}


# ==============================================================================
# Durbin-Watson
# ==============================================================================

#' Durbin-Watson test for temporal autocorrelation
#'
#' Tests first-order autocorrelation in temporally-ordered residuals.
#'
#' @param object A fitted model, or a numeric vector of temporally-ordered
#'   residuals. A fit's residuals are in its data's row order, so pass `time`
#'   unless the rows already are in time order.
#' @param alternative `"two.sided"`, `"greater"` (positive autocorr), or `"less"`
#' @param time Optional time index, one per residual; the residuals are put in
#'   increasing `time` order before the statistic is formed. `NULL` (default)
#'   takes them in the order given.
#' @param resid_type Residual type if extracting from a model (default
#'   `"pearson"`), as for [moran_i()].
#' @param effects `"conditional"` (default) or `"population"`, as for
#'   [moran_i()].
#'
#' @return An `htest` object with DW statistic, lag-1 r, and p-value
#'
#' @examples
#' set.seed(1)
#' e <- as.numeric(arima.sim(list(ar = 0.6), n = 100))
#' durbin_watson(e)
#' # Residuals recorded out of time order:
#' tt <- sample(100)
#' durbin_watson(e[tt], time = tt)
#'
#' @export
durbin_watson <- function(object, alternative = c("two.sided", "greater", "less"),
                          time = NULL, resid_type = "pearson",
                          effects = c("conditional", "population")) {
  alternative <- match.arg(alternative)
  effects <- match.arg(effects)
  x <- .diag_residuals(object, resid_type, effects, "durbin_watson()")
  if (!is.null(time)) {
    if (length(time) != length(x) || anyNA(time)) {
      stop(sprintf(paste0("`time` must give one non-missing time per residual ",
                          "(%d); got %d value(s)."), length(x), length(time)),
           call. = FALSE)
    }
    x <- x[order(time)]
  }
  n <- length(x)
  if (n < 3L) stop("need at least 3 observations for Durbin-Watson test", call. = FALSE)

  e <- x - mean(x)
  dw <- sum(diff(e)^2) / sum(e^2)
  r1 <- 1 - dw / 2

  Z <- (dw - 2) / sqrt(4 / n)
  p_val <- switch(alternative,
    two.sided = 2 * pnorm(abs(Z), lower.tail = FALSE),
    greater = pnorm(Z, lower.tail = TRUE),
    less = pnorm(Z, lower.tail = FALSE)
  )

  structure(
    list(
      statistic = c("DW" = dw),
      parameter = c("lag-1 r" = r1),
      p.value = p_val,
      alternative = alternative,
      method = "Durbin-Watson test for temporal autocorrelation",
      data.name = deparse(substitute(object))
    ),
    class = "htest"
  )
}


# ==============================================================================
# Variogram
# ==============================================================================

#' Empirical semivariogram of residuals
#'
#' Computes the empirical semivariogram in distance bins for visual
#' assessment of remaining spatial structure in residuals.
#'
#' @param object A fitted model, or a numeric vector of residuals
#' @param coords N x 2 coordinate matrix (required)
#' @param n_bins Number of distance bins (default 15)
#' @param max_dist Inclusive upper distance limit, defaulting to half the maximum pairwise distance.
#' @param resid_type Residual type if extracting from model (default `"pearson"`)
#' @param effects `"conditional"` (default) or `"population"`, as for
#'   [moran_i()].
#'
#' @return A `tulpa_variogram` data.frame with columns `dist`, `gamma`, `n_pairs`
#'
#' @examples
#' set.seed(1)
#' coords <- cbind(runif(60), runif(60))
#' tulpa_variogram(rnorm(60), coords, n_bins = 5)
#' @export
tulpa_variogram <- function(object, coords, n_bins = 15L, max_dist = NULL,
                            resid_type = "pearson",
                            effects = c("conditional", "population")) {
  effects <- match.arg(effects)
  x <- .diag_residuals(object, resid_type, effects, "tulpa_variogram()")

  N <- length(x)
  coords <- .check_coords_rows(coords, N, "tulpa_variogram()")

  D <- dist(coords)
  d_vec <- as.numeric(D)
  if (is.null(max_dist)) max_dist <- max(d_vec) / 2
  # Every location coincident (or a caller-supplied max_dist of 0) leaves no
  # distance axis to bin over, and seq() would fail inside the bin loop.
  if (!is.finite(max_dist) || max_dist <= 0) {
    stop("`max_dist` must be a positive finite distance; the coordinates ",
         "span no distance (every location is coincident).", call. = FALSE)
  }

  n_bins <- .check_count(n_bins, "n_bins")
  sq_diff <- as.numeric(dist(x))^2

  breaks <- seq(0, max_dist, length.out = n_bins + 1L)
  mids <- (breaks[-1] + breaks[-(n_bins + 1L)]) / 2

  gamma <- numeric(n_bins)
  n_pairs <- integer(n_bins)
  for (b in seq_len(n_bins)) {
    in_bin <- d_vec >= breaks[b] & d_vec < breaks[b + 1L]
    if (b == n_bins) in_bin <- in_bin | d_vec == max_dist
    n_pairs[b] <- sum(in_bin)
    if (n_pairs[b] > 0) gamma[b] <- mean(sq_diff[in_bin]) / 2
  }

  out <- data.frame(dist = mids, gamma = gamma, n_pairs = n_pairs)
  out <- out[out$n_pairs > 0, ]
  class(out) <- c("tulpa_variogram", "data.frame")
  out
}


#' @rdname tulpa_variogram
#' @param x A `tulpa_variogram` table.
#' @param ... Passed to [graphics::plot()] by `plot()` and to `print()` by
#'   `print()`.
#' @return `plot()` draws the semivariance against distance, point size scaled
#'   by the pair count, and returns `x` invisibly.
#' @export
plot.tulpa_variogram <- function(x, ...) {
  # The drawn defaults are overridden by any graphical argument in `...`.
  args <- utils::modifyList(
    list(x = x$dist, y = x$gamma, xlab = "Distance", ylab = "Semivariance",
         main = "Empirical Semivariogram", pch = 19,
         cex = sqrt(x$n_pairs / max(x$n_pairs)) * 2),
    list(...))
  do.call(graphics::plot, args)
  graphics::lines(x$dist, x$gamma, lty = 2, col = "grey50")
  invisible(x)
}

#' @rdname tulpa_variogram
#' @export
print.tulpa_variogram <- function(x, ...) {
  .print_effect_table(x, sprintf("Empirical semivariogram: %d distance bins",
                                 nrow(x)), ...)
}


# ==============================================================================
# checkModel -- diagnostic panel plot
# ==============================================================================

#' Diagnostic panel plot
#'
#' Produces a 2x2 or 1x3 panel of diagnostic plots:
#' 1. QQ plot of PIT residuals vs Uniform (with KS p-value)
#' 2. Residuals vs fitted (with lowess smoother)
#' 3. Dispersion histogram (observed variance vs simulated)
#' 4. Spatial correlogram via Moran's I (if coords provided)
#'
#' @param object A fitted model with `simulate()`, `fitted()`, `residuals()`
#' @param coords Optional N x 2 coordinate matrix for spatial panel
#' @param nsim Number of simulations (default 250)
#' @param seed Random seed (default 123)
#' @param effects For a tulpa fit, the linear predictor the residuals-vs-fitted
#'   and correlogram panels read ([residuals.tulpa_fit()]): `"conditional"`
#'   (default) includes the fitted random effects and fields, matching the
#'   posterior predictive replicates the QQ and dispersion panels compare
#'   against, so all four panels check one model; `"population"` holds them at
#'   zero.
#' @param ... Passed to methods.
#'
#' @return Invisible list with `ks_p`, `disp_ratio`, `moran` (if spatial)
#'
#' @examples
#' \donttest{
#' set.seed(1)
#' d <- data.frame(x = rnorm(80))
#' d$y <- rpois(80, exp(0.3 + 0.5 * d$x))
#' fit <- tulpa(y ~ x, data = d, family = "poisson", mode = "laplace")
#' check_model(fit, nsim = 50)
#' }
#' @export
check_model <- function(object, ...) {
  UseMethod("check_model")
}

#' @rdname check_model
#' @export
check_model.default <- function(object, coords = NULL, nsim = 250L,
                                seed = 123L,
                                effects = c("conditional", "population"), ...) {
  effects <- match.arg(effects)
  d <- .diagnostic_replicates(object, NULL, nsim, seed, "check_model()")
  pit <- .pit_from_replicates(d$sims, d$obs, seed)

  has_coords <- !is.null(coords)
  old_par <- par(mfrow = if (has_coords) c(2, 2) else c(1, 3),
                 mar = c(4, 4, 2.5, 1))
  on.exit(par(old_par))

  # Panel 1: QQ Uniform
  ks_p <- test_uniformity(pit)$p.value
  .plot_qq_uniform(pit, ks_p, cex = 0.5, col = adjustcolor("black", 0.6),
                   lwd = 1.5)

  # Panel 2: Residuals vs fitted
  fv <- if (inherits(object, "tulpa_fit")) fitted(object, effects = effects)
        else fitted(object)
  r <- .diag_residuals(object, "pearson", effects, "check_model()")
  plot(fv, r,
       xlab = "Fitted", ylab = "Pearson residuals",
       main = "Residuals vs Fitted",
       pch = 19, cex = 0.5, col = adjustcolor("black", 0.6))
  abline(h = 0, col = "red", lty = 2, lwd = 1.5)
  lo <- tryCatch(lowess(fv, r), error = function(e) NULL)
  if (!is.null(lo)) lines(lo, col = "blue", lwd = 1.5)

  # Panel 3: Dispersion
  dispersion <- .dispersion_summary(d)
  hist(dispersion$sims, breaks = 20,
       main = sprintf("Dispersion (ratio = %.2f)", dispersion$ratio),
       xlab = "Simulated variance", col = "grey80", border = "grey50")
  abline(v = dispersion$obs, col = "red", lwd = 2)

  # Panel 4: Spatial correlogram
  moran_result <- NULL
  if (has_coords) {
    coords <- as.matrix(coords)
    ks_vals <- c(3, 5, 8, 12, 20)
    ks_vals <- ks_vals[ks_vals < nrow(coords)]
    I_vals <- numeric(length(ks_vals))
    p_vals <- numeric(length(ks_vals))
    for (j in seq_along(ks_vals)) {
      mi <- moran_i(r, coords = coords, weights = "knn", k = ks_vals[j])
      I_vals[j] <- mi$statistic
      p_vals[j] <- mi$p.value
    }
    sig <- p_vals < 0.05
    plot(ks_vals, I_vals, type = "b",
         xlab = "k neighbours", ylab = "Moran's I",
         main = "Spatial Correlogram",
         pch = ifelse(sig, 19, 1),
         col = ifelse(sig, "red", "black"))
    abline(h = -1 / (nrow(coords) - 1), col = "grey50", lty = 2)
    moran_result <- data.frame(k = ks_vals, I = I_vals, p = p_vals)
  }

  invisible(list(ks_p = ks_p, disp_ratio = dispersion$ratio, moran = moran_result))
}
