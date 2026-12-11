# ---------------------------------------------------------------------------
# tgmrf P7 -- C++ fast backend (tgmrf_cpp()) equivalence with the
# R-closure path (tgmrf()).
#
# The hard exit gate (R-vs-C++ equivalence, dev_notes/plans/generic-todo.md section 8.5):
# defining the same periodic-AR1 block in R and in C++ and fitting both
# with tulpa_nested_laplace() on identical data and identical outer grid
# must agree on log_marginal and theta_mean to within a tight numerical
# tolerance. Both paths feed the same precomputed CSC triples into the
# multi-block Newton driver -- the only place they diverge is the source
# of Q(theta_k). Any discrepancy here means the C++ kernel is producing a
# different precision matrix from the R closure.
#
# Tests are skipped on CRAN because Rcpp::sourceCpp compilation is slow
# (~30-60 s the first time, < 1 s after the cache warms).
# ---------------------------------------------------------------------------

# Shared periodic-AR1 R closure -- matches the kernel in
# inst/examples/tgmrf_periodic_ar1.cpp exactly.
skip_on_cran()

test_that("rebuilding a compiled block preserves neighbouring cache entries", {
  dir <- withr::local_tempdir()
  src <- file.path(dir, "model.cpp")
  neighbour <- file.path(dir, "model-other")
  writeLines("// cache key fixture", src)
  writeLines("unrelated", neighbour)
  seen <- character()
  local_mocked_bindings(sourceCpp = function(file, cacheDir, rebuild) {
    seen <<- c(seen, cacheDir)
    stop("compile intercepted")
  }, .package = "Rcpp")
  build <- function() tgmrf_cpp(src, id = "test", init = c(x = 1),
                                cache_dir = dir, rebuild = TRUE)
  expect_error(build(), "compile intercepted")
  expect_identical(readLines(neighbour), "unrelated")
  expect_error(build(), "compile intercepted")
  writeLines("// different contents", src)
  expect_error(build(), "compile intercepted")
  expect_identical(seen[1], seen[2])
  expect_false(identical(seen[2], seen[3]))
  expect_error(tgmrf_cpp(src, "test", Inf), "finite")
  local_mocked_bindings(tulpa_cache_dir = function(...) dir, .package = "tulpa")
  expect_equal(tulpa_cache_clear(), 2L)
  expect_true(file.exists(neighbour))
  expect_true(file.exists(src))
})

make_periodic_ar1_r <- function(n, init,
                                grid_span = NULL,
                                theta_grid = NULL) {
  blk <- tgmrf(
    Q = function(theta) {
      sigma <- exp(theta[1])
      rho   <- tanh(theta[2])
      tau   <- 1 / sigma^2
      d <- rep(tau * (1 + rho^2), n)
      o <- rep(-tau * rho, n - 1L)
      M <- Matrix::bandSparse(n, k = c(-1L, 0L, 1L),
                              diagonals = list(o, d, o))
      M[1, n] <- -tau * rho
      M[n, 1] <- -tau * rho
      methods::as(methods::as(M, "generalMatrix"), "CsparseMatrix")
    },
    prior = function(theta) {
      stats::dnorm(theta[1], 0, 1, log = TRUE) +
        stats::dnorm(theta[2], 0, 1, log = TRUE)
    },
    init   = init,
    grid_span = grid_span,
    name   = "periodic_ar1_r"
  )
  if (!is.null(theta_grid)) blk$theta_grid_built <- theta_grid
  blk
}

# Locate the example .cpp -- works both under devtools::load_all (source
# tree) and under installed package (system.file).
.tgmrf_cpp_example_path <- function() {
  p <- system.file("examples", "tgmrf_periodic_ar1.cpp", package = "tulpa")
  if (nzchar(p) && file.exists(p)) return(p)
  fallback <- file.path("..", "..", "inst", "examples",
                        "tgmrf_periodic_ar1.cpp")
  if (file.exists(fallback)) return(normalizePath(fallback))
  testthat::skip("Cannot locate inst/examples/tgmrf_periodic_ar1.cpp")
}

test_that("tgmrf_cpp() compiles, registers, and fits a periodic-AR1 sim", {
  skip_on_cran()
  cpp_file <- .tgmrf_cpp_example_path()

  # kN = 80 in the .cpp.
  n <- 80L
  init <- c(log_sigma = 0, atanh_rho = atanh(0.5))
  grid_span <- list(lower = c(log(0.3), atanh(0.0)),
                    upper = c(log(3.0), atanh(0.95)))

  blk <- tgmrf_cpp(
    cpp_file = cpp_file,
    id       = "tgmrf_periodic_ar1",
    init     = init,
    grid_span = grid_span, theta_domain = c(log_sigma = "unbounded"),
    name     = "periodic_ar1_cpp"
  )

  expect_s3_class(blk, "tgmrf")
  expect_s3_class(blk, "tulpa_latent_block")
  expect_identical(blk$theta_domain, c(log_sigma = "unbounded"))
  expect_identical(blk$backend, "cpp")
  expect_identical(blk$cpp_id, "tgmrf_periodic_ar1")
  expect_identical(blk$n_latent, n)
  local({
    local_mocked_bindings(.tulpa_tgmrf_eval_mu = function(...) rep(Inf, n),
                          .package = "tulpa")
    expect_error(tgmrf_cpp(cpp_file, "tgmrf_periodic_ar1", init),
                 "mu.*finite")
  })
  expect_identical(blk$theta_dim, 2L)
  expect_identical(blk$theta_names, c("log_sigma", "atanh_rho"))

  set.seed(2026)
  sigma_true <- 0.8; rho_true <- 0.7
  z <- numeric(n)
  z[1] <- rnorm(1, 0, sigma_true)
  for (t in 2:n) {
    z[t] <- rho_true * z[t - 1] + rnorm(1, 0, sigma_true * sqrt(1 - rho_true^2))
  }
  X <- matrix(1, nrow = n, ncol = 1L)
  y <- rpois(n, exp(0.4 + z))

  fit <- tulpa_nested_laplace(
    y = y, n_trials = rep(1L, n), X = X,
    prior = blk, family = "poisson",
    control = list(max_iter = 100L, tol = 1e-8)
  )
  expect_cells_solved(fit)
  # Posterior weight should sit in a sensible band around the truth. Single
  # seed -- not a strict recovery threshold (see test-tgmrf-recovery.R).
  expect_true(abs(fit$theta_mean[1] - log(sigma_true)) < 2.0)
  expect_true(abs(tanh(fit$theta_mean[2]) - rho_true) < 0.6)
})

test_that("tgmrf_cpp() and tgmrf() agree to numerical tol on the same fit", {
  skip_on_cran()
  cpp_file <- .tgmrf_cpp_example_path()

  n <- 80L
  init <- c(log_sigma = 0, atanh_rho = atanh(0.5))

  # Shared outer grid (same theta_grid_built for both paths so they hit the
  # same joint-grid rows).
  grid <- as.matrix(expand.grid(
    log_sigma = seq(log(0.5), log(2.0), length.out = 3L),
    atanh_rho = seq(atanh(0.1), atanh(0.8), length.out = 3L)
  ))

  blk_r <- make_periodic_ar1_r(n, init, theta_grid = grid)
  blk_c <- tgmrf_cpp(
    cpp_file = cpp_file,
    id       = "tgmrf_periodic_ar1",
    init     = init,
    name     = "periodic_ar1_cpp"
  )
  blk_c$theta_grid_built <- grid

  set.seed(42)
  z <- as.numeric(arima.sim(list(ar = 0.6), n = n, sd = 0.7))
  X <- matrix(1, nrow = n, ncol = 1L)
  y <- rpois(n, exp(0.2 + z))

  fit_r <- tulpa_nested_laplace(
    y = y, n_trials = rep(1L, n), X = X,
    prior = blk_r, family = "poisson",
    control = list(max_iter = 100L, tol = 1e-10)
  )
  fit_c <- tulpa_nested_laplace(
    y = y, n_trials = rep(1L, n), X = X,
    prior = blk_c, family = "poisson",
    control = list(max_iter = 100L, tol = 1e-10)
  )

  # The two paths feed bit-identical CSC triples into the same Newton
  # driver. Tolerance is set at 1e-6 to absorb double-rounding through the
  # two different Q-construction code paths (R bandSparse + setSparse vs.
  # C++ triplet assembly) -- the inner Laplace approximation itself is
  # deterministic.
  expect_equal(fit_c$log_marginal, fit_r$log_marginal, tolerance = 1e-6)
  expect_equal(fit_c$theta_mean,   fit_r$theta_mean,   tolerance = 1e-6,
               ignore_attr = TRUE)
  expect_equal(fit_c$theta_sd,     fit_r$theta_sd,     tolerance = 1e-6,
               ignore_attr = TRUE)
  expect_equal(fit_c$modes,        fit_r$modes,        tolerance = 1e-6,
               ignore_attr = TRUE)
})


# gcol33/tulpa#216: the compiled tgmrf_cpp path must recover, not only match R on
# a single fit. The block compiles once (cached by SHA256 + ABI); fitting several
# seeds is cheap. Asserting cpp == R to 1e-6 on every seed makes the compiled path
# inherit the R closure's verified 30-seed recovery (test-tgmrf-recovery.R), and
# aggregating the cpp theta_mean confirms it actually recovers the truth.
test_that("tgmrf_cpp() recovers theta across seeds and stays R-equivalent", {
  skip_on_cran()
  skip_if_not_slow()
  cpp_file <- .tgmrf_cpp_example_path()
  n <- 80L
  sigma_true <- 0.8; rho_true <- 0.6
  init <- c(log_sigma = 0, atanh_rho = atanh(0.5))
  grid <- as.matrix(expand.grid(
    log_sigma = seq(log(0.4), log(2.0), length.out = 9L),
    atanh_rho = seq(atanh(0.1), atanh(0.85), length.out = 9L)
  ))
  blk_c <- tgmrf_cpp(cpp_file = cpp_file, id = "tgmrf_periodic_ar1",
                     init = init, name = "periodic_ar1_cpp")
  blk_c$theta_grid_built <- grid

  n_seeds <- 12L
  ls_hat <- numeric(n_seeds)
  for (s in seq_len(n_seeds)) {
    set.seed(2026L + s)
    z <- as.numeric(arima.sim(list(ar = rho_true), n = n, sd = sigma_true * sqrt(1 - rho_true^2)))
    z <- z - mean(z)
    X <- matrix(1, nrow = n, ncol = 1L)
    y <- rpois(n, exp(0.2 + z))
    blk_r <- make_periodic_ar1_r(n, init, theta_grid = grid)
    fit_c <- tulpa_nested_laplace(y, rep(1L, n), X, prior = blk_c, family = "poisson",
                                  control = list(max_iter = 100L, tol = 1e-10))
    fit_r <- tulpa_nested_laplace(y, rep(1L, n), X, prior = blk_r, family = "poisson",
                                  control = list(max_iter = 100L, tol = 1e-10))
    # cpp == R on every seed (transitive recovery)
    expect_equal(fit_c$theta_mean, fit_r$theta_mean, tolerance = 1e-6, ignore_attr = TRUE)
    ls_hat[s] <- fit_c$theta_mean[1]
  }
  # the compiled path recovers log(sigma) (median bias within the Poisson-AR1 band)
  expect_lt(abs(stats::median(ls_hat) - log(sigma_true)), 0.5)
})

test_that("the tgmrf_cpp compile cache keys on every exported header", {
  # <tulpa/tgmrf.h> reaches the AD arena and the ModelData headers through its
  # includes; a change to any of them has to miss the cache, since sourceCpp()
  # itself only rebuilds on a change to the source file.
  inc <- system.file("include", package = "tulpa")
  tmp <- tempfile("tgmrf-inc-")
  dir.create(tmp)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  file.copy(file.path(inc, "tulpa"), tmp, recursive = TRUE)
  src <- tempfile(fileext = ".cpp")
  writeLines("#include <tulpa/tgmrf.h>", src)
  on.exit(unlink(src), add = TRUE)
  key <- function() tulpa:::.tgmrf_cpp_cache_key(src, tmp)
  k0 <- key()
  expect_identical(key(), k0)
  for (h in c("autodiff_arena.h", "gp_data.h")) {
    f <- file.path(tmp, "tulpa", h)
    expect_true(file.exists(f))
    old <- readBin(f, "raw", file.size(f))
    writeBin(c(old, charToRaw("// edited\n")), f)
    expect_false(identical(key(), k0), info = h)
    writeBin(old, f)
  }
  expect_identical(key(), k0)
})
