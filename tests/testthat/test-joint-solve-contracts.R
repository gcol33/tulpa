.joint_solve_fixture <- function(nr = 3L, nc = 3L) {
  adj <- lapply(grid_neighbours(nr, nc), sort)
  n <- length(adj)
  list(
    responses = list(y = list(y = 1 + sin(seq_len(n)), X = matrix(1, n, 1),
                              family = "gaussian", phi = 1)),
    prior = list(list(type = "icar", n_spatial_units = n,
      spatial_idx = list(seq_len(n)), tau_grid = c(0.5, 2),
      adj_row_ptr = as.integer(c(0, cumsum(lengths(adj)))),
      adj_col_idx = as.integer(unlist(adj)) - 1L,
      n_neighbors = as.integer(lengths(adj)))),
    control = list(axis_refine = "none", auto_recenter = FALSE, prune = FALSE,
      diagnose_k = FALSE, progress = FALSE, max_iter = 100L, tol = 1e-8))
}

test_that("front doors reject invalid Newton controls before fitting", {
  doors <- list(
    function(ctl) tulpa(y ~ 1, data.frame(y = 1:3), control = ctl),
    function(ctl) tulpa_nested_laplace(control = ctl),
    function(ctl) tulpa_nested_laplace_joint(control = ctl))
  for (door in doors) {
    for (x in list(0, -1, 1.5, NA_real_, Inf, c(1, 2), "5")) {
      expect_error(door(list(max_iter = x)), "control\\$max_iter")
    }
    for (x in list(0, -1, NA_real_, Inf, c(1, 2), "small")) {
      expect_error(door(list(tol = x)), "control\\$tol")
    }
    expect_error(door(list(max_itr = 2L)), "Unknown control knob")
  }
})

skip_on_cran()

test_that("hard-constrained PSD and LM fits agree across pin storage", {
  skip_on_cran()
  for (dims in list(c(3L, 3L), c(5L, 8L))) {
    args <- do.call(.joint_solve_fixture, as.list(dims))
    dense <- do.call(tulpa_nested_laplace_joint, args)
    for (hessian in c("lm", "psd")) {
      args$control$force_sparse <- TRUE
      args$control$hessian <- hessian
      sparse <- do.call(tulpa_nested_laplace_joint, args)
      expect_true(all(sparse$converged))
      expect_true(all(is.finite(sparse$log_marginal)))
      for (key in c("log_marginal", "log_det_Q", "modes", "fitted_eta", "fitted_eta_var")) {
        expect_equal(sparse[[key]], dense[[key]], tolerance = 1e-7, info = key)
      }
      expect_lt(max(sparse$score_max), 1e-7)
    }
  }
})

test_that("joint positive-domain links find the same mode from a cold start", {
  skip_on_cran()
  n <- 8L
  prior <- list(list(type = "rw1", n_times = n,
                     temporal_idx = list(seq_len(n)), tau_grid = 1))
  for (family in c("gamma_inverse", "inverse_gaussian_1mu2", "poisson_sqrt")) {
    y <- if (family == "poisson_sqrt") rep(c(1, 3), n / 2) else seq(.7, 1.4, length.out = n)
    responses <- list(y = list(y = y, X = matrix(1, n, 1), family = family, phi = 1))
    ctl <- .joint_solve_fixture()$control
    ref <- tulpa_nested_laplace_joint(responses, prior,
      control = c(ctl, list(x_init = c(1, rep(0, n)))))
    expect_true(all(ref$converged))
    for (sparse in c(FALSE, TRUE)) {
      fit <- tulpa_nested_laplace_joint(responses, prior,
        control = c(ctl, list(force_sparse = sparse)))
      expect_true(all(fit$converged))
      expect_true(all(is.finite(fit$log_marginal)))
      expect_true(all(fit$fitted_eta > 0))
      expect_equal(fit$log_marginal, ref$log_marginal, tolerance = 1e-7)
      expect_equal(fit$modes, ref$modes, tolerance = 1e-6)
      expect_lt(max(fit$score_max), 1e-6)
    }
  }
})

test_that("joint and registry doors forward the requested consistency ESS", {
  skip_on_cran()
  seen <- numeric()
  original <- tulpa:::.hyper_consistency_pass
  testthat::local_mocked_bindings(.hyper_consistency_pass = function(..., min_ess) {
    seen <<- c(seen, min_ess)
    original(..., min_ess = min_ess)
  }, .package = "tulpa")
  args <- .joint_solve_fixture()
  args$control$var_of_means_min_ess <- 7
  do.call(tulpa_nested_laplace_joint, args)
  expect_true(length(seen) > 0L)
  expect_true(all(seen == 7))
  seen <- numeric()
  p <- args$prior[[1L]]
  p$spatial_idx <- p$spatial_idx[[1L]]
  a <- args$responses[[1L]]
  tulpa_nested_laplace(a$y, rep(1L, length(a$y)), a$X, family = a$family,
    prior = list(p), control = args$control)
  expect_true(length(seen) > 0L)
  expect_true(all(seen == 7))
})
