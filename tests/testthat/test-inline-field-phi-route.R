skip_on_cran()

for (correlated in c(FALSE, TRUE)) {
  test_that(sprintf("inline fields integrate an omitted variance under laplace (correlated = %s)", correlated), {
    skip_on_cran()
    set.seed(11)
    n_s <- 16L
    W <- 1 * (abs(outer(seq_len(n_s), seq_len(n_s), "-")) == 1L)
    cell <- rep(seq_len(n_s), each = 12L)
    x <- rnorm(length(cell))
    y <- 0.3 + 0.5 * x + rnorm(n_s, sd = 0.6)[cell] +
      rnorm(length(cell), sd = 0.4)
    d <- data.frame(y = y, x = x, cell = cell)
    formula <- if (correlated) {
      y ~ spatial(graph = W, formula = ~ 1 + x | cell)
    } else {
      y ~ x + spatial(graph = W, formula = ~ 1 || cell)
    }
    warnings <- character()
    omitted <- withCallingHandlers(tulpa(
      formula, d,
      family = "gaussian", mode = "laplace",
      control = list(n_draws = 100L, progress = FALSE, diagnose_k = FALSE)),
      warning = function(w) {
        warnings <<- c(warnings, conditionMessage(w))
        invokeRestart("muffleWarning")
      })
    expect_false(any(grepl("`phi` not supplied", warnings, fixed = TRUE)))
    expect_true(omitted$phi_estimated)
    expect_true("phi_y" %in% colnames(omitted$theta_grid))
    expect_gt(length(unique(omitted$theta_grid[, "phi_y"])), 1L)
    expect_equal(omitted$phi, omitted$theta_mean[["phi_y"]])
    expect_true(omitted$theta_ci_lo[["phi_y"]] < 0.4^2 &&
                  omitted$theta_ci_hi[["phi_y"]] > 0.4^2)

    stated <- suppressWarnings(tulpa(
      formula, d,
      family = "gaussian", mode = "laplace", phi = 0.4^2,
      control = list(n_draws = 100L, progress = FALSE, diagnose_k = FALSE)))
    expect_false(isTRUE(stated$phi_estimated))
    expect_false("phi_y" %in% colnames(stated$theta_grid))
    expect_equal(stated$phi, 0.4^2)

    if (!correlated) {
      conditional_warnings <- character()
      conditional <- withCallingHandlers(
        tulpa(y ~ x, d, family = "gaussian", mode = "laplace"),
        warning = function(w) {
          conditional_warnings <<- c(conditional_warnings, conditionMessage(w))
          invokeRestart("muffleWarning")
        })
      expect_identical(conditional$backend, "laplace")
      expect_equal(conditional$phi, 1)
      expect_true(any(grepl("`phi` not supplied", conditional_warnings, fixed = TRUE)))
    }
  })
}

test_that("inline Gaussian fields share the offset, weights and fixed prior", {
  d <- data.frame(y = rep(4, 12), tm = rep(1:4, 3), off = rep(1, 12))
  for (wt in c(1, 2)) {
    fit <- tulpa(y ~ offset(off) + temporal(formula = ~ 1 || tm, structure = "rw1"),
                 d, phi = 1, beta_prior = list(mean = 0, sd = 0.5),
                 weights = if (wt == 2) rep(wt, 12),
                 control = list(progress = FALSE, diagnose_k = FALSE))
    expect_equal(range(fit$modes[, 1]), rep(36 * wt / (12 * wt + 4), 2))
    expect_equal(as.numeric(fit$offset), d$off)
  }
  expect_error(tulpa(y ~ 1, d, re_prior = list(prior_sigma_scale = 1),
                     mode = "laplace", phi = 1), "not read by backend")
})

test_that("spatial and temporal bars project one common latent vector", {
  d <- data.frame(y = rep(4, 12), tm = rep(1:4, 3), off = rep(1, 12),
                  cell = rep(1:3, each = 4))
  W <- 1 * (abs(outer(1:3, 1:3, "-")) == 1)
  fit <- tulpa(y ~ offset(off) + spatial(graph = W, formula = ~ 1 || cell) +
                 temporal(formula = ~ 1 || tm, structure = "rw1"),
               d, phi = 1, beta_prior = list(mean = 0, sd = 0.5),
               control = list(progress = FALSE, diagnose_k = FALSE,
                              auto_recenter = FALSE, var_of_means_consistency = FALSE))
  expect_equal(range(fit$modes[, 1]), c(2.25, 2.25))
  expect_length(fit$bar_fields, 2L)
  expect_equal(fit$arm_layout$block_start, c(1, 4))
})
