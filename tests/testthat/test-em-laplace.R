# Tests for tulpa_em_laplace().
#
# We mock tulpa_laplace() with local_mocked_bindings() so the tests stay
# focused on engine plumbing — per-submodel family/offset routing,
# convergence, and validation — without exercising the C++ backend.

# Helper: build a minimal valid block. Tests override individual fields.
make_block <- function(family = "binomial",
                       n = 10L,
                       p = 2L,
                       n_trials = 1L,
                       offset = NULL) {
  list(
    y        = if (family == "gaussian") rnorm(n) else rep_len(0:1, n),
    n_trials = n_trials,
    X        = matrix(rnorm(n * p), nrow = n, ncol = p),
    family   = family,
    offset   = offset
  )
}

# Stub tulpa_laplace() that records calls and returns a deterministic mode.
make_recording_stub <- function(env) {
  env$calls <- list()
  function(...) {
    args <- list(...)
    env$calls[[length(env$calls) + 1L]] <- args
    n_fixed <- ncol(args$X)
    list(
      mode      = rep(0.1, n_fixed),
      converged = TRUE,
      n_iter    = 1L,
      H_beta    = diag(n_fixed),
      H_latent  = if (isTRUE(args$return_joint_hessian)) diag(n_fixed) else NULL
    )
  }
}


test_that("missing `family` field raises a clear error", {
  e_step <- function(fits, ...) list(weights = rep(0.5, 5))

  m_step_encode <- function(weights, ...) {
    bad <- list(
      y        = c(0, 1, 1, 0, 1),
      n_trials = NULL,
      X        = matrix(rnorm(10), nrow = 5, ncol = 2),
      offset   = NULL
      # `family` deliberately omitted
    )
    list(only = bad)
  }

  # No need to mock tulpa_laplace -- validation should fire before any call.
  expect_error(
    tulpa_em_laplace(
      e_step        = e_step,
      m_step_encode = m_step_encode,
      max_iter      = 1L,
      verbose       = FALSE
    ),
    regexp = "missing required field.*family"
  )
})


test_that("offset length mismatch raises a clear error", {
  e_step <- function(fits, ...) list(weights = rep(0.5, 5))
  m_step_encode <- function(weights, ...) {
    blk <- make_block("poisson", n = 5L, offset = rep(0.0, 7))
    list(only = blk)
  }

  expect_error(
    tulpa_em_laplace(
      e_step        = e_step,
      m_step_encode = m_step_encode,
      max_iter      = 1L,
      verbose       = FALSE
    ),
    regexp = "length\\(offset\\)"
  )
})


test_that("max_iter and tol are checked before the first E-step", {
  # max_iter = 0 ran no iteration and returned an empty `fits` list as a fit
  # (or, with n_louis > 0, failed on the undefined M-step blocks); tol = NA
  # failed at the first convergence test as a missing-value comparison.
  e_step <- function(fits, ...) stop("E-step reached")
  m_step_encode <- function(weights, ...) list(only = make_block("poisson", n = 5L))
  em <- function(...) tulpa_em_laplace(e_step, m_step_encode, verbose = FALSE, ...)
  expect_error(em(max_iter = 0L), "`max_iter` must be a single whole number >= 1")
  expect_error(em(max_iter = 2.5), "`max_iter` must be a single whole number")
  expect_error(em(tol = NA), "`tol` must be a single positive number")
  expect_error(em(tol = -1), "`tol` must be a single positive number")
  # A fractional count was truncated by as.integer(): 2.5 imputations ran 2,
  # and n_louis = 2.5 ran 2 draws.
  expect_error(em(correction = "mi", n_imputations = 2.5),
               "`n_imputations` must be a single whole number >= 2")
  expect_error(em(correction = "mi", n_imputations = 1L),
               "`n_imputations` must be a single whole number >= 2")
  expect_error(em(n_louis = 2.5), "`n_louis` must be 0")
  expect_error(em(n_louis = 1L), "`n_louis` must be 0")
  expect_error(em(n_louis = NA), "`n_louis` must be 0")
})


test_that("MI progress goes through message() like the EM iterations", {
  # The per-draw line was written with cat(), so suppressMessages() silenced
  # the EM iterations around it and left the MI lines on stdout.
  stub <- make_recording_stub(new.env())
  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")
  out <- capture.output(res <- suppressMessages(tulpa_em_laplace(
    e_step = function(fits, ...) list(weights = rep(0.5, 4)),
    m_step_encode = function(weights, ...)
      list(only = make_block("binomial", n = 4L, p = 2L)),
    correction = "mi", n_imputations = 2L, n_louis = 0L, max_iter = 1L,
    verbose = TRUE)))
  expect_length(out, 0L)
})


test_that("draw_z = NULL with non-numeric weights gives a clear error", {
  stub <- make_recording_stub(new.env())

  e_step <- function(fits, ...) list(weights = matrix(0.5, 4, 2))
  m_step_encode <- function(weights, ...) {
    list(only = make_block("binomial", n = 4L, p = 2L))
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  expect_error(
    tulpa_em_laplace(
      e_step        = e_step,
      m_step_encode = m_step_encode,
      correction    = "mi",
      n_imputations = 2L,
      max_iter      = 1L,
      verbose       = FALSE
    ),
    regexp = "numeric vector of Bernoulli"
  )
})


test_that("rubins_pool() errors on K < 2", {
  one_draw <- list(only = list(beta = c(0.1, 0.2), se = c(0.5, 0.5)))
  expect_error(rubins_pool(list(one_draw)),
               regexp = "at least 2 draws")
  expect_identical(rubins_pool(list()), list())
})


# ---------------------------------------------------------------------------
# beta_prior threading (gcol33/tulpa#27): the EM-level default reaches every
# block's tulpa_laplace() call, per-block fields override it, spatial blocks
# skip the default, and the MI / Gibbs refits inherit the same prior.
# ---------------------------------------------------------------------------

test_that("EM-level beta_prior reaches every block's tulpa_laplace call", {
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 10))
  m_step_encode <- function(weights, ...) {
    list(
      psi = make_block("binomial", n = 10L, p = 2L),
      p   = make_block("binomial", n = 10L, p = 3L)
    )
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  prior <- list(mean = 0, sd = 2.5)
  res <- tulpa_em_laplace(
    e_step, m_step_encode,
    beta_prior = prior, max_iter = 1L, verbose = FALSE
  )

  expect_equal(length(capture_env$calls), 2L)
  for (call in capture_env$calls) {
    expect_equal(call$beta_prior, prior)
  }
})


test_that("EM-level beta_prior default is not applied to spatial blocks", {
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 10))
  m_step_encode <- function(weights, ...) {
    blk <- make_block("binomial", n = 10L, p = 2L)
    blk$spatial <- list(type = "icar")  # spatial solvers carry their own prior
    list(only = blk)
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  tulpa_em_laplace(e_step, m_step_encode,
                   beta_prior = list(mean = 0, sd = 2.5),
                   max_iter = 1L, verbose = FALSE)

  expect_null(capture_env$calls[[1]]$beta_prior)
})

skip_on_cran_budget()


test_that("smoke: two homogeneous binomial submodels converge in one step", {
  skip_on_cran_budget()
  skip_if_not_installed("testthat", "3.0.0")

  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) {
    list(weights = rep(0.5, 10))
  }
  m_step_encode <- function(weights, ...) {
    list(
      psi = make_block("binomial", n = 10L, p = 2L),
      p   = make_block("binomial", n = 10L, p = 3L)
    )
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  res <- tulpa_em_laplace(
    e_step        = e_step,
    m_step_encode = m_step_encode,
    max_iter      = 5L,
    tol           = 1e-4,
    n_louis       = 0L,
    verbose       = FALSE
  )

  expect_named(res, c("fits", "weights", "n_iter", "converged", "history",
                      "correction", "inference_mode", "inference_tier", "target"))
  expect_equal(res$correction, "none")
  expect_named(res$fits, c("psi", "p"))
  # With deterministic stub returning identical modes, the second iteration
  # has zero relative change -> convergence.
  expect_true(res$converged)
  expect_lte(res$n_iter, 5L)
  # Each iteration calls tulpa_laplace once per block.
  expect_equal(length(capture_env$calls), 2L * res$n_iter)
})


test_that("heterogeneous-family: binomial + poisson are forwarded per block", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 8))

  m_step_encode <- function(weights, ...) {
    # `zero` block has n_trials = NULL to exercise the default fill;
    # `counts` carries an explicit poisson family with offset.
    zero <- make_block("binomial", n = 8L, p = 2L, offset = rep(0.1, 8))
    zero$n_trials <- NULL
    list(
      zero   = zero,
      counts = make_block("poisson",  n = 8L, p = 3L,
                           offset = log(rep(2, 8)))
    )
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  res <- tulpa_em_laplace(
    e_step        = e_step,
    m_step_encode = m_step_encode,
    max_iter      = 1L,
    verbose       = FALSE
  )

  expect_equal(length(capture_env$calls), 2L)

  # First call -> zero submodel (binomial, offset = rep(0.1, 8))
  call1 <- capture_env$calls[[1]]
  expect_equal(call1$family, "binomial")
  expect_equal(call1$offset, rep(0.1, 8))

  # Second call -> counts submodel (poisson, offset = log(rep(2, 8)))
  call2 <- capture_env$calls[[2]]
  expect_equal(call2$family, "poisson")
  expect_equal(call2$offset, log(rep(2, 8)))

  # n_trials default: NULL -> rep(1L, n).
  expect_equal(call1$n_trials, rep(1L, 8))
})


test_that("bad family string raises a clear error", {
  skip_on_cran_budget()
  e_step <- function(fits, ...) list(weights = rep(0.5, 5))
  m_step_encode <- function(weights, ...) {
    blk <- make_block("binomial", n = 5L)
    blk$family <- "exotic_family"
    list(only = blk)
  }

  expect_error(
    tulpa_em_laplace(
      e_step        = e_step,
      m_step_encode = m_step_encode,
      max_iter      = 1L,
      verbose       = FALSE
    ),
    regexp = "must be one of.*exotic_family"
  )
})


test_that("imputations preserve the EM design and the block's local prior", {
  skip_on_cran()
  X <- cbind(one = 1, x = -2:2)
  encoder <- function(cols) list(m = list(
    y = 2 + 5 * X[, "x"], X = X[, cols], family = "gaussian",
    beta_prior = list(mean = c(0, 3)[cols], sd = c(2, 0.1)[cols])))
  fit <- tulpa_em_laplace(
    function(fits) list(weights = 1:2), encoder, draw_z = rev,
    max_iter = 1L, n_louis = 0L, correction = "mi", n_imputations = 2L,
    verbose = FALSE)
  expect_equal(fit$pooled$m$mean, fit$fits$m$beta)
  expect_equal(fit$pooled$m$se, fit$fits$m$se)
})

test_that("correction = 'mi' runs n_imputations draws and pools via Rubin", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 10))
  m_step_encode <- function(weights, ...) {
    list(
      psi = make_block("binomial", n = 10L, p = 2L),
      p   = make_block("binomial", n = 10L, p = 3L)
    )
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  res <- tulpa_em_laplace(
    e_step        = e_step,
    m_step_encode = m_step_encode,
    correction    = "mi",
    n_imputations = 4L,
    max_iter      = 2L,
    tol           = 1e-12,
    verbose       = FALSE
  )

  expect_equal(res$correction, "mi")
  expect_named(res$pooled, c("psi", "p"))
  expect_length(res$draws, 4L)
  # Each draw fits both submodels -> 2 calls per draw on top of EM calls.
  expect_equal(length(capture_env$calls), 2L * res$n_iter + 2L * 4L)
  # Pooled summaries carry mean / se / V_within / V_between / V_total / K.
  expect_named(res$pooled$psi,
               c("mean", "se", "V_within", "V_between", "V_total", "df", "K"))
  expect_equal(res$pooled$psi$K, 4L)
  # Stub returns identical modes, so between-imputation variance is 0
  # and pooled se equals sqrt(within) = sqrt(1) = 1 (H_beta = I -> se = 1).
  expect_equal(res$pooled$psi$V_between, c(0, 0))
  expect_equal(res$pooled$psi$se, c(1, 1))
})


test_that("correction = 'gibbs' runs conditional MH and returns joint draws", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 10))
  m_step_encode <- function(weights, ...) {
    list(only = make_block("binomial", n = 10L, p = 2L))
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  res <- tulpa_em_laplace(
    e_step        = e_step,
    m_step_encode = m_step_encode,
    correction    = "gibbs",
    n_gibbs       = 3L,
    correction_control = list(warmup = 0L),
    max_iter      = 2L,
    tol           = 1e-12,
    verbose       = FALSE
  )

  expect_equal(res$correction, "gibbs")
  expect_null(res$pooled)
  expect_equal(dim(res$draws), c(3L, 2L))
  expect_length(res$latent_draws, 3L)
  # 1 submodel x (EM iters + n_gibbs).
  expect_equal(length(capture_env$calls), res$n_iter + 3L)
  expect_identical(res$inference_tier, 1L)
  expect_identical(res$draws_kind, "chain")
})


test_that("correction = 'mi' invokes a user-supplied draw_z", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)
  draw_calls <- 0L
  capture_env$encode_weights <- list()

  draw_z_custom <- function(weights) {
    draw_calls <<- draw_calls + 1L
    rep(0L, length(weights))
  }

  e_step <- function(fits, ...) list(weights = rep(0.5, 6))
  m_step_encode <- function(weights, ...) {
    capture_env$encode_weights[[length(capture_env$encode_weights) + 1L]] <-
      weights
    list(only = make_block("binomial", n = 6L, p = 2L))
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  res <- tulpa_em_laplace(
    e_step        = e_step,
    m_step_encode = m_step_encode,
    correction    = "mi",
    n_imputations = 5L,
    draw_z        = draw_z_custom,
    max_iter      = 1L,
    tol           = 1e-12,
    n_louis       = 0L,
    verbose       = FALSE
  )

  expect_equal(draw_calls, 5L)
  expect_equal(res$pooled$only$K, 5L)
  # MI draws (the tail of encode_weights) all see hard z = 0.
  mi_calls <- tail(capture_env$encode_weights, 5)
  expect_true(all(vapply(mi_calls,
                         function(w) all(w == 0L), logical(1))))
})


test_that("bad n_imputations / n_gibbs / draw_z raise clear errors", {
  skip_on_cran_budget()
  noop_e <- function(fits, ...) list(weights = rep(0.5, 4))
  noop_m <- function(weights, ...) {
    list(only = make_block("binomial", n = 4L, p = 2L))
  }

  expect_error(
    tulpa_em_laplace(noop_e, noop_m, correction = "mi",
                     n_imputations = 0L, max_iter = 1L, verbose = FALSE),
    regexp = "n_imputations.*>= 2"
  )
  expect_error(
    tulpa_em_laplace(noop_e, noop_m, correction = "mi",
                     n_imputations = 1L, max_iter = 1L, verbose = FALSE),
    regexp = "n_imputations.*>= 2"
  )
  expect_error(
    tulpa_em_laplace(noop_e, noop_m, correction = "gibbs",
                     n_gibbs = 0L, max_iter = 1L, verbose = FALSE),
    regexp = "n_gibbs.*>= 2"
  )
  expect_error(
    tulpa_em_laplace(noop_e, noop_m, correction = "gibbs",
                     n_gibbs = 1L, max_iter = 1L, verbose = FALSE),
    regexp = "n_gibbs.*>= 2"
  )
  expect_error(
    tulpa_em_laplace(noop_e, noop_m, correction = "mi",
                     draw_z = 42, max_iter = 1L, verbose = FALSE),
    regexp = "draw_z"
  )
})


test_that("MI applies m_step_extra per draw with continuous weights", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.4, 6))
  m_step_encode <- function(weights, ...) {
    list(only = make_block("binomial", n = 6L, p = 2L))
  }

  extra_weights <- list()
  m_step_extra <- function(fits, weights, ...) {
    extra_weights[[length(extra_weights) + 1L]] <<- weights
    fits
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  res <- tulpa_em_laplace(
    e_step, m_step_encode,
    correction    = "mi",
    n_imputations = 3L,
    m_step_extra  = m_step_extra,
    max_iter      = 1L,
    verbose       = FALSE
  )

  # m_step_extra fires n_iter times during EM + n_imputations times during MI.
  expect_equal(length(extra_weights), res$n_iter + 3L)
  # All MI calls receive the continuous converged weights (= rep(0.4, 6)
  # damped with NULL prev -> stays at 0.4 after first iter), NOT a hard 0/1.
  mi_extra <- tail(extra_weights, 3L)
  for (w in mi_extra) {
    expect_true(is.numeric(w))
    expect_true(all(w > 0 & w < 1))
  }
})


test_that("Gibbs refuses deterministic m_step_extra parameter updates", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.3, 8))
  m_step_encode <- function(weights, ...) {
    list(only = make_block("binomial", n = 8L, p = 2L))
  }

  extra_weights <- list()
  m_step_extra <- function(fits, weights, ...) {
    extra_weights[[length(extra_weights) + 1L]] <<- weights
    fits
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  expect_error(tulpa_em_laplace(
    e_step, m_step_encode,
    correction   = "gibbs",
    n_gibbs      = 3L,
    m_step_extra = m_step_extra,
    max_iter     = 1L,
    verbose      = FALSE
  ), "deterministic")
  expect_length(extra_weights, 0L)
  expect_length(capture_env$calls, 0L)
})


test_that("per-block beta_prior overrides the EM-level default", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  block_prior <- list(mean = 1, sd = 0.5)
  em_prior    <- list(mean = 0, sd = 2.5)

  e_step <- function(fits, ...) list(weights = rep(0.5, 10))
  m_step_encode <- function(weights, ...) {
    psi <- make_block("binomial", n = 10L, p = 2L)
    psi$beta_prior <- block_prior            # block overrides the EM default
    list(psi = psi, p = make_block("binomial", n = 10L, p = 3L))
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  tulpa_em_laplace(e_step, m_step_encode,
                   beta_prior = em_prior, max_iter = 1L, verbose = FALSE)

  expect_equal(capture_env$calls[[1]]$beta_prior, block_prior)  # psi: override
  expect_equal(capture_env$calls[[2]]$beta_prior, em_prior)     # p:   default
})


test_that("MI correction refits inherit the EM-level beta_prior", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 6))
  m_step_encode <- function(weights, ...) {
    list(only = make_block("binomial", n = 6L, p = 2L))
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  prior <- list(mean = 0, sd = 1.5)
  tulpa_em_laplace(
    e_step, m_step_encode,
    correction = "mi", n_imputations = 3L,
    beta_prior = prior, max_iter = 1L, verbose = FALSE
  )

  # EM iteration(s) + 3 MI refits all carry the prior.
  for (call in capture_env$calls) {
    expect_equal(call$beta_prior, prior)
  }
})


test_that("Gibbs correction refits inherit the EM-level beta_prior", {
  skip_on_cran_budget()
  capture_env <- new.env()
  stub <- make_recording_stub(capture_env)

  e_step <- function(fits, ...) list(weights = rep(0.5, 6))
  m_step_encode <- function(weights, ...) {
    list(only = make_block("binomial", n = 6L, p = 2L))
  }

  local_mocked_bindings(tulpa_laplace = stub, .package = "tulpa")

  prior <- list(mean = 0, sd = 1.5)
  tulpa_em_laplace(
    e_step, m_step_encode,
    correction = "gibbs", n_gibbs = 3L,
    beta_prior = prior, max_iter = 1L, verbose = FALSE
  )

  for (call in capture_env$calls) {
    expect_equal(call$beta_prior, prior)
  }
})


test_that(".attach_beta_se warns when H_beta is smaller than n_fixed", {
  skip_on_cran_budget()
  fit <- list(mode = c(0.1, 0.2, 0.3), H_beta = diag(1))
  expect_warning(
    out <- tulpa:::.attach_beta_se(fit, n_fixed = 3L),
    regexp = "H_beta is 1x1 but n_fixed = 3"
  )
  expect_equal(out$beta, c(0.1, 0.2, 0.3))
  expect_equal(out$se, rep(NA_real_, 3L))
})
