test_that("theta_domain validates parameter names, support and initial values", {
  make <- function(domain) tgmrf(Q = function(theta) Matrix::Diagonal(3L),
    prior = function(theta) 0, init = c(alpha = 0, scale = 1), theta_domain = domain)
  expect_error(make(c(scale = "bounded")), "theta_domain")
  expect_error(make(c(tau = "positive")), "theta_domain")
  expect_error(make(c(scale = "positive", scale = "unbounded")), "theta_domain")
  expect_error(make(c(alpha = "positive")), "theta_domain")
  block <- make(c(scale = "positive"))
  expect_identical(.joint_block_domains("tgmrf", c("alpha", "scale"), block),
                   c(NA_character_, "positive"))
  for (domain in list(NULL, c(alpha = "correlation"))) {
    block <- make(domain)
    tg <- cbind(b1.alpha = c(-0.4, 0, 0.6))
    layout <- list(theta_grid = tg, axis_offsets = 0:1, blocks = list(block))
    own <- .nl_tgmrf_axes(layout)
    spec <- .joint_axis_specs_from_grid(tg, domains = .joint_grid_domains(layout),
                                        tgmrf_axes = own)[[1L]]
    expect_null(spec$atom_mass)
    expect_identical(spec$refinable, !is.null(domain))
    expect_length(.joint_ccd_atom_axes(colnames(tg), list(tg[, 1]), own), 0L)
    expect_identical(.joint_ccd_coord_tags(colnames(tg), .joint_axis_tags_raw(layout), own),
                     if (is.null(domain)) "identity" else "atanh")
  }
})

test_that("custom theta names remain columns of the Cartesian grid", {
  block <- tgmrf(Q = function(theta) Matrix::Diagonal(3), prior = function(theta) 0,
                 init = c(KEEP.OUT.ATTRS = 2, stringsAsFactors = 0),
                 theta_domain = c(KEEP.OUT.ATTRS = "positive"),
                 grid_span = list(lower = c(1, -1), upper = c(4, 1)),
                 n_grid = c(3, 2))
  grid <- .nl_block_axis_grid(block)$grid
  expect_identical(colnames(grid), names(block$init))
  expect_equal(as.numeric(grid[, 1]), rep(c(1, 2, 4), 2))
  expect_equal(as.numeric(grid[, 2]), rep(c(-1, 1), each = 3))
})

test_that("custom latent block arguments cannot silently change the model", {
  expect_error(tgmrf(function(theta) Matrix::Diagonal(3),
                     function(theta) 0, c(a = 1), obs_idx = c(1, 2.5)), "obs_idx")
  expect_error(tgmrf_cpp("unused.cpp", "field", c(a = 1), mu = identity),
               "TULPA_REGISTER_TGMRF")
  expect_error(spatiotemporal(shared = FALSE), "shared")
  expect_identical(spatiotemporal(shared = TRUE), spatiotemporal())
})

# ---------------------------------------------------------------------------
# tgmrf() — user-defined GMRF latent block (P1: constructor + formula hook)
#
# Covers:
#   * Constructor validation (Q, prior, init, mu, graph, grid_span).
#   * Shape capture (n_latent, theta_dim, theta_names, sparsity pattern).
#   * Periodic AR(1) worked example from dev_notes/plans/generic-todo.md §7.
#   * Formula parser hook: latent(tgmrf(...)) detected, evaluated, stripped.
#
# P2 (Laplace adapter) and beyond are covered in separate test files.
# ---------------------------------------------------------------------------

make_periodic_ar1 <- function(n) {
  # init uses atanh_rho = atanh(0.3) so the off-diagonals are nonzero at init.
  # With rho = 0 the precision collapses to the identity and the captured
  # sparsity pattern would lose the periodic-tridiagonal structure — fine for
  # an inner solve but misleading as a registration-time sanity check.
  tgmrf(
    Q = function(theta) {
      sigma <- exp(theta[1]); rho <- tanh(theta[2])
      d <- rep((1 + rho^2) / sigma^2, n)
      o <- rep(-rho / sigma^2, n)
      M <- Matrix::bandSparse(
        n, k = c(-1L, 0L, 1L), diagonals = list(o, d, o)
      )
      M[1, n] <- -rho / sigma^2
      M[n, 1] <- -rho / sigma^2
      methods::as(methods::as(M, "generalMatrix"), "CsparseMatrix")
    },
    prior = function(theta) {
      stats::dnorm(theta[1], 0, 1, log = TRUE) +
        stats::dnorm(theta[2], 0, 1, log = TRUE)
    },
    init = c(log_sigma = 0, atanh_rho = atanh(0.3)),
    name = "periodic_ar1"
  )
}

test_that("tgmrf() rejects a non-function Q", {
  expect_error(
    tgmrf(Q = NULL,
          prior = function(theta) 0,
          init = c(0)),
    "must be a function"
  )
})

test_that("tgmrf() rejects a non-function prior", {
  expect_error(
    tgmrf(Q = function(theta) Matrix::Diagonal(3),
          prior = "not a function",
          init = c(0)),
    "must be a function"
  )
})

test_that("tgmrf() errors when Q(init) is not a sparseMatrix", {
  expect_error(
    tgmrf(Q     = function(theta) diag(3),                 # dense base R
          prior = function(theta) 0,
          init  = c(0)),
    "must return a Matrix::sparseMatrix"
  )
})

test_that("tgmrf() catches a Q() implementation that throws", {
  bad_Q <- function(theta) stop("user bug")
  expect_error(
    tgmrf(Q = bad_Q, prior = function(theta) 0, init = c(0)),
    "raised an error.*user bug"
  )
})

test_that("tgmrf() accepts a non-zero mu and validates its return shape", {
  Q1 <- function(theta) Matrix::Diagonal(4)
  pr <- function(theta) 0
  good_mu <- function(theta) rep(theta[1], 4)
  blk <- tgmrf(Q = Q1, prior = pr, init = c(0.5), mu = good_mu)
  expect_true(is.function(blk$mu))

  bad_mu <- function(theta) rep(theta[1], 3)         # wrong length
  expect_error(
    tgmrf(Q = Q1, prior = pr, init = c(0.5), mu = bad_mu),
    "length 4"
  )
})

test_that("tgmrf() assigns default theta names when init is unnamed", {
  blk <- tgmrf(Q     = function(theta) Matrix::Diagonal(2),
               prior = function(theta) 0,
               init  = c(0.1, 0.2))
  expect_equal(blk$theta_names, c("theta_1", "theta_2"))
  expect_equal(names(blk$init), c("theta_1", "theta_2"))
})

test_that("print.tgmrf() runs without error", {
  blk <- make_periodic_ar1(8)
  expect_output(print(blk), "<tgmrf>")
  expect_output(print(blk), "n_latent.*8")
  expect_output(print(blk), "log_sigma, atanh_rho")
})

test_that("summary.tgmrf() prints prior value and grid span", {
  Q1 <- function(theta) Matrix::Diagonal(3)
  pr <- function(theta) -0.5 * sum(theta^2)
  blk <- tgmrf(Q = Q1, prior = pr, init = c(a = 0.4, b = -0.2),
               grid_span = list(lower = c(-3, -3), upper = c(3, 3)))
  expect_output(summary(blk), "log prior at init")
  expect_output(summary(blk), "theta grid span")
})

# ---------------------------------------------------------------------------
# Formula parser hook
# ---------------------------------------------------------------------------

test_that("find_latent_terms() locates latent(...) calls in the AST", {
  blk <- make_periodic_ar1(4)
  f   <- y ~ x + latent(blk)
  matched <- find_latent_terms(f[[3]])
  expect_length(matched, 1L)
  expect_true(is.call(matched[[1]]))
  expect_identical(matched[[1]][[1]], as.name("latent"))
})

test_that("find_latent_terms() returns NULL when no latent term is present", {
  expect_null(find_latent_terms((y ~ x + (1 | g))[[3]]))
  expect_null(find_latent_terms((y ~ x1 + x2)[[3]]))
})

test_that("no_latent_terms() strips latent(...) calls", {
  blk <- make_periodic_ar1(4)
  rhs <- (y ~ x + latent(blk))[[3]]
  clean <- no_latent_terms(rhs)
  expect_false(grepl("latent", paste(deparse(clean), collapse = ""), fixed = TRUE))
})

test_that("tulpa_parse_formula() handles a latent-only RHS", {
  blk <- make_periodic_ar1(5)
  pf  <- tulpa_parse_formula(y ~ latent(blk))
  expect_equal(pf$n_latent_blocks, 1L)
  # Fixed formula collapses to `y ~ 1`.
  expect_equal(
    trimws(paste(deparse(pf$fixed_formula), collapse = "")),
    "y ~ 1"
  )
})

test_that("tulpa_parse_formula() errors when latent() wraps a non-block", {
  not_a_block <- list(foo = 1)
  expect_error(
    tulpa_parse_formula(y ~ latent(not_a_block)),
    "tulpa latent-block object"
  )
})

test_that("tulpa_parse_formula() prints latent-block summary", {
  blk <- make_periodic_ar1(7)
  pf <- tulpa_parse_formula(y ~ x + latent(blk))
  expect_output(print(pf), "Latent blocks: 1")
  expect_output(print(pf), "periodic_ar1")
})

test_that("tgmrf inner nested-Laplace solves run with progress off (#890)", {
  # The pilot and every per-theta cell suppress outer-grid progress.
  seen <- list()
  record <- function(progress) {
    seen[[length(seen) + 1L]] <<- progress
    list(log_marginal = 0, theta_grid = matrix(0, 1, 2))
  }
  fake_nl <- function(..., control = list()) record(control)
  fake_cell <- function(..., progress = .nl_progress_args(list(progress = FALSE))) {
    record(progress)
  }
  testthat::local_mocked_bindings(tulpa_nested_laplace = fake_nl,
    .nl_solve_cells = fake_cell, .package = "tulpa")
  blk <- make_periodic_ar1(4)
  y <- c(0L, 1L, 2L, 1L)
  X <- matrix(1, 4, 1)
  lm <- .tgmrf_make_log_marginal(y, rep(1L, 4), X, blk, obs_idx = 1:4,
                                 re_idx = NULL, n_re_groups = 0L,
                                 sigma_re = 1, family = "poisson", phi = 1,
                                 max_iter = 5L, tol = 1e-6, n_threads = 1L)
  lm$raw(c(0, 0))
  lm$eval(c(0, 0))
  .tgmrf_pilot(y, rep(1L, 4), X, blk, obs_idx = 1:4, family = "poisson")
  expect_length(seen, 3L)
  for (ctl in seen) expect_identical(ctl$progress, FALSE)
})

test_that("pilot_axis_points is the block's n_grid on the pilot block", {
  # The nested-Laplace door lays the pilot grid from n_grid, as it lays the
  # block's default grid, so an override changes the node count and nothing
  # else about how the door treats the axes.
  seen <- NULL
  fake_nl <- function(..., prior, control = list()) {
    seen <<- prior
    list(log_marginal = 0, theta_grid = matrix(0, 1, 2))
  }
  testthat::local_mocked_bindings(tulpa_nested_laplace = fake_nl,
                                  .package = "tulpa")
  blk <- make_periodic_ar1(4)
  blk$theta_grid_built <- matrix(0, 1, 2)
  y <- c(0L, 1L, 2L, 1L)
  X <- matrix(1, 4, 1)
  .tgmrf_pilot(y, rep(1L, 4), X, blk, obs_idx = 1:4, family = "poisson")
  expect_identical(seen$theta_grid_built, blk$theta_grid_built)
  expect_null(seen$n_grid)
  .tgmrf_pilot(y, rep(1L, 4), X, blk, obs_idx = 1:4, family = "poisson",
               pilot_axis_points = 7)
  expect_identical(seen$n_grid, c(7L, 7L))
  expect_null(seen$theta_grid_built)
  expect_error(.tgmrf_pilot(y, rep(1L, 4), X, blk, obs_idx = 1:4,
                            family = "poisson", pilot_axis_points = 1),
               "`pilot_axis_points` must be")
})

skip_on_cran_budget()

test_that("tgmrf() builds the periodic AR1 worked example", {
  skip_on_cran_budget()
  blk <- make_periodic_ar1(20)
  expect_s3_class(blk, "tgmrf")
  expect_s3_class(blk, "tulpa_latent_block")
  expect_equal(blk$n_latent, 20L)
  expect_equal(blk$theta_dim, 2L)
  expect_equal(blk$theta_names, c("log_sigma", "atanh_rho"))
  expect_equal(blk$name, "periodic_ar1")
  expect_equal(blk$backend, "r")
})

test_that("tgmrf() captures Q sparsity pattern at init", {
  skip_on_cran_budget()
  blk <- make_periodic_ar1(10)
  expect_s4_class(blk$pattern, "dgCMatrix")
  expect_equal(dim(blk$pattern), c(10L, 10L))
  # Periodic tridiagonal: 3 nonzeros per row (self + two neighbours, wrap).
  expect_equal(Matrix::nnzero(blk$pattern), 10L * 3L)
})

test_that("tgmrf() rejects empty / non-numeric init", {
  skip_on_cran_budget()
  Q1 <- function(theta) Matrix::Diagonal(3)
  pr <- function(theta) 0
  expect_error(tgmrf(Q = Q1, prior = pr, init = numeric(0)), "length >= 1")
  expect_error(tgmrf(Q = Q1, prior = pr, init = "abc"),     "numeric")
  expect_error(tgmrf(Q = Q1, prior = pr, init = c(0, NA)),  "finite")
})

test_that("tgmrf() errors on non-square Q", {
  skip_on_cran_budget()
  expect_error(
    tgmrf(Q     = function(theta) Matrix::sparseMatrix(i = c(1, 2),
                                                       j = c(1, 2),
                                                       x = c(1, 1),
                                                       dims = c(3, 2)),
          prior = function(theta) 0,
          init  = c(0)),
    "must be square"
  )
})

test_that("tgmrf() errors on asymmetric Q", {
  skip_on_cran_budget()
  asym_Q <- function(theta) {
    Matrix::sparseMatrix(i = c(1, 1, 2, 2),
                         j = c(1, 2, 1, 2),
                         x = c(1, 0.3, 0.7, 1),
                         dims = c(2, 2))
  }
  expect_error(
    tgmrf(Q = asym_Q, prior = function(theta) 0, init = c(0)),
    "must be symmetric"
  )
})

test_that("GMRF registration requires finite precision and mean at init", {
  for (v in c(NA_real_, NaN, Inf, -Inf)) {
    expect_error(tgmrf(function(theta) Matrix::Diagonal(2, c(1, v)),
                       function(theta) 0, init = 0), "Q.*finite")
    expect_error(tgmrf(function(theta) Matrix::Diagonal(2),
                       function(theta) 0, init = 0,
                       mu = function(theta) c(0, v)), "mu.*finite")
  }
})

test_that("tgmrf() catches a prior() that throws", {
  skip_on_cran_budget()
  expect_error(
    tgmrf(Q     = function(theta) Matrix::Diagonal(2),
          prior = function(theta) stop("prior bug"),
          init  = c(0)),
    "raised an error.*prior bug"
  )
})

test_that("tgmrf() errors when prior(init) is not a finite scalar", {
  skip_on_cran_budget()
  Q1 <- function(theta) Matrix::Diagonal(3)
  expect_error(
    tgmrf(Q = Q1, prior = function(theta) c(1, 2), init = c(0)),
    "finite numeric scalar"
  )
  expect_error(
    tgmrf(Q = Q1, prior = function(theta) NA_real_, init = c(0)),
    "finite numeric scalar"
  )
  expect_error(
    tgmrf(Q = Q1, prior = function(theta) Inf, init = c(0)),
    "finite numeric scalar"
  )
})

test_that("tgmrf() validates an optional graph pattern", {
  skip_on_cran_budget()
  Q1 <- function(theta) {
    Matrix::sparseMatrix(i = c(1, 2, 3, 1, 2),
                         j = c(1, 2, 3, 2, 1),
                         x = c(1, 1, 1, -0.3, -0.3),
                         dims = c(3, 3))
  }
  pr <- function(theta) 0
  # Graph covering the diagonal + (1,2)/(2,1): superset OK.
  g_ok <- Matrix::sparseMatrix(i = c(1, 2, 3, 1, 2),
                               j = c(1, 2, 3, 2, 1),
                               x = c(1, 1, 1, 1, 1),
                               dims = c(3, 3))
  expect_silent(tgmrf(Q = Q1, prior = pr, init = c(0), graph = g_ok))
  g_unknown <- g_ok
  g_unknown[1, 2] <- NA_real_
  expect_error(tgmrf(Q = Q1, prior = pr, init = 0, graph = g_unknown),
               "1 nonzero entries outside")

  # Graph missing the (1,2) edge: subset check must fail.
  g_bad <- Matrix::sparseMatrix(i = c(1, 2, 3),
                                j = c(1, 2, 3),
                                x = c(1, 1, 1),
                                dims = c(3, 3))
  expect_error(
    tgmrf(Q = Q1, prior = pr, init = c(0), graph = g_bad),
    "nonzero entries outside.*graph"
  )

  # Graph with mismatched dims.
  g_bad_dims <- Matrix::Diagonal(4)
  expect_error(
    tgmrf(Q = Q1, prior = pr, init = c(0), graph = g_bad_dims),
    "must be 3 x 3"
  )
})

test_that("tgmrf() validates grid_span shape and ordering", {
  skip_on_cran_budget()
  Q1 <- function(theta) Matrix::Diagonal(2)
  pr <- function(theta) 0
  expect_silent(
    tgmrf(Q = Q1, prior = pr, init = c(0, 0),
          grid_span = list(lower = c(-3, -3), upper = c(3, 3)))
  )
  expect_error(
    tgmrf(Q = Q1, prior = pr, init = c(0, 0),
          grid_span = list(lower = c(-3), upper = c(3))),
    "length 2"
  )
  expect_error(
    tgmrf(Q = Q1, prior = pr, init = c(0, 0),
          grid_span = list(lower = c(2, 2), upper = c(1, 1))),
    "strictly below"
  )
  expect_error(
    tgmrf(Q = Q1, prior = pr, init = c(0, 0),
          grid_span = list(lower = c(-3, -3))),
    "components `lower` and `upper`"
  )
})

test_that("find_latent_terms() finds multiple latent(...) calls", {
  skip_on_cran_budget()
  blk1 <- make_periodic_ar1(4)
  blk2 <- make_periodic_ar1(6)
  f <- y ~ latent(blk1) + latent(blk2)
  expect_length(find_latent_terms(f[[3]]), 2L)
})

test_that("no_latent_terms() returns NULL when only latent(...) remains", {
  skip_on_cran_budget()
  blk <- make_periodic_ar1(4)
  rhs <- (y ~ latent(blk))[[3]]
  expect_null(no_latent_terms(rhs))
})

test_that("tulpa_parse_formula() captures latent blocks and strips them from fixed RHS", {
  skip_on_cran_budget()
  blk <- make_periodic_ar1(12)
  pf  <- tulpa_parse_formula(y ~ x1 + x2 + latent(blk))
  expect_s3_class(pf, "tulpa_parsed_formula")
  expect_equal(pf$n_latent_blocks, 1L)
  expect_identical(pf$latent_blocks[[1]], blk)
  expect_false(grepl("latent",
                     paste(deparse(pf$fixed_formula), collapse = ""),
                     fixed = TRUE))
  # Fixed effects formula should still have x1 + x2.
  expect_equal(pf$response, "y")
  expect_true(grepl("x1", paste(deparse(pf$fixed_formula), collapse = "")))
})

test_that("tulpa_parse_formula() handles latent(...) alongside RE bars", {
  skip_on_cran_budget()
  blk <- make_periodic_ar1(8)
  pf  <- tulpa_parse_formula(y ~ x + (1 | g) + latent(blk))
  expect_equal(pf$n_re_terms, 1L)
  expect_equal(pf$n_latent_blocks, 1L)
  expect_equal(pf$random_effects[[1]]$group_var, "g")
})

test_that("tulpa_parse_formula() supports multiple latent(...) terms", {
  skip_on_cran_budget()
  blk1 <- make_periodic_ar1(4)
  blk2 <- make_periodic_ar1(6)
  pf <- tulpa_parse_formula(y ~ latent(blk1) + x + latent(blk2))
  expect_equal(pf$n_latent_blocks, 2L)
  # Preserve order of appearance.
  expect_equal(pf$latent_blocks[[1]]$n_latent, 4L)
  expect_equal(pf$latent_blocks[[2]]$n_latent, 6L)
})
