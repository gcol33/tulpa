test_that("the two-component transport integrates in log-variance and log-length", {
  q <- c(.3, .25, .6, .75)
  transform <- function(q) tulpa:::cpp_outer_gp_polar(
    matrix(q, nrow = 1L), -.4, .7, c(.1, .6), c(.2, 1))
  mapped <- transform(q)
  inverse <- tulpa:::cpp_outer_gp_polar(mapped$points, -.4, .7, c(.1, .6), c(.2, 1), TRUE)
  expect_equal(as.numeric(inverse$points), q)
  expect_equal(inverse$log_density, mapped$log_density)
  h <- 1e-5
  jac <- vapply(seq_along(q), function(j) {
    step <- as.numeric(seq_along(q) == j) * h
    (log(transform(q + step)$points) - log(transform(q - step)$points)) / (2 * h)
  }, numeric(4))
  expect_equal(mapped$log_density, dnorm(q[1L], log = TRUE) - log(abs(det(jac))),
               tolerance = 1e-8)
})

test_that("multilinear conditional reads invert the density on the whole cube", {
  axis <- seq(0, 1, length.out = 5L)
  grid <- as.matrix(expand.grid(rep(list(axis), 4L)))
  u <- tulpa:::cpp_outer_read_design(128L, 4L, 127L)
  # The trailing coordinates integrate uniformly under 1 + x1*x2.
  ans <- tulpa:::cpp_outer_multilinear_read(u, 1 + grid[, 1L] * grid[, 2L], 5L)
  x <- ans$points
  expect_equal((x[, 1L] + x[, 1L]^2 / 4) / 1.25, u[, 1L], tolerance = 1e-12)
  expect_equal((x[, 2L] + x[, 1L] * x[, 2L]^2 / 2) / (1 + x[, 1L] / 2),
               u[, 2L], tolerance = 1e-12)
  expect_equal(x[, 3:4], u[, 3:4], tolerance = 1e-12)
  expect_equal(ans$log_jacobian, log(1.25 / (1 + x[, 1L] * x[, 2L])),
               tolerance = 1e-12)
})

test_that("the NNGP read retains the physical axis order and its integration measure", {
  grid <- as.matrix(expand.grid(local_var = c(.2, 1), local_range = c(.05, .2),
                                regional_var = c(.1, 2), regional_range = c(.3, 1)))
  res <- list(theta_grid = grid, weights = seq_len(nrow(grid)) / sum(seq_len(nrow(grid))))
  prior <- list(list(type = "nngp", name = "local", prior_range = c(.05, .1)),
                list(type = "nngp", name = "regional", prior_range = c(.3, .2)))
  transform <- tulpa:::.nl_nngp_outer_transport(res, prior, list(1:2, 3:4))
  at <- c(3:4, 1:2)
  res$theta_grid <- grid[, at]
  reversed <- tulpa:::.nl_nngp_outer_transport(res, rev(prior), list(3:4, 1:2))
  u <- matrix(c(.4, .25, .6, .75), nrow = 1L)
  read <- transform$read(u)
  expect_equal(reversed$read(u), read)
  expect_equal(reversed$physical(read$query), transform$physical(read$query)[, at, drop = FALSE])
  physical <- function(v) log(transform$physical(transform$read(v)$query))
  h <- 1e-5
  jac <- vapply(seq_len(4L), function(j) {
    step <- matrix(as.numeric(seq_len(4L) == j) * h, nrow = 1L)
    (physical(u + step) - physical(u - step)) / (2 * h)
  }, numeric(4))
  log_volume <- read$correction - transform$reference(read$query) -
    transform$log_density(read$query)
  expect_equal(log_volume, log(abs(det(jac))), tolerance = 1e-8)

  design <- function(shifts) tulpa:::.nl_sparse_read_design(
    transform, length(shifts) * 32L, 4L, 7, seed = 127L, shifts = shifts)
  first <- design(1:8)
  extra <- design(9:11)
  pooled <- Map(function(a, b) if (is.matrix(a)) rbind(a, b) else c(a, b), first, extra)
  expect_equal(pooled, design(1:11))
})

test_that("read allocation forecasts the first independent-shift count inside both budgets", {
  allocate <- tulpa:::.nl_sparse_add_shifts
  critical <- function(n) qt(1 - .05 / (2 * 19), n - 1L)
  counts <- 9:64
  ratio <- critical(counts) / critical(8) * sqrt(8 / counts)
  errors <- c(.032, .002)
  remaining <- c(.025, .0014)
  expect_equal(allocate(8, 64, errors, remaining, 19L),
               counts[which(ratio * errors[1] <= remaining[1] &
                            ratio * errors[2] <= remaining[2])[1L]])
  expect_equal(allocate(8, 10, c(Inf, Inf), remaining, 19L), 10)
})
