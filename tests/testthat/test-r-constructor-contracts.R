test_that("temporal periods are exact representable whole numbers", {
  expect_identical(temporal_multiscale("t", seasonal = 12)$seasonal, 12L)
  expect_null(temporal_multiscale("t")$seasonal)
  for (period in list(2.9, NA_real_, NaN, Inf, numeric(), c(2, 3), 1,
                     .Machine$integer.max + 1, factor("12"))) {
    expect_error(temporal_multiscale("t", seasonal = period), "seasonal")
  }
})

test_that("temporal constructors share the data-column name contract", {
  constructors <- list(
    temporal_rw1, temporal_rw2, temporal_ar1, temporal_gp,
    temporal_multiscale, function(time_var, ...) temporal_tvc(time_var, ~ x, ...))
  for (ctor in constructors) {
    expect_identical(ctor("time")$time_var, "time")
    for (name in list(NA_character_, "", character(), c("a", "b"), 1)) {
      expect_error(ctor(name), "time_var")
    }
  }
  for (ctor in constructors[-5L]) {
    expect_null(ctor("time")$group_var)
    expect_identical(ctor("time", group_var = "site")$group_var, "site")
    for (name in list(NA_character_, "", character(), c("a", "b"), 1)) {
      expect_error(ctor("time", group_var = name), "group_var")
    }
  }
  expect_identical(temporal_rw1(~ time, group_var = ~ site)$group_var, "site")
})

test_that("axis specifications preserve numeric values and reject coercion", {
  expect_identical(hyper_axis_spec("custom", c(0.2, 0.8, 0.2))$grid,
                   c(0.2, 0.8))
  for (grid in list(factor(c("0.2", "0.8")), c("0.2", "0.8"), TRUE,
                   matrix(1:4, 2), NA_real_, numeric())) {
    expect_error(hyper_axis_spec("custom", grid), "grid")
  }
  for (arg in c("log_scale", "refinable", "extend")) {
    for (value in list(NA, logical(), c(TRUE, FALSE), 1, "TRUE")) {
      args <- list(name = "custom", grid = c(1, 2))
      args[[arg]] <- value
      expect_error(do.call(hyper_axis_spec, args), arg)
    }
  }
  for (arg in c("bounds", "slab_bounds")) {
    for (value in list(c(NA, 2), c(0, NaN), c(2, 1), c(1, 1), numeric(),
                       factor(c("0", "2")), matrix(c(0, 2), 1))) {
      args <- list(name = "custom", grid = 1)
      args[[arg]] <- value
      expect_error(do.call(hyper_axis_spec, args), arg)
    }
  }
  expect_error(hyper_axis_spec("custom", 1, slab_bounds = c(0, Inf)), "slab_bounds")
  expect_error(hyper_axis_spec("custom", 1, atom_mass = factor("0.5")), "atom_mass")
  expect_error(hyper_axis_spec("custom", 1, bounds = c(2, 3)), "outside")
})

test_that("explicit and inferred axis bounds retain their distinct meanings", {
  expect_equal(hyper_axis_spec("sigma", c(1, 2))$bounds, c(0, Inf))
  expect_equal(hyper_axis_spec("rho", c(-0.2, 0.8))$bounds, c(-Inf, 1))
  expect_null(hyper_axis_spec("sigma", c(1, 2), bounds = NULL)$bounds)
  expect_null(hyper_axis_spec("custom", c(1, 2))$bounds)
  expect_equal(hyper_axis_spec("rho_car", c(0.8, 1.2))$grid, c(0.8, 1.2))
  expect_equal(hyper_axis_spec("alpha", c(0, 1, 2), log_scale = TRUE,
                               atom_mass = 0.5)$atom_mass, 0.5)
})
