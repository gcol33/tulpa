test_that("sampler and Gibbs field records preserve paired draw rows", {
  D <- cbind(beta = c(1, 2), `phi_spatial[1]` = c(3, 4),
             `phi_spatial[2]` = c(5, 6), `trend[1]` = c(7, 8),
             `trend[2]` = c(9, 10))
  fit <- list(draws = D, n_fixed = 1L, fixed_names = "beta",
              spatial = list(type = "icar"),
              temporal = list(time_index = 1:2, seasonal = 0L),
              re_design = list(list()))
  fd <- list(spatial_unit = D[, 2:3], ms_temporal = D[, 4:5],
             temporal = matrix(numeric(), 2, 0),
             gp_w = matrix(numeric(), 2, 0),
             hsgp_z = matrix(numeric(), 2, 0),
             ms_local = matrix(numeric(), 2, 0))
  testthat::local_mocked_bindings(
    cpp_sampler_field_draws = function(draws) fd,
    .sampler_model_args = function(object) list(),
    .tulpa_sampler_layout = function(object) list(beta = list(c(1L, 1L))),
    .tulpa_re_map = function(object, des) matrix(1L, 1, 1),
    .tulpa_re_coef_draws = function(object, beta, keep, n_re) beta * 10,
    .package = "tulpa")
  sampler <- fit
  sampler$model_inputs <- list(spatial_spec = list(), temporal_spec = list())
  sources <- list(tulpa:::.field_source_sampler(sampler),
                  tulpa:::.field_source_gibbs(fit))
  for (src in sources) {
    expect_equal(src$modes, unname(cbind(D[, 1], D[, 1] * 10, D[, 2:5])))
    expect_identical(src$layout$beta, 1L)
    expect_identical(src$layout$re$cols, 2L)
    expect_identical(src$layout$fields[[1]]$cols, list(3:4))
    expect_identical(src$layout$fields[[2]]$cols, list(5:6))
    expect_identical(vapply(src$layout$fields, `[[`, "", "space"),
                     c("spatial", "temporal"))
    expect_equal(src$weights, c(1, 1))
    expect_identical(dim(src$theta), c(2L, 0L))
  }
})

test_that("component metadata keeps its field columns and hyperparameter prefix", {
  acc <- tulpa:::.field_cell_builder(matrix(c(1, 2), 2))
  components <- tulpa:::.field_component_builder(acc)
  components$add("nngp", "spatial", matrix(3:6, 2), list(type = "gp"),
                  prefix = "local.", hyper = list(sigma2 = c(.2, .4)),
                  restrict = list(Z = diag(2)))
  components$add("unit", "temporal", matrix(7:10, 2), list(type = "rw1"),
                  index = 2L, path = list(structure = "rw1"))
  fields <- components$fields()
  expect_equal(acc$matrix(), cbind(c(1, 2), matrix(3:6, 2), matrix(7:10, 2)))
  expect_identical(fields[[1]]$cols, list(2:3))
  expect_identical(fields[[2]]$cols, list(4:5))
  expect_equal(fields[[1]]$restrict, list(Z = diag(2)))
  expect_identical(fields[[2]]$index, 2L)
  expect_identical(fields[[2]]$path, list(structure = "rw1"))
  expect_identical(components$theta(), list(local.sigma2 = c(.2, .4)))
})
