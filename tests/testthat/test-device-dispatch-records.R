# Device dispatch bookkeeping: the route a stage reports is the route that ran,
# a retained basis belongs to one owner, and the built-in likelihood descriptor
# reads zero inflation from the spec and the layout.

test_that("a failed device scatter is not recorded as a device call", {
  load_cpp_fixture("device_fake_backend")
  on.exit(cpp_fake_device_unregister(), add = TRUE)
  expect_identical(cpp_fake_device_register("scatter_fail"), "")
  set.seed(1)
  X <- matrix(rnorm(20), 10, 2)
  out <- tulpa:::cpp_device_scatter_batch(X, matrix(rnorm(30), 10, 3),
    matrix(1, 10, 3), matrix(1, 2, 3), "cuda", 2L, FALSE)
  expect_true(all(out$recovered))
  scatter <- out$stages[out$stages$stage == "laplace_scatter", ]
  expect_identical(scatter$cuda_calls, 0)
  expect_identical(scatter$cpu_calls, 3)
})

test_that("a basis retained for one owner is not read for another at its address", {
  out <- tulpa:::cpp_device_basis_owner_reuse("cpu")
  expect_identical(out, c(3, 7, 30, 70))
})

test_that("the built-in device descriptor reads zero inflation from the spec and layout", {
  d <- function(np, zi_spec, zi_type, has_zi)
    tulpa:::cpp_device_builtin_descriptor("poisson", np, zi_spec, zi_type, has_zi)
  plain <- d(1L, FALSE, 0L, FALSE)
  expect_true(plain$accepted)
  expect_identical(plain$variant %% 2L, 0L)
  spec_zi <- d(2L, TRUE, 0L, FALSE)
  expect_true(spec_zi$accepted)
  expect_identical(spec_zi$variant %% 2L, 1L)
  sampler_zi <- d(1L, FALSE, 1L, TRUE)
  expect_true(sampler_zi$accepted)
  expect_identical(sampler_zi$variant %% 2L, 1L)
  # Two linear predictors with no zero-inflation channel, a tag without the
  # layout's ZI block, and both channels at once are refused.
  expect_false(d(2L, FALSE, 0L, FALSE)$accepted)
  expect_false(d(1L, FALSE, 1L, FALSE)$accepted)
  expect_false(d(2L, TRUE, 1L, TRUE)$accepted)
})
