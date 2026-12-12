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
