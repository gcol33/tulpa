# A host-memory backend registered through "tulpa_device_register" stands in
# for tulpaGPU, so the registration checks and the engine's verification of a
# device factor run without a GPU.

test_that("a malformed backend registration is refused with its reason", {
  load_cpp_fixture("device_fake_backend")
  expect_identical(cpp_fake_device_register_invalid("backend"),
                   "no device backend was supplied")
  expect_identical(cpp_fake_device_register_invalid("layout"),
                   "the device backend supplied no interface layout")
  expect_match(cpp_fake_device_register_invalid("abi"),
               "built against device interface")
  expect_error(tulpa:::cpp_device_probe("nngp_cholesky", 10, 3L, "cuda"),
               "tulpaGPU package, which is not loaded")
})

test_that("a device Cholesky factor is used only when it factors its matrix", {
  load_cpp_fixture("device_fake_backend")
  on.exit(cpp_fake_device_unregister(), add = TRUE)
  set.seed(2)
  n <- 4L
  spd <- function() {
    A <- crossprod(matrix(rnorm(n * n), n)) + diag(n)
    as.vector(t(A))
  }
  matrices <- rbind(spd(), spd(), spd())
  cpu <- tulpa:::cpp_device_cholesky(matrices, n, "cpu")
  for (k in seq_len(nrow(matrices))) {
    L <- matrix(cpu$factors[k, ], n, n, byrow = TRUE)
    expect_equal(L %*% t(L), matrix(matrices[k, ], n, n, byrow = TRUE))
  }

  expect_identical(cpp_fake_device_register("exact"), "")
  device <- tulpa:::cpp_device_cholesky(matrices, n, "cuda")
  expect_true(device$used_cuda)
  expect_equal(device$factors, cpu$factors, tolerance = 1e-12)
  expect_identical(tulpa:::cpp_device_probe("nngp_cholesky", 10, 3L, "cuda")$device, "cuda")

  # A sign error leaves every diagonal of L L' unchanged.
  expect_identical(cpp_fake_device_register("flip"), "")
  expect_error(tulpa:::cpp_device_cholesky(matrices, n, "cuda"),
               "verify factor failed .*batch index 0")
  expect_identical(cpp_fake_device_register("row_major"), "")
  expect_error(tulpa:::cpp_device_cholesky(matrices, n, "cuda"), "verify factor failed")

  cpp_fake_device_unregister()
  expect_error(tulpa:::cpp_device_cholesky(matrices, n, "cuda"),
               "tulpaGPU package, which is not loaded")
})
