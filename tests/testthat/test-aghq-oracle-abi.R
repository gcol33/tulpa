# A native random-effect oracle carries the interface version its DLL was
# compiled against; every engine entry that receives one refuses another.

test_that("an oracle compiled against another ABI version is refused", {
  load_cpp_fixture("aghq_oracle_abi")
  set.seed(3)
  n <- 20L; g <- rep(1:4, each = 5L)
  X <- cbind(1, rnorm(n)); Z <- matrix(1, n, 1L)
  y <- rbinom(n, 1L, 0.5)
  make <- function() tulpa:::cpp_glmm_oracle_make("binomial", 1, y, rep(1, n), X, Z, g, 4L)
  par <- c(0, 0, 0)
  ok <- make()
  expect_true(is.finite(tulpa:::cpp_aghq_objective(par, ok, 1L, TRUE, 3L, 1)))

  stale <- make()
  cpp_test_oracle_set_abi(stale, cpp_test_oracle_abi_version() - 1L)
  msg <- "compiled against tulpa ABI version"
  expect_error(tulpa:::cpp_aghq_objective(par, stale, 1L, TRUE, 3L, 1), msg)
  expect_error(tulpa:::cpp_aghq_objective_grad(par, stale, 1L, TRUE, 3L, 1), msg)
  expect_error(tulpa:::cpp_aghq_blups(par, stale, 1L, TRUE), msg)
})
