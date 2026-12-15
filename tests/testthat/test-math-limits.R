test_that("log ranges, count limits and a half-Cauchy tail remain resolved", {
  load_cpp_fixture("math_limits")
  expect_equal(cpp_math_limits(),
               c(log(1e-18), -log(1e-18), 0, 0, 0, -Inf, -400, -1, -1),
               tolerance = 1e-13)
})

test_that("forward and reverse partials retain scale and reset across roots", {
  load_cpp_fixture("math_limits")
  for (x in c(1e-200, 1, 1e200)) {
    expect_equal(cpp_ad_limits(x), c(-1, 1, .5, .5, 0, -1, 1, .5),
                 tolerance = 1e-14)
  }
})
