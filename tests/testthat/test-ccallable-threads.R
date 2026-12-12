# A getter resolves its C callable on R's main thread only; once resolved it is
# read from any thread.

test_that("a C callable is resolved on the main thread and then read from any", {
  load_cpp_fixture("ccallable_threads")
  out <- cpp_test_ccallable_threads()
  expect_match(out$before, "first requested off R's main thread")
  expect_true(out$cap >= 1L)
  expect_identical(out$worker_caps, rep(out$cap, 8L))
})
