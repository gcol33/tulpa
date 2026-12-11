
test_that("each progress.* knob still reaches its own slot", {
  r <- .nl_progress_args(list(progress.file = "hb.log", progress.every = 5L,
                              progress.throttle = 1))
  expect_identical(r$progress_file, "hb.log")
  expect_identical(r$progress_every, 5L)
  expect_identical(r$progress_throttle, 1)
})

test_that("an explicit progress = FALSE wins over any progress.* knob", {
  expect_false(.nl_progress_args(list(progress = FALSE))$progress)
  r <- .nl_progress_args(list(progress = FALSE, progress.file = "a"))
  expect_false(r$progress)
  expect_identical(r$progress_file, "a")
})

skip_on_cran_budget()
# Outer-grid progress knobs are resolved by EXACT key (gcol33/tulpa#719).
#
# `progress` is a strict prefix of `progress.every`, `progress.throttle` and
# `progress.file`, and `$` on a list partial-matches. Read with `$`, a control
# list carrying exactly ONE of the three returned that knob's value for
# `progress`, and `isTRUE()` of a file path or a cadence is FALSE -- so asking
# for the heartbeat file switched the console bar off. Carrying TWO made the
# prefix ambiguous, `$` returned NULL, and the default came back: the resolved
# setting was not monotone in the number of knobs set, which is what kept it
# out of sight.
#
# The two channels are independent by design: `progress` gates the console bar,
# `progress.file` is emitted whenever non-empty. Only an explicit `progress`
# turns the bar off.

test_that("a progress.* knob alone leaves the console bar on", {
  skip_on_cran_budget()
  for (ctl in list(list(progress.file = "hb.log"),
                   list(progress.every = 5L),
                   list(progress.throttle = 1),
                   list(progress.file = "a", progress.every = 5L))) {
    expect_true(.nl_progress_args(ctl)$progress,
                info = paste(deparse(ctl), collapse = ""))
  }
})

test_that("a progress.* knob suppresses the scoped-option fallback", {
  skip_on_cran_budget()
  # `has_ctrl` decides whether the fit-scoped `tulpa.nl_progress` option is
  # taken instead. A control list stating any knob is a decision and must not
  # be overridden by the option.
  op <- options(tulpa.nl_progress = list(progress = FALSE, progress_every = 99L,
                                         progress_throttle = 9, progress_file = "opt"))
  on.exit(options(op), add = TRUE)
  expect_identical(.nl_progress_args(list())$progress_every, 99L)
  r <- .nl_progress_args(list(progress.file = "ctl"))
  expect_identical(r$progress_file, "ctl")
  expect_true(r$progress)
})

test_that("a wrapper of the grid drivers is quiet unless progress is asked for", {
  op <- options(tulpa.nl_progress = NULL)
  on.exit(options(op), add = TRUE)
  expect_false(.nl_progress_args(.nl_quiet_progress(list()))$progress)
  expect_false(.nl_progress_args(.nl_quiet_progress(NULL))$progress)
  expect_true(.nl_progress_args(.nl_quiet_progress(list(progress = TRUE)))$progress)
  r <- .nl_progress_args(.nl_quiet_progress(list(progress.file = "hb.log",
                                                 progress.every = 5L)))
  expect_false(r$progress)
  expect_identical(r$progress_file, "hb.log")
  expect_identical(r$progress_every, 5L)
})

test_that("a wrapper leaves a fit-scoped progress request in force", {
  scoped <- list(progress = TRUE, progress_every = 3L, progress_throttle = 0,
                 progress_file = "")
  op <- options(tulpa.nl_progress = scoped)
  on.exit(options(op), add = TRUE)
  expect_identical(.nl_progress_args(.nl_quiet_progress(list())), scoped)
  expect_false(.nl_progress_args(.nl_quiet_progress(list(progress = FALSE)))$progress)
})

test_that("tulpa() prints no cell progress by default on any nested route", {
  skip_on_cran()
  set.seed(4)
  d <- data.frame(x = rnorm(120), t = rep(1:12, 10),
                  g = factor(rep(1:10, each = 12)))
  d$y <- rpois(120, exp(0.2 + 0.3 * d$x))
  d$z <- 0.2 + 0.3 * d$x + rnorm(120)
  op <- options(tulpa.nl_progress = NULL)
  on.exit(options(op), add = TRUE)
  out_field <- utils::capture.output(fit <- suppressWarnings(
    tulpa(y ~ x, data = d, family = "poisson", temporal = temporal_rw1("t"))))
  expect_identical(fit$backend, "nested_laplace")
  expect_identical(out_field, character(0))
  out_arm <- utils::capture.output(fit <- suppressWarnings(
    tulpa(z ~ x + (1 | g), data = d, family = "gaussian")))
  expect_identical(fit$backend, "nested_laplace_joint")
  expect_identical(out_arm, character(0))
  out_asked <- utils::capture.output(suppressWarnings(
    tulpa(y ~ x, data = d, family = "poisson", temporal = temporal_rw1("t"),
          control = list(progress = TRUE))))
  expect_true(any(grepl("cells", out_asked, fixed = TRUE)))
})
