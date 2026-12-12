
test_that("crossed groups retain tuple identity at training and prediction", {
  d <- data.frame(y = 1:6, a = factor(rep(c("a:b", "a", "a\\:b"), 2)),
                  b = rep(c("c", "b:c", "c"), 2))
  for (f in list(y ~ (1 | a:b), y ~ (1 | a/b))) {
    pf <- tulpa_parse_formula(f)
    md <- tulpa_build_model_data(pf, d)
    k <- md$n_re_terms
    rt <- md$re_terms[[k]]
    expect_equal(rt$n_groups, 3L)
    expect_identical(rt$group_idx[1:3], rt$group_idx[4:6])
    new <- droplevels(d[c(3, 1), ])
    at <- tulpa:::.tulpa_re_design_at(list(formula = f, re_design = md$re_terms), new)
    expect_identical(at[[k]]$group_idx, rt$group_idx[c(3, 1)])
  }
  g <- data.frame(y = 1:2, s = c(0.5, 1.5), p = c("a", "b"))
  md <- tulpa_build_model_data(tulpa_parse_formula(y ~ (1 | s:p)), g)
  expect_setequal(md$re_terms[[1L]]$levels, c("0.5:a", "1.5:b"))
})

test_that("the response is evaluated once and never needs predictor contrasts", {
  n <- 0L
  response <- function(x) { n <<- n + 1L; x }
  md <- tulpa_build_model_data(tulpa_parse_formula(response(y) ~ 1),
                               data.frame(y = rep(FALSE, 3)))
  expect_identical(n, 1L)
  expect_identical(md$y, rep(FALSE, 3))
})

test_that("slope intercepts and unary plus follow the formula design", {
  d <- data.frame(y = 1:4, x = 1:4, g = rep(1:2, 2))
  for (f in list(y ~ (0 + x + 1 | g), y ~ (+x | g))) {
    rt <- tulpa_build_model_data(tulpa_parse_formula(f), d)$re_terms[[1L]]
    expect_equal(tulpa:::.re_term_Z(rt, 4L), unname(model.matrix(~ x, d)),
                 ignore_attr = TRUE)
  }
})

test_that("a field term retains the column name and a logical design predicts one row", {
  expect_identical(tulpa:::.special_term_var(list(quote(spatial(`area id`))), "spatial"),
                   "area id")
  d <- data.frame(z = c(TRUE, FALSE))
  X <- tulpa:::.zi_design(~ z, d, 2, record = TRUE)
  new <- tulpa:::.zi_design(~ z, d[1, , drop = FALSE], 1, spec = attr(X, "design_spec"))
  expect_equal(new[1, ], X[1, ])
})

test_that("findbars handles multiple RE terms", {
  f <- y ~ x + (1 | group) + (x || site)
  bars <- findbars(f[[3]])
  expect_length(bars, 2)
})

test_that("findbars returns NULL for no RE", {
  f <- y ~ x1 + x2
  bars <- findbars(f[[3]])
  expect_null(bars)
})

test_that("nobars removes bar terms from AST", {
  f <- y ~ x + (1 | group)
  clean <- nobars(f[[3]])
  # Should just be x (no bar term)
  expect_false(grepl("|", deparse(clean), fixed = TRUE))
})

test_that("nobars handles formula with only RE terms", {
  f <- y ~ (1 | group)
  clean <- nobars(f[[3]])
  expect_null(clean)
})

test_that("|| keeps (x || g) as one term with intercept + slope, correlated=FALSE", {
  pf <- tulpa_parse_formula(y ~ (x || g))
  expect_equal(pf$n_re_terms, 1)
  expect_true(pf$random_effects[[1]]$has_intercept)
  expect_length(pf$random_effects[[1]]$slope_terms, 1)
  expect_false(pf$random_effects[[1]]$correlated)
})

test_that("tulpa_parse_formula handles crossed RE", {
  pf <- tulpa_parse_formula(y ~ x + (1 | site) + (1 | year))
  expect_equal(pf$n_re_terms, 2)
  expect_equal(pf$random_effects[[1]]$group_var, "site")
  expect_equal(pf$random_effects[[2]]$group_var, "year")
})

test_that("formula parser handles backtick-quoted names", {
  df <- data.frame(
    y = rnorm(30),
    `weird name` = rnorm(30),
    group = rep(1:3, each = 10),
    check.names = FALSE
  )
  pf <- tulpa_parse_formula(y ~ `weird name` + (1 + `weird name` | group))
  expect_equal(pf$n_re_terms, 1)
  expect_true(pf$random_effects[[1]]$has_intercept)

  md <- tulpa_build_model_data(pf, df)
  expect_equal(md$re_terms[[1]]$n_coefs, 2)  # intercept + slope
})

test_that("formula parser handles I(x^2) in slopes", {
  set.seed(99)
  df <- data.frame(
    y = rnorm(40),
    x = rnorm(40),
    group = rep(1:4, each = 10)
  )
  pf <- tulpa_parse_formula(y ~ x + I(x^2) + (1 + I(x^2) | group))
  expect_equal(pf$n_re_terms, 1)
  expect_true(pf$random_effects[[1]]$has_intercept)

  md <- tulpa_build_model_data(pf, df)
  expect_equal(md$re_terms[[1]]$n_coefs, 2)  # intercept + I(x^2)
})

test_that("formula parser handles multiple slopes correctly", {
  set.seed(7)
  df <- data.frame(
    y = rnorm(50),
    x1 = rnorm(50),
    x2 = rnorm(50),
    group = rep(1:5, each = 10)
  )
  pf <- tulpa_parse_formula(y ~ x1 + x2 + (1 + x1 + x2 | group))
  md <- tulpa_build_model_data(pf, df)
  expect_equal(md$re_terms[[1]]$n_coefs, 3)  # intercept + x1 + x2
  expect_equal(ncol(md$re_terms[[1]]$slope_matrix), 2)
})

test_that("backtick-quoted response is evaluated correctly", {
  df <- data.frame(check.names = FALSE,
                   `weird name` = rnorm(20),
                   x = rnorm(20),
                   g = rep(1:2, each = 10))
  pf <- tulpa_parse_formula(`weird name` ~ x + (1 | g))
  md <- tulpa_build_model_data(pf, df)
  expect_equal(length(md$y), 20L)
})

test_that("missing nested-group columns produce a clear error", {
  df <- data.frame(y = 1:6, a = rep(letters[1:3], 2))
  pf <- tulpa_parse_formula(y ~ (1 | a/b))
  expect_error(tulpa_build_model_data(pf, df), "not found in data")
})

test_that("absent offset() returns NULL, not zeros", {
  df <- data.frame(y = 1:5, x = 1:5)
  pf <- tulpa_parse_formula(y ~ x)
  md <- tulpa_build_model_data(pf, df)
  expect_null(md$offset)
})

# ============================================================================
# Slope formula carries the original formula's environment
# ============================================================================

test_that("slope construction can find user-scope helpers via formula env", {
  # Define a helper in the calling scope; reference it from a slope.
  custom_scale <- function(z) (z - mean(z)) / sd(z)
  set.seed(19)
  df <- data.frame(y = rnorm(30), x = rnorm(30), g = rep(1:3, each = 10))
  f <- y ~ custom_scale(x) + (1 + custom_scale(x) | g)
  pf <- tulpa_parse_formula(f)
  # Slope build must not bail out looking for `custom_scale`
  md <- tulpa_build_model_data(pf, df)
  expect_equal(md$re_terms[[1]]$n_coefs, 2L)
})

test_that("the strippers still remove what they own, transform beside it", {
  expect_equal(nobars(quote(y ~ x + (1 | g) + poly(z, 3, raw = TRUE))),
               quote(y ~ x + poly(z, 3, raw = TRUE)))
  expect_equal(nobars(quote(y ~ x + (1 | g) + (z || h))), quote(y ~ x))
  expect_equal(no_latent_terms(quote(y ~ x + latent(b) + cut(z, breaks = 3))),
               quote(y ~ x + cut(z, breaks = 3)))
  expect_equal(no_special_terms(quote(y ~ x + spatial(s) + log(z, base = 2)),
                                "spatial"),
               quote(y ~ x + log(z, base = 2)))
})

test_that("tulpa_parse_formula handles a zero-argument call on the RHS (#816)", {
  parsed <- tulpa_parse_formula(y ~ x + I(Sys.Date() > 0))
  expect_s3_class(parsed$fixed_formula, "formula")
  expect_equal(parsed$fixed_formula, y ~ x + I(Sys.Date() > 0))
})

skip_on_cran_budget()
test_that("findbars finds bar terms in formula AST", {
  skip_on_cran_budget()
  f <- y ~ x + (1 | group)
  bars <- findbars(f[[3]])
  expect_length(bars, 1)
  expect_equal(deparse(bars[[1]][[1]]), "|")
})

test_that("tulpa_parse_formula separates fixed and random", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ x1 + x2 + (1 | group))
  expect_s3_class(pf, "tulpa_parsed_formula")
  expect_equal(pf$response, "y")
  expect_equal(pf$n_re_terms, 1)
  expect_equal(pf$random_effects[[1]]$group_var, "group")
  expect_true(pf$random_effects[[1]]$has_intercept)
  expect_true(pf$random_effects[[1]]$correlated)
})

test_that("|| keeps (1 + x || group) as one term with correlated=FALSE (lme4 parity)", {
  skip_on_cran_budget()
  # gcol33/tulpa#1: (x || g) is one logical RE term with diagonal covariance,
  # not two separate single-coefficient bars. Downstream packages branch on
  # `correlated` to choose between Cholesky (TRUE) and independent-sigma
  # (FALSE) parameterizations, so the flag must reflect user intent.
  pf <- tulpa_parse_formula(y ~ x + (1 + x || group))
  expect_equal(pf$n_re_terms, 1)
  expect_equal(pf$random_effects[[1]]$group_var, "group")
  expect_true(pf$random_effects[[1]]$has_intercept)
  expect_length(pf$random_effects[[1]]$slope_terms, 1)
  expect_false(pf$random_effects[[1]]$correlated)
})

test_that("|| with no intercept keeps slopes together in one uncorrelated term", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ (0 + x1 + x2 || g))
  expect_equal(pf$n_re_terms, 1)
  expect_false(pf$random_effects[[1]]$has_intercept)
  expect_length(pf$random_effects[[1]]$slope_terms, 2)
  expect_false(pf$random_effects[[1]]$correlated)
})

test_that("|| with nested grouping (1 + x || a/b) yields one spec per level, correlated=FALSE", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ (1 + x || a/b))
  expect_equal(pf$n_re_terms, 2)
  expect_equal(pf$random_effects[[1]]$group_var, "a")
  expect_equal(pf$random_effects[[2]]$group_var, "a:b")
  for (re in pf$random_effects) {
    expect_true(re$has_intercept)
    expect_length(re$slope_terms, 1)
    expect_false(re$correlated)
  }
})

test_that("crossed (1 + x || g1) + (1 + z | g2) preserves per-bar correlated flag", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ (1 + x || g1) + (1 + z | g2))
  expect_equal(pf$n_re_terms, 2)
  expect_equal(pf$random_effects[[1]]$group_var, "g1")
  expect_false(pf$random_effects[[1]]$correlated)
  expect_length(pf$random_effects[[1]]$slope_terms, 1)
  expect_equal(pf$random_effects[[2]]$group_var, "g2")
  expect_true(pf$random_effects[[2]]$correlated)
  expect_length(pf$random_effects[[2]]$slope_terms, 1)
})

test_that("tulpa_parse_formula handles nested RE (a/b)", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ x + (1 | region/site))
  # Should expand to (1|region) + (1|region:site)
  expect_equal(pf$n_re_terms, 2)
  expect_equal(pf$random_effects[[1]]$group_var, "region")
  expect_equal(pf$random_effects[[2]]$group_var, "region:site")
})

test_that("tulpa_parse_formula handles random slope without intercept", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ x + (0 + x | group))
  expect_equal(pf$n_re_terms, 1)
  expect_false(pf$random_effects[[1]]$has_intercept)
})

test_that("tulpa_build_model_data constructs matrices", {
  skip_on_cran_budget()
  set.seed(1)
  df <- data.frame(
    y = rnorm(100),
    x = rnorm(100),
    group = rep(1:10, each = 10)
  )
  pf <- tulpa_parse_formula(y ~ x + (1 | group))
  md <- tulpa_build_model_data(pf, df)

  expect_equal(md$n_obs, 100)
  expect_equal(md$n_fixed, 2)  # intercept + x
  expect_equal(md$n_re_terms, 1)
  expect_equal(md$re_terms[[1]]$n_groups, 10)
  expect_equal(length(md$re_terms[[1]]$group_idx), 100)
  expect_equal(length(md$y), 100)
})

test_that("tulpa_build_model_data handles random slopes", {
  skip_on_cran_budget()
  set.seed(2)
  df <- data.frame(
    y = rnorm(60),
    x = rnorm(60),
    group = rep(letters[1:6], each = 10)
  )
  pf <- tulpa_parse_formula(y ~ x + (1 + x | group))
  md <- tulpa_build_model_data(pf, df)

  expect_equal(md$re_terms[[1]]$n_coefs, 2)  # intercept + slope
  expect_equal(md$re_terms[[1]]$n_groups, 6)
  expect_false(is.null(md$re_terms[[1]]$slope_matrix))
  expect_equal(ncol(md$re_terms[[1]]$slope_matrix), 1)
})

test_that("print.tulpa_parsed_formula works", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ x + (1 | g) + (1 + x | site))
  expect_output(print(pf), "tulpa parsed formula")
  expect_output(print(pf), "Random effects: 2")
})

# ============================================================================
# P1.1: Edge cases that would break deparse+regex
# ============================================================================

test_that("formula parser handles poly(x, 2) in slopes", {
  skip_on_cran_budget()
  set.seed(42)
  df <- data.frame(
    y = rnorm(50),
    x = rnorm(50),
    group = rep(1:5, each = 10)
  )
  pf <- tulpa_parse_formula(y ~ poly(x, 2) + (1 + poly(x, 2) | group))
  expect_equal(pf$n_re_terms, 1)
  expect_true(pf$random_effects[[1]]$has_intercept)
  expect_length(pf$random_effects[[1]]$slope_terms, 1)

  md <- tulpa_build_model_data(pf, df)
  # poly(x, 2) produces 2 columns
  expect_equal(md$re_terms[[1]]$n_coefs, 3)  # intercept + 2 poly columns
})

test_that("decompose_bar_lhs extracts slope language objects", {
  skip_on_cran_budget()
  d <- decompose_bar_lhs(quote(1 + x + z))
  expect_true(d$has_intercept)
  expect_length(d$slope_terms, 2)
  expect_equal(deparse(d$slope_terms[[1]]), "x")
  expect_equal(deparse(d$slope_terms[[2]]), "z")

  d2 <- decompose_bar_lhs(quote(0 + x))
  expect_false(d2$has_intercept)
  expect_length(d2$slope_terms, 1)

  d3 <- decompose_bar_lhs(quote(1))
  expect_true(d3$has_intercept)
  expect_length(d3$slope_terms, 0)
})

# ============================================================================
# Response handling: language objects, no deparse/reparse round-trip
# ============================================================================

test_that("parsed$response_expr is a language object, not deparsed text", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ x)
  expect_true(is.language(pf$response_expr))
  expect_identical(pf$response_expr, quote(y))
  expect_equal(pf$response, "y")
})

test_that("cbind(succ, fail) resolves to successes plus denominators", {
  skip_on_cran_budget()
  set.seed(11)
  df <- data.frame(
    succ  = sample.int(10, 30, replace = TRUE),
    fail  = sample.int(10, 30, replace = TRUE),
    x     = rnorm(30),
    group = rep(1:3, each = 10)
  )
  pf <- tulpa_parse_formula(cbind(succ, fail) ~ x + (1 | group))
  expect_true(is.call(pf$response_expr))
  md <- tulpa_build_model_data(pf, df)

  # The pair is resolved in the builder rather than carried as a matrix: the
  # kernels take successes plus a denominator, and a 30x2 response against the
  # 30 rows of X recycles instead of erroring once it reaches the algebra.
  expect_false(is.matrix(md$y))
  expect_equal(md$y, as.numeric(df$succ))
  expect_equal(md$n_trials, as.numeric(df$succ + df$fail))
  expect_equal(length(md$y), md$n_obs)
})

test_that("a single-column matrix response drops to a vector", {
  skip_on_cran_budget()
  df <- data.frame(y = rnorm(20), x = rnorm(20), g = rep(1:2, each = 10))
  pf <- tulpa_parse_formula(cbind(y) ~ x + (1 | g))
  md <- tulpa_build_model_data(pf, df)
  expect_false(is.matrix(md$y))
  expect_equal(length(md$y), 20L)
  expect_null(md$n_trials)
})

test_that("a wider matrix response is rejected", {
  skip_on_cran_budget()
  df <- data.frame(a = 1:20, b = 1:20, c = 1:20, x = rnorm(20))
  pf <- tulpa_parse_formula(cbind(a, b, c) ~ x)
  expect_error(tulpa_build_model_data(pf, df), "must have 2 columns")
})

test_that("a negative entry in a cbind response is rejected", {
  skip_on_cran_budget()
  df <- data.frame(succ = c(3, -1, 5), fail = c(1, 2, 0), x = rnorm(3))
  pf <- tulpa_parse_formula(cbind(succ, fail) ~ x)
  expect_error(tulpa_build_model_data(pf, df), "non-negative")
})

# ============================================================================
# Nested grouping: structured group_vars instead of "a:b" colon-string
# ============================================================================

test_that("nested grouping carries structured group_vars vector", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ (1 | a/b))
  expect_equal(pf$n_re_terms, 2L)
  expect_equal(pf$random_effects[[1]]$group_vars, "a")
  expect_equal(pf$random_effects[[2]]$group_vars, c("a", "b"))
  # Display label still uses "a:b" for the nested level
  expect_equal(pf$random_effects[[2]]$group_var, "a:b")
})

test_that("nested grouping builds an interaction factor on the right columns", {
  skip_on_cran_budget()
  set.seed(13)
  df <- data.frame(
    y = rnorm(60),
    a = rep(letters[1:3], each = 20),
    b = rep(1:4, times = 15)
  )
  pf <- tulpa_parse_formula(y ~ (1 | a/b))
  md <- tulpa_build_model_data(pf, df)
  expect_equal(md$re_terms[[1]]$n_groups, 3L)
  expect_equal(md$re_terms[[2]]$n_groups, 12L)  # 3 * 4 fully crossed
  expect_equal(md$re_terms[[2]]$group_vars, c("a", "b"))
})

# ============================================================================
# Offset extraction
# ============================================================================

test_that("offset(log(area)) is extracted from fixed-effect RHS", {
  skip_on_cran_budget()
  set.seed(17)
  df <- data.frame(
    y    = rpois(40, 1),
    x    = rnorm(40),
    area = runif(40, 1, 100),
    g    = rep(1:4, each = 10)
  )
  pf <- tulpa_parse_formula(y ~ x + offset(log(area)) + (1 | g))
  md <- tulpa_build_model_data(pf, df)
  # Offset is exposed as a numeric vector
  expect_true(is.numeric(md$offset))
  expect_equal(length(md$offset), 40L)
  expect_equal(md$offset, log(df$area))
  # Design matrix excludes the offset
  expect_equal(colnames(md$X), c("(Intercept)", "x"))
})

# ============================================================================
# Vestigial fields: terms = deparse(lhs) is gone
# ============================================================================

test_that("RE specs no longer carry a deparsed `terms` field", {
  skip_on_cran_budget()
  pf <- tulpa_parse_formula(y ~ x + (1 + x | g))
  expect_null(pf$random_effects[[1]]$terms)
  # slope_terms (language objects) is the source of truth
  expect_length(pf$random_effects[[1]]$slope_terms, 1)
  expect_equal(pf$random_effects[[1]]$slope_terms[[1]], quote(x))
})

# ============================================================================
# The RHS strippers walk the operator tree only (gcol33/tulpa#664)
#
# nobars() runs on every formula, so a stripper that rebuilds a covariate
# transform from two positional children silently refits a different model.
# ============================================================================

test_that("a covariate transform passes through the strippers unchanged", {
  skip_on_cran_budget()
  keep <- list(
    quote(y ~ poly(x, 2, raw = TRUE)),
    quote(y ~ splines::ns(x, knots = 0.5)),
    quote(y ~ cut(x, breaks = 3)),
    quote(y ~ scale(x, center = FALSE)),
    quote(y ~ log(x, base = 2)),
    quote(y ~ x + I(x^2) * w)
  )
  for (f in keep) {
    expect_identical(nobars(f), f, info = deparse(f))
    expect_identical(no_latent_terms(f), f, info = deparse(f))
    expect_identical(no_special_terms(f, "spatial"), f, info = deparse(f))
  }
})

test_that("finders treat a zero-argument call as a leaf instead of erroring (#816)", {
  skip_on_cran_budget()
  expect_null(find_special_terms(quote(x + f()), "spatial"))
  expect_null(findbars(quote(x + f())))
  expect_null(find_latent_terms(quote(x + g(f()))))
  expect_null(findbars(quote(x + I(Sys.Date() > 0))))

  expect_equal(findbars(quote(x + (1 | g) + f())), list(quote(1 | g)))
  expect_equal(find_latent_terms(quote(x + latent(blk) + f())), list(quote(latent(blk))))
  expect_equal(find_special_terms(quote(x + spatial(s) + f()), "spatial"),
               list(quote(spatial(s))))
})

test_that("a raw polynomial is fitted raw, not orthogonal", {
  skip_on_cran_budget()
  set.seed(1L)
  n <- 200L
  d <- data.frame(x = rnorm(n))
  d$yn <- 1 + 0.5 * d$x + rnorm(n, sd = 0.3)
  # A diffuse prior so the reference is the unpenalized least-squares fit. The
  # mode of the coefficients does not depend on the residual variance there,
  # so the fit conditions on phi = 1 and says so.
  expect_warning(
    fit <- tulpa(yn ~ poly(x, 2, raw = TRUE), data = d, mode = "laplace",
                 beta_prior = list(mean = 0, sd = 100)),
    "`phi` not supplied; conditioning on phi = 1")
  ref <- coef(lm(yn ~ poly(x, 2, raw = TRUE), data = d))
  expect_equal(unname(coef(fit)), unname(ref), tolerance = 1e-3)
  expect_equal(names(coef(fit)), names(ref))
})

test_that("newdata reuses the training basis, contrasts and factor levels", {
  skip_on_cran()
  d <- data.frame(x = 1:24, f = factor(rep(letters[1:3], 8)))
  contrasts(d$f) <- contr.sum(3)
  d$y <- sin(d$x / 6) + as.integer(d$f)
  f <- tulpa(y ~ scale(x) * f, d, phi = 1, mode = "laplace")
  p <- tulpa(y ~ poly(x, 2), d, phi = 1, mode = "laplace")
  expect_equal(predict(p, d[3L, , drop = FALSE]), predict(p)[3L])
  old <- p
  old$design_spec <- NULL
  expect_equal(predict(old, d[3L, , drop = FALSE]), predict(p)[3L])
  old$call <- NULL
  expect_error(predict(old, d[3L, , drop = FALSE]), "no saved prediction basis")
  # Test predict() on each row, with factor levels rebuilt from the new batch.
  i <- c(3L, 14L)
  nd <- d[i, , drop = FALSE]
  nd$f <- as.character(nd$f)
  expect_equal(predict(f, nd), predict(f)[i], tolerance = 1e-9)
  expect_equal(predict(f, nd[1L, , drop = FALSE]), predict(f)[i[1L]],
               tolerance = 1e-9)
})

test_that("the zero-inflation design refuses an unsupported offset", {
  d <- data.frame(y = c(0, 1), x = c(-2, 3))
  expect_error(tulpa(y ~ 1, d, family = "poisson", ziformula = ~ 0 + offset(x)),
               "offset.*zero-inflation")
})

test_that("no-intercept random factors have one slope per level", {
  d <- data.frame(y = 1:6, f = factor(rep(letters[1:3], 2)), g = rep(1:2, each = 3))
  form <- y ~ (0 + f | g)
  bundle <- tulpa_build_model_data(tulpa_parse_formula(form), d)
  ref <- model.matrix(~ 0 + f, d)
  rt <- bundle$re_terms[[1L]]
  expect_equal(rt$n_coefs, 3L)
  expect_identical(rt$slope_names, colnames(ref))
  expect_equal(unname(rt$slope_matrix), unname(ref), ignore_attr = TRUE)
  fit <- list(formula = form, re_design = tulpa:::.re_design_of(bundle))
  selected <- c(3, 1, 1)
  rebuilt <- tulpa:::.tulpa_re_design_at(fit, d[selected, ])[[1L]]
  expect_equal(unname(rebuilt$slope_matrix), unname(ref[selected, ]), ignore_attr = TRUE)
  expect_error(tulpa_build_model_data(tulpa_parse_formula(y ~ (1 + offset(y) | g)), d),
               "offset.*random-effect")
})

test_that("`.` on the right-hand side expands to the unused data columns", {
  d <- data.frame(y = 1:6, x = c(1, 3, 2, 5, 4, 6), z = c(0, 1, 0, 1, 1, 0),
                  g = rep(1:3, 2))
  expand <- function(f, data = d) {
    deparse(tulpa:::.expand_formula_dot(f, data))
  }
  expect_identical(expand(y ~ .), "y ~ (x + z + g)")
  expect_identical(expand(y ~ . - z + (1 | g)), "y ~ (x + z) - z + (1 | g)")
  expect_identical(expand(y ~ x + log(z)), "y ~ x + log(z)")
  expect_error(expand(y ~ . + (1 | g), d[c("y", "g")]), "no such column")
  expect_error(tulpa_parse_formula(y ~ x + (1 + . | g), d), "random-effect term")

  p <- tulpa_parse_formula(y ~ . - z + (1 | g), d)
  expect_identical(attr(stats::terms(p$fixed_formula), "term.labels"), "x")
  expect_identical(p$random_effects[[1L]]$group_var, "g")
})

test_that("`.` keeps a column another fixed-effect term or a slope names", {
  d <- data.frame(y = 1:6, x = c(1, 3, 2, 5, 4, 6), z = c(0, 1, 0, 1, 1, 0),
                  g = rep(1:3, 2), e = 1:6, t = 1:6)
  fixed_terms <- function(f, data = d) {
    attr(stats::terms(tulpa_parse_formula(f, data)$fixed_formula), "term.labels")
  }
  lm_terms <- function(f, data) attr(stats::terms(f, data = data), "term.labels")

  cols <- d[c("y", "x", "z")]
  for (f in list(y ~ . + I(x^2), y ~ log(x) + ., y ~ x * ., y ~ x:., y ~ .^2,
                 y ~ . - z, log(y) ~ .)) {
    expect_setequal(fixed_terms(f, cols), lm_terms(f, cols))
  }
  expect_setequal(fixed_terms(y ~ . + (1 + x | g), d[c("y", "x", "z", "g")]),
                  c("x", "z"))
  expect_setequal(fixed_terms(y ~ . + offset(log(e)) + s(t) + (1 | g)),
                  c("x", "z"))
  expect_setequal(fixed_terms(cbind(y, e) ~ . + temporal(t) + (1 | g)),
                  c("x", "z"))
})

test_that("`y ~ .` fits the model its expansion names", {
  skip_on_cran()
  set.seed(1)
  d <- data.frame(y = rpois(80, 3), x = rnorm(80), z = rnorm(80))
  dot  <- tulpa(y ~ ., data = d, family = "poisson", mode = "laplace")
  full <- tulpa(y ~ x + z, data = d, family = "poisson", mode = "laplace")
  expect_equal(unname(coef(dot)), unname(coef(full)))
  expect_equal(predict(dot, newdata = d[1:5, ]), predict(full, newdata = d[1:5, ]))
})

test_that("`.` leaves out the index columns of a field spec beside the formula", {
  # A spec handed to `spatial =` / `temporal =` reads its coordinates, time
  # and grouping columns as an index. Read by `.` as well, the time column of
  # an RW2 walk entered as a linear fixed effect, a direction the walk's
  # intrinsic prior leaves free.
  idx <- tulpa:::.spec_index_vars
  expect_setequal(idx(temporal_rw2("t", group_var = "site")), c("t", "site"))
  expect_setequal(idx(spatial_gp(~ lon + lat)), c("lon", "lat"))
  expect_setequal(idx(list(temporal_rw1("t"), spatial_gp(~ lon + lat))),
                  c("t", "lon", "lat"))
  expect_identical(idx(NULL), character(0))
  d <- data.frame(y = 1, x = 1, t = 1, lon = 1, lat = 1)
  expand <- function(f, r) deparse(tulpa:::.expand_formula_dot(f, d, r))
  expect_identical(expand(y ~ ., idx(temporal_rw2("t"))),
                   "y ~ (x + lon + lat)")
  expect_identical(expand(y ~ ., c(idx(temporal_rw2("t")),
                                   idx(spatial_gp(~ lon + lat)))),
                   "y ~ x")
  skip_on_cran()
  set.seed(4)
  T <- 30; n <- 300
  dt <- data.frame(t = sample(T, n, TRUE), x = rnorm(n))
  dt$y <- rpois(n, exp(0.3 + 0.4 * dt$x))
  fit <- tulpa(y ~ ., data = dt, family = "poisson",
               temporal = temporal_rw2("t"))
  expect_setequal(names(coef(fit)), c("(Intercept)", "x"))
})

test_that("a `-` slope in a random-effect term removes the slope", {
  p <- tulpa_parse_formula(y ~ x + (1 + x + z - z | g))
  expect_identical(p$random_effects[[1L]]$slope_terms, list(quote(x)))
  q <- tulpa_parse_formula(y ~ x + (1 + x - z | g))
  expect_identical(q$random_effects[[1L]]$slope_terms, list(quote(x)))
})
