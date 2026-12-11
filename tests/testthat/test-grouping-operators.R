# `/` and `:` in the grouping of a bar term are formula operators, on numeric
# ID columns as on factors.

grouping_data <- function() {
  d <- expand.grid(rep = 1:5, sub = 1:2, plot = 1:3, site = 1:6)
  d$x <- sin(seq_len(nrow(d)))
  d$y <- cos(seq_len(nrow(d)))
  d
}

n_groups <- function(formula, data) {
  md <- tulpa_build_model_data(tulpa_parse_formula(formula), data)
  vapply(md$re_terms, function(term) term$n_groups, numeric(1))
}

test_that("a nesting chain expands to one term per level", {
  pf <- tulpa_parse_formula(y ~ x + (1 | site/plot/sub))
  expect_identical(vapply(pf$random_effects, function(term) term$group_var,
                          character(1)),
                   c("site", "site:plot", "site:plot:sub"))
  expect_identical(pf$random_effects[[3L]]$group_vars, c("site", "plot", "sub"))

  pf <- tulpa_parse_formula(y ~ x + (1 | site/plot:sub))
  expect_identical(vapply(pf$random_effects, function(term) term$group_var,
                          character(1)),
                   c("site", "site:plot:sub"))
})

test_that("numeric ID columns nest and cross as factors do", {
  d <- grouping_data()
  f <- d
  f[c("site", "plot", "sub")] <- lapply(f[c("site", "plot", "sub")], factor)

  expect_equal(n_groups(y ~ x + (1 | site/plot/sub), d), c(6, 18, 36))
  expect_equal(n_groups(y ~ x + (1 | site/plot/sub), f), c(6, 18, 36))
  expect_equal(n_groups(y ~ x + (1 | site:plot), d), 18)
  expect_equal(n_groups(y ~ x + (1 | site:plot), f), 18)

  md_d <- tulpa_build_model_data(tulpa_parse_formula(y ~ x + (1 | site:plot)), d)
  md_f <- tulpa_build_model_data(tulpa_parse_formula(y ~ x + (1 | site:plot)), f)
  expect_length(md_d$re_terms[[1L]]$group_idx, nrow(d))
  expect_identical(md_d$re_terms[[1L]]$group_idx, md_f$re_terms[[1L]]$group_idx)
})

test_that("a grouping operator over a non-column is refused", {
  expect_error(tulpa_parse_formula(y ~ x + (1 | site/factor(plot))),
               "must join column names only")
  expect_error(tulpa_parse_formula(y ~ x + (1 | site:(plot + 1))),
               "must join column names only")
})

test_that("a grouping expression needs one value per row", {
  d <- grouping_data()
  expect_error(
    tulpa_build_model_data(tulpa_parse_formula(y ~ x + (1 | I(1:3))), d),
    "needs one per row")
  expect_equal(n_groups(y ~ x + (1 | I(site * 10 + plot)), d), 18)
})
