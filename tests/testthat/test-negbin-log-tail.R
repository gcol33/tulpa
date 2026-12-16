test_that("negative-binomial scores differentiate the log-scale density", {
  for (family in c("neg_binomial_2", "truncated_neg_binomial_2")) {
    for (eta in c(-710, -400, -40, 0, 40, 710)) {
      f <- function(e) tulpa:::cpp_family_terms(6L, 1L, e, family, 2.5)
      v <- f(eta)
      h <- 1e-4
      fd <- (f(eta + h)[["log_lik"]] - f(eta - h)[["log_lik"]]) / (2 * h)
      expect_true(all(is.finite(v)))
      expect_equal(unname(v[["grad"]]), unname(fd), tolerance = 1e-7)
    }
  }
})

test_that("negative-binomial information retains the positive tail", {
  for (eta in c(40, 400, 710)) {
    v <- tulpa:::cpp_family_terms(6L, 1L, eta, "neg_binomial_2", 2.5)
    e <- exp(log(2.5) - eta)
    ref <- (6 + 2.5) * e / (1 + e)^2
    expect_gt(v[["neg_hess"]], 0)
    expect_equal(v[["neg_hess"]] / ref, 1, tolerance = 1e-12)
  }
})

test_that("negative-binomial oracle, autodiff and fused paths share the tail", {
  skip_on_cran()
  load_cpp_fixture("family_terms_export_probes")
  for (eta in c(-40, 0, 40, 400, 710)) {
    ref <- tulpa:::cpp_family_terms(6L, 1L, eta, "neg_binomial_2", 2.5)
    oracle <- cpp_glmm_elt_terms("neg_binomial_2", eta, 6, 1, 2.5)
    fused <- cpp_negbin_fused_terms(eta, 6L, 2.5)
    ad <- cpp_family_ad_terms(6L, 1L, eta, "neg_binomial_2", 2.5)
    expect_equal(oracle, ref, tolerance = 1e-12)
    expect_equal(fused, ref, tolerance = 1e-12)
    expect_equal(ad, ref[c("log_lik", "grad")], tolerance = 1e-10)
  }
})

test_that("truncated count values and derivatives agree across compiled paths", {
  skip_on_cran()
  load_cpp_fixture("family_terms_export_probes")
  for (family in c("truncated_poisson", "truncated_neg_binomial_2")) {
    poisson <- family == "truncated_poisson"
    etas <- c(-400, -40, -12, -11, 0, 40, if (!poisson) c(400, 710))
    for (eta in etas) {
      f <- function(e) cpp_family_terms(6L, 1L, e, family, 2.5)
      ref <- f(eta)
      fused <- cpp_truncated_fused_terms(eta, 6L, 2.5, poisson)
      ad <- cpp_family_ad_terms(6L, 1L, eta, family, 2.5)
      expect_true(all(is.finite(ref)))
      expect_equal(fused, ref, tolerance = 1e-12)
      expect_equal(ad, ref[c("log_lik", "grad")], tolerance = 1e-10)
      h <- 1e-3
      expect_equal(ref[["grad"]], (f(eta+h)[["log_lik"]]-f(eta-h)[["log_lik"]])/(2*h),
                   tolerance = 1e-6)
      w <- function(e) f(e)[["neg_hess"]]
      d1 <- cpp_family_curvature_deta(6, 1L, eta, family, 2.5)[["dw_deta"]]
      d2 <- cpp_family_curvature_deta2(6, 1L, eta, family, 2.5)[["d2w_deta2"]]
      expect_true(is.finite(d1) && is.finite(d2))
      scale <- max(w(eta), 1e-300)
      expect_equal(d1/scale, (w(eta+h)-w(eta-h))/(2*h*scale), tolerance = 1e-5)
      expect_equal(d2/scale, (w(eta+h)-2*w(eta)+w(eta-h))/(h*h*scale), tolerance = 1e-4)
    }
  }
})
