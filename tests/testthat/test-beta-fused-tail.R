test_that("the fused beta row keeps the logit slope where the mean rounds to 1", {
  skip_on_cran()
  load_cpp_fixture("family_terms_export_probes")
  # 1 - logistic(eta) is exactly 0 in double precision from eta of about 37,
  # while d mu / d eta = exp(-eta) is still representable: the score and the
  # observed curvature of the device row are read against the Newton dispatch
  # on both tails.
  for (y in c(0.2, 0.71)) for (eta in c(-100, -40, -3, 0, 3, 36, 37, 40, 100)) {
    ref <- c(tulpa:::cpp_family_terms(y, 1L, eta, "beta", 2.3)["log_lik"],
             cpp_family_obs_terms(y, 1L, eta, "beta", 2.3))
    fused <- cpp_beta_fused_terms(eta, y, 2.3)
    expect_true(all(is.finite(fused)))
    expect_equal(fused, ref, tolerance = 1e-10, info = paste(y, eta))
    if (abs(eta) == 40) expect_gt(abs(fused[["grad"]]), 1e-4)
  }
})
