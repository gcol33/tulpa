# A C-callable result struct that no shim populated has to be safe to free:
# free_buffers() deletes every non-null buffer pointer.

test_that("every shim result struct default-initialises its buffers to null", {
  skip_on_cran_budget()
  skip_if_not(.cpp_fixture_has_toolchain(), "no C++ toolchain")
  root <- .tulpa_source_root()
  skip_if(is.null(root), "tulpa source tree not found")
  include <- normalizePath(file.path(root, "inst", "include"), winslash = "/")
  env <- new.env(parent = globalenv())
  eigen <- normalizePath(system.file("include", package = "RcppEigen"), winslash = "/")
  withr::with_envvar(c(PKG_CPPFLAGS = paste0('-I"', include, '" -I"', eigen, '"')),
    Rcpp::sourceCpp(test_path("cpp", "shim_result_defaults.cpp"), env = env,
      cacheDir = file.path(tempdir(), "tulpa-shim-result-defaults")))
  nulls <- env$cpp_test_shim_result_defaults()
  expect_true(all(nulls), info = paste(names(nulls)[!nulls], collapse = ", "))
})
