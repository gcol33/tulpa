# A ModelData cache key has to tell apart objects built in different DLLs: each
# DLL compiling <tulpa/model_data.h> draws unique_id from its own counter, so
# the first ModelData of every DLL carries the same id.

test_that("ModelData built in two DLLs never share a cache key", {
  skip_on_cran_budget()
  skip_if_not(.cpp_fixture_has_toolchain(), "no C++ toolchain")
  root <- .tulpa_source_root()
  skip_if(is.null(root), "tulpa source tree not found")
  include <- normalizePath(file.path(root, "inst", "include"), winslash = "/")
  build <- function(dir) {
    env <- new.env(parent = globalenv())
    withr::with_envvar(c(PKG_CPPFLAGS = paste0('-I"', include, '"')),
      Rcpp::sourceCpp(test_path("cpp", "model_data_identity.cpp"), env = env,
        cacheDir = file.path(tempdir(), dir)))
    env$cpp_test_model_data_identity()
  }
  a <- build("tulpa-model-data-identity-a")
  b <- build("tulpa-model-data-identity-b")
  expect_true(a$copy_keeps_key)
  expect_true(b$copy_keeps_key)
  expect_false(identical(a$domain, b$domain))
})
