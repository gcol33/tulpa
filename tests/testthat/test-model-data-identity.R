# A linker can share an inline static counter across libraries. Independent
# counters can issue the same id, distinguished by the counter address.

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
    env$cpp_test_model_data_identity
  }
  a <- build("tulpa-model-data-identity-a")
  b <- build("tulpa-model-data-identity-b")
  records <- list(a(), b(), a(), b())
  expect_true(all(vapply(records, `[[`, logical(1), "copy_keeps_key")))
  keys <- lapply(records, `[`, c("domain", "id"))
  expect_identical(anyDuplicated(keys), 0L)
})
