test_that("unity builds track local and exported headers transitively", {
  root <- .tulpa_source_root()
  skip_if(is.null(root), "tulpa source tree not found")
  generator <- file.path(root, "tools", "unity.R")
  withr::local_dir(withr::local_tempdir())
  dir.create("src")
  dir.create("inst/include/tulpa", recursive = TRUE)
  writeLines('#include "part.cpp"', "src/unity_part.cpp")
  writeLines('#include "local.h"', "src/part.cpp")
  writeLines('#include <tulpa/field.h>', "src/local.h")
  writeLines('#include "tulpa/graph.h"', "inst/include/tulpa/field.h")
  writeLines('#include "detail.h"', "inst/include/tulpa/graph.h")
  file.create("inst/include/tulpa/detail.h", "src/Makevars", "src/Makevars.win")

  result <- system2(file.path(R.home("bin"), "Rscript"), shQuote(generator),
                    stdout = TRUE, stderr = TRUE)
  expect_null(attr(result, "status"), info = paste(result, collapse = "\n"))
  for (makevars in c("src/Makevars", "src/Makevars.win")) {
    deps <- readLines(makevars)
    for (header in c("field.h", "graph.h", "detail.h")) {
      expect_true(any(grepl(paste0("../inst/include/tulpa/", header), deps,
                            fixed = TRUE)), info = paste(makevars, header))
    }
  }
})
