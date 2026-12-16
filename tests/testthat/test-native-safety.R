test_that("covariance mixture weights retain their relative mass at large scale", {
  mixture <- function(w) tulpa:::cpp_joint_inner_vcov_mixture(
    list(c(0L, 1L), c(0L, 1L)), list(0L, 0L), list(1, 1),
    1L, 1L, 1L, list(), w, matrix(c(1, 3), 2L, 1L))
  ref <- mixture(c(1, 1))
  expect_equal(ref$mean, 2)
  expect_equal(ref$vcov, matrix(2))
  for (scale in c(1e308, 1e-300)) {
    expect_equal(mixture(c(scale, scale)), ref)
  }
  expect_error(mixture(c(0, 0)), "no mass")
})

test_that("invalid Polya-Gamma shapes cannot become zero draws", {
  for (b in c(3e9, Inf, NaN, NA_real_, -1)) {
    expect_error(tulpa:::cpp_rpg_real(b, 0), "shape")
  }
  for (b in c(-1L, NA_integer_)) {
    expect_error(tulpa:::cpp_rpg(b, 0), "shape")
  }
  expect_error(tulpa:::cpp_rpg1(NaN), "tilt")
  expect_error(tulpa:::cpp_rpg_real(0.5, NaN), "tilt")
  expect_identical(tulpa:::cpp_rpg_real(c(0, 1, 0.5), c(0, Inf, -Inf)),
                   c(0, 0, 0))
  set.seed(317)
  integer <- tulpa:::cpp_rpg(rep(3L, 20L), rep(2, 20L))
  set.seed(317)
  expect_identical(tulpa:::cpp_rpg_real(rep(3, 20L), rep(2, 20L)), integer)
  expect_true(tulpa:::cpp_rpg_real(1e-13, 0) > 0)
})

test_that("parallel covariance failures leave each cell unavailable", {
  n <- 24L
  args <- list(rep(list(c(0L, 1L)), n), rep(list(0L), n), rep(list(1), n),
               1L, 1L, 1L, list(), soft_cols_list = list(1L),
               soft_D_per_grid = rep(list(matrix(-1)), n))
  one <- do.call(tulpa:::cpp_joint_inner_vcov_blocks, c(args, n_threads = 1L))
  many <- do.call(tulpa:::cpp_joint_inner_vcov_blocks, c(args, n_threads = 4L))
  expect_true(all(vapply(one, is.null, logical(1))))
  expect_identical(many, one)
  missing_diag <- tulpa:::cpp_joint_inner_vcov_blocks(
    list(c(0L, 1L, 1L, 2L)), list(c(0L, 2L)), list(c(1, 1)),
    3L, 1:3, 3L, list(), field_marginal = FALSE, n_threads = 2L)
  expect_null(missing_diag[[1L]])
})

test_that("native worker exceptions and NUTS offsets preserve their contracts", {
  skip_on_cran()
  root <- normalizePath(testthat::test_path("..", ".."), winslash = "/")
  skip_if_not(file.exists(file.path(root, "src", "omp_threads.h")))
  old <- Sys.getenv("PKG_CPPFLAGS", unset = NA_character_)
  on.exit(if (is.na(old)) Sys.unsetenv("PKG_CPPFLAGS") else
    Sys.setenv(PKG_CPPFLAGS = old), add = TRUE)
  Sys.setenv(PKG_CPPFLAGS = paste(
    if (is.na(old)) "" else old,
    paste0('-I"', root, '/src"'), paste0('-I"', root, '/inst/include"')))
  env <- new.env(parent = globalenv())
  Rcpp::sourceCpp(code = '
    // [[Rcpp::depends(RcppEigen)]]
    // [[Rcpp::plugins(cpp17)]]
    // [[Rcpp::plugins(openmp)]]
    #include <RcppEigen.h>
    #include "omp_threads.h"
    #include "hmc_sampler_nuts_infra.h"
    // [[Rcpp::export]]
    double cpp_probe_parallel(int team, bool sum, bool fail, bool nested) {
      auto body = [&](int i) {
        if (fail && i == 3) throw std::runtime_error("worker failure");
        return double(i + 1);
      };
      if (sum) return tulpa_parallel_sum(team, 8, body);
      std::vector<double> values(8);
      if (nested) {
        tulpa_parallel_for(team, 2, [&](int) {
          tulpa_parallel_for(team, 8, [&](int i) { body(i); });
        });
      } else {
        tulpa_parallel_for(team, 8, [&](int i) { values[i] = body(i); });
      }
      double total = 0;
      for (double value : values) total += value;
      return total;
    }
    // [[Rcpp::export]]
    double cpp_probe_offset() {
      tulpa_hmc::NUTSWorkspace ws;
      ws.stride = std::size_t{3} * 1000000;
      return double(ws.node_offset(1024));
    }
    // [[Rcpp::export]]
    Rcpp::NumericVector cpp_probe_workspace(int np, int depth) {
      tulpa_hmc::NUTSWorkspace ws;
      ws.init(np, depth);
      std::vector<double> q(np, 1), p(np, 2), g(np, 3);
      ws.load_node(0, q.data(), p.data(), g.data(), 4);
      ws.copy_node(1, 0);
      return Rcpp::NumericVector::create(ws.q_at(1)[0], ws.p_at(1)[0],
                                         ws.grad_at(1)[0], ws.logp_at(1));
    }
  ', env = env, showOutput = FALSE)
  for (team in c(1L, 2L)) for (sum in c(FALSE, TRUE)) {
    expect_equal(env$cpp_probe_parallel(team, sum, FALSE, FALSE), 36)
    expect_error(env$cpp_probe_parallel(team, sum, TRUE, FALSE), "worker failure")
  }
  expect_error(env$cpp_probe_parallel(2L, FALSE, TRUE, TRUE), "worker failure")
  expect_equal(env$cpp_probe_offset(), 3072000000)
  expect_equal(env$cpp_probe_workspace(3L, 3L), c(1, 2, 3, 4))
  expect_error(env$cpp_probe_workspace(-1L, 3L), "parameter count")
  for (depth in c(-1L, 0L, 31L, 32L)) {
    expect_error(env$cpp_probe_workspace(3L, depth), "tree depth")
  }
})
