test_that("a joint block carries its graph and temporal panel layout to the kernel", {
  spec <- function(block) tulpa:::.joint_block_spec_for_cpp(block, 1L, 1L)
  time <- list(type = "rw1", temporal_idx = list(1:8), n_times = 4L,
               n_groups = 2L, cyclic = TRUE)
  expect_identical(spec(time)$n_groups, 2L)
  expect_true(spec(time)$cyclic)
  expect_identical(spec(time)$temporal_idx, list(1:8))
  area <- c(list(type = "bym2", spatial_idx = list(1:4), scale_factor = 0.7),
            .chain_csr(4L))
  block <- spec(area)
  expect_identical(block$scale_factor, 0.7)
  expect_identical(block$adj_row_ptr, area$adj_row_ptr)
  expect_identical(block$adj_col_idx, area$adj_col_idx)
})

test_that("a joint checkpoint distinguishes the latent field at fixed data and grid", {
  skip_on_cran()
  n <- 12L
  idx <- rep(1:4, 3)
  arm <- list(y = sin(seq_len(n)), X = matrix(1, n), family = "gaussian", phi = 1)
  bym <- c(list(type = "bym2", spatial_idx = list(idx), scale_factor = 1,
                sigma_grid = 0.6, rho_grid = 0.4), .chain_csr(4L))
  time <- list(type = "rw1", temporal_idx = list(idx), n_times = 4L,
               tau_grid = 2, cyclic = FALSE)
  xy <- cbind(seq_len(n), cos(seq_len(n)))
  gp <- list(type = "hsgp", coords = list(xy), m = 3L, c = 1.5,
             sigma2_grid = 0.4, lengthscale_grid = 0.3)
  nb <- compute_nngp_neighbors(xy, 2L)
  nearest <- list(type = "nngp", coords = xy, n_spatial = n,
                  spatial_idx = list(seq_len(n)), nn = nb$k,
                  nn_idx = nb$nn_idx, nn_order = nb$nn_order, nn_dist = nb$nn_dist,
                  cov_type = 0L, sigma2_grid = 0.4, phi_gp_grid = 0.3)
  check <- function(block, ...) {
    path <- tempfile()
    on.exit(unlink(path))
    fit <- function(b) tulpa_nested_laplace_joint(
      list(y = arm), list(b),
      control = list(diagnose_k = FALSE, axis_refine = "none",
                     checkpoint = list(path = path, resume = TRUE)))
    original <- fit(block)
    resumed <- fit(block)
    expect_gt(resumed$checkpoint_n_loaded, 0)
    expect_identical(original$log_marginal, resumed$log_marginal)
    changes <- list(...)
    block[names(changes)] <- changes
    expect_error(fit(block), "fingerprint", info = names(changes))
  }
  check(bym, scale_factor = 0.7)
  check(bym, spatial_idx = list(rev(idx)))
  check(time, cyclic = TRUE)
  check(time, type = "rw2")
  check(time, n_groups = 2L)
  check(time, temporal_idx = list(rev(idx)))
  check(nearest, cov_type = 2L)
  check(nearest, spatial_idx = list(rev(seq_len(n))))
  check(gp, m = 4L)
  xy[2, 1] <- 2.5
  check(gp, coords = list(xy))
})
