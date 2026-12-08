# compute_bym2_scale() must follow the Riebler et al. (2016) generalized-variance
# convention: rescale so the geometric mean of the ICAR marginal variances
# diag(Q^+) equals 1. Since the BYM2 field enters as scale_factor * phi, the
# returned factor is 1 / sqrt(geomean(diag(Q^+))). This pins the computed
# default (all fitting tests pass scale_factor = 1 explicitly and never exercise
# it), so a regression to the old geomean-of-eigenvalues form is caught.

# Independent reference: generalized variance from the pseudo-inverse diagonal.
.ref_bym2_scale <- function(adj) {
  adj <- as.matrix(adj); diag(adj) <- 0
  Q <- diag(rowSums(adj)) - adj
  e <- eigen(Q, symmetric = TRUE)
  nz <- abs(e$values) > 1e-10
  Qinv <- e$vectors[, nz, drop = FALSE] %*%
          (t(e$vectors[, nz, drop = FALSE]) / e$values[nz])
  1 / sqrt(exp(mean(log(diag(Qinv)))))
}

skip_on_cran_budget()

test_that("sparse BYM2 variances and scales match the dense component inverse", {
  grid <- adjacency(expand.grid(x = 1:5, y = 1:6), type = "rook")$adjacency
  weighted <- Matrix::Diagonal(30, seq(0.5, 2, length.out = 30))
  weighted <- weighted %*% grid %*% weighted
  weighted <- Matrix::forceSymmetric(weighted)
  pieces <- Matrix::bdiag(weighted, Matrix::Matrix(0, 1, 1), grid[1:4, 1:4])
  perm <- c(31L, 1:4, 32:35, 5:30)
  asymmetric <- tulpa:::.adj_numeric_csc(grid)
  asymmetric[1, 2] <- asymmetric[1, 2] + 9e-9
  for (case in list(list(grid, list(1:30)), list(weighted, list(1:30)),
                    list(asymmetric, list(1:30)),
                    list(pieces[perm, perm], list(1L, which(perm <= 30), 6:9)))) {
    W <- case[[1]]
    components <- case[[2]]
    diag_ref <- rep(1, nrow(W))
    for (cc in components[lengths(components) > 1L]) {
      w <- as.matrix(W[cc, cc])
      m <- length(cc)
      diag_ref[cc] <- diag(chol2inv(chol(diag(rowSums(w)) - w + 1 / m))) - 1 / m
    }
    scales <- vapply(components, function(cc) exp(-mean(log(diag_ref[cc])) / 2), 0.0)
    ref <- scales[which.max(lengths(components))]
    result <- tulpa:::cpp_bym2_scaling(tulpa:::.adj_numeric_csc(W))
    expect_lt(max(abs(result$variance / diag_ref - 1)), 1e-10)
    expect_identical(result$components, components)
    expect_lt(max(abs(result$component_scale / scales - 1)), 1e-10)
    fit <- suppressWarnings(spatial_bym2(W, level = "obs"))
    expect_equal(fit$scale_factor / ref, 1, tolerance = 1e-10)
    if (length(components) == 1L) {
      expect_null(fit$node_prec)
    } else {
      for (i in seq_along(components))
        expect_equal(fit$node_prec[components[[i]]] / (ref / scales[i])^2,
                     rep(1, length(components[[i]])), tolerance = 1e-10)
    }
  }
})

test_that("compute_bym2_scale matches the Riebler generalized-variance factor", {
  skip_on_cran_budget()
  # 3-node path
  a3 <- matrix(c(0, 1, 0, 1, 0, 1, 0, 1, 0), 3, 3)
  expect_equal(compute_bym2_scale(a3), .ref_bym2_scale(a3), tolerance = 1e-8)

  # 4-node ring (each node has two neighbours) -- an irregular vs regular check
  a4 <- matrix(0, 4, 4)
  for (i in 1:4) { j <- i %% 4 + 1; a4[i, j] <- 1; a4[j, i] <- 1 }
  expect_equal(compute_bym2_scale(a4), .ref_bym2_scale(a4), tolerance = 1e-8)

  # 6-node irregular tree (where geomean-of-eigenvalues and the true generalized
  # variance genuinely diverge, so the old formula would fail this)
  a6 <- matrix(0, 6, 6)
  edges <- rbind(c(1, 2), c(2, 3), c(2, 4), c(4, 5), c(4, 6))
  for (r in seq_len(nrow(edges))) { i <- edges[r, 1]; j <- edges[r, 2]; a6[i, j] <- 1; a6[j, i] <- 1 }
  expect_equal(compute_bym2_scale(a6), .ref_bym2_scale(a6), tolerance = 1e-8)

  # The scaled ICAR field has unit geometric-mean marginal variance by
  # construction: scale^2 * geomean(diag(Q^+)) == 1.
  gv <- function(adj) { s <- .ref_bym2_scale(adj); 1 / (s * s) }  # == geomean(diag(Qinv))
  expect_equal(compute_bym2_scale(a6)^2 * gv(a6), 1, tolerance = 1e-8)
})
