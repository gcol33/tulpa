# What the joint multi-block spec builder verifies before a solve runs.
#
# Both guards here are checked at block-build time, so cpp_test_joint_pattern()
# reaches them without any Newton iteration: it builds the LatentBlocks and
# enumerates their sparsity, which is all either guard needs.

skip_on_cran()

.bsg_adj <- function(n_s = 3L) {
    nbr <- vector("list", n_s)
    nbr[[1]] <- 2L
    nbr[[n_s]] <- n_s - 1L
    if (n_s >= 3L) for (s in seq_len(n_s - 2L) + 1L) nbr[[s]] <- c(s - 1L, s + 1L)
    list(adj_row_ptr = as.integer(c(0L, cumsum(lengths(nbr)))),
         adj_col_idx = as.integer(unlist(nbr)) - 1L,
         n_neighbors = as.integer(lengths(nbr)),
         n_spatial_units = n_s)
}

.bsg_arm <- function(X, N = 3L) {
    list(y = rep(0.0, N), n_trials = rep(1L, N), X = X,
         re_idx = rep(0L, N), n_re_groups = 0L, sigma_re = 1.0,
         spatial_idx = seq_len(N), temporal_idx = rep(0L, N),
         obs_idx = rep(0L, N), family = "gaussian", phi = 1.0)
}

.bsg_pattern <- function(arms, bs, n_axes = 1L) {
    cpp_test_joint_pattern(
        arms_list = arms, copy_arms = -1L, copy_blocks = -1L,
        blocks_spec = list(bs), theta_grid = matrix(0.5, 1, n_axes),
        axis_offsets = as.integer(c(0, n_axes)))
}

# The three entry points that resolve a (copy_arms, copy_blocks) pair, each as
# a function of that pair alone. cpp_test_joint_pattern stands in for
# build_joint_layout, which cpp_test_joint_logpost_grad also reaches.
.bsg_copy_entries <- function(arms, bs, n_axes = 1L) {
    base <- list(arms_list = arms, blocks_spec = list(bs),
                 theta_grid = matrix(0.5, 1, n_axes),
                 axis_offsets = as.integer(c(0, n_axes)))
    N <- length(arms[[1]]$y)
    list(
        build_joint_layout = function(ca, cb) do.call(
            cpp_test_joint_pattern,
            c(base, list(copy_arms = ca, copy_blocks = cb))),
        cpp_nested_laplace_joint_multi = function(ca, cb) do.call(
            cpp_nested_laplace_joint_multi,
            c(base, list(copy_arms = ca, copy_blocks = cb))),
        cpp_nested_laplace_joint_multi_batch = function(ca, cb) do.call(
            cpp_nested_laplace_joint_multi_batch,
            c(base, list(copy_arms = ca, copy_blocks = cb,
                         n_batch = 1L, y_batch = list(rep(0.0, N)),
                         phi_batch = matrix(1.0, 1L, length(arms)))))
    )
}

# --------------------------------------------------------------------------- #
# (gcol33/tulpa#465 item 1) The copy-spec checks are the same at all three     #
# entry points                                                                 #
#                                                                              #
# The pair was parsed in three places and two of the copies had lost checks:   #
# an out-of-range arm id was written straight into copy_arm_of_block and       #
# reached the block factories as an arm index, and build_joint_layout indexed  #
# copy_arms by copy_blocks' length with no guarantee the two matched.          #
# resolve_copy_arm_of_block is now the one parser; this pins that each of its  #
# four checks reaches each entry, so a future copy cannot quietly drop one.    #
# --------------------------------------------------------------------------- #

test_that("every entry point applies all four copy-spec checks", {
    adj <- .bsg_adj()
    bs  <- c(list(type = "icar", spatial_idx = list(1:3)), adj)
    entries <- .bsg_copy_entries(list(.bsg_arm(matrix(1.0, 3L, 1L))), bs)

    # B = 1 block, n_arms = 1, so 5 is out of range as a block and 7 as an arm.
    bad <- list(
        unequal_length  = list(c(0L, 0L), 0L,          "must have equal length"),
        block_range     = list(0L,        5L,          "copy_block index .* out of range"),
        arm_range       = list(7L,        0L,          "copy_arm index .* out of range"),
        block_twice     = list(c(0L, 0L), c(0L, 0L),   "more than once")
    )
    for (nm in names(entries)) {
        for (case in names(bad)) {
            expect_error(entries[[nm]](bad[[case]][[1]], bad[[case]][[2]]),
                         bad[[case]][[3]],
                         info = paste(nm, "did not apply the", case, "check"))
        }
    }
})

test_that("the no-copy sentinel is not a copy block at any entry point", {
    # -1 is how a caller with no copy block spells it, and it must survive all
    # four checks: a range test that read it as a block index would refuse
    # every ordinary fit.
    adj <- .bsg_adj()
    bs  <- c(list(type = "icar", spatial_idx = list(1:3)), adj)
    entries <- .bsg_copy_entries(list(.bsg_arm(matrix(1.0, 3L, 1L))), bs)
    pat <- entries$build_joint_layout(-1L, -1L)
    expect_equal(pat$n_x, 1L + 3L)
    # An empty pair is the same statement.
    expect_equal(entries$build_joint_layout(integer(0), integer(0))$n_x, 1L + 3L)
})

# --------------------------------------------------------------------------- #
# (gcol33/tulpa#450) The uniform centering fold lands on an intercept          #
#                                                                              #
# center_joint removes the field's constant and compensates it by adding into  #
# coefficient beta_offset of each arm. eta survives that only if the column at #
# that offset is constant 1 on every arm: the centerer removes amount * d_fac  #
# uniformly while the fold shifts eta by amount * d_fac * X_k(i, offset). A    #
# weighted (SVC / TVC) field verified its alias column; the uniform path took  #
# column 0 on faith, and the documented joint API takes X directly, so nothing #
# upstream supplied one. The failure is silent and lives in the RETURNED       #
# LATENT: log_marginal and the SEs are read before centering, so only fitted   #
# values and predictions computed from the mode are wrong.                     #
# --------------------------------------------------------------------------- #

test_that("an all-ones column 0 is what an unweighted intrinsic block folds into", {
    adj <- .bsg_adj()
    bs  <- c(list(type = "icar", spatial_idx = list(1:3)), adj)
    pat <- .bsg_pattern(list(.bsg_arm(matrix(1.0, 3L, 1L))), bs)
    expect_equal(pat$n_x, 1L + 3L)
    # Intercept plus further covariates is still an intercept at offset 0.
    pat2 <- .bsg_pattern(list(.bsg_arm(cbind(1, c(-0.4, 0.2, 1.1)))), bs)
    expect_equal(pat2$n_x, 2L + 3L)
})

test_that("a column 0 that is not the intercept is refused, naming arm and row", {
    adj <- .bsg_adj()
    bs  <- c(list(type = "icar", spatial_idx = list(1:3)), adj)
    expect_error(
        .bsg_pattern(list(.bsg_arm(matrix(c(1, 2, 3), 3L, 1L))), bs),
        "arm 1 obs 2 has 2 against 1")
    # The offending arm is named even when it is not the first.
    two <- list(.bsg_arm(matrix(1.0, 3L, 1L)),
                .bsg_arm(cbind(c(1, 1, 0.5), c(0.1, -0.2, 0.3))))
    bs2 <- c(list(type = "icar", spatial_idx = list(1:3, 1:3)), adj)
    expect_error(.bsg_pattern(two, bs2), "arm 2 obs 3")
})

test_that("every unweighted intrinsic block type is checked from the one place", {
    # install_field_center is where either centerer is installed, so a block
    # type inherits the verification rather than repeating it. Only the
    # INTRINSIC blocks reach it: AR1 and proper CAR have full-rank precisions,
    # so their field level is identified by the prior and nothing is folded.
    bad <- .bsg_arm(matrix(c(1, 2, 3), 3L, 1L))
    adj <- .bsg_adj()
    specs <- list(
        list(bs = c(list(type = "icar", spatial_idx = list(1:3)), adj), k = 1L),
        list(bs = c(list(type = "bym2", spatial_idx = list(1:3)), adj), k = 2L),
        list(bs = list(type = "rw1", temporal_idx = list(1:3), n_times = 3L),
             k = 1L),
        list(bs = list(type = "rw2", temporal_idx = list(1:3), n_times = 3L),
             k = 1L))
    for (sp in specs) {
        expect_error(.bsg_pattern(list(bad), sp$bs, sp$k),
                     "design column must carry the field weight",
                     label = paste("block type", sp$bs$type))
    }
    # AR1 on the same non-intercept design builds without complaint.
    expect_silent(.bsg_pattern(
        list(bad), list(type = "ar1", temporal_idx = list(1:3), n_times = 3L),
        2L))
})

# --------------------------------------------------------------------------- #
# (gcol33/tulpa#456) The per-arm index / weight closures own their bound       #
#                                                                              #
# The cached closures read cache[k_arm][i] for every row i of arm k with no    #
# bounds check, so a per-arm vector shorter than that arm is a read past the   #
# allocation the first time a grid cell scatters those rows. R validates the   #
# length where the spec is assembled; the factory checks it again where the    #
# vector is taken, so the guarantee is local to the consumer rather than two   #
# files away.                                                                  #
# --------------------------------------------------------------------------- #

test_that("a short per-arm index vector is an error, not a read past the end", {
    adj <- .bsg_adj()
    arm <- .bsg_arm(matrix(1.0, 3L, 1L))
    expect_error(
        .bsg_pattern(list(arm),
                     c(list(type = "icar", spatial_idx = list(1:2)), adj)),
        "holds 2 entries but arm 1 has 3 observations")
    # A LONGER vector is not an error: only the arm's own rows are ever read.
    expect_silent(
        .bsg_pattern(list(arm),
                     c(list(type = "icar", spatial_idx = list(c(1L, 2L, 3L, 1L))),
                       adj)))
})

test_that("a short per-arm svc_weight is refused on the same footing", {
    adj <- .bsg_adj()
    arm <- .bsg_arm(cbind(1, c(0.4, -0.2, 0.9)))
    bs  <- c(list(type = "icar", spatial_idx = list(1:3),
                  svc_weight = list(c(0.4, -0.2)), svc_beta_offset = 1L), adj)
    err <- tryCatch(.bsg_pattern(list(arm), bs), error = conditionMessage)
    expect_match(err, "svc_weight", fixed = TRUE)
    expect_match(err, "holds 2 entries but arm 1 has 3", fixed = TRUE)
})

test_that("multivariate field weights cover each observation of each arm", {
    arm <- .bsg_arm(matrix(1, 3, 1))
    for (bs in list(c(list(type = "mcar", spatial_idx = list(1:3)), .bsg_adj()),
                    list(type = "miid", obs_idx = list(1:3), n_groups = 3L))) {
        bs$n_fields <- 1L
        bs$field_weight <- list(list(c(1, 2)))
        expect_error(.bsg_pattern(list(arm), bs), "field_weight.*holds 2 entries")
        bs$field_weight <- list(list())
        expect_error(.bsg_pattern(list(arm), bs), "field_weight.*n_arms")
        bs$field_weight <- list(list(rep(1, 3)))
        bs$n_fields <- 1.5
        expect_error(tulpa:::.joint_block_spec_for_cpp(bs, 1L, 1L), "n_fields")
    }
})

test_that("covariance grids validate their dimensions before allocation", {
    for (type in c("mcar", "miid")) {
        grid <- function(n, g = NULL) tulpa:::.nl_block_axis_grid(
            list(type = type, n_fields = n, logchol_grid = g))$grid
        expect_error(grid(1.5), "n_fields")
        expect_equal(attr(grid(5L), "tensor_cells"), 60466176)
        expect_equal(attr(grid(6L), "tensor_cells"), 58773123072)
        expect_lte(nrow(grid(5L)), 4 * 15)
        expect_equal(nrow(grid(3L)), 1728L)
        expect_error(grid(2L, matrix(0, 0, 3)), "non-empty")
        expect_error(grid(2L, matrix(Inf, 1, 3)), "finite")
        expect_identical(dim(grid(6L, matrix(0, 1, 21))), c(1L, 21L))
        expect_identical(grid(2L), tulpa:::.mcar_default_logchol_grid(2L))
    }
})

test_that("the joint grid uses zero-based cumulative axis counts", {
    arm <- .bsg_arm(matrix(1, 3, 1))
    bs <- c(list(type = "icar", spatial_idx = list(1:3)), .bsg_adj())
    pattern <- function(offsets) cpp_test_joint_pattern(
        list(arm), -1L, -1L, list(bs), matrix(0.5), offsets)
    expect_error(pattern(1:2), "start at zero")
    expect_error(pattern(c(0L, NA_integer_)), "nondecreasing")
    expect_error(pattern(c(0L, 2L)), "theta_grid")
})

test_that("a high-dimensional CCD keeps orthogonal pair interactions", {
  g <- ccd_grid(15L)
  z <- g$z[g$kind == "factorial", ]
  products <- utils::combn(15L, 2L, function(i) z[, i[1]] * z[, i[2]])
  A <- cbind(1, z, products)
  expect_equal(unname(crossprod(A) / nrow(A)), diag(ncol(A)), tolerance = 1e-12)
})

test_that("a five-field covariance fit uses a joint design", {
  set.seed(27)
  p <- 5L
  G <- 12L
  n <- G * 8L
  z <- matrix(rnorm(n * p), n, p)
  arm <- list(y = rnorm(n), X = matrix(1, n, 1), family = "gaussian", phi = 1)
  block <- list(type = "miid", n_groups = G, n_fields = p,
                obs_idx = list(rep(seq_len(G), each = 8)),
                field_weight = lapply(seq_len(p), function(j) list(z[, j])))
  fit <- tulpa_nested_laplace_joint(list(y = arm), list(block),
    control = list(diagnose_k = FALSE, verbose = FALSE, n_threads = 1L))
  expect_identical(fit$integration, "ccd")
  expect_equal(dim(fit$theta_grid), c(ccd_grid(15)$n_points, 15))
  expect_equal(sum(fit$weights), 1)
})

test_that("a constant arm coefficient multiplies every field of a multi-field block", {
    a <- .bsg_arm(matrix(1, 3, 1))
    b <- list(type = "miid", n_groups = 3L, n_fields = 2L,
              obs_idx = list(1:3), field_weight = list(list(c(1, 1, 1)), list(c(2, 3, 4))))
    args <- list(arms_list = list(a), copy_arms = -1L, copy_blocks = -1L,
                 blocks_spec = list(b), theta_grid = matrix(0, 1, 3),
                 axis_offsets = c(0L, 3L))
    design <- function(fc) {
        args$arms_list[[1]]$field_coef_const <- fc
        L <- do.call(cpp_joint_arm_loadings, c(args, list(arm = 0L, cells = 0L)))
        z <- L$loadings[[1]]
        A <- matrix(0, 3, L$n_x)
        A[cbind(z$i, z$j)] <- z$x
        A
    }
    unit <- design(1)
    expect_equal(rowSums(unit^2), c(6, 11, 18))
    expect_equal(design(0), cbind(1, matrix(0, 3, 6)))
    expect_equal(design(-2)[, -1], -2 * unit[, -1])
    batch <- function(n, y) do.call(cpp_nested_laplace_joint_multi_batch,
        c(args, list(n_batch = n, y_batch = y, phi_batch = matrix(1))))
    expect_error(batch(0L, list(NULL)), "n_batch")
    expect_error(batch(1L, list()), "y_batch")
})

test_that("a temporal panel keeps its group and time coordinates through the solve", {
    d <- data.frame(t = rep(1:3, 2), g = rep(1:2, each = 3))
    spec <- temporal_ar1("t", "g", rho_prior = prior_beta(3, 4))
    p <- prior_from_spec(spec, d)
    expect_equal(p$temporal_idx, 1:6)
    expect_equal(p$n_groups, 2L)
    expect_identical(p$rho_prior, spec$rho_prior)
    p$tau_grid <- 1
    p$rho_grid <- 0
    arm <- list(y = rep(c(2, -2), each = 3), X = matrix(1, 6, 1),
                family = "gaussian", phi = 1)
    fit <- function(block) tulpa_nested_laplace_joint(list(y = arm), list(block),
        control = list(diagnose_k = FALSE, progress = FALSE))
    x <- fit(p)
    expect_equal(x$arm_layout$n_x, ncol(x$modes))
    expect_equal(x$arm_layout$block_size, 6)
    expect_equal(as.numeric(x$modes), c(0, arm$y / 2), tolerance = 1e-6)
    p$temporal_idx <- NULL
    p$projector <- diag(6)
    expect_equal(fit(p)$modes, x$modes, tolerance = 1e-8)
})

test_that("one stated SPDE axis stays fixed over the other axis", {
    p <- list(type = "spde", n_grid = 2L)
    base <- .nl_block_axis_grid(p)$grid
    for (a in c("range", "sigma")) {
        p1 <- p
        p1[[paste0(a, "_grid")]] <- 22
        g <- .nl_block_axis_grid(p1)$grid
        expect_equal(g[, a], c(22, 22))
        b <- setdiff(colnames(g), a)
        expect_equal(g[, b], unique(base[, b]))
    }
})

test_that("a zero-column arm has no fixed effects in the joint layout", {
  arm <- list(y = 1:4, family = "gaussian", X = matrix(numeric(), 4, 0))
  fit <- tulpa_nested_laplace_joint(
    list(y = arm), list(list(type = "iid", n_units = 4, obs_idx = list(1:4),
                             sigma_grid = c(0.5, 1))),
    control = list(progress = FALSE, diagnose_k = FALSE, auto_recenter = FALSE))
  expect_identical(fit$grid_fixed_declined, "no_fixed_effects")
  expect_null(fit$grid_modes)
  expect_length(fit$skew_correction$gamma3, 0)
})
