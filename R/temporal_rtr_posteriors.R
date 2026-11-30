#' Restricted temporal regression (RTR)
#'
#' @description
#' The temporal analogue of [spatial_rsr()]: constrain a temporal random effect
#' to be orthogonal to a set of covariates, so a covariate that moves with the
#' temporal trend does not share its signal with the temporal field,
#' \eqn{u_{RTR} = (I - P_X) u}.
#'
#' @param temporal A single-walk temporal field: [temporal_rw1()],
#'   [temporal_rw2()] (cyclic or not) or [temporal_ar1()], without a
#'   `group_var`. The projection is applied by nested Laplace, which reads the
#'   field through a projector in place of its time index; a grouped (panel)
#'   walk, [temporal_multiscale()], [temporal_gp()] and [temporal_tvc()] are
#'   not carried by that path and are refused here rather than accepted and
#'   then fitted unrestricted.
#' @param restrict_to A one-sided formula giving the covariate space the temporal
#'   effect is made orthogonal to, e.g. `~ x`.
#'
#' @return The temporal specification, flagged as restricted (class
#'   `tulpa_rtr` in front of its own classes). It keeps its type, so it
#'   validates against the data as the field it is.
#'
#' @details
#' The projector is built at the field's own resolution: one row per time
#' point, with the restricted design averaged over the observations at each,
#' \eqn{P_\perp = I - Q Q'} with \eqn{Q} an orthonormal basis of that design.
#' Observation \eqn{i} at time \eqn{t_i} receives \eqn{(P_\perp u)_{t_i}}, so
#' the field reaches the linear predictor through \eqn{S P_\perp}, \eqn{S} the
#' observation-to-time incidence. A design that carries an intercept
#' annihilates the field's constant, so an RW1 / RW2 walk's level reaches the
#' predictor through the intercept alone.
#'
#' **What RTR estimates.** As for [spatial_rsr()], the restriction puts no part
#' of the shared temporal signal in the field, so the fixed effect takes all of
#' it: RTR targets the MARGINAL association between the covariate and the
#' response, where the unrestricted temporal model targets the association
#' conditional on the field. The two differ by exactly the covariate's
#' projection onto the field, so they are different estimands rather than a
#' biased and an unbiased version of one (Bradley, 2024).
#' Measured on a confounded Gaussian fixture (5 seeds, 50 time points with 4
#' observations each, conditional slope 1.0, marginal slope 1.51 on average):
#' the restricted fit averaged 0.018 from the marginal value and 0.51 from the
#' conditional one under each of RW1, RW2 and AR1, the unrestricted fit 0.45
#' and 0.06 to 0.08.
#'
#' **The restriction is not free.** For the spatial restriction Hanks et al.
#' (2015) and Khan and Calder (2022) measured POORER interval coverage than
#' under the model that does not restrict; that has not been measured here for
#' a temporal field. Read an RTR interval as an interval for the marginal
#' association under a correctly specified model.
#'
#' A non-cyclic RW2 walk leaves its linear trend unpenalised; a `restrict_to`
#' that spans the linear time trend (e.g. `~ x + year`) would leave that
#' direction identified by neither the prior nor the data, and the fit refuses
#' it.
#'
#' A restricted field is fitted by nested Laplace (`mode = "auto"`,
#' `"structured"` or `"nested_laplace"`) under any family that path takes, on
#' its own or alongside an areal or NNGP spatial field, smoothers, random
#' effects or `latent()` blocks. [temporal()] reports the restricted field
#' \eqn{P_\perp u}, the quantity that enters the linear predictor.
#'
#' @references
#' Hodges, J. S., & Reich, B. J. (2010). Adding spatially-correlated errors
#' can mess up the fixed effect you love. The American Statistician, 64(4),
#' 325-334.
#'
#' Hanks, E. M., Schliep, E. M., Hooten, M. B., & Hoeting, J. A. (2015).
#' Restricted spatial regression in practice: geostatistical models,
#' confounding, and robustness under model misspecification. Environmetrics,
#' 26(4), 243-254.
#'
#' Khan, K., & Calder, C. A. (2022). Restricted spatial regression methods:
#' implications for inference. Journal of the American Statistical
#' Association, 117(537), 482-494.
#'
#' Bradley, J. R. (2024). Restricted spatial regression is reasonable
#' statistical practice: clarifications, interpretations, and new
#' developments. arXiv:2408.05106.
#'
#' @seealso [spatial_rsr()], [temporal_rw1()], [temporal_rw2()],
#'   [temporal_ar1()]
#'
#' @examples
#' temporal_rtr(temporal_rw1("year"), restrict_to = ~ x)
#'
#' \donttest{
#' set.seed(2)
#' n_t <- 40
#' trend <- as.numeric(arima.sim(list(ar = 0.9), n_t, sd = 0.3))
#' df <- data.frame(year = rep(seq_len(n_t), each = 3))
#' df$x <- trend[df$year] + rnorm(nrow(df), 0, 0.3)
#' df$y <- rnorm(nrow(df), 1 + df$x + trend[df$year], 0.3)
#' fit <- tulpa(y ~ x, data = df, family = "gaussian",
#'              temporal = temporal_rtr(temporal_ar1("year"), ~ x))
#' coef(fit)
#' }
#' @export
temporal_rtr <- function(temporal, restrict_to) {
  if (!inherits(temporal, "tulpa_temporal")) {
    stop("`temporal` must be a tulpa temporal specification ",
         "(temporal_rw1() / temporal_rw2() / temporal_ar1()).", call. = FALSE)
  }
  if (!inherits(restrict_to, "formula") || length(restrict_to) != 2L) {
    stop("`restrict_to` must be a one-sided formula, e.g. ~ x.", call. = FALSE)
  }
  type <- tolower(temporal$type %||% "")
  if (!type %in% .RTR_FIELDS) {
    stop(sprintf(paste0(
      "temporal_rtr() restricts a single RW1, RW2 or AR1 walk (%s); got '%s'.\n",
      "The projection is applied by nested Laplace, which reads such a walk ",
      "through a projector in place of its time index; a multiscale, GP or ",
      "varying-coefficient temporal structure has no block that path can ",
      "project. Restrict a temporal_rw1() / temporal_rw2() / temporal_ar1() ",
      "field, or drop temporal_rtr() and fit the field directly."),
      paste(.RTR_FIELDS, collapse = ", "), temporal$type %||% "<none>"),
      call. = FALSE)
  }
  if (!is.null(temporal$group_var)) {
    stop("temporal_rtr() restricts a single walk. A grouped (panel) field ",
         "(group_var = '", temporal$group_var, "') is fitted by the ",
         "single-block temporal kernel, which has no projector; the ",
         "multi-block drivers that apply one carry one walk per block.",
         call. = FALSE)
  }
  temporal$rtr <- TRUE
  temporal$rtr_formula <- restrict_to
  class(temporal) <- c("tulpa_rtr", class(temporal))
  temporal
}

# The temporal structures temporal_rtr() takes: the single-walk temporal blocks
# both nested-Laplace multi-block drivers read through a projector.
.RTR_FIELDS <- c("rw1", "rw2", "ar1")

#' @rdname temporal_rtr
#' @param x A `tulpa_rtr` specification.
#' @param ... Passed to the print method of the restricted field.
#' @export
print.tulpa_rtr <- function(x, ...) {
  NextMethod()
  cat("\nRestricted Temporal Regression (RTR):\n")
  cat("  Orthogonal to:", deparse(x$rtr_formula), "\n")
  invisible(x)
}



#' Extract temporal effects from a fitted model
#'
#' @description
#' Extract posterior distributions of temporal effects from a fitted tulpa
#' model with temporal specification.
#'
#' @details
#' `temporal()` is overloaded. Given a fitted model it is the accessor described
#' here. Given a one-sided formula (or a named `formula =` / `structure =`
#' argument) it is instead the inline varying-coefficient field constructor used
#' in a `tulpa()` model formula, the temporal mirror of [spatial()]:
#' `temporal(formula = ~ 1 + x || time, structure = "rw1")` declares a smooth
#' temporal level (the intercept column) plus a temporally varying slope on each
#' covariate column. `structure` is one of `"rw1"` (default), `"rw2"`, or
#' `"ar1"`; only the double bar `||` (independent fields) is supported.
#'
#' On a sampler fit the posterior is the field's own draws. On a
#' nested-Laplace fit it is the Gaussian mixture the outer grid defines: each
#' hyperparameter cell contributes its conditional mode and marginal variance,
#' weighted by the cell's posterior weight, and `summary()` reports that
#' mixture's exact mean, SD and quantiles. The `draws` of such a fit are
#' sampled from the same mixture, each from its cell's joint Gaussian, so they
#' carry the correlation between time points as well as each point's marginal,
#' and a quantity derived from them (a trend, a difference between two times)
#' has the right spread. A field so large that its per-cell covariance was not
#' retained (more than 4 million values over the grid) is drawn with
#' independent time points within each cell instead. The `time` column of the
#' summary holds the time values the field was fitted on.
#'
#' @param object A `tulpa_fit` object fitted with `temporal` argument
#' @param component Which component to extract for multi-scale models:
#'   `"all"` (default), `"trend"`, `"seasonal"`, or `"short_term"`.
#' @param summary Logical; if TRUE, return summary statistics instead of
#'   full posterior draws.
#' @param probs Quantiles to compute if `summary = TRUE`.
#' @param ... Ignored
#'
#' @return A `tulpa_temporal_posterior` object
#'
#' @examples
#' \donttest{
#' set.seed(131)
#' df <- data.frame(year = 1:40, x = rnorm(40))
#' df$count <- rpois(40, exp(1 + 0.2 * df$x))
#'
#' fit <- tulpa(
#'   count ~ x,
#'   data = df,
#'   family = "poisson",
#'   temporal = temporal_multiscale("year", trend = "rw2", seasonal = 12),
#'   mode = "exact",
#'   control = list(n_iter = 200L, n_warmup = 100L, seed = 1L)
#' )
#'
#' # Extract all temporal effects
#' temp_post <- temporal(fit)
#' summary(temp_post)
#' }
#'
#' @seealso [temporal_multiscale()], [temporal_rw1()]
#'
#' @export
temporal <- function(object, component = "all", summary = FALSE,
                     probs = c(0.025, 0.5, 0.975), ...) {
  # Overloaded: with a formula first argument (or a named `formula =` /
  # `structure =`), `temporal()` is the inline varying-coefficient field
  # constructor used in a tulpa() model formula -- temporal(formula = ~ 1 + x ||
  # time, structure = "rw1") -- mirroring spatial(). Otherwise it is the
  # temporal-posterior accessor on a fitted model (temporal(fit)).
  if (!missing(object) && inherits(object, "formula")) {
    return(.temporal_field_spec(object, ...))
  }
  if (missing(object)) {
    return(.temporal_field_spec(...))
  }
  UseMethod("temporal")
}


# The temporal field read back off the fit's own draws. The sampler names a
# multiscale block by its component (`trend[k]` / `seasonal[k]` /
# `short_term[k]`) and a single field `phi_temporal[k]`
# (src/sampler_model_data.h); neither carries the layout, which is why the
# validated spec is read alongside. NULL when any active component is absent,
# so a partial read surfaces as "draws not found" instead of a short list.
.temporal_draws_from_fit <- function(object, info) {
  if (!inherits(info, "tulpa_temporal_multiscale")) {
    return(.draws_by_prefix(object$draws, "phi_temporal"))
  }
  out <- lapply(info$components, function(cmp)
    .draws_by_prefix(object$draws, cmp))
  names(out) <- info$components
  if (!length(out) || any(vapply(out, is.null, logical(1)))) return(NULL)
  out
}


# A nested-Laplace fit carries no phi_temporal draws: the field is a block of
# each outer-grid cell's latent vector, and the cell's Laplace approximation
# is a Gaussian at that cell's centre (its mode plus its leading-order mean
# shift, `.nested_grid_latent_means()`, one row per cell) with its marginal
# variance (`object$grid_field_var`, retained for the temporal field by
# `.nl_attach_grid_hessians()`). The posterior is their mixture over the grid
# weights, centred where the latent draws are. Reading the cell modes alone carried only the spread
# BETWEEN cells: sd ~0.05 against an exact ~0.13-0.48, and 95% intervals that
# covered the truth 57% of the time (gcol33/tulpa#904).
#
# `.nl_field_mixture()` returns the components (mu, var: n_cell x width; w);
# summary() reads them exactly through `.nl_gauss_mixture_summary()`. The
# draws print / plot / a user's own derived quantity go through are the latent
# draws `.nl_temporal_joint_draws()` takes: a cell by its weight, then the
# whole latent vector from that cell's Gaussian, so a draw carries the
# correlation between time points and between the components of a multi-scale
# field as well as each coordinate's marginal, whatever the field's width.
.NL_TEMPORAL_DRAW_N <- 2000L

.nl_field_mixture <- function(object, cols) {
  M <- .nested_grid_latent_means(object)
  w <- object$weights
  if (!is.matrix(M) || is.null(w) || length(w) != nrow(M)) return(NULL)
  if (!length(cols) || max(cols) > ncol(M)) return(NULL)
  V <- object$grid_field_var
  vcols <- object$grid_field_var_cols
  var <- if (is.matrix(V) && nrow(V) == nrow(M) && all(cols %in% vcols)) {
    V[, match(cols, vcols), drop = FALSE]
  } else NULL
  C <- object$grid_field_cov
  cov <- if (!is.null(var) && is.list(C) && length(C) == nrow(M)) {
    j <- match(cols, vcols)
    lapply(C, function(Ck) if (is.matrix(Ck)) Ck[j, j, drop = FALSE])
  }
  w <- w / sum(w)
  keep <- is.finite(w) & w > 0 & is.finite(rowSums(M[, cols, drop = FALSE]))
  if (!is.null(var)) keep <- keep & is.finite(rowSums(var))
  if (!any(keep)) return(NULL)
  if (!is.null(cov) && !all(vapply(cov[keep], is.matrix, logical(1)))) cov <- NULL
  list(mu = M[keep, cols, drop = FALSE],
       var = if (is.null(var)) NULL else pmax(var[keep, , drop = FALSE], 0),
       cov = if (!is.null(cov)) cov[keep],
       w = w[keep] / sum(w[keep]),
       cells = which(keep))
}

# The components of a multi-scale temporal field on a nested-Laplace fit, one
# draw matrix per component, named as `info$components` names them: each
# component is the temporal-role block carrying its name. Every component of a
# row is read off ONE latent draw (`.nl_temporal_joint_draws()`), so the sum of
# the components and any contrast between them carry the cell's covariance
# between blocks as well as within each. An `iid` short-term block is
# non-centred (its coordinate enters eta times the cell's SD, as a random
# effect's does), so its draws are scaled by the SD of the cell each row came
# from. NULL when any component cannot be located.
.nl_multiscale_temporal_draws <- function(object, info) {
  blocks <- object$prior
  if (is.null(blocks)) return(NULL)
  single <- !is.null(blocks$type)
  bl <- if (single) list(blocks) else blocks
  roles <- .nl_block_roles(blocks)
  n_x <- if (is.matrix(object$modes)) ncol(object$modes)
  tg <- as.matrix(object$theta_grid)
  comp <- lapply(info$components, function(cmp) {
    k <- which(roles == "temporal" &
                 vapply(bl, function(b) identical(b$name, cmp), logical(1)))
    if (length(k) != 1L) return(NULL)
    cols <- if (single) .nl_role_cols(blocks, NULL, n_x, "temporal")
            else .nl_block_cols(object$block_latent_offsets, n_x, k, length(bl))
    if (!length(cols)) return(NULL)
    sc <- if (identical(tolower(bl[[k]]$type %||% ""), "iid")) {
      paste0(if (single) "" else .axis_prefix(k), "sigma")
    }
    if (!is.null(sc) && !sc %in% colnames(tg)) return(NULL)
    list(cols = cols, scale_axis = sc)
  })
  if (!length(comp) || any(vapply(comp, is.null, logical(1)))) return(NULL)
  dr <- .nl_temporal_joint_draws(object, lapply(comp, function(cp) cp$cols))
  if (is.null(dr)) return(NULL)
  cells <- attr(dr, "cells")
  out <- lapply(seq_along(comp), function(i) {
    sc <- comp[[i]]$scale_axis
    if (is.null(sc)) dr[[i]] else dr[[i]] * tg[cells, sc]
  })
  names(out) <- info$components
  out
}

# Joint draws of a nested fit's temporal coordinates: `cols_list` names the
# latent columns of each component, and the result holds one draw matrix per
# entry, with the grid cell of each row as `"cells"`. Each row is a cell drawn
# by its weight and the latent vector drawn from that cell's Gaussian
# N(m_k, Q_k^-1) about the cell's centre m_k, conditioned on the fit's
# constraint rows, by
# `.field_latent_draws()` -- the draw predict() takes, off the cell's precision
# solved again (or stored), so every row carries the cell's whole covariance
# whatever the field's width. A fit that keeps no record of its inner solve is
# drawn from the Gaussian components it retained (`.nl_field_mixture()` over
# all the columns at once, one cell per row).
.nl_temporal_joint_draws <- function(object, cols_list) {
  src <- .field_cells(object)
  if (!is.null(src) && !is.null(src$solve)) {
    src$point <- FALSE
    L <- .field_latent_draws(object, src, .NL_TEMPORAL_DRAW_N)
    out <- lapply(cols_list, function(cc) L[, cc, drop = FALSE])
    attr(out, "cells") <- attr(L, "cells")
    return(out)
  }
  mix <- .nl_field_mixture(object, unlist(cols_list))
  if (is.null(mix)) return(NULL)
  D <- .nl_field_mixture_draws(mix)
  pos <- cumsum(c(0L, lengths(cols_list)))
  out <- lapply(seq_along(cols_list), function(i)
    D[, pos[i] + seq_len(lengths(cols_list)[i]), drop = FALSE])
  attr(out, "cells") <- mix$cells[attr(D, "cells")]
  out
}

# The mixture `mix` of the latent columns `cols` (`.nl_field_mixture()`) with
# each cell's full covariance C_k over them, constrained as the cell's draws
# are: read off the cell's precision solved again (`.field_cell_solve()`, the
# precision predict() and temporal() draw from), so it is available whatever
# the field's width. A fit that keeps no record of its inner solve carries the
# covariances it retained, if any.
.nl_mixture_cell_cov <- function(object, mix, cols) {
  src <- .field_cells(object)
  if (is.null(src) || is.null(src$solve)) return(mix)
  sol <- .field_cell_solve(object, src, mix$cells)
  ccpp <- .inner_constraint_cpp(sol$constraint)
  C <- cpp_joint_inner_vcov_blocks(
    Q_p_per_grid = sol$Q_p, Q_i_per_grid = sol$Q_i, Q_x_per_grid = sol$Q_x,
    n_x = as.integer(ncol(src$modes)), idx = as.integer(cols),
    n_dense = length(cols),
    A_cols_list = ccpp$A_cols_list,
    field_marginal = FALSE, n_threads = 1L,
    soft_cols_list = ccpp$soft_cols_list, soft_D_per_grid = ccpp$soft_D_per_grid)
  mix$cov <- C
  mix$var <- do.call(rbind, lapply(C, function(Ck) pmax(diag(Ck), 0)))
  mix
}

# The mixture of a linear map P of a field: a restricted temporal field
# (temporal_rtr()) enters the linear predictor as P z, z the block's
# coordinates, so each cell's Gaussian maps to mean P mu_k and covariance
# P C_k P'. Its marginal variances need each cell's full covariance
# (`.nl_mixture_cell_cov()`); a fit that keeps neither a solve record nor the
# covariances cannot report P z's spread, and is refused.
.nl_mixture_project <- function(mix, P) {
  if (!is.matrix(P) || ncol(P) != ncol(mix$mu)) {
    stop("Internal: the restricted temporal field carries no projection ",
         "matching its block.", call. = FALSE)
  }
  out <- mix
  out$mu <- mix$mu %*% t(P)
  if (is.null(mix$var)) return(out)
  if (is.null(mix$cov)) {
    stop("temporal(): the restricted field P z mixes every time point, so its ",
         "spread needs each grid cell's covariance, which this fit neither ",
         "retained nor can solve again (it keeps no record of its inner solve).",
         call. = FALSE)
  }
  out$cov <- lapply(mix$cov, function(Ck) P %*% Ck %*% t(P))
  out$var <- do.call(rbind, lapply(out$cov, function(Ck) pmax(diag(Ck), 0)))
  out
}

# A factor R with crossprod(R) == S, for a covariance that may be singular: the
# constrained covariance of an intrinsic field (RW1 / RW2) has the sum-to-zero
# direction at exactly zero variance, where chol() refuses. Eigenvalues below
# zero are rounding and are clipped.
.nl_cov_factor <- function(S) {
  e <- eigen(S, symmetric = TRUE)
  sqrt(pmax(e$values, 0)) * t(e$vectors)
}

# Draws from a retained Gaussian mixture `mix` (`.nl_field_mixture()`), with
# the mixture component of each row as `"cells"`.
.nl_field_mixture_draws <- function(mix) {
  idx <- sample.int(nrow(mix$mu), size = .NL_TEMPORAL_DRAW_N, replace = TRUE,
                    prob = mix$w)
  mu <- mix$mu[idx, , drop = FALSE]
  if (!is.null(mix$var)) {
    z <- matrix(stats::rnorm(length(mu)), nrow(mu), ncol(mu))
    if (is.null(mix$cov)) {
      mu <- mu + sqrt(mix$var[idx, , drop = FALSE]) * z
    } else {
      # Each cell's draws from its own joint Gaussian, factored once per cell.
      for (k in unique(idx)) {
        r <- which(idx == k)
        mu[r, ] <- mu[r, , drop = FALSE] +
          z[r, , drop = FALSE] %*% .nl_cov_factor(mix$cov[[k]])
      }
    }
  }
  attr(mu, "cells") <- idx
  mu
}

# Columns of the `temporal =` field in a nested fit's latent vector, located
# through the fit's own block layout (`.nl_role_cols()`), never at a fixed
# offset: behind a spatial block the slice right after the fixed effects IS the
# spatial field (gcol33/tulpa#903).
.nl_temporal_field_cols <- function(object) {
  .nl_role_cols(object$prior, object$block_latent_offsets,
                if (is.matrix(object$modes)) ncol(object$modes), "temporal")
}

# `latent(temporal_ar2(...))` / `latent(temporal_ar(...))` build a `tgmrf`
# block tagged `tulpa_temporal_latent_block` (R/temporal_ar2.R) rather than
# filling `object$temporal`, so this is the second place a nested fit's field
# is found: the first such block in `object$blocks`, at the column the solve
# reported for it (`block_latent_offsets`) -- summing the earlier blocks'
# `n_latent` held only when every earlier block was itself a tgmrf. Returns
# NULL when the fit carries no such block.
.nl_temporal_latent_block <- function(object) {
  blocks <- object$blocks
  if (!is.list(blocks) || !length(blocks)) return(NULL)
  is_temporal <- vapply(blocks, inherits, logical(1),
                         what = "tulpa_temporal_latent_block")
  if (!any(is_temporal)) return(NULL)
  k <- which(is_temporal)[1L]
  blk <- blocks[[k]]
  off <- object$block_latent_offsets
  start <- if (length(off) == length(blocks) + 1L) off[k] else {
    (object$n_fixed %||% 0L) + if (k > 1L) sum(vapply(
      blocks[seq_len(k - 1L)], function(b) b$n_latent %||% 0L, numeric(1))) else 0
  }
  list(
    info = structure(
      list(n_times = blk$n_times %||% blk$n_latent, n_groups = 1L,
           type = blk$name %||% "ar", time_levels = NULL),
      class = "tulpa_temporal"
    ),
    cols = as.integer(start) + seq_len(as.integer(blk$n_latent %||% 0L))
  )
}


#' @rdname temporal
#' @export
temporal.tulpa_fit <- function(object, component = "all", summary = FALSE,
                                probs = c(0.025, 0.5, 0.975), ...) {

  latent_blk <- NULL
  if (is.null(object$temporal)) {
    latent_blk <- .nl_temporal_latent_block(object)
    if (is.null(latent_blk)) {
      stop("Model was not fitted with temporal effects.\n",
           "Pass `temporal = temporal_rw1() / temporal_rw2() / temporal_ar1() / ",
           "temporal_multiscale(...)` to tulpa().", call. = FALSE)
    }
  }

  temp_info <- if (!is.null(latent_blk)) latent_blk$info else object$temporal

  # A TVC spec rides the same `temporal =` slot, and carries varying
  # coefficients rather than a temporal field, so it has no phi_temporal to
  # summarize. Name the accessor that reads it instead of failing further down
  # on the absent draws.
  if (inherits(temp_info, "tulpa_tvc")) {
    stop("This fit carries temporally-varying coefficients, not a temporal ",
         "field. Use tvc() to read them.", call. = FALSE)
  }

  # Get temporal draws from model
  temp_draws <- object$.internal$temporal_draws
  if (is.null(temp_draws)) {
    temp_draws <- .temporal_draws_from_fit(object, temp_info)
  }

  # No phi_temporal draws: on a nested-Laplace fit the field is read off the
  # grid instead, as the per-cell Gaussian mixture of either the `temporal =`
  # block or the tagged `latent(temporal_ar*())` block located above.
  mixture <- NULL
  if (is.null(temp_draws) && !inherits(temp_info, "tulpa_temporal_multiscale")) {
    cols <- if (!is.null(latent_blk)) latent_blk$cols else .nl_temporal_field_cols(object)
    width <- (temp_info$n_times %||% 0L) * max(temp_info$n_groups %||% 1L, 1L)
    if (is.null(latent_blk) && length(cols) != width) cols <- NULL
    mixture <- if (length(cols)) .nl_field_mixture(object, cols)
    if (!is.null(mixture) && isTRUE(temp_info$rtr)) {
      mixture <- .nl_mixture_project(.nl_mixture_cell_cov(object, mixture, cols),
                                     temp_info$rtr_projection)
    }
    if (!is.null(mixture)) {
      if (is.null(mixture$var) && is.null(.field_cells(object)$solve)) {
        warning("This nested-Laplace fit retained no per-cell variance for ",
                "the temporal field (refit with the default ",
                "`control$keep_grid_hessians = TRUE`), so its temporal() ",
                "intervals carry only the spread between grid cells and are ",
                "too narrow.", call. = FALSE)
      }
      temp_draws <- .nl_temporal_joint_draws(object, list(cols))[[1L]]
      if (isTRUE(temp_info$rtr)) {
        temp_draws <- temp_draws %*% t(temp_info$rtr_projection)
      }
    }
  }

  if (is.null(temp_draws) && inherits(temp_info, "tulpa_temporal_multiscale")) {
    temp_draws <- .nl_multiscale_temporal_draws(object, temp_info)
  }

  if (is.null(temp_draws)) {
    stop("Temporal draws not found in model output", call. = FALSE)
  }

  # Handle multi-scale vs single-component
  if (inherits(temp_info, "tulpa_temporal_multiscale")) {
    available_components <- temp_info$components

    if (component != "all" && !(component %in% available_components)) {
      stop(sprintf("Component '%s' not in model. Available: %s",
                   component, paste(available_components, collapse = ", ")),
           call. = FALSE)
    }

    if (component != "all") {
      # Subset to requested component
      temp_draws <- temp_draws[[component]]
    }
  }

  result <- structure(
    list(
      draws = temp_draws,
      time_levels = temp_info$time_levels,
      n_times = temp_info$n_times,
      n_groups = temp_info$n_groups,
      group_levels = temp_info$group_levels,
      group_var = temp_info$group_var,
      n_draws = if (is.list(temp_draws)) dim(temp_draws[[1]])[1] else dim(temp_draws)[1],
      type = temp_info$type,
      components = if (inherits(temp_info, "tulpa_temporal_multiscale"))
        temp_info$components else temp_info$type,
      component_requested = component,
      # A nested fit's exact posterior, which summary() reads in place of the
      # sampled draws.
      mixture = mixture
    ),
    class = "tulpa_temporal_posterior"
  )

  if (summary) {
    return(summary(result, probs = probs))
  }

  result
}


#' @rdname temporal
#' @export
print.tulpa_temporal_posterior <- function(x, ...) {
  cat("Temporal effect posterior\n")
  cat("=========================\n\n")

  if (x$type == "multiscale") {
    cat("Type: Multi-scale decomposition\n")
    cat("Components:", paste(x$components, collapse = ", "), "\n")
    if (x$component_requested != "all") {
      cat("Extracted:", x$component_requested, "\n")
    }
  } else {
    cat("Type:", toupper(x$type), "\n")
  }

  cat("Time points:", x$n_times, "\n")
  if (x$n_groups > 1) {
    cat("Groups:", x$n_groups, "\n")
  }
  cat("Posterior draws:", x$n_draws, "\n")
  cat("\nUse summary() for posterior summaries\n")
  cat("Use plot() for visualization\n")
  invisible(x)
}


#' @rdname temporal
#' @return `summary()` on a `tulpa_temporal_posterior` returns a
#'   `tulpa_temporal_summary` data frame with one row per time point (per
#'   component for multi-scale fits, per group for grouped fields), holding the posterior mean, SD and
#'   requested quantiles of the temporal effect.
#' @export
summary.tulpa_temporal_posterior <- function(object, probs = c(0.025, 0.5, 0.975), ...) {

  # Handle multi-scale (list) vs single (matrix)
  if (is.list(object$draws) && !is.data.frame(object$draws)) {
    # Multi-scale: summarize each component
    results <- list()

    for (comp in names(object$draws)) {
      draws <- object$draws[[comp]]
      n_times <- ncol(draws)

      summaries <- data.frame(
        component = comp,
        time_idx = seq_len(n_times),
        time = if (!is.null(object$time_levels) && n_times == length(object$time_levels))
          object$time_levels else seq_len(n_times),
        .effect_draw_summary(draws, probs)
      )
      rownames(summaries) <- NULL
      results[[comp]] <- summaries
    }

    result <- do.call(rbind, results)
  } else {
    # Single component
    draws <- object$draws
    n_times <- ncol(draws)
    # A nested fit's mixture is summarized exactly (moments by the law of total
    # variance, quantiles by inverting the mixture CDF) rather than off draws
    # sampled from it; without per-cell variances the mixture gives no SD, and
    # the draws (cell modes alone) are what is left to read.
    mx <- if (!is.null(object$mixture$var)) {
      .nl_gauss_mixture_summary(object$mixture$mu, object$mixture$var,
                                object$mixture$w, probs = probs)
    }
    stats_tbl <- if (!is.null(mx)) {
      qs <- mx$quantiles
      if (length(probs)) colnames(qs) <- paste0("q", probs * 100)
      data.frame(mean = mx$mean, sd = mx$sd, qs)
    } else {
      .effect_draw_summary(draws, probs)
    }

    units <- object$n_times %||% n_times
    grouped <- (object$n_groups %||% 1L) > 1L && n_times == units * object$n_groups
    time_idx <- if (grouped) rep(seq_len(units), object$n_groups) else seq_len(n_times)
    time <- if (length(object$time_levels) == max(time_idx)) {
      object$time_levels[time_idx]
    } else time_idx
    result <- data.frame(time_idx = time_idx, time = time)
    if (grouped) {
      result$group <- rep(object$group_levels %||% seq_len(object$n_groups), each = units)
    }
    result <- cbind(result, stats_tbl)
    rownames(result) <- NULL
  }

  structure(
    result,
    n_draws = object$n_draws,
    class = c("tulpa_temporal_summary", "data.frame")
  )
}

#' @rdname temporal
#' @export
print.tulpa_temporal_summary <- function(x, ...) {
  .print_effect_table(x, "Temporal effect posterior summary", ...)
}


#' Plot method for tulpa_temporal_posterior
#'
#' @param x A tulpa_temporal_posterior object
#' @param component Which component to plot (for multi-scale). Default: first.
#' @param type Plot type: "ribbon" (default) or "line"
#' @param ... Additional arguments passed to plotting functions
#'
#' @return A `ggplot` object when ggplot2 is installed; otherwise `NULL`
#'   invisibly, after drawing a base-graphics plot. Called for the side effect
#'   of plotting the temporal-effect posterior.
#'
#' @export
plot.tulpa_temporal_posterior <- function(x, component = NULL, type = "ribbon", ...) {

  if (is.list(x$draws) && !is.data.frame(x$draws)) {
    component <- component %||% names(x$draws)[1L]
    if (!component %in% names(x$draws)) stop("Unknown temporal component: ", component)
    x$draws <- x$draws[[component]]
  }
  stats <- summary(x, probs = c(0.025, 0.975))
  .plot_temporal_effects(stats$time, stats, stats$group, x$group_var,
                         paste("Temporal effect:", component %||% x$type),
                         "Effect", type, ...)
}

.plot_temporal_effects <- function(times, stats, groups, group_var, title, ylabel, type, ...) {
  type <- match.arg(type, c("ribbon", "line"))
  grouped <- !is.null(groups)
  groups <- groups %||% rep("all", length(times))
  labels <- as.character(times)
  times <- suppressWarnings(as.numeric(labels))
  labelled <- anyNA(times)
  if (labelled) times <- match(labels, unique(labels))
  means <- stats$mean
  lower <- stats$q2.5
  upper <- stats$q97.5

  # Use ggplot2 if available
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    df <- data.frame(
      time = times,
      group = factor(groups, levels = unique(groups)),
      mean = means,
      lower = lower,
      upper = upper
    )

    aes_group <- if (grouped) {
      ggplot2::aes(x = .data$time, y = .data$mean, group = .data$group,
                   colour = .data$group, fill = .data$group)
    } else {
      ggplot2::aes(x = .data$time, y = .data$mean)
    }
    p <- ggplot2::ggplot(df, aes_group)
    if (type == "ribbon") {
      bounds <- ggplot2::aes(ymin = .data$lower, ymax = .data$upper)
      p <- if (grouped) {
        p + ggplot2::geom_ribbon(bounds, alpha = 0.2, colour = NA)
      } else {
        p + ggplot2::geom_ribbon(bounds, alpha = 0.3, fill = "steelblue")
      }
    }
    p <- if (grouped) p + ggplot2::geom_line(linewidth = 1) else
      p + ggplot2::geom_line(color = "steelblue", linewidth = 1)
    if (labelled) p <- p + ggplot2::scale_x_continuous(breaks = unique(times),
                                                       labels = unique(labels))
    p <- p +
      ggplot2::geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
      ggplot2::labs(
        title = title,
        x = "Time",
        y = ylabel,
        colour = group_var, fill = group_var
      ) +
      theme_tulpa()

    return(p)
  }

  # Base R fallback
  ylim <- if (type == "ribbon") range(c(lower, upper)) else range(means)
  ug <- unique(groups)
  cols <- if (grouped) grDevices::hcl.colors(length(ug)) else "steelblue"

  dots <- list(...)
  draw_labels <- labelled && is.null(dots$xaxt)
  if (draw_labels) dots$xaxt <- "n"
  do.call(graphics::plot, c(list(x = range(times), y = ylim, type = "n",
                                xlab = "Time", ylab = ylabel, main = title), dots))
  if (draw_labels) graphics::axis(1, at = unique(times), labels = unique(labels))
  for (k in seq_along(ug)) {
    r <- groups == ug[k]
    if (type == "ribbon") {
      polygon(c(times[r], rev(times[r])), c(lower[r], rev(upper[r])),
              col = adjustcolor(cols[k], alpha.f = 0.3), border = NA)
    }
    lines(times[r], means[r], col = cols[k], lwd = 2)
  }
  abline(h = 0, lty = 2, col = "gray50")

  invisible(NULL)
}
