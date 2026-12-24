# ============================================================================
# Generic S3 methods for tulpa_fit objects
#
# A tulpa_fit arrives in one of two posterior shapes:
#   * Sampler tier (mala/pathfinder/gibbs/nuts): a `$draws` matrix, columns in
#     [fixed, random] order. Summaries are empirical (column mean/sd/quantiles).
#   * Laplace tier: a `$mode` vector (fixed effects then random-effect values)
#     and `$H_beta`, the fixed-effect posterior precision. Fixed-effect
#     summaries are the Gaussian approximation -- mean = mode, sd =
#     sqrt(diag(H_beta^-1)), quantiles from qnorm. No Monte Carlo draws.
#
# tulpa() attaches `$n_fixed`, `$fixed_names`, `$param_names`, and `$re_layout`
# (see .tulpa_param_layout) so both shapes report meaningful names and a
# fixed/random split. The accessors below read that layout; model packages that
# define their own *.<class> methods are unaffected.
#
# Which shape a fit is in, is decided by testing whether a field is present --
# `$draws` vs `$mode` vs `$modes` vs `$cov`. That makes `$`'s default PARTIAL
# matching on lists an active hazard rather than a stylistic one: a fit is a
# list, so an absent field silently resolves to any longer field it prefixes,
# and the shape test then reads the wrong object. Real collisions on live fits:
#
#   $draws -> draws_kind    (every Laplace/EB fit: the string "iid")
#   $mode  -> model_matrix  (every sampler fit: the design matrix)
#   $sigma -> sigma_re      (AGQ fits: the RE sd printed as the dispersion)
#   $theta -> theta_hat     (EB fits)
#
# `$.tulpa_fit` below makes `$` exact for every fit and subclass, so the whole
# class of bug is unreachable rather than fixed one call site at a time -- and
# it covers model packages that set class = c("<model>_fit", "tulpa_fit") too.
# ============================================================================

# Exact-matching `$` for fit objects. `.subset2()` is the internal extractor and
# does no dispatch, so this cannot recurse; `match()` reproduces `$`'s contract
# of returning NULL for an absent field (where `[[` on a name would be free to
# error). Assignment is unaffected: `$<-` already matches exactly.
#' @export
`$.tulpa_fit` <- function(x, name) {
  i <- match(name, names(x))
  if (is.na(i)) NULL else .subset2(x, i)
}

# Canonical parameter layout from a model-data bundle. Returns the fixed-effect
# count and names, the full [fixed, random] name vector (random part in the
# group-major, coef-within-group order the Laplace mode and the sampler draws
# both use), and a per-term random-effect layout for ranef().
#' @keywords internal
.tulpa_param_layout <- function(bundle) {
  n_fixed     <- bundle$n_fixed %||% ncol(bundle$X) %||% 0L
  fixed_names <- bundle$fixed_names %||% colnames(bundle$X) %||%
    paste0("beta", seq_len(n_fixed))

  # Zero inflation appends a second fixed-effect block: the compiled mode is
  # [beta_count | beta_zi | RE], so the ZI coefficients extend the fixed prefix
  # that coef() / vcov() / confint() slice. Their `zi_` name prefix (set in
  # .zi_design) is what distinguishes them, and n_zi records the split point.
  n_zi     <- if (is.null(bundle$X_zi)) 0L else ncol(bundle$X_zi)
  zi_names <- if (n_zi > 0L) colnames(bundle$X_zi) else character(0)
  if (n_zi > 0L) {
    fixed_names <- c(fixed_names, zi_names)
    n_fixed     <- n_fixed + n_zi
  }

  re_terms  <- bundle$re_terms %||% list()
  re_layout <- vector("list", length(re_terms))

  for (k in seq_along(re_terms)) {
    rt <- re_terms[[k]]
    coef_labels <- c(if (isTRUE(rt$has_intercept)) "(Intercept)",
                     rt$slope_names %||% character(0))
    if (length(coef_labels) == 0L) coef_labels <- "(Intercept)"
    gv   <- rt$group_var %||% paste0("g", k)
    levs <- rt$levels %||% as.character(seq_len(rt$n_groups %||% 0L))
    re_layout[[k]] <- list(group_var = gv, levels = levs,
                           coef_labels = coef_labels,
                           n_groups = rt$n_groups %||% length(levs),
                           n_coefs = rt$n_coefs %||% length(coef_labels))
  }

  # Single source for the RE coefficient labels (group-major, coef-within-group);
  # ranef() reads the same helper off the layout it is handed.
  re_names <- .re_names_from_layout(re_layout)

  list(n_fixed     = n_fixed,
       fixed_names = fixed_names,
       n_zi        = n_zi,
       zi_names    = zi_names,
       param_names = c(fixed_names, re_names),
       re_layout   = re_layout)
}


# The engine's parameter layout for a ModelData sampler fit: the positions
# `cpp_tulpa_glmm_layout()` assigns when handed the inputs recorded in
# `$model_inputs`, which are the inputs the sampler received. NULL on a fit that
# records none.
#' @keywords internal
.tulpa_sampler_layout <- function(object) {
  mi <- object$model_inputs
  if (!is.list(mi)) return(NULL)
  cpp_tulpa_glmm_layout(
    y = mi$y, n_trials = mi$n_trials, X = mi$X, family = mi$family,
    phi = mi$phi, phi2 = mi$phi2 %||% NA_real_, sigma_beta = mi$sigma_beta,
    offset_nullable = mi$offset,
    re_spec = mi$re_spec, spatial_spec = mi$spatial_spec,
    temporal_spec = mi$temporal_spec, sigma_re_scale = mi$sigma_re_scale,
    svc_spec = mi$svc_spec, tvc_spec = mi$tvc_spec, zi_spec = mi$zi_spec)
}

# Draw columns (1-based) of one `[start, end]` span of a sampler layout; none
# for an absent span.
#' @keywords internal
.layout_span_cols <- function(span) {
  if (length(span) != 2L || span[2L] < span[1L]) return(integer(0))
  seq.int(span[1L], span[2L])
}

# Draw columns holding the fixed effects, in `fixed_names` order: the count
# coefficients, then the zero-inflation coefficients. On a ModelData sampler fit
# they are where the engine layout puts them -- the zero-inflation block sits
# after the random effects and the variance components, not beside the count
# coefficients -- and on every other draw-carrying fit they lead the draws.
#' @keywords internal
.fixed_draw_cols <- function(object) {
  nc <- ncol(object$draws)
  layout <- if (.tulpa_linpred_source(object) == "sampler_model") {
    .tulpa_sampler_layout(object)
  }
  if (is.null(layout)) {
    return(seq_len(min(object$n_fixed %||% nc, nc)))
  }
  c(unlist(lapply(layout$beta, .layout_span_cols), use.names = FALSE),
    .layout_span_cols(layout$beta_zi))
}

# Fixed-effect posterior draws (n_samples x n_fixed), normalized across sampler
# shapes: the generic `$draws` matrix restricted to its fixed-effect columns
# (`.fixed_draw_cols()`), or the Gibbs `$beta` matrix (fixed effects only). NULL
# on the Laplace tier, which carries no draws.
#' @keywords internal
.fixed_draws_mat <- function(object) {
  if (is.matrix(object$draws) && nrow(object$draws) >= 1L &&
      ncol(object$draws) >= 1L) {
    return(object$draws[, .fixed_draw_cols(object), drop = FALSE])
  }
  if (is.matrix(object$beta) && ncol(object$beta) >= 1L) return(object$beta)
  NULL
}

# TRUE when `V` is a covariance this fit can report for `p` fixed effects: a
# square numeric matrix, free of NA, and at least `p` on a side. Guards the
# `cov_marginal` branches, which must not shadow the H_beta fallback with a
# matrix that would only fail later inside `diag()` or `solve()`.
#' @keywords internal
.is_usable_cov <- function(V, p) {
  is.matrix(V) && is.numeric(V) && nrow(V) == ncol(V) &&
    !anyNA(V) && length(p) == 1L && !is.na(p) && nrow(V) >= p && p >= 1L
}

# Random-effect posterior draws (n_samples x n_re): the `$draws` tail past the
# fixed block, or the Gibbs `$re` matrix. NULL when none.
#' @keywords internal
.re_draws_mat <- function(object) {
  # A 0-row draws matrix carries no posterior at all; handing its tail back as
  # RE draws gave colMeans() of nothing, i.e. NaN estimates (gcol33/tulpa#710).
  if (is.matrix(object$draws) && nrow(object$draws) > 0L) {
    rest <- setdiff(seq_len(ncol(object$draws)), .fixed_draw_cols(object))
    if (length(rest)) return(object$draws[, rest, drop = FALSE])
  }
  if (is.matrix(object$re) && ncol(object$re) >= 1L) return(object$re)
  NULL
}

# The random-effect COEFFICIENT draws of `.re_draws_mat()`. A named sampler
# tail is [latent (field + RE), hyperparameters], and its RE coefficients are
# exactly the `re[...]`-named columns, so the field / `log_sigma_re` / `L_re`
# columns are dropped. A tail naming no `re[...]` column is returned as it is
# (an unnamed `$re` matrix); callers check its width against the RE layout.
#' @keywords internal
#
# A ModelData sampler fit (`$model_inputs`, `cpp_tulpa_sample_glmm()`) stores
# its `re[...]` columns NON-CENTERED -- the standardized `z` the kernel samples,
# not the effects -- so they are carried to `b = sigma * L z` here, the map
# `re_term_group_effect()` applies inside the density. Reading them raw put
# `z` in ranef() (off by 1 / sigma, and a correlated term's slope effect mixed
# with its intercept) while pointwise_loglik() on the same fit used `b`
# (gcol33/tulpa#866). Every other backend's `$re` / `re[...]` is `b` already.
#' @keywords internal
.re_coef_draws <- function(object) {
  re <- .re_draws_mat(object)
  if (is.null(re)) return(NULL)
  re_cols <- .re_col_idx(colnames(re))
  if (!length(re_cols)) return(re)
  if (is.list(object$model_inputs)) return(.re_noncentered_effects(re))
  re[, re_cols, drop = FALSE]
}

# The correlation Cholesky factor of a correlated term at every draw, from the
# term's raw block (S x n(n-1)/2, the `L_re[t.k]` columns): the R twin of
# `build_L_from_raw()` (`inst/include/tulpa/lkj_chol.h`), same raw order, same
# tanh / stick-breaking construction. Returns an S x n x n array, L[s, , ]
# lower-triangular with unit-norm rows.
#' @keywords internal
.re_chol_from_raw <- function(raw, n) {
  raw <- as.matrix(raw)
  S <- nrow(raw)
  L <- array(0, c(S, n, n))
  L[, 1L, 1L] <- 1
  idx <- 0L
  for (i in seq_len(n)[-1L]) {
    s <- rep(1, S)
    for (j in seq_len(i - 1L)) {
      idx <- idx + 1L
      z <- tanh(raw[, idx])
      L[, i, j] <- z * sqrt(s)
      s <- s * (1 - z^2)
    }
    L[, i, i] <- sqrt(s)
  }
  L
}

# `b` draws from a ModelData sampler tail holding `z`. Column names carry the
# layout (`sampler_model_data.h`): a lone term is `re[g]` / `log_sigma_re`;
# several scalar terms `re[tT.gG]` / `log_sigma_re[tT]`; a model with slopes
# `re[tT.gG.cC]` / `log_sigma_re[tT.cC]`, plus `L_re[tT.k]` for a correlated
# term. b[g, c] = sigma[c] * sum_{k <= c} L[c, k] z[g, k], or sigma[c] z[g, c]
# for an uncorrelated term. NULL when a column the map needs is absent, rather
# than handing back `z` under the effects' name.
#' @keywords internal
.re_noncentered_effects <- function(tail) {
  nm <- colnames(tail)
  re_cols <- .re_col_idx(nm)
  rn <- nm[re_cols]
  multi <- grepl("^re\\[t[0-9]+\\.", rn)
  slope <- grepl("\\.c[0-9]+\\]$", rn)
  term  <- ifelse(multi, sub("^re\\[t([0-9]+)\\..*$", "\\1", rn), "1")
  grp   <- ifelse(multi, sub("^re\\[t[0-9]+\\.g([0-9]+).*$", "\\1", rn),
                  sub("^re\\[([0-9]+)\\]$", "\\1", rn))
  cf    <- ifelse(slope, sub("^.*\\.c([0-9]+)\\]$", "\\1", rn), "1")
  sig_nm <- ifelse(slope, sprintf("log_sigma_re[t%s.c%s]", term, cf),
                   ifelse(multi, sprintf("log_sigma_re[t%s]", term),
                          "log_sigma_re"))
  if (!all(sig_nm %in% nm)) return(NULL)

  z <- tail[, re_cols, drop = FALSE]
  sig <- exp(tail[, sig_nm, drop = FALSE])
  out <- z * sig
  for (t in unique(term[slope])) {
    L_cols <- grep(sprintf("^L_re\\[t%s\\.", t), nm)
    if (!length(L_cols)) next
    in_t <- which(term == t)
    q <- max(as.integer(cf[in_t]))
    if (length(L_cols) != q * (q - 1L) / 2L) return(NULL)
    L <- .re_chol_from_raw(tail[, L_cols, drop = FALSE], q)
    for (g in unique(grp[in_t])) {
      zc <- match(sprintf("re[t%s.g%s.c%d]", t, g, seq_len(q)), rn)
      if (anyNA(zc)) return(NULL)
      for (c in seq_len(q)) {
        Lz <- 0
        for (k in seq_len(c)) Lz <- Lz + L[, c, k] * z[, zc[k]]
        out[, zc[c]] <- sig[, zc[c]] * Lz
      }
    }
  }
  out
}

# Positions of the random-effect coefficient columns (`re[...]`) in a vector of
# sampler parameter names; empty for NULL names.
#' @keywords internal
.re_col_idx <- function(names) grep("^re\\[", names %||% character(0))

# TRUE when the fit carries posterior draws of the fixed effects (sampler tier).
#' @keywords internal
.has_draws <- function(object) !is.null(.fixed_draws_mat(object))

# TRUE when the posterior a fit reports is a Gaussian it states in closed form:
# `reported_posterior = "gaussian"`, with the mean in `mode` (or `means`) and
# the covariance in `cov`. Expectation propagation and a Laplace fit with no
# hyperparameter to integrate report such a Gaussian; the draws they also carry
# are samples FROM it, so moments and quantiles read off the draws would restate
# the stated Gaussian with Monte-Carlo error added.
#' @keywords internal
.reports_gaussian_posterior <- function(object) {
  identical(object$reported_posterior, "gaussian")
}

# The fixed-effect draws the coefficient summaries read: the fit's draws, except
# on a fit reporting a closed-form Gaussian, where the draws serve sampling only
# and the summaries read that Gaussian.
#' @keywords internal
.summary_draws_mat <- function(object) {
  if (.reports_gaussian_posterior(object)) return(NULL)
  .fixed_draws_mat(object)
}


# Grid-marginalized fixed-effect posterior for a nested-Laplace fit.
#
# What the grid actually defines for coefficient j is a Gaussian MIXTURE over
# the hyperparameter cells,
#   p(beta_j | y) = sum_g w_g N(mu_gj, V_gjj),
# so this returns both readings of it: the two moments, and the components they
# were formed from.
#
# Moments, via the law of total variance:
#   mean = sum_g w_g mu_g
#   cov  = sum_g w_g (V_g + mu_g mu_g') - mean mean'
# Components: `mu` / `var` are n_kept x p (a row is one cell), `w` the matching
# cell weights. A mean and a variance are linear functionals of the mixture and
# survive the collapse to one Gaussian; a quantile does not, which is why the
# components are kept rather than only the moments.
#
# mu_g / V_g are the per-grid fixed-effect mode / covariance retained under
# keep_grid_hessians (V_g = grid_hessians[[g]]^-1); w_g are the normalized
# grid weights. NULL when the per-grid pieces were not retained.
#
# One marginalizer for every nested tier: `tulpa_nested_laplace()` fills the
# pair from its own per-cell precision, and both `tulpa_nested_laplace_joint()`
# paths fill it through `.joint_attach_grid_fixed()`.
#
# A cell with zero integration weight contributes nothing to either moment, so
# it is skipped rather than multiplied in -- a pruned cell that carries no
# retained block would otherwise turn the whole covariance into NA.
#
# The retained weights are renormalized, so what is returned is the posterior
# CONDITIONAL ON THE RETAINED CELLS, not a reconstruction of the full grid: a
# dropped positive-weight cell gives exactly the moments of a grid that never
# held it, and the mass it carried is gone rather than redistributed back into
# the answer. Without the renormalization a dropped positive-weight cell shrinks
# the mean toward the origin by exactly the dropped mass.
#
# `mass` is the ORIGINAL retained share of the grid weight -- 1 on a complete
# grid, less on one that dropped a positive-weight cell -- so a reader can tell
# the two apart from the returned value alone. The returned `w` sums to one over
# the retained cells, which is the weighting BOTH the moments and the mixture
# components are formed under, so the two reads describe one posterior.
#
# `keep` is the grid-cell index each mixture component came from, so a caller
# that needs a component's FULL covariance (the mixture sampler,
# `tulpa_posterior_draws()`) reaches the same cell this read summarized rather
# than re-deriving which cells were retained. Only the component variances are
# returned in `var`, since that is all the mixture CDF needs.
#
# `cell_cov` supplies the cells' fixed-effect covariances
# (`.nested_cell_fixed_covs()`), one entry per grid cell, for a caller that
# reads the moments of one growing set of cells under several weightings: a
# cell's covariance depends on its own precision alone, so it is inverted once.
#' @keywords internal
.nested_fixed_moments <- function(object, include_zero = FALSE,
                                  cell_cov = NULL) {
  H <- object$grid_hessians
  M <- .nested_grid_means(object)
  if (is.null(H) || is.null(M) || is.null(object$weights)) return(NULL)
  denom <- sum(object$weights)
  w <- object$weights / denom
  if (length(H) != length(w) || length(M) != length(w)) return(NULL)
  keep <- which(is.finite(w) & (w > 0 | (include_zero & w == 0)) &
                  !vapply(H, is.null, logical(1)) &
                  !vapply(M, is.null, logical(1)))
  if (!length(keep)) return(NULL)
  # Normalized off the raw weights rather than off `w`, so a grid that kept
  # every cell divides by the same sum it already divided by and its weights
  # come out bit-for-bit what they were.
  sub  <- sum(object$weights[keep])
  mass <- sub / denom
  if (!is.finite(mass) || mass <= 0) return(NULL)
  wk <- object$weights[keep] / sub
  p <- length(M[[keep[1]]])
  S <- matrix(0, p, p)
  mu_k  <- matrix(NA_real_, length(keep), p)
  var_k <- matrix(NA_real_, length(keep), p)
  for (i in seq_along(keep)) {
    g  <- keep[i]
    Vg <- if (is.null(cell_cov)) .nested_cell_fixed_cov(H[[g]], p) else cell_cov[[g]]
    mu <- M[[g]]
    S <- S + wk[i] * Vg
    mu_k[i, ]  <- mu
    var_k[i, ] <- diag(Vg)
  }
  location <- .nl_weighted_center(mu_k, wk)
  list(mean = location$mean,
       cov = S + crossprod(location$centered, wk * location$centered),
       mu = mu_k, var = var_k, w = wk, mass = mass, keep = keep)
}


# Each outer cell's fixed-effect centre: its mode, plus the leading-order
# offset of its posterior mean from the mode (`grid_mean_shift`,
# `.nlj_mean_shift_cells()`) on every coefficient the skew correction admits.
# A coefficient it declines (`skew_correction$eligible`) keeps its mode: the
# correction is the centre and the reshaping together, and a coefficient whose
# leading-order expansion is out of its regime gets neither. Every reader of
# the per-cell fixed-effect mixture -- the moments and components
# (`.nested_fixed_moments()`) and the draws taken from them -- reads
# the centres here, so the estimate, the interval and the draws describe one
# posterior. A fit carrying no shift returns `grid_modes` itself. The subspace
# recombination reads the modes: a sampled coordinate is drawn from the exact
# conditional about the mode, as on `tulpa_re_cov_nested()`, which leaves its
# centring off when the debias runs.
#' @keywords internal
.nested_grid_means <- function(object) {
  M <- object$grid_modes
  S <- .nested_grid_shift(object)
  if (is.null(M) || is.null(S) || nrow(S) != length(M)) return(M)
  p <- max(lengths(M))
  lapply(seq_along(M), function(k) {
    m <- M[[k]]
    if (is.null(m)) return(NULL)
    m + S[k, seq_len(p)]
  })
}

# Each outer cell's centre for the WHOLE latent vector (cells x latent): its
# mode plus the shift `.nested_grid_shift()` admits, the mode where the fit
# carries none. The latent consumers -- the joint draws and their moments
# (`tulpa_posterior_draws()`, `.joint_mixture_moments()`), the per-group random
# effects (`.joint_re_cells()`) and the predictions read off the cells
# (`.field_cells()`, `.joint_predict()`) -- read their centres here, so their
# fixed-effect columns agree with `.nested_grid_means()` and every coordinate
# is centred at its leading-order posterior mean.
#' @keywords internal
.nested_grid_latent_means <- function(object) {
  M <- object$modes
  S <- .nested_grid_shift(object)
  if (!is.matrix(M) || is.null(S) || !identical(dim(S), dim(M))) return(M)
  M + S
}

# Each outer cell's linear predictor at its centre (cells x rows): the kernel's
# `fitted_eta` at the mode plus its shift under the cell's mean shift
# (`fitted_eta_shift`, a_r' delta per row, formed beside it in the cell's
# solve), less what the fixed-effect columns `.nested_grid_shift()` declines
# contributed, so the grid-mixture predictive reads the same centre as the
# latent draws. The predictor at the mode where the fit carries no shift.
#' @keywords internal
.nested_grid_eta_means <- function(object) {
  M <- object$fitted_eta
  E <- object$fitted_eta_shift
  S <- .nested_grid_shift(object)
  if (!is.matrix(M) || !is.matrix(E) || !identical(dim(E), dim(M)) ||
      is.null(S)) return(M)
  D <- object$grid_mean_shift - S
  if (any(D != 0)) {
    X <- as.matrix(object$model_matrix %||% object$responses[[1L]]$X)
    cols <- (object$arm_layout$beta_start[1L] %||% 0L) + seq_len(ncol(X))
    E <- E - D[, cols, drop = FALSE] %*% t(X)
  }
  M + E
}

# The per-cell shift each latent coordinate's centre carries (cells x latent):
# `grid_mean_shift` under `control$skew_correct`, with the leading fixed-effect
# columns the skew correction declines (`skew_correction$eligible`) set to
# zero, since a coefficient whose expansion is out of its regime gets neither
# the centre nor the reshaping. Every other coordinate has no reshaping to pair
# with and carries its shift. NULL when the fit carries none.
#' @keywords internal
.nested_grid_shift <- function(object) {
  S <- object$grid_mean_shift
  if (!is.matrix(S)) return(NULL)
  M <- object$grid_modes
  p <- if (length(M)) max(lengths(M)) else 0L
  if (ncol(S) < p) return(NULL)
  sc <- .nl_skew_correction(object, p)
  if (!isTRUE(sc$enabled)) return(NULL)
  if (p > 0L) {
    el <- sc$eligible
    if (length(el) != p) el <- rep(FALSE, p)
    S[, which(!el)] <- 0
  }
  S
}

# Which outer-grid cells is a per-cell mode readable from? Those whose inner
# solve reached a mode. A cell that stalled reports its START vector as `$mode`
# -- the solver's own record of where it stopped, which the warm-start chain and
# the refinement passes need -- and that vector is not an estimate of anything.
# Every report that AVERAGES per-cell modes gates on this so the raw start
# cannot surface as a coefficient.
#
# A fit carrying no convergence flag answers "all readable": an absent flag is a
# backend that does not report one, not evidence of a stalled solve.
#' @keywords internal
.nested_converged_cells <- function(object, n_cell) {
  conv <- object$converged
  if (is.null(conv) || length(conv) != n_cell) return(rep(TRUE, n_cell))
  as.logical(conv) %in% TRUE
}

# Did any cell the weights put mass on reach a mode? The predicate the joint
# fixed-effect retention declines on, read here so both tiers share one
# definition of "this fit has a mode to report".
#' @keywords internal
.nested_any_weighted_converged <- function(object) {
  ok <- .nested_weighted_converged(object)
  is.null(ok) || any(ok)
}

# The convergence flag of every cell the weights put mass on, or NULL for a
# fit that records none. A scalar flag (a single solve) is its own one cell.
#' @keywords internal
.nested_weighted_converged <- function(object) {
  conv <- object$converged
  if (is.null(conv) || !length(conv)) return(NULL)
  ok <- .nested_converged_cells(object, length(conv))
  w  <- object$weights
  keep <- if (is.null(w) || length(w) != length(ok)) {
    rep(TRUE, length(ok))
  } else {
    is.finite(w) & w > 0
  }
  # An all-NA or all-zero weight vector says nothing about WHICH cells matter,
  # so every cell is read rather than none.
  if (!any(keep)) keep <- rep(TRUE, length(ok))
  ok[keep]
}

# Fixed-effect covariance of ONE outer-grid cell: the inverse of the cell's
# retained marginal precision, or an all-NA p x p block when that precision is
# singular. Both readers of the retained mixture go through it -- the moment /
# component summary above, and the mixture sampler in R/posterior_draws.R, which
# needs the full matrix rather than its diagonal.
#' @keywords internal
.nested_cell_fixed_cov <- function(Hg, p) {
  tryCatch(.spd_inverse(Hg), error = function(e) matrix(NA_real_, p, p))
}

# The fixed-effect covariance of every outer-grid cell, one list entry per
# entry of `H` and NULL where the cell retained no precision. `known` holds the
# covariances of the leading cells of `H`, already inverted; only the cells
# after them are inverted, so a grid that grows by appending cells pays for each
# cell once.
#' @keywords internal
.nested_cell_fixed_covs <- function(H, known = NULL) {
  fresh <- seq_along(H) > length(known)
  c(known, lapply(H[fresh], function(Hg) {
    if (is.null(Hg)) return(NULL)
    .nested_cell_fixed_cov(Hg, NROW(Hg))
  }))
}


# The exact mean and SD the fit carries for each of its `n_fixed` fixed-effect
# draw columns (NA where only the draws describe a column), or NULL when the
# draws were not sampled from moments the fit reports.
#' @keywords internal
.fit_exact_fixed_moments <- function(object, n_fixed) {
  raw <- object[["draws"]]
  if (!is.matrix(raw) || nrow(raw) < 1L) return(NULL)
  ex <- .tulpa_exact_moments(
    raw, .tulpa_draw_names(colnames(raw), object, ncol(raw)), object)
  cols <- .fixed_draw_cols(object)
  if (is.null(ex) || length(cols) != n_fixed) return(NULL)
  list(mean = ex$mean[cols], sd = ex$sd[cols])
}

# A point estimate supplies no uncertainty. All columns have one entry per
# coefficient, including on a model containing only latent effects.
.fixed_point_table <- function(term, estimate = rep(NA_real_, length(term))) {
  missing <- rep(NA_real_, length(term))
  data.frame(term = term, estimate = estimate, std.error = missing,
             conf.low = missing, conf.high = missing,
             row.names = NULL, stringsAsFactors = FALSE)
}

# Fixed-effect coefficient table (estimate, std.error, conf.low, conf.high),
# normalized across posterior shapes. The single source the coefficient-facing
# methods (summary, coef, confint, vcov, tidy) read from.
#' @keywords internal
.fit_fixed_table <- function(object, level = 0.95) {
  a <- (1 - level) / 2

  fd <- .summary_draws_mat(object)
  if (!is.null(fd)) {
    idx <- seq_len(ncol(fd))
    nm  <- (object$fixed_names %||% object$param_names %||%
              colnames(fd) %||% paste0("param", idx))[idx]
    est <- colMeans(fd)
    se  <- apply(fd, 2, stats::sd)
    # Draws sampled from a mixture the fit carries report its exact moments,
    # the read diagnostics() makes of the same draws (gcol33/tulpa#949).
    ex <- .fit_exact_fixed_moments(object, ncol(fd))
    if (!is.null(ex)) {
      hit <- which(is.finite(ex$mean))
      est[hit] <- ex$mean[hit]
      se[hit]  <- ex$sd[hit]
    }
    return(data.frame(
      term      = nm,
      estimate  = est,
      std.error = se,
      conf.low  = apply(fd, 2, stats::quantile, a),
      conf.high = apply(fd, 2, stats::quantile, 1 - a),
      row.names = NULL, stringsAsFactors = FALSE
    ))
  }

  # Nested-Laplace fit: the posterior is a mixture over the hyperparameter grid.
  # When the per-grid fixed-effect pieces are retained (keep_grid_hessians, the
  # tulpa() default for nested fits), the grid-marginalized mean and covariance
  # come from the law of total variance (.nested_fixed_moments). Otherwise only
  # the marginalized mean is available, so SE is reported as NA rather than a
  # misleadingly small between-grid-only value.
  if (is.matrix(object$modes) && !is.null(object$weights)) {
    p   <- object$n_fixed %||% ncol(object$modes)
    idx <- seq_len(p)
    nm  <- (object$fixed_names %||% object$param_names %||%
              paste0("beta", idx))[idx]
    mom <- .nested_fixed_moments(object)
    if (!is.null(mom)) {
      est <- mom$mean[idx]
      se  <- sqrt(pmax(diag(mom$cov)[idx], 0))
      # The bounds invert the Gaussian mixture the grid defines rather than
      # reading them off the collapsed Gaussian, except on a
      # fit carrying the skew correction, which keeps the MAP-cell read it
      # was measured on. `.nl_fixed_interval()` owns that choice and reports
      # which read ran; `applied` travels with the table so the reporting
      # methods can say which coefficients were skew-corrected.
      sc <- .nl_skew_correction(object, p)
      iv <- .nl_fixed_interval(mom, idx, est, se, c(a, 1 - a), sc)
      tab <- data.frame(
        term = nm, estimate = est, std.error = se,
        conf.low = iv$q[, 1L], conf.high = iv$q[, 2L],
        row.names = NULL, stringsAsFactors = FALSE
      )
      attr(tab, "skew_applied")     <- stats::setNames(iv$applied, nm)
      attr(tab, "interval_source")  <- iv$source
      attr(tab, "interval_declined") <- iv$declined
      attr(tab, "retained_mass")    <- iv$mass
      return(tab)
    }
    # The per-cell centres (`.nested_grid_latent_means()`) averaged over the
    # grid, restricted to the cells whose
    # inner solve reached a mode. A stalled cell reports the vector its Newton
    # started from, so averaging it in reports a number that estimates nothing;
    # with no readable cell left the estimate is NA and `interval_declined` says
    # why, which is what makes the non-convergence impossible to read past.
    n_cell <- nrow(object$modes)
    w_all  <- if (length(object$weights) == n_cell) as.numeric(object$weights)
              else rep(1, n_cell)
    ok  <- .nested_converged_cells(object, n_cell) &
           is.finite(w_all) & w_all > 0
    tab <- .fixed_point_table(nm)
    if (!any(ok)) {
      attr(tab, "interval_declined") <- "not_converged"
      return(tab)
    }
    w <- w_all[ok] / sum(w_all[ok])
    centres <- .nested_grid_latent_means(object)
    tab$estimate <- as.numeric(crossprod(w, centres[ok, idx, drop = FALSE]))
    return(tab)
  }

  if (!is.null(object$mode) && !is.null(object$H_beta)) {
    p   <- object$n_fixed %||% nrow(object$H_beta)
    idx <- seq_len(p)
    est <- object$mode[idx]
    # A fit carrying `cov_marginal` has already marginalized the hyperparameter
    # uncertainty into its fixed-effect covariance (tulpa_eb(marginal = TRUE)),
    # so inverting H_beta here would report the narrower conditional intervals
    # the correction exists to replace.
    V   <- if (.is_usable_cov(object$cov_marginal, p)) {
      object$cov_marginal
    } else tryCatch(.spd_inverse(object$H_beta), error = function(e) {
      warning("H_beta is not positive definite; standard errors set to NA.",
              call. = FALSE)
      matrix(NA_real_, p, p)
    })
    se <- sqrt(pmax(diag(V)[idx], 0))
    z  <- stats::qnorm(1 - a)
    nm <- (object$fixed_names %||% object$param_names %||%
             paste0("beta", idx))[idx]
    return(data.frame(
      term      = nm,
      estimate  = est,
      std.error = se,
      conf.low  = est - z * se,
      conf.high = est + z * se,
      row.names = NULL, stringsAsFactors = FALSE
    ))
  }

  # Gaussian fit carrying the full-parameter covariance directly (AGQ, whose
  # inverse observed information is $cov rather than a precision $H_beta, and
  # every fit reporting a closed-form Gaussian): the fixed-effect block of $cov
  # gives the SEs, and the bounds are that Gaussian's quantiles.
  est_all <- object$mode %||% object$means
  if (!is.null(est_all) && is.matrix(object$cov) && !anyNA(object$cov)) {
    p   <- object$n_fixed %||% length(est_all)
    idx <- seq_len(p)
    est <- as.numeric(est_all)[idx]
    se  <- sqrt(pmax(diag(object$cov)[idx], 0))
    z   <- stats::qnorm(1 - a)
    nm  <- (object$fixed_names %||% object$param_names %||%
              names(est_all) %||% paste0("beta", idx))[idx]
    return(data.frame(
      term = nm, estimate = est, std.error = se,
      conf.low = est - z * se, conf.high = est + z * se,
      row.names = NULL, stringsAsFactors = FALSE
    ))
  }

  if (!is.null(object$means)) {
    est <- as.numeric(object$means)
    nm  <- object$param_names %||% names(object$means) %||%
      paste0("param", seq_along(est))
    return(.fixed_point_table(nm[seq_along(est)], est))
  }

  stop("Cannot summarize this tulpa_fit: it carries no $draws, $mode/$H_beta, ",
       "$cov, or $means.", call. = FALSE)
}


#' Fixed-effect coefficients
#'
#' @param object A `tulpa_fit` object.
#' @param ... Ignored.
#' @return Named numeric vector of fixed-effect posterior means (the Laplace
#'   mode for the Laplace tier). Random effects come from [ranef()].
#' @export
coef.tulpa_fit <- function(object, ...) {
  tab <- .fit_fixed_table(object)
  stats::setNames(tab$estimate, tab$term)
}

#' @rdname summary.tulpa_fit
#' @export
print.tulpa_fit <- function(x, ...) {
  cat(.fit_header(x), "\n")
  .print_fit_body(x)
  invisible(x)
}


# "tulpa fit  (<backend>, tier <k>)": the one line naming how a fit was
# produced, shared by the fit's display and its summary's.
#' @keywords internal
.fit_header <- function(x) {
  how <- c(if (!is.null(x$backend)) as.character(x$backend)[1L],
           if (!is.null(x$inference_tier))
             paste("tier", as.character(x$inference_tier)[1L]))
  if (!length(how)) return("tulpa fit")
  paste0("tulpa fit  (", paste(how, collapse = ", "), ")")
}


# The call a fit was produced by, as one deparsed line; prints nothing when
# the fit records none.
#' @keywords internal
.print_fit_call <- function(call) {
  if (is.null(call)) return(invisible(NULL))
  cat("Call: ", paste(deparse(call, width.cutoff = 500L), collapse = " "),
      "\n", sep = "")
  invisible(NULL)
}


# What every fit reports below its header: the call, the observation count,
# the fixed-effect point estimates, a one-line convergence warning on a chain
# that did not converge, and where the full report is. Split from the header
# so a subclass that prints its own (the nested-Laplace tier) composes this
# rather than restating it.
#' @keywords internal
.print_fit_body <- function(x) {
  .print_device(x$device)
  .print_fit_call(x$call)
  outer_note <- .tulpa_outer_integration_note(.tulpa_outer_integration_state(x))
  if (!is.null(outer_note)) cat("  ", outer_note, "\n", sep = "")
  n_obs <- x$N %||% x$n_obs
  if (!is.null(n_obs)) cat("  n_obs:", n_obs, "\n")
  tab <- tryCatch(.fit_fixed_table(x), error = function(e) NULL)
  if (!is.null(tab) && nrow(tab)) {
    cat("\nCoefficients:\n")
    print(round(stats::setNames(tab$estimate, tab$term), 4))
  } else if (!is.null(x$means)) {
    cat("\nPosterior means:\n")
    print(round(x$means, 4))
  }
  nc <- .tulpa_not_converged_line(x)
  if (!is.null(nc)) cat("\nWARNING: ", nc, "\n", sep = "")
  cat("\nUse summary() for intervals, variance components, hyperparameters",
      "and reliability.\n")
  invisible(x)
}

# Labels of the lower and upper interval columns at `level`, in the layout
# `stats::confint.default()` gives them ("2.5 %", "97.5 %", "5 %"), so an
# interval read by column name reads a tulpa fit as it reads an lm or glm fit.
#' @keywords internal
.interval_colnames <- function(level) {
  a <- (1 - level) / 2
  paste(format(100 * c(a, 1 - a), trim = TRUE, scientific = FALSE, digits = 3),
        "%")
}

#' Summarize and print a tulpa fit
#'
#' @description
#' `print()` shows a fit in a few lines: how it was produced (backend and
#' inference tier), the call, the observation count and the fixed-effect point
#' estimates. `summary()` returns the full report as a `summary.tulpa_fit`
#' object, which prints as a sectioned display and whose parts are read by
#' name; [coef()] on it returns the fixed-effect table.
#'
#' @details
#' The fixed-effect table reads the same posterior [coef()], [confint()] and
#' [vcov()] read. Sampler tiers report empirical quantiles; the Laplace tier
#' reports the Gaussian approximation, and so does any fit whose reported
#' posterior is a closed-form Gaussian (expectation propagation, the
#' multinomial Laplace fit), whose draws are then samples from that Gaussian
#' and are not what the summary reads.
#'
#' On a nested-Laplace fit the estimate and standard error are the
#' hyperparameter-grid-marginalized moments, and the bounds invert the Gaussian
#' mixture `sum_k w_k N(mu_kj, V_kjj)` that grid defines, rather than reading
#' `mu +/- z sigma` off the single Gaussian matching those moments. The table's
#' `interval_source` attribute records which read produced them
#' (`"mixture_cdf"`, `"gaussian_moment"`, `"skew_map_cell"`, or
#' `"skew_map_cell/mixture_cdf"` when the two are in play on different
#' coefficients) and `interval_declined` says why, whenever the mixture read
#' did not run. Its `retained_mass` attribute gives the share of the grid
#' weight whose cells retained a fixed-effect block: 1 on a complete grid, and
#' below 1 on one that dropped a positive-weight cell, whose report is then the
#' posterior conditional on the cells that remain.
#'
#' Where no per-cell block was retained the estimate falls back to the
#' grid-weighted average of the per-cell modes, restricted to the cells whose
#' inner solve reached a mode. A fit where none did reports `NA` with
#' `interval_declined = "not_converged"`, rather than the vector its Newton
#' started from as an estimate.
#'
#' With `control$skew_correct = TRUE` a coefficient whose inner-Laplace
#' `gamma_3` is in the band it is valid on reports Cornish-Fisher quantiles
#' instead, and the table's `skew_applied` attribute names which coefficients
#' took the correction. That correction is measured at the MAP cell, so it is
#' reported on its own and is not composed with the mixture read; a coefficient
#' it declines keeps the mixture read rather than falling back further.
#'
#' The reliability headline is read from [diagnostics()], so it answers the
#' question that applies to how the draws were produced: Rhat and effective
#' sample size for a chain, the approximation-reliability band (outer
#' Pareto-k, grid quadrature, inner Laplace, combined verdict) for i.i.d.
#' draws from a deterministic approximation, and nothing for a point summary.
#'
#' @param object A `tulpa_fit` object.
#' @param x A `tulpa_fit` object (`print.tulpa_fit()`) or a `summary.tulpa_fit`
#'   object (`print.summary.tulpa_fit()`).
#' @param level Credible-interval level of the fixed-effect table, a single
#'   number in `(0, 1)` (default 0.95).
#' @param digits Significant digits in the printed tables.
#' @param ... Ignored.
#' @return `print.tulpa_fit()` and `print.summary.tulpa_fit()` return their
#'   input invisibly.
#'
#'   `summary.tulpa_fit()` returns a list of class `summary.tulpa_fit`:
#'   \describe{
#'     \item{`call`, `formula`, `family`}{as the fit records them, `NULL` where
#'       it records none.}
#'     \item{`inference`}{how the fit was produced: a list of `backend`,
#'       `inference_tier`, `inference_mode` and `selection_reason` (why
#'       `mode = "auto"` chose that backend).}
#'     \item{`n_obs`, `n_draws`}{the observation count and the number of
#'       posterior draws the fixed-effect summaries read (`NULL` without
#'       draws).}
#'     \item{`level`}{the interval level of `coefficients`.}
#'     \item{`coefficients`}{data frame, one row per fixed effect named by the
#'       term: `estimate`, `std.error` and the lower / upper credible bounds,
#'       labelled as [confint.tulpa_fit()] labels them. Carries the
#'       `interval_source`, `interval_declined`, `retained_mass` and
#'       `skew_applied` attributes described in Details. Also returned by
#'       `coef()` on the summary.}
#'     \item{`random`}{the random-effect standard deviations as [VarCorr()]
#'       reports them, with their estimated / sampled / conditioned label;
#'       `NULL` on a fit with no random-effect terms.}
#'     \item{`hyperparameters`}{data frame of the integrated hyperparameters,
#'       one row each: `parameter`, `mean`, `sd`, `median` and the 2.5% /
#'       97.5% bounds `ci_lo` / `ci_hi`. On a nested-Laplace fit these are the
#'       outer-grid axes; on the random-effect covariance integrators the
#'       derived standard deviations and correlations. `NULL` where the fit
#'       integrated none.}
#'     \item{`sigma`}{the residual / dispersion scale a fit reports as one
#'       number, else `NULL`.}
#'     \item{`smooth_terms`}{the fit's `s(...)` term metadata, `NULL` without
#'       smoothers; [smooth_effects()] returns the fitted curves.}
#'     \item{`reliability`}{a list: `kind` (`"chain"`, `"iid"` or `"point"`,
#'       the draws provenance [diagnostics()] routes on); on a chain
#'       `rhat_max`, `ess_bulk_min` and `ess_tail_min` over the parameters;
#'       on i.i.d. draws `band`, the one-row headline [diagnostics()] attaches
#'       as its `summary` attribute (outer `pareto_k` and its band, grid
#'       quadrature ESS, inner-Laplace scores, `reliability`), and
#'       `moment_source`, which read the per-parameter moments came from;
#'       `verdict`, the whole-fit reading (`"converged"` / `"not converged"`
#'       on a chain that records its convergence check, the combined
#'       `reliability` verdict on i.i.d. draws, `NA` otherwise);
#'       `convergence`, the fit's own convergence record; and the
#'       backend-specific quality numbers `mean_accept` (Metropolis acceptance
#'       rate), `n_divergent` (divergent transitions) and `elbo` (the
#'       variational objective), each `NULL` where the backend has none.}
#'     \item{`axis_fields_dropped`}{the grid axes the fit's own resolved path
#'       could not read, one row per dropped field (block, type, field, path,
#'       integrates, reason); `NULL` whenever every supplied axis was used.
#'       [diagnostic_summary()] reads the same record in sentences.}
#'     \item{`prior`}{a list whose `beta` is the Gaussian fixed-effect prior the
#'       fit ran under, as `list(mean, sd)`: the engine default
#'       `prior_normal(0, 2.5)` whenever the caller supplied none, and `NULL`
#'       on the paths that express no Gaussian prior on the fixed effects.}
#'   }
#'
#'   `coef.summary.tulpa_fit()` returns the `coefficients` data frame.
#' @seealso [coef.tulpa_fit()], [confint.tulpa_fit()], [VarCorr()],
#'   [diagnostics()], [tulpa_outer_grid()]
#' @examples
#' set.seed(1)
#' df <- data.frame(x = rnorm(60))
#' df$y <- rpois(60, exp(0.5 + 0.3 * df$x))
#' fit <- tulpa(y ~ x, data = df, family = "poisson", mode = "laplace")
#' fit
#' s <- summary(fit)
#' s
#' coef(s)
#' s$inference$backend
#' @export
summary.tulpa_fit <- function(object, level = 0.95, ...) {
  .check_unit_interval(level, "level")
  tab <- .fit_fixed_table(object, level = level)
  coefs <- data.frame(
    estimate  = tab$estimate,
    std.error = tab$std.error,
    conf.low  = tab$conf.low,
    conf.high = tab$conf.high,
    row.names = tab$term, check.names = FALSE
  )
  names(coefs)[3:4] <- .interval_colnames(level)
  for (a in c("skew_applied", "interval_source", "interval_declined",
              "retained_mass")) {
    attr(coefs, a) <- attr(tab, a)
  }
  tulpa_fit_summary(object, coefs, level = level)
}

#' Build the summary of a tulpa fit around a coefficient table
#'
#' @description
#' The constructor [summary.tulpa_fit()] returns through: everything but the
#' fixed-effect table is read off the fit the same way for every model. A
#' model package whose fit stores its coefficients in its own layout (several
#' arms, no draws) computes that table and hands it here, so its `summary()`
#' is the same object, printed and read the same way.
#'
#' @param object A `tulpa_fit`.
#' @param coefficients Data frame, one row per coefficient (row names are the
#'   coefficient names), with columns `estimate`, `std.error` and the two
#'   interval bounds, in that order.
#' @param level Coverage of the interval columns.
#' @return A `summary.tulpa_fit` object, as described on [summary.tulpa_fit()].
#' @seealso [summary.tulpa_fit()]
#' @examples
#' set.seed(1)
#' df <- data.frame(x = rnorm(60))
#' df$y <- rpois(60, exp(0.5 + 0.3 * df$x))
#' fit <- tulpa(y ~ x, data = df, family = "poisson", mode = "laplace")
#' tab <- coef(summary(fit))
#' identical(coef(tulpa_fit_summary(fit, tab)), tab)
#' @export
tulpa_fit_summary <- function(object, coefficients, level = 0.95) {
  .check_unit_interval(level, "level")
  if (!is.data.frame(coefficients) || ncol(coefficients) < 4L) {
    stop("tulpa_fit_summary(): `coefficients` must be a data frame with ",
         "columns estimate, std.error and the two interval bounds.",
         call. = FALSE)
  }
  coefs <- coefficients
  vc <- tryCatch(VarCorr(object), error = function(e) NULL)
  fd <- .fixed_draws_mat(object)
  sig <- object$sigma

  structure(list(
    call      = object$call,
    formula   = object$formula,
    family    = object$family,
    inference = list(backend          = object$backend,
                     inference_tier   = object$inference_tier,
                     inference_mode   = object$inference_mode,
                     selection_reason = object$selection_reason),
    n_obs     = object$N %||% object$n_obs,
    n_draws   = if (is.null(fd)) NULL else nrow(fd),
    level     = level,
    coefficients    = coefs,
    random          = if (is.data.frame(vc) && nrow(vc)) vc else NULL,
    hyperparameters = .fit_hyper_table(object),
    sigma     = if (is.numeric(sig) && length(sig) == 1L) sig else NULL,
    smooth_terms    = if (length(object$smooth_terms)) object$smooth_terms,
    reliability     = .fit_reliability(object),
    axis_fields_dropped = .tulpa_axis_dropped(object),
    prior     = list(beta = object$beta_prior)
  ), class = "summary.tulpa_fit")
}


#' @rdname summary.tulpa_fit
#' @method coef summary.tulpa_fit
#' @export
coef.summary.tulpa_fit <- function(object, ...) object$coefficients


# The integrated hyperparameters as one table, whichever integrator produced
# them: the random-effect covariance integrators summarize their derived SDs
# and correlations in `$posterior`, the nested-Laplace tier its outer-grid
# axes in the `theta_*` moments. Both are read into the columns
# `.re_cov_derived_summary()` writes. NULL on a fit that integrated none.
#' @keywords internal
.fit_hyper_table <- function(object) {
  cols <- c("parameter", "mean", "sd", "median", "ci_lo", "ci_hi")
  post <- object$posterior
  if (is.data.frame(post) && all(c("parameter", "mean") %in% names(post))) {
    out <- post[, intersect(cols, names(post)), drop = FALSE]
    rownames(out) <- NULL
    return(out)
  }
  tm <- object$theta_mean
  if (!is.numeric(tm) || !length(tm)) return(NULL)
  k  <- length(tm)
  nm <- object$theta_names %||% names(tm)
  if (length(nm) != k) nm <- paste0("theta", seq_len(k))
  # A spatial lengthscale is reported in the coordinates' own units.
  ks <- .hyper_axis_data_scale(object, nm)
  axis <- function(v) {
    v <- as.numeric(v)
    if (length(v) == k) v * ks else rep(NA_real_, k)
  }
  out <- data.frame(parameter = nm, mean = as.numeric(tm) * ks,
                    sd = axis(object$theta_sd), median = axis(object$theta_median),
                    ci_lo = axis(object$theta_ci_lo), ci_hi = axis(object$theta_ci_hi),
                    row.names = NULL, stringsAsFactors = FALSE)
  # A free-covariance block's SDs, correlations and covariances, marginalized
  # per cell (`.logchol_grid_derived_summary()`), follow its grid axes.
  der <- object$hyper_derived
  if (is.data.frame(der) && nrow(der)) {
    out <- rbind(out, der[, cols, drop = FALSE])
    rownames(out) <- NULL
  }
  out$parameter <- .hyper_axis_labels(object, out$parameter)
  if (length(object$moment_existence)) {
    attr(out, "moment_existence") <- object$moment_existence
    attr(out, "log_moments") <- list(mean = object$theta_log_mean,
                                     sd = object$theta_log_sd)
  }
  out
}


# The reported label of each outer-grid axis. A multi-block fit names an axis
# `b<k>.<axis>` after its block's position, which is how the driver and every
# reader address it; a block that carries a name of its own (a scale of a
# multi-scale field, a component of a multi-scale temporal one, a column of an
# inline field) is reported as `<axis>[<name>]`, the label spatial_range() and
# temporal_corr() give the same axis.
#' @keywords internal
.hyper_axis_labels <- function(object, axes) {
  pref <- .axis_has_block(axes)
  if (!any(pref)) return(axes)
  pr <- object$prior
  blocks <- if (is.null(pr)) list() else if (!is.null(pr$type)) list(pr) else pr
  am <- .nested_axis_map(object, axes)
  out <- axes
  for (j in which(pref & !is.na(am$block))) {
    bn <- blocks[[am$block[j]]]$name
    if (is.character(bn) && length(bn) == 1L && nzchar(bn)) {
      out[j] <- paste0(am$bare[j], "[", bn, "]")
    }
  }
  out
}


# The reliability headline of a fit, read through `diagnostics()` so the
# question asked is the one its draws provenance answers. A fit diagnostics()
# cannot read reports its kind and the backend's own quality numbers only.
#' @keywords internal
.fit_reliability <- function(object) {
  kind <- .tulpa_draws_kind(object)
  if (is.na(kind)) kind <- "chain"
  d <- tryCatch(suppressMessages(.tulpa_diagnostics(object)),
                error = function(e) NULL)
  num_or_null <- function(v) if (is.numeric(v) && length(v)) v
  cv <- if (is.list(object$convergence)) object$convergence
  out <- list(kind = kind, verdict = NA_character_)

  if (kind == "chain" && is.data.frame(d) && nrow(d)) {
    out$rhat_max     <- .tulpa_diag_extreme(d$rhat, max)
    out$ess_bulk_min <- .tulpa_diag_extreme(d$ess_bulk, min)
    out$ess_tail_min <- .tulpa_diag_extreme(d$ess_tail, min)
  }
  if (kind == "iid" && is.data.frame(attr(d, "summary"))) {
    out$band <- attr(d, "summary")
    out$verdict <- as.character(out$band$reliability)
    if ("moment_source" %in% names(d) && nrow(d)) {
      out$moment_source <- unique(d$moment_source)
    }
  }
  if (!is.null(cv$ok) && !is.na(cv$ok)) {
    out$verdict <- if (isTRUE(cv$ok)) "converged" else "not converged"
  }
  out$convergence <- cv
  out$mean_accept <- num_or_null(object$mean_accept) %||%
    (if (is.numeric(object$accept_prob)) mean(object$accept_prob))
  out$n_divergent <- if (!is.null(object$divergent)) sum(object$divergent)
  out$elbo        <- num_or_null(object$elbo)
  out
}


#' @rdname summary.tulpa_fit
#' @method print summary.tulpa_fit
#' @export
print.summary.tulpa_fit <- function(x, digits = max(3L, getOption("digits") - 3L),
                                    ...) {
  inf <- x$inference
  cat(.fit_header(inf), "\n")
  .print_fit_call(x$call)
  if (!is.null(inf$inference_mode)) {
    cat("  inference mode:", inf$inference_mode, "\n")
  }
  if (!is.null(inf$selection_reason)) {
    cat("  selected because:", inf$selection_reason, "\n")
  }
  if (!is.null(x$family)) cat("  family:", as.character(x$family)[1L], "\n")
  if (!is.null(x$n_obs)) cat("  n_obs:", x$n_obs, "\n")
  if (!is.null(x$n_draws)) cat("  posterior draws:", x$n_draws, "\n")

  cat("\nFixed effects:\n")
  print(as.data.frame(x$coefficients), digits = digits)
  src <- attr(x$coefficients, "interval_source")
  if (!is.null(src)) cat("  interval read:", src, "\n")
  dec <- attr(x$coefficients, "interval_declined")
  if (!is.null(dec)) cat("  interval declined:", dec, "\n")

  if (!is.null(x$sigma)) cat("\nsigma:", format(x$sigma, digits = digits), "\n")

  if (!is.null(x$random)) {
    cat("\nRandom effects:\n")
    print(data.frame(term = x$random$term, coef = x$random$coef,
                     sd = x$random$sd, source = x$random$source,
                     row.names = NULL), digits = digits)
  }

  if (!is.null(x$hyperparameters)) {
    cat("\nHyperparameters:\n")
    print(x$hyperparameters, digits = digits, row.names = FALSE)
  }

  .print_smooth_section(x)

  bp <- x$prior$beta
  if (is.list(bp) && length(bp$mean) && length(bp$sd)) {
    show <- function(v) paste(format(unique(v), digits = digits), collapse = "/")
    cat("\nFixed-effect prior: normal(", show(bp$mean), ", ", show(bp$sd), ")\n",
        sep = "")
  }

  .print_reliability(x$reliability, digits)

  adl <- .tulpa_axis_dropped_line(x$axis_fields_dropped)
  if (!is.null(adl)) cat("\n", adl, "\n", sep = "")
  invisible(x)
}


# The reliability section of a printed summary: the headline that applies to
# the fit's draws provenance, then the backend's own quality numbers. A record
# with none of these prints no section at all.
#' @keywords internal
.print_reliability <- function(r, digits) {
  if (is.null(r)) return(invisible(NULL))
  fmt <- function(v) format(v, digits = digits)
  body <- character()
  if (identical(r$kind, "chain") && !is.null(r$rhat_max)) {
    body <- c(body, paste0("max Rhat ", fmt(r$rhat_max),
                           ", min bulk-ESS ", fmt(r$ess_bulk_min),
                           ", min tail-ESS ", fmt(r$ess_tail_min)))
  }
  b <- r$band
  if (is.data.frame(b) && nrow(b)) {
    # Each band quantity is printed only when the backend computed it, or
    # declined it with a stated reason: a fit with no outer grid and no
    # inner-skew layer (a fixed-effect Laplace driver) has none of the three,
    # and a line of NAs would read as a failed computation. A k-hat declined as
    # not applicable is one the fit's shape does not define, so it is omitted
    # rather than reported as missing.
    k_why <- b$pareto_k_declined
    if (identical(.k_decline_label_code(k_why[1L]), "not_applicable")) {
      k_why <- NULL
    }
    finite1 <- function(v) length(v) && is.finite(v[[1L]])
    reason1 <- function(v) if (length(v) && !is.na(v[[1L]])) as.character(v[[1L]])
    part <- function(label, value, shown, declined) {
      if (finite1(value)) return(paste(label, shown))
      why <- reason1(declined)
      if (!is.null(why)) paste0(label, " not computed (", why, ")")
    }
    parts <- c(
      part("outer pareto_k", b$pareto_k,
           paste0(fmt(b$pareto_k), " (", b$pareto_k_band, ")"),
           k_why),
      part("grid ESS", b$ess_grid,
           paste0(fmt(b$ess_grid), " of ", b$n_grid, " cells"), NULL),
      part("inner skew", b$inner_skew_max,
           paste0(fmt(b$inner_skew_max), " (", b$inner_skew_band, ")"),
           b$inner_skew_declined))
    if (length(parts)) body <- c(body, paste(parts, collapse = "; "))
  }
  if (length(r$moment_source)) {
    body <- c(body, paste("moments read from:",
                          paste(r$moment_source, collapse = ", ")))
  }
  if (identical(r$kind, "point")) {
    body <- c(body, "point summary: no posterior sample to diagnose")
  }
  if (!is.null(r$mean_accept)) {
    body <- c(body, paste("mean acceptance:", fmt(mean(r$mean_accept))))
  }
  if (!is.null(r$n_divergent)) {
    body <- c(body, paste("divergent transitions:", r$n_divergent))
  }
  if (length(r$elbo) == 1L) body <- c(body, paste("ELBO:", fmt(r$elbo)))
  if (!is.na(r$verdict)) body <- c(body, paste("verdict:", r$verdict))
  if (length(body)) {
    cat("\nReliability (", r$kind, " draws):\n", sep = "")
    cat(paste0("  ", body, "\n"), sep = "")
  }
  if (identical(r$verdict, "not converged") && is.list(r$convergence)) {
    cv <- r$convergence
    msg <- .approx_convergence_message(cv) %||% sprintf(paste0(
      "chain not converged (max Rhat %.2f, min bulk-ESS %.0f on %s);",
      "\n  these estimates are not yet the posterior. See check_diagnostics()."),
      cv$rhat_max, cv$ess_bulk_min, paste(cv$parameters, collapse = ", "))
    cat("\nWARNING: ", msg, "\n", sep = "")
  }
  invisible(NULL)
}

# The rows of a confint() matrix `ci` (the fixed effects) that `parm` asks
# for. Indices address the fixed effects; a name that is not a fixed effect
# is read off the posterior draws when the fit carries a column of that name
# (a sampler's hyperparameters, e.g. `log_sigma_re`), as the equal-tailed
# quantile interval the fixed effects of a sampler fit report. Anything else
# is an error naming what is available, not "subscript out of bounds".
#' @keywords internal
.confint_rows <- function(object, ci, parm, level) {
  if (is.numeric(parm)) {
    if (anyNA(parm) || any(parm != round(parm)) || any(parm < 1) ||
        any(parm > nrow(ci))) {
      stop("`parm` indices must be whole numbers in 1..", nrow(ci),
           " (the fixed effects); got ", .arg_repr(parm), ".", call. = FALSE)
    }
    return(ci[parm, , drop = FALSE])
  }
  if (!is.character(parm) || anyNA(parm)) {
    stop("`parm` must be a character vector of parameter names or a numeric ",
         "vector of fixed-effect indices.", call. = FALSE)
  }
  extra <- setdiff(parm, rownames(ci))
  if (length(extra)) {
    dm <- if (.reports_gaussian_posterior(object)) NULL else
      tryCatch(.tulpa_pooled_draws(object), error = function(e) NULL)
    have <- intersect(extra, colnames(dm))
    unknown <- setdiff(extra, have)
    if (length(unknown)) {
      stop("Unknown `parm`: ", paste(unknown, collapse = ", "),
           ". Available: the fixed effects (", paste(rownames(ci), collapse = ", "),
           ")", if (length(colnames(dm)))
             " and the columns of the fit's posterior draws" else "",
           ".", call. = FALSE)
    }
    a  <- (1 - level) / 2
    qx <- t(vapply(have, function(p) stats::quantile(dm[, p], c(a, 1 - a),
                                                     names = FALSE),
                   numeric(2)))
    dimnames(qx) <- list(have, colnames(ci))
    ci <- rbind(ci, qx)
  }
  ci[parm, , drop = FALSE]
}

#' Credible intervals for the fixed effects
#'
#' @param object A `tulpa_fit` object.
#' @param parm Parameter names or indices (default: all fixed effects).
#'   Indices address the fixed effects. A name that is not a fixed effect is
#'   read off the fit's posterior draws when they carry a column of that name
#'   (for example a sampler's `log_sigma_re`), as their equal-tailed quantile
#'   interval; any other name is an error.
#' @param level Interval level, a single number in `(0, 1)` (default 0.95).
#' @param ... Ignored.
#' @return Matrix with lower and upper columns, labelled as
#'   [stats::confint.default()] labels them (`"2.5 %"` and `"97.5 %"` at the
#'   default level). A nested-Laplace fit carries
#'   `interval_source` / `interval_declined` (which read produced the bounds --
#'   by default the grid's Gaussian-mixture CDF), `retained_mass` (the share of
#'   the grid weight the bounds are conditional on), and `skew_applied`, one
#'   logical per reported coefficient saying whether its bounds are the
#'   inner-Laplace skew-corrected quantiles or not. See [summary.tulpa_fit()].
#' @export
confint.tulpa_fit <- function(object, parm = NULL, level = 0.95, ...) {
  .check_unit_interval(level, "level")
  tab <- .fit_fixed_table(object, level = level)
  ci <- as.matrix(tab[, c("conf.low", "conf.high")])
  rownames(ci) <- tab$term
  colnames(ci) <- .interval_colnames(level)
  sa <- attr(tab, "skew_applied")
  if (!is.null(parm)) {
    ci <- .confint_rows(object, ci, parm, level)
    if (!is.null(sa)) sa <- stats::setNames(sa[rownames(ci)], rownames(ci))
  }
  attr(ci, "skew_applied")      <- sa
  attr(ci, "interval_source")   <- attr(tab, "interval_source")
  attr(ci, "interval_declined") <- attr(tab, "interval_declined")
  attr(ci, "retained_mass")     <- attr(tab, "retained_mass")
  ci
}

#' Variance-covariance matrix of the fixed effects
#'
#' @param object A `tulpa_fit` object.
#' @param ... Ignored.
#' @return Fixed-effect variance-covariance matrix (empirical for sampler tiers,
#'   `H_beta^-1` for the Laplace tier, the stated covariance on a fit whose
#'   reported posterior is a closed-form Gaussian). On a fit whose draws were
#'   sampled from a mixture it carries, the variances are that mixture's exact
#'   ones, as in `summary()`, and the correlations are the draws'.
#' @export
vcov.tulpa_fit <- function(object, ...) {
  fd  <- .summary_draws_mat(object)
  mom <- .nested_fixed_moments(object)
  if (!is.null(fd)) {
    V <- stats::cov(fd)
    # Draws sampled from a mixture the fit carries: the variances are the
    # mixture's own, the ones summary() reports, on the draws' correlations.
    ex <- .fit_exact_fixed_moments(object, ncol(fd))
    if (!is.null(ex)) {
      scale <- ex$sd / sqrt(diag(V))
      scale[!is.finite(scale)] <- 1
      V <- V * tcrossprod(scale)
    }
  } else if (!is.null(mom)) {
    p <- object$n_fixed %||% nrow(mom$cov)
    V <- mom$cov[seq_len(p), seq_len(p), drop = FALSE]
  } else if (.is_usable_cov(object$cov_marginal,
                            object$n_fixed %||% nrow(object$cov_marginal))) {
    p <- object$n_fixed %||% nrow(object$cov_marginal)
    V <- object$cov_marginal[seq_len(p), seq_len(p), drop = FALSE]
  } else if (!is.null(object$H_beta)) {
    p <- object$n_fixed %||% nrow(object$H_beta)
    V <- .spd_inverse(object$H_beta)[seq_len(p), seq_len(p), drop = FALSE]
  } else if (is.matrix(object$cov) && !anyNA(object$cov)) {
    p <- object$n_fixed %||% nrow(object$cov)
    V <- object$cov[seq_len(p), seq_len(p), drop = FALSE]
  } else {
    stop("No posterior draws, grid moments, H_beta, or cov available for vcov().",
         call. = FALSE)
  }
  nm <- (object$fixed_names %||% object$param_names)[seq_len(ncol(V))]
  if (!is.null(nm)) dimnames(V) <- list(nm, nm)
  V
}

#' The fit's log-scale goodness quantity
#'
#' What this returns depends on what the fit computed, and the returned object
#' names it in a `quantity` attribute:
#'
#' \describe{
#'   \item{`"log_posterior_mean"`}{a sampler fit: the mean over the draws of
#'     the log joint posterior density, prior included, in that backend's own
#'     parameterization: the unconstrained coordinates with their Jacobians
#'     for the ModelData samplers (`hmc`, `ess`, `sghmc`, `sgld`, `mclmc`,
#'     `smc`, `vi`), and the natural scale each quantity is sampled on for the
#'     RE-covariance and Polya-Gamma Gibbs samplers. Values are therefore
#'     comparable across fits of the same backend only. An `smc` fit reports
#'     this only when it estimated no evidence (see below).}
#'   \item{`"log_evidence"`}{a deterministic fit that estimated no
#'     hyperparameter from the data, or an `smc` fit: the log marginal
#'     probability of the data under the model as specified. A hyperparameter
#'     the fit integrated counts, and so does one the caller supplied (a `phi`, a `sigma_re`, an outer grid
#'     laid at one value), which is part of the model rather than an estimate. A
#'     Laplace fit of a model with nothing to integrate reports its log marginal
#'     likelihood here, which already is that quantity.}
#'   \item{`"log_marginal_likelihood"`}{a deterministic fit that estimated some
#'     hyperparameters by maximising over the same data (empirical Bayes, or
#'     `estimate_phi = TRUE`): the log marginal likelihood at those estimates.
#'     The `conditioned_on` attribute names them.}
#'   \item{`"log_likelihood"`}{a fit that maximised over every parameter it
#'     reports, with the random effects integrated out ([agq_fit()]): the
#'     maximised log-likelihood, with `df` the number of maximised parameters.}
#' }
#'
#' On a nested-Laplace fit the value is the log evidence of its outer grid,
#' `log sum_k exp(log_marginal_k + log_cell_k)`, where `log_marginal` already
#' carries each axis's hyperprior density on its integration coordinate and
#' `log_cell_k` is the cell's absolute volume there. Every default outer axis
#' carries a proper prior (a PC prior on each scale and range, a uniform on each
#' bounded axis), so the value is the evidence under that prior and does not move
#' with where the nodes were laid or how many there are, provided the grid
#' covers the posterior. A fit carrying an axis with no proper prior (a flat
#' random-effect covariance prior, a dispersion whose family has no PC prior yet,
#' an axis on a block that does not carry its coordinates) reports `NA` with
#' `declined = "improper_hyperprior"` and names the axes in a `declined_axes`
#' attribute. A central-composite (CCD) design carries no cell volume. On the
#' random-effect covariance integrator ([tulpa_re_cov_nested()], the `tulpa()`
#' random-slope door) each CCD node's weight is calibrated against the Gaussian
#' the design was laid on, which makes the evidence exact when the ratio of the
#' hyperparameter posterior to that Gaussian is a cubic in the whitened
#' coordinates; the other nested doors report `NA` on a CCD design with a
#' `declined` attribute.
#'
#' An `smc` fit (`mode = "smc"`) estimates the evidence directly: its
#' tempered path runs from a normalized reference to the posterior, and the
#' sum over tempering steps of the log mean incremental weight, plus the
#' normalizing constants of the prior and likelihood it tempered, is
#' `log p(y)`. The Monte Carlo standard error rides along as an `mc_se`
#' attribute: the square root of the sum over steps of `1 / ESS_t - 1 / N`,
#' the variance of each step's log mean weight over `N` independent particles
#' (Chopin 2004). Correlation the mutations leave between particles is not in
#' it, which is why the sampler moves its population after every tempering
#' step until each coordinate has decorrelated from where the step started
#' (Buchholz, Chopin and Jacob 2021); a run capped below that
#' (`control$smc_max_moves`) can sit low by more than the SE reports. Every
#' latent block the sampler fits carries its prior's normalizing constant
#' (areal, temporal, continuous and multi-scale GP, HSGP, varying-coefficient
#' and multi-scale temporal fields included). The fit reports no evidence, and
#' `logLik()` falls back to `"log_posterior_mean"`, when the prior has no
#' normalizing constant because it is improper (an acyclic RW2, or an RW1 /
#' RW2 over several groups, whose group contrasts are left free), when a
#' restricted (RSR) field is evaluated at its projection, or when the
#' likelihood is not a built-in family's; the fit's `log_evidence_declined`
#' names which.
#'
#' A sampler fit whose producer kept no per-draw log posterior reports `NA`
#' with `quantity = "log_posterior_mean"` and
#' `declined = "no_log_posterior_recorded"`. The Polya-Gamma Gibbs routes that
#' recentre a proper field every sweep (the NNGP and multiscale-GP fields, and
#' the negative-binomial kernel's iid random-effect block) leave no written
#' density invariant and record none; a fit carrying neither draws
#' nor a log marginal declines with `"no_goodness_quantity_recorded"`. A value
#' of `NA` always carries a `declined` attribute.
#'
#' Values with a different `quantity` or `conditioned_on` are not on one scale,
#' and `compare_models(criterion = "loglik")` refuses such a set. Only a
#' `"log_likelihood"` is what AIC and BIC penalise, so [AIC.tulpa_fit()] and
#' [BIC.tulpa_fit()] refuse every other quantity; compare those fits by their
#' evidence, or by `compare_models(criterion = "waic")` / `"loo"`, which score
#' the pointwise predictive density.
#'
#' @param object A `tulpa_fit` object.
#' @param ... Ignored.
#' @return A `logLik` object with `quantity` and `conditioned_on` attributes,
#'   a `declined` attribute naming the reason when no value could be read, and
#'   an `mc_se` attribute on a Monte Carlo evidence.
#' @export
logLik.tulpa_fit <- function(object, ...) {
  declined <- NA_character_
  recorded <- !is.null(object$log_evidence) ||
              !is.null(object$log_evidence_declined)
  # An evidence the producer estimated is the fit's goodness quantity even when
  # it also kept per-draw log posteriors (an SMC fit carries both).
  evidence <- is.numeric(object$log_evidence) &&
              length(object$log_evidence) == 1L &&
              is.finite(object$log_evidence)
  ll <- if (evidence) {
    as.numeric(object$log_evidence)
  } else if (!is.null(object$log_prob)) {
    mean(object$log_prob, na.rm = TRUE)
  } else if (recorded) {
    # An outer integration its producer recorded, under the measure and the
    # hyperprior its weights took (`.nl_outer_log_evidence()`).
    v <- as.numeric(object$log_evidence %||% NA_real_)[1L]
    if (!is.finite(v)) {
      declined <- as.character(object$log_evidence_declined %||% NA_character_)[1L]
      if (is.na(declined)) declined <- .loglik_decline("no_finite_cell")
      v <- NA_real_
    }
    v
  } else if (length(object$log_marginal) == 1L) {
    as.numeric(object$log_marginal)
  } else if (length(object$log_marginal) > 1L) {
    # A per-cell vector with no record of the measure its weights took. The
    # cells' prior masses are part of the evidence, so a sum over the vector
    # alone is not one.
    declined <- .loglik_decline("outer_measure_not_recorded")
    NA_real_
  } else if (.has_draws(object)) {
    # A sampler whose producer kept no per-draw log posterior: the quantity a
    # draw-based fit reports cannot be formed from the draws alone.
    declined <- .loglik_decline("no_log_posterior_recorded")
    NA_real_
  } else {
    declined <- .loglik_decline("no_goodness_quantity_recorded")
    NA_real_
  }

  estimated <- .fit_estimated_hyperparameters(object)
  quantity <- if (!evidence &&
                  (!is.null(object$log_prob) ||
                   (!recorded && is.null(object$log_marginal) &&
                    .has_draws(object)))) {
    "log_posterior_mean"
  } else if (!recorded && is.null(object$log_marginal)) {
    NA_character_
  } else if ((object$backend %||% "") %in% .ML_BACKENDS) {
    "log_likelihood"
  } else if (length(estimated)) {
    "log_marginal_likelihood"
  } else {
    "log_evidence"
  }

  # Free-parameter count, from the first source the fit actually carries. NOT a
  # `%||%` chain over `length()` calls: `length(NULL)` is 0, not NULL, so such a
  # chain stops at the first ABSENT candidate and every later fallback is
  # unreachable. Take the first candidate that resolves to a positive count. A
  # maximised log-likelihood counts every maximised parameter, which is its
  # `n_params`.
  df_candidates <- c(if (identical(quantity, "log_likelihood")) object$n_params,
                     object$n_fixed, length(object$mode), length(object$means))
  df_candidates <- df_candidates[is.finite(df_candidates) & df_candidates > 0]
  attr(ll, "df")   <- if (length(df_candidates)) as.integer(df_candidates[1L]) else 0L
  attr(ll, "nobs") <- object$N %||% NA_integer_
  attr(ll, "quantity") <- quantity
  attr(ll, "conditioned_on") <- if (identical(quantity, "log_marginal_likelihood"))
                                  estimated else character(0)
  if (evidence && is.numeric(object$log_evidence_se) &&
      length(object$log_evidence_se) == 1L &&
      is.finite(object$log_evidence_se)) {
    attr(ll, "mc_se") <- as.numeric(object$log_evidence_se)
  }
  if (!is.na(declined)) attr(ll, "declined") <- declined
  if (!is.na(declined) && length(object$log_evidence_declined_axes)) {
    attr(ll, "declined_axes") <- object$log_evidence_declined_axes
  }
  class(ll) <- "logLik"
  ll
}

# Backends whose log_marginal is maximised over every parameter they report,
# the random effects integrated out.
.ML_BACKENDS <- c("agq")

# Why logLik() reports no value, where the reason is logLik()'s own rather than
# one the producer recorded in `log_evidence_declined`.
.LOGLIK_DECLINE_REASONS <- c(
  # An outer integration was recorded but no cell produced a finite value.
  "no_finite_cell",
  # A per-cell log-marginal vector with no record of the cells' measure.
  "outer_measure_not_recorded",
  # A draw-based fit whose producer kept no per-draw log posterior.
  "no_log_posterior_recorded",
  # A fit carrying neither draws nor any log marginal.
  "no_goodness_quantity_recorded"
)

.loglik_decline <- function(reason) {
  stopifnot(reason %in% .LOGLIK_DECLINE_REASONS)
  reason
}

# The hyperparameters a deterministic fit estimated by maximising over the same
# data, which makes its log marginal likelihood conditional on those estimates
# rather than an evidence. A value the fit integrated, or one the caller
# supplied, is part of the model and is not listed.
#' @keywords internal
.fit_estimated_hyperparameters <- function(object) {
  out <- character(0)
  if (identical(object$backend, "eb")) out <- c(out, "re_covariance")
  if (isTRUE(object$phi_estimated)) out <- c(out, "phi")
  out
}

#' Information criteria on a tulpa fit
#'
#' AIC and BIC penalise a maximised log-likelihood. [logLik.tulpa_fit()] reports
#' one only for a fit that maximised over every parameter it reports
#' (`quantity = "log_likelihood"`, as [agq_fit()] does); a mean log posterior, a
#' log evidence and a conditional log marginal likelihood are not, and both
#' criteria refuse them rather than return a number. Compare those fits by
#' their evidence, or by `compare_models(criterion = "waic")` / `"loo"`.
#'
#' @param object A `tulpa_fit` object.
#' @param ... Further fits.
#' @param k Penalty per parameter.
#' @return As [stats::AIC()] / [stats::BIC()] for maximised log-likelihoods;
#'   errors otherwise.
#' @importFrom stats AIC BIC
#' @export
AIC.tulpa_fit <- function(object, ..., k = 2) {
  .check_information_criterion(list(object, ...), "AIC")
  NextMethod()
}

#' @rdname AIC.tulpa_fit
#' @export
BIC.tulpa_fit <- function(object, ...) {
  .check_information_criterion(list(object, ...), "BIC")
  NextMethod()
}

.check_information_criterion <- function(fits, what) {
  for (f in fits) {
    if (!inherits(f, "tulpa_fit")) next
    ll <- logLik(f)
    q  <- attr(ll, "quantity") %||% NA_character_
    if (!identical(q, "log_likelihood")) {
      reads <- if (is.na(q)) {
        sprintf("reports no quantity (declined: %s)",
                attr(ll, "declined") %||% "unrecorded")
      } else {
        paste("is a", gsub("_", " ", q))
      }
      stop(sprintf(paste0(
        "%s() needs a maximised log-likelihood; logLik() on this fit %s. ",
        "Compare fits by their evidence, or by compare_models(criterion = ",
        "\"waic\") / \"loo\"."), what, reads), call. = FALSE)
    }
  }
  invisible(NULL)
}

# The tidy / glance generics come from `generics` (the shared broom-ecosystem
# home), re-exported here -- defining our own would mask broom's when both are
# attached.

#' @importFrom generics tidy
#' @export
generics::tidy

#' @importFrom generics glance
#' @export
generics::glance

#' Tidy fixed-effect table (broom-compatible)
#'
#' @param x A `tulpa_fit` object.
#' @param conf.level Interval level (default 0.95).
#' @param ... Ignored.
#' @return Data frame: term, estimate, std.error, conf.low, conf.high.
#' @examples
#' \donttest{
#' set.seed(1)
#' df <- data.frame(x = rnorm(100), g = factor(rep(1:10, 10)))
#' df$y <- rpois(100, exp(0.3 * df$x))
#' fit <- tulpa(y ~ x + (1 | g), data = df, family = "poisson")
#' tidy(fit)
#' }
#' @export
tidy.tulpa_fit <- function(x, conf.level = 0.95, ...) {
  .check_unit_interval(conf.level, "conf.level")
  .fit_fixed_table(x, level = conf.level)
}

#' Model-level summary statistics (broom-compatible)
#'
#' @param x A `tulpa_fit` object.
#' @param ... Ignored.
#' @return Single-row data frame.
#' @examples
#' \donttest{
#' set.seed(1)
#' df <- data.frame(x = rnorm(100))
#' df$y <- rpois(100, exp(0.3 * df$x))
#' fit <- tulpa(y ~ x, data = df, family = "poisson")
#' glance(fit)
#' }
#' @export
glance.tulpa_fit <- function(x, ...) {
  data.frame(
    n_fixed     = x$n_fixed %||% NA_integer_,
    # The draws the fit holds, pooled over chains: a multi-chain sampler's
    # `$n_samples` is its per-chain count.
    n_samples   = if (!is.null(.fit_draws(x))) .tulpa_draw_count(x)
                  else x$n_samples %||% NROW(.fixed_draws_mat(x)),
    logLik      = as.numeric(logLik(x)),
    n_divergent = if (!is.null(x$divergent)) sum(x$divergent) else NA_integer_,
    mean_accept = mean(x$mean_accept %||% x$accept_prob %||% NA_real_),
    # A nested fit's $converged is per outer grid cell. The row reports one
    # flag: whether every cell carrying posterior weight reached its mode. A
    # cell the weights dropped does not enter the posterior.
    converged   = all(.nested_weighted_converged(x) %||% NA),
    stringsAsFactors = FALSE
  )
}

#' Random-effect summaries
#'
#' @details
#' What each backend reports for a group effect follows what it computes:
#' \itemize{
#'   \item Sampler tier and the RE-covariance Gibbs debias
#'     ([tulpa_re_cov_gibbs()], reached by `tulpa(..., control =
#'     list(re_cov = "gibbs"))`) draw the random effects jointly with everything
#'     else, so `estimate` / `sd` / bounds are the empirical posterior summaries.
#'   \item The RE-covariance integrator ([tulpa_re_cov_nested()]) carries a
#'     Gaussian per-group posterior at each `Sigma` node; the reported summaries
#'     are the exact moments and quantiles of the weighted mixture of those, so
#'     they carry both the within-node curvature and the `Sigma` uncertainty.
#'     A group effect the subspace debias selected
#'     (`control$subspace_debias`) is moved by the Metropolis sampler at every
#'     node instead, and is reported from those draws.
#'   \item The Laplace tier (`mode = "laplace"`) reports the Laplace Gaussian of
#'     each group effect given the conditioned `sigma_re`: the mode, the
#'     marginal SD from the diagonal of the inverse joint Hessian (the fixed
#'     effects and the other groups integrated out), and the Gaussian bounds.
#'     The interval holds `sigma_re` fixed, so it omits the scale's uncertainty.
#'     A fit that keeps no such curvature reports the mode with `NA` spread.
#' }
#' The `source` column says per row which of these produced it: `"sampled"` for
#' a posterior draw summary, `"mixture"` for the node mixture, `"laplace"` for
#' the Laplace Gaussian at a conditioned scale, `"mode"` for a conditional mode
#' without spread.
#' A fit whose backend never forms a per-group posterior at all (the adaptive
#' Gauss-Hermite inner marginal integrates each group out by quadrature) errors
#' with that reason rather than returning an empty table, which would be
#' indistinguishable from a model with no random effects. A model that genuinely
#' has none returns a zero-row data frame.
#'
#' @param object A `tulpa_fit` object.
#' @param ... Ignored.
#' @return Data frame with one row per random-effect coefficient: `term` (the
#'   group level, and the coefficient for a random slope), `estimate`, `sd`,
#'   the 2.5% / 97.5% bounds `conf.low` / `conf.high`, and `source` (which
#'   construction the row came from). `sd` and the bounds are `NA` on a backend
#'   that reports a point per group (see Details).
#' @seealso [field_effects()] for a spatial field, [smooth_effects()] for an
#'   `s(x)` term.
#' @examples
#' \donttest{
#' set.seed(1)
#' df <- data.frame(x = rnorm(100), g = factor(rep(1:10, 10)))
#' df$y <- rpois(100, exp(0.3 * df$x))
#' fit <- tulpa(y ~ x + (1 | g), data = df, family = "poisson")
#' ranef(fit)
#' }
#' @export
ranef <- function(object, ...) UseMethod("ranef")

# Random-effect coefficient names implied by a fit's `re_layout` -- one per
# (term, level, coef), matching the order the RE block is stored in: `g[level]`
# for an intercept, `g.slope[level]` for a slope. The single source for the
# labels ranef() attaches, independent of the sampler's full param_names.
#' @keywords internal
.re_names_from_layout <- function(layout) {
  unlist(lapply(layout, function(rt) {
    gv <- rt$group_var; levs <- rt$levels
    cls <- rt$coef_labels %||% "(Intercept)"
    unlist(lapply(levs, function(lev)
      vapply(cls, function(cl)
        if (identical(cl, "(Intercept)")) sprintf("%s[%s]", gv, lev)
        else sprintf("%s.%s[%s]", gv, cl, lev),
        character(1))))
  }), use.names = FALSE) %||% character(0)
}

# Empirical per-coefficient summary of a draw matrix: the estimate / sd /
# bounds block of a ranef table, one row per column of `draws`. The single
# definition every branch that HAS draws reports through, so the sampler tier,
# the RE-covariance Gibbs debias and the per-coordinate overlay below cannot
# summarize the same kind of material three different ways.
#' @keywords internal
.ranef_empirical <- function(draws) {
  data.frame(
    estimate  = colMeans(draws),
    sd        = apply(draws, 2L, stats::sd),
    conf.low  = apply(draws, 2L, stats::quantile, 0.025),
    conf.high = apply(draws, 2L, stats::quantile, 0.975),
    row.names = NULL, stringsAsFactors = FALSE
  )
}

# Overlay the random effects the subspace debias sampled onto a
# Gaussian-mixture per-group table.
#
# A coordinate the selector pulled into S is moved by the Metropolis sampler at
# every integration node, and `tulpa_re_cov_nested()` recombines it on the node
# mixture the fixed-effect draws use (`re_debias_draws`, one column per
# selected coordinate, `re_debias_idx` its row in this table). Those rows are
# summarized empirically -- through `.ranef_empirical()`, the same routine the
# Gibbs branch reports `fit$re` with -- and every other row keeps the Gaussian
# mixture. `source` records which of the two produced each row, so the table
# never leaves the caller to infer that two constructions were interleaved.
#' @keywords internal
.ranef_overlay_sampled <- function(tab, object) {
  D <- object$re_debias_draws
  j <- object$re_debias_idx
  if (!is.matrix(D) || is.null(j) || length(j) != ncol(D) || !nrow(D)) {
    return(tab)
  }
  j <- as.integer(j)
  keep <- which(is.finite(j) & j >= 1L & j <= nrow(tab))
  if (!length(keep)) return(tab)
  emp <- .ranef_empirical(D[, keep, drop = FALSE])
  rows <- j[keep]
  for (cl in c("estimate", "sd", "conf.low", "conf.high")) {
    tab[[cl]][rows] <- emp[[cl]]
  }
  tab$source[rows] <- "sampled"
  tab
}

# The random effects of a fit made through tulpa_nested_laplace_joint()
# directly (`.joint_direct_re_map()`): the per-cell Gaussian of each effect
# (`.joint_re_cells()`) mixed over the outer weights -- exact moments and
# CDF-inverted quantiles; the spread is NA where the fit kept no per-cell
# precision (`control$store_Q = FALSE`).
#' @keywords internal
.ranef_joint_direct <- function(object) {
  map <- .joint_direct_re_map(object)
  rc <- .joint_re_cells(object, map)
  if (is.null(rc)) return(data.frame())
  .grid_marginal_table(rc$mean, rc$var, object$weights, term = map$names)
}

# Random effects and linear predictors are both marginals of the cell mixture.
.grid_marginal_table <- function(mu, variance, weights, term = NULL,
                                 probs = c(0.025, 0.975)) {
  w <- as.numeric(weights)
  keep <- is.finite(w) & w > 0 & is.finite(rowSums(mu))
  if (is.matrix(variance)) keep <- keep & is.finite(rowSums(variance))
  if (!any(keep)) stop("No finite grid cell has positive weight.", call. = FALSE)
  var <- if (is.matrix(variance)) pmax(variance[keep, , drop = FALSE], 0)
  mx <- .nl_gauss_mixture_summary(mu[keep, , drop = FALSE], var,
                                  w[keep] / sum(w[keep]),
                                  probs = probs)
  out <- data.frame(estimate = mx$mean, sd = mx$sd,
                    conf.low = mx$quantiles[, 1L], conf.high = mx$quantiles[, 2L],
                    source = if (is.null(var)) "mode" else "mixture",
                    row.names = NULL, stringsAsFactors = FALSE)
  if (is.null(term)) out else data.frame(term = term, out, row.names = NULL)
}

#' @rdname ranef
#' @export
ranef.tulpa_fit <- function(object, ...) {
  # A backend that fits random-effect terms without ever forming their per-group
  # posterior says so, with its reason. The model HAS random effects, so an empty
  # table would be indistinguishable from one that does not -- the reason is the
  # useful answer and it names the fits that do report them.
  if (is.character(object$ranef_unavailable)) {
    stop("ranef(): this fit carries no per-group random effects -- ",
         object$ranef_unavailable, call. = FALSE)
  }
  if (inherits(object, "tulpa_nested_laplace_joint") && is.null(object$formula)) {
    return(.ranef_joint_direct(object))
  }
  layout <- object$re_layout
  n_fixed <- object$n_fixed %||% 0L
  if (is.null(layout) || length(layout) == 0L) return(data.frame())

  # Nice RE labels from the layout (not the sampler's full param_names, which
  # also carries the latent field and variance-component hyperparameters).
  re_names <- .re_names_from_layout(layout)

  re <- .re_coef_draws(object)
  if (!is.null(re)) {
    if (!length(.re_col_idx(colnames(re))) &&
        ncol(re) != length(re_names)) {
      # No `re[`-named columns and the tail width does not match the RE layout:
      # this is the field / hyperparameter latent tail, not identifiable random
      # effects. Do not emit it mislabeled as ranef. (An unnamed matrix whose
      # width DOES match the layout -- e.g. a Gibbs fit's `$re` -- falls through
      # and is used as-is.)
      return(data.frame())
    }
    nm <- if (length(re_names) == ncol(re)) re_names else colnames(re) %||%
      seq_len(ncol(re))
    return(data.frame(
      term = nm,
      .ranef_empirical(re),
      source = "sampled",
      row.names = NULL, stringsAsFactors = FALSE
    ))
  }

  # RE-covariance integrator (tulpa_re_cov_nested): each integration node carries
  # a Gaussian per-group posterior -- the conditional mean in `re_nodes` and its
  # marginal variance in `re_var_nodes` -- and the node weights summarize the
  # Sigma posterior. The marginal per-group posterior is that weighted mixture, so
  # mean / SD are its exact moments and the interval inverts its CDF (rather than
  # a normal approximation around the mean, which a mixture over a skewed Sigma
  # posterior is not). A node set without usable variances reports the mixture
  # mean with NA spread, never the between-node spread alone.
  if (is.matrix(object$re_nodes) && !is.null(object$weights) &&
      ncol(object$re_nodes) == length(re_names)) {
    mx <- .nl_gauss_mixture_summary(object$re_nodes, object$re_var_nodes,
                                    object$weights, probs = c(0.025, 0.975))
    if (!is.null(mx)) {
      return(.ranef_overlay_sampled(data.frame(
        term = re_names, estimate = mx$mean, sd = mx$sd,
        conf.low = mx$quantiles[, 1L], conf.high = mx$quantiles[, 2L],
        source = "mixture",
        row.names = NULL, stringsAsFactors = FALSE
      ), object))
    }
  }

  # Nested-Laplace fit: the BLUPs are the RE tail of each grid cell's latent
  # centre (`.nested_grid_latent_means()`), grid-marginalized against the outer
  # weights. Only emit when the tail width
  # after the fixed block matches the RE layout exactly (else the tail is a latent
  # field, not identifiable random effects -- same guard as the sampler branch).
  # SE is left NA: the between-grid spread alone understates the posterior SD (it
  # omits within-cell curvature), matching how the fixed table refuses a
  # misleadingly small between-grid-only SE.
  if (is.matrix(object$modes) && !is.null(object$weights)) {
    p      <- object$n_fixed %||% 0L
    M      <- object$modes
    n_tail <- ncol(M) - p
    # RE terms carried as `iid` latent blocks share the latent vector with
    # the field / smoother blocks, so the tail after the fixed block is wider than
    # the RE layout and the exact-width guard below cannot fire. The RE blocks are
    # appended LAST, which is what makes them addressable without knowing any
    # other block's width: their coefficients are the final `length(re_names)`
    # columns. SE stays NA for the same reason as the branch below -- the
    # between-grid spread omits the within-cell curvature.
    # The fit retains each cell's random effects as a loading of its latent
    # Gaussian (`grid_re_mean` / `grid_re_var`, `.nl_re_field_load()`): the
    # non-centred coordinate times the cell's sigma, with its conditional
    # variance. Mixed over the outer weights, that is the per-group posterior.
    mu_re <- object$grid_re_mean
    if (!is.null(object$re_block_index) && is.matrix(mu_re) &&
        ncol(mu_re) == length(re_names)) {
      return(.grid_marginal_table(mu_re, object$grid_re_var, object$weights,
                                  term = re_names))
    }
    if (!is.null(object$re_block_index) && n_tail > length(re_names)) {
      .accessor_unavailable("ranef", object,
        "the per-cell random effects (the fit retained no grid_re_mean)")
    }
    if (n_tail > 0L && n_tail == length(re_names)) {
      w   <- object$weights / sum(object$weights)
      C   <- .nested_grid_latent_means(object)
      est <- as.numeric(crossprod(w, C[, (p + 1L):ncol(C), drop = FALSE]))
      return(data.frame(
        term = re_names, estimate = est,
        sd = NA_real_, conf.low = NA_real_, conf.high = NA_real_,
        source = "mode",
        row.names = NULL, stringsAsFactors = FALSE
      ))
    }
    return(data.frame())
  }

  if (!is.null(object$mode) && length(object$mode) > n_fixed) {
    blups <- object$mode[(n_fixed + 1L):length(object$mode)]
    nm <- if (length(re_names) == length(blups)) re_names
          else re_names[seq_len(length(blups))]
    # Per-(term, group) blocks of the inverse joint Hessian, term-major then
    # group, coefficient within group: the order of the mode's latent tail.
    cb <- object$cov_blocks
    v <- if (is.list(cb) && length(cb) &&
             all(vapply(cb, is.matrix, logical(1)))) {
      unlist(lapply(cb, diag), use.names = FALSE)
    }
    if (length(v) == length(blups) && all(is.finite(v)) && all(v >= 0)) {
      s <- sqrt(v)
      z <- stats::qnorm(0.975)
      return(data.frame(
        term = nm, estimate = blups, sd = s,
        conf.low = blups - z * s, conf.high = blups + z * s,
        source = "laplace",
        row.names = NULL, stringsAsFactors = FALSE
      ))
    }
    return(data.frame(
      term = nm, estimate = blups,
      sd = NA_real_, conf.low = NA_real_, conf.high = NA_real_,
      source = "mode",
      row.names = NULL, stringsAsFactors = FALSE
    ))
  }
  data.frame()
}

#' Plot fixed-effect posteriors
#'
#' @param x A `tulpa_fit` object.
#' @param type One of `"density"`, `"trace"`, `"pairs"`, `"smooth"`. The Laplace
#'   tier has no draws, so it always shows the Gaussian densities of the fixed
#'   effects. `"smooth"` draws the fitted curve of each `s(...)` term and
#'   requires a fit carrying one.
#' @param term For `type = "smooth"`, which smoother to draw: index or covariate
#'   name. `NULL` (default) draws every one. Ignored by the other types.
#' @param ... Passed to plotting functions.
#' @return The input `x`, returned invisibly. Called for the side effect of
#'   producing base-graphics plots of the fixed-effect posteriors.
#' @export
plot.tulpa_fit <- function(x, type = c("density", "trace", "pairs", "smooth"),
                           term = NULL, ...) {
  type <- match.arg(type)
  if (type == "smooth") return(.plot_smooths(x, term = term, ...))

  if (!.has_draws(x)) {
    tab <- .fit_fixed_table(x)
    np <- nrow(tab)
    old_par <- graphics::par(mfrow = c(min(np, 4), 1), mar = c(4, 4, 1, 1))
    on.exit(graphics::par(old_par))
    for (j in seq_len(min(np, 4))) {
      m <- tab$estimate[j]; s <- tab$std.error[j]
      xs <- seq(m - 4 * s, m + 4 * s, length.out = 200)
      plot(xs, stats::dnorm(xs, m, s), type = "l", xlab = tab$term[j], ylab = "density")
      graphics::abline(v = m, col = "red", lty = 2)
    }
    return(invisible(x))
  }

  sub <- .fixed_draws_mat(x)
  p <- min(ncol(sub), 4L)
  sub <- sub[, seq_len(p), drop = FALSE]
  nms <- (x$fixed_names %||% x$param_names %||% colnames(sub))[seq_len(p)]

  if (type == "trace") {
    old_par <- graphics::par(mfrow = c(min(p, 4), 1), mar = c(2, 4, 1, 1))
    on.exit(graphics::par(old_par))
    for (j in seq_len(min(p, 4))) {
      plot(sub[, j], type = "l", ylab = nms[j], xlab = "")
    }
  } else if (type == "density") {
    old_par <- graphics::par(mfrow = c(min(p, 4), 1), mar = c(4, 4, 1, 1))
    on.exit(graphics::par(old_par))
    for (j in seq_len(min(p, 4))) {
      d <- stats::density(sub[, j]); plot(d, main = "", xlab = nms[j])
      graphics::abline(v = mean(sub[, j]), col = "red", lty = 2)
    }
  } else if (type == "pairs" && p > 1) {
    graphics::pairs(sub, labels = nms, pch = ".", col = grDevices::rgb(0, 0, 0, 0.2))
  }
  invisible(x)
}


# Older fits did not store prediction terms. Rebuild them only from training
# data that reproduce the saved design and offset; a named data frame may
# have been edited since fitting.
.legacy_fixed_spec <- function(object, formula) {
  data_arg <- object$call$data
  data <- if (is.data.frame(data_arg)) data_arg else if (is.name(data_arg)) {
    get0(as.character(data_arg), environment(formula), inherits = TRUE)
  }
  if (is.data.frame(data) && is.matrix(object$model_matrix)) {
    spec <- tryCatch({
      mf <- stats::model.frame(formula, data, na.action = stats::na.pass)
      X <- stats::model.matrix(stats::terms(mf), mf)
      old <- object$model_matrix
      cols <- colnames(old)
      if (length(cols) && all(cols %in% colnames(X)) &&
          identical(dim(old), c(nrow(X), length(cols))) &&
          identical(as.numeric(X[, cols, drop = FALSE]), as.numeric(old)) &&
          identical(rep_len(as.numeric(stats::model.offset(mf) %||% 0), nrow(X)),
                    rep_len(as.numeric(object$offset %||% 0), nrow(X)))) {
        .design_spec(mf, X)
      }
    }, error = function(e) NULL)
    if (!is.null(spec)) return(spec)
  }
  if (any(all.names(formula[[length(formula)]]) %in% c("scale", "poly", "bs", "ns"))) {
    stop("This fit has no saved prediction basis and its training design could ",
         "not be recovered. Refit the model before predicting at new data.", call. = FALSE)
  }
  NULL
}

# Rebuild the fixed-effect design matrix for `newdata` from the fit's formula,
# matching how tulpa_build_model_data() built it (model.matrix on the parsed
# fixed-effects formula, response dropped).
#' @keywords internal
.tulpa_fixed_design <- function(object, newdata) {
  spec <- object$design_spec
  if (is.null(spec)) {
    formula <- tulpa_parse_formula(object$formula)$fixed_formula
    spec <- .legacy_fixed_spec(object, formula)
    tt <- spec$terms %||% stats::delete.response(stats::terms(formula))
  } else {
    tt <- spec$terms
  }
  mf <- stats::model.frame(tt, data = newdata, na.action = stats::na.pass,
                           xlev = spec$xlevels)
  X  <- stats::model.matrix(tt, mf, contrasts.arg = spec$contrasts)
  attr(X, "offset") <- stats::model.offset(mf)
  X
}

# The fixed-effect design at `newdata` for a fit made from a design matrix
# rather than a formula (fit_spde(), tulpa_nested_laplace(), ...). The design's
# columns are named, and those names are what the coefficients are matched by,
# so `newdata` supplies each column under its name; an `(Intercept)` column is
# the constant 1. A design with unnamed columns, a column `newdata` does not
# carry, or a fit with an offset (which no column of `newdata` states) is
# refused, naming what is missing.
#' @keywords internal
.tulpa_design_by_columns <- function(object, newdata, accessor) {
  X0 <- object$model_matrix
  nm <- colnames(X0)
  if (!is.matrix(X0) || is.null(nm) || any(!nzchar(nm))) {
    .accessor_unavailable(accessor, object, paste0(
      "a model formula, and its design matrix has unnamed columns, so ",
      "`newdata` cannot be matched to it; name the columns of X (e.g. ",
      "model.matrix(~ x, data)) or fit through tulpa()"))
  }
  off <- object$offset
  if (length(off) && any(off != 0)) {
    .accessor_unavailable(accessor, object, paste0(
      "a model formula, and its offset was passed as a vector, which has no ",
      "value at `newdata`; fit through tulpa() with an offset() term"))
  }
  newdata <- as.data.frame(newdata)
  if (anyDuplicated(nm) || anyDuplicated(names(newdata)[names(newdata) %in% nm])) {
    stop(accessor, "(): duplicate design column names are ambiguous.", call. = FALSE)
  }
  miss <- setdiff(nm[nm != "(Intercept)"], names(newdata))
  if (length(miss)) {
    stop(accessor, "(): the fit was made from a design matrix, so `newdata` ",
         "supplies its columns by name; missing: ",
         paste(miss, collapse = ", "), call. = FALSE)
  }
  n <- nrow(newdata)
  X <- vapply(nm, function(v) {
    if (identical(v, "(Intercept)")) return(rep(1, n))
    x <- newdata[[v]]
    if ((!is.numeric(x) && !is.logical(x)) || !is.null(dim(x))) {
      stop(accessor, "(): design column '", v, "' must be a numeric or logical vector.",
           call. = FALSE)
    }
    as.numeric(x)
  }, numeric(n))
  matrix(X, nrow = n, ncol = length(nm), dimnames = list(NULL, nm))
}

# Stop an observation-level accessor on a fit that does not carry what the
# accessor reads, naming the fit's class and the missing piece.
#' @keywords internal
.accessor_unavailable <- function(accessor, object, what) {
  stop(sprintf("%s() is not available for a %s fit: it does not carry %s.",
               accessor, class(object)[1L], what), call. = FALSE)
}

# The designs the observation-level accessors evaluate the linear predictors
# at: the training designs the fit stored (`newdata = NULL`), or the ones
# rebuilt from the fit's formulas at `newdata`. `X_zi` is the zero-inflation
# design (NULL on a fit without one) and `offset` the observation offset --
# the stored one, or the formula's offset() term evaluated on `newdata`.
#
# A joint nested-Laplace fit carries its design and offset on the arm rather
# than flat, so a one-arm fit resolves them there -- the same resolution
# `.tulpa_response_process()` makes for the family and the dispersion
# (gcol33/tulpa#850).
#' @keywords internal
.tulpa_designs <- function(object, newdata, accessor) {
  if (is.null(newdata)) {
    arm <- .tulpa_single_arm(object)$spec
    X   <- object$model_matrix
    if (!is.matrix(X) && is.matrix(arm$X)) {
      X <- arm$X
      # The joint layout names a fixed effect `<arm>.<column>`, one name per
      # column of that arm's design in its own order (`.joint_fixed_layout()`),
      # so on a one-arm fit `$fixed_names` IS this design's column naming and
      # the coefficient-to-column match below is by name as everywhere else.
      if (length(object$fixed_names) == ncol(X)) {
        colnames(X) <- object$fixed_names
      }
    }
    if (!is.matrix(X)) {
      .accessor_unavailable(accessor, object,
                            "the fixed-effect design ($model_matrix)")
    }
    return(list(X = X, X_zi = object$zi_model_matrix,
                offset = object$offset %||% arm$offset %||% 0))
  }
  if (is.null(object$formula)) {
    return(list(X = .tulpa_design_by_columns(object, newdata, accessor),
                X_zi = NULL, offset = 0))
  }
  X <- .tulpa_fixed_design(object, newdata)
  if (!is.null(object$factor_spec)) X <- .lf_newdata_design(object, X, newdata)
  X_zi <- if (!is.null(object$ziformula)) {
    .zi_design(object$ziformula, newdata, nrow(X), spec = object$zi_design_spec)
  }
  list(X = X, X_zi = X_zi, offset = attr(X, "offset") %||% 0)
}

# Point linear predictors at the coefficient estimates: the count predictor
# `eta` (offset included) and, on a zero-inflated fit, the structural-zero logit
# `X_zi beta_zi`. The zero-inflation block of coef() is named by the columns of
# the zero-inflation design; every other coefficient is read against the count
# design. `X` / `X_zi` come back restricted to, and ordered by, the coefficients
# they multiply.
#' @keywords internal
.tulpa_point_linpred <- function(object, newdata, accessor) {
  D     <- .tulpa_designs(object, newdata, accessor)
  beta  <- coef(object)
  zi_nm <- colnames(D$X_zi)
  miss  <- setdiff(names(beta), c(colnames(D$X), zi_nm))
  if (length(miss)) {
    stop(if (is.null(newdata)) "the stored design" else "newdata",
         " cannot reproduce fixed-effect column(s): ",
         paste(miss, collapse = ", "), call. = FALSE)
  }
  count_nm <- setdiff(names(beta), zi_nm)
  X <- D$X[, count_nm, drop = FALSE]
  out <- list(eta = as.numeric(X %*% beta[count_nm]) + D$offset,
              logit_zi = NULL, X = X, X_zi = NULL, offset = D$offset,
              count_names = count_nm, zi_names = zi_nm)
  if (!is.null(zi_nm)) {
    out$X_zi     <- D$X_zi[, zi_nm, drop = FALSE]
    out$logit_zi <- as.numeric(out$X_zi %*% beta[zi_nm])
  }
  out
}

# FEM projector from the fitted SPDE mesh to arbitrary coordinates. Requires a
# mesh-backed spec built with a coordinate formula; a custom C/G/A spec has no
# mesh to re-project through.
#' @keywords internal
.spde_A_at <- function(object, newdata) {
  sp <- object$spatial
  if (is.null(sp$mesh) || is.null(sp$coord_formula)) {
    stop("Spatial-field prediction at new coordinates needs an SPDE spec built ",
         "with a mesh and a coordinate formula, e.g. spatial_spde(~ x + y, ",
         "data); a custom C/G/A spec cannot project to new points. Pass ",
         "include_field = FALSE for the fixed-effect (population) prediction.",
         call. = FALSE)
  }
  coords <- .spde_coords(sp$coord_formula, newdata, "SPDE prediction")
  tulpaMesh::fem_matrices(sp$mesh, obs_coords = coords)$A
}


#' Fitted values
#'
#' @description
#' In-sample mean response `E[y] = g^{-1}(eta)` (trial-scaled for binomial)
#' at a point linear predictor `eta`. With `effects = "conditional"` (default)
#' `eta` is the posterior mean of the in-sample linear predictor with every
#' component the fit estimated -- fixed effects, the offset, formula random
#' effects and any spatial, temporal or varying-coefficient field -- read from
#' the same source [posterior_predict()] and [simulate()] draw their replicates
#' from. A `factors =` fit evaluates the score-loading products at the joint
#' mode. Use [posterior_linpred()] to average those products over draws.
#' With `effects = "population"` the random effects and latent fields are
#' held at their prior mean of zero and `eta = X beta + offset` at [coef()];
#' group-level effects are in [ranef()]. `y - fitted(object)` equals
#' `residuals(object, type = "response")` at the same `effects`. On a
#' zero-inflated fit (`ziformula`) the mean is the mixture's,
#' `(1 - pi) E[y | eta]` with `pi = plogis(X_zi beta_zi)`; over a
#' zero-truncated family that is the hurdle mean.
#'
#' @param object A `tulpa_fit` object (must carry `$model_matrix`).
#' @param effects `"conditional"` (default) or `"population"`, as described
#'   above.
#' @param ... Ignored.
#' @return Numeric vector of fitted mean responses, length `nobs`.
#' @export
fitted.tulpa_fit <- function(object, effects = c("conditional", "population"),
                             ...) {
  effects <- match.arg(effects)
  proc <- .tulpa_response_process(object, "fitted")
  lp <- .tulpa_fitted_linpred(object, effects, "fitted")
  .response_mean(lp$eta, lp$logit_zi, proc$family,
                 n_trials = proc$n_trials, phi = proc$phi %||% 1.0)
}

#' Residuals from a tulpa fit
#'
#' @description
#' Residuals from the fitted mean of [fitted.tulpa_fit()]: `"response"` is
#' `y - E[y | eta]` on the response scale (trial-scaled for binomial, offset
#' included); `"pearson"` additionally scales by the family standard deviation
#' `sqrt(Var(y | eta))` at the same linear predictor. On a zero-inflated fit
#' both the mean and the variance are the mixture's.
#'
#' `effects = "conditional"` (default) reads them against the fitted
#' linear predictor with every fitted component, random effects and latent
#' fields included: these are the residuals a structure diagnostic
#' ([moran_i()], [tulpa_variogram()], [durbin_watson()], [check_model()]) has
#' to see, because a spatial or temporal pattern the model's field absorbed is
#' gone from them and one it left behind is not. `effects = "population"`
#' holds random effects and fields at zero, so the residuals carry everything
#' the fixed effects do not explain, including what the field fitted.
#'
#' @param object A `tulpa_fit` object carrying `$y` and `$model_matrix`.
#' @param type `"pearson"` (default) or `"response"`.
#' @param effects `"conditional"` (default) or `"population"`.
#' @param ... Ignored.
#' @return Numeric vector of length `nobs(object)`.
#' @export
residuals.tulpa_fit <- function(object, type = c("pearson", "response"),
                                effects = c("conditional", "population"), ...) {
  type <- match.arg(type)
  effects <- match.arg(effects)
  proc <- .tulpa_response_process(object, "residuals")
  y <- proc$y
  if (is.null(y)) .accessor_unavailable("residuals", object, "the response ($y)")
  lp  <- .tulpa_fitted_linpred(object, effects, "residuals")
  phi <- proc$phi %||% 1.0
  mu  <- .response_mean(lp$eta, lp$logit_zi, proc$family,
                        n_trials = proc$n_trials, phi = phi)
  r <- as.numeric(y) - mu
  if (type == "pearson") {
    v <- .response_variance(lp$eta, lp$logit_zi, proc$family,
                            n_trials = proc$n_trials, phi = phi,
                            phi2 = proc$phi2)
    r <- r / sqrt(pmax(v, .Machine$double.eps))
  }
  r
}

#' Number of observations in a tulpa fit
#'
#' @param object A `tulpa_fit` object.
#' @param ... Ignored.
#' @return Integer observation count.
#' @export
nobs.tulpa_fit <- function(object, ...) {
  n <- object$N %||% (if (!is.null(object$y)) length(object$y) else NULL)
  if (is.null(n)) {
    stop("nobs() needs an observation count ($N or $y) on the fit.",
         call. = FALSE)
  }
  as.integer(n)
}

#' Predict at new covariate values
#'
#' @description
#' Prediction of the linear predictor at `newdata`, on the link or response
#' scale. The fixed-effect part is `X beta` with credible bounds from the
#' fixed-effect covariance ([vcov()]).
#'
#' Formula random effects are conditioned on, as lme4 does: a row of a group
#' the fit saw takes the posterior mean of that group's effect, and a row of a
#' group it did not see takes the prior mean, zero, with an interval that
#' carries the between-group spread -- its effect is drawn from the term's
#' covariance, at each posterior draw of it where the fit samples or integrates
#' the covariance and at its estimate or conditioned value otherwise.
#' `re_form = NA` gives the population prediction (every random effect at
#' zero); a one-sided formula such as `~ (1 | site)` conditions on that term
#' alone. With random effects the interval is read over 4000 pinned draws of
#' the fixed and random effects jointly (the same on every call), and
#' `se.fit` is the SD of those draws.
#'
#' A fit carrying a latent field adds it to the prediction by default
#' (`include_field = TRUE`), on every backend and at the training design as at
#' `newdata`. The fit's latent posterior is a mixture of Gaussians in the
#' coefficients and the fields at their fitted support (the mesh nodes, the
#' fitted locations, the basis coefficients, the areal units, the fitted
#' times): one per hyperparameter cell on a nested-Laplace grid, the one cell
#' of a fit at fixed hyperparameters (`mode = "laplace"`), and one point per
#' stored draw on a sampler fit (`mode = "hmc"` and its siblings, `"gibbs"`).
#' The field at a row is its conditional distribution given that fitted field:
#' the mesh projector there for an SPDE field ([spatial_spde()]), the basis
#' re-evaluated there (on the domain the fit was built on) for an HSGP field
#' (`spatial_gp(approx = "hsgp")`), the NNGP predictive given the field at the
#' nearest fitted locations for a GP / NNGP field ([spatial_gp()]), the sum of
#' its scales for [spatial_multiscale()], and the value of the row's own unit
#' or time for an areal (ICAR / CAR / BYM2) or temporal (RW1 / RW2 / AR1)
#' field. `newdata` then carries the field's unit column (the one named in
#' `spatial(...)`), time column and group column; a unit the fit was not
#' fitted at is refused, since the field carries no value there. A temporal
#' walk or GP ([temporal_rw1()], [temporal_rw2()], [temporal_ar1()],
#' [temporal_gp()]) at a time it was not fitted at is drawn from its
#' conditional given the fitted path: the recursion run past the fitted times
#' (whole steps of their equal spacing), the Brownian bridge between them for
#' RW1, the GP conditional at any time; RW2 / AR1 between fitted times or off
#' the step lattice are refused. An `s()` smoother is read at the node the fit
#' binned the row's covariate value into (a value outside the fitted range is
#' refused), a [spatiotemporal()] interaction at the row's area and time, an
#' inline field replicated by a factor (`spatial(..., by =)`) in the copy of
#' the row's level, and a `latent()` block at the training rows only. A fit
#' carrying a latent term the prediction cannot be read for is refused, naming
#' the term, rather than predicted without it. A restricted field ([spatial_rsr()]) is the field less its projection on the
#' restriction design fitted at the support, `w - x' (X_u' X_u)^-1 X_u' w`,
#' with `x` the design of the fitted unit or location a row sits at and
#' otherwise the restriction formula evaluated on `newdata`. `fit` is the exact
#' posterior mean of the linear predictor, and `se.fit` / `lower` / `upper` are
#' read over 4000 pinned draws of the cell, the coefficients, the field and its
#' conditional at the rows, so the interval carries the uncertainty of the
#' coefficients and the field, an NNGP field's conditional (kriging) variance
#' away from the data, and the spread of the hyperparameters. These are the
#' draws [posterior_linpred()] and [posterior_predict()] return at the same
#' `newdata`.
#'
#' For a `factors =` fit, predictions at the training rows average the
#' linear predictor over paired draws of coefficients, loadings and scores.
#' At `newdata` or with `include_field = FALSE`, predictions use the
#' fixed effects for each response level.
#'
#' A spatially or temporally varying coefficient ([spatial_svc()],
#' [temporal_tvc()]) is predicted at the `newdata` coordinates / times from
#' every posterior draw: an NNGP field by the NNGP predictive at the nearest
#' fitted locations, an HSGP field by its basis evaluated there (inside the
#' basis domain only); a `"gp"` time path by the GP conditional at any time, an
#' `"rw1"` path by a Brownian bridge between fitted levels and Brownian steps
#' past them, `"rw2"` and `"ar1"` paths by their recursion at whole grid steps
#' past the fitted levels. Uncertainty grows with distance from the data and
#' with the forecast horizon, and the bounds are pointwise. A time between the levels of an `"rw2"` / `"ar1"`
#' fit, a time off its step lattice, a time beyond unequally spaced levels on
#' any grid structure, a factor level the fit did not see, and a group without
#' a fitted path are refused with the reason. `fit` is then the posterior mean
#' of the linear predictor and `se.fit` / `lower` / `upper` are its posterior
#' SD and quantiles.
#'
#' A [tulpa_nested_laplace_joint()] fit (no model formula) is predicted for one
#' response `arm` at `newdata`, a list: `X` is the arm's design at the new
#' rows. Fully named designs align by column name. Otherwise supply columns in
#' fitted order. Each latent term reaching the arm is placed by the entry it needs --
#' `index`, each row's unit (areal unit, time, group, location) per block, a
#' list of integer vectors by block position, by `b<k>` or by the block's
#' `name`; `coords`, the rows' coordinates, for an `hsgp` block given by its
#' coordinates (a basis builder: `coords`, `m`, `c`), whose basis is rebuilt
#' there on the fitted domain; `basis` for an `hsgp` block given by its basis;
#' `weight` for a block's per-row design weight (`svc_weight`, or one per field
#' for `field_weight`); `projector` for a projected block; `re_idx`, each row's
#' group for the arm's random intercepts (`NA` for a group the fit did not
#' see, whose effect is drawn from its `sigma_re`); and `offset`. Each block
#' enters at its amplitude on the arm -- a copy arm's `alpha` times the field
#' SD, a `field_coef`, an `iid` block's SD -- as the fit's own linear predictor
#' takes it. Within each outer-grid cell the linear predictor is Gaussian, with
#' the cell's mode and covariance (read off the cell's precision, which the fit
#' keeps by default when it carries a latent term, `control$store_Q`); the
#' prediction is the weighted mixture of those Gaussians over the cells, so
#' `lower` / `upper` are the mixture's quantiles. A fit with `store_Q = FALSE`
#' reports the uncertainty only for rows that load on the fixed effects and
#' basis-builder blocks alone. On the count arm of a zero-inflated joint fit
#' (`cell_coupling = "zero_inflated"`, the zero arm second) the `"response"`
#' scale is the mixture mean `(1 - pi) E[y | eta]`, with `newdata$X_zi` the
#' zero arm's design at the same rows; its bounds are quantiles over pinned
#' joint draws of the two predictors within each cell.
#'
#' @param object A `tulpa_fit` object.
#' @param newdata Data frame of covariates (and, for a field fit, the field's
#'   coordinate columns, unit column or time and group columns; for a
#'   varying-coefficient fit, its coordinate / time and group columns). If
#'   `NULL`, predicts at the training design (requires `$model_matrix`).
#' @param type `"link"` (linear predictor) or `"response"` (mean scale: the
#'   family mean `E[y | eta]` at the point linear predictor `fit` reports, so
#'   a new group's row reads it at the group's prior mean of zero rather than
#'   averaging the mean over the group's spread, as lme4 does; the
#'   replicates of [posterior_predict()] carry that spread). For a binomial
#'   fit the `"response"` scale here is the per-trial
#'   success probability `g^{-1}(eta)` (there is no `n_trials` at `newdata`);
#'   this differs from [fitted()], which returns the trial-scaled expected
#'   count at the training design. On a zero-inflated fit (`ziformula`) the
#'   `"link"` scale is the count predictor and the `"response"` scale is the
#'   mixture mean `(1 - pi) E[y | eta]`, `pi = plogis(X_zi beta_zi)`, with the
#'   zero-inflation design rebuilt from the fit's `ziformula` at `newdata`.
#' @param se.fit If `TRUE`, also return the link-scale standard error and
#'   credible bounds. On a zero-inflated fit `se.fit` is the count predictor's,
#'   and the response-scale bounds are quantiles of the mixture mean over draws
#'   of the count and zero-inflation coefficients jointly (pinned, so repeated
#'   calls agree).
#' @param level Credible-interval level (default 0.95).
#' @param include_field For a fit with a latent field (continuous, areal or
#'   temporal), add the field to the prediction (default `TRUE`), and for a
#'   varying-coefficient fit the coefficient field at the `newdata` coordinates
#'   / times. `FALSE` gives the prediction without them. Ignored for fits with
#'   no field.
#' @param re_form Which formula random-effect terms to condition on, as lme4's
#'   `re.form`: `NULL` (default) every term, `NA` or `~0` none (the population
#'   level), or a one-sided formula naming a subset, e.g. `~ (1 | site)`.
#'   `newdata` then carries the grouping columns of the terms kept.
#' @param arm For a [tulpa_nested_laplace_joint()] fit, the response arm to
#'   predict (its name or index); may be left `NULL` on a one-arm fit.
#' @param ... Ignored.
#' @return If `se.fit = FALSE`, a numeric vector. If `se.fit = TRUE`, a data
#'   frame with `fit`, `se.fit` (link scale), `lower`, `upper` on the requested
#'   scale.
#' @export
predict.tulpa_fit <- function(object, newdata = NULL,
                              type = c("link", "response"),
                              se.fit = FALSE, level = 0.95,
                              include_field = TRUE, re_form = NULL, arm = NULL, ...) {
  type <- match.arg(type)
  if (inherits(object, "tulpa_nested_laplace_joint") && is.null(object$formula)) {
    if (is.null(newdata)) {
      stop("predict() on a tulpa_nested_laplace_joint() fit needs `newdata`: ",
           "list(X = <the arm's design at the new rows>, and for the latent ",
           "terms reaching the arm index = <each row's unit per block>, ",
           "coords = <coordinates, for a basis builder>, re_idx = <groups>).",
           call. = FALSE)
    }
    return(.joint_predict(object, newdata, arm, type, se.fit, level))
  }
  # Count design and linear predictor (offset included, matching
  # fitted()/residuals()), plus the structural-zero logit on a zero-inflated fit.
  lp  <- .tulpa_point_linpred(object, newdata, "predict")
  X   <- lp$X
  eta <- lp$eta

  sel   <- .re_form_select(object, re_form)
  re_on <- !is.null(sel) && any(sel)

  # A latent field (continuous, areal or temporal) on any backend: the point
  # prediction is the exact posterior mean of the linear predictor at the rows,
  # every cell's mode (a grid's hyperparameter cells, a sampler's stored draws)
  # mapped there (`.field_point_eta()`), with the fitted groups' effects at
  # their cell values and a new group's at zero; the interval is read over the
  # draws posterior_linpred() returns (`.field_eta_draws()`).
  src <- if (isTRUE(include_field)) .field_source(object)
  if (!is.null(src)) {
    eta <- .field_point_eta(object, src, newdata, sel)
  }
  pinned_draws <- function() {
    .tulpa_eta_draws(object, newdata = newdata,
                     ndraws = .PREDICT_DRAWS$ndraws,
                     synth_seed = .PREDICT_DRAWS$seed,
                     re_form = re_form, latent = !is.null(src))
  }

  # Spatially / temporally varying coefficients: each posterior draw's
  # coefficient field at the newdata coordinates / times (the fitted rows when
  # newdata is NULL), so the prediction, its SE and its bounds are read over the
  # joint draws of the fixed effects and the field. A field source carries them
  # in its own draws.
  vc_eta <- if (isTRUE(include_field) && is.null(src)) {
    if (is.null(newdata) && inherits(object, "tulpa_factor_fit")) {
      .tulpa_eta_draws(object)
    } else {
      .predict_varying_coef_eta(object, newdata, lp)
    }
  }
  if (!is.null(vc_eta)) eta <- unname(colMeans(vc_eta))

  # Formula random effects (`re_form`): a group the fit saw at the posterior
  # mean of its effect, a new group at its prior mean, zero -- the conditional
  # point read fitted() uses (`.tulpa_re_point_eta()`).
  if (re_on && is.null(src)) {
    des <- .tulpa_re_design_at(object, newdata, sel)
    re_pt <- .tulpa_re_point_eta(object, des, sel, accessor = "predict")
    if (!is.null(re_pt)) eta <- eta + re_pt
  }

  ph <- object$phi %||% 1.0
  response_mean <- function(e, z) .response_mean(e, z, object$family, phi = ph)
  if (!se.fit) {
    return(if (type == "response") response_mean(eta, lp$logit_zi) else eta)
  }

  z  <- stats::qnorm(1 - (1 - level) / 2)
  if (re_on || !is.null(src)) {
    # The interval is read over pinned, RNG-neutral draws: on a continuous-field
    # fit the field at the rows with the coefficients, otherwise the fixed
    # effects and any varying coefficient's field with each row's group
    # effects -- a fitted group's from its conditional given the row's fixed
    # effects, a new group's from the term's covariance -- so a new group's
    # band carries the between-group spread.
    D <- pinned_draws()
    lz <- attr(D, "logit_zi")
    a  <- (1 - level) / 2
    se <- apply(D, 2L, stats::sd)
    if (type == "response") {
      D <- matrix(response_mean(D, lz), nrow(D))
      eta <- response_mean(eta, lp$logit_zi)
    }
    lo <- apply(D, 2L, stats::quantile, probs = a, names = FALSE)
    hi <- apply(D, 2L, stats::quantile, probs = 1 - a, names = FALSE)
    return(data.frame(fit = eta, se.fit = se, lower = lo, upper = hi))
  }
  if (!is.null(vc_eta)) {
    a  <- (1 - level) / 2
    se <- apply(vc_eta, 2L, stats::sd)
    lo <- apply(vc_eta, 2L, stats::quantile, probs = a, names = FALSE)
    hi <- apply(vc_eta, 2L, stats::quantile, probs = 1 - a, names = FALSE)
    if (type == "response") {
      if (!is.null(lp$logit_zi)) {
        q <- .predict_zi_mean_quantiles(object, lp, eta - lp$eta + lp$offset,
                                        level)
        lo <- q$lower
        hi <- q$upper
      } else {
        m_lo <- response_mean(lo, NULL)
        m_hi <- response_mean(hi, NULL)
        lo <- pmin(m_lo, m_hi)
        hi <- pmax(m_lo, m_hi)
      }
      eta <- response_mean(eta, lp$logit_zi)
    }
    return(data.frame(fit = eta, se.fit = se, lower = lo, upper = hi))
  }

  V  <- vcov(object)[lp$count_names, lp$count_names, drop = FALSE]
  se <- sqrt(pmax(rowSums((X %*% V) * X), 0))
  lo <- eta - z * se
  hi <- eta + z * se
  if (type == "response") {
    if (is.null(lp$logit_zi)) {
      # One predictor through a monotone mean: the endpoints map through.
      m_lo <- response_mean(lo, NULL)
      m_hi <- response_mean(hi, NULL)
      lo <- pmin(m_lo, m_hi)
      hi <- pmax(m_lo, m_hi)
    } else {
      # The mixture mean moves with two predictors at once, so no endpoint map
      # exists; its quantiles are read over pinned, RNG-neutral draws of the
      # fixed block, the count and zero-inflation coefficients jointly.
      q <- .predict_zi_mean_quantiles(object, lp, eta - lp$eta + lp$offset,
                                      level)
      lo <- q$lower
      hi <- q$upper
    }
    eta <- response_mean(eta, lp$logit_zi)
  }
  data.frame(fit = eta, se.fit = se, lower = lo, upper = hi)
}

# Credible bounds for the zero-inflated mixture mean at the prediction design.
# `shift` is everything predict() adds to the fixed-effect count predictor (the
# offset, a kriged field), held at its point value across draws. The fixed block
# is drawn RNG-neutrally from a pinned seed, so predict() returns the same
# interval on every call and leaves the session stream untouched.
#' @keywords internal
.predict_zi_mean_quantiles <- function(object, lp, shift, level) {
  .preserve_seed_in_frame()
  set.seed(.PREDICT_DRAWS$seed)
  beta <- .fixed_coef_draws(object, .PREDICT_DRAWS$ndraws)$beta
  eta  <- sweep(beta[, lp$count_names, drop = FALSE] %*% t(lp$X), 2,
                rep_len(shift, nrow(lp$X)), "+")
  zlog <- beta[, lp$zi_names, drop = FALSE] %*% t(lp$X_zi)
  m <- matrix(.response_mean(eta, zlog, object$family, phi = object$phi %||% 1.0),
              nrow(eta))
  a <- (1 - level) / 2
  list(lower = apply(m, 2, stats::quantile, probs = a, names = FALSE),
       upper = apply(m, 2, stats::quantile, probs = 1 - a, names = FALSE))
}
