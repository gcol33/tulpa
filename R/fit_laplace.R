#' Fit a model via Laplace approximation
#'
#' @description
#' General-purpose Laplace approximation for latent Gaussian models.
#' Finds the mode of the latent field (beta + random effects) and
#' returns the Laplace-approximated marginal likelihood.
#'
#' This is the public API for model packages (tulpaObs, tulpaRatio, etc.)
#' to call tulpa's Laplace engine. As the low-level engine entry point (not a
#' front-door fitter), it keeps its numerical controls (`max_iter`, `tol`,
#' `n_threads`, `return_hessian`) inline in the signature rather than in a
#' `control` list, so callers assembling many solves pass them positionally.
#'
#' @param y Response vector (integer for binomial/poisson/negbin, numeric for gaussian)
#' @param n_trials Trial sizes (integer vector, used for binomial only)
#' @param X Fixed-effects design matrix
#' @param re_list List of RE specifications. Each element is a list with:
#'   - `idx`: integer vector of group indices (1-based, with 0 for no group)
#'   - `n_groups`: number of groups
#'   - `n_coefs`: coefficients per group (1 = intercept-only, >1 = random slopes)
#'   - `sigma`: per-coefficient RE standard deviation(s), a diagonal covariance
#'     (uncorrelated, lme4 `(x || g)`). A scalar is recycled to `n_coefs`.
#'   - `Z`: slope design matrix (n_obs x n_coefs) when `n_coefs > 1`; `NULL`
#'     means intercept-only.
#'   - `L` / `cov`: optional `n_coefs x n_coefs` covariance for a *correlated*
#'     term (lme4 `(1 + x | g)`) -- supply either a lower-triangular Cholesky
#'     factor `L` (covariance = `L L'`) or the covariance matrix `cov`. When
#'     present these take precedence over `sigma`; the off-diagonal enters both
#'     the joint Hessian (mode finding) and the marginal fixed-effect SE.
#' @param family Character: `"binomial"`, `"poisson"`, `"neg_binomial_2"`, `"gaussian"`
#' @template phi
#' @param phi2 Optional second dispersion: the Student-t degrees of freedom
#'   (`family = "t"`; default 4 when `NULL`). Non-spatial path only.
#' @param spatial Optional spatial specification (tulpa_spatial object).
#'   Spatial solvers accept at most one random-intercept term alongside the field.
#' @param weights Optional observation weights (numeric vector, length `length(y)`).
#'   Scales each observation's log-density, score and Fisher curvature by the
#'   same `w_i`, on the spatial route as well as the non-spatial one, so the
#'   mode and the marginal precision `H_beta` describe one weighted model.
#'   `NULL` (default) uses 1.
#' @param offset Optional observation-level offset on the linear predictor
#'   (numeric vector, length `length(y)`). `NULL` (default) uses 0.
#' @param max_iter Maximum Newton iterations (default 100)
#' @param tol Convergence tolerance (default 1e-6)
#' @param n_threads Number of threads (default 1)
#' @param return_hessian Logical: return the fixed-effect Hessian block? (default TRUE)
#' @param beta_prior Optional Gaussian prior on the fixed effects. `NULL`
#'   (default) takes the engine default `beta ~ N(0, 2.5^2)`. Otherwise a
#'   list with element `sd` (prior standard deviation, required) and optional
#'   `mean` (prior mean, default 0). Each may be a scalar (applied to every
#'   coefficient) or a length-`ncol(X)` vector. Adds
#'   `sum((beta - mean)^2 / (2 * sd^2))` to the negative log-posterior, so the
#'   mode is the penalized (MAP) estimate. A coefficient's `sd` may be `+Inf`,
#'   which sets its precision to 0 (no penalty on that coefficient). On the
#'   spatial path it is carried by an SPDE field's solver; the areal, NNGP,
#'   proper-CAR and HSGP solvers hold the engine default and refuse it.
#'
#' @param return_re_cov If `TRUE`, additionally return per-group marginal
#'   posterior covariance blocks `Cov(u_g | y, Sigma)` -- one
#'   `n_coefs x n_coefs` matrix per (RE term, group), with the fixed effects
#'   and other groups marginalized out (each block is a diagonal block of the
#'   full inverse Hessian, not the inverse of a diagonal block). Used by the EM
#'   M-step for a full random-effect covariance. Non-spatial multi-RE path only.
#'
#' @param return_joint_hessian If `TRUE`, additionally return `H_joint`: the
#'   full joint posterior precision of the latent field `[beta | random
#'   effects]` at the mode, as a symmetric sparse matrix. This is the matrix the
#'   Laplace approximation takes the determinant of, so it is what an exact
#'   derivative of the log-marginal has to differentiate through; `H_beta` is
#'   only its fixed-effect Schur complement. Costs one extra copy of the
#'   Hessian, so it is off by default. Non-spatial multi-RE path only. With
#'   `return_hessian = TRUE` it also returns `H_latent`, the same precision at
#'   the observed curvature (identical to `H_joint` except for the families
#'   whose Newton weight is the expected one); `H_beta` is its Schur
#'   complement, and [posterior_predict()] draws the random effects from it.
#'
#' @param X_zi Optional zero-inflation design matrix (`length(y)` rows). When
#'   supplied the latent fixed-effect block becomes `[beta_count | beta_zi]` and
#'   the family's compiled zero-inflated kernel is used. Non-spatial path only.
#' @param compute_skew If `TRUE`, additionally return the inner-Laplace
#'   reliability material at `skew_idx`: `inner_skew` (gamma_3, Rue Martino &
#'   Chopin 2009's cubic term), and the importance curve `inner_is_z` /
#'   `inner_is_log_joint` the inner Pareto-k-hat is fitted from. Costs one
#'   linear solve plus a fixed batch of objective evaluations per probed index.
#'   Non-spatial path only.
#' @param skew_idx 1-based latent indices to probe (in the `[beta | random
#'   effects]` layout of `mode`). `NULL` with `compute_skew = TRUE` probes every
#'   latent index.
#' @param debias Subspace correction, a list with `idx` (1-based latent
#'   indices), `method` (`"fast"` by default, or `"exact"`), and optional
#'   `n_iter` / `warmup` / `thin`. Fast correction samples the true density
#'   on the Gaussian conditional-mean surface and returns selected offsets
#'   `x_S - mode_S` in `debias_draws`, with `debias_sigma_ss`, `debias_accept`
#'   and `debias_idx`. An empty fast selection consumes no randomness.
#'   Exact correction jointly proposes the selected coordinates and Gaussian
#'   conditional nuisance residuals, with their proposal density in the MH
#'   ratio. It retains the full state on rejection and returns full latent
#'   offsets in `debias_draws`, natural-coordinate `joint_latent_draws`,
#'   fixed-effect `draws` and paired random-effect `re` draws. This conditional
#'   target is Tier 1 for the supplied fixed hyperparameters. An empty exact
#'   selection uses full Gaussian independence MH. Non-spatial path only.
#' @param zi_prior_sd Prior SD on the zero-inflation coefficients,
#'   `beta_zi ~ N(0, zi_prior_sd^2)` (default 2.5, matching the samplers'
#'   `ModelData::zi_prior_sd`). It is what keeps the logit identified when a
#'   level contributes no zeros, where the likelihood alone drives `beta_zi` to
#'   `-Inf`. `+Inf` removes the penalty. Ignored when `X_zi` is `NULL`.
#'
#' @return A list with:
#'   - `mode`: full mode vector (beta, then RE values per term)
#'   - `log_marginal`: Laplace-approximated log-marginal likelihood
#'   - `n_iter`: number of Newton iterations
#'   - `converged`: logical, whether the stopping rule was met
#'   - `score_max`: largest absolute component of the joint penalized score at
#'     the returned mode -- the residual the solve actually achieved, which is a
#'     different question from `converged` and the one anything differentiating
#'     through the mode depends on
#'   - `log_det_Q`: log-determinant of the Hessian
#'   - `H_beta`: fixed-effect block of the Hessian (if return_hessian = TRUE)
#'   - `H_joint`, `H_latent`: the joint latent precision, at the kernel's and
#'     at the observed curvature (if return_joint_hessian = TRUE)
#'   - `cov_blocks`: list of per-group posterior covariance matrices, one per
#'     (RE term, group) in term-major then group order (if return_re_cov = TRUE)
#'
#' @examples
#' set.seed(1)
#' n <- 200L
#' X <- cbind(1, rnorm(n))
#' eta <- X %*% c(-0.3, 0.8)
#' y <- rbinom(n, 1, plogis(eta))
#' fit <- tulpa_laplace(y, rep(1L, n), X, family = "binomial")
#' fit$mode          # posterior mode of the fixed effects
#' @export
tulpa_laplace <- function(y, n_trials, X,
                          re_list = list(),
                          family = "binomial",
                          phi = 1.0,
                          phi2 = NULL,
                          spatial = NULL,
                          weights = NULL,
                          offset = NULL,
                          max_iter = 100L, tol = 1e-6,
                          n_threads = 1L,
                          return_hessian = TRUE,
                          beta_prior = NULL,
                          return_re_cov = FALSE,
                          X_zi = NULL,
                          zi_prior_sd = 2.5,
                          return_joint_hessian = FALSE,
                          compute_skew = FALSE,
                          skew_idx = NULL,
                          debias = NULL) {

  n_obs <- length(y)
  n_fixed <- ncol(X)
  family <- .canonical_family(family)
  # Named against the family registry, not by the C++ lookup, whose message
  # names a header rather than the typo (gcol33/tulpa#886).
  .family_or_stop(family)

  if (!is.null(phi2)) {
    .phi2_or_stop(family, phi2)
    if (!is.null(spatial)) {
      stop("`phi2` is not threaded through the spatial Laplace kernels; drop ",
           "`phi2` or `spatial`.", call. = FALSE)
    }
  }

  # Validate
  y <- .numeric_response(family, y)
  stopifnot(is.matrix(X))
  stopifnot(nrow(X) == n_obs)
  if (!is.null(X_zi) && !is.null(spatial)) {
    stop("`ziformula` is not threaded through the spatial Laplace kernels; ",
         "drop one of `ziformula` or `spatial`.", call. = FALSE)
  }

  # Normalize the optional fixed-effect prior to length-p mean / sd vectors.
  bp <- .normalize_beta_prior(beta_prior, n_fixed)

  .validate_family_phi(family, phi)
  if (.family_reads_trials(family) && !is.null(n_trials)) {
    n_trials <- .integer_n_trials(n_trials, n_obs)
  }
  .validate_family_support(family, y, n_trials = n_trials,
                           zi = !is.null(X_zi))

  # The kernel borrows `weights` as a bare pointer and indexes it to N, so a
  # short vector is an out-of-bounds read that returns a silently wrong mode
  # rather than failing.
  if (!is.null(weights)) {
    if (!is.numeric(weights) || length(weights) != n_obs) {
      stop(sprintf(paste0(
        "`weights` must be a numeric vector of length %d (one per ",
        "observation); got %s of length %d."),
        n_obs, class(weights)[1], length(weights)), call. = FALSE)
    }
    if (anyNA(weights) || any(!is.finite(weights)) || any(weights < 0)) {
      stop("`weights` must be finite and non-negative.", call. = FALSE)
    }
  }

  if (is.null(n_trials)) n_trials <- rep(1L, n_obs)

  # tulpa_laplace() is a front door in its own right and does not go through
  # .validate_glm_design(), so it takes the finite guard here. Without it an NA
  # in `n_trials` or the offset reached the kernel and came back as an all-zero
  # coefficient vector with no warning (gcol33/tulpa#665).
  .assert_finite_model_inputs(X, y, n_trials = n_trials, offset = offset,
                              where = "tulpa_laplace")

  for (m in seq_along(re_list)) {
    r <- re_list[[m]]
    r$idx <- .validate_re_idx(r$idx, r$n_groups, n_obs, "tulpa_laplace")
    r$n_coefs <- .check_count(r$n_coefs %||% 1L, "n_coefs")
    r$Z <- .re_slope_design(r$Z, n_obs, r$n_coefs, m)
    re_list[[m]] <- r
  }

  # The inner-layer probe and the subspace debias both read the live Cholesky
  # factor of the multi-RE spec solve, which the spatial kernels do not expose.
  if (!is.null(spatial) && (isTRUE(compute_skew) || !is.null(debias))) {
    stop("`compute_skew` / `debias` are only available on the non-spatial ",
         "multi-RE Laplace path; the spatial kernels expose no probed ",
         "conditional curve. Drop `spatial`.", call. = FALSE)
  }
  debias_req <- .subspace_debias_request(debias)

  if (isTRUE(return_re_cov) && !is.null(spatial)) {
    stop("`return_re_cov` is only available on the non-spatial multi-RE path. ",
         "The spatial solvers do not expose per-group posterior covariance ",
         "blocks; drop `spatial` or `return_re_cov`.", call. = FALSE)
  }

  # Route based on number of RE terms and spatial type
  if (!is.null(spatial)) {
    if (length(re_list) > 1L || (length(re_list) == 1L &&
        (re_list[[1L]]$n_coefs != 1L || any(re_list[[1L]]$Z != 1)))) {
      stop("Spatial Laplace supports at most one random-intercept (1 | g) ",
           "term alongside the spatial field.", call. = FALSE)
    }
    if (length(re_list) == 0) {
      # No formula-side RE: genuine no-RE fit (n_re_groups = 0). The areal
      # kernels (laplace_mode_spatial / _bym2 / _rsr) all guard their RE block
      # with `if (n_re_groups > 0)` and size the latent vector as
      # p + n_re_groups + n_spatial_units, so 0 means zero RE dims. Injecting a
      # 1-group sigma = 1 random intercept here would add a spurious latent that
      # confounds with the fixed intercept -- inert at the MAP only
      # when the intercept is unpenalised, but it perturbs the joint Hessian /
      # marginal likelihood and would bias the intercept under a beta_prior.
      # Matches the SPDE (fit_spde.R) and GP (laplace_gp_at) no-RE convention.
      re_idx <- rep(0L, n_obs); n_re_groups <- 0L; sigma_re <- 1.0
    } else {
      re_idx <- re_list[[1]]$idx
      n_re_groups <- re_list[[1]]$n_groups
      sigma_re <- .re_cov_pack(re_list[[1]])
    }
    result <- dispatch_laplace_spatial(
      y, n_trials, X, re_idx, n_re_groups, sigma_re,
      spatial, family, phi, max_iter, tol, n_threads, offset = offset,
      weights = weights, beta_prior = bp
    )
    # The record this one cell is solved again from when its latent posterior
    # is drawn (`.field_cell_solve()`): the registry arm's solve of the block
    # the conditional kernel builds, on a one-row grid at the hyperparameters
    # it fixed. The registry arm takes no observation weights.
    if (is.null(weights) && !identical(spatial$type, "spde") &&
        spatial$type %in% c(.NL_FRONTDOOR_AREAL, "gp", "hsgp")) {
      blk <- .spatial_spec_to_nl_prior(spatial)
      result$field_solve <- .nl_field_solve_record(
        "multi",
        .nl_kernel_args(y = y, n_trials = n_trials, X = X, offset = offset,
                        re_idx = re_idx, n_re_groups = n_re_groups,
                        sigma_re = sigma_re, family = family, phi = phi,
                        max_iter = max_iter, tol = tol, n_threads = 1L,
                        fitted_var = FALSE),
        blk, type = tolower(blk$type), keep_prior = TRUE)
    }
  } else {
    # All non-spatial paths: use cpp_laplace_fit_multi_re
    # (handles single RE, multiple RE, slopes, weights, offset)
    # The joint curvature is what the marginal fixed-effect precision is built
    # from below, so it is requested whenever a Hessian is wanted -- not only
    # when the caller asked to see it. Attached to the result only if they did.
    want_joint <- isTRUE(return_joint_hessian) || isTRUE(return_hessian)

    result <- do.call(cpp_laplace_fit_multi_re, c(
      .laplace_multi_re_model_args(
        y = y, n_trials = n_trials, X = X, re_list = re_list,
        family = family, phi = phi, phi2 = phi2, weights = weights,
        offset = offset, bp = bp, X_zi = X_zi, zi_prior_sd = zi_prior_sd),
      list(
        re_sigma_list = .laplace_multi_re_sigma_list(re_list),
        max_iter = as.integer(max_iter),
        tol = tol,
        n_threads = as.integer(n_threads),
        return_re_cov   = isTRUE(return_re_cov),
        return_joint_hessian = want_joint,
        compute_skew = isTRUE(compute_skew),
        skew_idx = if (is.null(skew_idx)) NULL else as.integer(skew_idx),
        debias = debias_req
      )))
    if (want_joint) {
      result$H_joint <- .laplace_joint_hessian(result)
    }
  }

  # SPDE / NNGP Laplace return mode = c(beta, spatial_effects). The
  # fixed-effect block of the joint Hessian is the *conditional* precision
  # P(beta | u^*) and under-states uncertainty. For SPDE the marginal block
  # is obtained by Schur complement on the joint Hessian:
  #   H_beta^marg = X'WX - X'WA (A'WA + Q_spde)^{-1} A'WX
  # The dense Z-Schur branch below handles every non-spatial-field path;
  # the SPDE-specific marginal lives in .marginal_H_beta_spde() and is
  # invoked at the bottom of this function. NNGP marginal SE is still
  # outstanding.
  is_spatial_field <- !is.null(spatial) &&
    spatial$type %in% c("spde", "gp", "car_proper", "hsgp",
                        "icar", "car", "bym2")

  # Marginal fixed-effect precision: the Schur complement of the joint
  # curvature over the random-effect block, corrected to the observed weight
  # where the kernel's Newton weight is not it (.laplace_marginal_H_fixed).
  # The joint Hessian already carries the fixed-effect prior and the
  # random-effect penalty the mode was found under, so nothing is added back.
  #
  # This replaced a hand-assembled X'WX - X'WZ (Z'WZ + D^-1)^-1 Z'WX built from
  # glmm_weights(). That form reaches ONE linear predictor, so a zero-inflation
  # process fell outside it: it sliced the random effects out of the mode at
  # ncol(X), which starts inside the ZI block. It also carried the R-side Fisher
  # weight rather than the curvature the kernel found the mode under -- measured
  # 1.8% apart on neg_binomial_2, where the joint Hessian matches a direct
  # finite difference of the negative joint log posterior to 2.8e-7 and the
  # hand-assembled version does not.
  #
  # The observed-curvature joint precision is formed once and read twice: by
  # the Schur complement here and, under `return_joint_hessian`, as the fit's
  # `H_latent`, which posterior_predict() draws the random effects from
  # jointly with the fixed effects (gcol33/tulpa#871).
  # A solve that never started (`start_infeasible`: the penalized log posterior
  # is not finite at the latent start, which a covariance far past the data's
  # scale reaches whatever the link) has no mode and no curvature, so it has no
  # marginal precision to form either; its log-marginal is -Inf and the flag
  # says why. Only a solve that ran and still has no Schur complement is a
  # condition about H_beta.
  solved <- !isTRUE(result$start_infeasible)
  H_obs <- NULL
  if (return_hessian && !is.null(result$mode) && !is_spatial_field && solved) {
    H_obs <- .laplace_observed_H_joint(
      H_joint = result$H_joint, mode = result$mode, y = y,
      n_trials = n_trials, X = X, X_zi = X_zi, re_list = re_list,
      family = family, phi = phi, phi2 = phi2,
      weights = weights, offset = offset)
    H_fixed <- .laplace_marginal_H_fixed(
      H_joint = result$H_joint, mode = result$mode, y = y,
      n_trials = n_trials, X = X, X_zi = X_zi, re_list = re_list,
      family = family, phi = phi, phi2 = phi2,
      weights = weights, offset = offset, H_obs = H_obs)
    if (is.null(H_fixed)) {
      # Classed so a driver that solves many cells can collect these and
      # report once per fit (see .with_hbeta_report), while a single direct
      # call still says what happened.
      warning(structure(
        class = c("tulpa_hbeta_unformed", "warning", "condition"),
        list(call = NULL, message = paste0(
          "The marginal fixed-effect precision could not be formed from ",
          "the joint curvature (a singular random-effect block is the ",
          "usual cause). Returning H_beta = NULL."))))
    }
    result$H_beta <- H_fixed
  }

  # The raw triplet is marshalling for .laplace_joint_hessian(); the assembled
  # H_joint is what callers read, and only when they asked for it.
  result[c("H_joint_p", "H_joint_i", "H_joint_x", "H_joint_n")] <- NULL
  if (!isTRUE(return_joint_hessian)) result$H_joint <- NULL
  if (isTRUE(return_joint_hessian) && !is.null(H_obs)) result$H_latent <- H_obs

  # Marginal H_beta for spatial-field Laplace via Schur on the joint Hessian.
  # See .marginal_H_beta_spde() / .marginal_H_beta_gp().
  # A restricted field's H_beta comes with its multi-block cell.
  if (return_hessian && !is.null(result$mode) && !is.null(spatial) &&
      !isTRUE(spatial$rsr)) {
    if (identical(spatial$type, "spde")) {
      range_val <- result$range %||% spatial$prior_range[1]
      sigma_val <- result$sigma %||% spatial$prior_sigma[1]
      result$H_beta <- tryCatch(
        .marginal_H_beta_spde(
          mode = result$mode, X = X, spatial = spatial,
          family = family, phi = phi,
          n_trials = n_trials, weights = weights, offset = offset,
          range_val = range_val, sigma_val = sigma_val,
          re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
          y = y
        ),
        error = function(e) {
          warning("Marginal H_beta (SPDE Schur) failed: ", conditionMessage(e),
                  ". Returning H_beta = NULL.", call. = FALSE)
          NULL
        }
      )
    } else if (identical(spatial$type, "gp")) {
      sigma2_val <- result$sigma2_gp %||% spatial$sigma2_gp %||% 1.0
      phi_gp_val <- result$phi_gp    %||% spatial$phi_gp    %||% 1.0
      result$H_beta <- tryCatch(
        .marginal_H_beta_gp(
          mode = result$mode, X = X, spatial = spatial,
          family = family, phi = phi,
          n_trials = n_trials, weights = weights, offset = offset,
          sigma2_gp = sigma2_val, phi_gp = phi_gp_val,
          re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
          y = y
        ),
        error = function(e) {
          warning("Marginal H_beta (NNGP Schur) failed: ", conditionMessage(e),
                  ". Returning H_beta = NULL.", call. = FALSE)
          NULL
        }
      )
    } else if (identical(spatial$type, "car_proper")) {
      result$H_beta <- tryCatch(
        .marginal_H_beta_car_proper(
          mode = result$mode, X = X, spatial = spatial,
          family = family, phi = phi,
          n_trials = n_trials, weights = weights, offset = offset,
          tau = result$tau %||% 1.0, rho = result$rho %||% 0.5,
          re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
          y = y
        ),
        error = function(e) {
          warning("Marginal H_beta (CAR_proper Schur) failed: ",
                  conditionMessage(e), ". Returning H_beta = NULL.", call. = FALSE)
          NULL
        }
      )
    } else if (spatial$type %in% c("icar", "car")) {
      result$H_beta <- tryCatch(
        .marginal_H_beta_icar(
          mode = result$mode, X = X, spatial = spatial,
          family = family, phi = phi,
          n_trials = n_trials, weights = weights, offset = offset,
          re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
          y = y
        ),
        error = function(e) {
          warning("Marginal H_beta (ICAR/CAR Schur) failed: ",
                  conditionMessage(e), ". Returning H_beta = NULL.", call. = FALSE)
          NULL
        }
      )
    } else if (identical(spatial$type, "bym2")) {
      # The conditional BYM2 kernel hardcodes sigma = 1, rho = 0.5; the marginal
      # Schur is built at those same fixed hyperparameters.
      result$H_beta <- tryCatch(
        .marginal_H_beta_bym2(
          mode = result$mode, X = X, spatial = spatial,
          family = family, phi = phi,
          n_trials = n_trials, weights = weights, offset = offset,
          sigma_spatial = 1.0, rho = 0.5,
          re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
          y = y
        ),
        error = function(e) {
          warning("Marginal H_beta (BYM2 Schur) failed: ",
                  conditionMessage(e), ". Returning H_beta = NULL.", call. = FALSE)
          NULL
        }
      )
    } else if (identical(spatial$type, "hsgp")) {
      result$H_beta <- tryCatch(
        .marginal_H_beta_hsgp(
          mode = result$mode, X = X, spatial = spatial,
          family = family, phi = phi,
          n_trials = n_trials, weights = weights, offset = offset,
          phi_basis = result$phi_basis, lambda_eig = result$lambda_eig,
          sigma2 = result$sigma2 %||% 1.0,
          lengthscale = result$lengthscale %||% 1.0,
          re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
          y = y
        ),
        error = function(e) {
          warning("Marginal H_beta (HSGP Schur) failed: ", conditionMessage(e),
                  ". Returning H_beta = NULL.", call. = FALSE)
          NULL
        }
      )
    }
  }

  # Zero inflation extends the fixed block rather than adding a separate one:
  # the mode is [beta | beta_zi | RE] and H_beta is now (p + p_zi) square, so
  # the prefix coef() / vcov() / confint() slice has to count both. The `zi_`
  # name prefix comes from .zi_design(); a caller supplying X_zi directly gets
  # positional names rather than a silently short vector.
  p_zi <- if (is.null(X_zi)) 0L else ncol(X_zi)
  zi_names <- if (p_zi == 0L) character(0) else
    colnames(X_zi) %||% paste0("zi_", seq_len(p_zi))
  if (identical(debias_req$method, "exact")) {
    if (!is.matrix(result$debias_draws) || !nrow(result$debias_draws)) {
      stop("Exact conditional subspace kernel declined: ",
           result$debias_declined %||% "no_latent_draws", ".", call. = FALSE)
    }
    result$joint_latent_draws <- sweep(result$debias_draws, 2L, result$mode, `+`)
    result$draws <- result$joint_latent_draws[, seq_len(n_fixed + p_zi), drop = FALSE]
    colnames(result$draws) <- c(colnames(X), zi_names)
    random <- setdiff(seq_len(ncol(result$joint_latent_draws)), seq_len(n_fixed + p_zi))
    if (length(random)) result$re <- result$joint_latent_draws[, random, drop = FALSE]
    result$means <- colMeans(result$draws)
    result$n_samples <- nrow(result$draws)
    result$inference_mode <- "exact"
    result$inference_tier <- 1L
    result$draws_kind <- "chain"
    result$target <- "p(x | y), conditional on supplied block hyperparameters"
  }
  .finalize_fit(result, backend = "laplace",
                n_fixed = n_fixed + p_zi,
                fixed_names = c(colnames(X), zi_names),
                data = list(y = y, n_trials = n_trials, model_matrix = X,
                           family = family, offset = offset, obs_weights = weights,
                           phi = phi, phi2 = phi2))
}

# The arguments that describe a multi-term random-effect Laplace MODEL to the
# compiled kernels -- response, designs, grouping, family, priors -- in the
# form both `cpp_laplace_fit_multi_re()` (one covariance) and
# `cpp_laplace_log_marginal_multi_re_batch()` (many) take them. Nothing here
# moves with the random-effect covariance; that is
# `.laplace_multi_re_sigma_list()`. `re_list` supplies the structure only (its
# `sigma` / `L` are not read), and `bp` is the normalized fixed-effect prior
# (`.normalize_beta_prior()`), NULL for none. The inputs are taken as already
# validated: `tulpa_laplace()` validates them before calling this.
.laplace_multi_re_model_args <- function(y, n_trials, X, re_list, family, phi,
                                         phi2 = NULL, weights = NULL,
                                         offset = NULL, bp = NULL,
                                         X_zi = NULL, zi_prior_sd = 2.5) {
  if (length(re_list) == 0) {
    # No random effects: fit a pure fixed-effects model (n_terms = 0 in the
    # kernel, so the latent vector is beta only). No dummy 1-group RE is
    # injected: a global random intercept (sigma = 1) would confound
    # with the fixed intercept once a `beta_prior` is active: the prior pulls
    # the penalised beta toward its mean while the unpenalised RE absorbs the
    # difference, biasing the fixed-effect MAP (the penalty's effective
    # precision on the intercept collapses to 1). An empty RE set removes the
    # spurious latent entirely so the MAP is the true penalised optimum.
    re_idx_list <- list()
    re_ngroups <- integer(0)
  } else {
    re_idx_list <- lapply(re_list, function(r) as.integer(r$idx))
    re_ngroups <- vapply(re_list, function(r) as.integer(r$n_groups), integer(1))
  }

  re_ncoefs <- vapply(
    if (length(re_list) > 0) re_list else list(list(n_coefs = 1L)),
    function(r) as.integer(r$n_coefs %||% 1L), integer(1)
  )

  # Per-term RE design: an intercept-only term carries no Z (the kernel
  # defaults to a column of 1s); a slope term -- including a single random
  # slope `(0 + x | g)` with n_coefs == 1 -- carries its own design Z.
  re_Z_list <- lapply(
    if (length(re_list) > 0) re_list else list(list(n_coefs = 1L)),
    function(r) r$Z
  )

  # The kernel needs the Z / n_coefs metadata whenever any term has a
  # non-intercept design: a correlated/uncorrelated slope (n_coefs > 1) or a
  # single random slope that supplied its own Z.
  has_design <- any(re_ncoefs > 1L) ||
    any(vapply(re_Z_list, Negate(is.null), logical(1)))

  list(
    y = as.numeric(y),
    n = as.integer(n_trials),
    X = X,
    re_idx_list = re_idx_list,
    re_ngroups = re_ngroups,
    family = family,
    phi = .phi_to_kernel(family, phi),
    re_Z_list = if (has_design) re_Z_list else NULL,
    re_ncoefs = if (has_design) re_ncoefs else NULL,
    weights = weights,
    offset = offset,
    beta_prior_mean = if (is.null(bp)) NULL else bp$mean,
    beta_prior_sd   = if (is.null(bp)) NULL else bp$sd,
    phi2 = phi2 %||% NA_real_,
    X_zi = X_zi,
    zi_prior_sd = zi_prior_sd
  )
}

# The covariance half of the kernel's input: one `.re_cov_pack()` per term.
.laplace_multi_re_sigma_list <- function(re_list) {
  lapply(re_list, .re_cov_pack)
}


#' Resolve a supplied fixed-effect prior to its Gaussian `(mean, sd)` fields
#'
#' The one place that decides whether a `beta_prior` argument can be expressed
#' as a Gaussian prior on the fixed effects at all. `.normalize_beta_prior()`
#' (per-coefficient) and `.beta_prior_ridge_sd()` (scalar ridge) both resolve
#' through it and differ only in the shape they recycle the fields to, so a
#' prior one accepts is a prior the other accepts.
#'
#' A prior with no `sd` is an input the fitters cannot express: substituting the
#' default for it would replace the user's modelling statement with a different
#' one and leave no trace on the posterior.
#'
#' @param beta_prior A list (or `tulpa_prior` object) carrying `sd` and
#'   optionally `mean`.
#' @return `list(mean, sd)`, unrecycled.
#' @noRd
.beta_prior_fields <- function(beta_prior) {
  if (!is.list(beta_prior)) {
    stop("`beta_prior` must be NULL or a list with `sd` (and optional `mean`); ",
         "got ", class(beta_prior)[1], ".", call. = FALSE)
  }
  # A tulpa_prior of any other family is refused whether or not it happens to
  # carry an `sd` field: prior_half_normal(1) does, and was fitted as the
  # N(0, 1) it is not (gcol33/tulpa#893).
  if (inherits(beta_prior, "tulpa_prior") &&
      !identical(beta_prior$distribution, "normal")) {
    stop("`beta_prior` is a ",
         beta_prior$distribution %||% class(beta_prior)[1L],
         " prior. The fixed-effect prior is Gaussian on every fitter: supply ",
         "prior_normal(mean, sd) or list(mean = , sd = ).", call. = FALSE)
  }
  if (is.null(beta_prior$sd)) {
    stop("`beta_prior` must supply `sd` (prior standard deviation on the ",
         "fixed effects).", call. = FALSE)
  }
  list(mean = if (is.null(beta_prior$mean)) 0 else beta_prior$mean,
       sd = beta_prior$sd)
}


#' Normalize an optional fixed-effect Gaussian prior
#'
#' Validates `beta_prior` and recycles scalar `mean` / `sd` to length `p`.
#' Returns `NULL` (use the built-in weak prior) or `list(mean, sd)` with both
#' vectors of length `p`. Shared by [tulpa_laplace()] and the EM driver so the
#' validation rules live in one place.
#'
#' @param beta_prior `NULL`, or a list with `sd` (required) and optional `mean`.
#' @param p Number of fixed effects (`ncol(X)`).
#' @noRd
.normalize_beta_prior <- function(beta_prior, p) {
  if (is.null(beta_prior)) return(NULL)
  fields <- .beta_prior_fields(beta_prior)

  recycle <- function(v, nm) {
    v <- as.numeric(v)
    if (length(v) == 1L) return(rep(v, p))
    if (length(v) == p)  return(v)
    stop(sprintf("`beta_prior$%s` must have length 1 or %d (ncol(X)); got %d.",
                 nm, p, length(v)), call. = FALSE)
  }

  sd   <- recycle(fields$sd, "sd")
  mean <- recycle(fields$mean, "mean")

  # `sd = +Inf` is allowed and means "no penalty on that coefficient"
  # (precision 1 / sd^2 = 0). The C++ layer maps +Inf -> tau = 0.
  if (any(is.na(sd)) || any(sd <= 0)) {
    stop("`beta_prior$sd` must be positive (Inf allowed = no penalty).",
         call. = FALSE)
  }
  if (any(!is.finite(mean))) {
    stop("`beta_prior$mean` must be finite.", call. = FALSE)
  }

  list(mean = mean, sd = sd)
}

#' Normalize a zero-inflation prior to a scalar SD
#'
#' The compiled zero-inflated kernels carry one mean-zero Gaussian prior over
#' the whole `beta_zi` block (`ModelData::zi_prior_sd` on the sampler paths,
#' the appended `BetaPrior` tail on the Laplace path), so the prior is a single
#' SD rather than the per-coefficient `list(mean, sd)` that `beta_prior` takes.
#' The list form is kept so the two priors read alike at the front door and so a
#' per-coefficient or non-zero-mean ZI prior can be added without a signature
#' change.
#'
#' @param zi_prior `NULL`, or a list with a scalar `sd`.
#' @return A scalar prior SD; the engine default when `zi_prior` is `NULL`.
#' @noRd
.normalize_zi_prior <- function(zi_prior) {
  if (is.null(zi_prior)) return(.ZI_PRIOR_SD_DEFAULT)
  if (!is.list(zi_prior)) {
    stop("`zi_prior` must be NULL or a list with `sd`; got ",
         class(zi_prior)[1], ".", call. = FALSE)
  }
  if (!is.null(zi_prior$mean)) {
    stop("`zi_prior$mean` is not supported: the compiled zero-inflation ",
         "kernels carry a mean-zero prior on `beta_zi` (a logit-scale mean of ",
         "0 puts the prior median structural-zero probability at 0.5). Supply ",
         "`sd` only.", call. = FALSE)
  }
  if (is.null(zi_prior$sd)) {
    stop("`zi_prior` must supply `sd` (prior standard deviation on the ",
         "zero-inflation coefficients).", call. = FALSE)
  }
  sd <- as.numeric(zi_prior$sd)
  if (length(sd) != 1L) {
    stop(sprintf(paste0(
      "`zi_prior$sd` must be a scalar: the kernels apply one prior SD to the ",
      "whole zero-inflation block; got length %d."), length(sd)), call. = FALSE)
  }
  # `sd = +Inf` means no penalty, matching `beta_prior$sd`.
  if (is.na(sd) || sd <= 0) {
    stop("`zi_prior$sd` must be positive (Inf allowed = no penalty).",
         call. = FALSE)
  }
  sd
}


#' Resolve a `beta_prior = list(mean, sd)` to a single ridge SD
#'
#' For the fitters whose fixed-effect prior is a mean-zero Gaussian ridge with a
#' scalar SD (EP, multinomial, ordinal): validates the unified `beta_prior`
#' object, enforces a mean of 0, and returns the positive scalar SD. Keeps the
#' shared prior interface (`beta_prior = list(mean, sd)`) while rejecting the
#' options those fitters do not implement (a non-zero mean, a per-coefficient
#' SD). Validation of the supplied object itself is `.beta_prior_fields()`,
#' shared with `.normalize_beta_prior()`.
#'
#' @param beta_prior `list(mean, sd)`; `mean` must be 0, `sd` a positive scalar.
#'   `NULL` takes the engine default.
#' @param default_sd SD used when `beta_prior` is `NULL`. A supplied prior is
#'   resolved through `.beta_prior_fields()` and never falls back to this.
#' @noRd
.beta_prior_ridge_sd <- function(beta_prior,
                                 default_sd = .tulpa_prior_sd("ridge")) {
  fields <- .beta_prior_fields(beta_prior %||% list(mean = 0, sd = default_sd))
  m0 <- fields$mean
  sd <- fields$sd
  if (any(m0 != 0)) {
    stop("this fitter supports only a mean-zero fixed-effect prior ",
         "(`beta_prior$mean` must be 0); use a sampler (mode = 'mala') for a ",
         "shifted prior.", call. = FALSE)
  }
  if (!is.numeric(sd) || length(sd) != 1L || !is.finite(sd) || sd <= 0) {
    stop("`beta_prior$sd` must be a positive scalar.", call. = FALSE)
  }
  sd
}


#' Validate a GLM design bundle (`y`, `X`, `n_trials`) at a fitter's front door
#'
#' Shared by the flagship drivers (`tulpa_nested_laplace()`, `tulpa_gibbs()`, the
#' `re_cov` fitters) so `nrow(X) == length(y)` and `length(n_trials) ==
#' length(y)` are enforced in one place -- otherwise a mismatched `n_trials`
#' (`as.integer(NULL)` -> `integer(0)`) reaches the C++ kernel silently.
#'
#' The finite-input guard is enforced here too, which is what carries it to
#' every door taking this bundle. Left to each door it was wired into three of
#' them and not into `tulpa_nested_laplace()`, where an NA response is not
#' rejected but absorbed: every grid cell returns `converged = FALSE` with
#' `log_marginal = 0`, the softmax over those weights is uniform, a fit comes
#' back, and the retention step then finds no `Q` on any cell and reports the
#' user's own missing data to them as a package defect
#' (gcol33/tulpa#613).
#'
#' `missing_response = TRUE` is for the nested-Laplace doors, whose kernels
#' mask a row with an NA response (`builtin_row_missing`): the row's linear
#' predictor is read, its likelihood term is absent. NaN and Inf are refused
#' there too, and so is a response that is NA on every row.
#'
#' @param y,X Response vector and design matrix.
#' @param n_trials Binomial denominators, or `NULL` (defaults to 1 per row).
#' @param where Caller name for the error message.
#' @param missing_response Whether an NA response marks a masked row.
#' @return List `list(N, n_trials)` with `n_trials` coerced to a length-`N`
#'   integer vector.
#' @noRd
.validate_glm_design <- function(y, X, n_trials, where,
                                 missing_response = FALSE) {
  N <- length(y)
  if (N == 0L) stop(where, ": `y` is empty.", call. = FALSE)
  if (!is.matrix(X)) {
    stop(where, ": `X` must be a numeric matrix.", call. = FALSE)
  }
  if (nrow(X) != N) {
    stop(sprintf("%s: nrow(X) (%d) must equal length(y) (%d).",
                 where, nrow(X), N), call. = FALSE)
  }
  n_trials <- if (is.null(n_trials)) rep(1L, N) else .integer_n_trials(n_trials)
  if (length(n_trials) != N) {
    stop(sprintf("%s: length(n_trials) (%d) must equal length(y) (%d).",
                 where, length(n_trials), N), call. = FALSE)
  }
  if (anyNA(n_trials)) {
    stop(where, ": `n_trials` must be non-NA integers.", call. = FALSE)
  }
  .assert_finite_model_inputs(X, y, n_trials = n_trials, where = where,
                              missing_response = missing_response)
  list(N = N, n_trials = n_trials)
}


#' Validate a 0-based/1-based random-effect index against its group count
#'
#' `re_idx` addresses one grouping factor: `0` marks "no random effect" and
#' `1..n_re_groups` a group. An out-of-range id would index out of bounds in the
#' C++ kernel, so bound it in R.
#'
#' @param re_idx Per-observation group index (length `N`).
#' @param n_re_groups Number of groups.
#' @param N Expected length.
#' @param where Caller name for the error message.
#' @return `re_idx` coerced to an integer vector.
#' @noRd
.validate_re_idx <- function(re_idx, n_re_groups, N, where) {
  if (length(re_idx) != N) {
    stop(sprintf("%s: length(re_idx) (%d) must equal length(y) (%d).",
                 where, length(re_idx), N), call. = FALSE)
  }
  .check_count(n_re_groups, "n_re_groups", min = 0L)
  if (is.factor(re_idx)) re_idx <- as.integer(re_idx)
  if (!.valid_integer_vector(re_idx, 0L, n_re_groups)) {
    stop(where, ": `re_idx` must contain integers in [0, n_re_groups = ",
         n_re_groups, "] (0 = no random effect).", call. = FALSE)
  }
  as.integer(re_idx)
}


#' Pack an RE term's covariance specification for the C++ kernel
#'
#' Maps one `re_list` element to the value the multi-term Laplace kernels
#' consume: a length-`n_coefs` marginal-SD vector for a diagonal / uncorrelated
#' term, or a packed lower-triangular Cholesky of length
#' `n_coefs (n_coefs + 1) / 2` for a correlated one. A correlated term is
#' signalled by `r$L` (a lower-triangular Cholesky factor, `Sigma = L L'`) or
#' `r$cov` (the covariance matrix); when present these take precedence over
#' `r$sigma`.
#'
#' @param r One element of a `re_list` (see [tulpa_laplace()]).
#' @return The packed numeric vector.
#' @noRd
.re_cov_pack <- function(r) {
  nc <- r$n_coefs %||% 1L

  if (!is.null(r$L) || !is.null(r$cov)) {
    L <- as.matrix(r$L %||% r$cov)
    if (nrow(L) != nc || ncol(L) != nc) {
      stop(sprintf("RE term `L`/`cov` must be %d x %d (n_coefs); got %d x %d.",
                   nc, nc, nrow(L), ncol(L)), call. = FALSE)
    }
    if (!is.numeric(L) || any(!is.finite(L))) {
      stop("RE term `L`/`cov` must be finite and numeric.", call. = FALSE)
    }
    if (is.null(r$L)) {
      if (!isSymmetric(L, check.attributes = FALSE)) {
        stop("RE term `cov` must be symmetric positive definite.", call. = FALSE)
      }
      L <- t(chol(L))
    } else if (any(L[upper.tri(L)] != 0) || any(diag(L) <= 0)) {
      stop("RE term `L` must be lower triangular with positive diagonal.",
           call. = FALSE)
    }
    # Column-major lower-triangular packing, unpacked by the C++ kernel as
    # L[r, c] = pack[idx] over columns c = 1..nc, rows r = c..nc.
    return(L[lower.tri(L, diag = TRUE)])
  }

  # Diagonal (uncorrelated) covariance: per-coefficient marginal SD.
  sig <- r$sigma
  if (length(sig) == 1L && nc > 1L) sig <- rep(sig, nc)
  if (length(sig) != nc || !is.numeric(sig) || any(!is.finite(sig) | sig <= 0)) {
    stop("RE term `sigma` must supply positive finite SDs, one per coefficient ",
         "or one shared SD.", call. = FALSE)
  }
  sig
}


#' Dispatch spatial Laplace to the correct C++ backend
#'
#' `weights` is the per-observation likelihood weight. It reaches the same
#' `BuiltinFamilyResponse::weights` channel the non-spatial route uses, which
#' scales each row's log-density, score and Fisher curvature by the same `w_i`,
#' so the mode these kernels return and the marginal precision
#' `.marginal_H_beta_*()` builds at it describe one model.
#'
#' `beta_prior` is the normalized fixed-effect prior
#' (`.normalize_beta_prior()`), `NULL` for the engine default. The SPDE kernels
#' carry it on their arm; the other spatial kernels hold the engine default
#' and refuse a supplied one.
#' @noRd
dispatch_laplace_spatial <- function(y, n_trials, X, re_idx, n_re_groups,
                                     sigma_re, spatial, family, phi,
                                     max_iter, tol, n_threads, offset = NULL,
                                     weights = NULL, beta_prior = NULL) {

  spatial_type <- spatial$type
  if (!is.null(beta_prior) && !identical(spatial_type, "spde")) {
    stop(sprintf(paste0(
      "`beta_prior` is not supported on the spatial Laplace path for a '%s' ",
      "field. Its solver uses the engine default fixed-effect prior; drop ",
      "`beta_prior`, or use NUTS for a custom fixed-effect prior under a ",
      "spatial field."), spatial_type), call. = FALSE)
  }
  off_arg <- if (is.null(offset)) NULL else as.numeric(offset)
  wt_arg  <- if (is.null(weights)) NULL else as.numeric(weights)
  # The two kernels called directly below take the SD for the variance
  # families; the `laplace_*_at()` helpers convert at their own kernel call.
  phi_kernel <- .phi_to_kernel(family, phi)

  # The conditional kernels gather the field at each row's unit or location;
  # a restricted field enters through its projector, which the multi-block
  # driver reads.
  if (isTRUE(spatial$rsr)) {
    if (!is.null(weights)) {
      stop("Observation `weights` are not read by the multi-block driver a ",
           "restricted field (spatial_rsr()) is solved by; drop `weights`.",
           call. = FALSE)
    }
    return(laplace_rsr_at(
      y = y, n_trials = n_trials, X = X, spatial = spatial,
      family = family, phi = phi,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
      max_iter = max_iter, tol = tol, n_threads = n_threads, offset = offset))
  }

  if (spatial_type %in% c("icar", "car")) {
    adj <- spatial$adjacency
    adj_sparse <- adjacency_to_csr_tulpa(adj)

    cpp_laplace_fit_spatial(
      y = as.numeric(y), n = as.integer(n_trials), X = X,
      re_idx = as.numeric(re_idx), n_re_groups = as.integer(n_re_groups),
      sigma_re = sigma_re,
      spatial_idx = as.integer(spatial$spatial_idx %||% seq_len(nrow(adj))),
      n_spatial_units = as.integer(nrow(adj)),
      adj_row_ptr = as.integer(adj_sparse$row_ptr),
      adj_col_idx = as.integer(adj_sparse$col_idx),
      n_neighbors = as.integer(adj_sparse$n_neighbors),
      tau_spatial = 1.0,
      family = family, phi = phi_kernel,
      max_iter = as.integer(max_iter), tol = tol,
      n_threads = as.integer(n_threads),
      offset_nullable = off_arg,
      weights_nullable = wt_arg
    )
  } else if (spatial_type == "bym2") {
    adj <- spatial$adjacency
    adj_sparse <- adjacency_to_csr_tulpa(adj)

    cpp_laplace_fit_bym2(
      y = as.numeric(y), n = as.integer(n_trials), X = X,
      re_idx = as.numeric(re_idx), n_re_groups = as.integer(n_re_groups),
      sigma_re = sigma_re,
      spatial_idx = as.integer(spatial$spatial_idx %||% seq_len(nrow(adj))),
      n_spatial_units = as.integer(nrow(adj)),
      adj_row_ptr = as.integer(adj_sparse$row_ptr),
      adj_col_idx = as.integer(adj_sparse$col_idx),
      n_neighbors = as.integer(adj_sparse$n_neighbors),
      sigma_spatial = 1.0, rho = 0.5,
      scale_factor = spatial$scale_factor %||% 1.0,
      node_prec_nullable = spatial$node_prec,
      family = family, phi = phi_kernel,
      max_iter = as.integer(max_iter), tol = tol,
      n_threads = as.integer(n_threads),
      offset_nullable = off_arg,
      weights_nullable = wt_arg
    )
  } else if (spatial_type == "spde") {
    # SPDE Laplace at fixed hyperparameters (uses spec's prior modes), with an
    # optional iid RE block threaded into the [beta, re, w_mesh] latent layout.
    # Nested integration over (range, sigma) is opt-in via fit_spde().
    laplace_spde_at(
      y = y, n_trials = n_trials, X = X, spatial = spatial,
      family = family, phi = phi,
      range = NULL, sigma = NULL,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
      max_iter = max_iter, tol = tol, n_threads = n_threads,
      offset = offset, weights = weights, beta_prior = beta_prior
    )
  } else if (spatial_type == "gp") {
    # NNGP Laplace at fixed hyperparameters, with an optional iid RE block
    # threaded into cpp_laplace_fit_gp's [beta, re, w_gp] latent layout.
    laplace_gp_at(
      y = y, n_trials = n_trials, X = X, spatial = spatial,
      family = family, phi = phi,
      sigma2_gp = NULL, phi_gp = NULL,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
      max_iter = max_iter, tol = tol, n_threads = n_threads,
      offset = offset, weights = weights
    )
  } else if (spatial_type == "car_proper") {
    # Proper-CAR Laplace at a fixed (tau, rho), the conditional counterpart of
    # the nested CAR_proper integrator (same make_car_proper_latent_blocks
    # factory). tau / rho default from the spec; recorded on the result.
    laplace_car_proper_at(
      y = y, n_trials = n_trials, X = X, spatial = spatial,
      family = family, phi = phi, tau = NULL, rho = NULL,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
      max_iter = max_iter, tol = tol, n_threads = n_threads,
      offset = offset, weights = weights
    )
  } else if (spatial_type == "hsgp") {
    # HSGP Laplace at a fixed (sigma2, lengthscale), the conditional counterpart
    # of the nested HSGP integrator (same make_hsgp_block basis). Defaults from
    # the spec; recorded on the result.
    laplace_hsgp_at(
      y = y, n_trials = n_trials, X = X, spatial = spatial,
      family = family, phi = phi, sigma2 = NULL, lengthscale = NULL,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
      max_iter = max_iter, tol = tol, n_threads = n_threads,
      offset = offset, weights = weights
    )
  } else {
    stop(sprintf("Spatial type '%s' not yet supported in Laplace", spatial_type),
         call. = FALSE)
  }
}


# The hyperparameters a conditional-Laplace spatial fit holds its field at:
# the values its kernel was run at (recorded on the fit `fit` where the kernel
# takes them from the spec), named as the field block's outer-grid axes. NULL
# for a field the conditional door does not fix this way.
.laplace_field_theta <- function(sp, fit = list()) {
  switch(tolower(sp$type %||% ""),
    gp   = c(sigma2 = fit$sigma2_gp %||% sp$sigma2_gp %||% 1,
             phi_gp = fit$phi_gp %||% sp$phi_gp %||% 1),
    hsgp = c(sigma2 = fit$sigma2 %||% sp[["sigma2"]] %||% 1,
             lengthscale = fit$lengthscale %||% sp[["lengthscale"]] %||% 1),
    icar = , car = c(tau = 1),
    bym2 = c(sigma = 1, rho = 0.5),
    car_proper = c(tau = fit$tau %||% sp[["tau"]] %||% 1,
                   rho = fit$rho %||% sp[["rho"]] %||%
                     mean(sp[["rho_bounds"]] %||% c(0, 1))),
    NULL)
}

# A restricted field (spatial_rsr()) at the conditional door's fixed
# hyperparameters (`.laplace_field_theta()`). Observation i receives
# (P z)[unit_i], P the projector orthogonal to the restricted design, and the
# multi-block driver reads the field through that projector
# (block_projector.h), so the fit is that driver's solve on a one-row grid at
# those hyperparameters: the nested restricted fit evaluated at one point. The
# mode is [beta | random effects | z]; H_beta is the marginal fixed-effect
# precision of that cell under the inner Gaussian's constraint.
laplace_rsr_at <- function(y, n_trials, X, spatial, family = "binomial",
                           phi = 1.0, re_idx = NULL, n_re_groups = 0L,
                           sigma_re = 1.0, max_iter = 100L, tol = 1e-6,
                           n_threads = 1L, offset = NULL) {
  theta <- .laplace_field_theta(spatial)
  if (is.null(theta)) {
    stop(sprintf("A restricted '%s' field is not fitted by conditional Laplace.",
                 spatial$type), call. = FALSE)
  }
  blk <- .spatial_spec_to_nl_prior(spatial)
  for (nm in names(theta)) blk[[paste0(nm, "_grid")]] <- theta[[nm]]
  cargs <- .nl_kernel_args(
    y = y, n_trials = n_trials, X = X, offset = offset,
    re_idx = re_idx %||% rep(0L, length(y)), n_re_groups = n_re_groups,
    sigma_re = sigma_re, family = family, phi = phi, max_iter = max_iter,
    tol = tol, n_threads = n_threads, store_Q = TRUE, fitted_var = FALSE)
  res <- .nl_solve_cells(cargs, list(blk), matrix(theta, nrow = 1L))
  res <- .nl_attach_grid_hessians(res, ncol(X))
  out <- list(mode = as.numeric(res$modes[1L, ]),
              log_marginal = as.numeric(res$log_marginal[1L]),
              converged = isTRUE(as.logical(res$converged[1L] %||% TRUE)),
              n_iter = as.integer(res$n_iter[1L] %||% NA_integer_),
              H_beta = res$grid_hessians[[1L]])
  if (identical(tolower(spatial$type), "gp")) {
    out$sigma2_gp <- theta[["sigma2"]]
    out$phi_gp <- theta[["phi_gp"]]
  } else if (identical(tolower(spatial$type), "car_proper")) {
    out[names(theta)] <- as.list(theta)
  }
  out
}


#' SPDE Laplace at given hyperparameters
#'
#' Single-point Laplace approximation for an SPDE spatial field at a fixed
#' (range, sigma). Used by both `dispatch_laplace_spatial` (single-point
#' path) and `fit_spde` (single-point branch) so the call site stays a
#' single source of truth.
#'
#' @param y Response vector.
#' @param n_trials Trial sizes (binomial).
#' @param X Fixed-effects design matrix.
#' @param spatial A `tulpa_spatial` object of type `"spde"`.
#' @param family Distribution family.
#' @template phi
#' @param range Spatial range (NULL -> use `spatial$prior_range[1]`).
#' @param sigma Marginal SD (NULL -> use `spatial$prior_sigma[1]`).
#' @param max_iter Newton iterations.
#' @param tol Newton tolerance.
#' @param n_threads OpenMP threads.
#' @param weights Optional per-observation likelihood weights (length
#'   `length(y)`), scaling each row's log-density, score and Fisher curvature.
#' @param beta_prior Normalized fixed-effect prior (`.normalize_beta_prior()`,
#'   per-coefficient `mean` / `sd` of length `ncol(X)`), `NULL` for the engine
#'   default.
#' @return The raw `cpp_laplace_fit_spde` result list (mode, log_det_Q,
#'   log_marginal, n_iter, converged), augmented with `range`, `sigma`,
#'   and the spatial spec for downstream prediction.
#' @noRd
laplace_spde_at <- function(y, n_trials, X, spatial,
                             family = "binomial", phi = 1.0,
                             range = NULL, sigma = NULL,
                             re_idx = NULL, n_re_groups = 0L, sigma_re = 1.0,
                             max_iter = 100L, tol = 1e-6, n_threads = 1L,
                             offset = NULL, weights = NULL, beta_prior = NULL) {
  if (is.null(range)) range <- spatial$prior_range[1]
  if (is.null(sigma)) sigma <- spatial$prior_sigma[1]

  # Fractional nu: the covariance-based rational SPDE (Bolin, Simas & Xiong
  # 2024) with BRASIL coefficients. Assembled in R and solved by the
  # precomputed C++ fit; the integer branch below is the exact
  # FEM construction. Both branches return the same [beta (p), re (n_re_groups),
  # mesh (n_mesh)] mode layout, so the beta / spatial_effects split is shared.
  if (.spde_nu_is_fractional(spatial$nu)) {
    result <- .spde_laplace_fractional_at(
      y = y, n_trials = n_trials, X = X, spatial = spatial,
      family = family, phi = phi, range = range, sigma = sigma,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re,
      max_iter = max_iter, tol = tol, n_threads = n_threads, offset = offset,
      weights = weights, beta_prior = beta_prior,
      order = .spde_rational_order(spatial)
    )
  } else {
    .kt <- .spde_kappa_tau(range, sigma, spatial$nu)
    kappa <- .kt$kappa
    tau_spde <- .kt$tau_spde
    alpha <- as.integer(round(spatial$nu)) + 1L
    rat <- rational_spde_coefficients(spatial$nu)

    # iid RE block laid out between beta and the mesh field. No RE -> zero dims.
    if (is.null(re_idx)) re_idx <- rep(0L, length(y))

    result <- cpp_laplace_fit_spde(
      y = as.numeric(y),
      n_trials = as.integer(n_trials %||% rep(1L, length(y))),
      X = as.matrix(X),
      re_idx = as.numeric(re_idx),
      n_re_groups = as.integer(n_re_groups),
      sigma_re = sigma_re,
      A_x = spatial$A_x, A_i = spatial$A_i, A_p = spatial$A_p,
      n_obs = length(y), n_mesh = spatial$n_mesh,
      C0_diag = spatial$C0_diag,
      G1_x = spatial$G1_x, G1_i = spatial$G1_i, G1_p = spatial$G1_p,
      kappa = kappa, tau_spde = tau_spde,
      family = family, phi = .phi_to_kernel(family, phi), alpha = alpha,
      max_iter = as.integer(max_iter), tol = tol,
      n_threads = as.integer(n_threads),
      rational_poles_nullable = if (!rat$is_integer) rat$poles else NULL,
      rational_weights_nullable = if (!rat$is_integer) rat$weights else NULL,
      offset_nullable = if (is.null(offset)) NULL else as.numeric(offset),
      weights_nullable = if (is.null(weights)) NULL else as.numeric(weights),
      beta_prior = beta_prior
    )

    result$range <- range
    result$sigma <- sigma
    result$spatial <- spatial
    # The record this one cell is solved again from when its latent posterior
    # is drawn (`.field_cell_solve()`): the grid kernel at (range, sigma). The
    # grid kernel takes no observation weights, so a weighted fit has none.
    if (is.null(weights)) {
      result$field_solve <- .nl_field_solve_record("spde", list(
        re_idx = re_idx, n_re_groups = as.integer(n_re_groups),
        sigma_re = sigma_re, max_iter = as.integer(max_iter), tol = tol,
        beta_prior = beta_prior))
    }
  }

  # Split the mode into fixed effects and the mesh field so every caller (the
  # fit_spde single-point branch and the nested CCD refit) reads beta /
  # spatial_effects directly instead of re-slicing the mode.
  p <- ncol(X)
  mesh_start <- p + as.integer(n_re_groups)
  result$beta <- result$mode[seq_len(p)]
  result$spatial_effects <-
    result$mode[(mesh_start + 1L):(mesh_start + spatial$n_mesh)]
  result
}


#' Map a spatial_gp covariance spec to the engine's cov_type code
#'
#' One code per kernel, read identically by every path that forms a covariance
#' from it -- the Laplace NNGP scatter, the Polya-Gamma sweep, the exact-NUTS
#' NNGP/SVC kernels and the field predictor (`tulpa::CovType` in
#' `inst/include/tulpa/types.h`, dispatched by `cov_value` in
#' `inst/include/tulpa/cov_kernel.h`): 0 = exponential, 1 = Matern(nu = 1.5),
#' 4 = Matern(nu = 2.5). The smoothness travels IN the code, so no path has to
#' read a `nu` beside it to know which kernel it is evaluating. Anything else is
#' rejected here rather than silently fitted as a different covariance.
#'
#' @noRd
gp_cov_type <- function(spatial) {
  cov <- spatial$cov %||% "exponential"
  if (cov == "exponential") return(0L)
  if (cov == "matern") {
    nu <- spatial$nu %||% 1.5
    if (isTRUE(all.equal(nu, 1.5))) return(1L)
    if (isTRUE(all.equal(nu, 2.5))) return(4L)
    stop("NNGP supports Matern with nu in {1.5, 2.5}; ",
         "got nu = ", format(nu), ". Set nu = 1.5 or 2.5.",
         call. = FALSE)
  }
  stop(sprintf(
    "NNGP supports cov in {'exponential','matern'}; got '%s'. ", cov),
    call. = FALSE)
}

#' NNGP Laplace at given hyperparameters
#'
#' Single-point Laplace approximation for a Matern/exponential GP spatial
#' field at fixed (sigma2_gp, phi_gp). Used by `dispatch_laplace_spatial`
#' when `spatial$type == "gp"`. The neighbor structure is read straight
#' off the validated spec -- call `validate_gp(spatial, data)` first if
#' constructing manually.
#'
#' @param y Response vector.
#' @param n_trials Trial sizes (binomial).
#' @param X Fixed-effects design matrix.
#' @param spatial A `tulpa_gp` spec, validated (i.e., `neighbor_info` populated).
#' @param family Distribution family.
#' @template phi
#' @param sigma2_gp Marginal variance (NULL -> 1.0).
#' @param phi_gp Range / decay parameter (NULL -> 1.0).
#' @param max_iter Newton iterations.
#' @param tol Newton tolerance.
#' @param n_threads OpenMP threads.
#' @param weights Optional per-observation likelihood weights (length
#'   `length(y)`), scaling each row's log-density, score and Fisher curvature.
#' @return The raw `cpp_laplace_fit_gp` result list, augmented with
#'   `sigma2_gp`, `phi_gp`, and the spatial spec.
#' @noRd
laplace_gp_at <- function(y, n_trials, X, spatial,
                           family = "binomial", phi = 1.0,
                           sigma2_gp = NULL, phi_gp = NULL,
                           re_idx = NULL, n_re_groups = 0L, sigma_re = 1.0,
                           max_iter = 100L, tol = 1e-6, n_threads = 1L,
                           offset = NULL, weights = NULL) {
  if (is.null(spatial$neighbor_info)) {
    stop("spatial_gp() spec is unvalidated (neighbor_info is NULL). ",
         "Call validate_gp(spatial, data) first, or fit through tulpa() ",
         "which validates automatically.", call. = FALSE)
  }
  if (is.null(sigma2_gp)) sigma2_gp <- spatial$sigma2_gp %||% 1.0
  if (is.null(phi_gp))    phi_gp    <- spatial$phi_gp    %||% 1.0

  cov_type <- gp_cov_type(spatial)
  ni <- spatial$neighbor_info
  n_spatial <- spatial$n_spatial %||% nrow(spatial$unique_coords)
  nn <- spatial$nn %||% ncol(ni$nn_idx)

  # nn_order in cpp_laplace_fit_gp expects 0-based indexing, matching the
  # convention in test-gpu-nngp.R. spatial_gp() stores order_idx as 1-based.
  nn_order_0 <- as.integer((ni$nn_order %||% seq_len(n_spatial)) - 1L)

  # iid RE block laid out between beta and the GP field (cpp_laplace_fit_gp's
  # n_re_groups > 0 path). No RE -> zero dims.
  result <- do.call(cpp_laplace_fit_gp, c(
    .laplace_at_common(y, n_trials, X, re_idx, n_re_groups, sigma_re, family, phi,
                       max_iter, tol, n_threads, offset, weights),
    list(coords = as.matrix(spatial$unique_coords),
         nn_idx = as.matrix(ni$nn_idx),
         nn_dist = as.matrix(ni$nn_dist),
         nn_order = nn_order_0,
         n_spatial = as.integer(n_spatial),
         nn = as.integer(nn),
         sigma2_gp = sigma2_gp,
         phi_gp = phi_gp,
         cov_type = cov_type,
         # Per-obs 1-based location index so repeated coordinates share one
         # field node (n_spatial unique locations < N). NULL keeps the identity
         # map.
         obs_to_loc_nullable = if (is.null(spatial$obs_to_loc)) NULL else
           as.integer(spatial$obs_to_loc))))

  result$sigma2_gp <- sigma2_gp
  result$phi_gp <- phi_gp
  result$spatial <- spatial
  result
}


#' Proper-CAR Laplace at given hyperparameters
#'
#' Single-point Laplace for a proper-CAR areal field at a fixed `(tau, rho)`,
#' the conditional counterpart of the nested CAR_proper integrator. Reuses the
#' shared `make_car_proper_latent_blocks` factory + dense spec solver via
#' `cpp_laplace_fit_car_proper`, so the mode + log-marginal equal the nested
#' kernel at that one grid cell. `tau` / `rho` default to the spec's fields (or
#' `tau = 1`, `rho` = midpoint of the eigenvalue-derived `rho_bounds`) and are
#' recorded on the result.
#' @noRd
laplace_car_proper_at <- function(y, n_trials, X, spatial,
                                  family = "binomial", phi = 1.0,
                                  tau = NULL, rho = NULL,
                                  re_idx = NULL, n_re_groups = 0L, sigma_re = 1.0,
                                  max_iter = 100L, tol = 1e-6, n_threads = 1L,
                                  offset = NULL, weights = NULL) {
  adj <- spatial$adjacency
  if (is.null(adj)) stop("car_proper spec needs an `adjacency`.", call. = FALSE)
  n_units <- nrow(as.matrix(adj))
  csr <- adjacency_to_csr_tulpa(adj)
  # Exact extraction: `spatial$rho` would partial-match `rho_bounds` (length 2).
  if (is.null(tau)) tau <- spatial[["tau"]] %||% 1.0
  if (is.null(rho)) rho <- spatial[["rho"]] %||% mean(spatial[["rho_bounds"]] %||% c(0, 1))

  result <- do.call(cpp_laplace_fit_car_proper, c(
    .laplace_at_common(y, n_trials, X, re_idx, n_re_groups, sigma_re, family, phi,
                       max_iter, tol, n_threads, offset, weights),
    list(spatial_idx = as.integer(spatial$spatial_idx %||% seq_len(n_units)),
         n_spatial_units = as.integer(n_units),
         adj_row_ptr = as.integer(csr$row_ptr),
         adj_col_idx = as.integer(csr$col_idx),
         n_neighbors = as.integer(csr$n_neighbors),
         tau_spatial = as.numeric(tau),
         rho = as.numeric(rho))))
  result$tau <- tau
  result$rho <- rho
  result$spatial <- spatial
  result
}


#' HSGP Laplace at given hyperparameters
#'
#' Single-point Laplace for a Hilbert-space GP field at a fixed
#' `(sigma2, lengthscale)`, the conditional counterpart of the nested HSGP
#' integrator. Reuses the shared `make_hsgp_block` factory + dense spec solver
#' (DENSE_BASIS scatter) via `cpp_laplace_fit_hsgp`, so the mode equals the
#' nested kernel at that one grid cell. `sigma2` / `lengthscale` default to the
#' spec's fields (or `1`) and are recorded on the result.
#' @noRd
laplace_hsgp_at <- function(y, n_trials, X, spatial,
                            family = "binomial", phi = 1.0,
                            sigma2 = NULL, lengthscale = NULL,
                            re_idx = NULL, n_re_groups = 0L, sigma_re = 1.0,
                            max_iter = 100L, tol = 1e-6, n_threads = 1L,
                            offset = NULL, weights = NULL) {
  cm <- spatial$coords_matrix
  if (is.null(cm)) {
    stop("spatial_gp(approx='hsgp') spec is unvalidated (coords_matrix is NULL). Call ",
         "validate_hsgp(spatial, data) first, or fit through tulpa() which ",
         "validates automatically.", call. = FALSE)
  }
  # Exact extraction: `spatial$c` would partial-match `coords_matrix`.
  basis <- cpp_hsgp_basis_2d(as.matrix(cm), as.integer(spatial[["m"]]),
                             as.numeric(spatial[["c"]]))
  if (is.null(sigma2))      sigma2      <- spatial[["sigma2"]]      %||% 1.0
  if (is.null(lengthscale)) lengthscale <- spatial[["lengthscale"]] %||% 1.0

  result <- do.call(cpp_laplace_fit_hsgp, c(
    .laplace_at_common(y, n_trials, X, re_idx, n_re_groups, sigma_re, family, phi,
                       max_iter, tol, n_threads, offset, weights),
    list(phi_basis = basis$phi_basis,
         lambda_eig = basis$lambda_eig,
         kernel = .hsgp_kernel_code(.hsgp_spec_kernel(spatial)),
         sigma2 = as.numeric(sigma2),
         lengthscale = as.numeric(lengthscale))))
  result$sigma2      <- sigma2
  result$lengthscale <- lengthscale
  result$phi_basis   <- basis$phi_basis
  result$lambda_eig  <- basis$lambda_eig
  result$spatial     <- spatial
  result
}


#' Convert adjacency matrix to CSR for tulpa C++
#' @noRd
adjacency_to_csr_tulpa <- function(adj) {
  if (inherits(adj, "sparseMatrix")) adj <- as.matrix(adj)
  n <- nrow(adj)
  row_ptr <- integer(n + 1)
  col_idx <- integer(0)
  n_neighbors <- integer(n)
  for (i in seq_len(n)) {
    neighbors <- which(adj[i, ] != 0)
    neighbors <- neighbors[neighbors != i]   # never list a node as its own neighbour
    n_neighbors[i] <- length(neighbors)
    col_idx <- c(col_idx, neighbors - 1L)
    row_ptr[i + 1] <- row_ptr[i] + length(neighbors)
  }
  list(row_ptr = row_ptr, col_idx = col_idx, n_neighbors = n_neighbors)
}

# The arguments every compiled single-field Laplace entry takes the same way:
# the response, design, random-effect block, family and solver settings. A
# missing `re_idx` is no random-effect group on any row.
.laplace_at_common <- function(y, n_trials, X, re_idx, n_re_groups, sigma_re,
                               family, phi, max_iter, tol, n_threads, offset,
                               weights) {
  list(
    y = as.numeric(y), n = as.integer(n_trials %||% rep(1L, length(y))),
    X = as.matrix(X),
    re_idx = as.numeric(re_idx %||% rep(0L, length(y))),
    n_re_groups = as.integer(n_re_groups), sigma_re = sigma_re,
    family = family, phi = .phi_to_kernel(family, phi),
    max_iter = as.integer(max_iter), tol = tol, n_threads = as.integer(n_threads),
    offset_nullable = if (is.null(offset)) NULL else as.numeric(offset),
    weights_nullable = if (is.null(weights)) NULL else as.numeric(weights)
  )
}
