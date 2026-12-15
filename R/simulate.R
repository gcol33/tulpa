#' @importFrom stats rbinom rpois rgamma rexp terms rnorm rnbinom rbeta rcauchy
NULL

#' Simulate data from a tulpa model
#'
#' @description
#' Generic simulator that dispatches through a `tulpa_family`'s `simulate_fn`.
#' Given a model spec (formula + family + data) and a parameter vector or a
#' fitted model, generate one or more synthetic response datasets.
#'
#' Used internally by [prior_predict()] and exposed for posterior predictive
#' checks, simulation-based calibration, and what-if analyses with fixed
#' parameters.
#'
#' @param formula A model formula, or list of formulas keyed by process name.
#' @param family A `tulpa_family` object (see [tulpa_family()]).
#' @param data Data frame with covariates and grouping factors. The response
#'   column may be absent or NA; it is not read.
#' @param theta One of:
#'   - A named list with `beta` (numeric or list per process), `u` (list of RE
#'     blocks, one per RE term per process, each an `n_groups x n_coefs`
#'     matrix; a vector of length `n_groups` is accepted for a
#'     single-coefficient term; not needed for a model without random
#'     effects), `extras` (named list of family-specific extras like `phi`,
#'     `sigma_y`).
#'   - A `tulpa_fit` object: each simulation takes one posterior draw of the
#'     fixed effects and, paired with it, of the FITTED random effects (read
#'     through the same accessor as [ranef()] and [posterior_predict()]). The
#'     data are therefore simulated conditional on the fitted groups: every
#'     level of a grouping variable in `data` must be one the fit estimated
#'     (matched by level), and a fit that carries no random-effect posterior
#'     is an error rather than a set of zero effects. To simulate NEW groups,
#'     pass `theta` as a list with `u` drawn for them. Each family extra
#'     uses the draw of the same name. In named lists of draw blocks,
#'     row names identify draws. Unlabelled blocks follow the stored order.
#'     The simulator reports which extras
#'     lack a draw and samples those from their family priors.
#'   - `NULL`: equivalent to a single prior draw (shortcut).
#' @param n_sims Number of simulated datasets. When `theta` is a fit, draws are
#'   subsampled (or recycled) to `n_sims`. Default 1.
#' @param priors Used only if `theta = NULL`; default `tulpa_priors()`.
#' @param seed Optional integer seed.
#' @param ... Passed to `family$simulate_fn`.
#'
#' @return A `tulpa_simulate` object: list with `y` (length-`n_sims` list of
#'   simulated responses), `theta` (parameters used per sim), `linpred`,
#'   `family`, `n_sims`, `n_obs`.
#'
#' @examples
#' fam <- tulpa_family(
#'   name = "gaussian",
#'   simulate_fn = function(eta, params, n_obs, ...) {
#'     rnorm(n_obs, eta[[1]], params$sigma_y)
#'   },
#'   extra_params = list(sigma_y = prior_half_normal(1))
#' )
#' df <- data.frame(y = rep(0, 20), x = rnorm(20))
#' theta <- list(
#'   beta = list(y = c(0.5, 1.0)),
#'   u = list(y = list()),
#'   extras = list(sigma_y = 0.5)
#' )
#' sim <- tulpa_simulate(y ~ x, fam, df, theta = theta, n_sims = 3, seed = 1)
#' length(sim$y)  # 3
#'
#' @export
tulpa_simulate <- function(formula, family, data,
                           theta = NULL, n_sims = 1L,
                           priors = NULL, seed = NULL, ...) {

  .seed_scoped(seed)

  validate_family(family)
  n_sims <- .check_count(n_sims, "n_sims")

  theta_source <- classify_theta(theta)
  if (identical(theta_source, "null") && is.null(priors)) priors <- tulpa_priors()
  fit_source <- NULL
  sims <- .simulate_draws(formula, family, data, n_sims, "tulpa_simulate",
    function(s, built) {
      if (s == 1L && identical(theta_source, "fit")) {
        fit_source <<- if (.sim_fit_is_named_list(theta)) {
          .sim_named_source(theta$draws, built, family)
        } else .sim_fit_source(theta, built, n_sims)
      }
      switch(theta_source,
        "list" = validate_theta(theta, built, family),
        "fit"  = theta_from_fit(theta, s, built, family, fit_source),
        "null" = draw_theta_from_priors(built, priors, family)
      )
    }, ..., design_fit = if (identical(theta_source, "fit") &&
                              !.sim_fit_is_named_list(theta)) theta)

  structure(
    list(
      y = sims$y,
      theta = sims$theta,
      linpred = sims$linpred,
      family = family,
      n_sims = n_sims,
      n_obs = sims$n_obs,
      process_names = family$process_names
    ),
    class = "tulpa_simulate"
  )
}


# Shared banner printer for the simulate / prior-predictive summary objects:
# a title rule, the family and process names, one count line, and the obs
# count. Single source of truth for print.tulpa_simulate and
# print.tulpa_prior_predict, which differ only in the title and count line.
.print_draws_summary <- function(x, title, count_label, count_value) {
  cat(title, "\n", sep = "")
  cat(strrep("=", nchar(title)), "\n", sep = "")
  cat("Family:    ", x$family$name, "\n")
  cat("Processes: ", paste(x$process_names, collapse = ", "), "\n")
  cat(count_label, count_value, "\n")
  cat("Obs:       ", x$n_obs, "\n")
  invisible(x)
}

#' @rdname tulpa_simulate
#' @param x A `tulpa_simulate` object.
#' @export
print.tulpa_simulate <- function(x, ...) {
  .print_draws_summary(x, "tulpa simulated datasets", "Sims:      ", x$n_sims)
}


# ============================================================================
# Family helper: minimal R-side family for tests and simple cases
#
# Real model packages register richer families (linking to C++ LikelihoodSpec
# for sampling). For prior_predict / tulpa_simulate we only need the simulator
# plus structural metadata. Keeping the R-side contract small means model
# packages can attach `simulate_fn` to whatever family object they already use.
# ============================================================================

#' Construct a minimal tulpa_family for simulation
#'
#' @description
#' Lightweight constructor for a `tulpa_family` object that exposes the
#' contract required by [prior_predict()] and [tulpa_simulate()]. Model
#' packages (tulpaRatio, tulpaObs) register richer families that also link to
#' C++ likelihoods; this helper is for tests and simple custom families that
#' only need simulation.
#'
#' @param name Family name (character, length 1).
#' @param simulate_fn `function(eta, params, n_obs, ...)` returning a numeric
#'   vector of length `n_obs` (single-process) or a list of such vectors keyed
#'   by `process_names` (multi-process). `eta` is a list of linear predictors,
#'   one per process.
#' @param process_names Character vector. Defaults to `"y"` (single-process).
#' @param extra_params Named list of `tulpa_prior` objects for likelihood-
#'   specific scalar parameters (e.g., dispersion `phi`). Drawn at each
#'   prior-predictive iteration. Defaults to empty.
#' @param link_inv List of inverse-link functions per process; defaults to
#'   identity for every process. tulpa passes the raw linear predictor to
#'   `simulate_fn`, so most families implement the link inside `simulate_fn`
#'   (e.g., `mu = exp(eta)` for Poisson). The `link_inv` slot exists for
#'   families that prefer to keep the inverse-link separate.
#'
#' @return A `tulpa_family` object.
#'
#' @examples
#' fam <- tulpa_family(
#'   name = "poisson",
#'   simulate_fn = function(eta, params, n_obs, ...) {
#'     rpois(n_obs, exp(eta[[1]]))
#'   }
#' )
#'
#' @export
tulpa_family <- function(name,
                         simulate_fn,
                         process_names = "y",
                         extra_params = list(),
                         link_inv = NULL) {

  if (!is.character(name) || length(name) != 1L) {
    stop("`name` must be a single character string", call. = FALSE)
  }
  if (!is.function(simulate_fn)) {
    stop("`simulate_fn` must be a function", call. = FALSE)
  }
  .check_unique_labels(process_names, "process_names")
  if (length(extra_params) > 0L) {
    if (!is.list(extra_params) || is.null(names(extra_params))) {
      stop("`extra_params` must be a named list", call. = FALSE)
    }
    .check_unique_labels(names(extra_params), "extra_params")
    for (nm in names(extra_params)) {
      if (!inherits(extra_params[[nm]], "tulpa_prior")) {
        stop(sprintf("extra_params$%s must be a tulpa_prior object", nm),
             call. = FALSE)
      }
    }
  }
  if (is.null(link_inv)) {
    link_inv <- stats::setNames(rep(list(identity), length(process_names)),
                                process_names)
  } else {
    if (!is.list(link_inv) || length(link_inv) != length(process_names) ||
        (!is.null(names(link_inv)) && !setequal(names(link_inv), process_names))) {
      stop("`link_inv` must have one entry per process", call. = FALSE)
    }
    for (f in link_inv) {
      if (!is.function(f)) stop("`link_inv` entries must be functions",
                                call. = FALSE)
    }
    if (is.null(names(link_inv))) names(link_inv) <- process_names
    link_inv <- link_inv[process_names]
  }

  structure(
    list(
      name = name,
      simulate_fn = simulate_fn,
      process_names = process_names,
      extra_params = extra_params,
      link_inv = link_inv
    ),
    class = "tulpa_family"
  )
}

#' @rdname tulpa_family
#' @param x A `tulpa_family`.
#' @param ... Ignored.
#' @export
print.tulpa_family <- function(x, ...) {
  cat("tulpa family '", x$name, "'\n", sep = "")
  cat("  processes: ", paste(x$process_names, collapse = ", "), "\n", sep = "")
  for (nm in names(x$extra_params)) {
    cat("  ", nm, " ~ ", format(x$extra_params[[nm]]), "\n", sep = "")
  }
  if (length(x$link_inv)) {
    cat("  inverse links: ", paste(names(x$link_inv), collapse = ", "), "\n",
        sep = "")
  }
  invisible(x)
}


#' Validate a tulpa_family
#'
#' @param family Object to validate
#' @noRd
validate_family <- function(family) {
  if (!inherits(family, "tulpa_family")) {
    stop("`family` must be a tulpa_family object (see ?tulpa_family)",
         call. = FALSE)
  }
  required <- c("name", "simulate_fn", "process_names")
  miss <- setdiff(required, names(family))
  if (length(miss) > 0L) {
    stop("tulpa_family missing required slots: ",
         paste(miss, collapse = ", "), call. = FALSE)
  }
  if (!is.function(family$simulate_fn)) {
    stop("family$simulate_fn must be a function", call. = FALSE)
  }
  invisible(TRUE)
}


# ============================================================================
# Internal helpers shared by prior_predict and tulpa_simulate
# ============================================================================

# Normalize a formula or list-of-formulas argument against expected processes.
# Returns a named list of formulas keyed by process_names.
#' @keywords internal
# A simulator reads the data for its design only, so a response the data does
# not carry is filled with NA rather than refused by tulpa_build_model_data()
# ("Response 'y' not found in data"): the response is what is being simulated
# (gcol33/tulpa#898). Only bare-name response variables are filled.
.fill_absent_response <- function(formulas, data) {
  resp <- unique(unlist(lapply(formulas, function(f) {
    if (length(f) == 3L) all.vars(f[[2L]]) else character(0)
  }), use.names = FALSE))
  for (v in setdiff(resp, names(data))) data[[v]] <- rep(NA_real_, nrow(data))
  data
}

normalize_formulas <- function(formula, process_names) {
  n_proc <- length(process_names)
  if (inherits(formula, "formula")) {
    if (n_proc == 1L) {
      out <- list(formula)
      names(out) <- process_names
      return(out)
    }
    # Single formula for multi-process: replicate; model packages can override
    out <- rep(list(formula), n_proc)
    names(out) <- process_names
    return(out)
  }
  if (is.list(formula)) {
    if (length(formula) != n_proc) {
      stop(sprintf("formula list has %d entries but family has %d processes",
                   length(formula), n_proc), call. = FALSE)
    }
    if (is.null(names(formula))) {
      names(formula) <- process_names
    } else if (!setequal(names(formula), process_names)) {
      stop("formula list names must match family$process_names", call. = FALSE)
    }
    if (!all(vapply(formula, inherits, logical(1), "formula"))) {
      stop("All entries in formula list must be formulas", call. = FALSE)
    }
    return(formula[process_names])
  }
  stop("`formula` must be a formula or a named list of formulas", call. = FALSE)
}


# Sample a parameter vector from priors for one prior-predictive draw.
# Returns: list(beta = list per process, u = list of RE blocks per process,
#               sigma = list of sigma_re per process, extras = named list).
#' @keywords internal
draw_theta_from_priors <- function(built, priors, family) {
  process_names <- names(built)

  beta_list  <- vector("list", length(process_names))
  u_list     <- vector("list", length(process_names))
  sigma_list <- vector("list", length(process_names))
  names(beta_list) <- names(u_list) <- names(sigma_list) <- process_names

  for (k in seq_along(built)) {
    b <- built[[k]]
    beta_list[[k]] <- rprior(priors$beta, b$n_fixed)

    re_u <- vector("list", length(b$re_terms))
    re_sigma <- numeric(length(b$re_terms))
    for (j in seq_along(b$re_terms)) {
      sigma_j <- rprior(priors$sigma, 1)
      re_sigma[j] <- sigma_j
      n_groups <- b$re_terms[[j]]$n_groups
      n_coefs  <- b$re_terms[[j]]$n_coefs
      re_u[[j]] <- matrix(rnorm(n_groups * n_coefs, 0, sigma_j),
                          nrow = n_groups, ncol = n_coefs)
    }
    u_list[[k]] <- re_u
    sigma_list[[k]] <- re_sigma
  }

  extras <- list()
  for (nm in names(family$extra_params)) {
    extras[[nm]] <- rprior(family$extra_params[[nm]], 1)
  }

  list(beta = beta_list, u = u_list, sigma = sigma_list, extras = extras)
}


# Sample n iid values from a tulpa_prior. Centralizes the prior-distribution
# dispatch so prior_predict and tulpa_simulate stay in lockstep with priors.R.
#' @keywords internal
rprior <- function(prior, n) {
  d <- prior$distribution
  switch(d,
    normal      = rnorm(n, prior$mean, prior$sd),
    half_normal = abs(rnorm(n, 0, prior$sd)),
    half_cauchy = abs(stats::rcauchy(n, 0, prior$scale)),
    gamma       = rgamma(n, shape = prior$shape, rate = prior$rate),
    exponential = rexp(n, rate = prior$rate),
    beta        = stats::rbeta(n, prior$alpha, prior$beta),
    pc          = rexp(n, rate = prior$rate),
    stop("Unsupported prior distribution: ", d, call. = FALSE)
  )
}


# Build per-process linear predictors eta = X %*% beta + sum_j Z_j u_j
# Returns a named list of numeric vectors (one per process).
#' @keywords internal
build_eta <- function(built, theta, link_inv, apply_link = FALSE) {
  process_names <- names(built)
  eta <- vector("list", length(process_names))
  names(eta) <- process_names

  for (k in seq_along(built)) {
    b <- built[[k]]
    pname <- process_names[[k]]
    beta_k <- theta$beta[[pname]]
    eta_k <- as.numeric(b$X %*% beta_k) + (b$offset %||% 0)

    for (j in seq_along(b$re_terms)) {
      re <- b$re_terms[[j]]
      u_jk <- theta$u[[pname]][[j]]
      Z <- .re_term_Z(re, b$n_obs)
      eta_k <- eta_k + rowSums(Z * u_jk[re$group_idx, , drop = FALSE])
    }

    if (apply_link && !is.null(link_inv) && !is.null(link_inv[[pname]])) {
      eta_k <- link_inv[[pname]](eta_k)
    }
    eta[[k]] <- eta_k
  }
  eta
}


# Classify the source of theta to drive the dispatch in tulpa_simulate.
#' @keywords internal
classify_theta <- function(theta) {
  if (is.null(theta)) return("null")
  if (inherits(theta, "tulpa_fit")) return("fit")
  if (is.list(theta)) return("list")
  stop("`theta` must be NULL, a list, or a tulpa_fit object", call. = FALSE)
}


# Validate a user-supplied theta list against the parsed model structure.
#' @keywords internal
validate_theta <- function(theta, built, family) {
  process_names <- names(built)
  # `u` holds the random-effect blocks, so a model without random effects
  # has none to supply.
  has_re <- any(vapply(built, function(b) length(b$re_terms) > 0L, logical(1)))
  required <- c("beta", if (has_re) "u")
  miss <- setdiff(required, names(theta))
  if (length(miss) > 0L) {
    stop("`theta` missing required slots: ",
         paste(miss, collapse = ", "), call. = FALSE)
  }
  if (is.null(theta$u)) {
    theta$u <- stats::setNames(rep(list(list()), length(process_names)),
                               process_names)
  }
  if (is.numeric(theta$beta) && length(process_names) == 1L) {
    theta$beta <- stats::setNames(list(theta$beta), process_names)
  }
  # A single process's lone RE block may be written bare (a vector or matrix
  # rather than a list of one).
  if (is.numeric(theta$u) && length(process_names) == 1L) {
    theta$u <- list(theta$u)
  }
  if (is.list(theta$u) && length(process_names) == 1L &&
      !all(process_names %in% names(theta$u))) {
    theta$u <- stats::setNames(list(theta$u), process_names)
  }
  if (!is.list(theta$u)) {
    stop("theta$u must be a list of random-effect blocks per process",
         call. = FALSE)
  }
  for (pname in process_names) {
    re_terms <- built[[pname]]$re_terms
    u_p <- theta$u[[pname]]
    if (is.numeric(u_p)) u_p <- list(u_p)
    for (j in seq_along(re_terms)) {
      re <- re_terms[[j]]
      u_j <- if (is.list(u_p) && length(u_p) >= j) u_p[[j]]
      if (is.numeric(u_j) && is.null(dim(u_j)) && re$n_coefs == 1L) {
        u_j <- matrix(u_j, ncol = 1L)
      }
      if (!is.matrix(u_j) || !is.numeric(u_j) ||
          nrow(u_j) != re$n_groups || ncol(u_j) != re$n_coefs) {
        got <- if (is.null(u_j)) "nothing" else if (is.matrix(u_j))
          sprintf("a %d x %d matrix", nrow(u_j), ncol(u_j))
          else sprintf("a %s of length %d", class(u_j)[1L], length(u_j))
        stop(sprintf(paste0(
          "theta$u$%s[[%d]] must be a %d x %d numeric matrix (groups of `%s` ",
          "x random-effect coefficients); got %s."),
          pname, j, re$n_groups, re$n_coefs, re$group_var, got),
          call. = FALSE)
      }
      u_p[[j]] <- u_j
    }
    if (length(re_terms)) theta$u[[pname]] <- u_p
  }
  for (pname in process_names) {
    if (is.null(theta$beta[[pname]])) {
      stop(sprintf("theta$beta missing entry for process '%s'", pname),
           call. = FALSE)
    }
    if (length(theta$beta[[pname]]) != built[[pname]]$n_fixed) {
      stop(sprintf("theta$beta$%s has length %d, expected %d",
                   pname, length(theta$beta[[pname]]),
                   built[[pname]]$n_fixed), call. = FALSE)
    }
  }
  if (is.null(theta$extras)) theta$extras <- list()
  for (nm in names(family$extra_params)) {
    if (is.null(theta$extras[[nm]])) {
      stop(sprintf("theta$extras missing required family extra '%s'", nm),
           call. = FALSE)
    }
  }
  theta
}


.sim_fit_extras <- function(family, read, sim_index) {
  extras <- list()
  missing <- character()
  for (nm in names(family$extra_params)) {
    value <- read(nm)
    if (is.null(value)) {
      missing <- c(missing, nm)
      value <- rprior(family$extra_params[[nm]], 1)
    }
    extras[[nm]] <- value
  }
  if (sim_index == 1L && length(missing)) {
    message("tulpa_simulate(): drawing ", paste(missing, collapse = ", "),
            " from family priors because the fit has no matching draws.")
  }
  extras
}

# Match labelled blocks once, before cycling through the joint draws.
.sim_named_source <- function(draws, built, family) {
  .check_unique_labels(names(draws), "posterior draw blocks")
  beta_slots <- paste0("beta_", names(built))
  if (length(built) == 1L && is.null(draws[[beta_slots]])) beta_slots <- "beta"
  re_slots <- unlist(lapply(names(built), function(p) {
    paste0("u_", p, "_", seq_along(built[[p]]$re_terms), recycle0 = TRUE)
  }))
  slots <- intersect(c(beta_slots, re_slots, names(family$extra_params)), names(draws))
  n <- NROW(draws[[beta_slots[1L]]])
  if (is.null(draws[[beta_slots[1L]]])) {
    stop("Cannot find beta draws for process '", names(built)[1L], "' in fit", call. = FALSE)
  }
  ids <- NULL
  for (slot in slots) {
    mat <- draws[[slot]]
    if (is.null(mat)) next
    if (!n || NROW(mat) != n) {
      stop("tulpa_simulate(): `", slot, "` must have one row per posterior ",
           "draw (expected ", n, ", got ", NROW(mat), ").", call. = FALSE)
    }
    labels <- if (is.matrix(mat)) rownames(mat) else names(mat)
    if (is.null(labels)) next
    .check_unique_labels(labels, paste("draw IDs in", slot))
    if (is.null(ids)) ids <- labels
    idx <- match(ids, labels)
    if (anyNA(idx)) stop("Inconsistent posterior draw IDs in ", slot, ".", call. = FALSE)
    draws[[slot]] <- if (is.matrix(mat)) mat[idx, , drop = FALSE] else mat[idx]
  }
  list(draws = draws, beta_slots = beta_slots, n = n)
}

# Pull a parameter draw from a fitted tulpa_fit object. Handles both the
# multi-process named-list `$draws` (beta_<proc> / u_<proc>_<j>) and the
# single-process draws matrix a tulpa() engine fit produces; `fit_source` is
# the latter's `.sim_fit_source()`, computed once per simulate call.
#' @keywords internal
theta_from_fit <- function(fit, sim_index, built, family, fit_source) {
  draws <- fit$draws

  # A tulpa() engine fit stores $draws as a matrix for a single process (or
  # none at all, on a Laplace / EB fit), not the named-list layout the
  # multi-process path below expects. Its fixed and random effects were
  # resolved once, up front, by `.sim_fit_source()`.
  if (!.sim_fit_is_named_list(fit)) {
    src <- fit_source
    r <- ((sim_index - 1L) %% nrow(src$beta)) + 1L
    u_blocks <- lapply(src$u_cols, function(cols) {
      matrix(src$re[r, cols], nrow = nrow(cols), ncol = ncol(cols))
    })
    cn <- colnames(draws)
    extras <- .sim_fit_extras(family, function(nm) {
      if (!is.null(src$keep) && nm %in% cn) draws[src$keep[r], nm]
    }, sim_index)
    pn <- names(built)
    return(list(beta = stats::setNames(list(src$beta[r, ]), pn),
                u = stats::setNames(list(u_blocks), pn),
                sigma = NULL, extras = extras))
  }

  process_names <- names(built)
  draws <- fit_source$draws
  beta_slots <- fit_source$beta_slots
  idx <- ((sim_index - 1L) %% fit_source$n) + 1L
  pick_row <- function(slot) {
    mat <- draws[[slot]]
    if (is.null(mat)) return(NULL)
    if (is.matrix(mat)) mat[idx, , drop = TRUE] else mat[idx]
  }

  beta <- vector("list", length(process_names))
  names(beta) <- process_names
  u    <- vector("list", length(process_names))
  names(u) <- process_names

  for (k in seq_along(process_names)) {
    pname <- process_names[[k]]
    beta_row <- pick_row(beta_slots[k])
    if (is.null(beta_row)) {
      stop(sprintf("Cannot find beta draws for process '%s' in fit", pname),
           call. = FALSE)
    }
    if (length(beta_row) < built[[k]]$n_fixed) {
      stop(sprintf("beta row has %d entries, expected %d for process '%s'",
                   length(beta_row), built[[k]]$n_fixed, pname),
           call. = FALSE)
    }
    beta[[k]] <- as.numeric(beta_row[seq_len(built[[k]]$n_fixed)])

    u_blocks <- vector("list", length(built[[k]]$re_terms))
    for (j in seq_along(built[[k]]$re_terms)) {
      re <- built[[k]]$re_terms[[j]]
      u_slot_name <- paste0("u_", pname, "_", j)
      u_slot <- draws[[u_slot_name]]
      if (is.null(u_slot)) {
        stop(sprintf(paste0(
          "tulpa_simulate(): the fit carries no random-effect draws ",
          "`%s` for term %d of process '%s'. Pass `theta` as a list whose ",
          "`u` sets them."), u_slot_name, j, pname), call. = FALSE)
      }
      u_row <- as.numeric(pick_row(u_slot_name))
      if (length(u_row) != re$n_groups * re$n_coefs) {
        stop(sprintf(paste0(
          "tulpa_simulate(): `%s` has %d entries per draw; the formula's term ",
          "%d of process '%s' needs %d (%d groups x %d coefficients)."),
          u_slot_name, length(u_row), j, pname, re$n_groups * re$n_coefs,
          re$n_groups, re$n_coefs), call. = FALSE)
      }
      u_blocks[[j]] <- matrix(u_row, nrow = re$n_groups, ncol = re$n_coefs)
    }
    u[[k]] <- u_blocks
  }

  extras <- .sim_fit_extras(family, pick_row, sim_index)
  list(beta = beta, u = u, sigma = NULL, extras = extras)
}


# TRUE for a model-package fit whose `$draws` is the multi-process named list
# (`beta_<proc>` / `u_<proc>_<j>`); FALSE for a tulpa() engine fit, whose
# `$draws` is a matrix or absent.
#' @keywords internal
.sim_fit_is_named_list <- function(fit) {
  is.list(fit$draws) && !is.data.frame(fit$draws)
}

# The parameter draws a single-process tulpa() fit is simulated at, resolved
# once per tulpa_simulate() call: fixed effects `beta` (S x p, in the column
# order of the formula's design) and random effects `re` (S x n_re, the fit's
# group-major layout) row-paired, `keep` the stored draw rows they came from
# (NULL for a Gaussian draw at coef() / vcov()), and per RE term `u_cols`, an
# (n_groups x n_coefs) matrix of `re` column indices for the groups of `data`.
#
# The random effects are the FITTED ones, read through the accessor
# posterior_predict() uses (`.tulpa_re_coef_draws()`), and matched to `data`
# by group level. Positional reading of `re[`-named columns set every effect
# to zero on a fit whose draws do not carry that name -- an unnamed MALA tail,
# a re_cov_gibbs `$re` -- so the simulated data lost the group structure
# (gcol33/tulpa#891). A missing RE block, a level the fit never saw, or a term
# the fit does not have is an error, never a zero.
#' @keywords internal
.sim_fit_source <- function(fit, built, n_sims = NULL) {
  if (length(built) != 1L) {
    stop("Simulating from a tulpa() fit is supported only for a ",
         "single-process model; call simulate() on the fit instead.",
         call. = FALSE)
  }
  b1 <- built[[1L]]
  cd <- .fixed_coef_draws(fit, n_sims)
  beta <- cd$beta
  xn <- colnames(b1$X)
  bn <- colnames(beta)
  if (!is.null(xn) && !is.null(bn)) {
    if (!all(xn %in% bn)) stop("The simulation design has fixed-effect columns ",
                               "absent from the fitted model.", call. = FALSE)
    beta <- beta[, xn, drop = FALSE]
  } else if (ncol(beta) != b1$n_fixed) {
    stop(sprintf(paste0(
      "tulpa_simulate(): the fit has %d fixed effect(s) but the formula's ",
      "design has %d; simulate from the formula the model was fitted with."),
      ncol(beta), b1$n_fixed), call. = FALSE)
  }

  u_cols <- list()
  re <- matrix(0, nrow(beta), 0L)
  if (length(b1$re_terms)) {
    layout <- fit$re_layout
    if (length(layout) != length(b1$re_terms)) {
      stop(sprintf(paste0(
        "tulpa_simulate(): the formula has %d random-effect term(s) but the ",
        "fit carries %d; simulate from the formula the model was fitted with."),
        length(b1$re_terms), length(layout)), call. = FALSE)
    }
    widths <- vapply(layout, function(l) l$n_groups * l$n_coefs, numeric(1))
    re <- .tulpa_re_coef_draws(fit, cd$beta, cd$keep, sum(widths))
    if (is.null(re)) {
      stop(paste0(
        "tulpa_simulate(): the fit carries no random-effect draws or point ",
        "values to simulate at. Pass `theta` as a list whose `u` sets them."),
        call. = FALSE)
    }
    offsets <- c(0, cumsum(widths))
    for (j in seq_along(b1$re_terms)) {
      bt <- b1$re_terms[[j]]
      lt <- layout[[j]]
      if (bt$n_coefs != lt$n_coefs) {
        stop(sprintf(paste0(
          "tulpa_simulate(): random-effect term %d (%s) has %d coefficient(s) ",
          "in the formula but %d in the fit."),
          j, bt$group_var, bt$n_coefs, lt$n_coefs), call. = FALSE)
      }
      labels <- c(if (bt$has_intercept) "(Intercept)", bt$slope_names)
      if ((!is.null(lt$group_var) && !identical(bt$group_var, lt$group_var)) ||
          (!is.null(lt$coef_labels) && !identical(labels, lt$coef_labels))) {
        stop("Random-effect term ", j, " has different groups or coefficients ",
             "from the fitted model.", call. = FALSE)
      }
      pos <- match(bt$levels, lt$levels)
      if (anyNA(pos)) {
        new <- bt$levels[is.na(pos)]
        stop(sprintf(paste0(
          "tulpa_simulate(): `data` has level(s) of `%s` the fit never saw ",
          "(%s). A fitted model simulates conditional on its own random ",
          "effects; to simulate new groups pass `theta` as a list with `u` ",
          "drawn for them."),
          bt$group_var, paste(utils::head(new, 5L), collapse = ", ")),
          call. = FALSE)
      }
      nc <- lt$n_coefs
      u_cols[[j]] <- offsets[j] + outer((pos - 1L) * nc, seq_len(nc), "+")
    }
  }
  list(beta = beta, re = re, keep = cd$keep, u_cols = u_cols)
}


# Draw `n` response vectors from the model `formula` / `family` at `data`:
# the designs are built once, `theta_at(s, built)` gives draw s its
# parameters, and the family's simulator turns the linear predictor into a
# response. The one loop behind prior_predict() and tulpa_simulate(); `where`
# names the caller in the incomplete-group error.
.simulate_draws <- function(formula, family, data, n, where, theta_at, ...,
                            design_fit = NULL) {
  formulas <- normalize_formulas(formula, family$process_names)
  data <- .fill_absent_response(formulas, data)
  parsed <- lapply(formulas, tulpa_parse_formula)
  if (length(formulas) == 1L && inherits(design_fit$formula, "formula") &&
      length(parsed[[1L]]$random_effects) == length(design_fit$re_design) &&
      identical(formulas[[1L]][[length(formulas[[1L]])]],
                design_fit$formula[[length(design_fit$formula)]])) {
    # Reuse the training contrasts, polynomial bases and scaling constants,
    # including those of random slopes, even for a one-row simulation.
    X <- .tulpa_fixed_design(design_fit, data)
    offset <- attr(X, "offset")
    fitted_cols <- colnames(design_fit$model_matrix)
    if (length(fitted_cols) && all(fitted_cols %in% colnames(X))) {
      X <- X[, fitted_cols, drop = FALSE]
    }
    re <- .tulpa_re_design_at(design_fit, data)
    for (j in seq_along(re)) {
      term <- re[[j]]
      seen <- sort(unique(term$group_idx[!is.na(term$group_idx)]))
      re[[j]]$group_idx <- match(term$group_idx, seen)
      re[[j]]$levels <- term$levels[seen]
      re[[j]]$n_groups <- length(seen)
    }
    built <- stats::setNames(list(list(X = X, n_fixed = ncol(X), n_obs = nrow(X),
      re_terms = re, offset = offset)), names(formulas))
  } else {
    built <- lapply(parsed, tulpa_build_model_data, data = data)
  }
  for (b in built) .assert_complete_groups(b$re_terms, where = where)
  n_obs <- built[[1]]$n_obs
  y <- theta <- linpred <- vector("list", n)
  for (s in seq_len(n)) {
    th <- theta_at(s, built)
    eta <- build_eta(built, th, family$link_inv, apply_link = FALSE)
    sim_args <- c(list(eta = eta, params = th$extras, n_obs = n_obs), list(...))
    response <- do.call(family$simulate_fn, sim_args)
    if (is.null(response)) {
      stop(where, ": simulate_fn returned NULL for draw ", s, ".", call. = FALSE)
    }
    y[[s]] <- response
    theta[[s]] <- th
    linpred[[s]] <- eta
  }
  list(y = y, theta = theta, linpred = linpred, n_obs = n_obs)
}
