# Generic axis spec for outer hyperparameter-grid integration.
#
# A `hyper_axis_spec` describes one outer-grid axis -- its name, its candidate
# values, its prior, and the metadata the refinement / consistency passes need
# (log-scale flag, natural bounds, opt-in for refinement). The same object is
# consumed by:
#   * `tulpa_hyper_grid()` (public driver), and
#   * the generic refinement / consistency helpers used internally by both
#     `tulpa_hyper_grid()` and `tulpa_nested_laplace_joint()`.
#
# Field reference -- see `?hyper_axis_spec`.
#   name        character(1)        axis label, used as the column name of the
#                                   grid matrix and in posterior summaries.
#   grid        numeric              the per-axis candidate values (the outer
#                                   integration nodes on this axis).
#   log_prior   function(x) | NULL   optional log-prior density on the axis.
#                                   `NULL` -> flat. On an axis with an
#                                   `atom_mass` it describes the continuum
#                                   only.
#   log_prior_coord "integration"|"natural"  which coordinate `log_prior` is a
#                                   density on. Default "integration", which is
#                                   what a zero contribution (the flat default)
#                                   is flat on.
#   log_scale   logical(1)           does the axis live naturally on a log
#                                   scale (sigma, tau, lengthscale, ...)?
#                                   Drives geometric vs arithmetic spacing in
#                                   refinement and log-axis quantile fits.
#   bounds      numeric(2) | NULL    natural support of the axis (e.g. (0, Inf)
#                                   for `sigma`, (0, 1) for `rho`). `NULL`
#                                   means unbounded. Refinement clamps new
#                                   points to the open interior.
#   refinable   logical(1)           opt in to adaptive-grid refinement and the
#                                   var-of-means consistency pass on this axis.
#   extend      logical(1)           may those passes place a node PAST the
#                                   outermost declared node? `FALSE` confines
#                                   them to the span the declared nodes cover,
#                                   so the axis is refined more finely and never
#                                   widened. Read only when `refinable`.
#   slab_bounds numeric(2) | NULL    fixed support of the continuum prior. The
#                                   measure is normalised over it, so it is a
#                                   prior choice and refinement may not leave
#                                   it. NULL means the node span is the support
#                                   (legacy, data-dependent).
#   atom_mass   numeric(1) | NULL    prior probability of a zero level on a
#                                   log-scale axis (a point mass outside the
#                                   log continuum). Required when the grid
#                                   carries a 0; NULL otherwise.

#' Describe one outer-grid hyperparameter axis
#'
#' @description
#' Builds a single axis spec for [tulpa_hyper_grid()]. Carries the candidate
#' values, the optional log-prior, and the metadata (log-scale, bounds,
#' refinable flag) that the generic refinement / consistency passes need.
#'
#' @param name Character. Axis label, used as the column name of the grid
#'   matrix and in posterior summaries.
#' @param grid Numeric vector of length >= 1. The per-axis candidate values
#'   (the outer integration nodes on this axis). The full outer grid is the
#'   Cartesian product across axes.
#' @param log_prior Optional `function(x)` returning the scalar log prior
#'   density at axis value `x`. `NULL` (default) is a flat / improper prior
#'   (zero log-prior contribution). `log_prior_coord` says which coordinate the
#'   function is a density on.
#' @param log_prior_coord One of `"integration"` (default) or `"natural"`,
#'   naming the coordinate `log_prior` is a density on. The contribution is
#'   added to the cell's `log_marginal`, which the integrator weights by cell
#'   widths measured on the axis's INTEGRATION coordinate (`log x` on a
#'   `log_scale` axis), so `"integration"` is carried through as written and is
#'   what the flat default's zero contribution is flat on. `"natural"` declares
#'   a density on `x` itself -- a PC prior, `dexp`, `dgamma` -- and the engine
#'   adds the change of variables `log(x)` on a `log_scale` axis. Every path
#'   that meets a declared density carries it across in one place
#'   (`.hyper_prior_carry()`). Inert on a linear axis, where the two
#'   coordinates coincide (gcol33/tulpa#623).
#' @param log_scale Logical. Does the axis live naturally on a log scale
#'   (`sigma`, `tau`, `lengthscale`, ...)? Drives geometric vs arithmetic
#'   spacing in refinement and log-axis quantile fits. Default `FALSE`.
#' @param bounds Numeric vector of length 2 giving the natural support
#'   `(lower, upper)` of the axis, e.g. `c(0, Inf)` for `sigma`, `c(0, 1)`
#'   for a BYM2 mixing coefficient. Explicit `NULL` is unbounded. When omitted,
#'   engine-recognized scale axes use `c(0, Inf)` and `rho` / `rho_car` use
#'   `c(-Inf, 1)`; other names are unbounded. These inferred bounds are
#'   advisory: a supplied node outside one sets that side aside. Explicit
#'   bounds must contain every grid value. A finite
#'   endpoint is treated as OPEN: it is the value the parameterisation
#'   degenerates at, so refinement clamps new points to the interior and the
#'   axis's quadrature cells and reported support are closed strictly inside
#'   it rather than half a node step past the outermost node.
#' @param slab_bounds Numeric `c(lower, upper)`, or `NULL` (default). Fixed
#'   support of the continuum part of the prior. A flat measure on a log axis is
#'   improper, so the truncation bounds are what make it a proper density and
#'   they are therefore a prior choice: the weights normalise over `slab_bounds`
#'   and refinement is not allowed to move outside it. `NULL` leaves the node
#'   span acting as the support, which makes the prior depend on where
#'   refinement put the outermost node.
#' @param atom_mass Numeric in `[0, 1)`, or `NULL` (default). Prior probability
#'   of the zero level on a log-scale axis. A `0` is a point mass, not a point
#'   of the log continuum, so its prior share has to be declared rather than
#'   inherited from the node count; the continuum nodes then share
#'   `1 - atom_mass` by quadrature weight. Required when `grid` contains a `0`
#'   on a `log_scale` axis. A `log_prior` on such an axis is a density on the
#'   continuum: it is not evaluated at the zero level and it shapes the
#'   continuum's share without moving the declared split, so `atom_mass` is
#'   the prior probability the fit integrates whatever the density is
#'   (gcol33/tulpa#624, gcol33/tulpa#626).
#' @param refinable Logical. When `TRUE`, the axis participates in the
#'   adaptive-grid and var-of-means consistency passes (when those are
#'   enabled at the driver level). Spatial prior amplitudes (`sigma`) are
#'   typically left at the user-specified grid (`refinable = FALSE`); the
#'   copy coefficient `alpha` and per-arm dispersion `phi` typically opt in.
#'   Default `FALSE`.
#' @param extend Logical. On a refinable axis, may the passes place a node
#'   beyond the outermost value in `grid`? `TRUE` (default) lets refinement
#'   follow the posterior out past the declared span, which is what an axis the
#'   engine placed wants. `FALSE` confines every new node to the interior of the
#'   declared span: the axis is integrated more finely over exactly the range
#'   given, and a mode outside it shows up as mass at the edge instead of moving
#'   the range. Inert when `refinable = FALSE`.
#'
#' @return An object of class `tulpa_hyper_axis_spec` (a validated list with
#'   the fields listed above).
#'
#' @seealso [tulpa_hyper_grid()].
#' @keywords internal
#' @examples
#' hyper_axis_spec("sigma", grid = c(0.5, 1, 2), log_scale = TRUE,
#'                 bounds = c(0, Inf))
#' # A zero level on a log-scale axis is a point mass with a declared share:
#' hyper_axis_spec("alpha", grid = c(0, 0.5, 1), log_scale = TRUE,
#'                 bounds = c(0, Inf), atom_mass = 0.5)
#' @export
hyper_axis_spec <- function(name, grid, log_prior = NULL,
                            log_scale = FALSE, bounds = NULL,
                            refinable = FALSE, atom_mass = NULL,
                            slab_bounds = NULL,
                            log_prior_coord = c("integration", "natural"),
                            extend = TRUE) {
  log_prior_coord <- match.arg(log_prior_coord)
  if (!is.character(name) || length(name) != 1L || is.na(name) || !nzchar(name)) {
    stop("`name` must be a non-empty character string.", call. = FALSE)
  }
  for (arg in c("log_scale", "refinable", "extend")) {
    .check_flag(get(arg), arg)
  }
  if (!is.numeric(grid) || !is.null(dim(grid)) ||
      length(grid) < 1L || any(!is.finite(grid))) {
    stop(sprintf("Axis '%s': `grid` must be a non-empty numeric vector ",
                 name), "of finite values.", call. = FALSE)
  }
  grid <- unique(as.numeric(grid))
  if (!is.null(log_prior) && !is.function(log_prior)) {
    stop(sprintf("Axis '%s': `log_prior` must be NULL or a function.", name),
         call. = FALSE)
  }
  if (log_scale && any(grid < 0)) {
    stop(sprintf("Axis '%s': `log_scale = TRUE` is incompatible with ",
                 name), "negative `grid` values.", call. = FALSE)
  }
  # A 0 in a log-scale grid is valid as a boundary / no-effect atom (e.g. the
  # alpha = 0 cell representing "no copy" in the joint driver); refinement's
  # log-midpoint formulae yield 0 there, which the `pts > bounds[1L]` filter
  # in `.hyper_propose_axis_extension` correctly drops.
  if (!is.null(bounds)) {
    bounds <- .hyper_check_bounds(bounds, "bounds", name)
    if (any(grid < bounds[1L]) || any(grid > bounds[2L])) {
      stop(sprintf("Axis '%s': `grid` values outside `bounds`.", name),
           call. = FALSE)
    }
  }
  if (!is.null(atom_mass)) {
    if (!.is_scalar_num(atom_mass) ||
        atom_mass < 0 || atom_mass >= 1) {
      stop(sprintf("Axis '%s': `atom_mass` must be a single value in [0, 1).",
                   name), call. = FALSE)
    }
  } else if (log_scale && any(grid == 0)) {
    # The zero level is a point mass whose prior share has to be declared; left
    # undeclared the spec was accepted here and refused only when an integrator
    # first weighed the axis (#896).
    stop(sprintf(paste0(
      "Axis '%s': `grid` carries a zero level on a `log_scale` axis, which is ",
      "a point mass rather than part of the log continuum; declare its prior ",
      "probability with `atom_mass`."), name), call. = FALSE)
  }
  if (!is.null(slab_bounds)) {
    slab_bounds <- .hyper_check_bounds(slab_bounds, "slab_bounds", name,
                                       finite = TRUE)
  }
  out <- list(
    name        = name,
    grid        = grid,
    atom_mass   = atom_mass,
    slab_bounds = slab_bounds,
    log_prior = log_prior,
    log_prior_coord = log_prior_coord,
    log_scale = log_scale,
    bounds    = if (missing(bounds)) .hyper_spec_bounds(.axis_bare(name)) else bounds,
    refinable = refinable,
    extend    = extend
  )
  class(out) <- c("tulpa_hyper_axis_spec", "list")
  out
}

.hyper_check_bounds <- function(x, arg, axis, finite = FALSE) {
  if (!is.numeric(x) || !is.null(dim(x)) || length(x) != 2L || anyNA(x) ||
      (finite && any(!is.finite(x))) || x[1L] >= x[2L]) {
    stop("Axis '", axis, "': `", arg, "` must be ", if (finite) "finite ",
         "numeric `c(lower, upper)` with lower < upper.", call. = FALSE)
  }
  as.numeric(x)
}

#' @rdname hyper_axis_spec
#' @param x A `tulpa_hyper_axis_spec`.
#' @param ... Ignored.
#' @export
print.tulpa_hyper_axis_spec <- function(x, ...) {
  g <- x$grid
  cat("Hyperparameter axis '", x$name, "': ", length(g),
      if (length(g) == 1L) " level" else " levels", sep = "")
  if (length(g)) {
    cat(" in [", format(min(g), digits = 4), ", ", format(max(g), digits = 4),
        "]", sep = "")
  }
  cat(if (isTRUE(x$log_scale)) ", log scale\n" else ", linear scale\n")
  if (!is.null(x$atom_mass)) {
    cat("  point mass at 0: ", format(x$atom_mass, digits = 3), "\n", sep = "")
  }
  if (!is.null(x$bounds)) {
    cat("  support: (", format(x$bounds[1L], digits = 4), ", ",
        format(x$bounds[2L], digits = 4), ")\n", sep = "")
  }
  cat("  prior: ", if (is.null(x$log_prior)) "flat" else
    paste0("supplied, density on the ", x$log_prior_coord, " coordinate"),
    "\n", sep = "")
  if (isTRUE(x$refinable)) cat("  refinable\n")
  invisible(x)
}

# Normalise a list of axis specs to a list-of-tulpa_hyper_axis_spec.
# Accepts: a single spec, a list of specs, or a list of plain `list(name=...,
# grid=...)` entries (auto-wrapped via hyper_axis_spec()).
.hyper_axis_specs_normalise <- function(specs) {
  if (inherits(specs, "tulpa_hyper_axis_spec")) {
    return(list(specs))
  }
  if (!is.list(specs) || length(specs) < 1L) {
    stop("`hyper_specs` must be a non-empty list of axis specs.",
         call. = FALSE)
  }
  out <- lapply(seq_along(specs), function(j) {
    s <- specs[[j]]
    if (inherits(s, "tulpa_hyper_axis_spec")) return(s)
    if (!is.list(s)) {
      stop(sprintf("hyper_specs[[%d]] must be a list or hyper_axis_spec ",
                   j), "object.", call. = FALSE)
    }
    do.call(hyper_axis_spec, s)
  })
  names_taken <- vapply(out, `[[`, character(1), "name")
  if (anyDuplicated(names_taken)) {
    stop("Duplicate axis names in `hyper_specs`: ",
         paste(names_taken[duplicated(names_taken)], collapse = ", "),
         ".", call. = FALSE)
  }
  out
}

# The domain of each outer coordinate owned by a block. Vector grid fields
# inherit their family's axis declaration. Matrix fields declare each column.
.joint_block_domains <- function(type, axes, block = list()) {
    if (!is.list(block)) block <- list()
    if (type == "tgmrf" || !is.null(block$theta_domain)) {
        domains <- block$theta_domain %||% character()
        return(unname(domains[axes]))
    }
    vapply(axes, function(a) {
        if (.axis_is_copy(a)) return(.NL_GRID$copy_alpha$domain)
        if (type %in% c("mcar", "miid")) return("unbounded")
        field <- if (type == "hsgp_mo" && a == "ell") "lengthscale_grid"
                 else paste0(a, "_grid")
        key <- .nl_path_axis_key(type, "copy", field)
        if (identical(key, "car_rho") || (type == "car_proper" && a == "rho_car")) {
            return(.nl_domain_of_bounds(block$rho_bounds %||%
                                         .nl_grid_par("car_rho", "bounds")))
        }
        if (is.null(key)) return(NA_character_)
        .NL_GRID[[key]]$domain %||% NA_character_
    }, character(1), USE.NAMES = FALSE)
}

.joint_grid_domains <- function(res) {
    res$theta_grid <- .nl_theta_matrix(res)
    d <- .joint_axis_walk(res, .joint_block_domains, phi = "positive")
    if (.k_is_decline(d)) return(NULL)
    stats::setNames(d, colnames(res$theta_grid))
}

.domain_tag <- function(domain) {
    vapply(domain, function(d) .NL_DOMAIN_TRANSFORM[[d]]$tag %||% NA_character_,
           character(1), USE.NAMES = FALSE)
}
