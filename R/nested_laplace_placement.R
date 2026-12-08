# Outer-grid placement mode.
#
# A placement -- the joint driver's placement pass (`.joint_place_axes()`,
# R/joint_placement_pass.R) and the standalone `.nl_registry_grid_rescue()`
# (R/nested_laplace_auto_grid.R) -- lays a railed or under-resolved axis at
# `mode +/- span * sd`. What it needs
# from the fit it detected on is the outer MODE and the curvature there: a
# property of the log-posterior surface, which the grid it detected on cannot
# supply on exactly the fits that need placing. A railed grid's argmax is its
# boundary node, where the mode is not; an axis whose weight collapsed onto one
# node has no spread to read.
#
# Reading the argmax as the mode and a moment of the weights as the spread moved
# a railed axis by at most `span` floored SDs per attempt, and a weighted
# variance of zero declined the placement outright whenever some OTHER axis
# still carried spread, since the finite-difference curvature was only computed
# when no axis did. On the full 25 km occu_cover fit of gcol33/tulpa#919 the
# first left the field SD on a recentred axis's edge after both attempts, and
# the second left it on the 200-cell tensor's ceiling.
#
# So the mode is FOUND: the damped-Newton outer mode-find the CCD integrator
# places its design with (`.joint_ccd_modefind()`), started at the grid's
# heaviest cell and run over every axis the grid lays more than one node on,
# reading the log-posterior through full inner solves at the fit's own
# tolerances. The curvature at the mode it reaches is the placement spread.
#
# The search runs in the coordinate each axis is laid in -- a positive scale in
# log, a mixing weight or a correlation in logit or atanh, the copy scale on its
# log continuum (`.joint_ccd_coord_tags()`) -- and maximises the posterior
# density per unit of THAT coordinate: the grid's own log-density, which is per
# unit of the coordinate the axis's cells are measured in, plus the transform
# registry's log-Jacobian from that coordinate to the placement one
# (`.joint_pareto_inv()`). The two coincide for a positive scale, measured and
# laid in log. A correlation is measured on its natural scale and laid on its
# logit or atanh; read without the Jacobian, the curvature there is that of the
# density per unit correlation, which flattens where the posterior presses
# towards an end of the interval. On a proper-CAR fit with rho's posterior
# against 1 that put the mode at rho = 0.994 with an SD of 2.41 on the logit,
# where the posterior on the logit has its mode at 2.95 and an SD of 1.31, and
# the axis laid from it carried its weight on two nodes (gcol33/tulpa#1281). A
# copy scale whose heaviest cell is its "no coupling" point mass is held there:
# the continuum a Newton step moves along does not reach it.
#
# A free-covariance block's log-Cholesky columns are searched together, in its
# marginal log SDs and atanh canonical partial correlations
# (`.hp_logchol_coords()`, design "cpc"), and the density searched is the one
# in those coordinates: the column density plus the map's log-Jacobian. In the
# log-Cholesky columns a field SD the data hold weakly puts the joint mode down
# a funnel -- at fixed log L_ii the posterior's width along L_ij is of the order
# of L_ii -- where the curvature along log L_ii is near zero and along L_ij near
# infinite, so a placement laid from it spans the neck and misses the mass. In
# the CPC coordinates the log-Jacobian makes the density decay as a scale
# shrinks, the mode is interior, and the curvature there measures the posterior
# a "cpc" tensor laid from it integrates (`.joint_logchol_write()`). Those
# columns are reported with tag `"cpc"`: their `mode_u` / `cov_u` are in the
# block's CPC coordinates, column `L<i><i>` holding log sigma_i and `L<i><j>`
# atanh z_ij.

# Search box and step, per axis, in the placement coordinate: the axis's own
# node range, padded the way the CCD pads its box (so a mode past a coarse
# default axis is reachable), and a per-round trust radius of about that range.
.nl_placement_box <- function(u_vals) {
    lower0 <- vapply(u_vals, min, numeric(1))
    upper0 <- vapply(u_vals, max, numeric(1))
    span   <- pmax(upper0 - lower0, 1e-3)
    pad    <- pmax(1.5 * span, 0.5)
    list(lower = lower0 - pad, upper = upper0 + pad, span = span,
         trust = pmax(span, 0.5))
}

# The outer mode of a grid's log-posterior surface. `tg` is the outer grid as a
# named `[n_cells x d]` matrix, `w` its integration weights, `tags` one
# transform tag per column (`.joint_pareto_fwd()`'s vocabulary).
# `eval_logpost(theta_mat)` maps a physical `[S x d]` matrix (columns named as
# `tg`'s) to the outer log-posterior at the fit's own inner solver settings,
# carrying each row's inner mode as a `"modes"` attribute where the kernel
# returns them; `set_warm(mode)` advances the inner warm start to an accepted
# point's mode.
#
# `axis_nodes`, named by column, is each axis's DECLARED node set: the lattice
# the fit was laid on before an adaptive flood, a pilot thinning or a prune
# screen kept a subset of its cells. An axis is searched over the union of its
# declared nodes and the nodes its kept cells carry. Read off the kept cells
# alone, an axis whose posterior is sharp against its node spacing is left with
# one node, so it would be held fixed at that node, receive no curvature, and
# stay integrated at that one node with posterior SD 0 whatever the data say.
#
# `coord_tags`, one per column, is the coordinate each axis is searched in. It
# defaults to the joint grid's design coordinate (`.joint_ccd_coord_tags()`,
# which reads a bare `alpha` as the copy scale); a caller whose axes are not
# named by that convention states its own.
#
# Returns `list(mode_u, cov_u, tags, names, status, rounds, evals, value)`, the
# mode and covariance over every axis in the placement coordinate (an axis held
# fixed has zero rows and columns), or `list(declined = <reason>)`. `status` is
# `"ok"`, `"not_converged"` (the round cap was reached first), or `"boundary"`
# (the mode ran to the search box, which is past the axis's own range by 1.5
# spans: a mode the data do not bound).
.nl_placement_mode <- function(tg, w, tags, eval_logpost, set_warm = NULL,
                               axis_nodes = NULL,
                               coord_tags = .joint_ccd_coord_tags(colnames(tg),
                                                                  tags),
                               tgmrf_axes = NULL) {
    if (is.null(tg) || !is.matrix(tg) || is.null(w) || length(w) != nrow(tg) ||
        length(tags) != ncol(tg) || anyNA(tags) ||
        !any(is.finite(w) & w > 0)) {
        return(list(declined = "no_usable_curvature"))
    }
    cn <- colnames(tg)
    d  <- ncol(tg)
    w[!is.finite(w)] <- 0
    cpc <- .hp_cpc_blocks(cn %||% character(0), tgmrf_axes)
    cpc_cols <- unlist(lapply(cpc, `[[`, "cols"))
    tg <- .hp_grid_design_coords(tg, lapply(cpc, `[[`, "design"))
    x0 <- as.numeric(tg[which.max(w), ])
    ptag <- coord_tags
    ptag[cpc_cols] <- "identity"

    cont <- lapply(seq_len(d), function(j) {
        v <- c(as.numeric(tg[, j]),
               if (!is.null(cn) && !j %in% cpc_cols)
                   as.numeric(axis_nodes[[cn[j]]]))
        v <- sort(unique(v[is.finite(v)]))
        if (identical(ptag[j], "log")) v[v > 0] else v
    })
    on_cont <- vapply(seq_len(d), function(j)
        !identical(ptag[j], "log") || x0[j] > 0, logical(1))
    vary <- which(lengths(cont) >= 2L & on_cont)
    if (!length(vary)) return(list(declined = "no_usable_curvature"))

    u_vals <- lapply(vary, function(j) .joint_pareto_fwd(ptag[j], cont[[j]]))
    if (any(!is.finite(unlist(u_vals)))) {
        return(list(declined = "no_usable_curvature"))
    }
    box <- .nl_placement_box(u_vals)
    u0  <- vapply(seq_along(vary), function(i)
        .joint_pareto_fwd(ptag[vary[i]], x0[vary[i]]), numeric(1))

    meter <- .ccd_meter_new(Inf, label = "outer placement")
    eval1 <- function(U) {
        .ccd_meter_spend(meter, nrow(U))
        theta <- matrix(x0, nrow(U), d, byrow = TRUE,
                        dimnames = list(NULL, cn))
        log_jac <- numeric(nrow(U))
        for (i in seq_along(vary)) {
            j <- vary[i]
            inv <- .joint_pareto_inv(ptag[j], U[, i])
            theta[, j] <- inv$theta
            if (!j %in% cpc_cols) log_jac <- log_jac + inv$log_jac
        }
        for (b in cpc) {
            M <- .hp_logchol_from_coords(theta[, b$cols, drop = FALSE], b$design)
            theta[, b$cols] <- M
            log_jac <- log_jac + attr(M, "log_jac")
        }
        out <- eval_logpost(theta)
        lp  <- as.numeric(out) + log_jac
        lp[!is.finite(lp)] <- -1e10
        md <- attr(out, "modes")
        if (!is.null(md)) attr(lp, "modes") <- md
        lp
    }
    mc <- .nl_mode_curvature(u0, eval1, box, set_warm = set_warm, meter = meter)
    if (!is.null(mc$declined)) return(mc)

    out_tag <- tags
    out_tag[vary] <- ptag[vary]
    out_tag[cpc_cols] <- "cpc"
    mode_u <- vapply(seq_len(d), function(j)
        .joint_pareto_fwd(out_tag[j], x0[j]), numeric(1))
    mode_u[vary] <- mc$par
    cov_u <- matrix(0, d, d)
    cov_u[vary, vary] <- mc$cov
    list(mode_u = mode_u, cov_u = cov_u, tags = out_tag, names = cn,
         status = mc$status, rounds = mc$rounds, evals = mc$evals,
         value = mc$value)
}

# The mode of a batched log density and the Gaussian covariance its curvature
# there gives, searched from `u0` inside `box` (`lower`, `upper`, `span` and the
# per-round `trust` radius, `.nl_placement_box()`'s shape). The search is the
# damped-Newton mode-find the CCD integrator places its design with
# (`.joint_ccd_modefind()`), first at a fixed finite-difference step and, where
# that does not reach a usable mode, at a step calibrated to the local
# curvature. `eval1(U)` maps an `[S x d]` matrix of coordinates to the log
# density, with each row's inner mode as a `"modes"` attribute where it has
# one; `set_warm(mode)` receives an accepted point's inner mode.
#
# Returns `list(par, cov, value, status, rounds, evals)`, `status` `"ok"`,
# `"not_converged"` (the round cap came first) or `"boundary"` (the mode ran to
# the box), or `list(declined = "no_usable_curvature")`.
#
# The objective, its coordinates and the box are the caller's. A caller whose
# objective has an analytic gradient passes `stencil(u)`, returning `list(grad,
# hess)` at one point (the Hessian analytic or a difference of the gradient),
# and sets `reltol`, the relative tolerance on the log density the search stops
# at, `max_rounds` and `max_halve`; the step calibration is then not run, since
# it tunes the finite-difference step alone. Left at their defaults, these are
# the placement's own search.
.nl_mode_curvature <- function(u0, eval1, box, set_warm = NULL,
                               meter = .ccd_meter_new(Inf, label = "outer placement"),
                               stencil = NULL, reltol = NULL,
                               max_rounds = .ccd_placement("max_rounds"),
                               max_halve = .ccd_placement("max_halve")) {
    find <- function(h) .joint_ccd_modefind(
        u0, eval1, box$lower, box$upper, h, trust = box$trust,
        on_accept = set_warm, meter = meter, ridge_check = FALSE,
        max_rounds = max_rounds, max_halve = max_halve,
        stencil = stencil, reltol = reltol,
        tol = if (is.null(reltol)) 1e-3 else 0,
        stop_sd = if (is.null(reltol)) .ccd_placement("stop_sd") else 0)
    mf <- find(rep(0.1, length(u0)))
    if (is.null(stencil) && !identical(mf$status, "ok")) {
        h_cal <- .joint_ccd_calibrate_step(u0, eval1, box$span, meter = meter)
        mf <- find(h_cal)
    }
    if (!identical(mf$status, "ok") || is.null(mf$hess) ||
        any(!is.finite(mf$hess))) {
        return(list(declined = "no_usable_curvature"))
    }
    cov <- tryCatch(.spd_inverse(-.joint_ccd_neg_def(mf$hess)),
                    error = function(e) NULL)
    if (is.null(cov) || any(!is.finite(cov))) {
        return(list(declined = "no_usable_curvature"))
    }
    width <- box$upper - box$lower
    eps <- 1e-3 * pmax(ifelse(is.finite(width), width, 1), 1)
    at_box <- abs(mf$par - box$lower) < eps | abs(mf$par - box$upper) < eps
    status <- if (any(at_box)) "boundary" else
        if (isTRUE(mf$converged)) "ok" else "not_converged"
    list(par = mf$par, cov = cov, value = mf$value, status = status,
         rounds = as.integer(meter$rounds), evals = as.numeric(meter$evals))
}

# The joint fit's placement mode: its grid, weights and per-axis tags
# (`.joint_pareto_axis_tags()`, which declines on an axis whose support the
# engine will not guess) handed to `.nl_placement_mode()`.
.joint_placement_mode <- function(res, eval_logpost, set_warm = NULL) {
    tags <- .joint_pareto_axis_tags(res)
    if (.k_is_decline(tags)) return(list(declined = .k_decline_label(tags)))
    tgmrf_axes <- .nl_tgmrf_axes(res)
    .nl_placement_mode(res$theta_grid, res$weights, tags, eval_logpost,
                       set_warm = set_warm, axis_nodes = res$outer_axis_nodes,
                       coord_tags = .joint_ccd_coord_tags(colnames(res$theta_grid), tags,
                                                         tgmrf_axes),
                       tgmrf_axes = tgmrf_axes)
}

# The outer mode a placement mode-find reached, per axis, in the shape the
# var-of-means consistency pass lays its points at (`.hyper_propose_at_mode()`).
# `mode` is `list(mode_u, cov_u, tags, names)` as a fit carries it
# (`outer_mode_*`). An axis the mode-find held fixed has no variance and is left
# out, and so is one whose SD is past the ceiling a placement refuses
# (`.NL_RECENTER$max_sd_u`): a curvature that flat did not resolve the
# direction, and points laid from it land orders of magnitude off either side.
# An SD under the placement's FLOOR is kept as measured: resolving a posterior
# sharper than the floor lets a placement lay it is what the pass is for. A
# free-covariance column (tag `"cpc"`) was searched in its block's CPC
# coordinates, so it is laid at only by a caller reading the grid in those
# coordinates (`.hp_design_view()`), which names it in `cpc_cols`; there it is
# an `identity` axis.
.nl_outer_mode_axes <- function(mode, cpc_cols = character(0)) {
    if (is.null(mode) || is.null(mode$names) || is.null(mode$cov_u)) return(NULL)
    out <- list()
    for (j in seq_along(mode$names)) {
        v <- mode$cov_u[j, j]
        if (!is.finite(v) || v <= 0 || !is.finite(mode$mode_u[j])) next
        if (sqrt(v) > .nl_recenter("max_sd_u")) next
        tag <- mode$tags[j]
        if (identical(tag, "cpc")) {
            if (!mode$names[j] %in% cpc_cols) next
            tag <- "identity"
        }
        out[[mode$names[j]]] <- list(mode_u = mode$mode_u[j], sd_u = sqrt(v),
                                     tag = tag)
    }
    if (length(out)) out
}

# Does the fit being solved leave its grid unrefined? Each door's front door
# evaluates the fit it detects a placement on inside
# `.nl_with_refine_deferred()`, which sets `tulpa.nl_defer_refine` to a
# predicate on that fit's declared grid (`.joint_placement_moves()`,
# `.nl_registry_rescue_moves()`): a fit the placement pass will lay again is
# refit on the placed axes, and refining it first would spend its passes on a
# grid the refit replaces -- bisecting a collapsed axis level by level with no
# mode to lay it at. The joint driver leaves the outer k-hat of such a fit to
# the refit too: placement reads the grid regime and the placement mode, never
# the k-hat. Read on `res` with the declared grid `theta_grid` and its log
# marginal.
.nl_refine_deferred <- function(res, theta_grid, log_marginal) {
    defer <- getOption("tulpa.nl_defer_refine")
    if (!is.function(defer)) return(FALSE)
    res$theta_grid <- theta_grid
    res$log_marginal <- log_marginal
    res$refining_axis <- NULL
    isTRUE(defer(res))
}

# `expr`, evaluated with `tulpa.nl_defer_refine` set to `moves(res)`, the
# predicate `.nl_refine_deferred()` reads.
.nl_with_refine_deferred <- function(moves, expr) {
    op <- options(tulpa.nl_defer_refine = moves)
    on.exit(options(op), add = TRUE)
    expr
}

# A fit's placement mode, as the record `.nl_outer_mode_axes()` reads and a
# placement refit is handed, or NULL when it carries none.
.nl_fit_outer_mode <- function(res) {
    if (is.null(res$outer_mode_u) || is.null(res$outer_mode_cov_u)) return(NULL)
    list(mode_u = res$outer_mode_u, cov_u = res$outer_mode_cov_u,
         tags = res$outer_mode_axis_tags, names = res$outer_mode_axis_names,
         status = res$outer_mode_status, rounds = res$outer_mode_rounds,
         evals = res$outer_mode_evals)
}

# Does a fit rail on an axis the placement pass may move? The one condition
# under which a placement refit finds its mode again rather than reading the
# one it was laid from: a rail says the mode left the span.
.joint_placement_railed <- function(res, extra_axes = character(0)) {
    if (identical(res$pareto_k_regime, "collapsed_edge") ||
        .nl_sigma_axis_railed(res)) return(TRUE)
    cn <- colnames(res$theta_grid) %||% character(0)
    any(vapply(intersect(extra_axes, cn), function(a) .nl_axis_railed(res, a),
               logical(1)))
}

# Should this fit carry a placement mode? The rescues fire on a field SD that
# railed -- the whole grid collapsed onto a boundary cell, or the axis's own
# marginal maximal at an endpoint -- and on a movable dispersion axis that
# rails or does not resolve its own posterior (`extra_axes`); anything else
# never reads one, so it costs nothing.
.joint_placement_wanted <- function(res, extra_axes = character(0)) {
    identical(res$pareto_k_regime, "collapsed_edge") ||
        .nl_sigma_axis_railed(res) ||
        .nl_placement_axis_wanted(res, extra_axes)
}

# Attach the placement mode the placement pass reads (`outer_mode_*`), or the
# reason there is none (`outer_mode_declined`). A no-op on a fit nothing would
# place.
#
# A placement REFIT is handed the mode it was laid from (the
# `tulpa.nl_outer_mode` option, set by `.joint_place_axes()`'s caller). Unless
# the placed grid rails, that is still the mode -- the posterior is the same
# function, only its nodes moved -- and it is attached as it came
# (`outer_mode_carried`) rather than found again: on the full 25 km Calluna
# fit a mode-find is about fifty full grid solves, and an axis placed at the SD
# floor reads as unresolved on its refit by construction (gcol33/tulpa#925).
.joint_attach_placement <- function(res, eval_logpost, set_warm = NULL,
                                    extra_axes = character(0)) {
    if (!.joint_placement_wanted(res, extra_axes)) return(res)
    carried <- getOption("tulpa.nl_outer_mode")
    if (!is.null(carried) && !.joint_placement_railed(res, extra_axes)) {
        res$outer_mode_u          <- carried$mode_u
        res$outer_mode_cov_u      <- carried$cov_u
        res$outer_mode_axis_tags  <- carried$tags
        res$outer_mode_axis_names <- carried$names
        res$outer_mode_status     <- carried$status
        res$outer_mode_rounds     <- carried$rounds
        res$outer_mode_evals      <- carried$evals
        res$outer_mode_carried    <- TRUE
        return(res)
    }
    pm <- .joint_placement_mode(res, eval_logpost, set_warm = set_warm)
    if (!is.null(pm$declined)) {
        res$outer_mode_declined <- pm$declined
        return(res)
    }
    res$outer_mode_u          <- pm$mode_u
    res$outer_mode_cov_u      <- pm$cov_u
    res$outer_mode_axis_tags  <- pm$tags
    res$outer_mode_axis_names <- pm$names
    res$outer_mode_status     <- pm$status
    res$outer_mode_rounds     <- pm$rounds
    res$outer_mode_evals      <- pm$evals
    res
}
