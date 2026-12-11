#' Marginal fixed-effect Hessian for spatial-field Laplace fits
#'
#' The raw fixed-effect block of the joint Hessian gives the *conditional*
#' precision on \eqn{\beta \mid u^*}, which under-states uncertainty; this
#' returns the marginal precision instead.
#'
#' The correct marginal precision comes from a Schur complement on the
#' joint Hessian at the mode:
#'
#' \deqn{H_\beta^{\mathrm{marg}} = X'WX - X'WZ (Z'WZ + Q_u)^{-1} Z'WX}
#'
#' where \eqn{Z} is the obs->latent map (SPDE: projection matrix A;
#' NNGP: indicator from obs to unique-location field) and \eqn{Q_u}
#' is the spatial precision at the fitted hyperparameters.
#'
#' These helpers rebuild the spatial precision in R from the spec and
#' fitted hyperparameters, then solve via sparse Cholesky. The shape
#' matches what `cpp_laplace_fit_spde` / `cpp_laplace_fit_gp` use
#' internally -- Q construction here is a 1:1 port of `spde_qbuilder.h`
#' (orphan ridge included).
#'
#' @noRd
#' @name marginal_se_spatial
NULL


# --- SPDE Matern (range, sigma) <-> (kappa, tau) on d = 2 -----------------
# Marginal variance sigma^2 = 1 / (4*pi*nu * kappa^(2*nu) * tau^2)
# (Lindgren, Rue, Lindstrom 2011, d = 2, alpha = nu + 1), so
#   kappa = sqrt(8*nu) / range,
#   tau   = 1 / (sqrt(4*pi*nu) * kappa^nu * sigma).
# Single source for every site that maps hyperparameters to (kappa, tau);
# at nu = 1 this reduces to 1 / (sqrt(4*pi) * kappa * sigma).

#' @keywords internal
.spde_kappa_tau <- function(range, sigma, nu) {
  kappa <- sqrt(8 * nu) / range
  list(kappa = kappa,
       tau_spde = 1 / (sqrt(4 * pi * nu) * kappa^nu * sigma))
}

#' @keywords internal
.spde_range_sigma <- function(kappa, tau_spde, nu) {
  list(range = sqrt(8 * nu) / kappa,
       sigma = 1 / (sqrt(4 * pi * nu) * kappa^nu * tau_spde))
}


# --- SPDE precision rebuild (mirrors src/spde_qbuilder.h) -----------------

#' Rebuild the SPDE/Matern field precision matrix
#'
#' Rebuilds the sparse precision matrix `Q(kappa, tau)` of an SPDE/Matern
#' field from its mesh geometry and a `(kappa, tau)` hyperparameter pair,
#' mirroring the compiled builder (`src/spde_qbuilder.h`) that
#' `tulpa_nuts_spde()` and `fit_spde()` use internally. Intended for a caller
#' running its own outer-grid loop over `(range, sigma)` around a coupled
#' model tulpa's own SPDE front doors (`fit_spde()`, `spatial_spde()`) do not
#' fit directly -- e.g. a per-species community layer sharing one spatial
#' field.
#'
#' @param spatial A `spatial_spde()` / `spatial_spde_custom()` spec, carrying
#'   `n_mesh`, `C0_diag`, `G` and `nu`.
#' @param kappa Spatial frequency `kappa = sqrt(8*nu) / range`.
#' @param tau_spde SPDE precision scale (see [tulpa_spde_log_hyperprior()]'s
#'   `(range, sigma)` -> `(kappa, tau)` mapping via `.spde_kappa_tau()`).
#' @return A sparse `n_mesh x n_mesh` precision matrix.
#' @seealso [tulpa_spde_log_hyperprior()], [fit_spde()], [spatial_spde()]
#' @examples
#' n <- 6L
#' G <- Matrix::bandSparse(n, k = c(-1, 0, 1),
#'                         diagonals = list(rep(-1, n - 1), c(1, rep(2, n - 2), 1),
#'                                          rep(-1, n - 1)))
#' sp <- spatial_spde_custom(Matrix::Diagonal(n), G, Matrix::Diagonal(n),
#'                           prior_range = c(1, 0.5), prior_sigma = c(1, 0.01))
#' Q <- tulpa_spde_precision_Q(sp, kappa = sqrt(8) / 1, tau_spde = 1)
#' dim(Q)
#' @export
tulpa_spde_precision_Q <- function(spatial, kappa, tau_spde) {
  .spde_precision_Q(spatial, kappa, tau_spde)
}

#' @keywords internal
.spde_precision_Q <- function(spatial, kappa, tau_spde) {
  n_mesh <- spatial$n_mesh
  C0     <- as.numeric(spatial$C0_diag)
  G1     <- as(spatial$G, "CsparseMatrix")

  c0_eps   <- 1e-15
  is_orph  <- C0 <= c0_eps
  c0_inv   <- ifelse(C0 > c0_eps, 1 / C0, 0)
  Cmat     <- Matrix::Diagonal(n_mesh, C0)
  CinvDiag <- Matrix::Diagonal(n_mesh, c0_inv)

  rat <- rational_spde_coefficients(spatial$nu)
  k2   <- kappa * kappa
  tau2 <- tau_spde * tau_spde

  if (isTRUE(rat$is_integer)) {
    alpha <- as.integer(round(rat$alpha))
    # Q = tau^2 * K (C^-1 K)^(alpha-1) with K = kappa^2 C + G expands over the
    # operator chain M_0 = C, M_1 = G, M_j = G (C^-1 G)^(j-1) as
    #   tau^2 * sum_j choose(alpha, j) kappa^(2(alpha-j)) M_j.
    # Mirrors src/spde_qbuilder.h's rebuild(); alpha = 2 (nu = 1) is
    # kappa^4 C + 2 kappa^2 G + G C^-1 G.
    M <- vector("list", alpha + 1L)
    M[[1]] <- Cmat
    M[[2]] <- G1
    for (l in seq_len(alpha - 1L)) M[[l + 2L]] <- M[[l + 1L]] %*% CinvDiag %*% G1
    Q <- tau2 * Reduce(`+`, lapply(0:alpha, function(j) {
      choose(alpha, j) * k2^(alpha - j) * M[[j + 1L]]
    }))
  } else {
    # Fractional alpha: the covariance-based rational field does
    # NOT have a shifted-alpha=2 precision; its latent is a stack of components
    # (see .spde_rational_assemble). This analytic
    # marginal-SE path covers only the integer construction; fractional-nu field
    # SEs go through the assembly-based fit, not this rebuild.
    stop("Analytic SPDE marginal SEs are integer-nu only. ",
         "For fractional nu, the rational field SEs are not yet wired through ",
         "this path.", call. = FALSE)
  }

  if (any(is_orph)) {
    idx <- which(is_orph)
    Q <- Q + Matrix::sparseMatrix(
      i = idx, j = idx, x = 1.0, dims = c(n_mesh, n_mesh)
    )
  }

  Matrix::forceSymmetric(Q)
}


#' @noRd
.nngp_precision_Q <- function(spatial, sigma2_gp, phi_gp) {
  ni <- spatial$neighbor_info
  coords <- as.matrix(spatial$unique_coords)
  n <- nrow(coords)
  order <- ni$nn_order %||% seq_len(n)
  lower <- cpp_nngp_prior_precision(coords, ni$nn_idx, ni$nn_dist,
                                    as.integer(order - 1L), sigma2_gp, phi_gp,
                                    gp_cov_type(spatial))
  Matrix::sparseMatrix(i = lower$i, j = lower$j, x = lower$x, index1 = FALSE,
                       dims = c(n, n), symmetric = TRUE)
}

#' Build a length-n_obs -> length-n_units indicator design matrix Z
#'
#' The latent field lives on units -- unique coordinates for an NNGP field,
#' adjacency units for an areal one -- and each observation belongs to exactly
#' one, so `Z[i, j]` = 1 iff observation i sits on unit j.
#'
#' The map is passed in rather than read off the spec, because the two specs
#' that reach here name it differently: a GP spec carries `obs_to_loc`, an areal
#' spec carries `spatial_idx`. Reading one name served only one caller; for the
#' other the field was absent, the map silently became `seq_len(n_obs)`, and the
#' column index ran past `n_units` as soon as a location carried more than one
#' observation.
#'
#' @param obs_to_unit Per-observation unit index, or empty for one observation
#'   per unit.
#' @noRd
.field_design_Z <- function(obs_to_unit, n_units, n_obs) {
  n_units <- as.integer(n_units)
  if (length(obs_to_unit) == 0L) {
    if (n_obs != n_units) {
      stop("No observation -> unit map, but there are ", n_obs,
           " observations over ", n_units, " units; the identity map only ",
           "holds when they are equal.", call. = FALSE)
    }
    obs_to_unit <- seq_len(n_obs)
  }
  j <- as.integer(obs_to_unit)
  if (length(j) != n_obs) {
    stop("Observation -> unit map has length ", length(j), ", expected ",
         n_obs, ".", call. = FALSE)
  }
  if (anyNA(j) || min(j) < 1L || max(j) > n_units) {
    stop("Observation -> unit map indexes outside 1:", n_units, ".",
         call. = FALSE)
  }
  Matrix::sparseMatrix(i = seq_len(n_obs), j = j, x = 1.0,
                       dims = c(n_obs, n_units))
}


#' n_obs x n_re_groups indicator design for an iid RE block
#'
#' `re_idx` is the 1-based per-observation group index. Observations whose
#' group falls outside `1:n_re_groups` contribute no RE column, matching the
#' `g >= 0 && g < n_re_groups` guard in the C++ kernels.
#'
#' @noRd
.re_design <- function(re_idx, n_re_groups, n_obs) {
  if (n_re_groups <= 0L) {
    return(Matrix::sparseMatrix(i = integer(0), j = integer(0), x = numeric(0),
                                dims = c(n_obs, 0L)))
  }
  g  <- as.integer(re_idx)
  ok <- which(g >= 1L & g <= n_re_groups)
  Matrix::sparseMatrix(i = ok, j = g[ok], x = 1.0,
                       dims = c(n_obs, as.integer(n_re_groups)))
}


#' Schur complement of the latent block out of the joint Hessian
#'
#' Given the fixed-effect design `X`, the combined latent design `D` (the iid
#' RE indicator block stacked with the spatial-field design), the latent prior
#' precision `Q_latent`, and the GLM weights `W`, returns the marginal fixed-
#' effect precision `H_beta = X'WX - (X'WD) (D'WD + Q_latent)^{-1} (X'WD)'`.
#' Shared by the SPDE and NNGP marginal-SE paths.
#'
#' `constr` (optional, `ncol(D) x m`) holds hard linear constraints
#' `constr' u = 0` on the latent -- the sum-to-zero of an intrinsic field. The
#' latent is then integrated over the constrained subspace only, so the Schur
#' complement takes the constrained latent covariance
#' `P^{-1} - P^{-1} A (A' P^{-1} A)^{-1} A' P^{-1}` (conditioning by kriging,
#' Rue & Held 2005) in place of `P^{-1}`, `P = D'WD + Q_latent`. Without it the
#' augmentation's finite variance on the intrinsic field's level, which the
#' intercept aliases, lands in the intercept's standard error
#' (gcol33/tulpa#901).
#'
#' @noRd
.schur_H_beta <- function(X, D, Q_latent, W, constr = NULL) {
  D    <- as(D, "CsparseMatrix")
  WX   <- W * X
  WD   <- as(W * D, "CsparseMatrix")
  XtWX <- crossprod(X, WX)
  XtWD <- as.matrix(Matrix::crossprod(X, WD))
  DtWD <- Matrix::crossprod(D, WD)

  P_uu <- Matrix::forceSymmetric(DtWD + Q_latent)
  R    <- Matrix::Cholesky(P_uu, LDL = FALSE, perm = TRUE)
  sol  <- Matrix::solve(R, t(XtWD), system = "A")
  H    <- as.matrix(XtWX) - XtWD %*% as.matrix(sol)
  if (!is.null(constr) && ncol(constr) > 0L) {
    Pa <- as.matrix(Matrix::solve(R, as.matrix(constr), system = "A"))
    G  <- XtWD %*% Pa                     # (X'WD) P^{-1} A
    H  <- H + G %*% solve(crossprod(as.matrix(constr), Pa), t(G))
  }
  (H + t(H)) / 2
}


# Both marginal functions take the optional iid RE block so an SPDE / NNGP fit
# carrying one slices its [beta, re, field] mode correctly and Schurs the RE
# columns out of the joint Hessian alongside the field. With
# n_re_groups = 0 the RE design is empty and the result is the field-only Schur.

# The marginal-beta Schur every spatial field shares. A field type supplies only
# three things:
#
#   n_field  total latent dimension of the field block(s)
#   Z_field  its observation -> field design, d_fac already folded in
#   Q_field  its precision at the hyperparameters used in the fit
#
# Everything around them is identical across gp / spde / car_proper / icar /
# bym2 / hsgp: split the mode into (beta, u), stack the iid RE design beside the
# field, evaluate eta and the GLM weights at the mode, and block the RE
# precision in front of the field's. A field with several blocks (BYM2's phi +
# theta) passes the combined design and the combined precision, which is the
# same matrix `bdiag` would build block by block.
#
# `constr_field` (optional, `n_field x m`) is the field's hard sum-to-zero
# constraints, the columns of an intrinsic block the inner solve centred
# (.schur_H_beta conditions on them; gcol33/tulpa#901).
.marginal_H_beta_field <- function(mode, X, family, phi, n_trials,
                                   weights, offset,
                                   n_field, Z_field, Q_field,
                                   re_idx, n_re_groups, sigma_re, y,
                                   constr_field = NULL) {
  p     <- ncol(X)
  n_obs <- nrow(X)

  beta <- mode[seq_len(p)]
  u    <- mode[p + seq_len(n_re_groups + n_field)]

  D_re <- .re_design(re_idx, n_re_groups, n_obs)
  D    <- cbind(D_re, Z_field)

  eta <- as.numeric(X %*% beta) + (offset %||% 0) + as.numeric(D %*% u)
  W   <- glmm_weights(eta, family, n_trials, phi, y = y)
  if (!is.null(weights)) W <- W * weights

  tau_re   <- 1 / (sigma_re^2 + 1e-10)
  Q_latent <- Matrix::bdiag(
    Matrix::Diagonal(n_re_groups, x = tau_re),
    Q_field
  )

  constr <- if (!is.null(constr_field)) {
    rbind(matrix(0, n_re_groups, ncol(constr_field)), as.matrix(constr_field))
  }
  .schur_H_beta(X, D, Q_latent, W, constr = constr)
}


#' @keywords internal
.marginal_H_beta_gp <- function(mode, X, spatial, family, phi,
                                n_trials, weights = NULL, offset = NULL,
                                sigma2_gp, phi_gp,
                                re_idx = NULL, n_re_groups = 0L,
                                sigma_re = 1.0, y) {
  n_spatial <- spatial$n_spatial %||% nrow(spatial$unique_coords)

  .marginal_H_beta_field(
    mode, X, family, phi, n_trials, weights, offset,
    n_field = n_spatial,
    Z_field = .field_design_Z(spatial$obs_to_loc, n_spatial, nrow(X)),
    Q_field = .nngp_precision_Q(spatial, sigma2_gp, phi_gp),
    re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y
  )
}


#' @keywords internal
.marginal_H_beta_spde <- function(mode, X, spatial, family, phi,
                                  n_trials, weights = NULL, offset = NULL,
                                  range_val, sigma_val,
                                  re_idx = NULL, n_re_groups = 0L,
                                  sigma_re = 1.0, y) {
  p      <- ncol(X)
  n_obs  <- nrow(X)
  n_mesh <- spatial$n_mesh
  beta   <- mode[seq_len(p)]
  tau_re <- 1 / (sigma_re^2 + 1e-10)

  # Fractional nu: the covariance-based rational field. The
  # latent is the stack x ~ N(0, Q_rat^{-1}) of its components on the non-orphan
  # submesh, with obs -> latent map A_eff = A Pr; the field is u = Pr x. The
  # marginal-beta Schur is parameterisation-invariant, so it runs on (A_eff,
  # Q_rat) exactly as the integer path runs on (A, Q_spde). eta at the mode reads
  # off the field-space mesh block (A w = A_eff x), so W needs no x.
  if (.spde_nu_is_fractional(spatial$nu)) {
    order <- .spde_rational_order(spatial)
    asm   <- .spde_assemble_at(spatial, range_val, sigma_val, order = order)
    A_full     <- as(spatial$A, "CsparseMatrix")
    D_re       <- .re_design(re_idx, n_re_groups, n_obs)
    u_re       <- if (n_re_groups > 0L) mode[p + seq_len(n_re_groups)] else numeric(0)
    field_full <- mode[p + n_re_groups + seq_len(n_mesh)]
    eta <- as.numeric(X %*% beta) + (offset %||% 0) +
           (if (n_re_groups > 0L) as.numeric(D_re %*% u_re) else 0) +
           as.numeric(A_full %*% field_full)
    W <- glmm_weights(eta, family, n_trials, phi, y = y)
    if (!is.null(weights)) W <- W * weights
    Q_latent <- Matrix::bdiag(Matrix::Diagonal(n_re_groups, x = tau_re), asm$Q)
    D        <- cbind(D_re, asm$A_eff)
    return(.schur_H_beta(X, D, Q_latent, W))
  }

  # Q_spde at the (range, sigma) used in the fit
  .kt      <- .spde_kappa_tau(range_val, sigma_val, spatial$nu)

  .marginal_H_beta_field(
    mode, X, family, phi, n_trials, weights, offset,
    n_field = n_mesh,
    Z_field = as(spatial$A, "CsparseMatrix"),
    Q_field = .spde_precision_Q(spatial, .kt$kappa, .kt$tau_spde),
    re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y
  )
}


# --- Proper-CAR precision + marginal H_beta -------------------------------

#' CAR precision matrix of an adjacency graph
#'
#' The conditional autoregressive precision `Q = tau * (D - rho * W)`, with `W`
#' the adjacency matrix and `D` the diagonal matrix of neighbour counts. At
#' `rho = 1` it is the intrinsic (ICAR) precision, the graph Laplacian, whose
#' null space holds one constant direction per connected component; it is
#' returned without an identifying augmentation, so a caller imposes the
#' sum-to-zero constraints itself. For `rho` strictly inside the range set by
#' the eigenvalues of `D^{-1/2} W D^{-1/2}` (in particular `0 <= rho < 1` on a
#' graph without isolated nodes) it is a proper, full-rank precision.
#'
#' @param adjacency Square symmetric 0/1 adjacency matrix (dense or sparse).
#' @param rho Spatial dependence parameter.
#' @param tau Precision scale.
#' @return A sparse symmetric precision matrix (`dsCMatrix`).
#' @seealso [spatial_car()], [spatial_car_proper()], [tulpa_latent_ascent()]
#' @examples
#' A <- matrix(0, 4, 4); A[cbind(1:3, 2:4)] <- 1; A <- A + t(A)
#' tulpa_car_precision_Q(A)              # path-graph Laplacian
#' tulpa_car_precision_Q(A, rho = 0.9)   # proper CAR
#' @export
tulpa_car_precision_Q <- function(adjacency, rho = 1, tau = 1) {
  .check_scalar(rho, "rho")
  .check_scalar(tau, "tau", positive = TRUE)
  W <- as(.validate_adjacency_arg(adjacency), "CsparseMatrix")
  deg <- Matrix::rowSums(W)
  Matrix::forceSymmetric(tau * (Matrix::Diagonal(nrow(W), deg) - rho * W))
}

#' Proper-CAR precision Q = tau * (D - rho W) at fixed (tau, rho) for a spatial
#' spec, matching `tulpa::add_car_proper_prior` / the nested CAR_proper
#' precision builder.
#'
#' @noRd
.car_proper_precision_Q <- function(spatial, tau, rho) {
  tulpa_car_precision_Q(spatial$adjacency, rho = rho, tau = tau)
}

#' @keywords internal
.marginal_H_beta_car_proper <- function(mode, X, spatial, family, phi,
                                        n_trials, weights = NULL, offset = NULL,
                                        tau, rho,
                                        re_idx = NULL, n_re_groups = 0L,
                                        sigma_re = 1.0, y) {
  n_units <- nrow(spatial$adjacency)

  .marginal_H_beta_field(
    mode, X, family, phi, n_trials, weights, offset,
    n_field = n_units,
    Z_field = .field_design_Z(spatial$spatial_idx, n_units, nrow(X)),
    Q_field = .car_proper_precision_Q(spatial, tau, rho),
    re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y
  )
}


# --- Intrinsic areal (ICAR / CAR / BYM2) precision + marginal H_beta -------

#' Connected components of an adjacency graph, as a list of node-index vectors
#'
#' Traverses the sparse structure of W + W' (`.adj_component_labels`,
#' shared with the adjacency validator), so an edge stored in one triangle only
#' still joins its endpoints and no dense copy is made. Returns what
#' `graph_partition` (`inst/include/tulpa/graph_components.h`) returns -- the
#' actual component MEMBERSHIP, not just a count -- so a genuine disconnected
#' map (a mainland plus islands) pins each component's constant over that
#' component's real nodes rather than an equal-size contiguous split.
#' Components are ordered by their lowest node, members increasing.
#'
#' @noRd
.graph_components <- function(adjacency) {
  lab <- .adj_component_labels(adjacency)
  if (length(lab) == 0L) return(list())
  unname(split(seq_along(lab), factor(lab, levels = seq_len(max(lab)))))
}

#' Number of connected components of an adjacency graph
#'
#' Component labels are consecutive integers starting at one.
#'
#' @noRd
.graph_n_components <- function(adjacency) max(0L, .adj_component_labels(adjacency))

#' Intrinsic ICAR field precision, augmented to full rank
#'
#' `L = D - W` (degree minus adjacency) plus the sum-to-zero augmentation
#' `sum_c 1_c 1_c' / J_c` that identifies each component's constant null
#' direction (`inst/include/tulpa/sum_to_zero.h`). The components are the actual
#' connected components of the graph (`.graph_components`), each pinned over its
#' own node set of size `J_c` -- matching `for_each_icar_component`
#' (`src/icar_kernel.h`), so an unequal / non-contiguous disconnected map
#' reconstructs the same precision the kernel penalizes with.
#'
#' The conditional Laplace kernel passes `tau_spatial = 1` on both the ICAR/CAR
#' path (`R/fit_laplace.R`) and the BYM2 structured block (which carries sigma
#' and rho in its `d_fac` instead), and the field enters the linear predictor
#' with `d_fac = 1`, so this is exactly the field block of that fit's joint
#' Hessian. `test-marginal-se-areal.R` pins it against the kernel's own
#' `log_prior_icar`.
#'
#' `node_prec` (optional, one multiplier per node, constant within a
#' component) scales each component's block, `diag(node_prec) Q_aug` -- the
#' per-component BYM2 scaling the kernels apply to the structured prior
#' (`.bym2_component_scaling()`, gcol33/tulpa#902).
#'
#' @noRd
.icar_precision_Q <- function(spatial, node_prec = NULL) {
  W   <- as(Matrix::Matrix(as.matrix(spatial$adjacency), sparse = TRUE),
            "CsparseMatrix")
  n   <- nrow(W)
  deg <- Matrix::rowSums(W)
  Q   <- Matrix::Diagonal(n, deg) - W

  # Augmentation sum_c 1_{C_c} 1_{C_c}' / |C_c| over the TRUE components.
  ii <- jj <- integer(0); xx <- numeric(0)
  for (cc in .graph_components(spatial$adjacency)) {
    jc <- length(cc)
    if (jc == 0L) next
    ii <- c(ii, rep(cc, times = jc))
    jj <- c(jj, rep(cc, each  = jc))
    xx <- c(xx, rep(1 / jc, jc * jc))
  }
  if (length(ii)) {
    Q <- Q + Matrix::sparseMatrix(i = ii, j = jj, x = xx, dims = c(n, n))
  }
  if (!is.null(node_prec)) Q <- Matrix::Diagonal(n, node_prec) %*% Q
  Matrix::forceSymmetric(Q)
}


#' @keywords internal
.marginal_H_beta_icar <- function(mode, X, spatial, family, phi,
                                  n_trials, weights = NULL, offset = NULL,
                                  re_idx = NULL, n_re_groups = 0L,
                                  sigma_re = 1.0, y) {
  n_units <- nrow(spatial$adjacency)

  .marginal_H_beta_field(
    mode, X, family, phi, n_trials, weights, offset,
    n_field = n_units,
    Z_field = .field_design_Z(spatial$spatial_idx, n_units, nrow(X)),  # d_fac = 1
    Q_field = .icar_precision_Q(spatial),
    re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y,
    # The whole-field sum the kernel centres (centre_intrinsic_level).
    constr_field = matrix(1, n_units, 1L)
  )
}


#' Marginal `H_beta` for a BYM2 field
#'
#' The latent is the two-block `[phi (structured), theta (unstructured)]`
#' convolution; each enters the linear predictor through the field indicator
#' scaled by its `d_fac` (`sigma * sqrt(rho) * scale_factor` for phi,
#' `sigma * sqrt(1 - rho)` for theta), with `phi` carrying the augmented ICAR precision
#' `.icar_precision_Q` and `theta ~ N(0, I)`. The conditional Laplace kernel
#' hardcodes `sigma = 1`, `rho = 0.5`.
#'
#' @noRd
.marginal_H_beta_bym2 <- function(mode, X, spatial, family, phi,
                                  n_trials, weights = NULL, offset = NULL,
                                  sigma_spatial = 1.0, rho = 0.5,
                                  re_idx = NULL, n_re_groups = 0L,
                                  sigma_re = 1.0, y) {
  n_units      <- nrow(spatial$adjacency)
  scale_factor <- spatial$scale_factor %||% 1.0

  d_phi   <- sigma_spatial * sqrt(rho + 1e-10) * scale_factor
  d_theta <- sigma_spatial * sqrt(1 - rho + 1e-10)
  Z_ind   <- .field_design_Z(spatial$spatial_idx, n_units, nrow(X))

  # Layout: [beta, re, phi (structured), theta (unstructured)]. d_fac folded
  # into the design; the prior stays on the raw phi / theta.
  .marginal_H_beta_field(
    mode, X, family, phi, n_trials, weights, offset,
    n_field = 2L * n_units,
    Z_field = cbind(d_phi * Z_ind, d_theta * Z_ind),
    Q_field = Matrix::bdiag(
      .icar_precision_Q(spatial, spatial$node_prec),  # phi: augmented ICAR
      Matrix::Diagonal(n_units, x = 1.0)   # theta: iid
    ),
    re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y,
    # Only the structured phi is intrinsic and centred; theta is proper. The
    # level is the node_prec-weighted sum, the kernel's level_weights.
    constr_field = matrix(c(spatial$node_prec %||% rep(1, n_units),
                            rep(0, n_units)), 2L * n_units, 1L)
  )
}


# --- HSGP marginal H_beta -------------------------------------------------

#' @keywords internal
.marginal_H_beta_hsgp <- function(mode, X, spatial, family, phi,
                                  n_trials, weights = NULL, offset = NULL,
                                  phi_basis, lambda_eig, sigma2, lengthscale,
                                  re_idx = NULL, n_re_groups = 0L,
                                  sigma_re = 1.0, y) {
  M <- ncol(phi_basis)

  # The latent coefficients carry an N(0, I) prior; the square root of the
  # field kernel's spectral density is folded into the design, the loading
  # make_hsgp_block's basis_eval applies.
  sqrt_S <- cpp_hsgp_sqrt_spectral(
    as.numeric(lambda_eig), sigma2, lengthscale,
    .hsgp_kernel_code(.hsgp_spec_kernel(spatial)))
  PhiS <- sweep(phi_basis, 2, sqrt_S, `*`)
  if (M > nrow(phi_basis)) {
    PhiS <- cpp_hsgp_observation_projection(phi_basis, phi_basis, sqrt_S)$basis
    M <- ncol(PhiS)
  }

  .marginal_H_beta_field(
    mode, X, family, phi, n_trials, weights, offset,
    n_field = M,
    Z_field = Matrix::Matrix(PhiS, sparse = TRUE),
    Q_field = Matrix::Diagonal(M, x = 1.0),
    re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y
  )
}


# The marginal fixed-effect precision of a conditional spatial-field Laplace
# fit at the hyperparameters its mode was solved at: the Schur complement of
# the field (and any iid RE block) out of the joint curvature, plus the
# fixed-effect prior's precision. The joint curvature of the non-spatial path
# carries that prior already (.laplace_marginal_H_fixed()); the Schur forms
# below are built from the likelihood and the latent priors, so the prior is
# added here, the engine default when `beta_prior` is NULL. `result` is the
# kernel's fit, read for the hyperparameters each field type was solved at.
# NULL for a field type without a Schur form, and with a warning when the
# Schur complement could not be formed.
#' @keywords internal
.spatial_marginal_H_beta <- function(spatial, result, X, family, phi, n_trials,
                                     weights = NULL, offset = NULL,
                                     re_idx = NULL, n_re_groups = 0L,
                                     sigma_re = 1.0, y, beta_prior = NULL) {
  type <- if (spatial$type == "car") "icar" else spatial$type
  form <- switch(type,
    spde = list(fn = .marginal_H_beta_spde, label = "SPDE", args = list(
      range_val = result$range %||% spatial$prior_range[1],
      sigma_val = result$sigma %||% spatial$prior_sigma[1])),
    gp = list(fn = .marginal_H_beta_gp, label = "NNGP", args = list(
      sigma2_gp = result$sigma2_gp %||% spatial$sigma2_gp %||% 1.0,
      phi_gp    = result$phi_gp    %||% spatial$phi_gp    %||% 1.0)),
    car_proper = list(fn = .marginal_H_beta_car_proper, label = "CAR_proper",
      args = list(tau = result$tau %||% 1.0, rho = result$rho %||% 0.5)),
    icar = list(fn = .marginal_H_beta_icar, label = "ICAR/CAR", args = list()),
    # The conditional BYM2 kernel holds sigma = 1, rho = 0.5; the Schur is
    # built at those same values.
    bym2 = list(fn = .marginal_H_beta_bym2, label = "BYM2", args = list(
      sigma_spatial = 1.0, rho = 0.5)),
    hsgp = list(fn = .marginal_H_beta_hsgp, label = "HSGP", args = list(
      phi_basis = result$phi_basis, lambda_eig = result$lambda_eig,
      sigma2 = result$sigma2 %||% 1.0,
      lengthscale = result$lengthscale %||% 1.0)),
    NULL)
  if (is.null(form)) return(NULL)
  H <- tryCatch(
    do.call(form$fn, c(list(
      mode = result$mode, X = X, spatial = spatial, family = family,
      phi = phi, n_trials = n_trials, weights = weights, offset = offset,
      re_idx = re_idx, n_re_groups = n_re_groups, sigma_re = sigma_re, y = y),
      form$args)),
    error = function(e) {
      warning("Marginal H_beta (", form$label, " Schur) failed: ",
              conditionMessage(e), ". Returning H_beta = NULL.", call. = FALSE)
      NULL
    })
  if (is.null(H)) return(NULL)
  H + diag(.beta_prior_precision(beta_prior, ncol(X)), ncol(X))
}

# Per-coefficient precision of a fixed-effect prior as the kernels resolve
# it: `1 / sd^2` of a normalized `beta_prior` (0 at sd = Inf), the engine
# default `1 / .tulpa_prior_sd("laplace")^2` when it is NULL.
#' @keywords internal
.beta_prior_precision <- function(beta_prior, p) {
  if (is.null(beta_prior)) return(rep(1 / .tulpa_prior_sd("laplace")^2, p))
  1 / .normalize_beta_prior(beta_prior, p)$sd^2
}
