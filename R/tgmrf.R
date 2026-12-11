#' User-defined GMRF latent block
#'
#' @description
#' `tgmrf()` lets a user define a Gaussian Markov random field as a latent
#' block in a tulpa model by supplying two R closures: a precision-matrix
#' factory `Q(theta)` and a log-prior on theta `prior(theta)`. The resulting
#' object plugs into a formula via `latent(tgmrf(...))` and is consumed by
#' every tulpa inference tier (Laplace, EM+Laplace, VI, nested_laplace+CCD,
#' NUTS, IMH-Laplace).
#'
#' This is the latent-side dual of `LikelihoodSpec`. `LikelihoodSpec` lets a
#' model package own the observation model; `tgmrf()` lets a script own a
#' single latent block.
#'
#' @details
#' For a Gaussian latent block `z ~ N(mu(theta), Q(theta)^{-1})`:
#'
#' \deqn{\log p(z\mid\theta) = \tfrac{1}{2}\log\det Q(\theta) - \tfrac{1}{2}(z - \mu(\theta))^\top Q(\theta)(z - \mu(\theta)) + \mathrm{const}}
#'
#' the gradient `-Q(z - mu)` and Hessian `-Q` wrt `z` are closed form, so the
#' user never writes gradient code. The Laplace inner step needs only
#' `Q(theta)` and `mu(theta)` at numeric `theta`. Marginal NUTS and VI use
#' finite differences of the inner Laplace marginal; every additional target
#' evaluation costs an inner mode solve. Pseudo-marginal IMH corrects that
#' approximation through unbiased importance integration. Marginal NUTS uses
#' a PSIS correction gate; [tulpa_tgmrf()] records each fit's target.
#'
#' @param Q A function `function(theta)` returning a sparse precision matrix
#'   of class `Matrix::sparseMatrix` (typically `dgCMatrix`). The matrix must
#'   be square and symmetric. Called once at registration with `theta = init`
#'   to infer `n_latent` and capture the sparsity pattern.
#' @param prior A function `function(theta)` returning a numeric scalar --
#'   the log-prior density at `theta`, `-Inf` outside its support. `theta` is
#'   the coordinate this density is written in, and its support is the
#'   support of the model. A declared `theta_domain` describes that support
#'   to the outer grid.
#' @param init Numeric vector of starting values for `theta`. Names, if
#'   present, become the canonical theta names.
#' @param theta_domain Optional named character vector giving the support of
#'   selected parameters in the coordinates received by `Q` and `prior`.
#'   Use `"positive"` for (0, Inf), `"correlation"` for (-1, 1), `"unit"`
#'   for (0, 1), or `"unbounded"` for the real line. The outer grid places
#'   levels on log, atanh, logit, or identity coordinates, respectively.
#'   Undeclared parameters keep their natural coordinate and receive no
#'   refinement levels. The prior remains a density on the supplied theta.
#' @param mu Optional function `function(theta)` returning a numeric vector
#'   of length `n_latent`. Default `NULL` is equivalent to a zero mean.
#' @param graph Optional sparse matrix specifying the upper bound on `Q`'s
#'   sparsity pattern. If supplied, the registration check verifies that
#'   the nonzero pattern of `Q(init)` is a subset.
#' @param grid_span Optional list with components `lower` and `upper`, each a
#'   numeric vector of length `length(init)`: the box the outer theta grid is
#'   laid over on the nested-Laplace path, and so the span of the pilot grid
#'   the IMH, VI and NUTS adapters start from. It places nodes; it does not
#'   restrict `theta`, whose support is that of `prior(theta)`. A stated span
#'   is kept as declared, where a default grid may be recentred on the
#'   posterior.
#' @param n_grid Optional integer: the number of equispaced outer-grid nodes
#'   per theta axis on the nested-Laplace path (length 1, recycled, or
#'   `length(init)`), each at least 2. `NULL` (default) takes the engine's
#'   default node count. The axis spans `grid_span` where supplied, else
#'   a fixed half-width around `init` on the domain's placement coordinate.
#' @param obs_idx Optional integer vector mapping each observation to a
#'   latent slot in `[1, n_latent]`. If `NULL` (default), the fit-time
#'   driver assumes `N == n_latent` and uses `seq_len(N)` -- i.e. one
#'   observation per latent slot, in row order.
#' @param name Optional character; cosmetic label used by `print()` /
#'   `summary()`.
#'
#' @return An object of class `c("tgmrf", "tulpa_latent_block")` with
#'   components:
#'   * `Q`, `prior`, `mu` -- the user closures (or `NULL` for `mu`).
#'   * `init`, `theta_names`, `theta_dim` -- hyperparameter metadata.
#'   * `n_latent` -- inferred from `Q(init)`.
#'   * `pattern` -- captured sparsity pattern as a `dgCMatrix` of 1s.
#'   * `graph` -- user-supplied pattern, validated against `pattern` if given.
#'   * `grid_span`, `name` -- passed through.
#'
#' @examples
#' # Periodic AR(1) block, wrap-around tridiagonal precision.
#' periodic_ar1 <- function(n) {
#'   tgmrf(
#'     Q = function(theta) {
#'       sigma <- exp(theta[1]); rho <- tanh(theta[2])
#'       d <- rep((1 + rho^2) / sigma^2, n)
#'       o <- rep(-rho / sigma^2, n)
#'       M <- Matrix::bandSparse(
#'         n, k = c(-1, 0, 1), diagonals = list(o, d, o)
#'       )
#'       M[1, n] <- M[n, 1] <- -rho / sigma^2
#'       methods::as(M, "CsparseMatrix")
#'     },
#'     prior = function(theta) {
#'       stats::dnorm(theta[1], 0, 1, log = TRUE) +
#'         stats::dnorm(theta[2], 0, 1, log = TRUE)
#'     },
#'     init = c(log_sigma = 0, atanh_rho = 0),
#'     name = "periodic_ar1"
#'   )
#' }
#'
#' blk <- periodic_ar1(20)
#' print(blk)
#'
#' @seealso [latent()] for the formula slot that consumes a `tgmrf` block.
#' @export
tgmrf <- function(Q, prior, init,
                  mu      = NULL,
                  graph   = NULL,
                  grid_span = NULL,
                  obs_idx = NULL,
                  name    = NULL,
                  n_grid  = NULL, theta_domain = NULL) {

  if (!is.function(Q))     stop("`Q` must be a function of theta.",     call. = FALSE)
  if (!is.function(prior)) stop("`prior` must be a function of theta.", call. = FALSE)
  if (!is.null(mu) && !is.function(mu)) {
    stop("`mu` must be NULL or a function of theta.", call. = FALSE)
  }

  init <- .tgmrf_check_init(init)
  .tgmrf_check_domain(theta_domain, init)

  # Evaluate Q(init) once to (1) catch user errors at registration, (2) infer
  # n_latent, (3) capture the sparsity pattern.
  Q0 <- tryCatch(
    Q(init),
    error = function(e) {
      stop("`Q(init)` raised an error: ", conditionMessage(e), call. = FALSE)
    }
  )
  if (!methods::is(Q0, "sparseMatrix")) {
    stop("`Q(init)` must return a Matrix::sparseMatrix (typically dgCMatrix); ",
         "got class ", paste(class(Q0), collapse = "/"), ".", call. = FALSE)
  }
  if (nrow(Q0) != ncol(Q0)) {
    stop("`Q(init)` must be square; got ", nrow(Q0), " x ", ncol(Q0), ".",
         call. = FALSE)
  }

  # Evaluate the user prior once at init.
  lp0 <- tryCatch(
    prior(init),
    error = function(e) {
      stop("`prior(init)` raised an error: ", conditionMessage(e), call. = FALSE)
    }
  )
  if (!is.numeric(lp0) || length(lp0) != 1L || !is.finite(lp0)) {
    stop("`prior(init)` must return a finite numeric scalar; got ",
         deparse(lp0), ".", call. = FALSE)
  }

  .tgmrf_block(Q0, "`Q(init)`", Q = Q, prior = prior, mu = mu, init = init,
               graph = graph, grid_span = grid_span, obs_idx = obs_idx,
               name = name,
               n_grid = n_grid, theta_domain = theta_domain, backend = "r")
}

# A tgmrf block's validated `init`, named theta_1, theta_2, ... when the caller
# left it unnamed.
.tgmrf_check_init <- function(init) {
  if (!is.numeric(init) || length(init) < 1L || any(!is.finite(init))) {
    stop("`init` must be a finite numeric vector of length >= 1.", call. = FALSE)
  }
  if (is.null(names(init))) names(init) <- paste0("theta_", seq_along(init))
  init
}

.tgmrf_check_domain <- function(theta_domain, init, span = NULL) {
  if (is.null(theta_domain)) return(invisible(NULL))
  nm <- names(theta_domain)
  if (!is.character(theta_domain) || !is.null(dim(theta_domain)) ||
      is.null(nm) || anyNA(nm) || any(!nzchar(nm)) || anyDuplicated(nm) ||
      anyDuplicated(names(init)) || any(!nm %in% names(init)) ||
      any(!theta_domain %in% setdiff(names(.NL_DOMAIN_TRANSFORM), "positive_atom"))) {
    stop("`theta_domain` must name parameters in `init` and give each one ",
         "of positive, correlation, unit or unbounded.", call. = FALSE)
  }
  for (a in nm) {
    j <- match(a, names(init))
    x <- c(init[j], span$lower[j], span$upper[j])
    if (!all(is.finite(x) & .NL_DOMAIN_TRANSFORM[[theta_domain[[a]]]]$in_domain(x))) {
      stop("`init` and `grid_span` for ", a, " must lie inside its `theta_domain`.",
           call. = FALSE)
    }
  }
}

# The block object both constructors return, from the precision at `init`
# (`Q0`, a sparse matrix) and the callables. `label` names Q(init) in the
# errors. Checks Q0 for symmetry, captures its sparsity pattern (1 where an
# entry is stored, so structural zeros a user keeps for pattern reuse are not
# penalised), and validates `graph`, `obs_idx`, `grid_span` and `n_grid` against
# it.
.tgmrf_block <- function(Q0, label, Q, prior, mu, init, graph, grid_span, obs_idx,
                         name, n_grid, theta_domain, backend, extra = list()) {
  n_latent <- nrow(Q0)
  if (n_latent < 1L) {
    stop(label, " must have at least one row/column.", call. = FALSE)
  }
  theta_dim <- length(init)

  # Coerce through generalMatrix first so unit-diagonal / unit-triangular
  # shortcuts (e.g. ddiMatrix(diag = "U"), dtCMatrix) materialise their
  # structural entries into the dgCMatrix slot. The tolerance allows a
  # dsCMatrix or floating-point round-trips through bandSparse / sparseMatrix.
  Qc  <- methods::as(methods::as(Q0, "generalMatrix"), "CsparseMatrix")
  Qc <- methods::as(Qc, "dMatrix")
  if (any(!is.finite(Qc@x))) {
    stop(label, " must contain finite precision entries.", call. = FALSE)
  }
  max_abs <- if (length(Qc@x) > 0L) max(abs(Qc@x)) else 0
  sym_err <- max(abs(Qc - Matrix::t(Qc)))
  if (sym_err > 1e-8 * max(1, max_abs)) {
    stop(label, " must be symmetric; max |Q - t(Q)| = ", format(sym_err),
         ".", call. = FALSE)
  }
  pattern <- Qc
  pattern@x <- rep(1, length(pattern@x))

  if (!is.null(mu)) {
    mu0 <- tryCatch(mu(init), error = function(e) {
      stop("`mu(init)` raised an error: ", conditionMessage(e), call. = FALSE)
    })
    if (is.null(mu0) && backend == "cpp") {
      mu <- NULL
    } else if (!is.numeric(mu0) || !is.null(dim(mu0)) ||
               length(mu0) != n_latent || any(!is.finite(mu0))) {
      stop("`mu(init)` must return a finite numeric vector of length ",
           n_latent, ".", call. = FALSE)
    }
  }

  if (!is.null(graph)) {
    if (!methods::is(graph, "sparseMatrix")) {
      stop("`graph` must be NULL or a Matrix::sparseMatrix.", call. = FALSE)
    }
    if (nrow(graph) != n_latent || ncol(graph) != n_latent) {
      stop("`graph` must be ", n_latent, " x ", n_latent, "; got ",
           nrow(graph), " x ", ncol(graph), ".", call. = FALSE)
    }
    covered <- (pattern != 0) & (graph != 0)
    extra_nz <- length(pattern@i) - Matrix::nnzero(covered, na.counted = FALSE)
    if (extra_nz > 0) {
      stop(label, " has ", extra_nz,
           " nonzero entries outside the supplied `graph` pattern.",
           call. = FALSE)
    }
  }

  if (!is.null(obs_idx)) {
    if (!.valid_one_based_indices(obs_idx, n_latent)) {
      stop("`obs_idx` must contain integer indices in [1, n_latent = ",
           n_latent, "].", call. = FALSE)
    }
    obs_idx <- as.integer(obs_idx)
  }

  if (!is.null(grid_span)) {
    if (!is.list(grid_span) || !all(c("lower", "upper") %in% names(grid_span))) {
      stop("`grid_span` must be a list with components `lower` and `upper`.",
           call. = FALSE)
    }
    if (length(grid_span$lower) != theta_dim ||
        length(grid_span$upper) != theta_dim) {
      stop("`grid_span$lower` and `grid_span$upper` must each have length ",
           theta_dim, ".", call. = FALSE)
    }
    .tgmrf_check_domain(theta_domain, init, grid_span)
    if (any(grid_span$lower >= grid_span$upper)) {
      stop("`grid_span$lower` must be strictly below `grid_span$upper` for ",
           "every theta.", call. = FALSE)
    }
  }

  structure(
    c(list(
      type        = "tgmrf",          # registry key for .NL_REGISTRY dispatch
      Q           = Q,
      prior       = prior,
      mu          = mu,
      init        = init,
      theta_names = names(init),
      theta_domain = theta_domain,
      theta_dim   = as.integer(theta_dim),
      n_latent    = as.integer(n_latent),
      pattern     = pattern,
      graph       = graph,
      grid_span   = grid_span,
      n_grid      = .tgmrf_check_n_grid(n_grid, theta_dim),
      obs_idx     = obs_idx,
      name        = name,
      backend     = backend
    ), extra),
    class = c("tgmrf", "tulpa_latent_block")
  )
}

# A tgmrf block's latent mean at `theta`, NULL for a zero-mean block. The one
# read of `mu(theta)`: the nested-Laplace cells and the exact joint density
# both take the mean from here.
.tgmrf_mean <- function(block, theta) {
  if (is.null(block$mu)) return(NULL)
  mu <- block$mu(theta)
  if (!is.numeric(mu) || length(mu) != block$n_latent || any(!is.finite(mu))) {
    stop("`mu(theta)` must have n_latent finite entries.", call. = FALSE)
  }
  as.numeric(mu)
}

# The per-axis outer-grid node count of a tgmrf block: NULL (the engine
# default) or integers >= 2, one per theta axis.
.tgmrf_check_n_grid <- function(n_grid, theta_dim, arg = "n_grid") {
  if (is.null(n_grid)) return(NULL)
  if (!is.numeric(n_grid) || anyNA(n_grid) || any(n_grid != round(n_grid)) ||
      any(n_grid < 2) || !length(n_grid) %in% c(1L, theta_dim)) {
    stop("`", arg, "` must be NULL or whole numbers >= 2, of length 1 or ",
         "length(init) = ", theta_dim, ".", call. = FALSE)
  }
  rep_len(as.integer(n_grid), theta_dim)
}


#' Mark an expression as a latent block in a tulpa formula
#'
#' @description
#' Wraps a user-defined latent block (currently a [tgmrf()] object) so the
#' formula parser can recognise and route it to the inference layer. The
#' call is structural -- it is never executed at fit time. The parser
#' evaluates the inner expression in the formula's environment, removes
#' the `latent(...)` term from the fixed-effects formula, and attaches the
#' resulting object to `parsed$latent_blocks`.
#'
#' @param block A `tgmrf` (or, in the future, `tgeneric`) object.
#' @return Returns `block` invisibly. Outside a formula context the call is
#'   a no-op pass-through.
#' @examples
#' n <- 8
#' blk <- tgmrf(
#'   Q = function(theta) Matrix::Diagonal(n, exp(-2 * theta[1])),
#'   prior = function(theta) stats::dnorm(theta[1], 0, 1, log = TRUE),
#'   init = c(log_sigma = 0))
#' parsed <- tulpa_parse_formula(y ~ x + latent(blk))
#' parsed$n_latent_blocks
#' @export
latent <- function(block) {
  invisible(block)
}


#' @rdname tgmrf
#' @param x A `tgmrf` block.
#' @param ... Passed from `summary()` to `print()`.
#' @export
print.tgmrf <- function(x, ...) {
  label <- x$name %||% "tgmrf"
  cat("<tgmrf>", if (!is.null(x$name)) paste0(" \"", x$name, "\"") else "", "\n", sep = "")
  cat("  n_latent : ", x$n_latent, "\n", sep = "")
  cat("  theta    : ", x$theta_dim, " dim (",
      paste(x$theta_names, collapse = ", "), ")\n", sep = "")
  init_str <- paste(format(x$init, digits = 4), collapse = ", ")
  cat("  init     : ", init_str, "\n", sep = "")
  nnz <- length(x$pattern@x)
  cat("  Q nnz    : ", nnz, " (", format(100 * nnz / x$n_latent^2, digits = 3),
      "% of dense)\n", sep = "")
  if (!is.null(x$grid_span)) {
    cat("  grid span: supplied\n")
  }
  if (!is.null(x$graph)) {
    cat("  graph    : supplied\n")
  }
  if (!is.null(x$mu)) {
    cat("  mu()     : supplied (non-zero mean)\n")
  }
  cat("  backend  : ", x$backend, "\n", sep = "")
  invisible(x)
}


#' @rdname tgmrf
#' @param object A `tgmrf` block.
#' @return `summary()` prints the block, its log prior at `init` and its grid span,
#'   and returns `object` invisibly.
#' @export
summary.tgmrf <- function(object, ...) {
  print(object, ...)
  cat("\nlog prior at init: ", format(object$prior(object$init), digits = 6),
      "\n", sep = "")
  if (!is.null(object$grid_span)) {
    cat("theta grid span:\n")
    tab <- rbind(lower = object$grid_span$lower,
                 upper = object$grid_span$upper)
    colnames(tab) <- object$theta_names
    print(tab)
  }
  invisible(object)
}
