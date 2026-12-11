#' User-defined GMRF latent block, compiled C++ backend
#'
#' @description
#' `tgmrf_cpp()` is the compiled-C++ analogue of [tgmrf()]. Where `tgmrf()`
#' takes R closures `Q(theta)` / `prior(theta)`, `tgmrf_cpp()` takes a
#' user-written `.cpp` file that defines the same kernels as templated C++
#' (so the same source compiles against every AD type tulpa uses). The
#' returned object has the same S3 class as `tgmrf()` -- `c("tgmrf",
#' "tulpa_latent_block")` -- so every downstream consumer (formula parser,
#' inference layers, S3 methods) treats the two paths identically. Only the
#' dispatch on `Q(theta)` differs: registry-stored function pointer
#' (`tgmrf_cpp()`) vs Rcpp::Function callback (`tgmrf()`).
#'
#' The user `.cpp` file must include `<tulpa/tgmrf.h>` and call the
#' `TULPA_REGISTER_TGMRF(id, Q_fn, mu_fn, log_prior_fn)` macro once. See
#' `inst/examples/tgmrf_periodic_ar1.cpp` for a worked example.
#'
#' @inheritParams tgmrf
#' @param cpp_file Absolute path to the user's `.cpp` file. The file is
#'   compiled via [Rcpp::sourceCpp()]. The cache key includes the source
#'   contents and every header tulpa exports under `include/tulpa/`.
#' @param id Character: the stable id used as the registry key. Must match
#'   the first argument of `TULPA_REGISTER_TGMRF` in the user's `.cpp`.
#' @param init,mu,graph,grid_span,obs_idx,name,n_grid Same arguments as
#'   [tgmrf()].
#'   `init` is required and supplies the canonical theta names. Leave `mu`
#'   at `NULL` and register the mean kernel with `TULPA_REGISTER_TGMRF`.
#' @param cache_dir Directory for Rcpp's `sourceCpp` cache. Defaults to a
#'   per-user location under `tools::R_user_dir("tulpa", "cache")`.
#' @param rebuild Force a recompile even if the cached DLL is up to date.
#'   Default `FALSE`.
#'
#' @return An object of class `c("tgmrf", "tulpa_latent_block")` with the
#'   same fields as [tgmrf()] plus `backend = "cpp"` and `cpp_id = id`. The
#'   `Q` / `prior` fields are R wrapper closures around the registered C++
#'   kernels, so callers (e.g. NUTS-over-theta) that hold the object can
#'   still call `block$Q(theta)` directly.
#'
#' @seealso [tgmrf()] for the R-closure path; [latent()] for the formula
#'   slot that consumes a `tgmrf` block.
#' @examples
#' \donttest{
#' # Compile the periodic AR(1) block shipped with the package (80 nodes,
#' # theta = (log sigma, atanh rho)) into a temporary cache, then evaluate
#' # its registered precision kernel at the initial theta.
#' cpp_file <- system.file("examples", "tgmrf_periodic_ar1.cpp",
#'                         package = "tulpa")
#' blk <- tgmrf_cpp(cpp_file, id = "tgmrf_periodic_ar1",
#'                  init = c(log_sigma = 0, atanh_rho = atanh(0.5)),
#'                  name = "periodic_ar1",
#'                  cache_dir = file.path(tempdir(), "tulpa-cache"))
#' blk$n_latent
#' Q <- blk$Q(c(0, atanh(0.5)))
#' dim(Q)
#' Q[1:3, 1:3]
#' }
#' @export
tgmrf_cpp <- function(cpp_file, id, init,
                      mu        = NULL,
                      graph     = NULL,
                      grid_span = NULL,
                      obs_idx   = NULL,
                      name      = NULL,
                      n_grid    = NULL,
                      cache_dir = tulpa_cache_dir(),
                      rebuild   = FALSE, theta_domain = NULL) {

  if (!is.null(mu)) {
    stop("Register the C++ mean kernel with TULPA_REGISTER_TGMRF, ",
         "or pass the R function `mu` to tgmrf().", call. = FALSE)
  }
  if (!is.character(cpp_file) || length(cpp_file) != 1L || is.na(cpp_file)) {
    stop("`cpp_file` must be a single non-NA character path.", call. = FALSE)
  }
  if (!file.exists(cpp_file)) {
    stop("`cpp_file` does not exist: ", cpp_file, call. = FALSE)
  }
  if (!is.character(id) || length(id) != 1L || is.na(id) || !nzchar(id)) {
    stop("`id` must be a single non-empty character string ",
         "matching the first argument of TULPA_REGISTER_TGMRF.", call. = FALSE)
  }
  init <- .tgmrf_check_init(init)
  .tgmrf_check_domain(theta_domain, init)

  # ---- 1. Compile (cached) ---------------------------------------------------
  # Make sure the user's `#include <tulpa/tgmrf.h>` resolves. Under an
  # installed package, Rcpp::depends(tulpa) picks up
  # <install>/include/tulpa/ automatically. Under devtools::load_all() the
  # headers live at <source>/inst/include/tulpa/ but Rcpp's LinkingTo
  # resolver looks at <source>/include/ (which does not exist). Prepend
  # the right path via PKG_CPPFLAGS so both paths work.
  inst_inc <- system.file("include", package = "tulpa")
  if (!nzchar(inst_inc) || !dir.exists(inst_inc)) {
    stop("Cannot locate tulpa's inst/include directory.", call. = FALSE)
  }
  cache_dir <- file.path(cache_dir,
                         paste0("tgmrf-", .tgmrf_cpp_cache_key(cpp_file, inst_inc)))
  if (!dir.exists(cache_dir)) dir.create(cache_dir, recursive = TRUE, showWarnings = FALSE)
  prev_flags <- Sys.getenv("PKG_CPPFLAGS", unset = NA)
  add_flag <- paste0('-I"', inst_inc, '"')
  new_flags <- if (is.na(prev_flags)) add_flag else paste(add_flag, prev_flags)
  Sys.setenv(PKG_CPPFLAGS = new_flags)
  on.exit({
    if (is.na(prev_flags)) Sys.unsetenv("PKG_CPPFLAGS")
    else Sys.setenv(PKG_CPPFLAGS = prev_flags)
  }, add = TRUE)

  # sourceCpp loads the user DLL; its static initializer fires
  # `tulpa_register_tgmrf(id, &spec)` via R_GetCCallable. After this point
  # the registry holds the spec under `id`. Rcpp's dependency-resolver
  # tries a few paths relative to the .cpp file's directory before falling
  # back to system.file("include", package = "tulpa") -- the first probes
  # fail with a normalizePath warning when the .cpp lives outside a source
  # tree (e.g. under inst/examples of the installed package). Suppress
  # that warning so the user sees a clean compile log.
  withCallingHandlers(
    Rcpp::sourceCpp(file = cpp_file, cacheDir = cache_dir,
                    rebuild = isTRUE(rebuild)),
    warning = function(w) {
      if (grepl("inst.?/include", conditionMessage(w))) {
        invokeRestart("muffleWarning")
      }
    }
  )

  # ---- 2. Verify registration ------------------------------------------------
  if (!.tulpa_tgmrf_registry_has(id)) {
    stop("The compiled DLL did not register a tgmrf spec under id = '", id,
         "'. Check that `cpp_file` contains exactly one ",
         "`TULPA_REGISTER_TGMRF(\"", id, "\", ...)` call.", call. = FALSE)
  }

  # ---- 3. One-shot Q(init) evaluation to capture n_latent + sparsity --------
  eval0 <- tryCatch(
    .tulpa_tgmrf_eval(id, as.numeric(init)),
    error = function(e) {
      stop("Registered Q(init) raised an error: ", conditionMessage(e),
           call. = FALSE)
    }
  )
  n_latent <- as.integer(eval0$n)
  if (n_latent < 1L) {
    stop("Registered Q(init) must have at least one row/column.", call. = FALSE)
  }
  Q0 <- Matrix::sparseMatrix(
    i = eval0$i, p = eval0$p, x = eval0$x,
    dims = c(n_latent, n_latent), index1 = FALSE
  )
  if (!is.numeric(eval0$log_prior) || !is.finite(eval0$log_prior)) {
    stop("Registered log_prior(init) must return a finite numeric scalar; got ",
         deparse(eval0$log_prior), ".", call. = FALSE)
  }

  # ---- 4. Build R-callable wrappers around the registered kernels -----------
  # These are not used during the inner Newton loop (the multi-block driver
  # talks to the C++ kernel directly via the registry), but they let
  # NUTS-over-theta / IMH / VI compute Q(theta') at arbitrary proposals
  # without round-tripping through R closures.
  Q_wrapper <- function(theta) {
    th <- as.numeric(theta)
    res <- .tulpa_tgmrf_eval(id, th)
    Matrix::sparseMatrix(
      i = res$i, p = res$p, x = res$x,
      dims = c(n_latent, n_latent), index1 = FALSE
    )
  }
  prior_wrapper <- function(theta) {
    res <- .tulpa_tgmrf_eval(id, as.numeric(theta))
    as.numeric(res$log_prior)
  }
  mu_wrapper <- function(theta) {
    .tulpa_tgmrf_eval_mu(id, as.numeric(theta))
  }
  .tgmrf_block(Q0, "Registered Q(init)", Q = Q_wrapper, prior = prior_wrapper,
               mu = mu_wrapper, init = init, graph = graph,
               grid_span = grid_span, obs_idx = obs_idx, name = name,
               n_grid = n_grid, theta_domain = theta_domain, backend = "cpp",
               extra = list(cpp_id = id,
                            cpp_file = normalizePath(cpp_file, mustWork = FALSE)))
}

#' Cache of `tgmrf_cpp()`-compiled DLLs
#'
#' @description
#' `tulpa_cache_dir()` reports the per-user directory under
#' `tools::R_user_dir("tulpa", "cache")` where [tgmrf_cpp()] keeps the objects
#' it compiles. Reporting the path does not create it: the directory appears
#' the first time a compile needs it.
#'
#' `tulpa_cache_clear()` deletes cached compilation output under
#' `tulpa_cache_dir()`. The cache holds build artefacts only -- a removed entry
#' is rebuilt by the next [tgmrf_cpp()] call on the same source -- so it can be
#' emptied at any time.
#'
#' @param create Create the directory if it is missing. `FALSE` (the default)
#'   only reports the path.
#' @param older_than Remove only entries whose last modification is more than
#'   this many days ago. `0` (the default) removes every entry.
#'
#' @return `tulpa_cache_dir()`: the absolute path (character) to the cache
#'   directory. `tulpa_cache_clear()`: the number of entries removed,
#'   invisibly.
#'
#' @examples
#' # Where compiled tgmrf_cpp() blocks are cached. Reporting creates nothing.
#' tulpa_cache_dir()
#'
#' # Clearing deletes the caller's own cached builds, so it runs only in an
#' # interactive session.
#' if (interactive()) {
#'   tulpa_cache_clear(older_than = 30)  # keep the last 30 days
#'   tulpa_cache_clear()                 # empty the cache
#' }
#'
#' @export
tulpa_cache_dir <- function(create = FALSE) {
  d <- tools::R_user_dir("tulpa", "cache")
  if (isTRUE(create) && !dir.exists(d)) {
    dir.create(d, recursive = TRUE, showWarnings = FALSE)
  }
  d
}

#' @rdname tulpa_cache_dir
#' @export
tulpa_cache_clear <- function(older_than = 0) {
  if (!is.numeric(older_than) || length(older_than) != 1L ||
      is.na(older_than) || older_than < 0) {
    stop("`older_than` must be a single non-negative number of days.",
         call. = FALSE)
  }
  d <- tulpa_cache_dir()
  if (!dir.exists(d)) return(invisible(0L))
  # Before content-keyed builds, sourceCpp put its platform directories
  # directly under d. Other subsystems also keep caches under this root.
  entries <- list.files(d, pattern = "^(tgmrf-[[:xdigit:]]{32}$|sourceCpp-)",
                        full.names = TRUE)
  entries <- entries[dir.exists(entries)]
  if (older_than > 0 && length(entries)) {
    age_days <- as.numeric(Sys.time() - file.mtime(entries), units = "days")
    entries <- entries[!is.na(age_days) & age_days > older_than]
  }
  if (!length(entries)) return(invisible(0L))
  unlink(entries, recursive = TRUE, force = TRUE)
  remaining <- file.exists(entries)
  if (any(remaining)) warning("Could not remove ", sum(remaining), " compiled cache entries.",
                              call. = FALSE)
  invisible(sum(!remaining))
}

# -- Internal accessors over the Rcpp-exported registry helpers ----------------
# Wrapped so .R files outside this one do not depend on the bare cpp_*
# symbol names (which would otherwise need to live in utils::globalVariables
# or be exported via @importFrom).
.tulpa_tgmrf_registry_has <- function(id) {
  cpp_tgmrf_registry_has(id)
}

.tulpa_tgmrf_eval <- function(id, theta) {
  cpp_tgmrf_eval(id, as.numeric(theta))
}

.tulpa_tgmrf_eval_mu <- function(id, theta) {
  cpp_tgmrf_eval_mu(id, as.numeric(theta))
}


# The compile-cache key of a tgmrf_cpp() source: its contents and those of
# every header under `<inst_inc>/tulpa/`, the tree `<tulpa/tgmrf.h>` reaches
# through its includes (the AD arena, ModelData and the data headers behind
# it). Rcpp::sourceCpp() rebuilds on a change to the source file alone, so a
# header left out of the key leaves a DLL compiled against the old header in
# the cache.
#' @keywords internal
.tgmrf_cpp_cache_key <- function(cpp_file, inst_inc) {
  headers <- sort(list.files(file.path(inst_inc, "tulpa"), recursive = TRUE,
                             full.names = TRUE))
  .fit_cache_hash(unname(tools::md5sum(c(cpp_file, headers))))
}
