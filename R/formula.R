#' Formula parsing for tulpa models
#'
#' @description
#' Parses mixed-model formulas by walking the formula's abstract syntax tree.
#' R formulas are already parse trees -- we do structural recursion to find
#' random effect terms (`|` nodes) and separate them from fixed effects.
#'
#' @return The formula helpers documented in this family return parsed-formula
#'   structures (lists describing the fixed effects, random-effect terms, and
#'   latent blocks); see each function's own help page.
#'
#' @name tulpa_formula
NULL

# ============================================================================
# Core AST operations: findbars / nobars
#
# A formula like y ~ x + (1 | g) + (x || g2) is a nested call object:
#   ~(y, +(+(x, (|(1, g))), (||(x, g2))))
#
# findbars: collect all | and || nodes (random effects)
# nobars:  rewrite the tree with bar terms removed (fixed effects)
# ============================================================================

#' Bar terms of a formula's parse tree
#'
#' @description
#' `findbars()` recursively walks the formula AST and collects all `|` and
#' `||` nodes found inside parentheses. These are the random effect
#' specifications.
#'
#' `nobars()` recursively rewrites the formula AST, removing any `|` or `||`
#' nodes found inside parentheses. It returns the fixed-effects-only formula.
#'
#' @param term A language object (formula term)
#' @return `findbars()`: a list of language objects, each a `|` or `||` call.
#'   `nobars()`: a language object with all bar terms removed, or NULL if
#'   nothing remains.
#' @keywords internal
#' @examples
#' findbars(y ~ x + (1 | g) + (1 + x | h))
#' nobars(y ~ x + (1 | g) + (1 + x | h))
#' @export
findbars <- function(term) {
  if (is.name(term) || !is.language(term)) return(NULL)

  if (term[[1]] == as.name("(")) {
    inner <- term[[2]]
    if (is.call(inner) && (inner[[1]] == as.name("|") || inner[[1]] == as.name("||"))) {
      return(list(inner))
    }
    return(findbars(inner))
  }

  if (term[[1]] == as.name("|") || term[[1]] == as.name("||")) {
    return(list(term))
  }

  if (!is.call(term)) return(NULL)
  op <- term[[1]]
  if (!is.name(op) || !(as.character(op) %in% .FORMULA_OPS)) return(NULL)

  if (length(term) == 2) {
    return(findbars(term[[2]]))
  }

  c(findbars(term[[2]]), findbars(term[[3]]))
}

# ----------------------------------------------------------------------------
# One walker behind every RHS stripper.
#
# The tree the strippers rewrite is the formula's OPERATOR tree: the heads in
# `.FORMULA_OPS` are the only ones that combine model terms, so they are the
# only ones a stripper descends through. Every other call -- a covariate
# transform such as `poly(x, 2, raw = TRUE)`, `splines::ns(x, df = 3)`,
# `cut(x, breaks = b)` -- is a LEAF: it is carried through as it stands, head,
# arguments, argument names and all. Rebuilding such a call from
# `call(deparse(head), term[[2]], term[[3]])` discarded every argument name and
# every argument past the second, and turned a namespaced head into a
# backtick-quoted name (gcol33/tulpa#664).
#
# `drop` is the predicate that decides which terms this stripper removes; it is
# read before the operator test, so a matching call is removed wherever it sits
# and a non-matching one is never recursed into.
# ----------------------------------------------------------------------------
.FORMULA_OPS <- c("~", "+", "-", "*", "/", ":", "^", "%in%", "(", "|", "||")

.strip_rhs <- function(term, drop) {
  if (is.name(term) || !is.language(term)) return(term)
  if (isTRUE(drop(term))) return(NULL)
  if (!is.call(term)) return(term)

  op <- term[[1]]
  if (!is.name(op) || !(as.character(op) %in% .FORMULA_OPS)) return(term)

  if (length(term) == 2L) {
    nb <- .strip_rhs(term[[2]], drop)
    if (is.null(nb)) return(NULL)
    return(as.call(list(op, nb)))
  }

  nb_left  <- .strip_rhs(term[[2]], drop)
  nb_right <- .strip_rhs(term[[3]], drop)

  if (is.null(nb_left) && is.null(nb_right)) return(NULL)
  if (is.null(nb_left))  return(nb_right)
  if (is.null(nb_right)) return(nb_left)

  as.call(list(op, nb_left, nb_right))
}

.is_bar_call <- function(x) {
  is.call(x) && (identical(x[[1]], as.name("|")) || identical(x[[1]], as.name("||")))
}

#' @rdname findbars
#' @export
nobars <- function(term) {
  .strip_rhs(term, function(x) {
    is.call(x) && identical(x[[1]], as.name("(")) && length(x) >= 2L &&
      .is_bar_call(x[[2]])
  })
}

# ============================================================================
# Latent block terms: latent(<tgmrf object>) anywhere in the RHS
#
# Same shape as findbars / nobars but matches `latent(...)` calls. The inner
# expression is evaluated in the formula environment at parse time to recover
# the latent-block object (currently a tgmrf S3 object; tgeneric in future).
# ============================================================================

#' Find all latent(...) calls in a formula's parse tree
#'
#' Recursively walks the formula AST and collects all `latent(...)` calls.
#' The matched calls are returned unevaluated; [tulpa_parse_formula()]
#' resolves them in the formula's environment.
#'
#' @param term A language object (formula term)
#' @return A list of language objects, each a `latent(...)` call
#' @noRd
find_latent_terms <- function(term) {
  find_special_terms(term, "latent", .is_latent_call)
}

#' Remove all latent(...) calls from a formula's parse tree
#'
#' Mirror of [nobars()] for `latent(...)` calls.
#'
#' @param term A language object (formula term)
#' @return A language object with all `latent(...)` calls removed, or NULL
#'   if nothing remains.
#' @noRd
no_latent_terms <- function(term) {
  no_special_terms(term, "latent", .is_latent_call)
}

# A `latent(...)` call is a latent block when it wraps exactly one argument.
.is_latent_call <- function(cl) length(cl) == 2L

# ----------------------------------------------------------------------------
# Special model terms: spatial(col) / temporal(col)
#
# These name a single data column (the per-observation spatial unit / time
# index); the structure + adjacency/coords arrive through tulpa()'s spatial= /
# temporal= argument, not the formula. The finder/stripper mirror nobars()
# but are parameterised by the wrapper name, so spatial, temporal and latent
# share one walker. (latent(...) evaluates its argument to an object, a
# different semantics from naming a column; only the walk is shared.)
# ----------------------------------------------------------------------------

# Collect all `fname(...)` calls on the rhs (fname = "spatial" / "temporal").
# `pred` optionally selects which matched-name calls to own: a `fname(...)`
# call is always treated atomically (a special term is never recursed into),
# and `pred(call)` decides whether THIS finder owns it. `pred = NULL` owns
# every `fname(...)` call (the original behaviour). This is how the two
# meanings of `spatial(...)` -- the inline field constructor and the bare
# `spatial(col)` naming term -- share one walker.
find_special_terms <- function(term, fname, pred = NULL) {
  if (is.name(term) || !is.language(term)) return(NULL)
  if (is.call(term) && identical(term[[1]], as.name(fname))) {
    if (is.null(pred) || isTRUE(pred(term))) return(list(term))
    return(NULL)
  }
  if (identical(term[[1]], as.name("("))) return(find_special_terms(term[[2]], fname, pred))
  if (!is.call(term)) return(NULL)
  op <- term[[1]]
  if (!is.name(op) || !(as.character(op) %in% .FORMULA_OPS)) return(NULL)
  if (length(term) == 2L) return(find_special_terms(term[[2]], fname, pred))
  c(find_special_terms(term[[2]], fname, pred),
    find_special_terms(term[[3]], fname, pred))
}

# Rewrite the rhs with the `fname(...)` calls this caller owns removed (NULL if
# nothing remains). `pred` mirrors find_special_terms: a matched-name call is
# atomic -- stripped when owned, kept verbatim (never recursed into) when not.
no_special_terms <- function(term, fname, pred = NULL) {
  .strip_rhs(term, function(x) {
    is.call(x) && identical(x[[1]], as.name(fname)) &&
      (is.null(pred) || isTRUE(pred(x)))
  })
}

# Distinguish the two `spatial(...)` forms. The inline varying-coefficient field
# constructor is signalled by a named `graph =` / `formula =` argument, or a
# one-sided formula (`~ ...`) argument given positionally; it is evaluated to a
# tulpa_spatial_field. Everything else -- a bare `spatial(col)` naming term or a
# malformed old-form call -- is left to the areal-naming path, which validates
# and errors on it as before.
.is_spatial_field_call <- function(cl) {
  .is_field_call(cl, c("graph", "formula"))
}

# Distinguish the two `temporal(...)` forms (the temporal mirror of
# .is_spatial_field_call). The inline varying-coefficient field constructor is
# signalled by a named `formula =` / `structure =` argument, or a one-sided
# formula (`~ ...`) argument given positionally; it evaluates to a
# tulpa_temporal_field. A bare `temporal(col)` naming term (one bare column
# name) is left to the temporal-naming path.
.is_temporal_field_call <- function(cl) {
  .is_field_call(cl, c("formula", "structure"))
}

# Is `cl` an inline field constructor: a call carrying one of the argument
# names in `field_args`, or a one-sided formula (`~ ...`) argument given
# positionally?
.is_field_call <- function(cl, field_args) {
  args <- as.list(cl)[-1L]
  nm <- names(args)
  if (!is.null(nm) && any(nzchar(nm) & nm %in% field_args)) {
    return(TRUE)
  }
  any(vapply(args,
             function(a) is.call(a) && identical(a[[1L]], as.name("~")),
             logical(1)))
}

# Extract the single bare column name from a special term, e.g. spatial(region).
# At most one such term is allowed; it must wrap exactly one bare name.
.special_term_var <- function(calls, fname) {
  if (length(calls) == 0L) return(NULL)
  if (length(calls) > 1L) {
    stop(sprintf("At most one %s(...) term is allowed in a formula.", fname),
         call. = FALSE)
  }
  cl <- calls[[1]]
  if (length(cl) != 2L || !is.name(cl[[2]])) {
    stop(sprintf("%s(...) takes exactly one bare column name, e.g. %s(region).",
                 fname, fname), call. = FALSE)
  }
  deparse(cl[[2]])
}

# ============================================================================
# Bar recognizer: is a language object (or a one-sided formula's RHS) a
# grouping bar `lhs | rhs` / `lhs || rhs`? Shared by spatial(),
# .temporal_field_spec(), and tulpa_bar_field_specs() so the three paths read
# the same grammar.
# ============================================================================

# Is `x` a `|` or `||` call?
#' Recognize an inline varying-coefficient bar
#'
#' @description
#' Test whether a one-sided formula carries a single varying-coefficient
#' grouping bar of the form `~ 1 + w || node` (independent fields, `||`) or
#' `~ 1 + w | node` (correlated fields, `|`). This is the same grammar
#' [spatial()] and the inline `temporal()` field constructor accept, and the
#' grammar [tulpa_bar_field_specs()] expands. A downstream package can use it to
#' branch on "is this term a spatial / temporal varying-coefficient bar?" before
#' calling [tulpa_bar_field_specs()].
#'
#' @param x A one-sided formula (e.g. `~ 1 + w || node`) or the bar language
#'   object itself (`quote(1 + w || node)`).
#'
#' @return A single logical: `TRUE` when `x` is (or wraps) a `|` / `||` bar,
#'   `FALSE` otherwise (a plain formula such as `~ 1 + w`, a non-bar term, or a
#'   non-formula / non-language input).
#'
#' @seealso [tulpa_bar_field_specs()] for expanding the bar into per-column
#'   field specs.
#'
#' @examples
#' tulpa_is_spatial_bar(~ 1 + w || cell)   # TRUE
#' tulpa_is_spatial_bar(~ 1 + w | cell)    # TRUE (correlated)
#' tulpa_is_spatial_bar(~ 1 + w)           # FALSE (no bar)
#'
#' @export
tulpa_is_spatial_bar <- function(x) {
  if (inherits(x, "formula")) {
    if (length(x) != 2L) return(FALSE)
    x <- x[[2L]]
  }
  .is_bar_call(x)
}

# ============================================================================
# Bar term parsing: structured RE specification with || expansion
# ============================================================================

#' Parse a single random effect bar term
#'
#' Takes a `|` or `||` language object and extracts the grouping variable(s),
#' effect terms (intercept, slopes), and correlation structure. The bar
#' operator drives the `correlated` flag: `|` -> `TRUE` (LKJ-Cholesky on the
#' joint slope vector), `||` -> `FALSE` (diagonal covariance, one sigma per
#' coefficient). This matches lme4 / glmmTMB and lets downstream packages
#' branch on `correlated` to choose between independent-sigma and Cholesky
#' parameterizations.
#'
#' Nested grouping `(1 | a/b)` is expanded into one spec per level
#' (a, then a:b). `||` is preserved as a single spec rather than split into
#' multiple `|` bars, so the original user intent (one logical RE term with
#' diagonal covariance) round-trips through the parsed object.
#'
#' @param bar_term A language object: `|`(lhs, rhs) or `||`(lhs, rhs)
#' @return A list of RE specs (one per grouping level). Each spec has:
#'   - `group_var`: character, display label (colon-joined for nested)
#'   - `group_vars`: character vector, each element a column name
#'   - `group_expr`: language or NULL (set when grouping is a non-name expr)
#'   - `slope_terms`: list of language objects (slope LHS terms)
#'   - `has_intercept`: logical
#'   - `correlated`: logical (TRUE for `|`, FALSE for `||`)
#'   - `original`: the original bar language object
#' @noRd
parse_bar_term <- function(bar_term) {
  stopifnot(is.call(bar_term))

  op <- bar_term[[1]]
  correlated <- identical(op, as.name("|"))

  lhs <- bar_term[[2]]
  rhs <- bar_term[[3]]

  lhs_decomp <- decompose_bar_lhs(lhs)
  group_specs <- resolve_group_rhs(rhs)

  out <- list()
  for (gs in group_specs) {
    out[[length(out) + 1L]] <- list(
      group_var     = gs$group_var,
      group_vars    = gs$group_vars,
      group_expr    = gs$group_expr,
      slope_terms   = lhs_decomp$slope_terms,
      has_intercept = lhs_decomp$has_intercept,
      correlated    = correlated,
      original      = bar_term
    )
  }
  out
}

#' Resolve the RHS of a bar term into one or more group specs
#'
#' Three cases:
#'   - simple name: `g` -> one spec with `group_vars = "g"`.
#'   - a chain of column names joined by the formula operators `/` and `:`.
#'     Nesting `a/b/c` gives one spec per level (`"a"`, `c("a","b")`,
#'     `c("a","b","c")`), and `a:b` one spec on the interaction of its columns.
#'     Neither operator is evaluated as arithmetic.
#'   - other call:    `factor(g)` -> one spec carrying the language object in
#'     `group_expr` so we evaluate it at build time instead of guessing column
#'     names.
#'
#' @param rhs A language object (RHS of `|` or `||`).
#' @return List of group specs.
#' @noRd
resolve_group_rhs <- function(rhs) {
  is_op <- function(e, op) {
    is.call(e) && identical(e[[1L]], as.name(op)) && length(e) == 3L
  }
  flatten <- function(e, op) {
    if (is_op(e, op)) c(flatten(e[[2L]], op), flatten(e[[3L]], op)) else list(e)
  }
  if (is_op(rhs, "/") || is_op(rhs, ":")) {
    levels <- lapply(flatten(rhs, "/"), flatten, op = ":")
    if (!all(vapply(unlist(levels, recursive = FALSE), is.name, logical(1)))) {
      stop("Grouping `", paste(deparse(rhs, width.cutoff = 500L), collapse = ""),
           "` must join column names only: `/` nests and `:` crosses grouping ",
           "columns. Wrap an arithmetic expression in I().", call. = FALSE)
    }
    levels <- lapply(levels, function(l) vapply(l, as.character, character(1)))
    return(lapply(seq_along(levels), function(k) {
      vars <- unique(unlist(levels[seq_len(k)]))
      list(group_var = paste(vars, collapse = ":"), group_vars = vars,
           group_expr = NULL)
    }))
  }

  # Simple name
  if (is.name(rhs)) {
    nm <- as.character(rhs)
    return(list(list(
      group_var  = nm,
      group_vars = nm,
      group_expr = NULL
    )))
  }

  # General expression: evaluate at build time
  label <- paste(deparse(rhs, width.cutoff = 500L), collapse = "")
  list(list(
    group_var  = label,
    group_vars = character(0),
    group_expr = rhs
  ))
}

#' Decompose the LHS of a bar term into intercept flag + slope language objects
#'
#' Walks the additive chain of the LHS and separates numeric intercept
#' indicators (0, 1, -1) from slope term expressions. A subtracted term
#' (`- z`) removes a slope named before it and adds none. Returns language
#' objects, not deparsed strings.
#'
#' @param lhs A language object (LHS of a bar term)
#' @return A list with `has_intercept` (logical) and `slope_terms` (list of language objects)
#' @noRd
decompose_bar_lhs <- function(lhs) {
  terms <- collect_additive_terms(lhs)
  has_intercept <- TRUE
  slopes <- list()

  for (term in terms) {
    if (identical(term, as.name("."))) {
      stop("`.` is not expanded inside a random-effect term; name the slope ",
           "columns.", call. = FALSE)
    }
    if (is.numeric(term)) {
      # 0 drops the intercept; -1 does too (the binary `x - 1` form, flattened
      # to a numeric -1 by collect_additive_terms); 1 is the intercept, skipped.
      if (term == 0 || term == -1) has_intercept <- FALSE
    } else if (is.call(term) && identical(term[[1]], as.name("-")) &&
               length(term) == 2 && is.numeric(term[[2]]) && term[[2]] == 1) {
      has_intercept <- FALSE
    } else if (is.call(term) && identical(term[[1]], as.name("-")) &&
               length(term) == 2) {
      # A subtracted term removes that term from the ones named so far, as
      # `-` does in any model formula: `1 + x - z` is `1 + x`.
      same <- vapply(slopes, identical, logical(1), term[[2]])
      slopes <- slopes[!same]
    } else {
      slopes <- c(slopes, list(term))
    }
  }

  list(has_intercept = has_intercept, slope_terms = slopes)
}

#' Collect additive terms from a + chain
#'
#' Recursively flattens `a + b + c` into `list(a, b, c)`.
#'
#' @param expr A language object
#' @return A list of language objects (individual terms)
#' @noRd
collect_additive_terms <- function(expr) {
  if (is.call(expr) && identical(expr[[1]], as.name("+"))) {
    c(collect_additive_terms(expr[[2]]), collect_additive_terms(expr[[3]]))
  } else if (is.call(expr) && identical(expr[[1]], as.name("-")) &&
             length(expr) == 3L) {
    # `a - b` == `a + (-b)`: flatten the left, negate the right so the intercept
    # drop in `x - 1` is seen (a numeric -1) instead of a single binary-minus
    # call filed as a nonsensical slope.
    c(collect_additive_terms(expr[[2]]), collect_additive_terms(.negate_term(expr[[3]])))
  } else {
    list(expr)
  }
}

#' Negate an additive term (numeric literal -> its negative; anything else ->
#' a unary-minus call), for flattening binary `-` in a bar LHS
#' @noRd
.negate_term <- function(t) {
  if (is.numeric(t)) return(-t)
  call("-", t)
}

#' Render a slope spec as a display string
#'
#' Used by the print method. Derives the textual form on demand from
#' the stored language objects so we never store deparsed slope text.
#'
#' @noRd
format_re_lhs <- function(re) {
  pieces <- character(0)
  if (re$has_intercept) pieces <- c(pieces, "1") else pieces <- c(pieces, "0")
  for (s in re$slope_terms) {
    pieces <- c(pieces, paste(deparse(s, width.cutoff = 500L), collapse = ""))
  }
  paste(pieces, collapse = " + ")
}

# ============================================================================
# Main formula parser
# ============================================================================

#' Parse a mixed-model formula
#'
#' Decomposes a formula into fixed effects and random effects by walking
#' the formula's abstract syntax tree. This is structural recursion with
#' pattern matching on bar terms -- no string manipulation.
#'
#' @param formula A formula object (e.g., `y ~ x + (1 | group)`)
#' @param data Optional data frame. When supplied, a `.` among the fixed
#'   effects is expanded to every column of `data` except the ones the formula
#'   gives another role: the response, the grouping factors of random-effect
#'   terms, and the columns named inside `s()`, `spatial()`, `temporal()`,
#'   `latent()` and `offset()` terms. A column that an ordinary fixed-effect
#'   term or a random slope also names stays part of the expansion, as in
#'   `lm()`: `y ~ . + I(x^2)` keeps the linear `x`, and `y ~ . + (1 + x | g)`
#'   keeps the fixed effect of `x`. The expanded formula is returned as
#'   `original`.
#' @return A list with:
#'   - `response`: character, the response variable label (`NULL` if none)
#'   - `response_expr`: language object, the response (`NULL` if none); for
#'     `y | cens(lower, upper)` / `y | trunc(lb, ub)` the `y`
#'   - `response_bounds`: for a censored / truncated response, its kind and
#'     unevaluated bound expressions; `NULL` otherwise
#'   - `fixed_formula`: formula, the fixed-effects-only formula
#'   - `random_effects`: list of parsed RE specifications
#'   - `n_re_terms`: integer, number of RE terms
#'   - `latent_blocks`: list of evaluated user-defined latent block objects
#'     (typically `tgmrf` S3 objects), one per `latent(...)` term in the
#'     original formula. Empty list when no `latent(...)` terms are present.
#'   - `n_latent_blocks`: integer, number of `latent(...)` terms
#'   - `original`: the original formula
#'
#' @examples
#' pf <- tulpa_parse_formula(y ~ x1 + x2 + (1 | group) + (x1 || site))
#' pf$response        # "y"
#' pf$fixed_formula   # y ~ x1 + x2
#'
#' @export
tulpa_parse_formula <- function(formula, data = NULL) {
  stopifnot(inherits(formula, "formula"))
  if (!is.null(data)) formula <- .expand_formula_dot(formula, data)

  formula_env <- environment(formula)

  if (length(formula) == 3) {
    response_expr <- formula[[2]]
    rhs <- formula[[3]]
  } else {
    response_expr <- NULL
    rhs <- formula[[2]]
  }
  # A censored / truncated response, `y | cens(lower, upper)` or
  # `y | trunc(lb, ub)`: the response is the left operand of the `|`, and the
  # bound term rides alongside it, evaluated against the data with the rest.
  response_bounds <- .parse_response_bounds(response_expr)
  if (!is.null(response_bounds)) response_expr <- response_bounds$response_expr
  response <- if (is.null(response_expr)) NULL else paste(deparse(response_expr, width.cutoff = 500L), collapse = "")

  # Inline areal varying-coefficient fields: spatial(graph = , formula =
  # ~ ... || cell) calls carrying named args. Extracted and stripped BEFORE bar
  # parsing, because the field's own `|| cell` bar lives inside the call and
  # must not be read as a model random effect by findbars(). Like latent(...),
  # the whole call is evaluated to an object (a tulpa_spatial_field).
  spatial_field_blocks <- list()
  sf_calls <- find_special_terms(rhs, "spatial", .is_spatial_field_call)
  for (sc in sf_calls) {
    blk <- tryCatch(
      eval(sc, envir = formula_env),
      error = function(e) {
        stop("Failed to evaluate inline spatial() field term `",
             paste(deparse(sc), collapse = ""),
             "`: ", conditionMessage(e), call. = FALSE)
      }
    )
    if (!inherits(blk, "tulpa_spatial_field")) {
      stop("An inline spatial(graph = , formula = ) term must evaluate to a ",
           "tulpa_spatial_field object; got class ",
           paste(class(blk), collapse = "/"), ".", call. = FALSE)
    }
    spatial_field_blocks[[length(spatial_field_blocks) + 1L]] <- blk
  }
  if (length(spatial_field_blocks) > 0L) {
    rhs <- no_special_terms(rhs, "spatial", .is_spatial_field_call)
    if (is.null(rhs)) rhs <- 1
  }

  # Inline temporal varying-coefficient fields: temporal(formula = ~ ... || time,
  # structure = ) calls. Extracted and stripped BEFORE bar parsing for the same
  # reason as the spatial fields -- the field's own `|| time` bar must not be
  # read as a model random effect by findbars().
  temporal_field_blocks <- list()
  tf_calls <- find_special_terms(rhs, "temporal", .is_temporal_field_call)
  for (tc in tf_calls) {
    blk <- tryCatch(
      eval(tc, envir = formula_env),
      error = function(e) {
        stop("Failed to evaluate inline temporal() field term `",
             paste(deparse(tc), collapse = ""),
             "`: ", conditionMessage(e), call. = FALSE)
      }
    )
    if (!inherits(blk, "tulpa_temporal_field")) {
      stop("An inline temporal(formula = ) term must evaluate to a ",
           "tulpa_temporal_field object; got class ",
           paste(class(blk), collapse = "/"), ".", call. = FALSE)
    }
    temporal_field_blocks[[length(temporal_field_blocks) + 1L]] <- blk
  }
  if (length(temporal_field_blocks) > 0L) {
    rhs <- no_special_terms(rhs, "temporal", .is_temporal_field_call)
    if (is.null(rhs)) rhs <- 1
  }

  # Covariate smoother terms: s(x, k = , structure = ) calls. Kept as
  # unevaluated language (the covariate resolves against `data` at build time,
  # see .smooth_block_from_call). Stripped BEFORE bar parsing: the bar / latent
  # strippers rebuild the tree positionally and would drop named arguments
  # (`s(x, k = 25)` -> `s(x, 25)`).
  smooth_calls <- find_special_terms(rhs, "s") %||% list()
  if (length(smooth_calls) > 0L) {
    rhs <- no_special_terms(rhs, "s")
    if (is.null(rhs)) rhs <- 1
  }

  bars <- findbars(rhs)

  random_effects <- list()
  if (length(bars) > 0) {
    for (bar in bars) {
      random_effects <- c(random_effects, parse_bar_term(bar))
    }
  }

  rhs_clean <- nobars(rhs)

  # Latent-block terms: `latent(<tgmrf object>)` calls anywhere on the rhs.
  # Match before stripping so the user's `latent(blk)` is detected even when
  # it sits next to a bar term in the same formula.
  latent_blocks <- list()
  if (!is.null(rhs_clean)) {
    latent_calls <- find_latent_terms(rhs_clean)
    for (lc in latent_calls) {
      blk <- tryCatch(
        eval(lc, envir = formula_env),
        error = function(e) {
          stop("Failed to evaluate latent block term `",
               paste(deparse(lc), collapse = ""),
               "`: ", conditionMessage(e), call. = FALSE)
        }
      )
      if (!inherits(blk, "tulpa_latent_block")) {
        stop("latent(...) must wrap a tulpa latent-block object ",
             "(e.g. one returned by tgmrf()); got class ",
             paste(class(blk), collapse = "/"), ".", call. = FALSE)
      }
      latent_blocks[[length(latent_blocks) + 1L]] <- blk
    }
    rhs_clean <- no_latent_terms(rhs_clean)
  }

  # Spatial / temporal special terms: spatial(col) / temporal(col) name a data
  # column (the per-observation spatial unit / time index). The structure +
  # adjacency/coords arrive via tulpa()'s spatial= / temporal= argument. Record
  # the column name and strip the term from the fixed-effects formula.
  spatial_var <- NULL
  temporal_var <- NULL
  if (!is.null(rhs_clean)) {
    spatial_var  <- .special_term_var(find_special_terms(rhs_clean, "spatial"), "spatial")
    temporal_var <- .special_term_var(find_special_terms(rhs_clean, "temporal"), "temporal")
    rhs_clean <- no_special_terms(rhs_clean, "spatial")
    if (!is.null(rhs_clean)) rhs_clean <- no_special_terms(rhs_clean, "temporal")
  }

  fixed_rhs <- if (is.null(rhs_clean)) 1 else rhs_clean
  fixed_formula <- if (is.null(response_expr)) {
    as.formula(call("~", fixed_rhs), env = formula_env)
  } else {
    as.formula(call("~", response_expr, fixed_rhs), env = formula_env)
  }

  structure(
    list(
      response        = response,
      response_expr   = response_expr,
      response_bounds = response_bounds,
      fixed_formula   = fixed_formula,
      random_effects  = random_effects,
      n_re_terms      = length(random_effects),
      latent_blocks   = latent_blocks,
      n_latent_blocks = length(latent_blocks),
      spatial_field_blocks   = spatial_field_blocks,
      n_spatial_field_blocks = length(spatial_field_blocks),
      temporal_field_blocks   = temporal_field_blocks,
      n_temporal_field_blocks = length(temporal_field_blocks),
      smooth_calls    = smooth_calls,
      n_smooth_terms  = length(smooth_calls),
      spatial_var     = spatial_var,
      temporal_var    = temporal_var,
      original        = formula
    ),
    class = "tulpa_parsed_formula"
  )
}

# A categorical predictor with a single level has no contrast, and
# `model.matrix()` reports that without naming the variable. Name it here, with
# the level it is stuck at, so a model fitted over many subsets says which
# subset and which column collapsed.
.check_contrast_levels <- function(mf, where) {
  for (v in names(mf)) {
    col <- mf[[v]]
    n_levels <- if (is.factor(col)) {
      nlevels(col)
    } else if (is.character(col) || is.logical(col)) {
      length(unique(col[!is.na(col)]))
    } else {
      next
    }
    if (n_levels < 2L) {
      only <- if (is.factor(col)) levels(col) else unique(col[!is.na(col)])
      stop(sprintf(paste0(
        "`%s` in %s is categorical with %d level%s%s, so it has no contrast. ",
        "Drop it from the formula, or supply data where it varies."),
        v, where, n_levels, if (n_levels == 1L) "" else "s",
        if (length(only)) sprintf(" (only \"%s\")", only[[1L]]) else ""),
        call. = FALSE)
    }
  }
  invisible(NULL)
}

# Save the prediction calls made by makepredictcall() (poly, scale, splines),
# plus the training levels and contrast coding used by model.matrix().
.design_spec <- function(mf, X) {
  tt <- stats::terms(mf)
  list(terms = stats::delete.response(tt), xlevels = stats::.getXlevels(tt, mf),
       contrasts = attr(X, "contrasts"))
}

# Enforce the formula contract before model.frame() can evaluate a random
# effect such as (1 | g) as an ordinary logical predictor.
.fixed_model_frame <- function(formula, data, fitter) {
  pf <- tulpa_parse_formula(formula)
  if (!is.null(pf$response_bounds)) {
    stop(fitter, "() does not support a ", pf$response_bounds$kind,
         "() response; use tulpa() for bounded Gaussian models.", call. = FALSE)
  }
  if (pf$n_re_terms || pf$n_latent_blocks || pf$n_smooth_terms ||
      pf$n_spatial_field_blocks || pf$n_temporal_field_blocks ||
      !is.null(pf$spatial_var) || !is.null(pf$temporal_var)) {
    stop(fitter, "() supports fixed-effect models only.", call. = FALSE)
  }
  stats::model.frame(formula, data, na.action = stats::na.pass)
}

#' Build the zero-inflation design matrix from `ziformula`
#'
#' A one-sided formula giving the fixed effects of the structural-zero logit.
#' `~ 1` is the constant-probability model. Random effects in the ZI predictor
#' are not supported: the compiled kernels share the random-effect block into
#' the count process only, so a bar here would be silently dropped.
#'
#' @noRd
.zi_design <- function(ziformula, data, n_obs, spec = NULL, record = FALSE) {
  if (is.null(ziformula)) return(NULL)
  if (!inherits(ziformula, "formula") || length(ziformula) != 2L) {
    stop("`ziformula` must be a one-sided formula, e.g. ~ 1 or ~ x.",
         call. = FALSE)
  }
  # findbars() is the AST walk this file already owns, two hundred lines above.
  # A regex on deparsed code false-positives on a `|` inside a string literal or
  # an operator name, and the `any()` was papering over a deparse that wraps a
  # long line (gcol33/tulpa#680).
  if (length(findbars(ziformula)) > 0L) {
    stop("`ziformula` takes fixed effects only; random effects in the ",
         "zero-inflation predictor are not supported.", call. = FALSE)
  }
  # ~ 0 / ~ -1 leaves no columns, which is "no zero inflation" written the long
  # way round; treat it as such rather than building a zero-column process.
  tt <- spec$terms %||% ziformula
  mf <- stats::model.frame(tt, data, na.action = stats::na.pass, xlev = spec$xlevels)
  if (!is.null(stats::model.offset(mf))) {
    stop("offset() is unsupported in the zero-inflation predictor (`ziformula`).",
         call. = FALSE)
  }
  .check_contrast_levels(mf, "`ziformula`")
  X_zi <- stats::model.matrix(tt, mf, contrasts.arg = spec$contrasts)
  if (ncol(X_zi) == 0L) return(NULL)
  if (nrow(X_zi) != n_obs) {
    stop(sprintf(paste0(
      "`ziformula` produced %d rows but the model has %d observations; the ",
      "zero-inflation terms must come from the same `data`."),
      nrow(X_zi), n_obs), call. = FALSE)
  }
  bad <- which(!stats::complete.cases(X_zi))
  if (length(bad)) {
    stop(sprintf(
      "`ziformula` has missing values at row(s) %s.",
      paste(utils::head(bad, 5L), collapse = ", ")), call. = FALSE)
  }
  if (record) attr(X_zi, "design_spec") <- .design_spec(mf, X_zi)
  colnames(X_zi) <- paste0("zi_", colnames(X_zi))
  X_zi
}


# The operators a model formula combines terms with. A `.` standing as an
# operand of one of these is the "every other column" term; a `.` inside any
# other call (`log(.)`, `s(.)`) or inside a random-effect bar is not.
.FORMULA_TERM_OPS <- c("+", "-", ":", "*", "/", "^", "%in%", "(")

# The calls whose arguments name columns in a role other than a fixed-effect
# covariate: a smoother's covariate, a field's unit or time index, a latent
# block, an offset.
.DOT_RESERVING_TERMS <- c("s", "spatial", "temporal", "latent", "offset")

# The columns a formula gives a role that `.` does not stand for: the response
# (and its censoring / truncation bounds), the grouping factor of every
# random-effect bar, and whatever a `.DOT_RESERVING_TERMS` call names. An
# ordinary term (`x`, `log(x)`, `I(x^2)`) and the slope side of a bar reserve
# nothing, so `y ~ . + I(x^2)` keeps the linear `x` and `y ~ . + (1 + x | g)`
# keeps its fixed effect, as `stats::terms(formula, data = data)` reads a
# fixed-effects formula.
.formula_reserved_vars <- function(formula) {
  rhs <- formula[[length(formula)]]
  lhs <- if (length(formula) == 3L) all.vars(formula[[2L]])
  groups <- lapply(findbars(rhs), function(bar) all.vars(bar[[3L]]))
  specials <- lapply(.DOT_RESERVING_TERMS, function(fname) {
    lapply(find_special_terms(rhs, fname), all.vars)
  })
  unique(c(lhs, unlist(groups), unlist(specials)))
}

# The data columns a field spec handed beside the formula (`spatial =`,
# `temporal =`, `spatiotemporal =`) reads as its index: the coordinates, the
# time variable and the panel or unit grouping. A covariate the spec carries a
# varying coefficient on keeps its fixed effect and is not among them. A list
# of specs, and a spec composed of others (a space-time interaction's
# `spatial` and `temporal`), gives the union.
#' @keywords internal
.spec_index_vars <- function(spec) {
  if (!is.list(spec)) return(character(0))
  if (is.null(names(spec))) {
    return(unique(unlist(lapply(spec, .spec_index_vars), use.names = FALSE)))
  }
  fields <- spec[intersect(c("coord_vars", "time_var", "group_var"), names(spec))]
  parts <- lapply(spec[intersect(c("spatial", "temporal"), names(spec))],
                  .spec_index_vars)
  unique(as.character(unlist(c(fields, parts), use.names = FALSE)))
}

# `formula` with each `.` term of its right-hand side replaced by the sum of
# the columns of `data` that `.formula_reserved_vars()` leaves free, and that
# `reserved` (the index columns of the specs beside the formula) does not
# name. The walk is over the parse tree: a formula without a `.` term is
# returned untouched.
#' @keywords internal
.expand_formula_dot <- function(formula, data, reserved = character(0)) {
  if (!is.data.frame(data)) return(formula)
  dot <- as.name(".")
  rhs_at <- length(formula)
  combines_terms <- function(e) {
    is.call(e) && is.name(e[[1L]]) &&
      as.character(e[[1L]]) %in% .FORMULA_TERM_OPS
  }
  has_dot <- function(e) {
    identical(e, dot) ||
      (combines_terms(e) && any(vapply(as.list(e)[-1L], has_dot, logical(1))))
  }
  if (!has_dot(formula[[rhs_at]])) return(formula)
  others <- setdiff(names(data), c(.formula_reserved_vars(formula), reserved))
  if (!length(others)) {
    stop("`.` in the formula stands for every column of `data` that is not ",
         "the response, a grouping factor, the column of a special term or an ",
         "index column of a field spec, and no such column is left.",
         call. = FALSE)
  }
  rest <- Reduce(function(a, b) call("+", a, b), lapply(others, as.name))
  if (length(others) > 1L) rest <- call("(", rest)
  replace_dot <- function(e) {
    if (identical(e, dot)) return(rest)
    if (!combines_terms(e)) return(e)
    for (i in seq_along(e)[-1L]) e[[i]] <- replace_dot(e[[i]])
    e
  }
  formula[[rhs_at]] <- replace_dot(formula[[rhs_at]])
  formula
}

# Every variable a formula names has to resolve where model.frame() looks for
# it: a column of `data`, else a binding visible from the formula's
# environment. One that resolves in neither is named here, with the columns
# `data` does have, rather than surfacing as "object 'z' not found" from inside
# model.frame().
#' @keywords internal
.check_formula_vars <- function(formula, data, env) {
  vars <- all.vars(formula)
  cols <- names(data)
  missing <- vars[!vars %in% cols &
                    !vapply(vars, exists, logical(1), envir = env)]
  if ("." %in% missing) {
    stop("`.` in the formula is not expanded here: it stands for every other ",
         "column of `data` only as a fixed-effect term (`y ~ .`, `y ~ . - x`, ",
         "`y ~ . + (1 | g)`), read by tulpa() or by ",
         "tulpa_parse_formula(formula, data).", call. = FALSE)
  }
  if (length(missing)) {
    shown <- utils::head(cols, 20L)
    stop(sprintf(paste0(
      "variable(s) %s in the formula are not columns of `data` and are not ",
      "defined in the formula's environment. `data` has: %s%s."),
      paste0("'", missing, "'", collapse = ", "),
      paste(shown, collapse = ", "),
      if (length(cols) > length(shown)) ", ..." else ""), call. = FALSE)
  }
  invisible(NULL)
}

#' Build model matrices from a parsed formula
#'
#' Takes a parsed formula and data frame, and constructs:
#' - The fixed-effects design matrix X
#' - An offset vector (or NULL) extracted from `offset(...)` terms
#' - RE group index vectors
#' - RE slope matrices (if applicable)
#'
#' Missing values pass through (`na.action = na.pass`), because a prior
#' predictive may have no response; the fitting doors refuse them. Unused
#' levels of a grouping factor are dropped, so `n_groups` counts the groups
#' that have data.
#'
#' @param parsed A `tulpa_parsed_formula` object
#' @param data A data frame
#' @return A list with:
#'   - `y`: response vector (or NULL). A `cbind(successes, failures)` response
#'     is resolved to the successes column.
#'   - `n_trials`: binomial denominators when the response was written as
#'     `cbind(successes, failures)`, otherwise NULL
#'   - `X`: fixed-effects design matrix
#'   - `offset`: numeric vector or NULL
#'   - `re_terms`: list of RE data structures (group indices, slope matrices)
#'   - `response_bounds`: for `y | cens()` / `y | trunc()`, the evaluated
#'     bounds (`lower`, `upper`, open sides infinite); `NULL` otherwise
#'
#' @keywords internal
#' @examples
#' d <- data.frame(y = rnorm(6), x = 1:6, g = rep(1:2, 3))
#' parsed <- tulpa_parse_formula(y ~ x + (1 | g))
#' md <- tulpa_build_model_data(parsed, d)
#' dim(md$X)
#' md$n_re_terms
#' @export
tulpa_build_model_data <- function(parsed, data) {
  stopifnot(inherits(parsed, "tulpa_parsed_formula"))

  formula_env <- environment(parsed$original) %||% parent.frame()

  # Response: evaluate the language object directly. Handles bare names,
  # cbind(succ, fail), backtick-quoted identifiers, all in one path.
  y <- NULL
  if (!is.null(parsed$response_expr)) {
    y <- tryCatch(
      eval(parsed$response_expr, envir = data, enclos = formula_env),
      error = function(e) NULL
    )
    if (is.null(y)) {
      stop("Response '", parsed$response, "' not found in data", call. = FALSE)
    }
  }

  resp <- .decode_response(y)
  y <- resp$y
  n_trials <- resp$n_trials

  # Fixed-effects design matrix + offset extraction.
  # model.frame parses offset() terms and exposes them via model.offset();
  # model.matrix excludes them from the design.
  .check_formula_vars(parsed$fixed_formula, data, formula_env)
  mf <- model.frame(parsed$fixed_formula, data, na.action = na.pass)
  .check_contrast_levels(mf, "the fixed-effects formula")
  X <- model.matrix(parsed$fixed_formula, mf)
  off <- stats::model.offset(mf)

  # Random effects
  # Bounds of a censored / truncated response, evaluated on the same rows.
  response_bounds <- if (!is.null(parsed$response_bounds)) {
    .eval_response_bounds(parsed$response_bounds, data, formula_env, nrow(X), y)
  }

  re_terms <- list()
  for (i in seq_along(parsed$random_effects)) {
    re_spec <- parsed$random_effects[[i]]
    td <- .re_term_design(re_spec, data, formula_env)
    re_terms[[i]] <- list(
      group_var     = re_spec$group_var,
      group_vars    = re_spec$group_vars,
      group_idx     = td$group_idx,
      n_groups      = length(td$levels),
      n_coefs       = td$n_coefs,
      has_intercept = re_spec$has_intercept,
      slope_matrix  = td$slope_matrix,
      slope_names   = td$slope_names,
      slope_xlevels = td$slope_xlevels,
      slope_spec    = td$slope_spec,
      correlated    = re_spec$correlated,
      levels        = td$levels
    )
  }

  list(
    y           = y,
    n_trials    = n_trials,
    X           = X,
    design_spec = .design_spec(mf, X),
    offset      = off,
    re_terms    = re_terms,
    n_obs       = nrow(X),
    n_fixed     = ncol(X),
    n_re_terms  = length(re_terms),
    fixed_names = colnames(X),
    response_bounds = response_bounds
  )
}

# The fixed design with its aliased columns removed. A rank-deficient design
# was fitted whole, the prior alone identifying the aliased coefficient -- a
# `poly(x, 2)1` beside `x` read 0.043, a number the data say nothing about
# (gcol33/tulpa#881). The rule is lm()'s and lme4's: a pivoted QR at lm()'s
# tolerance keeps the earlier of two aliased columns and drops the later, with
# a warning naming each dropped column. The design's column names carry the
# fixed-effect names, so coef() and a `newdata` design rebuilt from the formula
# (matched by name) see the reduced set.
#' @keywords internal
.drop_aliased_fixed <- function(X, tol = 1e-7) {
  if (NCOL(X) < 2L) return(X)
  q <- qr(X, tol = tol)
  if (q$rank == ncol(X)) return(X)
  drop <- sort(q$pivot[seq.int(q$rank + 1L, ncol(X))])
  warning(sprintf(paste0(
    "The fixed-effect design is rank deficient; dropping %d aliased ",
    "column(s): %s. Their coefficients are not identified by the data."),
    length(drop), paste(colnames(X)[drop], collapse = ", ")), call. = FALSE)
  X[, -drop, drop = FALSE]
}

# A two-column response is the lme4/glm binomial idiom, cbind(successes,
# failures). The kernels take successes plus a denominator, so the pair is
# resolved here into a length-n `y` and an `n_trials` vector, and everything
# downstream sees the single representation. Leaving the matrix in place
# would put 2n response values against the n rows of `X`, which recycles
# rather than errors once it reaches the linear algebra -- and reading only
# its first column, as tulpa_ep() did, fitted the successes against a
# denominator of 1 (gcol33/tulpa#882). Returns list(y, n_trials), `n_trials`
# NULL for a single-column response. One reading for tulpa_build_model_data()
# and the standalone formula fitters.
#' @keywords internal
.decode_response <- function(y) {
  if (is.null(y) || !(is.matrix(y) || is.data.frame(y))) {
    return(list(y = y, n_trials = NULL))
  }
  ym <- as.matrix(y)
  if (ncol(ym) == 1L) {
    return(list(y = as.numeric(ym[, 1L]), n_trials = NULL))
  }
  if (ncol(ym) != 2L) {
    stop(sprintf(paste0(
      "A matrix response must have 2 columns, cbind(successes, failures); ",
      "got %d. Categorical responses are fit through family = ",
      "'multinomial' / 'ordinal' with a factor response."), ncol(ym)),
      call. = FALSE)
  }
  successes <- as.numeric(ym[, 1L])
  failures  <- as.numeric(ym[, 2L])
  fin <- is.finite(successes) & is.finite(failures)
  if (any(successes[fin] < 0) || any(failures[fin] < 0)) {
    stop("A cbind(successes, failures) response must have non-negative ",
         "entries in both columns.", call. = FALSE)
  }
  list(y = successes, n_trials = successes + failures)
}

# The binomial denominators a fit runs with, given the ones a cbind(successes,
# failures) response carried (`pair_trials`, from `.decode_response()`) and the
# `n_trials` argument. Only the binomial families have a denominator, and a
# user-supplied `n_trials` alongside the pair would be two answers to the same
# question, so both are refused rather than silently resolved in favour of one.
#' @keywords internal
.resolve_pair_trials <- function(family, pair_trials, n_trials) {
  if (is.null(pair_trials)) return(n_trials)
  if (!.family_reads_trials(family)) {
    stop(sprintf(paste0(
      "A cbind(successes, failures) response is the binomial idiom; ",
      "family = '%s' takes a single-column response."), family),
      call. = FALSE)
  }
  if (!is.null(n_trials)) {
    stop("`n_trials` was supplied alongside a cbind(successes, failures) ",
         "response, which already carries the denominators. Drop one.",
         call. = FALSE)
  }
  pair_trials
}

#' Resolve a parsed RE spec to a grouping factor
#'
#' Three paths, mirroring `resolve_group_rhs`:
#'   - single column name: take `data[[name]]`.
#'   - multiple column names (nested `a/b`): `interaction(data[names])`.
#'   - language expression: evaluate against `data` (e.g., `factor(g)`).
#'
#' @noRd
# One random-effect term's design on `data`: each row's group index and the
# slope columns.
#
# On the training data (`levels = NULL`) the groups are the levels present: a
# level with no rows has no likelihood, so its effect would be the prior alone,
# reported by ranef() beside the estimated ones; lme4 drops such levels and so
# does this (gcol33/tulpa#881). An NA group stays NA and is refused by the
# fitting doors (`.assert_complete_groups()`). The levels of any factor in the
# slope design are recorded (`slope_xlevels`).
#
# At new data `levels` are the fitted groups, matched by label: a row whose
# group the fit did not see gets index NA, and its label is kept in
# `group_label` so rows of one new group share one effect. The slope design is
# rebuilt on the recorded factor levels, so its columns are the fitted ones
# whatever subset of a factor's levels the new data holds.
#' @keywords internal
.re_term_design <- function(re_spec, data, formula_env, levels = NULL,
                            xlevels = NULL, spec = NULL) {
  gf <- resolve_group_factor(re_spec, data, formula_env)
  if (is.null(levels)) {
    gf <- droplevels(gf)
    levels <- base::levels(gf)
    group_idx <- as.integer(gf)
  } else {
    group_idx <- match(as.character(gf), levels)
  }

  n_coefs <- if (re_spec$has_intercept) 1L else 0L
  slope_matrix <- NULL
  slope_names <- character(0)
  slope_xlevels <- NULL
  slope_lang <- re_spec$slope_terms
  if (length(slope_lang) > 0) {
    slope_rhs <- slope_lang[[1]]
    if (length(slope_lang) > 1) {
      for (s in slope_lang[-1]) slope_rhs <- call("+", slope_rhs, s)
    }
    training <- is.null(xlevels)
    # A no-intercept factor has one column per level. Saved fits predating
    # slope_spec used intercept contrasts even for these terms.
    if (training && !re_spec$has_intercept) slope_rhs <- call("+", 0, slope_rhs)
    slope_formula <- as.formula(call("~", slope_rhs), env = formula_env)
    slope_formula <- spec$terms %||% slope_formula
    slope_mf <- model.frame(slope_formula, data, na.action = na.pass,
                            xlev = xlevels)
    if (!is.null(stats::model.offset(slope_mf))) {
      stop("offset() is unsupported inside a random-effect term.", call. = FALSE)
    }
    if (training) {
      .check_contrast_levels(slope_mf, "a random-slope term")
    }
    slope_mat <- model.matrix(slope_formula, slope_mf, contrasts.arg = spec$contrasts)
    if (training) {
      spec <- .design_spec(slope_mf, slope_mat)
      slope_xlevels <- spec$xlevels
    }
    intercept_col <- which(colnames(slope_mat) == "(Intercept)")
    if (length(intercept_col) > 0) {
      slope_mat <- slope_mat[, -intercept_col, drop = FALSE]
    }
    if (ncol(slope_mat) > 0) {
      slope_matrix <- slope_mat
      slope_names <- colnames(slope_mat)
      n_coefs <- n_coefs + ncol(slope_mat)
    }
  }
  list(group_idx = group_idx, group_label = as.character(gf),
       levels = levels, n_coefs = n_coefs, slope_matrix = slope_matrix,
       slope_names = slope_names, slope_xlevels = slope_xlevels, slope_spec = spec)
}

resolve_group_factor <- function(re_spec, data, env) {
  if (!is.null(re_spec$group_expr)) {
    val <- eval(re_spec$group_expr, envir = data, enclos = env)
    if (length(val) != nrow(data)) {
      stop(sprintf(paste0("Grouping expression `%s` gives %d value(s) for %d ",
                          "row(s) of data; it needs one per row."),
                   re_spec$group_var, length(val), nrow(data)), call. = FALSE)
    }
    return(as.factor(val))
  }
  gvars <- re_spec$group_vars
  if (length(gvars) > 1L) {
    missing <- setdiff(gvars, names(data))
    if (length(missing)) {
      stop("Grouping variable(s) ", paste(shQuote(missing), collapse = ", "),
           " not found in data", call. = FALSE)
    }
    return(interaction(data[gvars], drop = TRUE))
  }
  if (!gvars %in% names(data)) {
    stop("Grouping variable '", gvars, "' not found in data", call. = FALSE)
  }
  as.factor(data[[gvars]])
}

#' @rdname tulpa_parse_formula
#' @param x A `tulpa_parsed_formula` object.
#' @param ... Ignored.
#' @export
print.tulpa_parsed_formula <- function(x, ...) {
  cat("tulpa parsed formula\n")
  cat("  Response:", x$response %||% "(none)", "\n")
  cat("  Fixed:", paste(deparse(x$fixed_formula), collapse = ""), "\n")
  cat("  Random effects:", x$n_re_terms, "term(s)\n")
  for (re in x$random_effects) {
    bar <- if (re$correlated) "|" else "||"
    cat("    (", format_re_lhs(re), bar, re$group_var, ")\n")
  }
  if (length(x$latent_blocks) > 0L) {
    cat("  Latent blocks:", x$n_latent_blocks, "term(s)\n")
    for (i in seq_along(x$latent_blocks)) {
      blk <- x$latent_blocks[[i]]
      label <- blk$name %||% paste0("(", paste(class(blk), collapse = "/"), ")")
      cat("    [", i, "] ", label, ": n_latent=", blk$n_latent,
          ", theta=", blk$theta_dim, "\n", sep = "")
    }
  }
  invisible(x)
}
