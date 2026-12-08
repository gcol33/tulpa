# Unity build of src/: each src/unity_<group>.cpp #includes the translation
# units of one group, and the package compiles those files alone. The member
# lists in the unity files are the grouping; this script checks them and writes
# the OBJECTS line and the per-group prerequisites into src/Makevars and
# src/Makevars.win.
#
#   Rscript tools/unity.R          # check membership, rewrite the Makevars blocks
#   Rscript tools/unity.R --check  # check only; non-zero exit if a block is stale
#
# Run it from the package root after adding, removing or regrouping a .cpp.

args <- commandArgs(trailingOnly = TRUE)
check_only <- "--check" %in% args
src <- "src"

unity <- sort(list.files(src, "^unity_.*\\.cpp$"))
if (!length(unity)) stop("no src/unity_*.cpp files")
members <- lapply(unity, function(u) {
  x <- readLines(file.path(src, u))
  m <- regmatches(x, regexec('^#include "([^"/]+\\.cpp)"', x))
  vapply(Filter(length, m), `[[`, "", 2L)
})
names(members) <- unity

tus <- setdiff(list.files(src, "\\.cpp$"), unity)
grouped <- unlist(members, use.names = FALSE)
dup <- unique(grouped[duplicated(grouped)])
missing <- setdiff(tus, grouped)
unknown <- setdiff(grouped, tus)
if (length(dup)) stop("in more than one unity file: ", paste(dup, collapse = ", "))
if (length(missing)) stop("in no unity file: ", paste(missing, collapse = ", "))
if (length(unknown)) stop("named by a unity file but absent from src/: ", paste(unknown, collapse = ", "))

objs <- sub("\\.cpp$", ".o", unity)
normalize_include <- function(path) {
  parts <- strsplit(gsub("\\\\", "/", path), "/", fixed = TRUE)[[1L]]
  out <- character()
  for (part in parts) {
    if (part %in% c("", ".")) next
    if (part == ".." && length(out) && tail(out, 1L) != "..") out <- head(out, -1L)
    else out <- c(out, part)
  }
  paste(out, collapse = "/")
}
prerequisites <- function(files) {
  seen <- character()
  pending <- files
  while (length(pending)) {
    current <- pending[1L]
    pending <- pending[-1L]
    if (current %in% seen) next
    seen <- c(seen, current)
    lines <- readLines(file.path(src, current), warn = FALSE)
    matches <- regmatches(lines,
      regexec('^[[:space:]]*#[[:space:]]*include[[:space:]]*(["<])([^">]+)[">]', lines))
    includes <- Filter(length, matches)
    headers <- vapply(includes, `[[`, "", 3L)
    paths <- file.path("..", "inst", "include", headers)
    # Quoted includes search beside the including file before -I../inst/include.
    quoted <- which(vapply(includes, `[[`, "", 2L) == '"')
    local <- file.path(dirname(current), headers[quoted])
    found <- file.exists(file.path(src, local))
    paths[quoted[found]] <- local[found]
    paths <- paths[file.exists(file.path(src, paths))]
    pending <- c(pending, vapply(paths, normalize_include, "", USE.NAMES = FALSE))
  }
  seen
}
# One make line per item after the head, continued with a backslash.
wrap <- function(head, items) {
  c(paste(head, "\\"), paste0("  ", items, c(rep(" \\", length(items) - 1L), "")))
}
block <- c(
  "# unity-build: begin (written by tools/unity.R)",
  wrap("OBJECTS =", objs),
  "all: $(SHLIB)",
  unlist(lapply(seq_along(unity), function(i) wrap(paste0(objs[i], ":"),
    prerequisites(c(unity[i], members[[i]]))))),
  "# unity-build: end"
)

stale <- character()
for (mk in file.path(src, c("Makevars", "Makevars.win"))) {
  x <- readLines(mk)
  b <- grep("^# unity-build: begin", x); e <- grep("^# unity-build: end", x)
  new <- if (length(b) == 1L && length(e) == 1L && e > b) {
    c(x[seq_len(b - 1L)], block, x[-seq_len(e)])
  } else if (!length(b) && !length(e)) {
    c(x, "", block)
  } else stop(mk, ": unbalanced unity-build markers")
  if (!identical(new, x)) {
    stale <- c(stale, mk)
    if (!check_only) { con <- file(mk, "wb"); writeLines(new, con, sep = "\n"); close(con) }
  }
}
cat(sprintf("%d translation units in %d groups\n", length(tus), length(unity)))
if (length(stale)) {
  cat(if (check_only) "stale:" else "rewrote:", paste(stale, collapse = ", "), "\n")
  if (check_only) quit(status = 1L)
}
