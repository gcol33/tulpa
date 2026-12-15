# User-defined GMRF latent block, compiled C++ backend

`tgmrf_cpp()` is the compiled-C++ analogue of
[`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md). Where
[`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md) takes R
closures `Q(theta)` / `prior(theta)`, `tgmrf_cpp()` takes a user-written
`.cpp` file that defines the same kernels as templated C++ (so the same
source compiles against every AD type tulpa uses). The returned object
has the same S3 class as
[`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md) –
`c("tgmrf", "tulpa_latent_block")` – so every downstream consumer
(formula parser, inference layers, S3 methods) treats the two paths
identically. Only the dispatch on `Q(theta)` differs: registry-stored
function pointer (`tgmrf_cpp()`) vs Rcpp::Function callback
([`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md)).

The user `.cpp` file must include `<tulpa/tgmrf.h>` and call the
`TULPA_REGISTER_TGMRF(id, Q_fn, mu_fn, log_prior_fn)` macro once. See
`inst/examples/tgmrf_periodic_ar1.cpp` for a worked example.

## Usage

``` r
tgmrf_cpp(
  cpp_file,
  id,
  init,
  mu = NULL,
  graph = NULL,
  grid_span = NULL,
  obs_idx = NULL,
  name = NULL,
  n_grid = NULL,
  cache_dir = tulpa_cache_dir(),
  rebuild = FALSE,
  theta_domain = NULL
)
```

## Arguments

- cpp_file:

  Absolute path to the user's `.cpp` file. The file is compiled via
  [`Rcpp::sourceCpp()`](https://rdrr.io/pkg/Rcpp/man/sourceCpp.html).
  The cache key includes the source contents and every header tulpa
  exports under `include/tulpa/`.

- id:

  Character: the stable id used as the registry key. Must match the
  first argument of `TULPA_REGISTER_TGMRF` in the user's `.cpp`.

- init, mu, graph, grid_span, obs_idx, name, n_grid:

  Same arguments as
  [`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md).
  `init` is required and supplies the canonical theta names. Leave `mu`
  at `NULL` and register the mean kernel with `TULPA_REGISTER_TGMRF`.

- cache_dir:

  Directory for Rcpp's `sourceCpp` cache. Defaults to a per-user
  location under `tools::R_user_dir("tulpa", "cache")`.

- rebuild:

  Force a recompile even if the cached DLL is up to date. Default
  `FALSE`.

- theta_domain:

  Optional named character vector giving the support of selected
  parameters in the coordinates received by `Q` and `prior`. Use
  `"positive"` for (0, Inf), `"correlation"` for (-1, 1), `"unit"` for
  (0, 1), or `"unbounded"` for the real line. The outer grid places
  levels on log, atanh, logit, or identity coordinates, respectively.
  Undeclared parameters keep their natural coordinate and receive no
  refinement levels. The prior remains a density on the supplied theta.

## Value

An object of class `c("tgmrf", "tulpa_latent_block")` with the same
fields as
[`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md) plus
`backend = "cpp"` and `cpp_id = id`. The `Q` / `prior` fields are R
wrapper closures around the registered C++ kernels, so callers (e.g.
NUTS-over-theta) that hold the object can still call `block$Q(theta)`
directly.

## See also

[`tgmrf()`](https://gillescolling.com/tulpa/reference/tgmrf.md) for the
R-closure path;
[`latent()`](https://gillescolling.com/tulpa/reference/latent.md) for
the formula slot that consumes a `tgmrf` block.

## Examples

``` r
# \donttest{
# Compile the periodic AR(1) block shipped with the package (80 nodes,
# theta = (log sigma, atanh rho)) into a temporary cache, then evaluate
# its registered precision kernel at the initial theta.
cpp_file <- system.file("examples", "tgmrf_periodic_ar1.cpp",
                        package = "tulpa")
blk <- tgmrf_cpp(cpp_file, id = "tgmrf_periodic_ar1",
                 init = c(log_sigma = 0, atanh_rho = atanh(0.5)),
                 name = "periodic_ar1",
                 cache_dir = file.path(tempdir(), "tulpa-cache"))
blk$n_latent
#> [1] 80
Q <- blk$Q(c(0, atanh(0.5)))
dim(Q)
#> [1] 80 80
Q[1:3, 1:3]
#> 3 x 3 sparse Matrix of class "dgCMatrix"
#>                       
#> [1,]  1.25 -0.50  .   
#> [2,] -0.50  1.25 -0.50
#> [3,]  .    -0.50  1.25
# }
```
