# User-defined GMRF latent block

`tgmrf()` lets a user define a Gaussian Markov random field as a latent
block in a tulpa model by supplying two R closures: a precision-matrix
factory `Q(theta)` and a log-prior on theta `prior(theta)`. The
resulting object plugs into a formula via `latent(tgmrf(...))` and is
consumed by every tulpa inference tier (Laplace, EM+Laplace, VI,
nested_laplace+CCD, NUTS, IMH-Laplace).

This is the latent-side dual of `LikelihoodSpec`. `LikelihoodSpec` lets
a model package own the observation model; `tgmrf()` lets a script own a
single latent block.

## Usage

``` r
tgmrf(
  Q,
  prior,
  init,
  mu = NULL,
  graph = NULL,
  grid_span = NULL,
  obs_idx = NULL,
  name = NULL,
  n_grid = NULL,
  theta_domain = NULL
)

# S3 method for class 'tgmrf'
print(x, ...)

# S3 method for class 'tgmrf'
summary(object, ...)
```

## Arguments

- Q:

  A function `function(theta)` returning a sparse precision matrix of
  class
  [`Matrix::sparseMatrix`](https://rdrr.io/pkg/Matrix/man/sparseMatrix.html)
  (typically `dgCMatrix`). The matrix must be square and symmetric.
  Called once at registration with `theta = init` to infer `n_latent`
  and capture the sparsity pattern.

- prior:

  A function `function(theta)` returning a numeric scalar – the
  log-prior density at `theta`, `-Inf` outside its support. `theta` is
  the coordinate this density is written in, and its support is the
  support of the model. A declared `theta_domain` describes that support
  to the outer grid.

- init:

  Numeric vector of starting values for `theta`. Names, if present,
  become the canonical theta names.

- mu:

  Optional function `function(theta)` returning a numeric vector of
  length `n_latent`. Default `NULL` is equivalent to a zero mean.

- graph:

  Optional sparse matrix specifying the upper bound on `Q`'s sparsity
  pattern. If supplied, the registration check verifies that the nonzero
  pattern of `Q(init)` is a subset.

- grid_span:

  Optional list with components `lower` and `upper`, each a numeric
  vector of length `length(init)`: the box the outer theta grid is laid
  over on the nested-Laplace path, and so the span of the pilot grid the
  IMH, VI and NUTS adapters start from. It places nodes; it does not
  restrict `theta`, whose support is that of `prior(theta)`. A stated
  span is kept as declared, where a default grid may be recentred on the
  posterior.

- obs_idx:

  Optional integer vector mapping each observation to a latent slot in
  `[1, n_latent]`. If `NULL` (default), the fit-time driver assumes
  `N == n_latent` and uses `seq_len(N)` – i.e. one observation per
  latent slot, in row order.

- name:

  Optional character; cosmetic label used by
  [`print()`](https://rdrr.io/r/base/print.html) /
  [`summary()`](https://rdrr.io/r/base/summary.html).

- n_grid:

  Optional integer: the number of equispaced outer-grid nodes per theta
  axis on the nested-Laplace path (length 1, recycled, or
  `length(init)`), each at least 2. `NULL` (default) takes the engine's
  default node count. The axis spans `grid_span` where supplied, else a
  fixed half-width around `init` on the domain's placement coordinate.

- theta_domain:

  Optional named character vector giving the support of selected
  parameters in the coordinates received by `Q` and `prior`. Use
  `"positive"` for (0, Inf), `"correlation"` for (-1, 1), `"unit"` for
  (0, 1), or `"unbounded"` for the real line. The outer grid places
  levels on log, atanh, logit, or identity coordinates, respectively.
  Undeclared parameters keep their natural coordinate and receive no
  refinement levels. The prior remains a density on the supplied theta.

- x:

  A `tgmrf` block.

- ...:

  Passed from [`summary()`](https://rdrr.io/r/base/summary.html) to
  [`print()`](https://rdrr.io/r/base/print.html).

- object:

  A `tgmrf` block.

## Value

An object of class `c("tgmrf", "tulpa_latent_block")` with components:

- `Q`, `prior`, `mu` – the user closures (or `NULL` for `mu`).

- `init`, `theta_names`, `theta_dim` – hyperparameter metadata.

- `n_latent` – inferred from `Q(init)`.

- `pattern` – captured sparsity pattern as a `dgCMatrix` of 1s.

- `graph` – user-supplied pattern, validated against `pattern` if given.

- `grid_span`, `name` – passed through.

[`summary()`](https://rdrr.io/r/base/summary.html) prints the block, its
log prior at `init` and its grid span, and returns `object` invisibly.

## Details

For a Gaussian latent block `z ~ N(mu(theta), Q(theta)^{-1})`:

\$\$\log p(z\mid\theta) = \tfrac{1}{2}\log\det Q(\theta) -
\tfrac{1}{2}(z - \mu(\theta))^\top Q(\theta)(z - \mu(\theta)) +
\mathrm{const}\$\$

the gradient `-Q(z - mu)` and Hessian `-Q` wrt `z` are closed form, so
the user never writes gradient code. The Laplace inner step needs only
`Q(theta)` and `mu(theta)` at numeric `theta`. Marginal NUTS and VI use
finite differences of the inner Laplace marginal; every additional
target evaluation costs an inner mode solve. Pseudo-marginal IMH
corrects that approximation through unbiased importance integration.
Marginal NUTS uses a PSIS correction gate;
[`tulpa_tgmrf()`](https://gillescolling.com/tulpa/reference/tulpa_tgmrf.md)
records each fit's target.

## See also

[`latent()`](https://gillescolling.com/tulpa/reference/latent.md) for
the formula slot that consumes a `tgmrf` block.

## Examples

``` r
# Periodic AR(1) block, wrap-around tridiagonal precision.
periodic_ar1 <- function(n) {
  tgmrf(
    Q = function(theta) {
      sigma <- exp(theta[1]); rho <- tanh(theta[2])
      d <- rep((1 + rho^2) / sigma^2, n)
      o <- rep(-rho / sigma^2, n)
      M <- Matrix::bandSparse(
        n, k = c(-1, 0, 1), diagonals = list(o, d, o)
      )
      M[1, n] <- M[n, 1] <- -rho / sigma^2
      methods::as(M, "CsparseMatrix")
    },
    prior = function(theta) {
      stats::dnorm(theta[1], 0, 1, log = TRUE) +
        stats::dnorm(theta[2], 0, 1, log = TRUE)
    },
    init = c(log_sigma = 0, atanh_rho = 0),
    name = "periodic_ar1"
  )
}

blk <- periodic_ar1(20)
print(blk)
#> <tgmrf> "periodic_ar1"
#>   n_latent : 20
#>   theta    : 2 dim (log_sigma, atanh_rho)
#>   init     : 0, 0
#>   Q nnz    : 20 (5% of dense)
#>   backend  : r
```
