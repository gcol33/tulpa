# Continuous fields with the SPDE

Survey points, traps and sensors sit on coordinates, and a spatial
signal between them is smooth in distance. A Matern Gaussian field is a
prior for such a signal, and the stochastic partial differential
equation (SPDE) approach of Lindgren, Rue and Lindstrom (2011)
represents it on a triangular mesh with a sparse precision matrix. This
article writes the model down, builds meshes with
[tulpaMesh](https://github.com/gcol33/tulpaMesh), simulates Poisson
counts from a field with known range and standard deviation, fits it,
maps the posterior mean and SD of the field on a grid, and compares the
fit with a non-spatial model and with NNGP and HSGP fields. It ends with
guidance on the mesh, measured on the same data. [Spatial
models](https://gillescolling.com/tulpa/articles/spatial-models.md)
shows a first SPDE fit in a few lines; installation is covered in [Get
started](https://gillescolling.com/tulpa/articles/tulpa.md).

``` r

library(tulpa)
```

## The Matern field and its SPDE

Consider $`n`$ observations at locations $`s_1, \ldots, s_n`$ in the
plane, with counts $`y_i`$ and one covariate $`x_i`$. The counts are
Poisson with mean $`\mu_i`$, and

``` math
\log \mu_i = \beta_0 + \beta_1 x_i + w(s_i),
```

where $`w`$ is a spatial field with mean zero. The field has a Matern
covariance: two locations at distance $`h`$ have

``` math
\operatorname{cov}\{w(s), w(s')\} = \frac{\sigma^2}{2^{\nu - 1}\,\Gamma(\nu)}
  (\kappa h)^{\nu} K_{\nu}(\kappa h),
```

where $`\sigma`$ is the marginal standard deviation, $`\nu`$ the
smoothness, $`\kappa`$ a scale parameter and $`K_\nu`$ the modified
Bessel function of the second kind. The range
$`\rho = \sqrt{8\nu} / \kappa`$ is the distance at which the correlation
has fallen to about 0.1 to 0.14, depending on $`\nu`$;
[`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md)
and
[`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md)
take and report the field by $`(\rho, \sigma)`$.

A field with this covariance solves the SPDE

``` math
(\kappa^2 - \Delta)^{\alpha / 2}\, \tau\, w(s) = \mathcal{W}(s),
\qquad \alpha = \nu + 1,
```

with $`\Delta`$ the Laplacian and $`\mathcal{W}`$ Gaussian white noise.
The constant $`\tau`$ fixes the marginal variance,
$`\sigma^2 = 1 / (4 \pi \nu
\kappa^{2\nu} \tau^2)`$, so a pair $`(\rho, \sigma)`$ determines
$`(\kappa,
\tau)`$ and the other way round.

The finite-element step writes the field as
$`w(s) = \sum_{k} \psi_k(s)\, w_k`$, one piecewise-linear basis function
$`\psi_k`$ per mesh vertex, so $`w_k`$ is the field at vertex $`k`$. Two
sparse matrices describe the mesh: the mass matrix $`C`$, here diagonal,
and the stiffness matrix $`G`$, whose entries are the integrals of
$`\nabla\psi_j \cdot \nabla\psi_k`$. With $`K = \kappa^2 C + G`$, the
vertex values have precision

``` math
Q = \tau^2 K (C^{-1} K)^{\alpha - 1},
```

which at the default $`\nu = 1`$ is
$`\tau^2 (\kappa^4 C + 2\kappa^2 G + G C^{-1}
G)`$. An entry of $`Q`$ is nonzero only for vertices that share a
triangle or a neighbour, so the field’s cost grows with the mesh and
stays sparse. The projector $`A`$, with $`A_{ik} = \psi_k(s_i)`$, gives
the field at the observations as $`A w`$. A non-integer $`\nu`$ makes
$`\alpha`$ fractional; tulpa then uses a rational approximation of the
field’s covariance (Bolin and Kirchner 2020), shown at the end of the
article.

## Simulating point data

Place 300 observations uniformly in the unit square and lay a 40 by 40
prediction grid over the same square. The field is drawn once, jointly
at the observations and the grid nodes, from the Matern covariance at
$`\nu = 1`$ with range 0.3 and marginal SD 0.8, so the grid carries the
true field for later checks. At $`\nu = 1`$ the covariance reduces to
$`\sigma^2 (\kappa h) K_1(\kappa
h)`$.

``` r

matern1 <- function(h, range, sigma) {
  kh <- sqrt(8) / range * h
  ifelse(h == 0, sigma^2, sigma^2 * kh * besselK(kh, 1))
}
set.seed(11)
n    <- 300
obs  <- data.frame(lon = runif(n), lat = runif(n))
g1   <- seq(0.0125, 0.9875, length.out = 40)
grid <- expand.grid(lon = g1, lat = g1)
K    <- matern1(as.matrix(dist(rbind(obs, grid))), range = 0.3, sigma = 0.8)
w    <- as.numeric(t(chol(K + diag(1e-8, nrow(K)))) %*% rnorm(nrow(K)))
w_obs <- w[1:n]; w_grid <- w[-(1:n)]
```

The counts have intercept 0.5 and covariate slope 0.4, with the
covariate drawn independently of the field.

``` r

obs$x <- rnorm(n)
obs$y <- rpois(n, exp(0.5 + 0.4 * obs$x + w_obs))
summary(obs$y)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>   0.000   0.000   1.000   1.957   3.000  22.000
```

## Building a mesh

[`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md)
builds the mesh from the coordinates through
[`tulpaMesh::tulpa_mesh()`](https://rdrr.io/pkg/tulpaMesh/man/tulpa_mesh.html),
computes the finite-element matrices and the projector, and returns the
field specification. Two arguments set the mesh: `max_edge` is the
longest triangle edge allowed, as `c(inner, outer)` for the study area
and a narrow extension around it, and `cutoff` is the distance below
which points are merged into one vertex. Every observation is a mesh
vertex unless `cutoff` merges it, so `cutoff` controls the resolution
among the points and `max_edge` the resolution in the gaps between them.

``` r

fine   <- spatial_spde(~ lon + lat, data = obs,
                       max_edge = c(0.1, 0.4), cutoff = 0.03)
coarse <- spatial_spde(~ lon + lat, data = obs,
                       max_edge = c(0.3, 0.4), cutoff = 0.15)
c(fine = fine$n_mesh, coarse = coarse$n_mesh)
#>   fine coarse 
#>    468     70
apply(fine$mesh$vertices, 2, range)
#>            [,1]       [,2]
#> [1,] -0.2794624 -0.2686362
#> [2,]  1.2737745  1.2778005
```

The tulpaMesh [`plot()`](https://rdrr.io/r/graphics/plot.default.html)
method draws a mesh; the points are the observations.

``` r

op <- par(mfrow = c(1, 2), mar = c(2.5, 2.5, 2, 0.5))
plot(fine$mesh, main = paste(fine$n_mesh, "vertices"))
points(obs$lon, obs$lat, pch = 20, cex = 0.4, col = "darkorange")
plot(coarse$mesh, main = paste(coarse$n_mesh, "vertices"))
points(obs$lon, obs$lat, pch = 20, cex = 0.4, col = "darkorange")
```

![Two triangular meshes over the unit square with the observation
locations: a fine mesh with many small triangles and a coarse mesh with
few large ones](spde_files/figure-html/mesh-plot-1.png)

``` r

par(op)
```

The fine mesh ends about 0.27 beyond the outermost observations. A mesh
with a wider margin is built with
[`tulpaMesh::tulpa_mesh()`](https://rdrr.io/pkg/tulpaMesh/man/tulpa_mesh.html)
and its `extend` argument, and passed to
[`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md)
as `mesh`.

## Fitting

Pass the specification through `spatial=` in
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md). The
coordinates are already in the specification, so the formula has no
[`spatial()`](https://gillescolling.com/tulpa/reference/spatial.md)
term, and the fit goes to the SPDE backend.

``` r

fit <- tulpa(y ~ x, data = obs, family = "poisson", spatial = fine,
             control = list(n_threads = 2))
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 2.43 | logpost -526.1653 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.373 | logpost -520.2813 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.238 | logpost -519.7694 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.0332 | logpost -519.7487 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.0116 sd | logpost -519.7487 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -519.7487 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
fit$backend
#> [1] "spde"
coef(summary(fit))
#>              estimate  std.error      2.5 %    97.5 %
#> (Intercept) 0.4357190 0.28912784 -0.1309612 1.0023991
#> x           0.3292914 0.04858746  0.2340617 0.4245211
```

The slope interval contains the simulated 0.4. With `range` and `sigma`
left unset, the fit integrates over both by nested Laplace: an inner
Laplace solve of the coefficients and the vertex field at each cell of a
grid in $`(\log\rho, \log\sigma)`$ laid around the posterior mode,
weighted by the marginal likelihood and the priors.
[`spatial_range()`](https://gillescolling.com/tulpa/reference/spatial_range.md)
reports the two hyperparameters with their posterior mean, SD and 95%
bounds.

``` r

spatial_range(fit)
#>            mean        sd      q2.5     q97.5
#> range 0.3879930       Inf 0.2160095 0.7172641
#> sigma 0.9139982 0.1373337 0.6573184 1.3784974
```

Both intervals contain the simulated values, a range of 0.3 and an SD of
0.8.
[`diagnostics()`](https://gillescolling.com/tulpa/reference/diagnostics.md)
scores the outer integration over $`(\rho, \sigma)`$ with a
Pareto-$`\hat k`$ from importance sampling against a mixture over the
grid cells; here it reads 0.135, marked good.

``` r

diagnostics(fit)
#> Device: inference=cpu, sparse_cholesky=cpu, sparse_inverse_host_factor=cpu, sparse_selected_inverse=cpu
#> SPDE nested-Laplace OUTER-integration reliability (i.i.d. draws)
#>   scope: the outer (range, sigma) integration; the latent-field Laplace is a
#>     separate, unscored layer.
#>   outer PSIS pareto_k = 0.135 (good); IS-ESS = 391.7
#>     proposal: grid_mixture
#>   whole-fit verdict: outer integration good; inner Laplace not assessed
#>   per-parameter columns: none.
#>     the fit carries no posterior draws, so the per-parameter mean / sd / per-parameter columns are empty; tulpa_posterior_draws(fit) samples the retained outer-grid mixture if a sample is wanted
```

## PC priors on range and SD

The hyperparameters carry penalised-complexity (PC) priors, set on the
specification as `c(U, alpha)` pairs: `prior_range` states
$`P(\rho < U) = \alpha`$ and `prior_sigma` states
$`P(\sigma > U) = \alpha`$. By default `U` for the range is a fifth of
the diagonal of the coordinates’ bounding box, with $`\alpha = 0.5`$, so
`U` is the prior median, and the SD prior is `c(3, 0.01)`.

``` r

rbind(range = fine$prior_range, sigma = fine$prior_sigma)
#>            [,1] [,2]
#> range 0.2799807 0.50
#> sigma 3.0000000 0.01
```

To see how much the range prior moves the fit, refit with a prior median
of 0.05 and of 1, twenty times apart.
[`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md) is
the SPDE fitter
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) called
above; it takes the response, a design matrix and the specification
directly.

``` r

X <- model.matrix(~ x, obs)
prior_fit <- function(pr) {
  sp <- spatial_spde(~ lon + lat, data = obs, max_edge = c(0.1, 0.4),
                     cutoff = 0.03, prior_range = pr)
  f <- fit_spde(obs$y, X, sp, family = "poisson",
                control = list(n_threads = 2))
  c(range = f$nested$range_mean, sigma = f$nested$sigma_mean,
    slope = coef(f)[["x"]])
}
round(rbind(median_0.05 = prior_fit(c(0.05, 0.5)),
            median_1    = prior_fit(c(1, 0.5))), 3)
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 3.17 | logpost -522.6713 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.371 | logpost -521.1528 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.0789 | logpost -521.0089 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.018 | logpost -521.0056 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.002 sd | logpost -521.0056 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -521.0056 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 1.15 | logpost -524.1949 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.64 | logpost -520.8323 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.619 | logpost -520.305 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.13 | logpost -519.8536 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 81 evals | |step| 0.0486 | logpost -519.8317 | elapsed 0s | 0s/eval
#> [outer placement] round 6/30 | 90 evals | Newton step 0.0129 sd | logpost -519.8317 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 90 evals | logpost -519.8317 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#>             range sigma slope
#> median_0.05 0.372 0.897 0.329
#> median_1    0.435 0.968 0.330
```

The posterior mean range moves from about 0.37 to about 0.44 across the
two priors and the slope by less than 0.002, so with 300 observations
the data dominate both priors.

## The field on a grid

[`field_effects()`](https://gillescolling.com/tulpa/reference/field_effects.md)
returns the field at each mesh vertex. On the nested path this is the
Gaussian mixture over the integration cells, so `sd` carries both the
within-cell variance and the spread over the hyperparameters.

``` r

fe <- field_effects(fit)
head(fe[, c("unit", "estimate", "sd")], 3)
#>   unit   estimate        sd
#> 1    1 -0.7812010 0.5714708
#> 2    2 -0.4760199 0.6551703
#> 3    3  0.1141059 0.5929732
```

[`predict()`](https://rdrr.io/r/stats/predict.html) projects the vertex
field to new coordinates through the mesh and adds the fixed effects. At
$`x = 0`$ the link-scale prediction is $`\beta_0 +
w(s)`$. With `se.fit = TRUE` its standard error carries the joint
posterior of the coefficients and the field at the fitted
hyperparameters, so it includes the intercept’s uncertainty and leaves
out the spread over $`(\rho, \sigma)`$.

``` r

pg <- predict(fit, newdata = data.frame(grid, x = 0), se.fit = TRUE)
head(pg, 3)
#>         fit    se.fit      lower    upper
#> 1 0.0407841 0.6255292 -1.2165539 1.248759
#> 2 0.1133884 0.5616353 -0.9915985 1.199707
#> 3 0.2032120 0.5474357 -0.8860490 1.277938
```

The true linear predictor at $`x = 0`$ is $`0.5 + w`$. The three maps
show it, the posterior mean and the posterior SD, with the observation
locations on the SD map.

Plotting code

``` r

map <- function(v, main, zlim = range(v)) {
  image(g1, g1, matrix(v, 40, 40), zlim = zlim, asp = 1, main = main,
        col = hcl.colors(50, "viridis"), xlab = "lon", ylab = "lat")
}
```

``` r

eta_true <- 0.5 + w_grid
zl <- range(eta_true, pg$fit)
op <- par(mfrow = c(1, 3), mar = c(4, 4, 2, 1))
map(eta_true, "truth", zl)
map(pg$fit, "posterior mean", zl)
map(pg$se.fit, "posterior SD")
points(obs$lon, obs$lat, pch = 20, cex = 0.3, col = "white")
```

![Three maps of the unit square: the true linear predictor, its
posterior mean, which shows the same large-scale highs and lows, and the
posterior SD, which is lowest where observations are
dense](spde_files/figure-html/maps-1.png)

``` r

par(op)
```

The posterior mean recovers the large-scale highs and lows of the truth
and smooths the small-scale detail. The SD is lowest among dense
observations and highest in the gaps and at the edges.

## Checking the fit

Plotting the predicted against the true linear predictor over the 1600
grid nodes shows how much of the field the counts identify.

``` r

plot(eta_true, pg$fit, pch = 20, cex = 0.4, col = "steelblue",
     xlab = "true linear predictor", ylab = "posterior mean")
abline(0, 1, lwd = 2, col = "grey40")
```

![Predicted against true linear predictor at the grid nodes, scattered
around the identity line](spde_files/figure-html/check-plot-1.png)

The points scatter around the identity line, and the lowest true values
are predicted too high. The share of grid nodes whose true value lies
inside the 95% prediction interval, and the correlation between truth
and posterior mean:

``` r

c(coverage = mean(eta_true >= pg$lower & eta_true <= pg$upper),
  correlation = cor(eta_true, pg$fit))
#>    coverage correlation 
#>   0.8993750   0.8512706
```

The coverage is below 0.95. The interval holds $`(\rho, \sigma)`$ at
their fitted values and leaves out their spread, which
[`?predict.tulpa_fit`](https://gillescolling.com/tulpa/reference/predict.tulpa_fit.md)
notes makes it mildly optimistic when that posterior is wide.

## Mesh resolution

A mesh coarser than the field’s range cannot represent the field’s
variation between vertices. Fit the same data on three meshes, from
triangles six times shorter than the range to triangles as long as the
range, and score each by time, the hyperparameters, the slope and the
root mean squared error of the projected field against the truth on the
grid.
[`tulpaMesh::fem_matrices()`](https://rdrr.io/pkg/tulpaMesh/man/fem_matrices.html)
with `obs_coords` returns the projector from the mesh vertices to the
grid.

``` r

mesh_fit <- function(edge, cutoff) {
  sp <- spatial_spde(~ lon + lat, data = obs, max_edge = c(edge, 0.4),
                     cutoff = cutoff)
  t <- system.time(f <- fit_spde(obs$y, X, sp, family = "poisson",
                                 control = list(n_threads = 2)))
  A_grid <- tulpaMesh::fem_matrices(sp$mesh, obs_coords = as.matrix(grid))$A
  w_hat  <- as.numeric(A_grid %*% field_effects(f)$estimate)
  c(max_edge = edge, vertices = sp$n_mesh, seconds = t[["elapsed"]],
    range = f$nested$range_mean, sigma = f$nested$sigma_mean,
    slope = coef(f)[["x"]], rmse = sqrt(mean((w_hat - w_grid)^2)))
}
```

``` r

res_mesh <- rbind(mesh_fit(0.05, 0.02), mesh_fit(0.15, 0.08),
                  mesh_fit(0.3, 0.15))
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=1s | 0.06s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.08s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 2.46 | logpost -525.6586 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.371 | logpost -519.6882 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.234 | logpost -519.1457 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.0381 | logpost -519.1235 | elapsed 1s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.0123 sd | logpost -519.1235 | elapsed 1s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -519.1235 | elapsed 1s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=1s | 0.03s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 1s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.04s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.11s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.04s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.08s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.04s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.06s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.03s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.07s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.05s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.07s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 2.21 | logpost -530.3984 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.373 | logpost -525.7649 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.147 | logpost -525.6402 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.0109 | logpost -525.6375 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.0015 sd | logpost -525.6375 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -525.6375 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 20/20 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/7 cells (14%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/7 cells (14%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 2.15 | logpost -532.4257 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.5 | logpost -524.7287 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.0815 | logpost -524.579 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.0292 | logpost -524.5752 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.00304 sd | logpost -524.5752 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -524.5752 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 21/21 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 10/10 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/16 cells (6%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 8/8 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
round(res_mesh, 3)
#>      max_edge vertices seconds range sigma slope  rmse
#> [1,]     0.05     1269    8.15 0.381 0.925 0.330 0.438
#> [2,]     0.15      159    0.81 0.393 0.971 0.359 0.444
#> [3,]     0.30       70    0.58 0.372 1.163 0.353 0.454
```

Times are elapsed seconds on the machine that built this page, 300
observations, two threads. All three meshes report a range between 0.37
and 0.40, inside the range’s 95% interval of 0.22 to 0.72; the coarsest
mesh, with edges as long as the range, reports a larger SD, 1.16 against
0.93 and 0.97 on the two finer meshes. The finest takes about ten times
as long as the middle one for a grid error 0.006 lower.

## Comparing with other spatial fits

The same counts can be fitted without a field and with the two other
continuous fields of tulpa: an NNGP field
([`spatial_gp()`](https://gillescolling.com/tulpa/reference/spatial_gp.md),
exponential covariance, 15 neighbours) and a Hilbert-space GP
(`approx = "hsgp"`, here with 12 basis functions per dimension).
[`predict()`](https://rdrr.io/r/stats/predict.html) adds each continuous
field to the prediction, so subtracting the prediction without the field
(`include_field = FALSE`) gives the field on the grid.

``` r

ctl <- list(n_threads = 2)
nd  <- data.frame(grid, x = 0)
fits <- list(spde = fit)
time <- c(spde = NA)
time["nonspatial"] <- system.time(fits$nonspatial <- tulpa(
  y ~ x, data = obs, family = "poisson", mode = "laplace"))[["elapsed"]]
time["nngp"] <- system.time(fits$nngp <- tulpa(
  y ~ x, data = obs, family = "poisson",
  spatial = spatial_gp(~ lon + lat), control = ctl))[["elapsed"]]
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=1s | 0.03s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.05s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 0.0876 | logpost -522.0934 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 26 evals | Newton step 0.00531 sd | logpost -522.0934 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 26 evals | logpost -522.0934 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=1s | 0.03s/cells
#> [nested-laplace-joint] 18/18 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.05s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.03s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/7 cells (14%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/7 cells (14%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.05s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
time["hsgp"] <- system.time(fits$hsgp <- tulpa(
  y ~ x, data = obs, family = "poisson",
  spatial = spatial_gp(~ lon + lat, approx = "hsgp", m = 12),
  control = ctl))[["elapsed"]]
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=1s | 0.03s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.05s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 0.173 | logpost -524.3542 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.0158 | logpost -524.3501 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 42 evals | Newton step 0.00129 sd | logpost -524.3501 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 42 evals | logpost -524.3501 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=1s | 0.03s/cells
#> [nested-laplace-joint] 21/21 cells (100%) | elapsed 1s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.06s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.04s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/14 cells (7%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.07s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.02s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
time["spde"] <- system.time(tulpa(
  y ~ x, data = obs, family = "poisson", spatial = fine,
  control = ctl))[["elapsed"]]
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 2.43 | logpost -526.1653 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.373 | logpost -520.2813 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.238 | logpost -519.7694 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.0332 | logpost -519.7487 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.0116 sd | logpost -519.7487 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -519.7487 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
```

``` r

field_rmse <- function(f) {
  w_hat <- predict(f, newdata = nd) - predict(f, newdata = nd,
                                              include_field = FALSE)
  sqrt(mean((w_hat - w_grid)^2))
}
tab <- t(sapply(fits, function(f) {
  unlist(coef(summary(f))["x", c("estimate", "std.error")])
}))
tab <- cbind(tab, seconds = time[rownames(tab)],
             grid_rmse = c(sapply(fits[-2], field_rmse), nonspatial = NA)[rownames(tab)])
round(tab, 3)
#>            estimate std.error seconds grid_rmse
#> spde          0.329     0.049    2.80     0.413
#> nonspatial    0.402     0.042    0.01        NA
#> nngp          0.342     0.051   14.64     0.432
#> hsgp          0.341     0.045    5.58     0.449
```

The three fields reach grid errors within about 0.04 of each other, the
SPDE field the lowest, and agree on the slope to within 0.015. On this
dataset the non-spatial slope, 0.402, is closer to the simulated 0.4,
and its standard error is smaller than those of the spatial fits; every
slope interval contains 0.4. The non-spatial fit has no field to
project.

The widely applicable information criterion (WAIC) ranks the four fits
by estimated out-of-sample predictive accuracy, computed from each fit’s
pointwise log-likelihood with its field included.

``` r

compare_models(nonspatial = fits$nonspatial, spde = fits$spde,
               nngp = fits$nngp, hsgp = fits$hsgp, criterion = "waic")
#>        model      elpd  se_elpd    p_eff        ic       delta   se_diff
#> 3       nngp -489.8678 15.68897 69.80821  979.7356    0.000000        NA
#> 2       spde -493.2640 16.71105 61.35122  986.5279   -3.396145  2.028141
#> 4       hsgp -498.4810 17.93973 48.06313  996.9621   -8.613219  4.275477
#> 1 nonspatial -664.1170 49.82610  7.82318 1328.2340 -174.249186 44.610282
#>         weight
#> 3 9.674138e-01
#> 2 3.241048e-02
#> 4 1.757677e-04
#> 1 2.042454e-76
```

All three spatial fits sit about 166 to 174 units of expected log
predictive density above the non-spatial one. Among them the NNGP field
ranks first, the SPDE field 3.2 below it with a standard error of 1.9 on
the difference, and the HSGP field 8.6 below with a standard error of
4.3.

## Fractional smoothness

`nu` sets the smoothness. An integer $`\nu`$ gives the exact
construction above; any other positive $`\nu`$ uses a covariance-based
rational field, a sum of Markov components whose prior carries its exact
normaliser, with the Laplace fitter
[`fit_spde()`](https://gillescolling.com/tulpa/reference/fit_spde.md) at
fixed or integrated hyperparameters. At $`\nu = 0.5`$ the Matern
covariance is exponential. A fit at fixed range and SD shows the call:

``` r

sp_half <- spatial_spde(~ lon + lat, data = obs, max_edge = c(0.1, 0.4),
                        cutoff = 0.03, nu = 0.5)
f_half <- fit_spde(obs$y, X, sp_half, family = "poisson",
                   range = 0.3, sigma = 0.8)
round(coef(f_half), 3)
#> (Intercept)           x 
#>       0.452       0.331
```

Leaving `range` and `sigma` unset integrates over both at fractional
$`\nu`$ too. The sampler path (`mode = "nuts"`) takes fractional $`\nu`$
at fixed `range` and `sigma` only, and the analytic standard errors
behind `predict(se.fit = TRUE)` take integer $`\nu`$ only.

## Matrices from another mesh

[`spatial_spde_custom()`](https://gillescolling.com/tulpa/reference/spatial_spde_custom.md)
takes the mass matrix, the stiffness matrix and the projector directly,
for a mesh built elsewhere. Built from the finite-element matrices of
the fine mesh, it should give the same fit as
[`spatial_spde()`](https://gillescolling.com/tulpa/reference/spatial_spde.md).

``` r

fem <- tulpaMesh::fem_matrices(fine$mesh,
                               obs_coords = as.matrix(obs[, c("lon", "lat")]))
sp_custom <- spatial_spde_custom(fem$C, fem$G, fem$A,
                                 prior_range = fine$prior_range,
                                 prior_sigma = fine$prior_sigma)
f_custom <- fit_spde(obs$y, X, sp_custom, family = "poisson",
                     control = list(n_threads = 2))
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 2.43 | logpost -526.1653 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.373 | logpost -520.2813 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 49 evals | |step| 0.238 | logpost -519.7694 | elapsed 0s | 0s/eval
#> [outer placement] round 4/30 | 65 evals | |step| 0.0332 | logpost -519.7487 | elapsed 0s | 0s/eval
#> [outer placement] round 5/30 | 74 evals | Newton step 0.0116 sd | logpost -519.7487 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 74 evals | logpost -519.7487 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 19/19 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.03s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.01s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.02s/cells
rbind(spatial_spde = coef(fit), spatial_spde_custom = coef(f_custom))
#>                     (Intercept)         x
#> spatial_spde           0.435719 0.3292914
#> spatial_spde_custom    0.435719 0.3292914
```

## Practical guidance

- **Mesh edge against the range.** On these data, inner edges of a sixth
  and a half of the range (0.05 and 0.15 against 0.3) gave ranges of
  0.38 and 0.39, both inside the 95% interval, and grid errors 0.006
  apart, while edges as long as the range raised the SD estimate from
  0.93 to 1.16. Start with an inner `max_edge` at most half the range
  you expect, and refit at half that edge: if the range and the slope do
  not move, the coarser mesh is enough.
- **Cost grows with the vertices.** The fine mesh of the comparison
  above had about eight times the vertices of the middle one and took
  about ten times as long. `cutoff` is the lever for clustered data,
  since every point closer than `cutoff` to another shares its vertex.
- **Priors.** With 300 observations, prior medians for the range twenty
  times apart moved the posterior mean range by about a sixth and the
  slope by less than 0.002. With few observations or a range close to
  the size of the study area, set `prior_range` from what is known about
  the process, and compare two priors as above.
- **Read the hyperparameter intervals with the prediction intervals.**
  The grid intervals hold $`(\rho, \sigma)`$ fixed and covered less than
  95% of the true values here.
- **When not to use the SPDE field.** Areal data on regions with borders
  take an areal field ([Spatial
  models](https://gillescolling.com/tulpa/articles/spatial-models.md)).
  A field that has to be restricted with
  [`spatial_rsr()`](https://gillescolling.com/tulpa/reference/spatial_rsr.md)
  must be areal or NNGP ([Spatial confounding and restricted spatial
  regression](https://gillescolling.com/tulpa/articles/spatial-confounding.md)).
  When residuals of a non-spatial fit show no spatial structure, the
  field adds cost and no information.

## References

Bolin, D., & Kirchner, K. (2020). The rational SPDE approach for
Gaussian random fields with general smoothness. Journal of Computational
and Graphical Statistics, 29(2), 274-285.

Lindgren, F., Rue, H., & Lindstrom, J. (2011). An explicit link between
Gaussian fields and Gaussian Markov random fields: the stochastic
partial differential equation approach. Journal of the Royal Statistical
Society: Series B, 73(4), 423-498.

## See also

- [Spatial
  models](https://gillescolling.com/tulpa/articles/spatial-models.md):
  areal fields end to end and a first SPDE fit.
- [Spatial confounding and restricted spatial
  regression](https://gillescolling.com/tulpa/articles/spatial-confounding.md).
- [`?spatial_spde`](https://gillescolling.com/tulpa/reference/spatial_spde.md),
  [`?spatial_spde_custom`](https://gillescolling.com/tulpa/reference/spatial_spde_custom.md),
  [`?fit_spde`](https://gillescolling.com/tulpa/reference/fit_spde.md),
  [`?tulpa_nuts_spde`](https://gillescolling.com/tulpa/reference/tulpa_nuts_spde.md),
  and the tulpaMesh help pages
  [`?tulpaMesh::tulpa_mesh`](https://rdrr.io/pkg/tulpaMesh/man/tulpa_mesh.html)
  and
  [`?tulpaMesh::fem_matrices`](https://rdrr.io/pkg/tulpaMesh/man/fem_matrices.html).
