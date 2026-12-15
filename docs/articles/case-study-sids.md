# Case study: sudden infant deaths in North Carolina

This article analyses a real dataset from start to finish: counts of
sudden infant death syndrome (SIDS) in the 100 counties of North
Carolina. The question is whether counties with a larger share of
non-white births have a higher SIDS risk once neighbouring counties are
allowed to share unmeasured risk. It ends with a map of each county’s
relative risk, the probability that the risk exceeds the state average,
and a list of what the data can and cannot answer. The data ship with
[sf](https://r-spatial.github.io/sf/), which also reads the county
polygons; [spdep](https://r-spatial.github.io/spdep/) is used once to
cross-check the neighbour graph. The model family itself is introduced
in [Spatial
models](https://gillescolling.com/tulpa/articles/spatial-models.md),
which fits the same fields to simulated data with a known truth.

Installation is covered in [Get
started](https://gillescolling.com/tulpa/articles/tulpa.md).

``` r

library(tulpa)
library(sf)
```

## The data

The file `nc.shp` in sf holds one polygon per county and, for two
periods (1974-78 and 1979-84), the number of live births (`BIR74`,
`BIR79`), the number of SIDS deaths (`SID74`, `SID79`) and the number of
non-white live births (`NWBIR74`, `NWBIR79`). sf documents it as the
North Carolina SIDS sample data
([`?sf::nc`](https://r-spatial.github.io/sf/reference/nc.html)); the
counts were analysed for spatial clustering by Cressie and Read (1985)
and Cressie and Chan (1989). The polygons are stored in longitude and
latitude (NAD27). Transform them to the North Carolina state plane (EPSG
32119), a planar system in metres, so that boundaries and centroids are
computed on a flat map.

``` r

nc <- st_read(system.file("shape/nc.shp", package = "sf"), quiet = TRUE)
nc <- st_transform(nc, 32119)
dim(nc)
#> [1] 100  15
```

Most of the analysis uses the first period. The deaths are rare: a
county with few births may record none, and the raw rate of such a
county says little.

``` r

summary(nc$SID74)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>    0.00    2.00    4.00    6.67    8.25   44.00
sum(nc$SID74 == 0)
#> [1] 13
```

Risk is compared through the expected count $`E_i`$: the number of
deaths county $`i`$ would have if every county shared the statewide
rate, $`E_i = B_i \sum_j D_j / \sum_j B_j`$, with $`B_i`$ the births and
$`D_i`$ the deaths of county $`i`$. The ratio $`D_i / E_i`$ is the
standardised mortality ratio (SMR). The covariate is the share of
non-white births, centred at its mean across counties and multiplied by
10, so that its coefficient is the change in log relative risk per 10
percentage points.

``` r

nc$E   <- nc$BIR74 * sum(nc$SID74) / sum(nc$BIR74)
nc$smr <- nc$SID74 / nc$E
nc$pnw <- nc$NWBIR74 / nc$BIR74
pnw_mean <- mean(nc$pnw)
nc$x <- 10 * (nc$pnw - pnw_mean)
round(pnw_mean, 3)
#> [1] 0.312
round(range(nc$smr), 2)
#> [1] 0.00 4.73
```

``` r

br <- c(0, 0.5, 0.8, 1, 1.25, 2, 5)
plot(nc["smr"], breaks = br, pal = hcl.colors(6, "Blue-Red 3"),
     main = "SMR, 1974-78", key.pos = 1)
```

![Map of North Carolina counties coloured by the standardised mortality
ratio for SIDS in 1974-78, from below 0.5 to above
2](case-study-sids_files/figure-html/map-smr-1.png)

``` r

plot(nc["pnw"], pal = function(k) hcl.colors(k, "Greens 3", rev = TRUE),
     main = "Share of non-white births", key.pos = 1)
```

![Map of North Carolina counties coloured by the share of non-white
births in 1974-78, highest in the north-east and the
south](case-study-sids_files/figure-html/map-pnw-1.png)

The mean non-white share across counties is 31.2%. The SMR runs from
zero, in the 13 counties without a recorded death, to 4.73, and
neighbouring counties often fall in classes far apart. High SMRs gather
in the north-east and the south of the state, the same two regions where
the non-white share is highest.

## The model

Write $`y_i`$ for the SIDS deaths of county $`i = 1, \ldots, 100`$ and
$`x_i`$ for its scaled non-white share. The counts are modelled as
Poisson around the expected count times a relative risk $`\theta_i`$:

``` math
y_i \sim \text{Poisson}(E_i\,\theta_i), \qquad
\log \theta_i = \beta_0 + \beta_1 x_i + \phi_i .
```

Taking logs, $`\log E_i`$ enters the linear predictor with coefficient
one; this fixed term is the offset. $`\beta_0`$ is the log relative risk
of a county at the mean non-white share, $`\beta_1`$ the change per 10
percentage points, and $`\phi_i`$ a county effect that carries the part
of the risk the covariate does not explain. The non-spatial model sets
$`\phi_i = 0`$.

Two priors for $`\phi`$ tie each county to its neighbours. The intrinsic
conditional autoregression (ICAR) centres each $`\phi_i`$ on the mean of
its neighbours, with a precision $`\tau`$ that sets how strongly they
agree. BYM2 writes the field as a mix of a scaled ICAR part and an
independent part per county, with an overall standard deviation
$`\sigma`$ and a share $`\rho`$ of the variance that is spatially
structured. Both are written out in [Spatial
models](https://gillescolling.com/tulpa/articles/spatial-models.md);
here they are compared on the same counties.

## Building the neighbour graph

Two counties are neighbours when their polygons share a boundary point.
[`adjacency()`](https://gillescolling.com/tulpa/reference/adjacency.md)
builds that graph directly from the polygons; `id = "FIPS"` records the
county code of each node, so the graph can be matched to the data by
key.

``` r

g <- adjacency(nc, id = "FIPS")
g
#> <tulpa_adjacency>
#>   nodes: 100  edges: 245  (queen contiguity)
#>   neighbours per node: min 2, mean 4.90, max 9
#>   pass $adjacency to spatial(graph = ) and node_index() to remap data
```

[`check_adjacency()`](https://gillescolling.com/tulpa/reference/check_adjacency.md)
confirms that the matrix is symmetric and binary, and, for an intrinsic
field, the property that matters most: the graph has one connected
component and no county without neighbours.

``` r

chk <- check_adjacency(g$adjacency)
```

The same contiguity rule in spdep gives the same matrix:

``` r

nb <- spdep::poly2nb(nc, queen = TRUE)
W_spdep <- spdep::nb2mat(nb, style = "B")
all(W_spdep == as.matrix(g$adjacency))
#> [1] TRUE
```

The model needs a column mapping each row of the data to a node of the
graph.
[`node_index()`](https://gillescolling.com/tulpa/reference/node_index.md)
looks the county code up in the graph. Build the data frame the fits
use, with one row per county:

``` r

W <- as.matrix(g$adjacency)
d <- st_drop_geometry(nc)[, c("NAME", "FIPS", "SID74", "E", "x")]
d$county <- node_index(g, d$FIPS)
head(d, 3)
#>        NAME  FIPS SID74         E         x county
#> 1      Ashe 37009     1 2.2053964 -3.033321      1
#> 2 Alleghany 37005     0 0.9844437 -2.919641      2
#> 3     Surry 37171     5 6.4443663 -2.472533      3
```

## A non-spatial fit

The offset enters the formula as `offset(log(E))`. Fit the Poisson model
without a county effect first:

``` r

fit0 <- tulpa(SID74 ~ x + offset(log(E)), data = d,
              family = "poisson", mode = "laplace")
summary(fit0)
#> tulpa fit  (laplace, tier 2) 
#> Call: tulpa(formula = SID74 ~ x + offset(log(E)), data = d, family = "poisson", mode = "laplace")
#>   inference mode: structured 
#>   selected because: User-specified backend: laplace 
#>   family: poisson 
#>   n_obs: 100 
#> 
#> Fixed effects:
#>             estimate std.error   2.5 %  97.5 %
#> (Intercept) -0.06231   0.04098 -0.1426 0.01801
#> x            0.18700   0.02172  0.1444 0.22958
#> 
#> Fixed-effect prior: normal(0, 2.5)
```

The slope is 0.187 per 10 percentage points, with a standard error of
0.022. Exponentiated, its interval bounds give the ratio of the relative
risks of two counties whose non-white shares differ by 10 percentage
points:

``` r

round(exp(confint(fit0)["x", ]), 3)
#>  2.5 % 97.5 % 
#>  1.155  1.258
```

## Residual spatial structure

A spatial term is justified when the residuals of the non-spatial fit
still cluster on the map.
[`moran_i()`](https://gillescolling.com/tulpa/reference/moran_i.md)
tests that with Moran’s I on a set of neighbour weights. With polygons,
the coordinates are the county centroids, and the five nearest
neighbours of each centroid stand in for the contiguity graph, whose
mean is 4.9 neighbours per county.

Start with the raw risk: the Pearson residuals of a model with an
intercept only.

``` r

cc <- st_coordinates(st_centroid(st_geometry(nc)))
fit_int <- tulpa(SID74 ~ 1 + offset(log(E)), data = d,
                 family = "poisson", mode = "laplace")
moran_i(fit_int, cc, weights = "knn", k = 5)
#> 
#>  Moran's I (k=5 nearest neighbours)
#> 
#> data:  fit_int
#> Moran's I = 0.27435, Expected I = -0.010101, p-value = 9.587e-07
#> alternative hypothesis: two.sided
```

Then the residuals after the covariate:

``` r

moran_i(fit0, cc, weights = "knn", k = 5)
#> 
#>  Moran's I (k=5 nearest neighbours)
#> 
#> data:  fit0
#> Moran's I = 0.037678, Expected I = -0.010101, p-value = 0.413
#> alternative hypothesis: two.sided
```

The raw risk clusters: Moran’s I is 0.274, against an expectation of
-0.010 under no autocorrelation (p \< 0.001). After the covariate, I
falls to 0.038 (p = 0.41), so most of the clustering of the raw rates
follows the map of the non-white share, which is clustered itself. A
test on 100 counties may still miss weak residual structure, and a field
changes the uncertainty of the slope even where the test finds none,
which the next section shows.

## Spatial fits

An areal field takes two pieces: `spatial = list(type =, adjacency =)`
carries the graph, and a `spatial(county)` term in the formula names the
column that maps rows to nodes. `mode = "nested_laplace"` integrates the
field’s hyperparameters over a grid.

``` r

fit_icar <- tulpa(SID74 ~ x + offset(log(E)) + spatial(county), data = d,
                  family = "poisson",
                  spatial = list(type = "icar", adjacency = W),
                  mode = "nested_laplace", control = list(n_threads = 2))
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
summary(fit_icar)
#> tulpa fit  (nested_laplace, tier 2) 
#> Call: tulpa(formula = SID74 ~ x + offset(log(E)) + spatial(county), data = d, family = "poisson", mode = "nested_laplace", spatial = list(type = "icar", adjacency = W), control = list(n_threads = 2))
#>   inference mode: structured 
#>   selected because: User-specified backend: nested_laplace 
#>   family: poisson 
#>   n_obs: 100 
#> 
#> Fixed effects:
#>             estimate std.error   2.5 %  97.5 %
#> (Intercept) -0.06838   0.05022 -0.1674 0.02948
#> x            0.19699   0.03413  0.1301 0.26385
#>   interval read: skew_map_cell 
#>   interval declined: skew_correct: gamma_3 is retained at the MAP cell only, so the mixture components carry no per-cell skew to compose; the coefficients it declines keep the read they would have had 
#> 
#> Hyperparameters:
#>  parameter mean  sd median ci_lo ci_hi
#>     b1.tau  Inf Inf  7.392 2.627  68.6
#> 
#> Fixed-effect prior: normal(0, 2.5)
#> 
#> Reliability (iid draws):
#>   outer pareto_k -1.069 (good); grid ESS 4.163 of 19 cells; inner skew 0.02376 (good)
#>   verdict: reliable (both layers good)
```

The slope moves from 0.187 to 0.197 and its standard error from 0.022 to
0.034. The field’s precision $`\tau`$ has a posterior median of 7.4 and
a 95% interval from 2.6 to 69. Its mean reads `Inf`: the default prior
is exponential in the field’s standard deviation, which leaves the
precision a tail of $`\tau^{-3/2}`$ and no posterior mean. As a standard
deviation, $`1/\sqrt{\tau}`$, the interval is 0.12 to 0.62 on the log
relative-risk scale. The reliability line grades both layers good, with
the grid weight on 4.2 effective cells out of 19.
`diagnostics(fit_icar)` gives the full report.

BYM2 adds an independent part per county to the ICAR field:

``` r

fit_bym2 <- tulpa(SID74 ~ x + offset(log(E)) + spatial(county), data = d,
                  family = "poisson",
                  spatial = list(type = "bym2", adjacency = W),
                  mode = "nested_laplace", control = list(n_threads = 2))
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/30 cells (3%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 16/16 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 0.409 | logpost -225.4691 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.0765 | logpost -225.3927 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 42 evals | Newton step 0.0383 sd | logpost -225.3927 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 42 evals | logpost -225.3927 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/30 cells (3%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 29/29 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 7/7 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 7/7 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/12 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/39 cells (3%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 13/13 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/26 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 14/14 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/13 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/13 cells (8%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.01s/cells
summary(fit_bym2)
#> tulpa fit  (nested_laplace, tier 2) 
#> Call: tulpa(formula = SID74 ~ x + offset(log(E)) + spatial(county), data = d, family = "poisson", mode = "nested_laplace", spatial = list(type = "bym2", adjacency = W), control = list(n_threads = 2))
#>   inference mode: structured 
#>   selected because: User-specified backend: nested_laplace 
#>   family: poisson 
#>   n_obs: 100 
#> 
#> Fixed effects:
#>             estimate std.error   2.5 %  97.5 %
#> (Intercept) -0.06609   0.05301 -0.1706 0.03717
#> x            0.19733   0.03295  0.1327 0.26190
#>   interval read: skew_map_cell 
#>   interval declined: skew_correct: gamma_3 is retained at the MAP cell only, so the mixture components carry no per-cell skew to compose; the coefficients it declines keep the read they would have had 
#> 
#> Hyperparameters:
#>  parameter   mean      sd median   ci_lo  ci_hi
#>   b1.sigma 0.2668 0.07294 0.2654 0.12296 0.4125
#>     b1.rho 0.4402 0.27294 0.4158 0.02024 0.9559
#> 
#> Fixed-effect prior: normal(0, 2.5)
#> 
#> Reliability (iid draws):
#>   outer pareto_k -0.8632 (good); grid ESS 12.73 of 224 cells; inner skew 0.02522 (good)
#>   verdict: reliable (both layers good)
```

BYM2 gives the same slope, 0.197 with a standard error of 0.033. Its
field has a standard deviation of 0.27 (95% interval 0.12 to 0.41) on
the log relative-risk scale. The structured share $`\rho`$ has an
interval from 0.02 to 0.96, so 100 counties leave open how much of the
county variation is shared with neighbours and how much is independent.
The reliability line grades both layers good, with the grid weight on
12.7 effective cells out of 224.

The three slopes side by side, as relative risks per 10 percentage
points:

``` r

fits <- list(nonspatial = fit0, icar = fit_icar, bym2 = fit_bym2)
slope_row <- function(f) unlist(coef(summary(f))["x", ])
slopes <- t(sapply(fits, slope_row))
round(exp(slopes[, c(1, 3, 4)]), 3)
#>            estimate 2.5 % 97.5 %
#> nonspatial    1.206 1.155  1.258
#> icar          1.218 1.139  1.302
#> bym2          1.218 1.142  1.299
round(slopes[, "std.error"], 3)
#> nonspatial       icar       bym2 
#>      0.022      0.034      0.033
```

All three fits put the relative risk per 10 percentage points at 1.21 or
1.22. The spatial fits widen the interval, with standard errors of 0.033
and 0.034 against 0.022: the field adds county-level variation beyond
the Poisson noise, and the slope’s uncertainty grows with it.

## Mapping relative risk

A nested-Laplace fit stores, for every cell of its hyperparameter grid,
the mean and variance of each observation’s linear predictor
(`fitted_eta` and `fitted_eta_var`, see
[`?tulpa_nested_laplace`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)),
offset included. The posterior of the linear predictor is the mixture of
these Gaussians, weighted by the grid weights
[`tulpa_outer_grid()`](https://gillescolling.com/tulpa/reference/tulpa_outer_grid.md)
returns. The helper below draws from that mixture county by county and
divides by the expected count, which gives draws of $`\theta_i`$.

``` r

rr_draws <- function(fit, E, n = 4000) {
  w   <- tulpa_outer_grid(fit)$weights
  k   <- sample(seq_along(w), n, replace = TRUE, prob = w)
  m   <- fit$fitted_eta[k, , drop = FALSE]
  s   <- sqrt(fit$fitted_eta_var[k, , drop = FALSE])
  eta <- m + s * matrix(rnorm(length(m)), nrow(m))
  sweep(exp(eta), 2, E, "/")
}
```

Each column is one county. Because a draw picks one grid cell for every
county at once but draws the counties independently within it, the
columns give each county’s own posterior correctly; a quantity that
combines several counties (a ranking, a regional total) would need their
joint covariance, which the fit does not keep.

``` r

set.seed(1)
th <- rr_draws(fit_bym2, d$E)
nc$rr      <- colMeans(th)
nc$rr_sd   <- apply(th, 2, sd)
nc$p_exc   <- colMeans(th > 1)
summary(nc$rr)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>  0.5227  0.6915  1.0071  1.0688  1.2918  2.5101
round(range(nc$rr[nc$SID74 == 0]), 2)
#> [1] 0.52 1.48
```

``` r

plot(nc["rr"], breaks = br, pal = hcl.colors(6, "Blue-Red 3"),
     main = "Relative risk, BYM2 posterior mean", key.pos = 1)
```

![Map of North Carolina counties coloured by the BYM2 posterior mean
relative risk, on the same colour classes as the SMR
map](case-study-sids_files/figure-html/map-rr-1.png)

On the same colour classes, the fitted risks span a narrower range than
the SMRs, from 0.52 to 2.51 against 0 to 4.73. The 13 counties without a
recorded death get fitted risks from 0.52 to 1.48, set by their
non-white share and their neighbours.

``` r

plot(nc["rr_sd"], pal = function(k) hcl.colors(k, "Purples 3", rev = TRUE),
     main = "Posterior SD of the relative risk", key.pos = 1)
```

![Map of North Carolina counties coloured by the posterior standard
deviation of the relative
risk](case-study-sids_files/figure-html/map-sd-1.png)

The posterior standard deviation shows how well each county’s risk is
determined:

``` r

summary(nc$rr_sd)
#>    Min. 1st Qu.  Median    Mean 3rd Qu.    Max. 
#>  0.1225  0.1592  0.2177  0.2474  0.3063  0.6706
nc$NAME[which.max(nc$rr_sd)]
#> [1] "Anson"
round(cor(nc$rr, nc$rr_sd), 2)
#> [1] 0.89
```

The standard deviation runs from 0.12 to 0.67, largest in Anson County,
and its correlation with the posterior mean across counties is 0.89. The
risk is the exponential of a roughly Gaussian linear predictor, so its
standard deviation grows with its mean, and the map above largely
repeats the risk map. The probability that the risk exceeds one combines
the two into a single number per county:

``` r

plot(nc["p_exc"], breaks = c(0, 0.05, 0.2, 0.8, 0.95, 1),
     pal = hcl.colors(5, "Blue-Red 3"),
     main = "P(relative risk > 1)", key.pos = 1)
```

![Map of North Carolina counties coloured by the posterior probability
that the relative risk exceeds one, in classes below 0.05, 0.05 to 0.2,
0.2 to 0.8, 0.8 to 0.95 and above
0.95](case-study-sids_files/figure-html/map-exc-1.png)

The exceedance probability reads off which counties the data place above
the state average with some confidence:

``` r

sum(nc$p_exc > 0.95)
#> [1] 18
sum(nc$p_exc < 0.05)
#> [1] 26
head(st_drop_geometry(nc)[order(-nc$p_exc),
                          c("NAME", "SID74", "smr", "rr", "p_exc")], 5)
#>           NAME SID74      smr       rr   p_exc
#> 5  Northampton     9 3.133189 2.505889 1.00000
#> 16     Halifax    18 2.467994 2.077088 1.00000
#> 85       Anson    15 4.726392 2.510100 1.00000
#> 94     Robeson    31 1.943918 2.109953 1.00000
#> 28      Bertie     6 2.241823 2.114572 0.99975
```

In 18 counties the posterior probability that the risk exceeds the state
average is above 0.95, and in 26 it is below 0.05. Anson County has the
largest SMR, 4.73 on 15 deaths, and a fitted risk of 2.51. The counties
with a high exceedance probability lie in the north-east and the south,
the regions with the highest non-white share.

## Residual Moran’s I after the spatial fit

[`moran_i()`](https://gillescolling.com/tulpa/reference/moran_i.md) on a
tulpa fit reads its residuals at the posterior-mean linear predictor
with the field included (`effects = "conditional"`, the default), so it
tests what the spatial model leaves behind:

``` r

moran_i(fit_bym2, cc, weights = "knn", k = 5)
#> 
#>  Moran's I (k=5 nearest neighbours)
#> 
#> data:  fit_bym2
#> Moran's I = -0.022855, Expected I = -0.010101, p-value = 0.828
#> alternative hypothesis: two.sided
```

Moran’s I of these residuals is -0.023 (p = 0.83). The check is weak by
construction: every county has its own field value, so the fitted mean
follows each county’s count and the residuals shrink towards zero. A
value near zero says the spatial model leaves no clustering in its
residuals; it does not show that the field has the right form.

## Comparing the models

[`compare_models()`](https://gillescolling.com/tulpa/reference/compare_models.md)
ranks the fits by WAIC or PSIS-LOO, both computed from each fit’s
pointwise log-likelihood with the field included.

``` r

compare_models(nonspatial = fit0, icar = fit_icar, bym2 = fit_bym2,
               criterion = "waic")
#>        model      elpd  se_elpd     p_eff       ic     delta  se_diff
#> 3       bym2 -215.3214 11.22667 22.987103 430.6427  0.000000       NA
#> 2       icar -217.3906 12.22511 21.525830 434.7811 -2.069181 1.550625
#> 1 nonspatial -221.3982 14.07509  3.111261 442.7964 -6.076807 3.926018
#>        weight
#> 3 0.886065521
#> 2 0.111900520
#> 1 0.002033959
```

``` r

compare_models(nonspatial = fit0, icar = fit_icar, bym2 = fit_bym2,
               criterion = "loo")
#>        model      elpd  se_elpd     p_eff       ic     delta  se_diff
#> 3       bym2 -216.4584 11.35377 24.124152 432.9168  0.000000       NA
#> 2       icar -217.4991 12.04518 21.634334 434.9981 -1.040636 1.332569
#> 1 nonspatial -221.4318 14.08014  3.144835 442.8635 -4.973332 3.798318
#>       weight
#> 3 0.73521297
#> 2 0.25969932
#> 1 0.00508771
```

Both spatial models score higher than the non-spatial one, by an amount
close to its own uncertainty. BYM2 leads the non-spatial fit by 6.1 in
expected log predictive density under WAIC and by 5.0 under LOO, with a
standard error of the difference of 3.9 and 3.8. ICAR and BYM2 differ by
2.1 and 1.0, against standard errors of 1.6 and 1.3. The effective
number of parameters (`p_eff`) is about 3 for the non-spatial fit and 21
to 24 for the spatial ones, the cost of one field value per county.

## Sensitivity to the prior on the field

On the nested-Laplace path the field’s scale axis carries a penalised
complexity (PC) prior with $`P(\sigma > 3) = 0.01`$ by default
(`hyperprior = "proper"`, see
[`?tulpa_nested_laplace`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace.md)),
carried to whichever of $`\sigma`$ or $`\tau`$ the axis integrates.
`hyperprior = "flat"` removes it, so the field’s scale is integrated
under the grid’s own measure. Refit both spatial models that way:

``` r

fit_icar_flat <- tulpa(
  SID74 ~ x + offset(log(E)) + spatial(county), data = d,
  family = "poisson", spatial = list(type = "icar", adjacency = W),
  mode = "nested_laplace", hyperprior = "flat",
  control = list(n_threads = 2))
#> [nested-laplace-joint] 1/9 cells (11%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 6/6 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
fit_bym2_flat <- tulpa(
  SID74 ~ x + offset(log(E)) + spatial(county), data = d,
  family = "poisson", spatial = list(type = "bym2", adjacency = W),
  mode = "nested_laplace", hyperprior = "flat",
  control = list(n_threads = 2))
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/30 cells (3%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 16/16 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 0.422 | logpost -224.1476 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.0577 | logpost -224.1119 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 42 evals | Newton step 0.0221 sd | logpost -224.1119 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 42 evals | logpost -224.1119 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/30 cells (3%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 29/29 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/15 cells (7%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 8/8 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 8/8 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 3/3 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
```

The slope and the field hyperparameters under the two priors:

``` r

pfits <- list(icar_pc = fit_icar, icar_flat = fit_icar_flat,
              bym2_pc = fit_bym2, bym2_flat = fit_bym2_flat)
round(t(sapply(pfits, slope_row)), 3)
#>           estimate std.error 2.5 % 97.5 %
#> icar_pc      0.197     0.034 0.130  0.264
#> icar_flat    0.197     0.034 0.130  0.263
#> bym2_pc      0.197     0.033 0.133  0.262
#> bym2_flat    0.197     0.033 0.133  0.261
hyp <- lapply(pfits, function(f)
  summary(f)$hyperparameters[, c("parameter", "median", "ci_lo", "ci_hi")])
do.call(rbind, hyp)
#>             parameter    median      ci_lo      ci_hi
#> icar_pc        b1.tau 7.3918071 2.62712008 68.5964799
#> icar_flat      b1.tau 8.1311623 2.71557554 54.4634023
#> bym2_pc.1    b1.sigma 0.2653697 0.12296270  0.4125089
#> bym2_pc.2      b1.rho 0.4158082 0.02023660  0.9558683
#> bym2_flat.1  b1.sigma 0.2550678 0.13085260  0.4027112
#> bym2_flat.2    b1.rho 0.4068088 0.01929172  0.9543647
```

Under every prior the slope is 0.197, with standard errors within 0.001
of each other. The posterior of the field’s scale changes in its tail:
the ICAR precision’s interval runs from 2.7 to 54 under the flat prior
against 2.6 to 69 under the PC prior, and the BYM2 standard deviation
from 0.13 to 0.40 against 0.12 to 0.41. For an areal field
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) offers
these two choices; the PC prior’s anchor is fixed at
$`P(\sigma > 3) = 0.01`$ on this path
([Priors](https://gillescolling.com/tulpa/articles/priors.md)).

## A second period

The 1979-84 counts give a second look at the same counties. Rebuild the
expected counts and the covariate from the later columns, keeping the
1974-78 mean for the centring so that $`x = 0`$ means the same share in
both periods, and refit the BYM2 model:

``` r

d79 <- st_drop_geometry(nc)[, c("FIPS", "SID79", "BIR79", "NWBIR79")]
d79$E <- d79$BIR79 * sum(d79$SID79) / sum(d79$BIR79)
d79$x <- 10 * (d79$NWBIR79 / d79$BIR79 - pnw_mean)
d79$county <- node_index(g, d79$FIPS)
fit_bym2_79 <- tulpa(SID79 ~ x + offset(log(E)) + spatial(county),
                     data = d79, family = "poisson",
                     spatial = list(type = "bym2", adjacency = W),
                     mode = "nested_laplace", control = list(n_threads = 2))
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/30 cells (3%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 15/15 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [outer placement] round 1/30 | 17 evals | |step| 0.391 | logpost -248.3238 | elapsed 0s | 0s/eval
#> [outer placement] round 2/30 | 33 evals | |step| 0.0894 | logpost -248.177 | elapsed 0s | 0s/eval
#> [outer placement] round 3/30 | 42 evals | Newton step 0.0407 sd | logpost -248.177 | elapsed 0s | 0s/eval
#> [outer placement] mode-find done | 42 evals | logpost -248.177 | elapsed 0s | 0s/eval
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/25 cells (4%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 24/24 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/10 cells (10%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 7/7 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 4/4 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/5 cells (20%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/14 cells (7%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 10/10 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 2/2 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/14 cells (7%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 9/9 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/14 cells (7%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 8/8 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/2 cells (50%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/14 cells (7%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 5/5 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
#> [nested-laplace-joint] preparing joint Hessian sparsity pattern
#> [nested-laplace-joint] 1/6 cells (17%) | elapsed 0s | ETA >=0s | 0.00s/cells
#> [nested-laplace-joint] 1/1 cells (100%) | elapsed 0s | ETA done | 0.00s/cells
round(exp(coef(summary(fit_bym2_79))["x", c(1, 3, 4)]), 3)
#>   estimate 2.5 % 97.5 %
#> x    1.071 1.003  1.143
```

The later period gives a weaker association: a relative risk of 1.07 per
10 percentage points, with an interval from 1.003 to 1.143. That
interval ends where the 1974-78 interval (1.142 to 1.299) begins, so the
two periods agree that the association is positive and differ on its
size.

## What the data can and cannot say

Across the counties of North Carolina in 1974-78, a higher share of
non-white births goes with a higher SIDS rate: a relative risk of about
1.21 per 10 percentage points in every model fitted here. Allowing
neighbouring counties to share unmeasured risk leaves that estimate
where it was and widens its interval by about half. The clustering of
the raw rates largely follows the covariate, which is itself clustered
on the map.

The estimate compares counties, and it cannot be carried over to
infants. The data record deaths per county, without the race of the
infants who died, so a county-level slope of this size is consistent
with many individual-level patterns, including ones in which the excess
deaths in high-share counties occur among white infants. Reading a
group-level association as an individual-level one is the ecological
fallacy. The non-white share may also stand for other county
characteristics the data do not contain, such as income or access to
care, so the slope describes an association between county rates and is
not a causal effect of the share.

One hundred counties set the precision of everything above. The BYM2
split between structured and independent county effects is left almost
entirely open ($`\rho`$ between 0.02 and 0.96), the predictive gain of
the spatial models is 5.0 to 6.1 against a standard error of about 3.9,
and the second period puts the association at 1.07 instead of 1.22. A
single county’s risk rests on its own few deaths plus what its
neighbours and covariate lend it; the exceedance map separates 18
counties above the state average and 26 below it with probability 0.95,
and leaves the remaining 56 undecided.

## See also

- [Spatial
  models](https://gillescolling.com/tulpa/articles/spatial-models.md):
  the ICAR and BYM2 fields on simulated data, with recovery checks
  against a known truth.
- [Model
  comparison](https://gillescolling.com/tulpa/articles/model-comparison.md):
  WAIC, PSIS-LOO and the evidence on tulpa fits.
- [Priors](https://gillescolling.com/tulpa/articles/priors.md): the
  default priors on every path, including the PC prior on a field’s
  scale.
- [`?adjacency`](https://gillescolling.com/tulpa/reference/adjacency.md),
  [`?check_adjacency`](https://gillescolling.com/tulpa/reference/check_adjacency.md),
  [`?node_index`](https://gillescolling.com/tulpa/reference/node_index.md):
  building and validating a neighbour graph.

## References

Cressie, N. and Chan, N. H. (1989). Spatial modelling of regional
variables. *Journal of the American Statistical Association*, 84,
393-401.

Cressie, N. and Read, T. R. C. (1985). Do sudden infant deaths come in
clusters? *Statistics and Decisions*, Supplement Issue 2, 333-349.
