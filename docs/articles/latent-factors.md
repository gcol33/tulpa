# Latent factors

This article fits counts of eight species at the same 120 sites with two
latent site factors: unmeasured site properties that every species
responds to, each species with its own loadings. The data are in long
format, one row per site and species, and the factors enter through the
`factors =` argument of
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md).
Installation is covered in [Get
started](https://gillescolling.com/tulpa/articles/tulpa.md).

``` r

library(tulpa)
```

## The model

Index the species by $`k = 1, \ldots, K`$, the sites by
$`s = 1, \ldots, S`$ and the factors by $`f = 1, \ldots, F`$. Let
$`y_{ks}`$ denote the count of species $`k`$ at site $`s`$ and $`x_s`$ a
measured site covariate. Each species has its own intercept and slope,
and reads the site scores $`u_{sf}`$ through its own loadings
$`\lambda_{kf}`$:

``` math
y_{ks} \sim \mathrm{Poisson}(\mu_{ks}), \qquad
\log \mu_{ks} = \beta_{k0} + \beta_{k1} x_s + \sum_{f} \lambda_{kf} u_{sf},
\qquad u_{sf} \sim \mathcal{N}(0, 1).
```

The sum $`\sum_f \lambda_{kf} u_{sf}`$ is unchanged by three moves:
multiplying the scores by $`c`$ and dividing the loadings by $`c`$,
flipping the sign of both, and, with two or more factors, rotating the
scores against the loadings. The unit variance of the scores fixes the
first. The other two are fixed by the loading matrix
$`\Lambda = (\lambda_{kf})`$ being lower-triangular with a nonnegative
diagonal. Factor $`f`$ has zero loadings on species
$`1, \ldots, f - 1`$. For each posterior draw, a negative diagonal entry
changes the sign of the entire loading column and the matching site
scores. Their products stay the same. A shift of every score by $`a`$
moves species $`k`$ by $`a \lambda_{kf}`$, which its intercept absorbs.

The factors add the covariance $`\Lambda \Lambda^\top`$ between the
linear predictors of the species at one site: the residual covariance
left after the covariate. A rotation of the factors leaves
$`\Lambda \Lambda^\top`$ unchanged, so it is the quantity that does not
depend on which species anchor the factors.

The loadings carry the prior $`\mathcal{N}(0, \sigma_\lambda^2)`$,
folded onto the positive half-line on the diagonal, with
$`\sigma_\lambda = 1`$ unless `prior_normal(0, sd)` says otherwise. The
fit is a joint nested Laplace with one response arm per species. Each
joint draw contains the regression coefficients, loadings and site
scores.

## Simulating data

The community has $`K = 8`$ species at $`S = 120`$ sites and two
factors. Species 1 does not load on factor 2, so the true loading matrix
is itself lower-triangular here; the comparison below reads
$`\Lambda \Lambda^\top`$, which would not need that.

``` r

set.seed(4)
S <- 120L; K <- 8L
Lam <- cbind(c(0.9, 0.7, -0.6, 0.4, 0.3, 0.0, -0.8, 0.5),
             c(0.0, 0.8, 0.5, -0.6, 0.6, 0.4, 0.2, -0.3))
U  <- cbind(rnorm(S), rnorm(S))
b0 <- c(1, 0.5, 1.2, 0.2, 0.8, 1.5, 0.3, 0.6)
b1 <- c(0.3, -0.2, 0.5, 0, 0.4, -0.3, 0.2, 0.1)
x  <- rnorm(S)
```

``` r

d <- expand.grid(site = factor(seq_len(S)),
                 species = factor(paste0("sp", seq_len(K))))
k <- as.integer(d$species); s <- as.integer(d$site)
d$x <- x[s]
d$y <- rpois(nrow(d), exp(b0[k] + b1[k] * d$x + rowSums(Lam[k, ] * U[s, ])))
head(d, 3)
#>   site species           x y
#> 1    1     sp1 -0.98394416 4
#> 2    2     sp1 -0.02270056 2
#> 3    3     sp1 -0.88455021 7
```

## Fitting

[`latent_factor()`](https://gillescolling.com/tulpa/reference/latent_factor.md)
names the two columns that give the data its shape: the unit carrying
the scores and the response level each row belongs to.

``` r

spec <- latent_factor(n_factors = 2, unit = "site", response = "species")
spec
#> Latent factor specification
#> ===========================
#> 
#> Number of factors: 2 
#> Unit column: site 
#> Response column: species 
#> Shared: Yes (loads on all processes) 
#> Constraint: none (proper score prior) 
#> 
#> Loading prior:
#>   the fitter's default
```

``` r

fit <- tulpa(y ~ x, data = d, family = "poisson", factors = spec)
fit
#> tulpa fit: latent-factor model (2 factors over 120 units, 8 response levels)
#>   N = 960  family = poisson  fixed effects = 16 
#> 
#> Loadings (posterior mean):
#>     factor1 factor2
#> sp1   0.830   0.000
#> sp2   0.776   0.984
#> sp3  -0.547   0.513
#> sp4   0.332  -0.676
#> sp5   0.452   0.612
#> sp6  -0.002   0.447
#> sp7  -0.688   0.178
#> sp8   0.514  -0.377
#> 
#> Fixed effects (posterior mean):
#> sp1:(Intercept)           sp1:x sp2:(Intercept)           sp2:x sp3:(Intercept) 
#>          0.9556          0.2659          0.2479         -0.0627          0.9496 
#>           sp3:x sp4:(Intercept)           sp4:x sp5:(Intercept)           sp5:x 
#>          0.5339          0.1562          0.0945          0.7347          0.2881 
#> sp6:(Intercept)           sp6:x sp7:(Intercept)           sp7:x sp8:(Intercept) 
#>          1.4338         -0.3075          0.2259          0.1236          0.5823 
#>           sp8:x 
#>          0.0003
```

The order of the levels of `species` decides which species anchor the
factors: `sp1` for factor 1 and `sp2` for factor 2. Put first a species
that is common and clearly responds to the factors; reorder with
`factor(..., levels = )` otherwise.

The coefficients of every species, with intervals, come from
[`summary()`](https://rdrr.io/r/base/summary.html):

``` r

head(coef(summary(fit)), 4)
#>                    estimate  std.error       2.5 %    97.5 %
#> sp1:(Intercept)  0.95560980 0.10082585  0.76116815 1.1468943
#> sp1:x            0.26587307 0.09875076  0.06425102 0.4700244
#> sp2:(Intercept)  0.24793789 0.14270699 -0.03010844 0.5107385
#> sp2:x           -0.06266241 0.14088700 -0.35645849 0.2142454
```

## Loadings and the covariance between species

`fit$loadings` holds the posterior mean of $`\Lambda`$ (also returned by
`loadings(fit)`), and `fit$loadings_draws` its draws:

``` r

round(cbind(fit$loadings, true1 = Lam[, 1], true2 = Lam[, 2]), 2)
#>     factor1 factor2 true1 true2
#> sp1    0.83    0.00   0.9   0.0
#> sp2    0.78    0.98   0.7   0.8
#> sp3   -0.55    0.51  -0.6   0.5
#> sp4    0.33   -0.68   0.4  -0.6
#> sp5    0.45    0.61   0.3   0.6
#> sp6    0.00    0.45   0.0   0.4
#> sp7   -0.69    0.18  -0.8   0.2
#> sp8    0.51   -0.38   0.5  -0.3
```

`fit$factor_cov` is the posterior mean of $`\Lambda \Lambda^\top`$,
formed draw by draw so that it carries the uncertainty of the loadings:

``` r

low <- lower.tri(diag(K), diag = TRUE)
C_true <- tcrossprod(Lam)
draws_C <- apply(fit$loadings_draws, 1, function(L) tcrossprod(L)[low])
q_C <- apply(draws_C, 1, quantile, c(0.025, 0.975))
c(relative_error = norm(fit$factor_cov - C_true, "F") / norm(C_true, "F"),
  covered = mean(q_C[1, ] <= C_true[low] & C_true[low] <= q_C[2, ]))
#> relative_error        covered 
#>      0.2644112      1.0000000
```

``` r

plot(C_true[low], fit$factor_cov[low], pch = 19, ylim = range(q_C),
     xlab = "true covariance", ylab = "estimated covariance")
segments(C_true[low], q_C[1, ], C_true[low], q_C[2, ], col = "grey60")
abline(0, 1, lty = 2)
```

![Estimated covariance between species from the two factors, with 95
percent intervals, against the true covariance for the 36 species pairs
and variances, with the identity
line](latent-factors_files/figure-html/omega-plot-1.png)

The printed `relative_error` is the Frobenius norm of the error against
that of the truth, and `covered` the share of the 36 entries whose 95%
interval contains the true value.

## Site scores

[`latent_factors()`](https://gillescolling.com/tulpa/reference/latent_factors.md)
summarises the scores of each site on each factor, from their posterior
given the data:

``` r

sc <- latent_factors(fit)
head(sc, 3)
#>   unit observation factor       mean        sd       q2.5        q50      q97.5
#> 1    1           1      1  0.4104473 0.4306144 -0.4373726  0.3976507  1.2247546
#> 2    2           2      1 -1.0772723 0.4603207 -1.9475087 -1.0792275 -0.1554732
#> 3    3           3      1  0.9399131 0.3595368  0.2761785  0.9442591  1.6603348
```

``` r

u1 <- sc[sc$factor == 1, "mean"]
plot(U[, 1], u1, pch = 19, xlab = "true score, factor 1",
     ylab = "estimated score")
abline(0, 1, lty = 2)
```

![Posterior mean scores of the 120 sites on factor 1 against the true
scores, with the identity
line](latent-factors_files/figure-html/score-plot-1.png)

``` r

cor(U[, 1], u1)
#> [1] 0.9417316
```

Factor 1 is anchored by species 1, whose true loading on factor 2 is
zero, so its scores compare directly with the simulated ones. Factor 2’s
scores are a rotation of the simulated second column whenever the true
loading matrix is not lower-triangular; compare $`\Lambda \Lambda^\top`$
in that case.

## Fitted values and prediction

[`fitted()`](https://rdrr.io/r/stats/fitted.values.html) evaluates the
response mean at the joint posterior centre. At the training rows,
[`predict()`](https://rdrr.io/r/stats/predict.html) averages the linear
predictor over paired draws of coefficients, loadings and site scores.
At new covariate values it uses the fixed effects for the species named
in `newdata`.

``` r

head(cbind(y = d$y, fitted = fitted(fit)), 3)
#>      y   fitted
#> [1,] 4 2.806783
#> [2,] 2 1.059910
#> [3,] 7 4.566956
nd <- data.frame(species = c("sp1", "sp2"), x = 0)
predict(fit, newdata = nd, type = "response")
#> [1] 2.600256 1.281380
```

## Practical guidance

- **Compare $`\Lambda \Lambda^\top`$, not loadings, across fits.** The
  loadings depend on which species anchor the factors; the covariance
  does not.
- **Order the anchors.** Factor $`f`$ is anchored by the $`f`$-th level
  of the response column: choose species that respond to the factors and
  are not rare.
- **At most $`K`$ factors.** Factor $`f`$ does not load on the first
  $`f - 1`$ species, so the fit refuses more factors than species.
- **Lower-level door.** The same model is a list of `"lf"` blocks in the
  `prior` of
  [`tulpa_nested_laplace_joint()`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md),
  one block per factor, for arms that are not rows of one long table.

## See also

- [Joint
  models](https://gillescolling.com/tulpa/articles/joint-models.md): two
  response arms sharing one spatial field through a copy scale.
- [`?latent_factor`](https://gillescolling.com/tulpa/reference/latent_factor.md),
  [`?latent_factors`](https://gillescolling.com/tulpa/reference/latent_factors.md)
  and the `factors` argument of
  [`?tulpa`](https://gillescolling.com/tulpa/reference/tulpa.md).
- [`?tulpa_nested_laplace_joint`](https://gillescolling.com/tulpa/reference/tulpa_nested_laplace_joint.md):
  the arm specification and the list-of-blocks `prior`, including the
  `"lf"` block.
