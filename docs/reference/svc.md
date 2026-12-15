# Extract spatially-varying coefficients from a fitted model

Extract posterior distributions of spatially-varying coefficients (SVCs)
from a fitted tulpa model with SVC specification.

## Usage

``` r
svc(object, terms = NULL, summary = FALSE, probs = c(0.025, 0.5, 0.975), ...)

# S3 method for class 'tulpa_fit'
svc(object, terms = NULL, summary = FALSE, probs = c(0.025, 0.5, 0.975), ...)

# S3 method for class 'tulpa_svc_posterior'
summary(object, probs = c(0.025, 0.5, 0.975), ...)

# S3 method for class 'tulpa_svc_posterior'
print(x, ...)

# S3 method for class 'tulpa_svc_summary'
print(x, ...)
```

## Arguments

- object:

  A `tulpa_fit` object fitted with `svc` argument

- terms:

  Which SVC terms to extract. If NULL (default), extracts all.

- summary:

  Logical; if TRUE, return summary statistics instead of full posterior
  draws.

- probs:

  Quantiles to compute if `summary = TRUE`.

- ...:

  Ignored

- x:

  A `tulpa_svc_posterior` or `tulpa_svc_summary` object.

## Value

A `tulpa_svc_posterior` object containing:

- `draws`: Array of posterior draws (draws x observations x terms).
  Observations at the same coordinates share a coefficient draw.

- `coords`: Coordinate matrix

- `term_names`: Names of SVC terms

[`summary()`](https://rdrr.io/r/base/summary.html) on a
`tulpa_svc_posterior` returns a `tulpa_svc_summary` data frame with one
row per observation and term, holding the observation index, term name,
coordinates, and the posterior mean, SD and requested quantiles of each
spatially varying coefficient.

## See also

[`spatial_svc()`](https://gillescolling.com/tulpa/reference/spatial_svc.md),
[`plot.tulpa_svc_posterior()`](https://gillescolling.com/tulpa/reference/plot.tulpa_svc_posterior.md)

## Examples

``` r
# \donttest{
set.seed(303)
n <- 25L
df <- data.frame(lon = runif(n), lat = runif(n), x = rnorm(n))
bsurf <- 0.9 * sin(2.8 * df$lon) + 0.7 * cos(2.2 * df$lat)
df$count <- rpois(n, exp(0.2 + (0.8 + bsurf) * df$x))

# The varying slope on `x` is a spatial field; SVC is exact-mode only.
fit <- tulpa(
  count ~ x,
  data = df,
  family = "poisson",
  spatial = spatial_svc(~ lon + lat, terms = ~ x - 1, nn = 5L),
  mode = "exact",
  control = list(n_iter = 80L, n_warmup = 40L, seed = 1L)
)

svc_post <- svc(fit)
summary(svc_post)
#> Spatially varying coefficient posterior summary, 160 posterior draws
#>    obs term    coord_1    coord_2        mean        sd       q2.5          q50
#> 1    1    x 0.30961600 0.61092037 -0.20927465 0.2900424 -0.8122567 -0.211300679
#> 2    2    x 0.83457367 0.80210956  0.02176615 0.3712201 -0.6055061 -0.002982665
#> 3    3    x 0.60981555 0.11600718  0.22840641 0.2674312 -0.3269452  0.247343503
#> 4    4    x 0.73997696 0.23340995  0.37872971 0.1325005  0.1222752  0.364922535
#> 5    5    x 0.64968413 0.36752677  0.17026293 0.2346380 -0.3240405  0.169352577
#> 6    6    x 0.98059526 0.16249526  0.12865502 0.3952739 -0.6850182  0.128336409
#> 7    7    x 0.52733891 0.04603014  0.14163324 0.3132452 -0.4779394  0.127360915
#> 8    8    x 0.46789913 0.78060351 -0.18553214 0.3604644 -0.8524330 -0.190351373
#> 9    9    x 0.28156115 0.27811056 -0.18146093 0.2478776 -0.7722699 -0.135505018
#> 10  10    x 0.27876133 0.31064937 -0.13351809 0.2898849 -0.7608107 -0.088450825
#> 11  11    x 0.90555893 0.27413493  0.22474557 0.2482153 -0.3402747  0.218475559
#> 12  12    x 0.87261579 0.32569479  0.26839625 0.2297167 -0.1607890  0.275640158
#> 13  13    x 0.10369257 0.46935352 -0.28806956 0.3029155 -0.9665842 -0.251348574
#> 14  14    x 0.03638615 0.71076074 -0.31158096 0.3147308 -0.9429768 -0.287440025
#> 15  15    x 0.23365584 0.82966674 -0.38245338 0.2240280 -0.8853044 -0.385422522
#> 16  16    x 0.21302249 0.71354593 -0.39364184 0.1698172 -0.6836908 -0.388689535
#> 17  17    x 0.40852481 0.34971824  0.06295102 0.3101011 -0.5473452  0.065267500
#> 18  18    x 0.23366216 0.63985821 -0.22417058 0.2576627 -0.6390551 -0.251708928
#> 19  19    x 0.72840439 0.51725032  0.12809879 0.3353992 -0.5155517  0.131314712
#> 20  20    x 0.65473955 0.16251311  0.24030027 0.3076691 -0.4953799  0.251395904
#> 21  21    x 0.84652193 0.77875231  0.04847312 0.3691650 -0.7027815  0.054396511
#> 22  22    x 0.65537863 0.24884834  0.27132808 0.2511997 -0.2660917  0.291438421
#> 23  23    x 0.82734509 0.18598061  0.24160994 0.3107437 -0.3603995  0.237690250
#> 24  24    x 0.24047672 0.78207493 -0.44861674 0.1597233 -0.7860790 -0.435614181
#> 25  25    x 0.82767551 0.38519677  0.20296238 0.2645584 -0.5277696  0.205554852
#>          q97.5
#> 1   0.35096328
#> 2   0.80125800
#> 3   0.79184863
#> 4   0.64206588
#> 5   0.60511760
#> 6   0.89897058
#> 7   0.77667953
#> 8   0.43594814
#> 9   0.19914972
#> 10  0.32430439
#> 11  0.70722959
#> 12  0.69157412
#> 13  0.34426326
#> 14  0.27537359
#> 15  0.02408825
#> 16 -0.06586409
#> 17  0.69626645
#> 18  0.37530012
#> 19  0.77289218
#> 20  0.76884746
#> 21  0.88889058
#> 22  0.72087158
#> 23  0.90747940
#> 24 -0.17684762
#> 25  0.60760131
# }
```
