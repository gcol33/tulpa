# Extract temporally-varying coefficients from a fitted model

Extract posterior distributions of temporally-varying coefficients
(TVCs) from a fitted tulpa model with TVC specification.

## Usage

``` r
tvc(object, terms = NULL, summary = FALSE, probs = c(0.025, 0.5, 0.975), ...)

# S3 method for class 'tulpa_fit'
tvc(object, terms = NULL, summary = FALSE, probs = c(0.025, 0.5, 0.975), ...)

# S3 method for class 'tulpa_tvc_posterior'
print(x, ...)

# S3 method for class 'tulpa_tvc_summary'
print(x, ...)

# S3 method for class 'tulpa_tvc_posterior'
summary(object, probs = c(0.025, 0.5, 0.975), ...)
```

## Arguments

- object:

  A `tulpa_fit` object fitted with `tvc` argument

- terms:

  Which TVC terms to extract. If NULL (default), extracts all.

- summary:

  Logical; if TRUE, return summary statistics instead of full posterior
  draws.

- probs:

  Quantiles to compute if `summary = TRUE`.

- ...:

  Ignored

- x:

  A `tulpa_tvc_posterior` or `tulpa_tvc_summary` object.

## Value

A `tulpa_tvc_posterior` object containing:

- `draws`: Array of posterior draws (draws x units x terms). A unit is
  one time point, or on a grouped fit (`temporal_tvc(group_var =)`) one
  (group, time point) pair, group-major.

- `time_levels`: Time point labels

- `groups`: The group of each unit (`NULL` on an ungrouped fit)

- `term_names`: Names of TVC terms

[`summary()`](https://rdrr.io/r/base/summary.html) on a
`tulpa_tvc_posterior` returns a `tulpa_tvc_summary` data frame with one
row per time point and term (per group, time point and term on a grouped
fit, with a `group` column), holding the posterior mean, SD and
requested quantiles of each temporally varying coefficient.

## See also

[`temporal_tvc()`](https://gillescolling.com/tulpa/reference/temporal_tvc.md),
[`plot.tulpa_tvc_posterior()`](https://gillescolling.com/tulpa/reference/plot.tulpa_tvc_posterior.md)

## Examples

``` r
# \donttest{
set.seed(160)
n_t <- 10L; reps <- 5L
walk <- cumsum(rnorm(n_t, 0, 0.35)); walk <- walk - mean(walk)
year <- rep(seq_len(n_t), each = reps)
df <- data.frame(year = year, x = rnorm(length(year)))
df$count <- rpois(nrow(df), exp(0.3 + (0.5 + walk[year]) * df$x))

# The slope on `x` walks in time; TVC is exact-mode only.
fit <- tulpa(
  count ~ x,
  data = df,
  family = "poisson",
  temporal = temporal_tvc("year", terms = ~ x - 1, structure = "rw1"),
  mode = "exact",
  control = list(n_iter = 200L, n_warmup = 100L, seed = 1L)
)

tvc_post <- tvc(fit)
summary(tvc_post)
#> Temporally varying coefficient posterior summary, 400 posterior draws
#>    time_idx time term        mean        sd        q2.5         q50     q97.5
#> 1         1    1    x -0.46617396 0.2975683 -1.12854724 -0.45059387 0.0786352
#> 2         2    2    x -0.42299665 0.3117855 -1.07515039 -0.42875761 0.1759966
#> 3         3    3    x -0.18315678 0.1659535 -0.49453944 -0.18148448 0.1349141
#> 4         4    4    x -0.09835676 0.2183017 -0.55557767 -0.09883167 0.3263736
#> 5         5    5    x  0.25037784 0.1873792 -0.09221245  0.24981366 0.6242601
#> 6         6    6    x  0.69992213 0.1820556  0.37870491  0.69948058 1.0475517
#> 7         7    7    x  0.37660522 0.2463506 -0.10971199  0.36375167 0.8903534
#> 8         8    8    x  0.17903550 0.2735941 -0.30483504  0.17008307 0.7731271
#> 9         9    9    x -0.10142569 0.2691407 -0.64344303 -0.07450160 0.4080010
#> 10       10   10    x -0.23383086 0.3440676 -0.98601564 -0.20633864 0.3909713
plot(tvc_post, "x")

# }
```
