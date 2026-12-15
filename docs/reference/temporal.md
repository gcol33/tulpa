# Extract temporal effects from a fitted model

Extract posterior distributions of temporal effects from a fitted tulpa
model with temporal specification.

## Usage

``` r
# S3 method for class 'tulpa_temporal_field_fit'
print(x, ...)

# S3 method for class 'tulpa_temporal_field'
print(x, ...)

temporal(
  object,
  component = "all",
  summary = FALSE,
  probs = c(0.025, 0.5, 0.975),
  ...
)

# S3 method for class 'tulpa_fit'
temporal(
  object,
  component = "all",
  summary = FALSE,
  probs = c(0.025, 0.5, 0.975),
  ...
)

# S3 method for class 'tulpa_temporal_posterior'
print(x, ...)

# S3 method for class 'tulpa_temporal_posterior'
summary(object, probs = c(0.025, 0.5, 0.975), ...)

# S3 method for class 'tulpa_temporal_summary'
print(x, ...)
```

## Arguments

- x:

  A `temporal()` field specification, the fit
  [`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md)
  returns for one, a `tulpa_temporal_posterior` or a
  `tulpa_temporal_summary`.

- ...:

  Ignored

- object:

  A `tulpa_fit` object fitted with `temporal` argument

- component:

  Which component to extract for multi-scale models: `"all"` (default),
  `"trend"`, `"seasonal"`, or `"short_term"`.

- summary:

  Logical; if TRUE, return summary statistics instead of full posterior
  draws.

- probs:

  Quantiles to compute if `summary = TRUE`.

## Value

A `tulpa_temporal_posterior` object

[`summary()`](https://rdrr.io/r/base/summary.html) on a
`tulpa_temporal_posterior` returns a `tulpa_temporal_summary` data frame
with one row per time point (per component for multi-scale fits, per
group for grouped fields), holding the posterior mean, SD and requested
quantiles of the temporal effect.

## Details

`temporal()` is overloaded. Given a fitted model it is the accessor
described here. Given a one-sided formula (or a named `formula =` /
`structure =` argument) it is instead the inline varying-coefficient
field constructor used in a
[`tulpa()`](https://gillescolling.com/tulpa/reference/tulpa.md) model
formula, the temporal mirror of
[`spatial()`](https://gillescolling.com/tulpa/reference/spatial.md):
`temporal(formula = ~ 1 + x || time, structure = "rw1")` declares a
smooth temporal level (the intercept column) plus a temporally varying
slope on each covariate column. `structure` is one of `"rw1"` (default),
`"rw2"`, or `"ar1"`; only the double bar `||` (independent fields) is
supported.

On a sampler fit the posterior is the field's own draws. On a
nested-Laplace fit it is the Gaussian mixture the outer grid defines:
each hyperparameter cell contributes its conditional mode and marginal
variance, weighted by the cell's posterior weight, and
[`summary()`](https://rdrr.io/r/base/summary.html) reports that
mixture's exact mean, SD and quantiles. The `draws` of such a fit are
sampled from the same mixture, each from its cell's joint Gaussian, so
they carry the correlation between time points as well as each point's
marginal, and a quantity derived from them (a trend, a difference
between two times) has the right spread. A field so large that its
per-cell covariance was not retained (more than 4 million values over
the grid) is drawn with independent time points within each cell
instead. The `time` column of the summary holds the time values the
field was fitted on.

## See also

[`temporal_multiscale()`](https://gillescolling.com/tulpa/reference/temporal_multiscale.md),
[`temporal_rw1()`](https://gillescolling.com/tulpa/reference/temporal_rw1.md)

## Examples

``` r
# \donttest{
set.seed(131)
df <- data.frame(year = 1:40, x = rnorm(40))
df$count <- rpois(40, exp(1 + 0.2 * df$x))

fit <- tulpa(
  count ~ x,
  data = df,
  family = "poisson",
  temporal = temporal_multiscale("year", trend = "rw2", seasonal = 12),
  mode = "exact",
  control = list(n_iter = 200L, n_warmup = 100L, seed = 1L)
)
#> Warning: tulpa(): the 'hmc' chain has not converged -- log_sigma2_seasonal: Rhat 1.27, bulk-ESS 12; log_sigma2_short: Rhat 1.22, bulk-ESS 15; log_sigma2_trend: Rhat 1.07, bulk-ESS 51. Its estimates and intervals are not yet the posterior. Run longer (control$n_iter / control$warmup); see check_diagnostics().

# Extract all temporal effects
temp_post <- temporal(fit)
summary(temp_post)
#> Temporal effect posterior summary, 400 posterior draws
#>                component time_idx time          mean         sd       q2.5
#> trend.1            trend        1    1  1.877463e-02 0.24740330 -0.5032472
#> trend.2            trend        2    2  2.105939e-02 0.22052042 -0.4220235
#> trend.3            trend        3    3  2.236157e-02 0.19602368 -0.3622209
#> trend.4            trend        4    4  2.184151e-02 0.17410205 -0.3310849
#> trend.5            trend        5    5  2.313829e-02 0.15688485 -0.2868813
#> trend.6            trend        6    6  2.280767e-02 0.14375257 -0.2648734
#> trend.7            trend        7    7  2.177774e-02 0.13318389 -0.2448999
#> trend.8            trend        8    8  2.123117e-02 0.12664069 -0.2250029
#> trend.9            trend        9    9  2.038584e-02 0.12037855 -0.2225823
#> trend.10           trend       10   10  1.750740e-02 0.11425997 -0.2060407
#> trend.11           trend       11   11  1.401012e-02 0.10783450 -0.1998530
#> trend.12           trend       12   12  9.587233e-03 0.10317116 -0.2004854
#> trend.13           trend       13   13  5.124975e-03 0.09978233 -0.2070714
#> trend.14           trend       14   14  3.753295e-03 0.09521816 -0.2073914
#> trend.15           trend       15   15  2.669786e-03 0.09139955 -0.2072593
#> trend.16           trend       16   16  1.974428e-03 0.08795619 -0.1918310
#> trend.17           trend       17   17  2.062128e-03 0.08593532 -0.1967819
#> trend.18           trend       18   18  2.154161e-03 0.08617242 -0.1820147
#> trend.19           trend       19   19 -8.939864e-05 0.08733699 -0.1992236
#> trend.20           trend       20   20 -3.282631e-03 0.08861977 -0.2007934
#> trend.21           trend       21   21 -6.521552e-03 0.08929342 -0.1919549
#> trend.22           trend       22   22 -1.002793e-02 0.09231863 -0.2027355
#> trend.23           trend       23   23 -1.265932e-02 0.09690952 -0.2158108
#> trend.24           trend       24   24 -1.280068e-02 0.09989425 -0.2225214
#> trend.25           trend       25   25 -1.144512e-02 0.10172326 -0.2167387
#> trend.26           trend       26   26 -8.550786e-03 0.10352394 -0.2278235
#> trend.27           trend       27   27 -6.124275e-03 0.10478931 -0.2062413
#> trend.28           trend       28   28 -5.953976e-03 0.10698848 -0.1969921
#> trend.29           trend       29   29 -5.204769e-03 0.11015991 -0.1982161
#> trend.30           trend       30   30 -5.053511e-03 0.11489007 -0.2206742
#> trend.31           trend       31   31 -5.450721e-03 0.12015264 -0.2434460
#> trend.32           trend       32   32 -6.915839e-03 0.12443144 -0.2481828
#> trend.33           trend       33   33 -8.615840e-03 0.13037925 -0.2536991
#> trend.34           trend       34   34 -1.112911e-02 0.13559422 -0.2666083
#> trend.35           trend       35   35 -1.314590e-02 0.14154192 -0.2727788
#> trend.36           trend       36   36 -1.722912e-02 0.15048908 -0.2917911
#> trend.37           trend       37   37 -2.060529e-02 0.16508543 -0.3082883
#> trend.38           trend       38   38 -2.349033e-02 0.18424179 -0.3593760
#> trend.39           trend       39   39 -2.702346e-02 0.20925878 -0.4709276
#> trend.40           trend       40   40 -3.090179e-02 0.23944648 -0.5072735
#> seasonal.1      seasonal        1    1 -5.540606e-02 0.10305373 -0.3118586
#> seasonal.2      seasonal        2    2 -9.581011e-03 0.09841089 -0.2249440
#> seasonal.3      seasonal        3    3 -3.141372e-03 0.08605871 -0.2010109
#> seasonal.4      seasonal        4    4 -1.470061e-02 0.09151534 -0.2491598
#> seasonal.5      seasonal        5    5 -1.821867e-03 0.09402983 -0.2628415
#> seasonal.6      seasonal        6    6  2.062104e-02 0.08619526 -0.1446591
#> seasonal.7      seasonal        7    7  4.116277e-02 0.10040028 -0.1121233
#> seasonal.8      seasonal        8    8  3.129702e-02 0.09765803 -0.1487668
#> seasonal.9      seasonal        9    9  3.668162e-02 0.10568548 -0.1472400
#> seasonal.10     seasonal       10   10  1.756586e-02 0.09347735 -0.1412373
#> seasonal.11     seasonal       11   11 -1.963577e-02 0.09733696 -0.2561927
#> seasonal.12     seasonal       12   12 -4.304161e-02 0.10985602 -0.3742128
#> short_term.1  short_term        1    1 -1.240248e-02 0.14487439 -0.3339977
#> short_term.2  short_term        2    2 -3.765143e-03 0.15877204 -0.3465936
#> short_term.3  short_term        3    3 -8.958404e-03 0.13925584 -0.3720727
#> short_term.4  short_term        4    4 -1.062623e-02 0.13508888 -0.3597068
#> short_term.5  short_term        5    5 -1.124388e-02 0.12299852 -0.2748093
#> short_term.6  short_term        6    6  2.021220e-02 0.11561776 -0.1983378
#> short_term.7  short_term        7    7  8.710850e-03 0.12226333 -0.2618359
#> short_term.8  short_term        8    8 -7.361279e-03 0.13079704 -0.3347098
#> short_term.9  short_term        9    9 -4.579769e-03 0.12725720 -0.2531336
#> short_term.10 short_term       10   10  2.770898e-02 0.11699695 -0.1724457
#> short_term.11 short_term       11   11  7.042362e-03 0.15049602 -0.3111850
#> short_term.12 short_term       12   12  2.111798e-02 0.11810558 -0.2054047
#> short_term.13 short_term       13   13 -3.593225e-02 0.11602878 -0.3045879
#> short_term.14 short_term       14   14 -1.155262e-02 0.14370728 -0.3846033
#> short_term.15 short_term       15   15  1.447417e-02 0.13175816 -0.2189514
#> short_term.16 short_term       16   16 -2.048136e-02 0.13500979 -0.3787977
#> short_term.17 short_term       17   17  9.484070e-03 0.12953998 -0.2151822
#> short_term.18 short_term       18   18  1.102413e-03 0.12202503 -0.2799251
#> short_term.19 short_term       19   19  5.668885e-03 0.12399280 -0.2672284
#> short_term.20 short_term       20   20  2.246908e-02 0.13699795 -0.2041862
#> short_term.21 short_term       21   21  3.833476e-02 0.15153843 -0.2292287
#> short_term.22 short_term       22   22 -1.902335e-02 0.14353376 -0.3831910
#> short_term.23 short_term       23   23 -6.572293e-02 0.15681683 -0.4554802
#> short_term.24 short_term       24   24 -2.589865e-02 0.13539834 -0.3960842
#> short_term.25 short_term       25   25 -1.434944e-02 0.11026780 -0.2904965
#> short_term.26 short_term       26   26 -1.435219e-02 0.14362520 -0.3306691
#> short_term.27 short_term       27   27  3.444673e-02 0.13091355 -0.1683086
#> short_term.28 short_term       28   28 -1.231268e-02 0.13098675 -0.3110633
#> short_term.29 short_term       29   29 -3.192554e-03 0.12136174 -0.2702121
#> short_term.30 short_term       30   30 -1.872104e-02 0.12295855 -0.3368347
#> short_term.31 short_term       31   31  1.602259e-02 0.13435168 -0.2822148
#> short_term.32 short_term       32   32 -8.204063e-03 0.13845907 -0.3655161
#> short_term.33 short_term       33   33 -4.722645e-03 0.12849692 -0.3236940
#> short_term.34 short_term       34   34  1.421697e-02 0.11911160 -0.2266251
#> short_term.35 short_term       35   35  6.307653e-03 0.13758622 -0.2654572
#> short_term.36 short_term       36   36 -2.831719e-02 0.13826926 -0.3548124
#> short_term.37 short_term       37   37 -4.067775e-03 0.12963710 -0.2663131
#> short_term.38 short_term       38   38  3.069533e-02 0.13489734 -0.2392368
#> short_term.39 short_term       39   39 -2.923347e-02 0.12686136 -0.3581866
#> short_term.40 short_term       40   40 -6.883432e-03 0.12943549 -0.3281132
#>                         q50      q97.5
#> trend.1        3.592287e-02 0.48046972
#> trend.2        3.982460e-02 0.43860598
#> trend.3        4.188352e-02 0.37920062
#> trend.4        4.093010e-02 0.33880882
#> trend.5        3.329278e-02 0.31092468
#> trend.6        2.945320e-02 0.28779026
#> trend.7        3.066881e-02 0.26687020
#> trend.8        2.846570e-02 0.25491575
#> trend.9        3.463784e-02 0.25208519
#> trend.10       2.346525e-02 0.23098617
#> trend.11       2.560396e-02 0.20892326
#> trend.12       1.776362e-02 0.19253870
#> trend.13       1.431577e-02 0.16991001
#> trend.14       1.288469e-02 0.16983295
#> trend.15       8.554473e-03 0.16548260
#> trend.16       5.486096e-03 0.17588807
#> trend.17       4.419206e-03 0.16911051
#> trend.18       4.322061e-03 0.18118260
#> trend.19       4.290549e-03 0.16933019
#> trend.20      -1.055687e-03 0.17745397
#> trend.21      -4.690882e-03 0.17261062
#> trend.22      -5.302206e-03 0.16912266
#> trend.23      -5.884787e-03 0.17836869
#> trend.24      -6.478555e-03 0.18409292
#> trend.25      -8.085480e-03 0.16984329
#> trend.26      -1.031367e-02 0.19054933
#> trend.27      -9.389740e-03 0.21084110
#> trend.28      -6.496514e-03 0.22991113
#> trend.29      -6.971366e-03 0.24301807
#> trend.30      -5.590984e-03 0.25089342
#> trend.31      -9.933891e-03 0.24498778
#> trend.32      -1.468802e-02 0.24524271
#> trend.33      -1.647511e-02 0.25135542
#> trend.34      -1.928062e-02 0.26994590
#> trend.35      -2.536202e-02 0.26429739
#> trend.36      -2.417751e-02 0.28203447
#> trend.37      -2.196476e-02 0.30043744
#> trend.38      -2.272101e-02 0.33143388
#> trend.39      -2.621843e-02 0.33632129
#> trend.40      -1.823733e-02 0.42983460
#> seasonal.1    -2.375629e-02 0.07441545
#> seasonal.2    -2.611642e-03 0.19445605
#> seasonal.3    -5.637992e-04 0.16579032
#> seasonal.4    -1.872234e-03 0.15091762
#> seasonal.5     2.971754e-04 0.19068387
#> seasonal.6     4.741174e-03 0.22051437
#> seasonal.7     9.201638e-03 0.30531349
#> seasonal.8     7.041981e-03 0.28538889
#> seasonal.9     6.881518e-03 0.33678844
#> seasonal.10    2.954286e-03 0.24648629
#> seasonal.11   -3.727298e-03 0.16382677
#> seasonal.12   -1.576000e-02 0.13105603
#> short_term.1  -1.533913e-03 0.25882106
#> short_term.2   2.828673e-03 0.26027934
#> short_term.3   2.000343e-04 0.28065764
#> short_term.4  -1.368041e-03 0.28208364
#> short_term.5  -2.624563e-03 0.23033747
#> short_term.6   4.939182e-03 0.31037879
#> short_term.7   2.347799e-03 0.28904330
#> short_term.8  -5.243429e-04 0.26396793
#> short_term.9   1.086645e-03 0.23657594
#> short_term.10  9.669998e-03 0.30908041
#> short_term.11  6.881810e-04 0.32239797
#> short_term.12  4.685229e-03 0.27270566
#> short_term.13 -1.367734e-02 0.16666591
#> short_term.14  7.388358e-04 0.26889575
#> short_term.15  4.271628e-03 0.28331538
#> short_term.16 -1.527275e-03 0.21098915
#> short_term.17  7.508615e-05 0.27643843
#> short_term.18  1.506848e-03 0.23568228
#> short_term.19  3.188952e-04 0.28499131
#> short_term.20  6.444819e-03 0.31025991
#> short_term.21  8.607939e-03 0.49421517
#> short_term.22 -4.173970e-04 0.23348261
#> short_term.23 -2.059506e-02 0.13089523
#> short_term.24 -5.484505e-03 0.21560194
#> short_term.25 -5.360501e-03 0.23976881
#> short_term.26 -2.210948e-03 0.32938839
#> short_term.27  1.075557e-02 0.36168138
#> short_term.28 -2.660977e-03 0.30809124
#> short_term.29  5.700900e-04 0.24732211
#> short_term.30 -1.889895e-03 0.20984224
#> short_term.31  2.631894e-03 0.32263329
#> short_term.32 -3.030136e-03 0.32825243
#> short_term.33 -1.356445e-03 0.26614775
#> short_term.34  1.395181e-03 0.31135318
#> short_term.35  5.251525e-05 0.33998103
#> short_term.36 -7.653764e-03 0.22583002
#> short_term.37 -1.083017e-03 0.24527650
#> short_term.38  4.972327e-03 0.37496699
#> short_term.39 -1.141300e-02 0.21065941
#> short_term.40 -3.320312e-03 0.27530881
# }
```
