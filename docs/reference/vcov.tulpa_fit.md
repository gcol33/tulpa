# Variance-covariance matrix of the fixed effects

Variance-covariance matrix of the fixed effects

## Usage

``` r
# S3 method for class 'tulpa_fit'
vcov(object, ...)
```

## Arguments

- object:

  A `tulpa_fit` object.

- ...:

  Ignored.

## Value

Fixed-effect variance-covariance matrix (empirical for sampler tiers,
`H_beta^-1` for the Laplace tier, the stated covariance on a fit whose
reported posterior is a closed-form Gaussian). On a fit whose draws were
sampled from a mixture it carries, the variances are that mixture's
exact ones, as in [`summary()`](https://rdrr.io/r/base/summary.html),
and the correlations are the draws'.
