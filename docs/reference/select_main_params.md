# Select the "main" model parameters for diagnostic display

Drops per-element latent-field entries so plots and summaries focus on
scalar coefficients and hyperparameters rather than thousands of latent
values. An element is a name ending in a bracketed numeric index
(`u[12]`, `w[3,2]`) or in a sampler's per-group random-effect label
(`re[t1.g3]`, `re[t2.g3.c1]`: term, group and, with slopes,
coefficient). A hyperparameter indexed by term or coefficient alone
(`log_sigma_re[t1.c2]`, `L_re[t1.1]`) is kept.

## Usage

``` r
select_main_params(param_names)
```

## Arguments

- param_names:

  Character vector of parameter names.

## Value

The subset of `param_names` that are not per-element entries (or the
full vector if that would be empty).

## Examples

``` r
select_main_params(c("beta[1]", "beta[2]", "log_sigma_re", "re[1]", "re[2]"))
#> [1] "log_sigma_re"
select_main_params(c("x", "log_sigma_re[t1.c1]", "re[t1.g1.c1]", "re[t1.g2.c1]"))
#> [1] "x"                   "log_sigma_re[t1.c1]"
```
