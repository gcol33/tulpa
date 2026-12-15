# Parse a mixed-model formula

Decomposes a formula into fixed effects and random effects by walking
the formula's abstract syntax tree. This is structural recursion with
pattern matching on bar terms – no string manipulation.

## Usage

``` r
tulpa_parse_formula(formula, data = NULL)

# S3 method for class 'tulpa_parsed_formula'
print(x, ...)
```

## Arguments

- formula:

  A formula object (e.g., `y ~ x + (1 | group)`)

- data:

  Optional data frame. When supplied, a `.` among the fixed effects is
  expanded to every column of `data` except the ones the formula gives
  another role: the response, the grouping factors of random-effect
  terms, and the columns named inside `s()`,
  [`spatial()`](https://gillescolling.com/tulpa/reference/spatial.md),
  [`temporal()`](https://gillescolling.com/tulpa/reference/temporal.md),
  [`latent()`](https://gillescolling.com/tulpa/reference/latent.md) and
  [`offset()`](https://rdrr.io/r/stats/offset.html) terms. A column that
  an ordinary fixed-effect term or a random slope also names stays part
  of the expansion, as in [`lm()`](https://rdrr.io/r/stats/lm.html):
  `y ~ . + I(x^2)` keeps the linear `x`, and `y ~ . + (1 + x | g)` keeps
  the fixed effect of `x`. The expanded formula is returned as
  `original`.

- x:

  A `tulpa_parsed_formula` object.

- ...:

  Ignored.

## Value

A list with:

- `response`: character, the response variable label (`NULL` if none)

- `response_expr`: language object, the response (`NULL` if none); for
  `y | cens(lower, upper)` / `y | trunc(lb, ub)` the `y`

- `response_bounds`: for a censored / truncated response, its kind and
  unevaluated bound expressions; `NULL` otherwise

- `fixed_formula`: formula, the fixed-effects-only formula

- `random_effects`: list of parsed RE specifications

- `n_re_terms`: integer, number of RE terms

- `latent_blocks`: list of evaluated user-defined latent block objects
  (typically `tgmrf` S3 objects), one per `latent(...)` term in the
  original formula. Empty list when no `latent(...)` terms are present.

- `n_latent_blocks`: integer, number of `latent(...)` terms

- `original`: the original formula

## Examples

``` r
pf <- tulpa_parse_formula(y ~ x1 + x2 + (1 | group) + (x1 || site))
pf$response        # "y"
#> [1] "y"
pf$fixed_formula   # y ~ x1 + x2
#> y ~ x1 + x2
#> <environment: 0x0000027fff632040>
```
