#include <Rcpp.h>
#include <tulpa/field_coordinates.h>
#include <tulpa/ad_scalar_math.h>
#include <tulpa/count_math.h>

// [[Rcpp::export]]
Rcpp::NumericVector cpp_math_limits() {
    using namespace tulpa::math;
    const tulpa::LogRangeCoordinate lower{0, 1, 2}, upper{0, 0, 1};
    const fwd::Dual z(400.0, 1.0);
    const auto lp = log_prior_half_cauchy(z, 1.0);
    return Rcpp::NumericVector::create(
        lower.inverse(1e-18), upper.inverse(-1e-18),
        negbin_log_pmf(0, 0.0, 1.0),
        beta_binomial_log_pmf(0, 4, 0.0, 1.0, 1.0, 0.0),
        beta_binomial_log_pmf(4, 4, 1.0, 0.0, 1.0, 0.0),
        beta_binomial_log_pmf(2, 4, 1.0, 0.0, 1.0, 0.0),
        lp.val, lp.grad, log_prior_half_cauchy_gradient(std::exp(400.0), 1.0));
}

// [[Rcpp::export]]
Rcpp::NumericVector cpp_ad_limits(double a) {
    using namespace tulpa::arena;
    ArenaScope scope(0);
    Var x(a), y(a);
    auto ratio = x / y;
    ratio.backward();
    const double dr = y.adj() * a;
    auto lx = log(x);
    lx.backward();
    const double dl = x.adj() * a;
    Var u(1e20), v(1e20);
    auto sum = log_sum_exp(u, v);
    sum.backward();
    const double left = u.adj(), right = v.adj();
    x.backward();
    const fwd::Dual t(a, 1.0);
    auto quotient = a / t;
    return Rcpp::NumericVector::create(dr, dl, left, right, v.adj(),
        quotient.grad * a, fwd::safe_log(t).grad * a,
        fwd::log_sum_exp(fwd::Dual(1e20, 1.0), fwd::Dual(1e20)).grad);
}
