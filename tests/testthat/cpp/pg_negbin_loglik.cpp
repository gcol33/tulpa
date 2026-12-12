// pg_negbin_loglik.cpp
#include <Rcpp.h>
#include <cmath>
#include "glmm_family_elt.h"

// Scores the negative-binomial log-likelihood the Gibbs kernels evaluate (the
// shared GLMM family density at log-mean eta + log(r), so mu = r exp(eta)), at
// a linear predictor supplied directly, so it can be held against dnbinom()
// over a range of eta the sampler never visits.
// [[Rcpp::export]]
double cpp_test_negbin_loglik_eta(
    Rcpp::IntegerVector y,
    Rcpp::NumericVector eta,
    double r
) {
  if (eta.size() != y.size()) {
    Rcpp::stop("eta holds %d values for %d observations.",
               (int) eta.size(), (int) y.size());
  }
  const double log_r = std::log(r);
  double ll = 0.0;
  for (int i = 0; i < y.size(); i++) {
    ll += tulpa::glmm_elt(tulpa::GLMMFamily::NegBin, eta[i] + log_r, y[i],
                          0.0, r).l;
  }
  return ll;
}
