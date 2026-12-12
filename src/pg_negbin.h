// pg_negbin.h
// Pólya-Gamma Gibbs sampler for Negative Binomial models
// Uses PG augmentation for log-odds and Metropolis-Hastings for dispersion
// Reference: Zhou et al. (2012) "Lognormal and Gamma Mixed Negative Binomial Regression"

#ifndef TULPA_PG_NEGBIN_H
#define TULPA_PG_NEGBIN_H

#include <Rcpp.h>

namespace tulpa {

// ---------------------------------------------------------------------
// Negative Binomial Model with PG Augmentation
// ---------------------------------------------------------------------
//
// Model (NB2 parameterization):
//   Y_i ~ NB(r, p_i)
//   E[Y_i] = mu_i = r * p_i / (1 - p_i)
//   Var[Y_i] = mu_i + mu_i^2 / r
//
//   log(mu_i) = eta_i = X_i * beta + Z_i * b
//   logit(p_i) = psi_i = eta_i - log(r)
//   beta_j ~ N(0, prior_beta_sd^2)
//   b_g ~ N(0, sigma_re^2)
//
// Augmentation scheme. The likelihood in psi is e^{y psi} (1 + e^psi)^{-(y + r)},
// whose shape y + r is not an integer in general. With m = y + ceil(r) and
// d = ceil(r) - r, a beta-prime variable u (u / (1 + e^psi) ~ BetaPrime(d, y + r),
// absent when r is an integer) rewrites it as a logistic term of integer shape m
// at the shifted log-odds psi - log(1 + u), so
//   omega_i ~ PG(m_i, psi_i - log(1 + u_i)),
//   kappa_i = y_i - m_i / 2 + omega_i log(1 + u_i),
// and the coefficient and random-effect conditionals are Gaussian with
// precision omega and linear term kappa at offset -log(r). r itself is updated
// by Metropolis-Hastings on log(r) against the marginal NB2 likelihood.

// ---------------------------------------------------------------------
// Main Gibbs sampler for single negative binomial process
// ---------------------------------------------------------------------

// PG Gibbs sampler for single NB response
// @param y Integer vector of counts
// @param X Design matrix for fixed effects
// @param group Integer vector of group indices (1-based)
// @param n_groups Number of groups (0 if no random effects)
// @param n_iter Total MCMC iterations
// @param n_warmup Warmup iterations to discard
// @param thin Thinning interval
// @param prior_beta_sd Prior SD for fixed effects
// @param prior_sigma_scale Half-Cauchy scale for RE SD
// @param prior_r_shape Gamma shape for dispersion prior
// @param prior_r_rate Gamma rate for dispersion prior
// @param r_init Initial value for dispersion in [0.1, 500]; <= 0 starts it
//   at the moment estimate
// @param store_eta Store linear predictor draws
// @param verbose Print progress
// @param n_threads Number of threads (for linear algebra)
Rcpp::List pg_negbin_gibbs(
    Rcpp::IntegerVector y,
    Rcpp::NumericMatrix X,
    Rcpp::IntegerVector group,
    int n_groups,
    int n_iter,
    int n_warmup,
    int thin,
    double prior_beta_sd,
    double prior_sigma_scale,
    double prior_r_shape,
    double prior_r_rate,
    double r_init,
    bool store_eta,
    bool verbose,
    int n_threads
);

// ---------------------------------------------------------------------
// Gibbs sampler for NB with spatial effects (ICAR)
// ---------------------------------------------------------------------

Rcpp::List pg_negbin_gibbs_spatial(
    Rcpp::IntegerVector y,
    Rcpp::NumericMatrix X,
    Rcpp::IntegerVector re_group,
    int n_re_groups,
    Rcpp::IntegerVector spatial_group,
    int n_spatial_units,
    Rcpp::List adj_list,
    Rcpp::IntegerVector n_neighbors,
    int n_iter,
    int n_warmup,
    int thin,
    double prior_beta_sd,
    double prior_sigma_re_scale,
    double prior_sigma_spatial_U,
    double prior_sigma_spatial_alpha,
    double prior_r_shape,
    double prior_r_rate,
    double r_init,
    bool store_eta,
    bool verbose,
    int n_threads
);

} // namespace tulpa

#endif // TULPA_PG_NEGBIN_H
