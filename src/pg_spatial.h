// pg_spatial.h
// Spatial random effects for PG Gibbs sampler
// Implements ICAR (Intrinsic CAR) and BYM2 priors

#ifndef TULPA_PG_SPATIAL_H
#define TULPA_PG_SPATIAL_H

#include <Rcpp.h>
#include <vector>

#include "bym2_mixing.h"  // bym2_log_rho / bym2_log1m_rho
#include "pg_shared.h"   // PgAdjacency

namespace tulpa {

// ---------------------------------------------------------------------
// ICAR (Intrinsic Conditional Autoregressive) prior
// ---------------------------------------------------------------------

// Update spatial effects with an ICAR prior by a single-site sweep.
//
// Full conditional for phi_j on a connected graph:
//   phi_j | rest ~ N(m_j, v_j)
//   v_j = 1 / (tau * n_j + sum_omega_j)
//   m_j = v_j * (tau * sum_{k ~ j} phi_k + sum_resid_j)
// and on a disconnected one the same with the augmented row of tau Qt
// (PgIcarPrior), which gives each component's level -- an island's value --
// the field's own precision. `phi` carries the previous sweep's field in and
// the new one out; the neighbour sum must read the current value of every
// neighbour, including those the sweep has not reached yet.
//
// After the sweep the k component levels are drawn jointly from their
// conditional under the constraint that the overall field level does not
// move, and the field is centred sum-to-zero. `removed_mean` reports the level
// removed by the centring so the caller can absorb it into the intercept,
// which leaves eta unchanged.
//
// @param kappa y - n/2
// @param omega PG draws
// @param offset X*beta + RE contribution (everything except spatial)
// @param group 1-based spatial unit of each observation
// @param prior The unweighted ICAR prior over the validated adjacency
// @param tau Spatial precision parameter
// @param beta0,prior_beta_sd The intercept and its prior SD: the field's level
//   is the intercept's, so each site conditional carries that prior through the
//   field mean (PgInterceptLevel).
void update_spatial_icar(
    const Rcpp::NumericVector& kappa,
    const Rcpp::NumericVector& omega,
    const Rcpp::NumericVector& offset,
    const Rcpp::IntegerVector& group,
    const PgIcarPrior& prior,
    double tau,
    double beta0,
    double prior_beta_sd,
    Rcpp::NumericVector& phi,
    double& removed_mean
);

// Update spatial precision under the PC prior on sigma = 1/sqrt(tau).
double update_tau_icar(
    const Rcpp::NumericVector& phi,
    const PgIcarPrior& prior,
    double tau,
    double prior_sigma_U,
    double prior_sigma_alpha
);

// ---------------------------------------------------------------------
// BYM2 prior (scaled version of BYM)
// ---------------------------------------------------------------------

// BYM2 decomposes spatial effect as:
// u = sigma * (sqrt(rho) * phi_scaled * scale_factor + sqrt(1-rho) * theta)
// where phi_scaled is scaled ICAR and theta is iid N(0,1)

// The two BYM2 components (phi_scaled, theta) drawn JOINTLY from their
// Polya-Gamma full conditional, given omega and everything outside the field.
//
// Each unit's data see only the sum a phi_j + c theta_j (a = sigma sqrt(rho) s,
// c = sigma sqrt(1 - rho)), so the two components are aliased unit by unit and
// a sweep that draws one given the other moves along that ridge in small steps.
// The joint draw integrates theta out of each unit's Gaussian data factor,
// draws phi from the resulting GMRF in one block, then theta | phi unit by unit
// -- a draw from the joint conditional (Knorr-Held & Rue 2002; Rue & Held 2005,
// Sect. 2.6 for the low-rank terms).
//
// phi's conditional precision is S + V V', S = diag(w) Q + diag(D) sparse and
// V V' the rank-K part (the augmentation of a disconnected map, PgIcarPrior,
// and the intercept factor along the field's mean, PgInterceptLevel), so one
// sparse Cholesky of S and a K x K capacitance give the exact draw (Woodbury).
// A component no observation reaches leaves S singular on its constant
// direction; its units take the single-site sweep and the joint block is drawn
// given them, which is again an exact Gibbs step.
class PgBym2Field {
 public:
  PgBym2Field(const PgIcarPrior& prior, const Rcpp::IntegerVector& group,
              const Rcpp::IntegerVector& n_trials);
  ~PgBym2Field();
  PgBym2Field(const PgBym2Field&) = delete;
  PgBym2Field& operator=(const PgBym2Field&) = delete;

  // Draws (phi_scaled, theta), centres phi_scaled and reports the field level
  // the centring removed (`removed_mean`, to be absorbed into the intercept),
  // and writes the combined effect u.
  void update(const Rcpp::NumericVector& kappa,
              const Rcpp::NumericVector& omega,
              const Rcpp::NumericVector& offset,
              const Rcpp::IntegerVector& group,
              Rcpp::NumericVector& phi_scaled,
              Rcpp::NumericVector& theta,
              double sigma_spatial, double rho, double scale_factor,
              double beta0, double prior_beta_sd,
              Rcpp::NumericVector& u, double& removed_mean);

 private:
  struct Impl;
  Impl* impl_;
};

// Log density of the continuous Beta prior on the mixing weight.
double pg_bym2_rho_log_prior(double rho, double alpha, double beta);

// Slice update of the Polya-Gamma full conditional on logit(rho).
double update_rho_bym2(
    const Rcpp::NumericVector& phi_scaled,
    const Rcpp::NumericVector& theta,
    double sigma_spatial,
    double scale_factor,
    const Rcpp::NumericVector& sum_omega,
    const Rcpp::NumericVector& sum_resid,
    double rho,
    double alpha,
    double beta
);
// Update sigma_spatial from the BYM2 Polya-Gamma full conditional (Gaussian in
// sigma via the standardized field), PC prior on sigma.
double update_sigma_spatial_bym2(
    const Rcpp::NumericVector& phi_scaled,
    const Rcpp::NumericVector& theta,
    double rho,
    double scale_factor,
    const Rcpp::NumericVector& sum_omega,
    const Rcpp::NumericVector& sum_resid,
    double prior_sigma_U,
    double prior_sigma_alpha
);

} // namespace tulpa

#endif // TULPA_PG_SPATIAL_H
