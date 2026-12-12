// pg_binomial_bym2.cpp
// BYM2 spatial Gibbs sampler for Pólya-Gamma binomial models

#include "bym2_mixing.h"
#include "tulpa_stop.h"
#include "laplace_spatial_priors.h"   // read_node_prec / node_prec_ptr
#include "pg_shared.h"
#include "pg_spatial.h"
#include "pg_rng.h"
#include "linalg_fast.h"
#include <Rcpp.h>
#include "fixed_effect_prior.h"
#include <cmath>
#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace Rcpp;

// ---------------------------------------------------------------------
// BYM2 Spatial Gibbs sampler
// ---------------------------------------------------------------------

// Binomial Gibbs sampler with random effects AND spatial effects (BYM2)
// [[Rcpp::export]]
Rcpp::List cpp_pg_binomial_gibbs_bym2(
    Rcpp::IntegerVector y,
    Rcpp::IntegerVector n,
    Rcpp::NumericMatrix X,
    Rcpp::IntegerVector re_group,
    int n_re_groups,
    Rcpp::IntegerVector spatial_group,
    int n_spatial_units,
    Rcpp::List adj_list,
    Rcpp::IntegerVector n_neighbors,
    double scale_factor,
    int n_iter = 2000,
    int n_warmup = 1000,
    int thin = 1,
    Rcpp::Nullable<Rcpp::NumericVector> prior_beta_sd = R_NilValue,
    double prior_sigma_re_scale = 2.5,
    double prior_sigma_spatial_U = 3.0,
    double prior_sigma_spatial_alpha = 0.01,
    double prior_rho_alpha = 1.0,
    double prior_rho_beta = 1.0,
    bool store_eta = false,
    bool verbose = true,
    int n_threads = 1,
    Rcpp::Nullable<Rcpp::NumericVector> node_prec_nullable = R_NilValue
) {
    const double prior_beta_sd_value =
        tulpa::read_sigma_beta(prior_beta_sd, "prior_beta_sd");
  tulpa::pg_check_pc_prior(prior_sigma_spatial_U, prior_sigma_spatial_alpha, "spatial");
  if (!(prior_rho_alpha > 0.0 && prior_rho_beta > 0.0))
    tulpa::stop("BYM2 Beta prior parameters must be positive.");
  if (!std::isfinite(scale_factor) || !(scale_factor > 0.0))
    tulpa::stop("`scale_factor` must be a positive finite number; got %g.",
                {scale_factor});
  const auto schedule = tulpa::pg_draw_schedule(n_iter, n_warmup, thin);
  const int n_save = schedule.count(n_iter);
  tulpa::PgGibbsCommon C(y, n, X, re_group, n_re_groups, n_save,
                         prior_sigma_re_scale, n_threads, store_eta);
  const int N = C.N;
  C.require_intercept("BYM2 spatial");

  tulpa::pg_check_index(spatial_group, N, n_spatial_units, "spatial_group");
  const tulpa::PgAdjacency adj =
      tulpa::pg_build_adjacency(adj_list, n_neighbors, n_spatial_units);
  // Per-component BYM2 scaling beyond scale_factor (#902); empty: none.
  const std::vector<double> node_prec = tulpa::read_node_prec(
      node_prec_nullable, n_spatial_units, "cpp_pg_binomial_gibbs_bym2");
  const tulpa::PgIcarPrior icar(adj, tulpa::node_prec_ptr(node_prec));

  // Per-variant storage
  Rcpp::NumericMatrix phi_scaled_draws(n_save, n_spatial_units);
  Rcpp::NumericMatrix theta_draws(n_save, n_spatial_units);
  Rcpp::NumericMatrix u_draws(n_save, n_spatial_units);
  Rcpp::NumericVector sigma_spatial_draws(n_save);
  Rcpp::NumericVector rho_draws(n_save);

  // Per-variant state
  Rcpp::NumericVector phi_scaled(n_spatial_units, 0.0);
  Rcpp::NumericVector theta(n_spatial_units, 0.0);
  Rcpp::NumericVector u(n_spatial_units, 0.0);
  double sigma_spatial = 1.0;
  double rho = 0.5;
  Rcpp::NumericVector spatial_contrib(N);
  Rcpp::NumericVector sum_omega_s(n_spatial_units);
  Rcpp::NumericVector sum_resid_s(n_spatial_units);

  for (int iter = 0; iter < n_iter; iter++) {
    // Steps 1-5: shared core (compute eta, sample omega, update beta/RE)
    tulpa_parallel_for(C.n_threads_team, N, [&](int i) {
      spatial_contrib[i] = u[spatial_group[i] - 1];
    });
    C.core_step(spatial_contrib, n, X, re_group, prior_beta_sd_value, prior_sigma_re_scale);

    // 6. Update BYM2 spatial effects | omega, beta, re, sigma_spatial, rho
    // Offset for spatial update = X*beta + re
    tulpa_parallel_for(C.n_threads_team, N, [&](int i) {
      C.offset[i] = C.X_beta[i] + C.re_contrib[i];
    });
    double bym2_removed = 0.0;
    tulpa::update_spatial_bym2(C.kappa, C.omega, C.offset, spatial_group, icar,
                               phi_scaled, theta, sigma_spatial, rho,
                               scale_factor, C.beta[0], prior_beta_sd_value, u,
                               bym2_removed);
    // Absorb the field level removed by centering phi into the intercept so eta
    // is unchanged (posterior-invariant), and refresh the cached X_beta /
    // offset that the sigma and rho conditionals below read.
    C.absorb_level(bym2_removed);
    for (int i = 0; i < N; i++) {
      C.offset[i] = C.X_beta[i] + C.re_contrib[i];
    }

    // Polya-Gamma sufficient statistics per spatial unit (offset excludes the
    // spatial field u): the linear/quadratic data terms both the sigma and rho
    // full conditionals flow through.
    tulpa::pg_accumulate_stats(N, spatial_group.begin(), n_spatial_units,
                               C.omega.begin(), C.kappa.begin(),
                               C.offset.begin(),
                               sum_omega_s.begin(), sum_resid_s.begin());

    // 7. Update sigma_spatial from its positive Gaussian PG conditional
    //    given the standardized field, current rho and PC scale prior.
    sigma_spatial = tulpa::update_sigma_spatial_bym2(
        phi_scaled, theta, rho, scale_factor,
        sum_omega_s, sum_resid_s, prior_sigma_spatial_U, prior_sigma_spatial_alpha);

    // 8. Update rho (mixing proportion) at the just-updated sigma.
    rho = tulpa::update_rho_bym2(phi_scaled, theta, sigma_spatial, scale_factor,
                                  sum_omega_s, sum_resid_s, rho, prior_rho_alpha, prior_rho_beta);

    // Recompute the field at the updated (sigma, rho) so the stored draw and the
    // next iteration's offset use the current scale and mixing weight.
    {
      double sr = tulpa::bym2_sd_structured(rho);
      double s1 = tulpa::bym2_sd_unstructured(rho);
      for (int s = 0; s < n_spatial_units; s++)
        u[s] = sigma_spatial * (sr * phi_scaled[s] * scale_factor + s1 * theta[s]);
    }

    // Update spatial contributions
    tulpa_parallel_for(C.n_threads_team, N, [&](int i) {
      spatial_contrib[i] = u[spatial_group[i] - 1];
    });

    // Save draws
    if (const int save_idx = schedule.row(iter); save_idx >= 0) {
      C.save(save_idx, spatial_contrib.begin());
      for (int s = 0; s < n_spatial_units; s++) {
        phi_scaled_draws(save_idx, s) = phi_scaled[s];
        theta_draws(save_idx, s) = theta[s];
        u_draws(save_idx, s) = u[s];
      }
      sigma_spatial_draws[save_idx] = sigma_spatial;
      rho_draws[save_idx] = rho;
      C.log_prob_draws[save_idx] =
          C.log_joint_common(y, n, spatial_contrib.begin(), prior_beta_sd_value,
                             prior_sigma_re_scale) +
          tulpa::pg_log_icar(phi_scaled.begin(), icar, 1.0) +
          tulpa::pg_log_normal_iid(theta.begin(), n_spatial_units, 1.0) +
          tulpa::log_prior_sigma_pc<double>(sigma_spatial, prior_sigma_spatial_U,
                                               prior_sigma_spatial_alpha) +
          tulpa::pg_bym2_rho_log_prior(rho, prior_rho_alpha, prior_rho_beta);
    }

    // Progress
    if (verbose && (iter + 1) % 500 == 0) {
      Rcpp::Rcout << "Iteration " << (iter + 1) << "/" << n_iter << std::endl;
    }

    // Check for user interrupt
    if ((iter + 1) % 100 == 0) {
      Rcpp::checkUserInterrupt();
    }
  }

  Rcpp::List result = Rcpp::List::create(
    Rcpp::Named("beta") = C.beta_draws,
    Rcpp::Named("re") = C.re_draws,
    Rcpp::Named("sigma_re") = C.sigma_re_draws,
    Rcpp::Named("phi_scaled") = phi_scaled_draws,
    Rcpp::Named("theta") = theta_draws,
    Rcpp::Named("spatial") = u_draws,
    Rcpp::Named("sigma_spatial") = sigma_spatial_draws,
    Rcpp::Named("rho") = rho_draws,
    Rcpp::Named("log_prob") = C.log_prob_draws
  );

  if (store_eta) {
    result["eta"] = C.eta_draws;
  }

  return result;
}
