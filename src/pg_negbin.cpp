// pg_negbin.cpp
// Pólya-Gamma Gibbs sampler for Negative Binomial models
// Integer-shape PG augmentation after a beta-prime shift; dispersion r is
// updated against the marginal NB likelihood.
// Reference: Zhou et al. (2012) "Lognormal and Gamma Mixed Negative Binomial Regression"

#include "pg_negbin.h"
#include "tulpa_stop.h"
#include "pg_shared.h"
#include "pg_spatial.h"  // update_spatial_icar / update_tau_icar
#include "pg_rng.h"
#include <tulpa/count_math.h>
#include "linalg_fast.h"
#include <Rcpp.h>
#include <cmath>
#include <algorithm>
#include <vector>
#include <utility>  // for std::pair

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace Rcpp;

namespace tulpa {

// ---------------------------------------------------------------------
// The PG normal-normal beta and random-effect updates are model-agnostic
// (the post-PG conjugate step is identical to the binomial sampler), so
// this file reuses the shared update_beta / update_re kernels declared in
// pg_shared.h. Only the NB-specific dispersion (r) update lives below.
// ---------------------------------------------------------------------

// Update sigma_re with proper half-Cauchy prior using auxiliary variable
// Reference: Gelman (2006) "Prior distributions for variance parameters"
// Half-Cauchy(0, scale): use auxiliary a ~ IG(1/2, 1/scale^2)
//                        and sigma^2 | a ~ IG(1/2, 1/a)
struct SigmaReState {
  double sigma_re;
  double aux;  // auxiliary variable for half-Cauchy
};

SigmaReState update_sigma_re_negbin_hc(
    const NumericVector& re,
    double scale,
    double aux_current
) {
  int J = re.size();
  SigmaReState result;

  double ss = 0.0;
  for (int j = 0; j < J; j++) {
    ss += re[j] * re[j];
  }

  // Update sigma^2 | b, a ~ IG((J + 1)/2, ss/2 + 1/a)
  double shape_sigma = (J + 1.0) / 2.0;
  double rate_sigma = ss / 2.0 + 1.0 / aux_current;

  double sigma_sq = 1.0 / R::rgamma(shape_sigma, 1.0 / rate_sigma);
  result.sigma_re = std::sqrt(sigma_sq);

  // Update a | sigma^2 ~ IG(1, 1/scale^2 + 1/sigma^2)
  double shape_aux = 1.0;
  double rate_aux = 1.0 / (scale * scale) + 1.0 / sigma_sq;
  result.aux = 1.0 / R::rgamma(shape_aux, 1.0 / rate_aux);

  return result;
}


// Coefficients and latent effects use the NB2 log-mean scale. PG augmentation
// reads log-odds eta_nb2 - log(r), so the Gaussian coefficient conditional has
// offset latent - log(r) and the declared N(0, sd^2) prior on every coefficient.
static NumericVector update_beta_negbin(
    const NumericVector& kappa, const NumericVector& omega,
    const NumericMatrix& X, const NumericVector& latent,
    double prior_sd, double r) {
  NumericVector offset(latent.size());
  const double log_r = std::log(r);
  for (int i = 0; i < latent.size(); i++) offset[i] = latent[i] - log_r;
  return update_beta(kappa, omega, X, offset, prior_sd);
}

// Write psi = eta - log(r), b = y+r, m = y+ceil(r), A = 1+exp(psi).
// For d = m-b > 0 the beta integral represents A^-b as the integral
// of u^(d-1) (A+u)^-m / B(d,b). Thus u/A | psi is beta-prime(d,b).
// Given u the logit is psi-log(1+u), with integer PG shape m. Expanding
// its Gaussian kernel in psi adds omega*log(1+u) to the linear term.
// At integer r the original likelihood already has integer shape.
static void draw_nb_pg_weights(const IntegerVector& y, const NumericVector& eta,
                               double r, NumericVector& omega, NumericVector& kappa) {
  const double rounded_r = std::ceil(r);
  const double d = rounded_r - r;
  const double log_r = std::log(r);
  for (R_xlen_t i = 0; i < y.size(); ++i) {
    const double m = y[i] + rounded_r;
    const double psi = eta[i] - log_r;
    double shift = 0.0;
    if (d > 0) {
      const double numerator = R::rgamma(d, 1.0);
      const double denominator = R::rgamma(y[i] + r, 1.0);
      const double log_u = math::CountScalarMath::softplus(psi) +
                           std::log(numerator) - std::log(denominator);
      shift = math::CountScalarMath::softplus(log_u);
    }
    const double tilt = psi - shift;
    const double count_weight = rpg_int(y[i], tilt);
    omega[i] = count_weight + rpg_int(static_cast<int>(rounded_r), tilt);
    kappa[i] = y[i] - 0.5 * m + omega[i] * shift;
  }
}

// The dispersion's support: both r updates reject a proposal outside it, so the
// Gamma(shape, rate) prior on r is truncated to [PG_NB_R_LOWER, PG_NB_R_UPPER].
constexpr double PG_NB_R_LOWER = 0.1;
constexpr double PG_NB_R_UPPER = 500.0;

// log p(r) under that truncated Gamma, normalized on the support.
static double negbin_log_prior_r(double r, double shape, double rate) {
  if (r < PG_NB_R_LOWER || r > PG_NB_R_UPPER) return R_NegInf;
  const double scale = 1.0 / rate;
  const double mass = R::pgamma(PG_NB_R_UPPER, shape, scale, 1, 0) -
                      R::pgamma(PG_NB_R_LOWER, shape, scale, 1, 0);
  return pg_log_gamma(r, shape, rate) - std::log(mass);
}

// The NB2 log-likelihood through the shared family density at log-mean
// eta + eta_offset: the samplers read the log-mean eta directly (offset 0),
// the log-odds reading mu = r exp(eta) is offset log(r).
static double negbin_log_lik(const IntegerVector& y, const NumericVector& eta,
                             double r, double eta_offset) {
  double ll = 0.0;
  for (int i = 0; i < y.size(); i++) {
    ll += glmm_elt(GLMMFamily::NegBin, eta[i] + eta_offset, y[i], 0.0, r).l;
  }
  return ll;
}

double negbin_loglik_eta(
    const IntegerVector& y,
    const NumericVector& eta,
    double r
) {
  return negbin_log_lik(y, eta, r, std::log(r));
}

// Joint MH update in (log r, beta_0_nb2). A symmetric perturbation of the NB2
// intercept accompanies log r; on the log-odds scale this is the compensating
// move beta_0_logit += -delta_log_r + perturbation.
struct JointRBeta0Result {
  double r;
  double beta0;
  bool accepted;
};

JointRBeta0Result update_r_beta0_joint(
    const IntegerVector& y,
    const NumericMatrix& X,
    const NumericVector& beta_current,
    const NumericVector& re_contrib,
    double r_current,
    double prior_r_shape,
    double prior_r_rate,
    double prior_beta_sd
) {
  int n = y.size();
  double beta0_current = beta_current[0];

  // Symmetric proposal on the log-dispersion and NB2 intercept coordinates.
  double log_r_current = std::log(r_current);
  double proposal_sd_r = 0.2;

  double log_r_prop = R::rnorm(log_r_current, proposal_sd_r);
  double r_prop = std::exp(log_r_prop);

  double beta0_prop = beta0_current + R::rnorm(0.0, 0.05);

  JointRBeta0Result result;
  result.r = r_current;
  result.beta0 = beta0_current;
  result.accepted = false;

  // Rejecting a proposal outside the r bounds is the Metropolis step for the
  // posterior restricted to r in [0.1, 500], which is the documented support.
  // beta_0 carries no bound: the Gibbs step that draws it does not either, so
  // a box here would leave this move rejecting from a state it calls
  // off-support.
  if (r_prop < PG_NB_R_LOWER || r_prop > PG_NB_R_UPPER) {
    return result;
  }

  // Compute eta for current and proposed
  NumericVector eta_current(n), eta_prop(n);
  for (int i = 0; i < n; i++) {
    double x_beta_other = 0.0;
    for (int j = 1; j < X.ncol(); j++) {
      x_beta_other += X(i, j) * beta_current[j];
    }
    eta_current[i] = beta0_current + x_beta_other + re_contrib[i];
    eta_prop[i] = beta0_prop + x_beta_other + re_contrib[i];
  }

  // Log likelihood
  double ll_current = negbin_log_lik(y, eta_current, r_current, 0.0);
  double ll_prop = negbin_log_lik(y, eta_prop, r_prop, 0.0);

  // Log prior for r: Gamma(shape, rate)
  double log_prior_r_current = (prior_r_shape - 1.0) * log_r_current - prior_r_rate * r_current;
  double log_prior_r_prop = (prior_r_shape - 1.0) * log_r_prop - prior_r_rate * r_prop;

  // Log prior for beta_0: N(0, prior_beta_sd^2)
  double log_prior_b0_current = -0.5 * beta0_current * beta0_current / (prior_beta_sd * prior_beta_sd);
  double log_prior_b0_prop = -0.5 * beta0_prop * beta0_prop / (prior_beta_sd * prior_beta_sd);

  // |d(r, beta_0_nb2) / d(log r, beta_0_nb2)| = r. The intercept's
  // log-odds translation has unit determinant and adds no further factor.
  double log_jac_current = log_r_current;
  double log_jac_prop = log_r_prop;

  // MH ratio
  double log_alpha = (ll_prop + log_prior_r_prop + log_prior_b0_prop + log_jac_prop)
                   - (ll_current + log_prior_r_current + log_prior_b0_current + log_jac_current);

  if (std::log(R::runif(0.0, 1.0)) < log_alpha) {
    result.r = r_prop;
    result.beta0 = beta0_prop;
    result.accepted = true;
  }

  return result;
}

// Standard MH update for r (used as backup/additional update)
double update_r_negbin(
    const IntegerVector& y,
    const NumericVector& eta,
    double r_current,
    double prior_shape,
    double prior_rate
) {
  double log_r_current = std::log(r_current);
  double proposal_sd = 0.15;

  double log_r_prop = R::rnorm(log_r_current, proposal_sd);
  double r_prop = std::exp(log_r_prop);

  if (r_prop < PG_NB_R_LOWER || r_prop > PG_NB_R_UPPER) {
    return r_current;
  }

  double log_prior_current = (prior_shape - 1.0) * log_r_current - prior_rate * r_current;
  double log_prior_prop = (prior_shape - 1.0) * log_r_prop - prior_rate * r_prop;

  double log_lik_current = negbin_log_lik(y, eta, r_current, 0.0);
  double log_lik_prop = negbin_log_lik(y, eta, r_prop, 0.0);

  double log_alpha = (log_prior_prop + log_lik_prop + log_r_prop)
                   - (log_prior_current + log_lik_current + log_r_current);

  if (std::log(R::runif(0.0, 1.0)) < log_alpha) {
    return r_prop;
  }
  return r_current;
}

// The inputs both negative-binomial kernels share, checked once at entry: the
// counts, the truncated Gamma prior on r and the starting r, which has to lie
// on that prior's support because every update reads log(r).
static void negbin_check_inputs(const IntegerVector& y, double prior_r_shape,
                                double prior_r_rate, double r_init) {
  for (R_xlen_t i = 0; i < y.size(); ++i) {
    if (IntegerVector::is_na(y[i]) || y[i] < 0) {
      tulpa::stop("`y[%d]` is %d; negative-binomial counts must be "
                  "non-negative integers.", {static_cast<int>(i + 1), y[i]});
    }
  }
  if (!std::isfinite(prior_r_shape) || !(prior_r_shape > 0.0) ||
      !std::isfinite(prior_r_rate) || !(prior_r_rate > 0.0)) {
    tulpa::stop("The Gamma prior on the dispersion needs a positive finite "
                "shape and rate; got shape %g, rate %g.",
                {prior_r_shape, prior_r_rate});
  }
  if (std::isnan(r_init) ||
      (r_init > 0.0 && (r_init < PG_NB_R_LOWER || r_init > PG_NB_R_UPPER))) {
    tulpa::stop("`r_init` is %g; it must lie in [%g, %g], or be <= 0 to start "
                "from the moment estimate.", {r_init, PG_NB_R_LOWER, PG_NB_R_UPPER});
  }
}

// Method-of-moments initialization for NB model
// Returns (r_init, beta0_init) as a pair
static std::pair<double, double> nb_mom_init(const IntegerVector& y) {
  int n = y.size();

  // Compute mean and variance. y[i] * y[i] on the IntegerVector wraps for
  // counts above 46340, so the square is formed in double.
  double sum_y = 0.0, sum_y2 = 0.0;
  for (int i = 0; i < n; i++) {
    const double yi = y[i];
    sum_y += yi;
    sum_y2 += yi * yi;
  }
  double mu_hat = sum_y / n;
  double var_hat = (sum_y2 - sum_y * sum_y / n) / (n - 1);

  // For NB2: var = mu + mu^2/r
  // So: r = mu^2 / (var - mu)
  double r_init = 1.0;  // default
  if (var_hat > mu_hat && mu_hat > 0) {
    r_init = mu_hat * mu_hat / (var_hat - mu_hat);
    r_init = std::max(0.5, std::min(r_init, 100.0));  // Constrain
  }

  // NB2 intercept: log(mu).
  double beta0_init = 0.0;
  if (mu_hat > 0 && r_init > 0) {
    beta0_init = std::log(mu_hat);
    beta0_init = std::max(-10.0, std::min(beta0_init, 10.0));
  }

  return std::make_pair(r_init, beta0_init);
}

// The starting state both kernels take: r at `r_init` when it is positive,
// else at the moment estimate, and the NB2 intercept at log of the sample mean.
struct NegbinStart {
  double r;
  double beta0;
};

static NegbinStart negbin_start(const IntegerVector& y, double r_init) {
  const std::pair<double, double> mom = nb_mom_init(y);
  return {r_init > 0.0 ? r_init : mom.first, mom.second};
}

// ---------------------------------------------------------------------
// Main Gibbs sampler for single NB process
// ---------------------------------------------------------------------

List pg_negbin_gibbs(
    IntegerVector y,
    NumericMatrix X,
    IntegerVector group,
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
) {
  int N = y.size();
  int p = X.ncol();
  if (N < 1) tulpa::stop("`y` is empty.");
  if (X.nrow() != N) {
    tulpa::stop("`X` has %d row(s) but `y` has length %d.",
               {static_cast<int>(X.nrow()), N});
  }
  if (n_groups < 0) tulpa::stop("`n_groups` must be >= 0; got %d.", {n_groups});
  if (n_groups > 0) pg_check_index(group, N, n_groups, "group");
  // The random-effect level move, the moment initializer and the compensating
  // (r, beta_0) move all write beta[0] as the intercept.
  pg_require_intercept(X, "negative-binomial");
  negbin_check_inputs(y, prior_r_shape, prior_r_rate, r_init);
  const auto schedule = tulpa::pg_draw_schedule(n_iter, n_warmup, thin);
  const int n_save = schedule.count(n_iter);
  const int team = tulpa_omp_team_size_req(n_threads, N);

  // Storage
  NumericMatrix beta_draws(n_save, p);
  NumericMatrix re_draws(n_save, n_groups);
  NumericVector sigma_draws(n_save);
  NumericVector r_draws(n_save);
  NumericVector log_prob_draws(n_save);
  NumericMatrix eta_draws;
  if (store_eta) {
    eta_draws = NumericMatrix(n_save, N);
  }

  const NegbinStart start = negbin_start(y, r_init);
  NumericVector beta(p, 0.0);
  NumericVector re(n_groups, 0.0);
  double sigma_re = 1.0;
  double r = start.r;
  beta[0] = start.beta0;
  NumericVector omega(N, 1.0);
  NumericVector kappa(N);
  NumericVector eta(N);
  NumericVector X_beta(N);
  NumericVector re_contrib(N);

  // Initialize auxiliary variable for half-Cauchy prior on sigma_re
  // a ~ IG(1/2, 1/scale^2) => E[a] = 2*scale^2
  double sigma_aux = 2.0 * prior_sigma_scale * prior_sigma_scale;

  // Gibbs iterations
  for (int iter = 0; iter < n_iter; iter++) {

    // 1. Compute linear predictor. omega is drawn at this eta and update_beta
    // solves the Gaussian conditional the same eta defines, so it carries no
    // clamp: bounding it here would draw the weight of a saturated row at one
    // linear predictor and then solve for beta as if it came from another.
    tulpa_parallel_for(team, N, [&](int i) {
      X_beta[i] = 0.0;
      for (int j = 0; j < p; j++) {
        X_beta[i] += X(i, j) * beta[j];
      }
      re_contrib[i] = (n_groups > 0) ? re[group[i] - 1] : 0.0;
      eta[i] = X_beta[i] + re_contrib[i];
    });

    draw_nb_pg_weights(y, eta, r, omega, kappa);

    // 4. Update beta | omega, re, y
    NumericVector beta_new = update_beta_negbin(kappa, omega, X, re_contrib, prior_beta_sd, r);

    // Keep the previous value if the solve returned a non-finite draw. The
    // guard is finiteness only: discarding a finite draw on a magnitude bound
    // would sample the posterior restricted to that box instead, and the
    // centring below can carry beta[0] out of any such box afterwards.
    bool beta_valid = true;
    for (int j = 0; j < p; j++) {
      if (!std::isfinite(beta_new[j])) {
        beta_valid = false;
        break;
      }
    }
    if (beta_valid) {
      beta = beta_new;
    }

    // 5. Recompute X_beta
    tulpa_parallel_for(team, N, [&](int i) {
      X_beta[i] = 0.0;
      for (int j = 0; j < p; j++) {
        X_beta[i] += X(i, j) * beta[j];
      }
    });

    // 6. Update random effects
    if (n_groups > 0) {
      NumericVector offset_re(N);
      for (int i = 0; i < N; i++) offset_re[i] = X_beta[i] - std::log(r);
      NumericVector re_new = update_re(kappa, omega, offset_re, group, n_groups, sigma_re);

      bool re_valid = true;
      for (int g = 0; g < n_groups; g++) {
        if (!std::isfinite(re_new[g])) {
          re_valid = false;
          break;
        }
      }
      if (re_valid) {
        re = re_new;
      }

      // The block's level shared with the intercept, drawn from its
      // conditional (the iid prior is proper, so it is not removed).
      {
        double prec_field = 0.0, lin_field = 0.0;
        pg_iid_level_terms(re.begin(), n_groups, sigma_re, prec_field, lin_field);
        const double c = pg_draw_intercept_level(beta[0], prior_beta_sd,
                                                 prec_field, lin_field);
        beta[0] += c;
        for (int g = 0; g < n_groups; g++) re[g] -= c;
      }

      // Recompute X_beta since beta[0] may have changed
      tulpa_parallel_for(team, N, [&](int i) {
        X_beta[i] = 0.0;
        for (int j = 0; j < p; j++) {
          X_beta[i] += X(i, j) * beta[j];
        }
      });

      // Update sigma_re with proper half-Cauchy prior using auxiliary variable
      SigmaReState sigma_state = update_sigma_re_negbin_hc(re, prior_sigma_scale, sigma_aux);
      if (std::isfinite(sigma_state.sigma_re)) {
        sigma_re = sigma_state.sigma_re;
        sigma_aux = sigma_state.aux;
      }
    }

    // 7. Update (r, beta_0) jointly to break confounding
    NumericVector re_contrib_for_joint(N);
    for (int i = 0; i < N; i++) {
      re_contrib_for_joint[i] = (n_groups > 0) ? re[group[i] - 1] : 0.0;
    }

    // Joint update of (r, beta_0)
    JointRBeta0Result joint_result = update_r_beta0_joint(
        y, X, beta, re_contrib_for_joint, r,
        prior_r_shape, prior_r_rate, prior_beta_sd
    );
    if (joint_result.accepted) {
      r = joint_result.r;
      beta[0] = joint_result.beta0;
      // Recompute X_beta with new beta[0]
      for (int i = 0; i < N; i++) {
        X_beta[i] = 0.0;
        for (int j = 0; j < p; j++) {
          X_beta[i] += X(i, j) * beta[j];
        }
      }
    }

    // Also do a standard r update (interweaving for better mixing). This
    // refreshes eta from the beta / re / beta_0 the sweep ended on, so the
    // saved eta column belongs to the same draw as the saved beta column
    // rather than to the state the sweep started from.
    for (int i = 0; i < N; i++) {
      eta[i] = X_beta[i] + re_contrib_for_joint[i];
    }
    r = update_r_negbin(y, eta, r, prior_r_shape, prior_r_rate);

    // Save the NB2 coefficients and log-mean predictor.
    if (const int save_idx = schedule.row(iter); save_idx >= 0) {
      beta_draws(save_idx, _) = beta;
      for (int g = 0; g < n_groups; g++) {
        re_draws(save_idx, g) = re[g];
      }
      sigma_draws[save_idx] = sigma_re;
      r_draws[save_idx] = r;
      log_prob_draws[save_idx] =
          negbin_log_lik(y, eta, r, 0.0) +
          pg_log_normal_iid(beta.begin(), p, prior_beta_sd) +
          negbin_log_prior_r(r, prior_r_shape, prior_r_rate) +
          (n_groups > 0
               ? pg_log_normal_iid(re.begin(), n_groups, sigma_re) +
                 pg_log_halfcauchy(sigma_re, prior_sigma_scale)
               : 0.0);

      if (store_eta) {
        for (int i = 0; i < N; i++) {
          eta_draws(save_idx, i) = eta[i];
        }
      }
    }

    // Progress
    if (verbose && (iter + 1) % 500 == 0) {
      Rcpp::Rcout << "Iteration " << (iter + 1) << "/" << n_iter
                  << " (r = " << r << ")" << std::endl;
    }

    // Check for user interrupt
    if ((iter + 1) % 100 == 0) {
      Rcpp::checkUserInterrupt();
    }
  }

  List out = List::create(
    Named("beta") = beta_draws,
    Named("re") = re_draws,
    Named("sigma_re") = sigma_draws,
    Named("r") = r_draws,
    Named("eta") = eta_draws
  );
  out["log_prob"] = log_prob_draws;
  return out;
}

// ---------------------------------------------------------------------
// Gibbs sampler for NB with spatial effects (ICAR)
// ---------------------------------------------------------------------

List pg_negbin_gibbs_spatial(
    IntegerVector y,
    NumericMatrix X,
    IntegerVector re_group,
    int n_re_groups,
    IntegerVector spatial_group,
    int n_spatial_units,
    List adj_list,
    IntegerVector n_neighbors,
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
) {
  int N = y.size();
  int p = X.ncol();
  if (N < 1) tulpa::stop("`y` is empty.");
  if (X.nrow() != N) {
    tulpa::stop("`X` has %d row(s) but `y` has length %d.",
               {static_cast<int>(X.nrow()), N});
  }
  if (n_re_groups < 0) {
    tulpa::stop("`n_re_groups` must be >= 0; got %d.", {n_re_groups});
  }
  if (n_re_groups > 0) pg_check_index(re_group, N, n_re_groups, "re_group");
  pg_check_index(spatial_group, N, n_spatial_units, "spatial_group");
  // Flat CSR once at entry, the same form the binomial ICAR kernels take. The
  // adjacency is fixed for the whole run, so reading it as an Rcpp proxy per
  // unit per sweep built n_iter * n_spatial_units R objects for a structure
  // that never moves -- and the field sweeps below index it unchecked, which
  // pg_build_adjacency validates once here instead.
  const tulpa::PgAdjacency adj =
      tulpa::pg_build_adjacency(adj_list, n_neighbors, n_spatial_units);
  const tulpa::PgIcarPrior icar(adj);
  pg_require_intercept(X, "negative-binomial ICAR spatial");
  negbin_check_inputs(y, prior_r_shape, prior_r_rate, r_init);
  tulpa::pg_check_pc_prior(prior_sigma_spatial_U, prior_sigma_spatial_alpha, "spatial");
  const auto schedule = tulpa::pg_draw_schedule(n_iter, n_warmup, thin);
  const int n_save = schedule.count(n_iter);
  // The X * beta recomputations are the same independent per-row work the
  // non-spatial negbin kernel parallelizes, and this kernel took n_threads and
  // ran all of them serially.
  const int team = tulpa_omp_team_size_req(n_threads, N);

  // Storage
  NumericMatrix beta_draws(n_save, p);
  NumericMatrix re_draws(n_save, n_re_groups);
  NumericMatrix spatial_draws(n_save, n_spatial_units);
  NumericVector sigma_re_draws(n_save);
  NumericVector tau_draws(n_save);
  NumericVector r_draws(n_save);
  NumericVector log_prob_draws(n_save);
  NumericMatrix eta_draws;
  if (store_eta) {
    eta_draws = NumericMatrix(n_save, N);
  }

  const NegbinStart start = negbin_start(y, r_init);
  NumericVector beta(p, 0.0);
  NumericVector re(n_re_groups, 0.0);
  NumericVector spatial(n_spatial_units, 0.0);
  double sigma_re = 1.0;
  double sigma_aux = 2.0 * prior_sigma_re_scale * prior_sigma_re_scale;
  double tau = 1.0;  // Spatial precision
  double r = start.r;
  beta[0] = start.beta0;

  NumericVector omega(N, 1.0);
  NumericVector kappa(N);
  NumericVector eta(N);
  NumericVector X_beta(N);
  NumericVector re_contrib(N);
  NumericVector spatial_contrib(N);

  // Gibbs iterations
  for (int iter = 0; iter < n_iter; iter++) {

    // 1. Compute linear predictor
    tulpa_parallel_for(team, N, [&](int i) {
      X_beta[i] = 0.0;
      for (int j = 0; j < p; j++) {
        X_beta[i] += X(i, j) * beta[j];
      }
      re_contrib[i] = (n_re_groups > 0) ? re[re_group[i] - 1] : 0.0;
      spatial_contrib[i] = spatial[spatial_group[i] - 1];
      eta[i] = X_beta[i] + re_contrib[i] + spatial_contrib[i];
    });

    draw_nb_pg_weights(y, eta, r, omega, kappa);

    // 3. Update beta
    NumericVector offset(N);
    for (int i = 0; i < N; i++) {
      offset[i] = re_contrib[i] + spatial_contrib[i];
    }
    beta = update_beta_negbin(kappa, omega, X, offset, prior_beta_sd, r);

    // Recompute X_beta
    tulpa_parallel_for(team, N, [&](int i) {
      X_beta[i] = 0.0;
      for (int j = 0; j < p; j++) {
        X_beta[i] += X(i, j) * beta[j];
      }
    });

    // 4. Update random effects
    if (n_re_groups > 0) {
      NumericVector offset_re(N);
      for (int i = 0; i < N; i++) {
        offset_re[i] = X_beta[i] + spatial_contrib[i] - std::log(r);
      }

      double prior_prec = 1.0 / (sigma_re * sigma_re + 1e-10);
      NumericVector sum_omega(n_re_groups);
      NumericVector sum_resid(n_re_groups);

      pg_accumulate_stats(N, re_group.begin(), n_re_groups, omega.begin(),
                          kappa.begin(), offset_re.begin(),
                          sum_omega.begin(), sum_resid.begin());

      for (int g = 0; g < n_re_groups; g++) {
        double post_var = 1.0 / (sum_omega[g] + prior_prec);
        double post_mean = post_var * sum_resid[g];
        re[g] = R::rnorm(post_mean, std::sqrt(post_var));
      }

      // Exact half-Cauchy via the auxiliary-variable scheme, matching the
      // non-spatial negbin kernel (one prior, both kernels).
      SigmaReState sigma_state =
          update_sigma_re_negbin_hc(re, prior_sigma_re_scale, sigma_aux);
      if (std::isfinite(sigma_state.sigma_re)) {
        sigma_re = sigma_state.sigma_re;
        sigma_aux = sigma_state.aux;
      }

      // Update re_contrib
      for (int i = 0; i < N; i++) {
        re_contrib[i] = re[re_group[i] - 1];
      }
    }

    // 5. Update spatial effects (ICAR)
    NumericVector offset_spatial(N);
    for (int i = 0; i < N; i++) {
      offset_spatial[i] = X_beta[i] + re_contrib[i] - std::log(r);
    }

    // Sample the ICAR field, centred along its improper direction with the
    // mean absorbed into the intercept so eta is unchanged. The iid block
    // beside it is proper and is not centred.
    double spatial_mean = 0.0;
    tulpa::update_spatial_icar(kappa, omega, offset_spatial, spatial_group,
                               icar, tau, beta[0], prior_beta_sd, spatial,
                               spatial_mean);
    beta[0] += spatial_mean;
    tulpa_parallel_for(team, N, [&](int i) {
      X_beta[i] = 0.0;
      for (int j = 0; j < p; j++) {
        X_beta[i] += X(i, j) * beta[j];
      }
    });

    tau = tulpa::update_tau_icar(spatial, icar, tau, prior_sigma_spatial_U,
                                 prior_sigma_spatial_alpha);

    // Update spatial_contrib
    for (int i = 0; i < N; i++) {
      spatial_contrib[i] = spatial[spatial_group[i] - 1];
    }

    // 6. Update dispersion r
    for (int i = 0; i < N; i++) {
      eta[i] = X_beta[i] + re_contrib[i] + spatial_contrib[i];
    }
    r = update_r_negbin(y, eta, r, prior_r_shape, prior_r_rate);

    // Save the NB2 coefficients and log-mean predictor.
    if (const int save_idx = schedule.row(iter); save_idx >= 0) {
      beta_draws(save_idx, _) = beta;
      for (int g = 0; g < n_re_groups; g++) {
        re_draws(save_idx, g) = re[g];
      }
      for (int s = 0; s < n_spatial_units; s++) {
        spatial_draws(save_idx, s) = spatial[s];
      }
      sigma_re_draws[save_idx] = sigma_re;
      tau_draws[save_idx] = tau;
      r_draws[save_idx] = r;
      log_prob_draws[save_idx] =
          negbin_log_lik(y, eta, r, 0.0) +
          pg_log_normal_iid(beta.begin(), p, prior_beta_sd) +
          (n_re_groups > 0
               ? pg_log_normal_iid(re.begin(), n_re_groups, sigma_re) +
                 pg_log_halfcauchy(sigma_re, prior_sigma_re_scale)
               : 0.0) +
          pg_log_icar(spatial.begin(), icar, tau) +
          log_prior_tau_pc<double>(tau, prior_sigma_spatial_U, prior_sigma_spatial_alpha) +
          negbin_log_prior_r(r, prior_r_shape, prior_r_rate);

      if (store_eta) {
        for (int i = 0; i < N; i++) {
          eta_draws(save_idx, i) = eta[i];
        }
      }
    }

    // Progress
    if (verbose && (iter + 1) % 500 == 0) {
      Rcpp::Rcout << "Iteration " << (iter + 1) << "/" << n_iter
                  << " (r=" << r << ", tau=" << tau << ")" << std::endl;
    }

    if ((iter + 1) % 100 == 0) {
      Rcpp::checkUserInterrupt();
    }
  }

  return List::create(
    Named("beta") = beta_draws,
    Named("re") = re_draws,
    Named("spatial") = spatial_draws,
    Named("sigma_re") = sigma_re_draws,
    Named("tau") = tau_draws,
    Named("r") = r_draws,
    Named("eta") = eta_draws,
    Named("log_prob") = log_prob_draws
  );
}

} // namespace tulpa

// ---------------------------------------------------------------------
// R exports
// ---------------------------------------------------------------------

// [[Rcpp::export]]
Rcpp::List cpp_pg_negbin_gibbs(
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
) {
  return tulpa::pg_negbin_gibbs(
    y, X, group, n_groups, n_iter, n_warmup, thin,
    prior_beta_sd, prior_sigma_scale, prior_r_shape, prior_r_rate, r_init,
    store_eta, verbose, n_threads
  );
}


// [[Rcpp::export]]
Rcpp::List cpp_pg_negbin_gibbs_spatial(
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
) {
  return tulpa::pg_negbin_gibbs_spatial(
    y, X, re_group, n_re_groups, spatial_group, n_spatial_units,
    adj_list, n_neighbors, n_iter, n_warmup, thin,
    prior_beta_sd, prior_sigma_re_scale, prior_sigma_spatial_U, prior_sigma_spatial_alpha,
    prior_r_shape, prior_r_rate, r_init, store_eta, verbose, n_threads
  );
}
