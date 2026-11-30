// hmc_svc.h
// Spatially-Varying Coefficients (SVC) with NNGP approximation
// Implements Nearest Neighbor Gaussian Process for scalable GP inference

#ifndef TULPA_HMC_SVC_H
#define TULPA_HMC_SVC_H

#define _USE_MATH_DEFINES  // For M_PI on Windows
#include <vector>
#include <cmath>
#include <algorithm>
#include <Rcpp.h>
#include "tulpa/sum_to_zero.h"  // s2z_centre_blocks
#include "tulpa/svc_data.h"
#include "tulpa/types.h"
#include "tulpa/cov_kernel.h"  // the kernels themselves, shared with every other path
#include "linalg_fast.h"  // shared small-dense Cholesky / NNGP solve core
#include "nngp_cond.h"    // shared Vecchia conditional kernel (factor/krige/floor)

// Fallback definition of M_PI if not provided by <cmath>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace tulpa_svc {

using tulpa::CovType;
using tulpa::SVCData;

// Default SVC conditioning uses a covariance nugget. Each field can declare
// separate neighbour regularization, marginal nugget and variance-floor policy.
constexpr double kSvcJitter = tulpa::SVC_DEFAULT_NUGGET;
constexpr double kSvcVarFloor = tulpa::SVC_DEFAULT_VARIANCE_FLOOR;
inline tulpa_nngp::VarFloor svc_floor_mode(const SVCData& data) {
  return data.blend_variance_floor ? tulpa_nngp::VarFloor::Blend : tulpa_nngp::VarFloor::Clamp;
}


// -----------------------------------------------------------------------------
// Covariance functions
// -----------------------------------------------------------------------------

// The kernels themselves live in tulpa/cov_kernel.h, which the Laplace NNGP
// scatter, the Polya-Gamma sweep and the field predictor read too, so one
// cov_type code names one kernel on every path. The names are pulled in here
// unchanged so existing tulpa_svc:: call sites read the same.
using tulpa::cov_exponential;
using tulpa::cov_matern32;
using tulpa::cov_matern52;
using tulpa::cov_gaussian;
using tulpa::cov_spherical;

inline double compute_cov(double d, double sigma2, double phi, CovType cov_type) {
  return tulpa::cov_value(d, sigma2, phi, cov_type);
}

// -----------------------------------------------------------------------------
// NNGP likelihood computation
// -----------------------------------------------------------------------------

// Compute NNGP log-likelihood for a single SVC term
// w: vector of SVC values at each location (length n_obs)
// sigma2: spatial variance
// phi: spatial range parameter
// Returns log p(w | sigma2, phi) under NNGP approximation
template<typename T, typename Covariance>
inline T nngp_field_log_density(
    const std::vector<T>& w,
    const T& sigma2,
    const T& phi,
    const SVCData& svc_data,
    Covariance covariance
) {
    int N = svc_data.n_obs;
    int nn = svc_data.nn;

    // An empty field has no location to condition on.
    if (N == 0) return T(0.0);
    if (N < 0 || nn < 0) return T(-INFINITY);
    const auto slots = static_cast<std::size_t>(N) * nn;
    if ((int)svc_data.nn_order.size() < N) return T(-INFINITY);
    if (svc_data.nn_idx.size() < slots) return T(-INFINITY);
    if (svc_data.nn_dist.size() < slots) return T(-INFINITY);
    if ((int)w.size() < N) return T(-INFINITY);
    if (svc_data.coords.size() < 2 * static_cast<std::size_t>(N)) return T(-INFINITY);

    T log_lik = T(0.0);

    // First observation: marginal N(0, sigma2)
    int first_idx = svc_data.nn_order[0];
    if (first_idx < 0 || first_idx >= N) return T(-INFINITY);
    log_lik = log_lik + tulpa_nngp::marginal_log_density(w[first_idx], sigma2, svc_data.marginal_nugget);

    // Remaining observations: conditional on neighbors
    for (int i = 1; i < N; i++) {
        int obs_idx = svc_data.nn_order[i];
        if (obs_idx < 0 || obs_idx >= N) return T(-INFINITY);

        // Count actual neighbors (early observations have fewer), through the
        // same left-packed scan used by the analytic gradient.
        const int n_neighbors = nn == 0 ? 0 : tulpa_nngp::nngp_row_neighbours(
            svc_data.nn_idx.data() + (std::size_t)i * nn, /*stride=*/1, nn,
            (int)svc_data.nn_order.size());

        if (n_neighbors == 0) {
            // No neighbors: marginal
            log_lik = log_lik + tulpa_nngp::marginal_log_density(w[obs_idx], sigma2, svc_data.marginal_nugget);
            continue;
        }

        // Build covariance vector c(s_i, s_{N(i)}) and matrix C(s_{N(i)}, s_{N(i)})
        std::vector<T> c_vec(n_neighbors);
        std::vector<T> C_mat(n_neighbors * n_neighbors);

        // c_vec: covariances between obs i and its neighbors
        for (int j = 0; j < n_neighbors; j++) {
            const std::size_t nn_flat_idx = static_cast<std::size_t>(i) * nn + j;
            double d = svc_data.nn_dist[nn_flat_idx];
            c_vec[j] = covariance(d, sigma2, phi, svc_data.cov_type);
        }

        // Resolve each neighbour slot to its location once. nngp_row_neighbours
        // has already bounded the nn_order lookup; what remains to check is the
        // value it returns, which indexes coords and w.
        std::vector<int> nb_loc(n_neighbors);
        for (int j = 0; j < n_neighbors; j++) {
            const int loc = svc_data.nn_order[svc_data.nn_idx[static_cast<std::size_t>(i) * nn + j] - 1];
            if (loc < 0 || loc >= N) return T(-INFINITY);
            nb_loc[j] = loc;
        }

        // C_mat: covariances among neighbors
        for (int j1 = 0; j1 < n_neighbors; j1++) {
            for (int j2 = 0; j2 < n_neighbors; j2++) {
                if (j1 == j2) {
                    C_mat[j1 * n_neighbors + j2] = sigma2;
                } else {
                    // Distance between neighbors (fixed, not dependent on
                    // params). SVCData::coords is a flat stride-2 buffer, so
                    // the two columns are the whole domain here.
                    double dx = svc_data.coords[2ULL * nb_loc[j1]] -
                                svc_data.coords[2ULL * nb_loc[j2]];
                    double dy = svc_data.coords[2ULL * nb_loc[j1] + 1] -
                                svc_data.coords[2ULL * nb_loc[j2] + 1];
                    double d12 = std::sqrt(dx * dx + dy * dy);
                    C_mat[j1 * n_neighbors + j2] = covariance(d12, sigma2, phi, svc_data.cov_type);
                }
            }
        }

        // Condition at the field's declared nuggets and variance floor.
        std::vector<T> w_nb(n_neighbors);
        for (int j = 0; j < n_neighbors; j++) w_nb[j] = w[nb_loc[j]];
        T cond_mean, cond_var;
        if (!tulpa_nngp::cond_moments(C_mat, c_vec, w_nb, n_neighbors, sigma2,
                                      svc_data.marginal_nugget, svc_data.variance_floor,
                                      tulpa_svc::svc_floor_mode(svc_data),
                                      cond_mean, cond_var, svc_data.neighbor_jitter)) {
            return T(-INFINITY);
        }
        log_lik = log_lik + tulpa_nngp::cond_log_density(w[obs_idx], cond_mean,
                                                         cond_var);
    }

    return log_lik;
}

inline double nngp_log_lik(
    const std::vector<double>& w,
    double sigma2,
    double phi,
    const SVCData& svc_data
) {
  return nngp_field_log_density(w, sigma2, phi, svc_data, compute_cov);
}

// -----------------------------------------------------------------------------
// SVC contribution to linear predictor
// -----------------------------------------------------------------------------

// The linear predictor contribution and the level identification that goes with
// it are templated in hmc_svc_autodiff.h (compute_svc_eta / svc_center_eta):
// (sigma2, phi) are sampled, so every path through them carries an AD scalar
// and a plain-double copy would only be a second version of the same function.

// -----------------------------------------------------------------------------
// Prior on GP hyperparameters
// -----------------------------------------------------------------------------

// Log prior for phi (range parameter): Uniform or exponential
inline double log_prior_phi(double phi, double lower, double upper) {
  // Uniform(lower, upper)
  if (phi < lower || phi > upper) return -INFINITY;
  return -std::log(upper - lower);
}

// Parse covariance type from string
inline CovType parse_cov_type(const std::string& cov_str) {
  static const tulpa::EnumEntry<CovType> table[] = {
    {"exponential", CovType::EXPONENTIAL},
    {"matern", CovType::MATERN32}, {"matern32", CovType::MATERN32},
    {"matern52", CovType::MATERN52},
    {"gaussian", CovType::GAUSSIAN}, {"spherical", CovType::SPHERICAL}
  };
  return tulpa::parse_enum(cov_str, table, CovType::EXPONENTIAL);
}

// -----------------------------------------------------------------------------
// Gradient computation for SVC parameters (for hand-coded HMC gradients)
// -----------------------------------------------------------------------------

} // namespace tulpa_svc

#endif // TULPA_HMC_SVC_H
