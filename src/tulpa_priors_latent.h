// tulpa_priors_latent.h
// Sliced from tulpa_priors.h. Include via "tulpa_priors.h" or directly.
//
// Prerequisite: ModelData and ParamLayout must be defined before this
// header (normally via hmc_sampler.h).

#ifndef TULPA_PRIORS_LATENT_H
#define TULPA_PRIORS_LATENT_H

#include <vector>
#include <cmath>
#include "autodiff_utils.h"
#include <tulpa/bilinear_factor.h>

namespace tulpa {
namespace priors {

using namespace math;

// ============================================================================
// 10. Latent factors prior
// ============================================================================

template<typename T>
T compute_latent_prior(const std::vector<T>& params, const ModelData& data,
                        const ParamLayout& layout, std::vector<T>& latent_eta,
                        std::vector<std::vector<T>>& process_eta)
{
    T log_post = T(0.0);

    if (layout.has_latent && data.latent_n_factors > 0) {
        int K = data.latent_n_factors;
        int N = data.N;

        if (data.latent_bilinear) {
            const int P = data.latent_loading_processes;
            const T* theta = params.data() + layout.latent_loading_start;
            const T* raw = params.data() + layout.latent_factor_start;
            std::vector<T> loadings, scores;
            bilinear::loadings(theta, P, K, loadings);
            bilinear::constrain_scores(raw, N, K,
                static_cast<bilinear::LatentConstraint>(data.latent_constraint), scores);
            log_post = bilinear::loadings_log_prior(theta, P, K,
                data.latent_sigma_prior_rate, data.latent_offdiag_sd)
                + bilinear::scores_log_prior(raw, N * K);
            process_eta.assign(P, std::vector<T>(N, T(0.0)));
            for (int p = 0; p < P; ++p) for (int i = 0; i < N; ++i)
                for (int k = 0; k < K; ++k)
                    process_eta[p][i] = process_eta[p][i] + loadings[p * K + k] * scores[i * K + k];
            return log_post;
        }

        // Sigma-scale factors: eta_i += sum_k sigma_k f_ik, the scores pinned
        // by the constraint and each sigma_k ~ Exponential(rate) (PC prior).
        const auto constraint =
            static_cast<bilinear::LatentConstraint>(data.latent_constraint);
        const T* raw = params.data() + layout.latent_factor_start;
        std::vector<T> scores;
        bilinear::constrain_scores(raw, N, K, constraint, scores);
        std::vector<T> sigma(K);
        for (int k = 0; k < K; k++) {
            const T log_sigma = params[layout.log_sigma_latent_start + k];
            sigma[k] = safe_exp(log_sigma);
            log_post = log_post + bilinear::exponential_log_scale_log_prior(
                log_sigma, data.latent_sigma_prior_rate);
        }
        log_post = log_post +
            bilinear::pinned_scores_log_prior(raw, scores, N, K, constraint);
        latent_eta.assign(N, T(0.0));
        for (int i = 0; i < N; i++)
            for (int k = 0; k < K; k++)
                latent_eta[i] = latent_eta[i] + scores[i * K + k] * sigma[k];
    }

    return log_post;
}


} // namespace priors
} // namespace tulpa

#endif // TULPA_PRIORS_LATENT_H
