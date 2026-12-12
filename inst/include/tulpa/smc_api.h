// smc_api.h
// Cross-package SMC API for model packages (tulpaGlmm, tulpaObs, tulpaRatio).
//
// SMC runs a particle population through a tempering schedule to the
// posterior. The model package builds a populated ModelData and ParamLayout,
// supplies an `init` vector (where the reference q the population is drawn
// from is built: see below), and optionally supplies a domain-specific
// `SmcMutationFn` mutation kernel.
//
// q is not the prior -- proper prior draws need per-prior closed-form
// samplers tulpa lacks generically -- and a population drawn from it cannot
// simply be tempered in the likelihood as if it were (gcol33/tulpa#876):
//   * Without a kernel (nullptr), the population tempers along the bridge
//     q^(1 - beta) (p L)^beta, mutated by a built-in HMC kernel preconditioned
//     by the population covariance, so beta = 1 is the posterior whatever q is.
//     q is fitted to the posterior first: a Pathfinder normal approximation
//     climbed from `init` starts a pass on a quarter of the particles, and a
//     multivariate t on the moments of that pass's final population is the q
//     of the run that reports.
//   * With a kernel, whose target is log_prior + beta * log_lik, q is
//     N(init, prior_sigma^2 I) and the population is first importance-
//     corrected from it to the prior (weights p / q, resampled, then mutated
//     at beta = 0) and tempered in L alone. That correction is exact but
//     degrades when q is far from the prior.
// SMCShimResult::log_evidence is log p(y): the path's running log Z plus the
// normalizing constants the tempered prior and likelihood leave out. It comes
// back NaN whenever one of those constants is not known to the engine: a
// consumer-package likelihood (only the built-in families' log-likelihood is
// known to be a full log-density), a spec's extra_prior, or a latent block
// whose prior normalizer the engine does not carry.
//
// With bridge_end = b < 1 either path passes through the tempered posterior
// p L^b exactly, and the equally weighted population there comes back in
// SMCShimResult::tempered_particles. At b = 1 / log(n) those are the draws
// Watanabe's WBIC averages the model package's own normalized log-likelihood
// over: WBIC = -mean_s sum_i log p(y_i | theta_s). b = 1 records nothing and
// runs the plain path.

#ifndef TULPA_SMC_API_H
#define TULPA_SMC_API_H

#include <R_ext/Rdynload.h>
#include "model_data.h"
#include "param_layout.h"
#include "nuts_api.h"  // for check_abi_version()

namespace tulpa {

// ----------------------------------------------------------------------------
// Flat result shape: particles row-major (n_particles x n_params),
// per-particle log-weights, and the SMC log-evidence estimate.
// Caller owns the buffers via free_buffers().
// ----------------------------------------------------------------------------
struct SMCShimResult {
    int n_particles = 0;
    int n_params = 0;
    double* particles = nullptr;     // [n_particles * n_params] row-major
    double* log_weights = nullptr;   // [n_particles]
    double  log_evidence = 0;  // log p(y), or NaN (see above)
    int     success = 0;       // 0 / 1
    char    error_msg[256]{};
    // The population at the tempered posterior p L^tempered_beta, row-major
    // (n_tempered x n_params); nullptr, 0 and NaN when bridge_end = 1.
    double* tempered_particles = nullptr;
    int     n_tempered = 0;
    double  tempered_beta = 0;

    void free_buffers() {
        if (particles)   { delete[] particles;   particles   = nullptr; }
        if (log_weights) { delete[] log_weights; log_weights = nullptr; }
        if (tempered_particles) {
            delete[] tempered_particles;
            tempered_particles = nullptr;
        }
    }
};

// ----------------------------------------------------------------------------
// Pluggable mutation kernel
//   The kernel must mutate `theta` in place targeting
//   log_prior + beta * log_lik. tulpa supplies a per-call rng_seed so
//   the kernel can build a deterministic std::mt19937 inside.
// ----------------------------------------------------------------------------
typedef void (*SmcMutationFn)(
    double* theta, int n_params, double beta,
    const ModelData* data, const ParamLayout* layout,
    unsigned int rng_seed, void* user_data);

// ----------------------------------------------------------------------------
// SMC fit signature:
//   - n_particles   : population size (e.g. 500-2000).
//   - min_moves,
//     max_moves     : bounds on the move steps applied to the population per
//                     temperature change; in between, the count is set by
//                     the population autocorrelation rule of Buchholz,
//                     Chopin and Jacob (2021, Algorithm 3). min_moves ==
//                     max_moves is a fixed count.
//   - ess_threshold : each temperature step is sized so the reweighted ESS
//                     is threshold * n_particles (e.g. 0.5).
//   - prior_sigma   : with a kernel, the SD of the reference q around
//                     `init`; without one, 1 / prior_sigma^2 floors the
//                     curvature of the Pathfinder approximation.
//   - mutation      : optional pluggable mutation kernel. Pass nullptr
//                     to use the built-in HMC kernel on the bridge.
//   - user_data     : opaque pointer forwarded to `mutation`.
//   - bridge_end    : likelihood power in (0, 1] the path passes through and
//                     records the population at; 1 for none.
// ----------------------------------------------------------------------------
typedef void (*SmcFitFn)(
    const ModelData* data,
    const ParamLayout* layout,
    const double* init,
    int n_params,
    int n_particles,
    int min_moves,
    int max_moves,
    double ess_threshold,
    double prior_sigma,
    SmcMutationFn mutation,
    void* user_data,
    unsigned int seed,
    int verbose,
    double bridge_end,
    SMCShimResult* result_out
);

inline SmcFitFn get_smc_fit_fn() {
    static SmcFitFn fn = nullptr;
    if (!fn) {
        check_abi_version();
        fn = (SmcFitFn)R_GetCCallable("tulpa", "tulpa_smc_fit");
    }
    return fn;
}

} // namespace tulpa

#endif // TULPA_SMC_API_H
