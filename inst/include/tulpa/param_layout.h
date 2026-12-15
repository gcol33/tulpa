#ifndef TULPA_PARAM_LAYOUT_H
#define TULPA_PARAM_LAYOUT_H

#include <vector>
#include "tulpa/types.h"

namespace tulpa {

// ============================================================================
// ParamLayout: maps named parameter blocks to positions in the flat
// parameter vector used by samplers.
//
// === Index convention ===
// All `*_start` / `*_end` pairs use a HALF-OPEN [start, end) interval.
// `*_end` is EXCLUSIVE: it is the index of the first slot AFTER the
// block, equivalent to start + size. Iterate as
//     for (int j = block_start; j < block_end; ++j) { ... }
// and read the block size as `block_end - block_start`. Adjacent blocks
// satisfy `block_A.end == block_B.start`, e.g. `beta_zi_end ==
// extra_offset` when ZI is followed directly by model-specific extras.
// This is by design — it does NOT mean the two blocks alias the same
// slot. Downstream packages that consume tulpa's layout MUST treat
// every `*_end` field as exclusive.
//
// Sentinel: a block that is absent has `start == end == -1`.
//
// Generic multi-process layout:
//   [process_0_beta | process_1_beta | ... | re_params | spatial_params |
//    temporal_params | svc_params | tvc_params | st_params | zi_params |
//    oi_params | latent_params | model_extra_params]
//
// Model-specific scalars (overdispersion / shape / sigma) sit in the
// extra-parameter block at extra_offset; ratio models live in tulpaRatio
// and ride the generic LikelihoodSpec interface.
// ============================================================================
struct ParamLayout {
    int total_params = 0;

    // ================================================================
    // GENERIC MULTI-PROCESS LAYOUT
    // Always used: there is no alternative layout.
    // ================================================================
    std::vector<int> process_beta_start;
    std::vector<int> process_beta_count;
    int extra_offset = -1;          // Model-specific extra parameters
    int n_extra_params = 0;

    // ================================================================
    // RANDOM EFFECTS
    // ================================================================
    bool has_re = false;
    int log_sigma_re_idx = -1;      // Legacy: index for single RE term
    int re_start = -1, re_end = -1; // Legacy: bounds for single RE term

    // Multi-term RE layout
    std::vector<int> log_sigma_re_multi;    // Index of log_sigma_re for each term
    std::vector<int> re_start_multi;        // Start index for each RE term
    std::vector<int> re_end_multi;          // End index for each RE term

    // Random slopes layout
    bool has_re_slopes = false;
    bool has_re_correlated_slopes = false;
    std::vector<int> re_n_coefs_multi;
    std::vector<bool> re_correlated_multi;
    std::vector<std::vector<int>> log_sigma_re_slopes;
    std::vector<int> chol_re_start_multi;
    std::vector<int> chol_re_end_multi;

    // ================================================================
    // SPATIAL
    // ================================================================
    bool has_spatial = false;
    bool is_bym2 = false;
    bool is_gp = false;
    bool is_icar_collapsed = false;
    bool is_bym2_collapsed = false;
    bool is_gp_collapsed = false;
    bool is_multiscale_gp = false;
    bool is_hsgp = false;
    bool is_car_proper = false;          // Proper CAR (rho estimated)

    int log_tau_spatial_idx = -1;
    int spatial_start = -1, spatial_end = -1;

    // BYM2 extras
    int log_sigma_bym2_idx = -1;
    int logit_rho_bym2_idx = -1;
    int theta_bym2_start = -1, theta_bym2_end = -1;

    // Proper CAR extra: logit-transformed rho (rho ∈ (rho_lower, rho_upper))
    int logit_rho_car_idx = -1;

    // GP spatial parameters
    int log_sigma2_gp_idx = -1;
    int log_phi_gp_idx = -1;
    int gp_w_start = -1, gp_w_end = -1;

    // Multi-scale GP parameters
    int log_sigma2_gp_local_idx = -1;
    int log_phi_gp_local_idx = -1;
    int log_sigma2_gp_regional_idx = -1;
    int log_phi_gp_regional_idx = -1;
    int gp_local_start = -1, gp_local_end = -1;
    int gp_regional_start = -1, gp_regional_end = -1;

    // HSGP parameters
    int log_sigma2_hsgp_idx = -1;
    int log_lengthscale_hsgp_idx = -1;
    int hsgp_beta_start = -1, hsgp_beta_end = -1;

    // SPDE parameters.
    //
    // When data.spde_data.joint_hypers == true (joint-NUTS mode), the latent
    // block params[spde_w_start..spde_w_end) holds the *non-centered* draws
    // z, and log_kappa_spde_idx / log_tau_spde_idx are allocated immediately
    // after. The field w = L^{-T}(theta) z is computed downstream from
    // (z, log_kappa, log_tau) inside initialize_generic_state and stashed
    // on state.spde_w for the eta path. The prior is unit Gaussian on z
    // plus a PC prior (Fuglstad et al. 2019) on (range, sigma) expressed in
    // (log_kappa, log_tau).
    //
    // When data.spde_data.joint_hypers == false (legacy fixed-hyper mode,
    // e.g. the inner Laplace inside cpp_nested_laplace_spde), the block
    // the field slots hold w directly, or z when nc_fixed is true.
    // The hyperparameter slots stay at -1; Q is built once at ModelData setup from the fixed (kappa,
    // tau_spde) on SpdeModelData and reused every gradient call.
    bool is_spde = false;
    int spde_w_start = -1, spde_w_end = -1;
    int log_kappa_spde_idx = -1;
    int log_tau_spde_idx   = -1;

    // ================================================================
    // TEMPORAL
    // ================================================================
    bool has_temporal = false;
    bool is_ar1 = false;
    bool is_temporal_gp = false;
    bool has_multiscale_temporal = false;

    int log_tau_temporal_idx = -1;
    int logit_rho_ar1_idx = -1;
    int temporal_start = -1, temporal_end = -1;

    // Temporal GP parameters
    int log_sigma2_temporal_gp_idx = -1;
    int logit_phi_temporal_gp_idx = -1;

    // Multi-scale temporal parameters
    int log_sigma2_trend_idx = -1;
    int log_sigma2_seasonal_idx = -1;
    int log_sigma2_short_idx = -1;
    int logit_rho_short_idx = -1;
    int trend_start = -1, trend_end = -1;
    int seasonal_start = -1, seasonal_end = -1;
    int short_term_start = -1, short_term_end = -1;

    // ================================================================
    // ZERO-INFLATION
    // ================================================================
    bool has_zi = false;
    int beta_zi_start = -1, beta_zi_end = -1;

    // ================================================================
    // ONE-INFLATION
    // ================================================================
    bool has_oi = false;
    int beta_oi_start = -1, beta_oi_end = -1;

    // ================================================================
    // SVC
    // ================================================================
    bool has_svc = false;
    int log_sigma2_svc_start = -1, log_sigma2_svc_end = -1;
    int log_phi_svc_start = -1, log_phi_svc_end = -1;
    int svc_w_start = -1, svc_w_end = -1;

    // ================================================================
    // LATENT FACTORS
    // ================================================================
    bool has_latent = false;
    int log_sigma_latent_start = -1, log_sigma_latent_end = -1;
    int latent_factor_start = -1, latent_factor_end = -1;
    int latent_loading_start = -1, latent_loading_end = -1;

    // ================================================================
    // SPATIOTEMPORAL INTERACTION
    // ================================================================
    bool has_spatiotemporal = false;
    bool is_st_gp = false;
    bool is_st_hsgp = false;

    int log_tau_st_idx = -1;
    int log_tau_st2_idx = -1;
    int logit_rho_st_idx = -1;
    int log_phi_st_space_idx = -1;
    int log_phi_st_time_idx = -1;
    int st_delta_start = -1, st_delta_end = -1;

    // HSGP-ST parameters
    int log_sigma2_st_hsgp_idx = -1;
    int log_lengthscale_st_hsgp_idx = -1;

    // ================================================================
    // TVC
    // ================================================================
    bool has_tvc = false;
    // RW1 / RW2 / AR1: a log-precision per coefficient, plus AR1's correlation.
    int log_tau_tvc_start = -1, log_tau_tvc_end = -1;
    int logit_rho_tvc_start = -1, logit_rho_tvc_end = -1;
    // GP: an amplitude and a lengthscale per coefficient, on the same
    // coordinates the single temporal GP samples them on (a log-variance and a
    // logit onto the declared bounds). Named apart from the tau / rho pair
    // above rather than reusing it, because a `log_tau_tvc[j]` holding a
    // log-variance is a parameter whose name does not say what it is.
    int log_sigma2_tvc_gp_start = -1, log_sigma2_tvc_gp_end = -1;
    int logit_phi_tvc_gp_start = -1, logit_phi_tvc_gp_end = -1;
    int tvc_w_start = -1, tvc_w_end = -1;
};

} // namespace tulpa

#endif // TULPA_PARAM_LAYOUT_H
