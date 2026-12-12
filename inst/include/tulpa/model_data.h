#ifndef TULPA_MODEL_DATA_H
#define TULPA_MODEL_DATA_H

#include <atomic>
#include <vector>
#include "tulpa/range_prior.h"
#include "tulpa/orthogonal_projection.h"
#include <cstdint>
#include <utility>
#include <cmath>
#include <stdexcept>
#include "tulpa/types.h"
#include "tulpa/graph_components.h"
#include "tulpa/gp_data.h"
#include "tulpa/hsgp_data.h"
#include "tulpa/temporal_data.h"
#include "tulpa/svc_data.h"
#include "tulpa/tvc_data.h"
#include "tulpa/st_data.h"
#include "tulpa/restricted_slopes.h"
#include "tulpa/spde_model_data.h"

namespace tulpa {

// ============================================================================
// ABI version — bump on ANY change to an exported struct layout or to the
// registered-callable surface (added / removed / re-signed callables).
// Downstream packages check this at first NUTS use via check_abi_version()
// (<tulpa/nuts_api.h>) and must be rebuilt after a bump. Record every bump
// in the changelog below so the layout <-> version invariant stays auditable.
//
// 20 -> 21: added `tulpa_register_tgmrf` registered C callable + the
// process-global TgmrfSpec registry that backs `tgmrf_cpp()` (P7). New
// callable; existing layouts unchanged.
//
// 22 -> 23: appended `inv_metric_out` + `final_position` to NUTSResult
// so callers can resume / warm-start a chain. NUTSResult
// layout grew (two trailing pointers); NUTSFn signature unchanged.
//
// 23 -> 24: added the `tulpa_run_nuts_chains` registered C callable
// (multi-chain OpenMP across-chain runner). New callable
// only; no struct layout change (NUTSResult / NUTSFn unchanged).
//
// 24 -> 25: collapsed the 15 spatio-temporal nested-Laplace callables
// (`tulpa_nested_laplace_st_<spatial>_<temporal>`) to 5 per-spatial entries
// (`tulpa_nested_laplace_st_{icar,car_proper,bym2,hsgp,nngp}`) that select the
// temporal kernel at runtime via a `temporal_type` argument. Registered
// callables renamed + signatures changed (added const char* temporal_type,
// nullable rho_temporal_grid, int cyclic); the 15 NestedLaplaceSt*Fn typedefs
// became 5 NestedLaplaceSt<Spatial>Fn. No core struct layout change.
//
// 25 -> 26: removed the 8 family-enum single-point Laplace callables
// (`tulpa_laplace_mode_{dense,spatial,dense_multi_re,bym2,gp,multiscale_gp,
// multiscale_temporal,rsr}`) + their LaplaceMode*Fn typedefs. Dead surface:
// every consumer routes single-point Laplace through the LikelihoodSpec path
// (`tulpa_laplace_spec_*`). LaplaceShimResult is retained (shared with the
// spec shims). No core struct layout change.
//
// 26 -> 27: collapsed the 3 single-block temporal nested-Laplace callables
// (`tulpa_nested_laplace_{rw1,rw2,ar1}`) to one `tulpa_nested_laplace_temporal`
// that selects the kernel at runtime via a `temporal_type` argument (same
// make_temporal_ops registry the ST entries use); the 3 NestedLaplace{Rw1,Rw2,
// Ar1}Fn typedefs became one NestedLaplaceTemporalFn. No core struct layout
// change.
//
// 27 -> 28: added `field_coef` (default 1.0) to `JointArm`
// (src/laplace_newton_joint.h) so each arm in a joint fit can carry a
// per-arm constant multiplier on its field amplitude. Replaces the binary
// donor / copy-arm dichotomy with a per-arm scalar coefficient, while the
// existing `copy = list(arm, alpha_grid)` API desugars cleanly via
// `responses[[X]]$field_coef = list(name = "alpha", grid = G)`.
//
// 28 -> 29: added the `tulpa_register_cell_coupling` registered C callable
// (signature `tulpa::RegisterCellCouplingFn` in <tulpa/cell_coupling.h>)
// + the process-global CellCouplingSpec registry that backs the new
// `tulpa_nested_laplace_joint(cell_coupling = "<name>")` argument.
// New callable + new R-side argument; no struct layout change.
//
// 29 -> 30: added `coupled` (bool) + `cell_obs_map` (IntegerVector) to
// `JointArm` (src/laplace_newton_joint.h) and the inner-Newton dense
// per-cell branch that dispatches coupled arms to the registered
// CellCouplingSpec's `evaluate_cell`.
//
// 30 -> 31: added the `CurvatureMode` enum + `CellDerivs.curvature` field
// (<tulpa/cell_coupling.h>) backing `control$hessian = "fisher"`
// (complete-data Fisher step curvature for the joint coupled Newton).
// CellDerivs layout grew by one trailing field.
//
// 31 -> 32: joint nested-Laplace multi-copy / svc-areal coupling work
// (JointArm surface growth in the joint solvers); precautionary bump for
// consumers driving the coupling shims.
// 32 -> 33: n_spatial_components added to ModelData so the sampler ICAR/BYM2/ST
// rank normalizer counts connected components (S - k), matching the Laplace
// path, instead of assuming a single component (S - 1).
// 33 -> 34: added gp_phi_prior_U / gp_phi_prior_alpha and svc_phi_prior_U /
// svc_phi_prior_alpha -- the PC range-prior anchors for the GP and SVC NNGP
// paths, replacing the Uniform-behind-a-wall range prior. Also grew
// LikelihoodSpec by extra_prior_arena (see likelihood.h).
// 34 -> 35: added car_adj_eigenvalues -- the eigenvalues of the symmetric
// normalized adjacency D^{-1/2} W D^{-1/2}, precomputed so the generic-NUTS
// CAR_proper log-prior evaluates the differentiable log-determinant
// log|D - rho W| = const + sum_i log(1 - rho * mu_i) in closed form rather
// than a per-gradient Cholesky (c).
// 35 -> 36: added ar1_rho_prior_a / ar1_rho_prior_b -- the Beta(a, b) prior on
// u = (rho + 1)/2 for the AR1 autocorrelation, wiring temporal_ar1(rho_prior=).
// Default (1, 1) reproduces the previous Uniform(-1, 1) prior.
// 36 -> 37: added spatial_partition (GraphPartition, <tulpa/graph_components.h>)
// so the sampler ICAR / BYM2 sum-to-zero augmentation pins each connected
// component's constant over that component's actual nodes rather than an
// equal-size contiguous split -- correct for a genuine disconnected map (a
// mainland plus islands, whose nodes need not be contiguous). ModelData grew
// one trailing container field in the spatial section.
// 37 -> 38: added svc_parameterization / msgp_parameterization (int,
// 0=centered/1=non-centered) alongside the existing gp_parameterization --
// the same field/hyperparameter funnel fix, extended to
// the SVC and multiscale-GP NNGP latent blocks. ModelData grew two trailing
// int fields (svc / multiscale-gp sections).
// 38 -> 39: MultiscaleGPData gained range_local_prior_alpha /
// range_regional_prior_alpha (double). The multi-scale range prior moved off a
// Uniform behind a hard -INFINITY box onto the per-scale PC prior the GP and
// SVC paths already use, anchored at each scale's declared lower bound
//.
// 39 -> 40: no layout or callable change. ModelData gained
// set_spatial_adjacency() and compute_param_layout now enforces the invariant
// it maintains -- a field whose partition does not describe its adjacency is
// rejected instead of silently pinning nothing. The bump
// is what turns a consumer built against 39, which assigns the CSR arrays and
// no partition, into a "rebuild required" at first NUTS use rather than an
// error about a C++ method its user never called.
// 40 -> 41: the spatiotemporal-GP range prior moved off a Uniform behind a hard
// -INFINITY box onto the per-axis PC prior the GP, SVC and multiscale-GP paths
// already use, anchored at each axis's declared lower bound. ModelData's
// st_phi_space_prior_upper / st_phi_time_prior_upper are replaced by
// st_phi_space_prior_alpha / st_phi_time_prior_alpha at the same slots.
// 42 -> 43: tulpa::CovType gained MATERN52 = 4, and every path that turns a
// cov_type code into a covariance now reads the one dispatch in
// tulpa/cov_kernel.h. The code a Matern nu = 2.5 request maps to therefore
// moves from 2 to 4: 2 was the Laplace NNGP scatter's private meaning for
// Matern 5/2 and the sampler's meaning for the Gaussian kernel at the same
// time, so a Matern-5/2 request handed to a sampler mode was fitted with
// exp(-(d/phi)^2) and a Matern-5/2 fit predicted with it too. A consumer
// passing a raw cov_type integer must re-read it against the enum; the bump is
// what makes that a "rebuild required" rather than a silently different kernel.
//
// 43 -> 44: a temporally-varying coefficient can evolve as a continuous-time
// GP (gcol33/tulpa#847). TVCData gained the distinct `time_values` and the
// kernel fields (`cov_type`, `nu`, `period`) that structure reads, ModelData
// gained the lengthscale bounds `tvc_gp_phi_prior_lower` / `_upper`, and
// ParamLayout gained the per-coefficient `log_sigma2_tvc_gp` /
// `logit_phi_tvc_gp` spans it samples them on. Three exported struct layouts
// change, so a model package linking against tulpa rebuilds.
//
// 44 -> 45: a BYM2 field on a disconnected graph is scaled per connected
// component in the samplers too (gcol33/tulpa#902). ModelData gained the
// trailing spatial-section container `bym2_node_prec`: one precision
// multiplier per node, constant within a component, (s_ref / s_c)^2 for a
// component of scale s_c against the reference `bym2_scale_factor`, and empty
// on a connected graph. The sampler previously refused such a graph because
// the one scalar could not carry it. SVCData gained `obs_to_loc`, so an NNGP
// varying-coefficient field lives on the distinct coordinates and rows that
// share a site read one field value; X_svc stays one row per observation.
// Before, duplicated coordinates were refused.
//
// 45 -> 46: the SMC entry can pass through the tempered posterior p L^b on its
// way to the posterior and return the population there, the draws WBIC
// averages over. `SmcFitFn` gained a `bridge_end` argument before
// `result_out`, and SMCShimResult gained the trailing `tempered_particles` /
// `n_tempered` / `tempered_beta`, so a package calling `tulpa_smc_fit`
// rebuilds.
//
// 46 -> 47: LikelihoodSpec gained the trailing `ll_eta_weights_fn`, the fused
// per-observation log-likelihood + IRLS weights the spec-driven Laplace path
// reads when a spec supplies it, so every package building a LikelihoodSpec
// rebuilds.
//
// 47 -> 48: `SmcFitFn` takes `min_moves, max_moves` in place of
// `n_mcmc_steps`: the move steps per temperature are set adaptively between
// the two bounds, so a package calling `tulpa_smc_fit` rebuilds.
//
// 48 -> 49: ModelData gained `ms_trend_parameterization`, `ms_trend_basis`
// and `ms_trend_slope` in the multi-scale temporal section, the non-centred
// multiscale trend, so every field after them moves.
//
// 49 -> 50: ModelData gained `hsgp_lengthscale_prior_U` / `_alpha` in the HSGP
// section: the spatial HSGP lengthscale carries the PC range prior the nested
// route puts on it, in place of a LogNormal(0, 1) on the standardized
// lengthscale, and the HSGP SVC term reads `svc_phi_prior_U` / `_alpha` for
// the same prior. It also gained `ms_short_parameterization` after
// `ms_trend_slope`, the non-centred multiscale short-term arm. Every field
// after either moves.
//
// 50 -> 51: ModelData gained `ms_seasonal_parameterization` and
// `ms_seasonal_basis` after `ms_short_parameterization`, the non-centred
// multiscale seasonal arm, so every field after them moves. The Gamma
// `tau_temporal_shape` / `tau_temporal_rate` on an RW1 / RW2 / AR1 field's
// precision became the PC anchors `temporal_sigma_prior_U` / `_alpha`.
// HSGPData gained `kernel` (squared exponential, Matern 3/2 or 5/2), the
// kernel whose spectral density an HSGP basis carries; HSGPData sits in
// ModelData four times, and the nested-Laplace HSGP shims take the kernel code
// as an argument.
//
// 64 -> 65: removed the registered callables `tulpa_nested_laplace_{icar,
// bym2, car_proper, temporal, nngp, hsgp, st_icar, st_car_proper, st_bym2,
// st_hsgp, st_nngp}` and their `get_nested_laplace_*_fn` getters in
// nested_laplace_api.h: every nested-Laplace grid fit runs on the joint
// driver. `tulpa_nested_laplace_spde` and NestedLaplaceShimResult are
// unchanged; no struct layout moves.
//
// 65 -> 66: ModelData gained the trailing `id_domain`. Each DLL compiling this
// header draws `unique_id` from its own counter, so a ModelData built in a
// model package and one built in the engine could carry the same id; a cache
// keyed on (address, unique_id) then read one model's state for the other.
// The pair (unique_id, id_domain) names one construction across DLLs, and the
// counter is atomic.
//
// ModelData lost `latent_shared` and `latent_scale`, which no engine path
// read: which processes carry the latent factors is `sharing.latent`, and the
// loading count is `latent_loading_processes`. REGroupOracle (aghq_oracle.h)
// gained a leading `abi_version`, which the engine checks before it uses an
// oracle a consumer package built.
// ============================================================================
constexpr int TULPA_ABI_VERSION = 66;

// ============================================================================
// Per-process design matrix and fixed effects (generic multi-process interface)
//
// LAYOUT RULE: append-only. Existing fields (X_flat, p) must keep their
// relative order so model packages compiled against an earlier ABI continue
// to bind correctly. New optional fields go at the end and default to safe
// no-ops (empty / zero).
// ============================================================================
struct ProcessData {
    std::vector<double> X_flat;  // Design matrix [N x p], row-major
    int p = 0;                    // Number of fixed effect columns

    // Optional per-process additive offset on the linear predictor.
    // When non-empty, must have length == ModelData::N. Added directly to
    // eta_k for this process before the likelihood sees it. Empty vector
    // means "no offset" (treated as zeros).
    std::vector<double> offset;
};

// ============================================================================
// Sharing specification: which latent components enter which processes
// ============================================================================
struct SharingSpec {
    std::vector<bool> spatial;
    std::vector<bool> temporal;
    std::vector<bool> re;
    std::vector<bool> latent;
    std::vector<bool> svc;
    std::vector<bool> tvc;
    std::vector<bool> st;
    std::vector<bool> zi;

    void init(int n_processes) {
        spatial.assign(n_processes, true);
        temporal.assign(n_processes, true);
        re.assign(n_processes, true);
        latent.assign(n_processes, true);
        svc.assign(n_processes, true);
        tvc.assign(n_processes, true);
        st.assign(n_processes, true);
        zi.assign(n_processes, false);
        if (n_processes > 0) zi[0] = true;
    }
};

// The engine's fixed-effect prior when a caller states none,
// beta_j ~ N(0, DEFAULT_SIGMA_BETA^2): weakly informative on the linear
// predictor's scale, the same prior every front door states
// (`.TULPA_PRIOR$beta_sd`, R/settings.R, which a test pins to this value).
// Every kernel default reads it, in the SD parameterization here and as a
// precision through DEFAULT_TAU_BETA (src/laplace_re_priors.h).
constexpr double DEFAULT_SIGMA_BETA = 2.5;

// ============================================================================
// ModelData: the core data container passed to all samplers
//
// STABILITY CONTRACT:
//   - Generic multi-process fields (n_processes, processes,
//     model_response_data, likelihood_spec, sharing) are STABLE.
//     Model packages depend on them.
//   - Shared infrastructure fields (spatial, temporal, RE, GP, etc.)
//     are STABLE.
//   - n_processes > 0 is the ONLY supported configuration. Ratio models
//     route through tulpaRatio's LikelihoodSpec.
//
// LAYOUT RULE: New fields go in the appropriate stable section.
//   Never insert fields before existing ones — append within sections.
//   Bump TULPA_ABI_VERSION when any field is added, removed, or reordered.
// ============================================================================
struct ModelData {
    // Unique ID for cache invalidation (incremented per construction). It is
    // unique within the DLL that constructed the object; id_domain names that
    // DLL.
    uint64_t unique_id;
    static inline std::atomic<uint64_t>& id_counter() {
        static std::atomic<uint64_t> counter{0};
        return counter;
    }
    static inline uint64_t next_id() { return id_counter().fetch_add(1) + 1; }
    ModelData() : unique_id(next_id()) {}

    // ================================================================
    // GENERIC MULTI-PROCESS INTERFACE
    // ================================================================
    int n_processes = 0;  // Must be > 0 after Phase D.
    std::vector<ProcessData> processes;
    void* model_response_data = nullptr;  // Opaque — owned by model package
    const void* likelihood_spec = nullptr; // Points to LikelihoodSpec (owned by caller)
    SharingSpec sharing;

    // ================================================================
    // DIMENSIONS
    // ================================================================
    int N = 0;  // Number of observations

    // ================================================================
    // RANDOM EFFECTS
    // ================================================================
    // Legacy single-term RE
    std::vector<int> re_group;          // 1-based group index (0 = no RE)
    int n_re_groups = 0;

    // Multi-term RE structure
    int n_re_terms = 0;
    std::vector<std::vector<int>> re_group_multi;   // [term][obs] -> group (1-based), legacy
    std::vector<int> re_group_multi_flat;            // [obs * n_re_terms + term], obs-major
    std::vector<int> re_n_groups_multi;              // Groups per term
    std::vector<int> re_offsets;                     // Offset in flattened RE param vector per term
    int total_re_groups = 0;

    // Random slopes
    bool has_re_slopes = false;
    bool has_re_correlated_slopes = false;
    std::vector<int> re_n_coefs;                     // Coefficients per group per term
    std::vector<std::vector<double>> re_slope_matrices; // [term] -> flattened [N x n_slopes]
    std::vector<int> re_n_slopes;                    // Slope variables per term
    std::vector<bool> re_correlated;                 // Correlated slopes per term
    std::vector<int> re_n_chol;                      // Cholesky params per term
    int total_re_params = 0;
    int total_sigma_params = 0;
    int total_chol_params = 0;
    // Per-term flag: does the block carry the implicit group intercept (coef 0)?
    // Empty (the common case) means "all terms have an intercept" — see
    // re_term_has_intercept(). When false, all re_n_coefs[t] coefficients are
    // slopes and there is no implicit z=1 column (lme4 `(0 + x | g)`).
    std::vector<int> re_has_intercept;

    // RE parameterization: 0 = centered, 1 = non-centered
    int re_parameterization = 1;

    // ================================================================
    // SPATIAL
    // ================================================================
    SpatialType spatial_type = SpatialType::NONE;
    std::vector<int> spatial_group;     // Maps obs to spatial unit (1-based)
    int n_spatial_units = 0;

    // ICAR / BYM2 / CAR_PROPER adjacency (CSR format)
    std::vector<int> adj_row_ptr;
    std::vector<int> adj_col_idx;
    std::vector<int> n_neighbors;
    double bym2_scale_factor = 1.0;
    // Connected components of the adjacency graph. The intrinsic (ICAR) rank is
    // n_spatial_units - n_spatial_components; the sampler rank normalizer uses
    // it so a disconnected graph does not bias tau. Set from the adjacency by
    // set_spatial_adjacency().
    int n_spatial_components = 1;
    // The component partition itself (graph_components.h): the sampler ICAR /
    // BYM2 augmentation pins each component's constant over that component's
    // actual nodes, not an equal-size contiguous split. Trivial (empty
    // comp_ptr) for a connected graph, but its `n` is the field length either
    // way. n_spatial_components == spatial_partition.n_components().
    GraphPartition spatial_partition;

    // Set an intrinsic areal field's adjacency together with the two quantities
    // that must agree with it. They are not independent inputs. A caller that
    // assigns the CSR arrays alone leaves spatial_partition default-constructed
    // at n = 0, whose n_components() is 0, so for_each_icar_component visits
    // nothing and the sum-to-zero augmentation pins no direction at all -- while
    // n_spatial_components keeps its own default of 1 and the rank normalizer
    // goes on crediting +0.5 log tau for that unapplied pin. The field's level
    // is then free (it random-walks, absorbed by the intercept via
    // icar_center_field, so the fit looks healthy) and tau is biased upward.
    // Deriving both here is what keeps penalty and rank in step.
    void set_spatial_adjacency(int n_units,
                               std::vector<int> row_ptr,
                               std::vector<int> col_idx,
                               std::vector<int> neighbors) {
        n_spatial_units = n_units;
        adj_row_ptr = std::move(row_ptr);
        adj_col_idx = std::move(col_idx);
        n_neighbors = std::move(neighbors);
        spatial_partition = graph_partition(
            n_spatial_units, adj_row_ptr.data(), adj_col_idx.data());
        n_spatial_components = spatial_partition.n_components();
    }

    // BYM2 per-component scaling (Freni-Sterrantino, Ventrucci & Rue 2018;
    // gcol33/tulpa#902). The structured field enters eta through the one
    // reference scale `bym2_scale_factor`, and each component's remaining
    // factor rides on phi's prior as a precision multiplier. Global centering
    // uses diag(bym2_node_prec) Q_aug, as the Laplace, nested-Laplace and Gibbs
    // kernels do. Component centering gives removed levels unit precision.
    // Constant
    // within a component, so the product stays symmetric; an isolated node's
    // multiplier gives its structured part unit variance. EMPTY on a connected
    // graph, where every multiplier is 1 and the unweighted path runs.
    std::vector<double> bym2_node_prec;

    void set_bym2_scaling(double scale, std::vector<double> precision) {
        if (!(scale > 0.0) || !std::isfinite(scale))
            throw std::invalid_argument("BYM2 scale must be finite and positive");
        if (!precision.empty()) {
            if (precision.size() != static_cast<size_t>(n_spatial_units))
                throw std::invalid_argument("BYM2 node_prec length must equal n_spatial_units");
            for (double value : precision)
                if (!(value > 0.0) || !std::isfinite(value))
                    throw std::invalid_argument("BYM2 node_prec must be finite and positive");
            for (int c = 0; c < spatial_partition.n_components(); ++c) {
                const int count = spatial_partition.size(c);
                const int* nodes = spatial_partition.nodes(c);
                const int first = nodes ? nodes[0] : 0;
                for (int j = 1; j < count; ++j)
                    if (precision[nodes ? nodes[j] : j] != precision[first])
                        throw std::invalid_argument("BYM2 node_prec must be constant within each connected component");
            }
        }
        bym2_scale_factor = scale;
        bym2_node_prec = std::move(precision);
    }

    // Proper CAR rho bounds (eigenvalue-derived, default to (0, 1))
    // Only used when spatial_type == CAR_PROPER.
    double car_rho_lower = 0.0;
    double car_rho_upper = 1.0;
    // Eigenvalues of the symmetric normalized adjacency D^{-1/2} W D^{-1/2}
    // (same spectrum as D^{-1} W). The generic-NUTS CAR_proper log-prior uses
    // them to evaluate the parameter-dependent part of the log-determinant,
    // sum_i log(1 - rho * mu_i), in autodiff-friendly closed form. Empty unless
    // spatial_type == CAR_PROPER on the sampler path.
    std::vector<double> car_adj_eigenvalues;

    // Precision mass matrix data (precomputed from Q)
    std::vector<double> spatial_Q_inv;  // (Q + lambda*I)^{-1}, column-major [S x S]
    std::vector<double> spatial_L_Q;    // Cholesky L of (Q + lambda*I), column-major [S x S]

    // GP spatial (single-scale NNGP)
    GPData gp_data;
    bool has_gp = false;
    double gp_sigma2_prior_U = 1.0;
    double gp_sigma2_prior_alpha = 0.01;
    // PC prior on the range: P(phi < gp_phi_prior_U) = gp_phi_prior_alpha.
    // phi is the range itself (every kernel is exp(-d / phi)), so the d = 2
    // density in pc_prior.h applies to it directly. -1.0 means unset; the R
    // layer requires the anchors rather than inventing them, matching the SPDE
    // field's prior_range contract.
    double gp_phi_prior_U = -1.0;
    double gp_phi_prior_alpha = -1.0;
    // 0 = centered: the GP prior places the NNGP density on params directly as
    // the field w. 1 = non-centered: params are z ~ N(0, I), the field is
    // reconstructed w = f(z, sigma2, phi) by compute_gp_spatial_prior +
    // apply_gp_nc_transform_* on the sampling path, and the stored draws are
    // forward-transformed z -> w in hmc_nuts_chain_iter_store.h so they carry w.
    // Non-centered avoids the field/hyperparameter funnel that collapses the
    // amplitude under a diagonal mass matrix; the sampler builder defaults to 1.
    // The struct default stays 0 so non-sampling constructors (nested Laplace,
    // tests) are unaffected -- the flag only gates the NUTS field path.
    int gp_parameterization = 0;        // 0=centered, 1=non-centered

    // Collapsed parameterization flags
    bool icar_collapsed = false;
    bool bym2_collapsed = false;
    bool gp_collapsed = false;

    // Multi-scale GP
    MultiscaleGPData multiscale_gp_data;
    bool has_multiscale_gp = false;
    bool msgp_is_hsgp = false;
    HSGPData msgp_hsgp_data;
    double ms_sigma2_local_prior_U = 1.0;
    double ms_sigma2_local_prior_alpha = 0.01;
    double ms_sigma2_regional_prior_U = 1.0;
    double ms_sigma2_regional_prior_alpha = 0.01;
    double ms_log_ls_local_mean = -1.0;
    double ms_log_ls_local_sd = 0.5;
    double ms_log_ls_regional_mean = 1.0;
    double ms_log_ls_regional_sd = 0.5;
    // 0 = centered: the NNGP-MSGP prior places the density on params directly
    // as the local/regional fields. 1 = non-centered: params are z ~ N(0, I)
    // per scale, each field reconstructed w = f(z, sigma2, phi) by
    // compute_multiscale_gp_prior + apply_msgp_nc_transform_* on the sampling
    // path, storage transformed the same way gp_parameterization is. Same
    // funnel fix, applied independently per scale. Default
    // 0 (struct); the sampler builder defaults it to 1 (NNGP path only).
    int msgp_parameterization = 0;      // 0=centered, 1=non-centered

    // HSGP (Hilbert Space GP)
    HSGPData hsgp_data;
    bool has_hsgp = false;
    int hsgp_m_per_dim = 15;
    double hsgp_boundary_factor = 1.5;
    // PC prior on the field's marginal SD: P(sigma > hsgp_sigma2_prior_U) =
    // hsgp_sigma2_prior_alpha, with the default anchor (1, 0.01).
    double hsgp_sigma2_prior_U = 1.0;
    double hsgp_sigma2_prior_alpha = 0.01;
    // PC prior on the lengthscale as a range in two dimensions:
    // P(ell < hsgp_lengthscale_prior_U) = hsgp_lengthscale_prior_alpha. The
    // anchor carries the coordinates' units, so it has no default: the sampler
    // entry requires it, and invalid anchors give the flat prior.
    double hsgp_lengthscale_prior_U = -1.0;
    double hsgp_lengthscale_prior_alpha = -1.0;

    // SPDE (Stochastic PDE Matern, Lindgren–Rue 2011). Active when
    // spatial_type == SpatialType::SPDE. Holds the FEM topology, per-obs
    // projection A, and the Q built at fixed (kappa, tau_spde). Joint NUTS
    // over (log_kappa, log_tau_spde) is deferred to a follow-on arc that
    // first extends arena AD with a sparse-Cholesky adjoint.
    SpdeModelData spde_data;
    bool has_spde = false;

    // RSR (Restricted Spatial Regression)
    OrthogonalProjection spatial_restriction;
    RangePrior gp_range_prior;
    RangePrior hsgp_range_prior;
    RangePrior ms_local_range_prior;
    RangePrior ms_regional_range_prior;
    double car_rho_prior_a = 1.0;
    double car_rho_prior_b = 1.0;
    bool car_center = false;

    // ================================================================
    // SVC (Spatially-Varying Coefficients)
    // ================================================================
    SVCData svc_data;
    bool has_svc = false;
    bool svc_is_hsgp = false;
    HSGPData svc_hsgp_data;
    int svc_hsgp_m_per_dim = 6;
    double svc_hsgp_boundary_factor = 1.5;
    // PC prior on each SVC term's marginal SD, P(sigma > U) = alpha.
    double svc_sigma_prior_U = 1.0;
    double svc_sigma_prior_alpha = 0.01;
    // PC prior on each term's range, P(range < U) = alpha; see
    // gp_phi_prior_U. On the HSGP path the range is the squared-exponential
    // lengthscale, sampled in the same layout slot.
    double svc_phi_prior_U = -1.0;
    double svc_phi_prior_alpha = -1.0;
    // 0 = centered: the SVC NNGP prior places the density on params directly
    // as each term's field w_j. 1 = non-centered: params are z_j ~ N(0, I)
    // per term, each field reconstructed w_j = f(z_j, sigma2_j, phi_j) by
    // compute_svc_prior + apply_svc_nc_transform_* on the sampling path, and
    // the stored draws are forward-transformed z_j -> w_j in
    // hmc_nuts_chain_iter_store.h. Non-centered avoids the same
    // field/hyperparameter funnel gp_parameterization documents. The struct
    // default stays 0 so non-sampling constructors are unaffected; the
    // sampler builder defaults it to 1 (NNGP path only -- HSGP SVC is already
    // non-centered by construction).
    int svc_parameterization = 0;       // 0=centered, 1=non-centered

    // ================================================================
    // TEMPORAL
    // ================================================================
    TemporalType temporal_type = TemporalType::NONE;
    std::vector<int> temporal_time_idx;     // Maps obs to time point (1-based)
    std::vector<int> temporal_group_idx;    // Maps obs to temporal group (1-based)
    int n_times = 0;
    int n_temporal_groups = 1;
    int n_temporal_params = 0;
    bool temporal_cyclic = false;
    // PC prior on an RW1 / RW2 / AR1 field's SD sigma = 1 / sqrt(tau), carried
    // to the sampled log-precision: P(sigma > U) = alpha. The default is the
    // anchor the nested-Laplace route puts on the same field's precision axis
    // (`.NL_HYPERPRIOR$scale_U` / `scale_alpha`), so both routes sample one
    // model.
    double temporal_sigma_prior_U = 3.0;
    double temporal_sigma_prior_alpha = 0.01;

    // Temporal GP (irregularly-spaced)
    TemporalGPData temporal_gp_data;
    bool has_temporal_gp = false;
    double temporal_gp_sigma2_prior_U = 1.0;
    double temporal_gp_sigma2_prior_alpha = 0.01;
    double temporal_gp_phi_prior_lower = 0.01;
    double temporal_gp_phi_prior_upper = 10.0;
    int temporal_gp_parameterization = 1;

    // Multi-scale temporal
    MultiscaleTemporalData multiscale_temporal_data;
    bool has_multiscale_temporal = false;
    double ms_sigma2_trend_prior_U = 1.0;
    double ms_sigma2_trend_prior_alpha = 0.01;
    double ms_sigma2_seasonal_prior_U = 1.0;
    double ms_sigma2_seasonal_prior_alpha = 0.01;
    double ms_sigma2_short_prior_U = 1.0;
    double ms_sigma2_short_prior_alpha = 0.01;
    // 0 = centred trend (the walk's values are sampled), 1 = non-centred (its
    // level, RW2 slope and standardized coordinates in the spectral basis of
    // the walk's structure matrix are sampled). The basis is n_times x
    // (n_times - order) column-major, each column an eigenvector over the
    // square root of its eigenvalue; the slope is the unit centred linear
    // direction (RW2 only). Set together by set_multiscale_trend_noncentered.
    int ms_trend_parameterization = 0;
    std::vector<double> ms_trend_basis;
    std::vector<double> ms_trend_slope;
    // 0 = centred short-term arm (its values are sampled), 1 = non-centred
    // (its standardized innovations are sampled and the AR1 / IID field is
    // built from them by short_term_noncentered).
    int ms_short_parameterization = 0;
    // 0 = centred seasonal arm (its values are sampled), 1 = non-centred (its
    // level and standardized coordinates in the spectral basis of the cyclic
    // RW1 structure matrix are sampled). The basis is period x (period - 1)
    // column-major, as ms_trend_basis. Set by set_multiscale_seasonal_noncentered.
    int ms_seasonal_parameterization = 0;
    std::vector<double> ms_seasonal_basis;

    // ================================================================
    // TVC (Temporally-Varying Coefficients)
    // ================================================================
    TVCData tvc_data;
    bool has_tvc = false;
    double tvc_tau_shape = 1.0;
    double tvc_tau_rate = 0.01;
    // PC prior on each TVC field's marginal SD, carried to the sampled
    // log-precision coordinate: P(sigma > tvc_sigma_prior_U) =
    // tvc_sigma_prior_alpha, with the default anchor (1, 0.01).
    double tvc_sigma_prior_U = 1.0;
    double tvc_sigma_prior_alpha = 0.01;
    // A GP-evolving coefficient's lengthscale support. The amplitude reads the
    // SAME (U, alpha) anchor pair above -- "P(sigma > U) = alpha" means the
    // same thing on the log-variance coordinate the GP samples as on the
    // log-precision the discrete structures sample, and pc_prior.h provides
    // both parameterizations of that one prior. The lengthscale has no PC
    // density here (pc_prior.h deliberately provides none in d = 1), so it is
    // uniform on these bounds through a logit map, exactly as temporal_gp()'s.
    double tvc_gp_phi_prior_lower = 0.01;
    double tvc_gp_phi_prior_upper = 10.0;

    // ================================================================
    // ZERO-INFLATION
    // ================================================================
    ZIType zi_type = ZIType::NONE;
    std::vector<double> X_zi_flat;
    int p_zi = 0;
    double zi_prior_sd = 2.5;

    // ================================================================
    // ONE-INFLATION (OI-binomial and ZOIB)
    // ================================================================
    std::vector<double> X_oi_flat;
    int p_oi = 0;
    double oi_prior_sd = 2.5;

    // ================================================================
    // LATENT FACTORS
    // ================================================================
    bool has_latent = false;
    int latent_n_factors = 0;
    int latent_constraint = 0;          // 0 = sum_to_zero, 1 = first_zero
    double latent_sigma_prior_rate = 1.0;

    // ================================================================
    // SPATIOTEMPORAL INTERACTION
    // ================================================================
    bool has_spatiotemporal = false;
    bool st_is_hsgp = false;
    SpatiotemporalData spatiotemporal_data;
    HSGPData st_hsgp_data;
    int st_parameterization = 0;
    double st_sigma2_prior_U = 1.0;
    double st_sigma2_prior_alpha = 0.01;
    // PC prior on the HSGP-ST basis field's marginal SD, the spatiotemporal
    // counterpart of hsgp_sigma2_prior_U. Default (1, 0.01) as before.
    double st_hsgp_sigma2_prior_U = 1.0;
    double st_hsgp_sigma2_prior_alpha = 0.01;
    // PC prior on each spatiotemporal-GP range, anchored at that axis's own
    // declared lower bound: P(range < st_phi_*_prior_lower) =
    // st_phi_*_prior_alpha. Same form the GP, SVC and multiscale-GP range
    // priors take; see gp_phi_prior_U.
    double st_phi_space_prior_lower = 0.01;
    double st_phi_space_prior_alpha = 0.05;
    double st_phi_time_prior_lower = 0.01;
    double st_phi_time_prior_alpha = 0.05;

    // Kronecker precision data for ST_IV (precomputed in R)
    std::vector<double> st_Qs_inv;
    std::vector<double> st_Ls;
    std::vector<double> st_Qt_inv;
    std::vector<double> st_Lt;

    // ================================================================
    // PRIOR HYPERPARAMETERS
    // ================================================================
    double sigma_beta = DEFAULT_SIGMA_BETA;
    double sigma_re_scale = 1.0;
    double phi_prior_shape = 1.0;
    double phi_prior_rate = 0.01;
    double spatial_sigma_prior_U = 3.0;
    double spatial_sigma_prior_alpha = 0.01;
    // AR1 autocorrelation prior: a Beta(a, b) on u = (rho + 1)/2. The default
    // (1, 1) is the Uniform(-1, 1) prior; the kernel adds a*log(u) + b*log(1-u)
    // (the Beta density combined with the logit change-of-variables).
    double ar1_rho_prior_a = 1.0;
    double ar1_rho_prior_b = 1.0;

    // ================================================================
    // COMPUTATION
    // ================================================================
    int n_threads = 1;
    bool auto_spatial_coordinates = false;
    bool auto_temporal_coordinates = false;
    bool auto_gp_coordinates = false;
    bool conditional_gp_coordinates = false;
    bool auto_multiscale_coordinates = false;
    bool auto_temporal_gp_coordinates = false;
    bool auto_svc_coordinates = false;
    bool spatial_component_centering = false;
    bool st_uniform_ranges = false;
    std::vector<double> st_hsgp_coords;
    int st_hsgp_m_per_dim = 6;
    double st_hsgp_boundary_factor = 1.5;
    double temporal_gp_relative_nugget = 0.0;
    bool st_margin_centering = false;
    double st_rho_prior_a = 1.0;
    double st_rho_prior_b = 1.0;
    bool latent_bilinear = false;
    int latent_loading_processes = 0;
    double latent_offdiag_sd = 1.0;
    int svc_range_prior = 0;
    double svc_range_lower = 0.01;
    double svc_range_upper = 10.0;
    double tvc_rho_prior_a = 1.0;
    double tvc_rho_prior_b = 1.0;
    int temporal_parameterization = 0;
    bool temporal_group_centering = false;
    std::vector<double> temporal_restriction_basis;
    int temporal_restriction_rank = 0;
    RestrictedSlopes temporal_restricted_slopes;
    RestrictedSlopes ms_trend_restricted_slopes;
    int tvc_gp_parameterization = 0;  // 0=centered, 1=non-centered, 2=automatic

    // The counter unique_id was drawn from. Every DLL compiling this header
    // owns its own counter, so a cache key needs both.
    const void* id_domain = &id_counter();

    void set_temporal_restriction(std::vector<double> basis, int rank) {
        if (rank < 0 || rank > N || basis.size() != static_cast<size_t>(N) * rank)
            throw std::invalid_argument("temporal restriction basis must have N * rank entries");
        for (double value : basis)
            if (!std::isfinite(value))
                throw std::invalid_argument("temporal restriction basis must be finite");
        for (int j = 0; j < rank; ++j) for (int k = 0; k <= j; ++k) {
            double dot = 0.0;
            for (int i = 0; i < N; ++i) dot += basis[i * rank + j] * basis[i * rank + k];
            if (std::abs(dot - (j == k ? 1.0 : 0.0)) > 1e-8)
                throw std::invalid_argument("temporal restriction basis must have orthonormal columns");
        }
        temporal_restriction_basis = std::move(basis);
        temporal_restriction_rank = rank;
        temporal_restricted_slopes = RestrictedSlopes{};
        ms_trend_restricted_slopes = RestrictedSlopes{};
    }
};

// Does RE term t carry the implicit group intercept (coef 0, z = 1)? Default
// true: callers that never set re_has_intercept (the overwhelming majority,
// since `(0 + x | g)` is rare) get the historical intercept-carrying block.
// When false, all re_n_coefs[t] coefficients are slopes read from the slope
// design matrix and there is no implicit intercept column.
inline bool re_term_has_intercept(const ModelData& data, int t) {
    if (t < 0 || t >= (int)data.re_has_intercept.size()) return true;
    return data.re_has_intercept[t] != 0;
}

} // namespace tulpa

#endif // TULPA_MODEL_DATA_H
